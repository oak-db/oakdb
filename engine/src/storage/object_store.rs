use object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey};
use object_store::buffered::BufWriter;
use object_store::local::LocalFileSystem;
use object_store::path::Path;
use object_store::{ClientOptions, Error, ObjectStoreExt, RetryConfig};
use std::fs::{self, File, TryLockError};
use std::io;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::AsyncWriteExt;

/// How long S3 may take to send more of a reply, or to take a part of an upload.
const S3_TIMEOUT: Duration = Duration::from_secs(60);

/// How many times a request that S3 failed is tried again.
const S3_RETRIES: usize = 3;

/// The bytes of each part of an upload, the fewest S3 takes. A smaller object goes up in one request.
const UPLOAD_PART: usize = 5 << 20;

/// Where tables are stored: a folder, an S3 bucket, or a prefix inside either.
/// Every clone shares the same connections.
#[derive(Clone)]
pub struct ObjectStore {
    objects: Arc<dyn object_store::ObjectStore>,
    /// Prepended to every key.
    prefix: String,
    /// The folder's lock, held for as long as a clone is left.
    _lock: Option<Arc<File>>,
}

impl ObjectStore {
    /// Opens `storage`: `s3://bucket`, with or without a prefix after it, or else a folder, made if
    /// it doesn't exist. `s3_endpoint` is an S3-compatible service to use instead of AWS.
    ///
    /// # Errors
    /// If `storage` isn't one of those, `s3_endpoint` is given for a folder, or the folder can't be
    /// opened or another engine is using it.
    pub fn open(storage: &str, s3_endpoint: Option<&str>) -> io::Result<Self> {
        let invalid = |why: &str| Err(io::Error::new(io::ErrorKind::InvalidInput, why));
        if matches!(storage, "" | "s3://") {
            return invalid("it must be a folder or s3://<bucket>");
        }
        match storage.split_once("://") {
            Some(("s3", location)) => {
                let (bucket, prefix) = location.split_once('/').unwrap_or((location, ""));
                let store = ObjectStore {
                    objects: s3(bucket, s3_endpoint)?,
                    prefix: String::new(),
                    _lock: None,
                };
                let prefix = prefix.trim_matches('/');
                Ok(if prefix.is_empty() { store } else { store.scoped(prefix) })
            }
            Some(_) => invalid("it must be a folder or s3://<bucket>"),
            None if s3_endpoint.is_some() => {
                invalid("it's a folder, but an S3 endpoint is given; a bucket is s3://<bucket>")
            }
            None => {
                fs::create_dir_all(storage)?;
                let lock = lock(storage)?;
                let folder = LocalFileSystem::new_with_prefix(storage)?
                    .with_fsync(true)
                    // Deletes a dropped table's folder along with its last file.
                    .with_automatic_cleanup(true);
                Ok(ObjectStore {
                    objects: Arc::new(folder),
                    prefix: String::new(),
                    _lock: Some(Arc::new(lock)),
                })
            }
        }
    }

    /// The part of this storage under `prefix`, as a directory: its keys are relative to `prefix/`.
    #[must_use]
    pub fn scoped(&self, prefix: &str) -> Self {
        ObjectStore { prefix: format!("{}{prefix}/", self.prefix), ..self.clone() }
    }

    /// The object at `key`, or `None` if there is none.
    ///
    /// # Errors
    /// If the storage fails to read it.
    pub async fn get(&self, key: &str) -> io::Result<Option<Vec<u8>>> {
        match self.objects.get(&self.path(key)).await {
            Ok(object) => Ok(Some(object.bytes().await?.into())),
            Err(Error::NotFound { .. }) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// The bytes `range` of the object at `key`.
    ///
    /// # Errors
    /// If the storage fails to read them, there's no such object, or it's shorter than `range`'s end.
    pub async fn get_range(&self, key: &str, range: Range<u64>) -> io::Result<Vec<u8>> {
        let bytes = self.objects.get_range(&self.path(key), range.clone()).await?;
        if bytes.len() as u64 != range.end - range.start {
            return Err(io::Error::other(format!(
                "got {} bytes, asked for {range:?}",
                bytes.len()
            )));
        }
        Ok(bytes.into())
    }

    /// Writes `bytes` at `key`, replacing any object already there. It's there whole or not at all,
    /// and once this returns it survives a crash.
    ///
    /// # Errors
    /// If the storage fails to write it.
    pub async fn put(&self, key: &str, bytes: Vec<u8>) -> io::Result<()> {
        let objects = Arc::clone(&self.objects);
        let mut upload = BufWriter::with_capacity(objects, self.path(key), UPLOAD_PART);
        for part in bytes.chunks(UPLOAD_PART) {
            // A part at a time, for it to wait while too many are on their way.
            if let Err(e) = upload.write_all(part).await {
                // The upload's error is the one to report, rather than the cleanup's.
                let _ = upload.abort().await;
                return Err(e);
            }
        }
        upload.shutdown().await
    }

    /// Deletes the object at `key`, if there is one.
    ///
    /// # Errors
    /// If the storage fails to delete it.
    pub async fn delete(&self, key: &str) -> io::Result<()> {
        match self.objects.delete(&self.path(key)).await {
            Ok(()) | Err(Error::NotFound { .. }) => Ok(()),
            Err(e) => Err(e.into()),
        }
    }

    fn path(&self, key: &str) -> Path {
        Path::from(format!("{}{key}", self.prefix))
    }
}

/// `bucket` in AWS S3, or in the S3-compatible service at `endpoint`, with the credentials and
/// region in the environment.
fn s3(bucket: &str, endpoint: Option<&str>) -> io::Result<Arc<dyn object_store::ObjectStore>> {
    let client = ClientOptions::new()
        // It would count the whole request, however large.
        .with_timeout_disabled()
        .with_read_timeout(S3_TIMEOUT)
        // For endpoints: AWS's own is always https.
        .with_allow_http(true);
    let retry = RetryConfig { max_retries: S3_RETRIES, ..RetryConfig::default() };
    let mut s3 = AmazonS3Builder::from_env()
        .with_bucket_name(bucket)
        .with_client_options(client)
        .with_retry(retry);
    if let Some(endpoint) = endpoint {
        // The key that comes first, so no endpoint in the environment replaces it.
        s3 = s3.with_config(AmazonS3ConfigKey::S3Endpoint, endpoint);
    }
    Ok(Arc::new(s3.build()?))
}

/// Locks `folder`, so that no other engine writes in it, until the file returned is closed.
fn lock(folder: &str) -> io::Result<File> {
    let file = File::create(std::path::Path::new(folder).join("lock"))?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(TryLockError::WouldBlock) => {
            Err(io::Error::new(io::ErrorKind::ResourceBusy, "another engine is using it"))
        }
        Err(TryLockError::Error(e)) => Err(e),
    }
}
