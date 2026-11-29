use aws_sdk_s3::Client;
use aws_sdk_s3::operation::get_object::GetObjectError;
use aws_sdk_s3::primitives::ByteStream;
use std::io;

/// One S3 bucket, or a prefix inside it.
/// Every clone shares the same client (same configuration and connection pool).
#[derive(Clone)]
pub struct ObjectStore {
    client: Client,
    bucket: String,
    /// Prepended to every key.
    prefix: String,
}

impl ObjectStore {
    /// A store for `bucket`, with credentials and region from the environment, as the AWS SDK finds
    /// them. With `endpoint_url`, at that S3-compatible endpoint, as `SeaweedFS`'s, addressed
    /// path-style; with `None`, at AWS S3's default endpoint for the region.
    pub async fn connect(bucket: &str, endpoint_url: Option<&str>) -> Self {
        let mut config_loader = aws_config::defaults(aws_config::BehaviorVersion::latest());
        if let Some(endpoint_url) = endpoint_url {
            config_loader = config_loader.endpoint_url(endpoint_url);
        }
        let sdk_config = config_loader.load().await;

        let mut s3_config_builder = aws_sdk_s3::config::Builder::from(&sdk_config);
        if endpoint_url.is_some() {
            // SeaweedFS's S3 gateway is path-style only (no virtual-hosted bucket subdomains),
            // unlike real AWS S3's default.
            s3_config_builder = s3_config_builder.force_path_style(true);
        }

        ObjectStore {
            client: Client::from_conf(s3_config_builder.build()),
            bucket: bucket.to_string(),
            prefix: String::new(),
        }
    }

    /// The part of this store under `prefix`, as a directory: its keys are relative to `prefix/`.
    #[must_use]
    pub fn scoped(&self, prefix: &str) -> Self {
        ObjectStore {
            client: self.client.clone(),
            bucket: self.bucket.clone(),
            prefix: format!("{}{prefix}/", self.prefix),
        }
    }

    /// The object at `key`, or `None` if there is none.
    ///
    /// # Errors
    /// If S3 fails the request.
    pub async fn get(&self, key: &str) -> io::Result<Option<Vec<u8>>> {
        let request = self.client.get_object().bucket(&self.bucket).key(self.key(key));
        match request.send().await {
            Ok(output) => Ok(Some(output.body.collect().await.map_err(io::Error::other)?.to_vec())),
            Err(e) if e.as_service_error().is_some_and(GetObjectError::is_no_such_key) => Ok(None),
            Err(e) => Err(io::Error::other(e)),
        }
    }

    /// The bytes `range` of the object at `key`.
    ///
    /// # Errors
    /// If S3 fails the request, as it does if there's no such object or it's shorter than `range`'s
    /// end.
    pub async fn get_range(&self, key: &str, range: std::ops::Range<u64>) -> io::Result<Vec<u8>> {
        // HTTP's ranges include their last byte.
        let header = format!("bytes={}-{}", range.start, range.end.saturating_sub(1));
        let request =
            self.client.get_object().bucket(&self.bucket).key(self.key(key)).range(header);
        let output = request.send().await.map_err(io::Error::other)?;
        let bytes = output.body.collect().await.map_err(io::Error::other)?.to_vec();
        if bytes.len() as u64 != range.end - range.start {
            return Err(io::Error::other(format!(
                "got {} bytes, asked for {range:?}",
                bytes.len()
            )));
        }
        Ok(bytes)
    }

    /// Writes `bytes` at `key`, replacing any object already there.
    ///
    /// # Errors
    /// If S3 fails the request.
    pub async fn put(&self, key: &str, bytes: Vec<u8>) -> io::Result<()> {
        self.client
            .put_object()
            .bucket(&self.bucket)
            .key(self.key(key))
            .body(ByteStream::from(bytes))
            .send()
            .await
            .map_err(io::Error::other)?;
        Ok(())
    }

    /// Deletes the object at `key`.
    ///
    /// # Errors
    /// If S3 fails the request.
    pub async fn delete(&self, key: &str) -> io::Result<()> {
        self.client
            .delete_object()
            .bucket(&self.bucket)
            .key(self.key(key))
            .send()
            .await
            .map_err(io::Error::other)?;
        Ok(())
    }

    fn key(&self, key: &str) -> String {
        format!("{}{key}", self.prefix)
    }
}
