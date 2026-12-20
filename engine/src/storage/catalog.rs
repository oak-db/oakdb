use super::format::{Reader, Writer};
use super::table::TableStore;
use super::{Cache, ObjectStore, TableSchema};
use std::collections::BTreeSet;
use std::io;
use std::sync::Arc;
use tokio::sync::Mutex;

/// The catalog version this engine writes.
const CURRENT_CATALOG_VERSION: u32 = 1;

const CATALOG_KEY: &str = "catalog";

/// The catalog: the names of every table. Each table's schema lives in its own manifest.
pub struct CatalogStore {
    objects: ObjectStore,
    /// The names the catalog lists, as last written.
    tables: Mutex<BTreeSet<String>>,
    cache: Arc<Cache>,
}

impl CatalogStore {
    /// Opens the catalog, starting an empty one if none exists yet.
    ///
    /// # Errors
    /// If the catalog can't be read or started, or isn't one this engine reads (`InvalidData`).
    pub async fn open(objects: ObjectStore, cache: Cache) -> io::Result<Self> {
        let mut store = CatalogStore { objects, tables: Mutex::default(), cache: Arc::new(cache) };
        match store.objects.get(CATALOG_KEY).await? {
            Some(bytes) => *store.tables.get_mut() = read_catalog(&bytes)?,
            // Written now, so a bucket that doesn't exist fails here rather than at the first table.
            None => store.write_catalog(&BTreeSet::new()).await?,
        }
        Ok(store)
    }

    /// Opens an existing table's store.
    ///
    /// # Errors
    /// As `TableStore::open`, prefixed with the table's name.
    pub async fn open_table(&self, name: &str) -> io::Result<TableStore> {
        TableStore::open(self.table_objects(name), self.cache.for_table())
            .await
            .map_err(|e| io::Error::new(e.kind(), format!("table '{name}': {e}")))
    }

    /// The objects belonging to table `name`.
    fn table_objects(&self, name: &str) -> ObjectStore {
        self.objects.scoped(&format!("tables/{name}"))
    }

    /// Writes the catalog (see `read_catalog`): `tables`.
    async fn write_catalog(&self, tables: &BTreeSet<String>) -> io::Result<()> {
        let mut writer = Writer::default();
        writer.u32(CURRENT_CATALOG_VERSION);
        writer.len(tables.len());
        for name in tables {
            writer.string(name);
        }
        self.objects.put(CATALOG_KEY, writer.bytes).await
    }

    /// The names of every table, in order.
    pub async fn tables(&self) -> Vec<String> {
        self.tables.lock().await.iter().cloned().collect()
    }

    /// Creates table `name` and adds it to the catalog.
    ///
    /// # Errors
    /// `AlreadyExists` if the table exists, or any error if the storage fails a write.
    pub async fn create_table(&self, name: &str, schema: TableSchema) -> io::Result<TableStore> {
        let mut tables = self.tables.lock().await;
        if tables.contains(name) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("table '{name}' already exists"),
            ));
        }

        let store =
            TableStore::create(self.table_objects(name), schema, self.cache.for_table()).await?;

        let mut with = tables.clone();
        with.insert(name.to_string());
        self.write_catalog(&with).await?;
        *tables = with;
        Ok(store)
    }

    /// Removes table `name` from the catalog, then deletes `store`'s objects. Once out of the
    /// catalog the table is gone, so failing to delete them only leaves them behind, with a
    /// warning. With no store, as for a table that couldn't be opened, its objects are left alone.
    ///
    /// The catalog's lock is held throughout, so no table of the same name can be created, and have
    /// its new objects deleted, meanwhile.
    ///
    /// # Errors
    /// `NotFound` if there's no such table, or any error if the storage fails to write the catalog.
    pub async fn drop_table(&self, name: &str, store: Option<&TableStore>) -> io::Result<()> {
        let mut tables = self.tables.lock().await;
        if !tables.contains(name) {
            return Err(io::Error::new(io::ErrorKind::NotFound, format!("no such table '{name}'")));
        }

        let mut without = tables.clone();
        without.remove(name);
        self.write_catalog(&without).await?;
        *tables = without;

        if let Some(store) = store
            && let Err(e) = store.destroy().await
        {
            eprintln!(
                "warning: table '{name}' was dropped, but not all of its objects were deleted: {e}"
            );
        }
        Ok(())
    }
}

/// The names of a catalog of `bytes`, as `CatalogStore::write_catalog` wrote them: its version, then
/// each name.
///
/// # Errors
/// `InvalidData` if it's of a version this engine doesn't read, or isn't a catalog.
fn read_catalog(bytes: &[u8]) -> io::Result<BTreeSet<String>> {
    let mut reader = Reader::new("catalog", bytes);
    reader.version(CURRENT_CATALOG_VERSION)?;
    let tables = (0..reader.len()?).map(|_| reader.string()).collect::<io::Result<_>>()?;
    reader.finish()?;
    Ok(tables)
}
