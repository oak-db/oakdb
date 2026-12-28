//! The engine's live tables and functions.

use crate::error::ExecuteError;
use crate::table::{
    AsofJoin, CatalogStore, Compared, Memtable, MergedScan, Ranges, SkipList, TableStore,
};
use api::engine::v1::ErrorCode;
use futures_util::future::join_all;
use language::functions::{Functions, Overloads};
use language::schema::{Storage, TableSchema};
use language::typed;
use language::value::Value;
use std::collections::HashMap;
use std::io;
use std::sync::{Arc, RwLock};
use storage::row::{Layout, Row};
use storage::{Key, Record};

/// The engine's mutable state: its tables, the catalog, and its functions.
pub struct EngineState {
    registry: tokio::sync::RwLock<HashMap<String, Arc<TableState>>>,
    catalog: CatalogStore,
    /// Swapped whole by `CREATE FUNCTION`, so a running statement keeps the functions it was
    /// analysed with. Never held across an `await`.
    functions: RwLock<Arc<Functions>>,
    /// Held by a `CREATE FUNCTION` from reading the functions until replacing them, so two can't
    /// race and lose one's function.
    creating: Arc<tokio::sync::Mutex<()>>,
}

impl EngineState {
    /// Opens every table in the catalog, with `functions` the ones the engine starts with. A table
    /// that fails to open is left out, with a warning, so the others can still be used; `DROP
    /// TABLE` removes it from the catalog.
    pub async fn open(catalog: CatalogStore, functions: Functions) -> Self {
        let names = catalog.tables().await;
        let stores = join_all(names.iter().map(|name| catalog.open_table(name))).await;
        let mut registry = HashMap::new();
        for (name, store) in names.into_iter().zip(stores) {
            match store {
                Ok(store) => {
                    registry.insert(name.clone(), Arc::new(TableState::new(name, store)));
                }
                Err(e) => {
                    eprintln!("warning: leaving out table '{name}', which failed to open: {e}");
                }
            }
        }

        EngineState {
            registry: tokio::sync::RwLock::new(registry),
            catalog,
            functions: RwLock::new(Arc::new(functions)),
            creating: Arc::default(),
        }
    }

    /// Every function a statement can call, as they are now.
    pub(super) fn functions(&self) -> Arc<Functions> {
        Arc::clone(&self.functions.read().unwrap())
    }

    /// Locks out other `CREATE FUNCTION`s until the guard drops.
    pub(super) async fn creating(&self) -> tokio::sync::OwnedMutexGuard<()> {
        Arc::clone(&self.creating).lock_owned().await
    }

    /// Adds a `CREATE FUNCTION`'s function, `name`. The caller holds `creating`.
    pub(super) fn add_function(&self, name: String, overloads: Overloads) {
        let mut functions = Functions::clone(&self.functions());
        functions.insert(name, overloads);
        *self.functions.write().unwrap() = Arc::new(functions);
    }

    pub(super) async fn get_table(&self, name: &str) -> Result<Arc<TableState>, ExecuteError> {
        self.registry.read().await.get(name).cloned().ok_or_else(|| {
            ExecuteError::new(ErrorCode::TableNotFound, format!("no such table '{name}'"))
        })
    }

    /// Every table's name, in order, with how it's stored.
    pub(super) async fn tables(&self) -> Vec<(String, Storage)> {
        let registry = self.registry.read().await;
        let mut tables: Vec<(String, Storage)> =
            registry.iter().map(|(name, table)| (name.clone(), table.schema().storage())).collect();
        tables.sort_by(|a, b| a.0.cmp(&b.0));
        tables
    }

    /// Creates table `name`. The registry is only locked to add it, so other statements run
    /// meanwhile.
    pub(super) async fn create_table(
        &self,
        name: String,
        schema: TableSchema,
    ) -> Result<(), ExecuteError> {
        let store = match self.catalog.create_table(&name, schema).await {
            Ok(store) => store,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                return Err(ExecuteError::new(
                    ErrorCode::TableAlreadyExists,
                    format!("table '{name}' already exists"),
                ));
            }
            Err(e) => return Err(ExecuteError::internal("create table", e)),
        };
        self.registry.write().await.insert(name.clone(), Arc::new(TableState::new(name, store)));
        Ok(())
    }

    /// Drops table `name`, or a table of the catalog that failed to open. The registry is only
    /// locked to take it out, and to put it back if the catalog can't be written.
    pub(super) async fn drop_table(&self, name: &str) -> Result<(), ExecuteError> {
        let table = self.registry.write().await.remove(name);
        if let Err(e) =
            self.catalog.drop_table(name, table.as_ref().map(|table| &*table.store)).await
        {
            if let Some(table) = table {
                self.registry.write().await.insert(name.to_string(), table);
            }
            return Err(match e.kind() {
                io::ErrorKind::NotFound => {
                    ExecuteError::new(ErrorCode::TableNotFound, format!("no such table '{name}'"))
                }
                _ => ExecuteError::internal("drop table", e),
            });
        }
        Ok(())
    }
}

/// One table's live state.
pub(super) struct TableState {
    /// As statements and messages give it.
    name: String,
    /// Puts hold this to read. A flush takes it to write, to swap memtables, so no put lands in one
    /// being written out.
    memtables: RwLock<Memtables>,
    /// Held by the one flush running.
    flushing: tokio::sync::Mutex<()>,
    store: Arc<TableStore>,
}

struct Memtables {
    /// Where puts go.
    live: Arc<Memtable>,
    /// The memtable a flush is writing out; scans read it until its sstable is in the manifest. If
    /// the flush failed, the next one writes it first.
    frozen: Option<Arc<Memtable>>,
}

impl TableState {
    fn new(name: String, store: TableStore) -> Self {
        TableState {
            name,
            memtables: RwLock::new(Memtables { live: Arc::new(SkipList::new()), frozen: None }),
            flushing: tokio::sync::Mutex::new(()),
            store: Arc::new(store),
        }
    }

    pub(super) fn name(&self) -> &str {
        &self.name
    }

    pub(super) fn schema(&self) -> &TableSchema {
        self.store.schema()
    }

    /// How a row of the table is laid out in its blocks.
    pub(super) fn layout(&self) -> &Layout {
        self.store.layout()
    }

    /// How its rows match those of `right` in `join`, whose key's first columns are `compared` with
    /// these (see `AsofJoin::new`).
    pub(super) fn asof_join(
        &self,
        right: &TableState,
        compared: Vec<Compared>,
        join: &typed::Join,
    ) -> AsofJoin {
        AsofJoin::new(&self.store, &right.store, compared, join.strict, join.left)
    }

    /// Adds `rows`, each a value per column, `None` for a `NULL`, all to the same memtable.
    pub(super) fn insert(&self, rows: impl IntoIterator<Item = Vec<Option<Value>>>) {
        let key = self.schema().key();
        self.put(rows.into_iter().map(|cells| {
            let values =
                key.iter().map(|&c| cells[c].clone().expect("a key column isn't nullable"));
            let values: Key = values.collect();
            (values, Record::Present(Row(cells.into_boxed_slice())))
        }));
    }

    /// Adds a tombstone for each of `keys`, which hides every older version of its row.
    pub(super) fn delete(&self, keys: impl IntoIterator<Item = Key>) {
        self.put(keys.into_iter().map(|key| (key, Record::Tombstone)));
    }

    /// Adds `entries` to the memtable, all to the same one.
    fn put(&self, entries: impl IntoIterator<Item = (Key, Record<Row>)>) {
        let memtables = self.memtables.read().unwrap();
        for (key, value) in entries {
            memtables.live.insert(key, value);
        }
    }

    /// A scan of the table's merged contents, in key order, that reads the fields `needed` marks,
    /// of what's in `ranges`.
    ///
    /// # Errors
    /// As `TableStore::scan_merged`.
    pub(super) async fn scan(&self, needed: &[bool], ranges: &Ranges) -> io::Result<MergedScan> {
        let memtables = self.memtables();
        self.store.scan_merged(&memtables, needed, ranges).await
    }

    /// The memtables, oldest first, for a scan, which takes them before the sstables (see
    /// `TableStore::scan_merged`).
    fn memtables(&self) -> Vec<Arc<Memtable>> {
        let memtables = self.memtables.read().unwrap();
        memtables.frozen.iter().chain([&memtables.live]).cloned().collect()
    }

    /// Writes the memtable out as an sstable, one flush at a time. Puts go to a new memtable
    /// meanwhile. Once started, it goes on even if its client leaves: what it's compressing can't
    /// be stopped, and would add up with the next flush's.
    ///
    /// # Errors
    /// If the sstable or the manifest can't be written. The rows are then kept, to write out first
    /// next time.
    pub(super) async fn flush(self: &Arc<Self>) -> io::Result<()> {
        let table = Arc::clone(self);
        tokio::spawn(async move { table.flush_memtable().await }).await.map_err(io::Error::other)?
    }

    async fn flush_memtable(&self) -> io::Result<()> {
        let _flushing = self.flushing.lock().await;
        let failed = self.memtables.read().unwrap().frozen.clone();
        if let Some(frozen) = failed {
            self.write_out(&frozen).await?;
        }
        let frozen = {
            let mut memtables = self.memtables.write().unwrap();
            let live = std::mem::replace(&mut memtables.live, Arc::new(SkipList::new()));
            memtables.frozen = Some(Arc::clone(&live));
            live
        };
        self.write_out(&frozen).await
    }

    /// Writes `frozen` out as an sstable, then drops it from scans, which now read the sstable.
    async fn write_out(&self, frozen: &Memtable) -> io::Result<()> {
        self.store.flush(frozen).await?;
        self.memtables.write().unwrap().frozen = None;
        Ok(())
    }
}
