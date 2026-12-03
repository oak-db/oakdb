mod block;
mod catalog;
mod columns;
mod compression;
mod encoding;
mod format;
mod key;
mod key_range;
mod object_store;
mod rows;
mod scan;
mod skiplist;
mod table;

use crate::row::{Row, Value};

pub use catalog::CatalogStore;
pub use key_range::KeyRange;
pub use language::schema::{ColumnSchema, ColumnType, Storage, TableSchema};
pub use object_store::ObjectStore;
pub use scan::{MergedScan, Reads};
pub use skiplist::{Record, SkipList};
pub use table::TableStore;

/// A table's rows that aren't in an sstable yet.
pub type Memtable = SkipList<Value, Row>;

/// One of a memtable's entries, as its snapshot lists them: a key, and its row or tombstone.
pub(crate) type Entry = (Value, Record<Row>);
