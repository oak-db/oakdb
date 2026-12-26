mod block;
mod cache;
mod catalog;
mod codecs;
mod columns;
mod compression;
mod encoding;
mod format;
mod key;
mod manifest;
mod min_max;
mod object_store;
mod packing;
mod ranges;
mod rows;
mod scan;
mod skiplist;
mod table;

use crate::row::{Row, Value};

pub use cache::Cache;
pub use catalog::CatalogStore;
pub use language::schema::{
    BytesType, Codecs, ColumnSchema, ColumnType, Compression, Packer, Storage, TableSchema,
    Transform,
};
pub use object_store::ObjectStore;
pub use ranges::{ColumnRange, KeyRange, Ranges};
pub use scan::{AsofJoin, JoinedScan, MergedScan, Next, Part, Reads, Scan};
pub use skiplist::{Record, SkipList};
pub use table::TableStore;

/// A row's key: its key columns' values, in the key's order. Keys compare column by column.
pub type Key = Box<[Value]>;

/// A table's rows that aren't in an sstable yet.
pub type Memtable = SkipList<Key, Row>;

/// One of a memtable's entries, as its snapshot lists them: a key, and its row or tombstone.
pub(crate) type Entry = (Key, Record<Row>);
