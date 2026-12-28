//! A table as the engine keeps it: its new rows in memory, its sstables in an object store, and
//! scans that merge both.

mod block;
mod cache;
mod catalog;
mod fetch;
mod object_store;
mod ranges;
mod scan;
mod skiplist;
mod store;

use storage::Key;
use storage::row::Row;

pub use cache::Cache;
pub use catalog::CatalogStore;
pub use object_store::ObjectStore;
pub use ranges::{ColumnRange, KeyRange, Ranges};
pub use scan::{AsofJoin, Compared, JoinedScan, MergedScan, Next, Part, Reads, Scan};
pub use skiplist::SkipList;
pub use store::TableStore;

/// A table's rows that aren't in an sstable yet.
pub type Memtable = SkipList<Key, Row>;
