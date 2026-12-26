//! OakDB's on-disk format: how rows, sstables, manifests and the catalog are written and read.
//!
//! It only turns them into bytes and back. The engine stores the bytes, on a disk or in S3.
//!
//! There are three kinds of files:
//! - [`sstable`]: some of a table's rows, in key order.
//! - [`manifest`]: a table's schema, and the list of its sstables.
//! - [`catalog`]: the names of all the tables.
//!
//! Inside an sstable:
//! - [`row`]: a table's row: its fields, where each goes, and how values are written.
//!
//! The manifest says what each sstable holds, so that a query can skip some without reading them:
//! - [`key`]: its first and last keys.
//! - [`min_max`]: the least and greatest value of each column.

pub mod catalog;
mod checksum;
mod format;
pub mod key;
pub mod manifest;
pub mod min_max;
pub mod row;
pub mod sstable;

use language::value::Value;
use row::Row;

/// A row's key: its key columns' values, in the key's order. Keys compare column by column.
pub type Key = Box<[Value]>;

/// A key, and its row or tombstone.
pub type Entry = (Key, Record<Row>);

/// What a key holds: its row, or a tombstone marking it deleted.
#[derive(Debug, Clone, PartialEq)]
pub enum Record<V> {
    Present(V),
    Tombstone,
}
