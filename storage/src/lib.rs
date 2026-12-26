//! Everything the database writes on disk, as bytes: rows in, bytes out, and back. The caller keeps
//! the bytes wherever it likes.
//!
//! - [`row`]: a row, and its values as bytes; [`layout`]: where each value sits in a row.
//! - [`sstable`]: a file of a table's rows, in key order.
//! - [`manifest`]: a table's schema and its sstables; [`key`] and [`min_max`]: what it says each
//!   one's rows are between.
//! - [`catalog`]: the names of the tables.

pub mod catalog;
mod checksum;
mod format;
pub mod key;
pub mod layout;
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
