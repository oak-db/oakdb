//! Everything the database writes on disk, as bytes: rows in, bytes out, and back. The caller
//! decides where the bytes go.
//!
//! - [`row`]: a row, and its values as bytes. [`layout`]: where each value sits in a row.
//! - [`sstable`]: a file of a table's rows, in key order.
//! - [`manifest`]: a table's schema, and what's known of each of its sstables, which includes its
//!   first and last keys ([`key`]) and each column's range of values ([`min_max`]).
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
