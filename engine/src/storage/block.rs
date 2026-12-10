//! A block: rows laid out the way compiled code reads them, so a scan passes it pointers directly.
//! It comes from a tabular sstable (read in place, see `rows`), a columnar sstable (see `columns`),
//! or a memtable.
//!
//! It holds its rows in one of two shapes, as its table's storage says. For a table of columns
//! `ts TIME(ms)` and `price F64`, with two rows:
//!
//! ```text
//! TABULAR (Data::Rows):
//!     [ts_0][price_0]
//!     [ts_1][price_1]
//!     the loop reads row i's price at rows[i] + price's offset
//!
//! COLUMNAR (Data::Columns):
//!     ts:    [ts_0][ts_1]
//!     price: [price_0][price_1]
//!     the loop reads row i's price as price[i]
//! ```
//!
//! A columnar block read from an sstable holds only the columns its query reads (`None` for the
//! rest). The loop gets a pointer to each column.
//!
//! A table's blocks are all of its storage's shape, so a scan of rows only meets blocks of rows,
//! and a scan of columns only blocks of columns.

use super::columns::{self, Columns};
use super::rows::{self, HEADER_LEN};
use super::{Entry, Storage, TableSchema};
use crate::jit::layout::{self, Field, Layout};
use crate::row::{Value, ValueRef};
use std::cmp::Ordering;
use std::io;
use std::ops::Range;

// Fields are little-endian in memory and on disk. Compiled code reads blocks in place, so the
// engine needs a little-endian CPU.
#[cfg(not(target_endian = "little"))]
compile_error!("the engine only runs on little-endian machines");

/// A block of rows, from an sstable or a memtable (see the module's doc).
pub(super) struct Block {
    /// How many rows it holds, tombstones included.
    len: usize,
    /// Each column's field, as `layout::fields` gives them: every column of the table, read or not.
    fields: Vec<Field>,
    /// Which of `fields` make the key, in the key's order.
    key: Vec<usize>,
    data: Data,
    /// For a memtable block: the entries its `TEXT` fields point into.
    _memtable_entries: Vec<Entry>,
}

/// A block's rows: as rows, or held as columns.
enum Data {
    /// Header, rows, deleted flags (at `deleted_at`), then strings. A memtable block has no
    /// strings. It's one buffer, as the sstable is: it's read in place, and its `TEXT` fields point
    /// into its strings, so it can't be split or moved.
    Rows {
        bytes: Vec<u8>,
        deleted_at: usize,
        /// Where a row puts each column's field.
        layout: Layout,
    },
    /// Each column's values, deltas undone, strings pointing at their text. Also a columnar
    /// table's memtable.
    Columns {
        /// Each column's values, then its text; `None` for one that wasn't read.
        sections: Vec<Option<Vec<u8>>>,
        deleted: Vec<u8>,
    },
}

impl Block {
    /// A block over a decompressed row sstable of a table of `schema`, laid out as `layout`, read
    /// in place (see `rows::decode`).
    ///
    /// # Errors
    /// If `bytes` isn't a block of rows laid out as `layout`, or a string in it is out of bounds or
    /// not UTF-8.
    pub(super) fn from_rows(
        mut bytes: Vec<u8>,
        layout: &Layout,
        schema: &TableSchema,
    ) -> io::Result<Block> {
        let decoded = rows::decode(&mut bytes, layout, schema)?;
        // Moving `bytes` keeps its buffer where it is, so the pointers `decode` wrote stay valid.
        let data = Data::Rows { bytes, deleted_at: decoded.deleted_at, layout: layout.clone() };
        Ok(Block::new(layout::fields(schema), schema.key().to_vec(), data, Vec::new(), decoded.len))
    }

    /// A block over a columnar sstable's sections, of a table of `schema`. Columns that weren't
    /// read can't be read.
    ///
    /// # Errors
    /// As `Columns::check`: a section is missing rows, a string in one is out of bounds or not
    /// UTF-8, or the key's wasn't read.
    pub(super) fn from_columns(mut columns: Columns, schema: &TableSchema) -> io::Result<Block> {
        columns.check(schema)?;
        let len = columns.len;
        let data = Data::Columns { sections: columns.sections, deleted: columns.deleted };
        Ok(Block::new(layout::fields(schema), schema.key().to_vec(), data, Vec::new(), len))
    }

    /// A block over a memtable snapshot of a table of `schema` (in key order): as rows, or as
    /// columns for a columnar table. Its `TEXT` fields point into `entries`.
    #[must_use]
    pub(super) fn from_memtable(
        entries: Vec<Entry>,
        layout: &Layout,
        schema: &TableSchema,
    ) -> Block {
        let fields = layout::fields(schema);
        let key = schema.key();
        let data = match schema.storage() {
            Storage::Columnar => {
                let (sections, deleted) =
                    columns::lay_out_columns(&entries, &fields, key, |c, value, bytes| {
                        layout::write(value, fields[c], bytes);
                    });
                Data::Columns { sections: sections.into_iter().map(Some).collect(), deleted }
            }
            Storage::Tabular => {
                let (bytes, deleted_at) =
                    rows::lay_out_rows(&entries, layout, key, |c, value, bytes| {
                        layout::write(value, fields[c], bytes);
                    });
                Data::Rows { bytes, deleted_at, layout: layout.clone() }
            }
        };
        let len = entries.len();
        Block::new(fields, key.to_vec(), data, entries, len)
    }

    fn new(
        fields: Vec<Field>,
        key: Vec<usize>,
        data: Data,
        memtable_entries: Vec<Entry>,
        len: usize,
    ) -> Block {
        Block { len, fields, key, data, _memtable_entries: memtable_entries }
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// Column `c`'s field of row `i`; `None` for a column that wasn't read.
    fn field(&self, i: usize, c: usize) -> Option<&[u8]> {
        let size = layout::field_size(self.fields[c]);
        match &self.data {
            Data::Rows { bytes, layout, .. } => {
                let at = HEADER_LEN + i * layout.size + layout.offsets[c];
                Some(&bytes[at..at + size])
            }
            Data::Columns { sections, .. } => {
                Some(&sections[c].as_ref()?[i * size..(i + 1) * size])
            }
        }
    }

    /// Pushes a pointer to each live row in `range` of a block of rows, valid while the block
    /// lives.
    pub(super) fn push_row_pointers(&self, range: Range<usize>, rows: &mut Vec<*const u8>) {
        let Data::Rows { bytes, layout, .. } = &self.data else {
            unreachable!("a scan of rows meets only blocks of rows");
        };
        let deleted = &self.deleted()[range.clone()];
        for (i, &flag) in range.zip(deleted) {
            if flag == 0 {
                rows.push(bytes[HEADER_LEN + i * layout.size..].as_ptr());
            }
        }
    }

    /// For each column `needed` marks that a block of columns has, appends the live rows' values in
    /// `range`. Returns how many rows are live.
    pub(super) fn gather(
        &self,
        range: Range<usize>,
        needed: &[bool],
        columns: &mut [Vec<u8>],
    ) -> usize {
        let Data::Columns { .. } = &self.data else {
            unreachable!("a scan of columns meets only blocks of columns");
        };
        let deleted = &self.deleted()[range.clone()];
        for (c, column) in columns.iter_mut().enumerate() {
            if !needed[c] {
                continue;
            }
            for (i, &flag) in range.clone().zip(deleted) {
                if flag != 0 {
                    continue;
                }
                if let Some(field) = self.field(i, c) {
                    column.extend_from_slice(field);
                }
            }
        }
        range.len() - self.tombstones_in(range)
    }

    /// Pushes the pointers the compiled loop reads `range` of a block of columns from, as
    /// `jit::Batch::Columns` lists them: the deleted flags, then each column's values (null for one
    /// that wasn't read). They stay valid while the block lives.
    pub(super) fn column_run(&self, range: Range<usize>, run: &mut Vec<*const u8>) {
        let Data::Columns { sections, .. } = &self.data else {
            unreachable!("a scan of columns meets only blocks of columns");
        };
        run.push(self.deleted()[range.start..].as_ptr());
        for (section, &field) in sections.iter().zip(&self.fields) {
            match section {
                Some(section) => {
                    let size = layout::field_size(field);
                    run.push(section[range.start * size..].as_ptr());
                }
                None => run.push(std::ptr::null()),
            }
        }
    }

    /// How many of the rows in `range` are tombstones.
    pub(super) fn tombstones_in(&self, range: Range<usize>) -> usize {
        self.deleted()[range].iter().filter(|&&flag| flag != 0).count()
    }

    /// Each row's deleted flag, 1 for a tombstone, in either shape.
    fn deleted(&self) -> &[u8] {
        match &self.data {
            Data::Rows { bytes, deleted_at, .. } => &bytes[*deleted_at..*deleted_at + self.len],
            Data::Columns { deleted, .. } => deleted,
        }
    }

    /// Row `i`'s key.
    pub(super) fn key(&self, i: usize) -> KeyRef<'_> {
        KeyRef { block: self, row: i }
    }

    /// Row `i`'s value of column `c`, which was read.
    fn value(&self, i: usize, c: usize) -> ValueRef<'_> {
        let field = self.field(i, c).expect("`from_columns` checked the key was read");
        // SAFETY: a TEXT field points at UTF-8 that `rows::decode` or `Columns::check` checked, or
        // into `_memtable_entries`, and either lives as long as `self`. They checked an inline TEXT
        // in place, and `from_memtable` wrote one from a `String`.
        unsafe { layout::read_ref(self.fields[c], field) }
    }
}

/// A row's key, read from its block as it's compared, column by column.
#[derive(Clone, Copy)]
pub(super) struct KeyRef<'a> {
    block: &'a Block,
    row: usize,
}

impl<'a> KeyRef<'a> {
    /// Its columns' values, in the key's order.
    pub(super) fn values(self) -> impl Iterator<Item = ValueRef<'a>> {
        self.block.key.iter().map(move |&c| self.block.value(self.row, c))
    }

    /// How it compares with `prefix`, a key's first columns, in those columns only.
    pub(super) fn cmp_prefix(self, prefix: &[Value]) -> Ordering {
        self.values()
            .zip(prefix)
            .map(|(a, b)| a.cmp(&b.as_ref()))
            .find(|o| o.is_ne())
            .unwrap_or(Ordering::Equal)
    }
}

impl PartialEq for KeyRef<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for KeyRef<'_> {}

impl PartialOrd for KeyRef<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for KeyRef<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.values().cmp(other.values())
    }
}
