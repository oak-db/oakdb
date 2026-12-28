//! A block: rows laid out the way compiled code reads them, so a scan passes it pointers directly.
//! It comes from a tabular sstable (read in place), a columnar sstable (see `storage::sstable`), or
//! a memtable.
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

use super::cache::{Reservation, Section};
use language::schema::{Storage, TableSchema};
use language::value::{Value, ValueRef};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::ops::{Deref, Range};
use storage::Entry;
use storage::row::field::{self, Field};
use storage::row::{Layout, RowFields};
use storage::sstable::{self, Rows};

// Fields are little-endian in memory and on disk. Compiled code reads blocks in place, so the
// engine needs a little-endian CPU.
#[cfg(not(target_endian = "little"))]
compile_error!("the engine only runs on little-endian machines");

/// A block of rows, from an sstable or a memtable (see the module's doc).
pub(super) struct Block {
    /// How many rows it holds, tombstones included.
    len: usize,
    /// The table's fields, as `RowFields` gives them, read or not.
    fields: Vec<Field>,
    /// Which of `fields` make the key, in the key's order.
    key: Vec<usize>,
    data: Data,
    /// For a memtable block: the entries its `TEXT` fields point into.
    _memtable_entries: Vec<Entry>,
    /// For an sstable's block: its room in the cache. Given back last.
    _reserved: Option<Reservation>,
}

/// A block's rows: as rows, or held as columns.
enum Data {
    /// One buffer, as the sstable is, read in place.
    Rows(Rows<Bytes>),
    /// Each field's values, deltas undone, strings pointing at their text. Also a columnar
    /// table's memtable.
    Columns {
        /// Each field's values, then their text; `None` for one that wasn't read.
        sections: Vec<Option<Bytes>>,
        deleted: Bytes,
    },
}

/// What a block reads: an sstable's section, shared with other queries, or a memtable's rows, laid
/// out for it alone.
enum Bytes {
    Cached(Section),
    Own(Vec<u8>),
}

impl Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Cached(section) => section,
            Bytes::Own(bytes) => bytes,
        }
    }
}

impl Block {
    /// A block over a row sstable's only section, of `len` rows of a table of `schema`, laid out as
    /// `layout` and decoded (see `StoredSection::decode`).
    pub(super) fn from_rows(
        mut sections: BTreeMap<usize, Section>,
        len: usize,
        layout: &Layout,
        schema: &TableSchema,
    ) -> Block {
        let section = sections.remove(&0).expect("a row sstable is read whole");
        let data = Data::Rows(Rows::new(Bytes::Cached(section), len, layout.clone()));
        Block::new(RowFields::of(schema).all, schema.key().to_vec(), data, Vec::new(), len)
    }

    /// A block over a columnar sstable's sections, of `len` rows of a table of `schema`, by their
    /// place in it and decoded (see `StoredSection::decode`). The key's and the deleted one must be
    /// among them; the other columns can't be read if they aren't.
    pub(super) fn from_columns(
        mut sections: BTreeMap<usize, Section>,
        len: usize,
        schema: &TableSchema,
    ) -> Block {
        let fields = RowFields::of(schema).all;
        let deleted = sections.remove(&fields.len()).expect("the deleted section is always read");
        let columns = (0..fields.len()).map(|c| sections.remove(&c).map(Bytes::Cached)).collect();
        let data = Data::Columns { sections: columns, deleted: Bytes::Cached(deleted) };
        Block::new(fields, schema.key().to_vec(), data, Vec::new(), len)
    }

    /// A block over a memtable snapshot of a table of `schema` (in key order): as rows, or as
    /// columns for a columnar table. Its `TEXT` fields point into `entries`.
    #[must_use]
    pub(super) fn from_memtable(
        entries: Vec<Entry>,
        layout: &Layout,
        schema: &TableSchema,
    ) -> Block {
        let len = entries.len();
        let data = match schema.storage() {
            Storage::Columnar => {
                let columns = sstable::columns_in_memory(&entries, schema);
                let sections = columns.fields.into_iter().map(|field| Some(Bytes::Own(field)));
                Data::Columns { sections: sections.collect(), deleted: Bytes::Own(columns.deleted) }
            }
            Storage::Tabular => {
                let bytes = sstable::rows_in_memory(&entries, layout, schema);
                Data::Rows(Rows::new(Bytes::Own(bytes), len, layout.clone()))
            }
        };
        Block::new(RowFields::of(schema).all, schema.key().to_vec(), data, entries, len)
    }

    fn new(
        fields: Vec<Field>,
        key: Vec<usize>,
        data: Data,
        memtable_entries: Vec<Entry>,
        len: usize,
    ) -> Block {
        Block { len, fields, key, data, _memtable_entries: memtable_entries, _reserved: None }
    }

    /// The block, keeping its room in the cache `reserved` while it lives.
    pub(super) fn reserving(self, reserved: Reservation) -> Block {
        Block { _reserved: Some(reserved), ..self }
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// Field `f` of row `i`; `None` for one that wasn't read.
    pub(super) fn field(&self, i: usize, f: usize) -> Option<&[u8]> {
        let size = self.fields[f].size();
        match &self.data {
            Data::Rows(rows) => Some(rows.field(i, f, size)),
            Data::Columns { sections, .. } => {
                Some(&sections[f].as_ref()?[i * size..(i + 1) * size])
            }
        }
    }

    /// Pushes a pointer to each live row in `range` of a block of rows, valid while the block
    /// lives.
    pub(super) fn push_row_pointers(&self, range: Range<usize>, pointers: &mut Vec<*const u8>) {
        let Data::Rows(rows) = &self.data else {
            unreachable!("a scan of rows meets only blocks of rows");
        };
        let deleted = &rows.deleted()[range.clone()];
        for (i, &flag) in range.zip(deleted) {
            if flag == 0 {
                pointers.push(rows.pointer(i));
            }
        }
    }

    /// For each field `needed` marks that a block of columns has, appends the live rows' values in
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
    /// `jit::Batch::Columns` lists them: the deleted flags, then each field's values (null for one
    /// that wasn't read). They stay valid while the block lives.
    pub(super) fn column_run(&self, range: Range<usize>, run: &mut Vec<*const u8>) {
        let Data::Columns { sections, .. } = &self.data else {
            unreachable!("a scan of columns meets only blocks of columns");
        };
        run.push(self.deleted()[range.start..].as_ptr());
        for (section, &field) in sections.iter().zip(&self.fields) {
            match section {
                Some(section) => {
                    let size = field.size();
                    run.push(section[range.start * size..].as_ptr());
                }
                None => run.push(std::ptr::null()),
            }
        }
    }

    /// Whether row `i` is a tombstone.
    pub(super) fn is_deleted(&self, i: usize) -> bool {
        self.deleted()[i] != 0
    }

    /// How many of the rows in `range` are tombstones.
    pub(super) fn tombstones_in(&self, range: Range<usize>) -> usize {
        self.deleted()[range].iter().filter(|&&flag| flag != 0).count()
    }

    /// Each row's deleted flag, 1 for a tombstone, in either shape.
    fn deleted(&self) -> &[u8] {
        match &self.data {
            Data::Rows(rows) => rows.deleted(),
            Data::Columns { deleted, .. } => deleted,
        }
    }

    /// Row `i`'s key.
    pub(super) fn key(&self, i: usize) -> KeyRef<'_> {
        KeyRef { block: self, row: i }
    }

    /// Row `i`'s value of column `c`, which was read.
    fn value(&self, i: usize, c: usize) -> ValueRef<'_> {
        let field = self.field(i, c).expect("the key is always read");
        // SAFETY: a TEXT field points at UTF-8 that `StoredSection::decode` checked, or into
        // `_memtable_entries`, and either lives as long as `self`. It checked an inline TEXT in
        // place, and `from_memtable` wrote one from a `String`.
        unsafe { field::read_ref(self.fields[c], field) }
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

    /// The value of the table's column `c`, one of the key's.
    pub(super) fn column(self, c: usize) -> ValueRef<'a> {
        self.block.value(self.row, c)
    }

    /// How it compares with `prefix`, a key's first columns, in those columns only.
    pub(super) fn cmp_prefix(self, prefix: &[Value]) -> Ordering {
        cmp_prefix(self.values(), prefix)
    }
}

/// How `values` compare with `prefix`, in as many as `prefix` has.
pub(super) fn cmp_prefix<'a>(
    values: impl Iterator<Item = ValueRef<'a>>,
    prefix: &[Value],
) -> Ordering {
    values
        .zip(prefix)
        .map(|(a, b)| a.cmp(&b.as_ref()))
        .find(|o| o.is_ne())
        .unwrap_or(Ordering::Equal)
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
