//! Scanning an `ASOF JOIN`: each row of the left table, in key order, with the latest row of the
//! right one before it.
//!
//! What a left row looks for is a value per column of the right's key, up to the one that says which
//! rows are before: a column of its own, or a constant. With both tables' keys `(symbol, ts)`:
//!
//! ```text
//! ON a.symbol = b.symbol AND a.ts >= b.ts    the row ('AAPL', 10:02) looks for ('AAPL', 10:02)
//! ON b.symbol = 'MSFT' AND a.ts >= b.ts      the row ('AAPL', 10:02) looks for ('MSFT', 10:02)
//! ```
//!
//! These ascend from one left row to the next, as `check::join` in `language` makes sure, so both
//! tables are read once, forwards.
//!
//! The left table is cut into parts as any other. Each part takes with it the right table's rows
//! that its rows may match, still to be merged: from the last one before the part, which the scan
//! finds as it cuts it, to the last one before the part's end. So parts run at once, and what no
//! later part can match is dropped. A part that would need many more of the right's rows than it has
//! is cut shorter, so they're never all in memory.
//!
//! A joined batch is columns: the left table's, then the right's, each with the value of the row
//! that matches. The compiled loop reads it as a run of a columnar table's rows.

use super::{MergedScan, Next, PART_ROWS, Part, Pointers, Reading, Reads, Run, first_not};
use crate::jit::Batch;
use crate::table::TableStore;
use crate::table::block::{KeyRef, cmp_prefix};
use language::schema::Storage;
use language::types::DataType;
use language::value::{Value, ValueRef};
use std::cmp::Ordering;
use std::io;
use std::slice;
use std::sync::Arc;
use storage::row::field::{self, Field};
use storage::row::{Layout, RowFields};

/// Which rows a join matches, and the fields of a joined row: both tables' columns, the left's
/// first, then both's flags (see `RowFields`), then `unmatched`.
pub struct AsofJoin {
    pub fields: RowFields,
    /// Which of `fields` is each of the left table's own.
    left: Vec<usize>,
    /// Which of `fields` is each of the right table's own.
    right: Vec<usize>,
    /// The flag, in a `LEFT` one, of the right's columns that aren't nullable: whether no row
    /// matches. Without it, a row with no match is left out.
    unmatched: Option<usize>,
    /// What the first columns of the right table's key are compared with: those that must be
    /// equal, then the one that says which rows are before.
    compared: Vec<Compared>,
    strict: bool,
    /// How the left table's rows are laid out, if it isn't columnar.
    left_layout: Option<Layout>,
}

/// What a column of the right table's key is compared with.
pub enum Compared {
    /// The left table's column, one of its key's.
    Column(usize),
    Constant(Value),
}

impl AsofJoin {
    /// The join of `left` and `right`, whose key's first columns are `compared` with these: the last
    /// says which rows are before, and the others must be equal (see `typed::Join`).
    #[must_use]
    pub fn new(
        left: &TableStore,
        right: &TableStore,
        compared: Vec<Compared>,
        strict: bool,
        keeps_unmatched: bool,
    ) -> Self {
        let (l, r) = (RowFields::of(left.schema()), RowFields::of(right.schema()));
        let (l_columns, r_columns) = (l.columns().len(), r.columns().len());
        let of_left = |f| if f < l_columns { f } else { f + r_columns };
        let of_right = |f| if f < r_columns { l_columns + f } else { l.all.len() + f };

        let mut fields =
            [l.columns(), r.columns(), &l.all[l_columns..], &r.all[r_columns..]].concat();
        let unmatched = keeps_unmatched.then_some(fields.len());
        fields.extend(unmatched.map(|_| Field::from(DataType::Bool)));

        let l_flags = l.null_flags.iter().map(|f| f.map(of_left));
        let r_flags = r.null_flags.iter().map(|f| f.map(of_right).or(unmatched));
        AsofJoin {
            left: (0..l.all.len()).map(of_left).collect(),
            right: (0..r.all.len()).map(of_right).collect(),
            fields: RowFields { all: fields, null_flags: l_flags.chain(r_flags).collect() },
            unmatched,
            compared,
            strict,
            left_layout: match left.schema().storage() {
                Storage::Tabular => Some(left.layout().clone()),
                Storage::Columnar => None,
            },
        }
    }

    /// Which of the left's fields and of the right's a scan needs, to provide those of `fields`
    /// that `needed` marks.
    #[must_use]
    pub fn needed(&self, needed: &[bool]) -> (Vec<bool>, Vec<bool>) {
        let of = |table: &[usize]| table.iter().map(|&f| needed[f]).collect();
        (of(&self.left), of(&self.right))
    }

    /// What the first columns of the right table's key are compared with, as `new` was given.
    #[must_use]
    pub fn compared(&self) -> &[Compared] {
        &self.compared
    }

    /// What a left row looks for in the right table's key. `column` gives the row's own.
    fn looks_for<'a>(
        &'a self,
        column: impl Fn(usize) -> ValueRef<'a> + Clone,
    ) -> impl Iterator<Item = ValueRef<'a>> + Clone {
        self.compared.iter().map(move |compared| match compared {
            Compared::Column(c) => column(*c),
            Compared::Constant(value) => value.as_ref(),
        })
    }

    /// What the last row of `part`, of the left table, looks for: no other's comes after it.
    fn last_of(&self, part: &Part) -> Vec<Value> {
        let last = part.runs.iter().map(|run| run.block.key(run.end - 1)).max();
        let last = last.expect("a part has rows");
        self.looks_for(|c| last.column(c)).map(Value::from).collect()
    }
}

/// An in-progress scan of two tables, joined.
pub struct JoinedScan {
    join: Arc<AsofJoin>,
    /// The fields to provide of a joined row.
    needed: Arc<[bool]>,
    left: MergedScan,
    right: MergedScan,
    /// The left's next part, until the right's rows for it are read.
    next: Option<Part>,
}

impl JoinedScan {
    #[must_use]
    pub fn new(join: Arc<AsofJoin>, needed: &[bool], left: MergedScan, right: MergedScan) -> Self {
        JoinedScan { join, needed: needed.into(), left, right, next: None }
    }

    /// What it has spent reading both tables' sstables so far.
    #[must_use]
    pub fn reads(&self) -> Reads {
        let mut reads = self.left.reads();
        reads += self.right.reads();
        reads
    }

    /// As `MergedScan::next_part`.
    ///
    /// # Errors
    /// As it.
    pub async fn next_part(&mut self, holding: bool) -> io::Result<Next> {
        if self.next.is_none() {
            match self.left.next_part(holding).await? {
                Next::Part(part) => self.next = Some(part),
                other => return Ok(other),
            }
        }
        let part = self.next.as_mut().expect("it was just set");
        let join = &self.join;
        let last = join.last_of(part);

        let right = &mut self.right;
        right.read_ahead();
        while let Some(source) = right.sources.get(right.next_to_open)
            && source.first_key.compare(last.iter().map(Value::as_ref)) != Ordering::Greater
        {
            if right.open.iter().map(Run::len).sum::<usize>() > PART_ROWS {
                let unread = source.first_key.prefix(join.compared.len());
                let before = part.split_before(|key| {
                    cmp_prefix(join.looks_for(|c| key.column(c)), unread) == Ordering::Less
                });
                if let Some(before) = before {
                    return Ok(Next::Part(self.joined(before)));
                }
                // Every row left is after these, and can only match the last.
                Latest::up_to(unread, true, &mut right.open);
            }
            if holding && matches!(source.reading, Reading::NotStarted(_)) {
                return Ok(Next::NoRoom);
            }
            right.open_next().await?;
        }
        let part = self.next.take().expect("it's there until now");
        Ok(Next::Part(self.joined(part)))
    }

    /// `part`, of the left table, with the right's rows it may match, which are all open.
    fn joined(&mut self, mut part: Part) -> Part {
        let last = self.join.last_of(&part);
        part.matches = Some(Box::new(Matches {
            latest: Latest::up_to(&last, self.join.strict, &mut self.right.open),
            join: Arc::clone(&self.join),
            needed: Arc::clone(&self.needed),
            found: Vec::new(),
            columns: vec![Vec::new(); self.join.fields.all.len()],
            deleted: Vec::new(),
            pointers: Pointers::default(),
        }));
        part
    }
}

/// A row of the right table: which of the runs it's in, and where in its block.
type Found = (usize, usize);

/// Finds the right table's latest row before each of the left's, in the left's order.
struct Latest {
    /// Each run's `next_row` is after the last one before the left's last row.
    runs: Vec<Run>,
    /// The latest live row before those, if there's one.
    found: Option<Found>,
    /// Each run's `next_row` before it last moved, and how far back `find` has looked.
    from: Vec<usize>,
    back: Vec<usize>,
}

impl Latest {
    /// Over `runs`, where no row before them can match.
    fn new(runs: Vec<Run>) -> Self {
        let n = runs.len();
        Latest { runs, found: None, from: vec![0; n], back: vec![0; n] }
    }

    /// Takes from `open` the rows that a part of the left table may match, whose last row looks for
    /// `last`, and leaves in it those that later parts may.
    fn up_to(last: &[Value], strict: bool, open: &mut Vec<Run>) -> Self {
        let starts: Vec<usize> = open.iter().map(|run| run.next_row).collect();
        let mut all = Latest::new(std::mem::take(open));
        let found = all.find(last.iter().map(Value::as_ref), strict);
        let runs = all.runs.iter().zip(&starts);
        let runs = runs.filter(|(run, start)| run.next_row > **start);
        let taken =
            runs.map(|(run, &start)| Run { next_row: start, end: run.next_row, ..run.clone() });
        let taken = Latest::new(taken.collect());

        // A later row of the left's matches the one found, or one after it.
        if let Some((r, row)) = found {
            let block = Arc::clone(&all.runs[r].block);
            let key = block.key(row);
            for (run, start) in all.runs.iter_mut().zip(starts) {
                run.next_row = first_not(&run.block, start, run.next_row, |other| other < key);
            }
        }
        all.runs.retain(|run| run.len() > 0);
        *open = all.runs;
        taken
    }

    /// The latest live row before `key`, what a left row looks for, or at it unless `strict`; `None`
    /// if there's none that's equal in all but the last. Keys must ascend from one call to the next.
    fn find<'k>(
        &mut self,
        key: impl Iterator<Item = ValueRef<'k>> + Clone,
        strict: bool,
    ) -> Option<Found> {
        let Latest { runs, found, from, back } = self;
        for ((run, from), back) in runs.iter_mut().zip(&mut *from).zip(&mut *back) {
            *from = run.next_row;
            run.next_row = first_not(&run.block, *from, run.end, |row| {
                let mut columns = row.values().zip(key.clone()).map(|(a, b)| a.cmp(&b));
                columns.find(|ordering| ordering.is_ne()).map_or(!strict, Ordering::is_lt)
            });
            *back = run.next_row;
        }

        // Of the rows just passed, the last that isn't deleted, looking back a key at a time: of
        // the runs that have it, the newest says. If they all are, it's still the one from before.
        loop {
            let mut last: Option<(KeyRef, usize)> = None;
            for (r, run) in runs.iter().enumerate().filter(|&(r, _)| back[r] > from[r]) {
                let key = run.block.key(back[r] - 1);
                let is_later = last.is_none_or(|(other, o)| {
                    key.cmp(&other).then(run.recency.cmp(&runs[o].recency)).is_gt()
                });
                if is_later {
                    last = Some((key, r));
                }
            }
            let Some((key, r)) = last else { break };
            let row = back[r] - 1;
            for (run, (back, from)) in runs.iter().zip(back.iter_mut().zip(from.iter())) {
                if *back > *from && run.block.key(*back - 1) == key {
                    *back -= 1;
                }
            }
            if !runs[r].block.is_deleted(row) {
                *found = Some((r, row));
                break;
            }
        }
        let equal = key.clone().count() - 1;
        found.filter(|&(r, row)| {
            runs[r].block.key(row).values().zip(key).take(equal).all(|(a, b)| a == b)
        })
    }
}

/// What a part of a joined scan matches its rows with.
pub(super) struct Matches {
    join: Arc<AsofJoin>,
    needed: Arc<[bool]>,
    latest: Latest,
    /// The last batch: each of its rows' match, and its columns.
    found: Vec<Option<Found>>,
    /// Each of the join's fields' values, but for those read where the left's are.
    columns: Vec<Vec<u8>>,
    deleted: Vec<u8>,
    pointers: Pointers,
}

impl Matches {
    /// Joins the `len` rows of a batch of the left table, which `left` lists the pointers of, as
    /// `jit::Batch` says.
    pub(super) fn join(&mut self, left: &[*const u8], len: usize) {
        let Matches { join, needed, latest, found, columns, deleted, pointers } = self;
        // Field `f` of the left's row `i`.
        let field = |f: usize, i: usize| {
            let size = join.fields.all[join.left[f]].size();
            // SAFETY: a batch's pointers are to its rows, or to each field's array and the deleted
            // flags, and stay valid until the next.
            unsafe {
                let at = match &join.left_layout {
                    Some(layout) => left[i].add(layout.offsets[f]),
                    None => left[1 + f].add(i * size),
                };
                slice::from_raw_parts(at, size)
            }
        };
        found.clear();
        deleted.clear();
        for i in 0..len {
            // SAFETY: as above.
            let is_deleted = join.left_layout.is_none() && unsafe { *left[0].add(i) } != 0;
            let row = if is_deleted {
                None
            } else {
                // SAFETY: the left's block checked its fields, which it keeps until the part drops.
                let column = |c| unsafe { field::read_ref(join.fields.all[c], field(c, i)) };
                latest.find(join.looks_for(column), join.strict)
            };
            let left_out = is_deleted || row.is_none() && join.unmatched.is_none();
            deleted.push(u8::from(left_out));
            found.push(row);
        }

        columns.iter_mut().for_each(Vec::clear);
        for (f, &c) in join.left.iter().enumerate().filter(|&(_, &c)| needed[c]) {
            if join.left_layout.is_some() {
                (0..len).for_each(|i| columns[c].extend_from_slice(field(f, i)));
            }
        }
        for (f, &c) in join.right.iter().enumerate().filter(|&(_, &c)| needed[c]) {
            // A flag, after the columns, is true for no match.
            let is_flag = c >= join.fields.columns().len();
            let none = if is_flag { vec![1] } else { vec![0; join.fields.all[c].size()] };
            for row in &*found {
                let value = row.map(|(r, row)| latest.runs[r].block.field(row, f));
                let value = value.map(|value| value.expect("the fields needed are read"));
                columns[c].extend_from_slice(value.unwrap_or(&none));
            }
        }
        if let Some(c) = join.unmatched {
            columns[c].extend(found.iter().map(|row| u8::from(row.is_none())));
        }

        pointers.0.clear();
        pointers.0.push(deleted.as_ptr());
        pointers.0.extend(columns.iter().map(Vec::as_ptr));
        if join.left_layout.is_none() {
            for (f, &c) in join.left.iter().enumerate() {
                pointers.0[1 + c] = left[1 + f];
            }
        }
    }

    /// The batch `join` last made.
    pub(super) fn batch(&self) -> Batch<'_> {
        Batch::Columns { pointers: &self.pointers.0, len: self.found.len() }
    }
}
