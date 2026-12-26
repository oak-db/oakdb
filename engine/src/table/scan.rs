//! Merging a table's sstables and memtables into rows in ascending key order. `MergedScan` reads
//! them, and cuts them into parts by key. Each `Part` then merges its own rows, a batch at a time:
//! as pointers into their blocks, or as a run of a columnar block's rows. `asof` scans two tables
//! joined.

mod asof;

pub use asof::{AsofJoin, JoinedScan};

use super::block::{Block, KeyRef};
use super::cache::Reservation;
use super::store::TableStore;
use super::{ColumnRange, KeyRange, Memtable, Ranges};
use crate::jit::Batch;
use asof::Matches;
use language::schema::Storage;
use language::value::Value;
use std::cmp::Ordering;
use std::io;
use std::ops::{AddAssign, Range};
use std::sync::Arc;
use std::time::{Duration, Instant};
use storage::key::Bound;
use storage::manifest::SSTableEntry;
use tokio::runtime::Handle;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinHandle;

/// One source of a scan: an sstable or a memtable.
struct Source {
    recency: usize,
    /// Its first key, as the manifest stores it (see `storage::key`).
    first_key: Bound,
    reading: Reading,
}

/// How far the scan is with an sstable.
enum Reading {
    NotStarted(SSTableEntry),
    Started(ReadTask),
    /// Read, or a memtable: its block, until the scan reaches it.
    Done(Option<Block>),
}

/// A task reading an sstable, cancelled if it's dropped before it's done.
struct ReadTask(JoinHandle<io::Result<(Block, Reads)>>);

impl Drop for ReadTask {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Rows of a block still to merge, in key order.
#[derive(Clone)]
struct Run {
    recency: usize,
    block: Arc<Block>,
    /// The next row.
    next_row: usize,
    /// The row after the last.
    end: usize,
}

impl Run {
    fn len(&self) -> usize {
        self.end - self.next_row
    }

    /// The next row's key. Only called on a run that still has rows.
    fn front_key(&self) -> KeyRef<'_> {
        self.block.key(self.next_row)
    }

    /// Takes out the rows before `end`, as a run of their own. `None` if there are none.
    fn take_until(&mut self, end: usize) -> Option<Run> {
        if end <= self.next_row {
            return None;
        }
        let taken = Run { end, ..self.clone() };
        self.next_row = end;
        Some(taken)
    }
}

/// What the compiled loop reads a batch from: pointers into a part's blocks.
#[derive(Debug, Default)]
struct Pointers(Vec<*const u8>);

// SAFETY: what they point to is never written once loaded, and they're only read on whichever
// thread holds the part they point into.
unsafe impl Send for Pointers {}
// SAFETY: as above; sharing them shares nothing that's written.
unsafe impl Sync for Pointers {}

/// A run of a columnar block's rows this long or longer is handed to the compiled loop where it is.
/// A shorter one, as sources that interleave make, is copied out instead, to share a batch with its
/// neighbours rather than cost a call of the loop each.
const MIN_COLUMN_RUN: usize = 64;

/// About how many rows a part has, if the table has enough.
const PART_ROWS: usize = 100_000;

/// What a scan spent reading sstables.
#[derive(Debug, Default, Clone, Copy)]
pub struct Reads {
    pub sstables: usize,
    /// Sstables not read, as they hold nothing in the scan's `Ranges`.
    pub skipped: usize,
    /// How many sections those were, how many of them were in the cache, and the bytes of those.
    pub sections: usize,
    pub cached: usize,
    pub cached_size: usize,
    /// Bytes fetched from storage, as they're stored.
    pub fetched: usize,
    /// The same bytes, decompressed.
    pub decompressed: usize,
    /// Waiting for the storage, or for another query fetching the same. Each sstable's, added up,
    /// though they're read at once; so are `decompress` and `load`.
    pub fetch: Duration,
    pub decompress: Duration,
    /// Checking each block and pointing its strings at their text.
    pub load: Duration,
    /// How long the scan waited for sstables it had reached.
    pub wait: Duration,
}

impl AddAssign for Reads {
    fn add_assign(&mut self, other: Reads) {
        self.sstables += other.sstables;
        self.skipped += other.skipped;
        self.sections += other.sections;
        self.cached += other.cached;
        self.cached_size += other.cached_size;
        self.fetched += other.fetched;
        self.decompressed += other.decompressed;
        self.fetch += other.fetch;
        self.decompress += other.decompress;
        self.load += other.load;
        self.wait += other.wait;
    }
}

/// An in-progress scan from `TableStore::scan_merged`. It reads the sstables, and cuts what they and
/// the memtables hold into `Part`s.
pub struct MergedScan {
    store: Arc<TableStore>,
    /// Every source, sorted by `first_key`.
    sources: Vec<Source>,
    /// The first source the scan hasn't reached.
    next_to_open: usize,
    /// The first source that `read_ahead` hasn't got to.
    next_to_read: usize,
    /// A permit per sstable this may read at once.
    readers: Arc<Semaphore>,
    /// What no part has yet of the sources reached.
    open: Vec<Run>,
    /// The columns to read from each sstable: those asked for, and the key.
    needed: Arc<[bool]>,
    /// The keys to return (see `rows_in`).
    range: KeyRange,
    reads: Reads,
}

/// What a query reads: a table's rows, or two's, joined.
pub enum Scan {
    Table(Box<MergedScan>),
    Joined(Box<JoinedScan>),
}

impl Scan {
    /// As `MergedScan::next_part`.
    ///
    /// # Errors
    /// As it.
    pub async fn next_part(&mut self, holding: bool) -> io::Result<Next> {
        match self {
            Scan::Table(scan) => scan.next_part(holding).await,
            Scan::Joined(scan) => scan.next_part(holding).await,
        }
    }

    /// What it has spent reading sstables so far.
    #[must_use]
    pub fn reads(&self) -> Reads {
        match self {
            Scan::Table(scan) => scan.reads(),
            Scan::Joined(scan) => scan.reads(),
        }
    }
}

/// What comes next in a scan.
pub enum Next {
    Part(Part),
    /// The cache has no room for the next sstable until an earlier part is dropped.
    NoRoom,
    End,
}

impl MergedScan {
    /// A scan over `sstables`, listed in flush order, and `memtables`, oldest first, reading the
    /// fields `needed` marks, of what's in `ranges`. Starts reading the first sstables.
    pub(super) fn new(
        store: Arc<TableStore>,
        sstables: Vec<SSTableEntry>,
        memtables: &[Arc<Memtable>],
        needed: &[bool],
        ranges: &Ranges,
    ) -> Self {
        let (sources, skipped) = sources(&store, sstables, memtables, ranges);
        // The merge itself reads the key.
        let mut needed = needed.to_vec();
        for &c in store.schema().key() {
            needed[c] = true;
        }

        let mut scan = MergedScan {
            store,
            sources,
            next_to_open: 0,
            next_to_read: 0,
            readers: Arc::new(Semaphore::new(Handle::current().metrics().num_workers())),
            open: Vec::new(),
            needed: needed.into(),
            range: ranges.keys.clone(),
            reads: Reads { skipped, ..Reads::default() },
        };
        scan.read_ahead();
        scan
    }

    /// Starts reading the next sstables the scan will reach: one per core at once, and only those
    /// that fit in the cache with all that queries are using.
    fn read_ahead(&mut self) {
        while let Some(source) = self.sources.get(self.next_to_read) {
            if let Reading::NotStarted(entry) = &source.reading {
                let Ok(reader) = Arc::clone(&self.readers).try_acquire_owned() else {
                    return;
                };
                let size = entry.size(&self.needed);
                let Some(reserved) = self.store.cache().try_reserve(size) else {
                    return;
                };
                self.start_reading(self.next_to_read, reserved, Some(reader));
            }
            self.next_to_read += 1;
        }
    }

    /// Starts reading source `i`'s sstable in a task, if it hasn't been, with its room in the cache
    /// `reserved`. The task holds `reader` until it's done.
    fn start_reading(
        &mut self,
        i: usize,
        reserved: Reservation,
        reader: Option<OwnedSemaphorePermit>,
    ) {
        let reading = &mut self.sources[i].reading;
        let Reading::NotStarted(entry) = reading else {
            return;
        };
        let (entry, store, needed) =
            (entry.clone(), Arc::clone(&self.store), Arc::clone(&self.needed));
        *reading = Reading::Started(ReadTask(tokio::spawn(async move {
            let _reader = reader;
            let (block, reads) = store.read_sstable(&entry, &needed).await?;
            Ok((block.reserving(reserved), reads))
        })));
    }

    /// The block of source `i`, which the scan has reached, once it's read.
    async fn finish_reading(&mut self, i: usize) -> io::Result<Block> {
        if let Reading::NotStarted(entry) = &self.sources[i].reading {
            // There was no room to read it ahead, but the scan can't go on without it.
            let reserved = self.store.cache().reserve(entry.size(&self.needed));
            self.start_reading(i, reserved, None);
        }
        self.next_to_read = self.next_to_read.max(i + 1);
        match &mut self.sources[i].reading {
            Reading::Started(task) => {
                let waiting = Instant::now();
                // The task stays in its place until it's done, for another call to wait for.
                let read = (&mut task.0).await;
                self.sources[i].reading = Reading::Done(None);
                let (block, reads) = read.map_err(io::Error::other)??;
                self.reads += reads;
                self.reads.wait += waiting.elapsed();
                self.read_ahead();
                Ok(block)
            }
            Reading::Done(block) => Ok(block.take().expect("a source is reached once")),
            Reading::NotStarted(_) => unreachable!("it was just started"),
        }
    }

    /// Opens the next source, once it's read.
    async fn open_next(&mut self) -> io::Result<()> {
        let i = self.next_to_open;
        let block = self.finish_reading(i).await?;
        self.next_to_open += 1;
        let rows = rows_in(&block, &self.range);
        // It may have no row in the range (e.g. keys 5 and 20 for [10, 12]).
        if !rows.is_empty() {
            let recency = self.sources[i].recency;
            let block = Arc::new(block);
            self.open.push(Run { recency, block, next_row: rows.start, end: rows.end });
        }
        Ok(())
    }

    /// What the scan has spent reading sstables so far.
    #[must_use]
    pub fn reads(&self) -> Reads {
        self.reads
    }

    /// The next part of the scan, in key order. If `holding`, the caller still has earlier parts,
    /// and gets `NoRoom` rather than an sstable that the cache has no room for.
    ///
    /// A part ends before the first key of the next sstable that isn't open, or sooner, to have
    /// about `PART_ROWS` rows. Only the table's contents decide where, so the same query cuts the
    /// same parts each time.
    ///
    /// Nothing is lost if it's dropped before it's done: the next call goes on from there.
    ///
    /// # Errors
    /// If an sstable can't be fetched or loaded.
    pub async fn next_part(&mut self, holding: bool) -> io::Result<Next> {
        self.read_ahead();
        while self.reaches_next() {
            let next = &self.sources[self.next_to_open].reading;
            if holding && matches!(next, Reading::NotStarted(_)) {
                return Ok(Next::NoRoom);
            }
            self.open_next().await?;
        }
        if self.open.is_empty() {
            return Ok(Next::End);
        }

        // Where each run ends: before the next source's first key, which a row may tie with.
        let next = self.sources.get(self.next_to_open).map(|source| &source.first_key);
        let before_next =
            |key: KeyRef| next.is_none_or(|n| n.compare(key.values()) == Ordering::Greater);
        let end = |run: &Run| first_not(&run.block, run.next_row, run.end, before_next);
        let mut ends: Vec<usize> = self.open.iter().map(end).collect();

        let len = |(run, &end): (&Run, &usize)| end - run.next_row;
        let rows: usize = self.open.iter().zip(&ends).map(len).sum();
        if rows > PART_ROWS {
            // Cut at a key of the longest run, as far into it as the part is into all the rows.
            let longest = self.open.iter().zip(&ends).max_by_key(|&run| len(run));
            let (longest, end) = longest.expect("a run is open");
            let ahead = (end - longest.next_row) * PART_ROWS / rows;
            let cut = longest.block.key(longest.next_row + ahead.max(1));
            for (run, end) in self.open.iter().zip(&mut ends) {
                *end = first_not(&run.block, run.next_row, *end, |key| key < cut);
            }
        }

        let mut runs = Vec::new();
        for (run, end) in self.open.iter_mut().zip(ends) {
            runs.extend(run.take_until(end));
        }
        self.open.retain(|run| run.len() > 0);
        let columnar = self.store.schema().storage() == Storage::Columnar;
        Ok(Next::Part(Part::new(runs, Arc::clone(&self.needed), columnar)))
    }

    /// Whether the next source may have a row that comes before one of the open ones, or none is.
    fn reaches_next(&self) -> bool {
        let Some(next) = self.sources.get(self.next_to_open) else {
            return false;
        };
        let smallest = self.open.iter().map(Run::front_key).min();
        smallest.is_none_or(|key| next.first_key.compare(key.values()) != Ordering::Greater)
    }
}
/// The rows of a scan in a range of keys that no other part has any of. Rows come out of
/// `next_batch` a batch at a time, in ascending key order: as pointers to rows laid out as
/// `TableStore::layout`, or, for a columnar table, as runs of columns.
pub struct Part {
    /// The part's rows of each source. Their blocks stay until the part is dropped, as batches point
    /// into them.
    runs: Vec<Run>,
    /// Whether batches are runs of columns: the table is columnar.
    columnar: bool,
    /// The fields read.
    needed: Arc<[bool]>,
    /// The last batch: pointers to its rows, or to the columns of a run of `run_len` rows, as
    /// `jit::Batch` lists them.
    pointers: Pointers,
    run_len: usize,
    /// How many rows the last batch has, less a run's tombstones.
    live: usize,
    /// The short runs copied out for a batch of columns: each field's values, and as many deleted
    /// flags, all unset.
    gathered: Vec<Vec<u8>>,
    gathered_deleted: Vec<u8>,
    /// In a joined scan, what its rows are matched with.
    matches: Option<Box<Matches>>,
}

impl Part {
    fn new(runs: Vec<Run>, needed: Arc<[bool]>, columnar: bool) -> Self {
        Part {
            runs,
            columnar,
            pointers: Pointers::default(),
            run_len: 0,
            live: 0,
            gathered: vec![Vec::new(); needed.len()],
            gathered_deleted: Vec::new(),
            matches: None,
            needed,
        }
    }

    /// Takes out the rows whose keys come before `prefix`, a key's first columns, as a part of
    /// their own. `None` if there are none.
    fn split_before(&mut self, prefix: &[Value]) -> Option<Part> {
        let mut before = Vec::new();
        for run in &mut self.runs {
            let end = first_not(&run.block, run.next_row, run.end, |key| {
                key.cmp_prefix(prefix) == Ordering::Less
            });
            before.extend(run.take_until(end));
        }
        self.runs.retain(|run| run.len() > 0);
        let split = !before.is_empty();
        split.then(|| Part::new(before, Arc::clone(&self.needed), self.columnar))
    }

    /// Merges the next batch, of at most `max` rows, and joins it in a joined scan, for `batch` to
    /// return. Returns `false` once the part has run out. A batch stays valid until the next call,
    /// and any string in it until the part is dropped.
    pub fn next_batch(&mut self, max: usize) -> bool {
        let more = self.merge_batch(max);
        if let Some(matches) = &mut self.matches
            && more
        {
            let len = if self.columnar { self.run_len } else { self.pointers.0.len() };
            matches.join(&self.pointers.0, len);
        }
        more
    }

    /// Merges the next batch, of at most `max` rows. Returns `false` once the part has run out.
    ///
    /// Rows are taken a run at a time: once a source holds the smallest key, every row of its that
    /// comes before any other source's next key is taken without looking at the other sources
    /// again. Sources that barely overlap, as flushes of ever later times do, are then merged in a
    /// few runs rather than row by row.
    ///
    /// For a columnar table, a long run of a block held as columns is a batch by itself, read where
    /// it is; shorter runs are copied out into a batch together.
    fn merge_batch(&mut self, max: usize) -> bool {
        self.pointers.0.clear();
        self.gathered.iter_mut().for_each(Vec::clear);
        self.live = 0;
        while self.live < max {
            let (Some(newest), runner_up) = self.smallest_newest() else {
                break;
            };
            let rows = self.rows_before(newest, runner_up, max - self.live);
            let run = &mut self.runs[newest];
            if !self.columnar {
                run.block.push_row_pointers(rows.clone(), &mut self.pointers.0);
                self.live = self.pointers.0.len();
            } else if rows.len() < MIN_COLUMN_RUN {
                self.live += run.block.gather(rows.clone(), &self.needed, &mut self.gathered);
            } else if self.live == 0 {
                run.block.column_run(rows.clone(), &mut self.pointers.0);
                self.run_len = rows.len();
                self.live = rows.len() - run.block.tombstones_in(rows.clone());
                run.next_row = rows.end;
                return true;
            } else {
                // The rows gathered so far go first; the run is found again next time.
                break;
            }
            run.next_row = rows.end;
        }
        if self.columnar {
            // The gathered columns won't move now, so they can be pointed to.
            self.run_len = self.live;
            self.gathered_deleted.resize(self.live, 0);
            self.pointers.0.push(self.gathered_deleted.as_ptr());
            self.pointers.0.extend(self.gathered.iter().map(Vec::as_ptr));
        }
        self.live > 0
    }

    /// The batch the last `next_batch` merged, and how many rows it has that aren't tombstones.
    #[must_use]
    pub fn batch(&self) -> (Batch<'_>, usize) {
        let batch = if let Some(matches) = &self.matches {
            matches.batch()
        } else if self.columnar {
            Batch::Columns { pointers: &self.pointers.0, len: self.run_len }
        } else {
            Batch::Rows(&self.pointers.0)
        };
        (batch, self.live)
    }

    /// In a single pass over the runs, finds the most recent source holding the smallest key,
    /// dropping the older versions of that key. Also returns the runner-up: the source holding the
    /// next key after it.
    fn smallest_newest(&mut self) -> (Option<usize>, Option<usize>) {
        let (mut smallest, mut runner_up) = (None, None);
        for i in 0..self.runs.len() {
            if self.runs[i].len() > 0 {
                self.consider(i, &mut smallest, &mut runner_up);
            }
        }
        (smallest, runner_up)
    }

    /// Takes run `i`, which has rows, into the `smallest` and `runner_up` so far. Of two with the
    /// same key, the newer is the smallest, and the older's key is dropped.
    fn consider(&mut self, i: usize, smallest: &mut Option<usize>, runner_up: &mut Option<usize>) {
        let Some(s) = *smallest else {
            *smallest = Some(i);
            return;
        };
        match self.runs[i].front_key().cmp(&self.runs[s].front_key()) {
            Ordering::Greater => *runner_up = self.nearer(*runner_up, i),
            Ordering::Equal => {
                let (newer, older) =
                    if self.runs[i].recency > self.runs[s].recency { (i, s) } else { (s, i) };
                self.runs[older].next_row += 1;
                *smallest = Some(newer);
                *runner_up = self.nearer(*runner_up, older);
            }
            // The smallest so far came before every other source seen.
            Ordering::Less => {
                *smallest = Some(i);
                *runner_up = Some(s);
            }
        }
    }

    /// Whichever of the runner-up so far and run `i` holds the smaller front key; `i` may have run
    /// out.
    fn nearer(&self, runner_up: Option<usize>, i: usize) -> Option<usize> {
        if self.runs[i].len() == 0 {
            return runner_up;
        }
        match runner_up {
            Some(r) if self.runs[r].front_key() <= self.runs[i].front_key() => Some(r),
            _ => Some(i),
        }
    }

    /// The rows of run `i`, which holds the smallest key, alone, before the runner-up's front key:
    /// at most `max`.
    fn rows_before(&self, i: usize, runner_up: Option<usize>, max: usize) -> Range<usize> {
        let run = &self.runs[i];
        let limit = run.end.min(run.next_row + max);
        let end = match runner_up {
            // The front row is among them: its key is the smallest.
            Some(r) => {
                let next = self.runs[r].front_key();
                first_not(&run.block, run.next_row + 1, limit, |key| key < next)
            }
            None => limit,
        };
        run.next_row..end
    }
}

/// The sources of a scan of what's in `ranges`, sorted by `first_key`, and how many sstables it
/// skips as holding none of it. A source's recency is its position in flush order; the memtables,
/// oldest first, come after every sstable.
///
/// An sstable is skipped if its keys miss the key range, or its min and max miss a key column's
/// range. That's always safe: a row that one of its rows or tombstones hides has the same key, and
/// misses the range too. If they miss only another column's range, it's skipped only when no older
/// sstable that's read may share a key with it: it may hold a row's newer version or tombstone, and
/// skipping it would bring the old row back. Memtables are newer than every sstable, so this never
/// concerns them.
fn sources(
    store: &TableStore,
    sstables: Vec<SSTableEntry>,
    memtables: &[Arc<Memtable>],
    ranges: &Ranges,
) -> (Vec<Source>, usize) {
    // A filter that's never true reads nothing: no sstable, not even a snapshot of a memtable.
    let KeyRange::Within { low, high } = &ranges.keys else {
        return (Vec::new(), sstables.len());
    };
    let schema = store.schema();
    // Whether any key from `first` to `last` may be in the range. Each compares only in the
    // columns both it and the range's bound have, so a tie may overlap.
    let overlaps = |first: &Bound, last: &Bound| {
        last.compare(low.iter().map(Value::as_ref)) != Ordering::Less
            && first.compare(high.iter().map(Value::as_ref)) != Ordering::Greater
    };
    let mut is_key = vec![false; ranges.columns.len()];
    for &c in schema.key() {
        is_key[c] = true;
    }
    let flushed = sstables.len();
    let mut sources = Vec::with_capacity(flushed + memtables.len());
    // The first and last keys of the sstables read so far. In flush order, they're all older
    // than the next; one that's skipped returns no rows, so hiding its rows does no harm.
    let mut read: Vec<(Bound, Bound)> = Vec::new();
    for (recency, entry) in sstables.into_iter().enumerate() {
        let (first, last) = (&entry.first_key, &entry.last_key);
        let misses = |c: usize| {
            let range @ ColumnRange { low, high } = &ranges.columns[c];
            match &entry.min_max[c] {
                Some(min_max) => min_max.misses(low.as_ref(), high.as_ref()),
                // It holds no value of the column, so none in any range.
                None => range.is_bounded(),
            }
        };
        let misses_key = (0..is_key.len()).any(|c| is_key[c] && misses(c));
        let misses_other = (0..is_key.len()).any(|c| !is_key[c] && misses(c));
        // Neither ends before the other starts.
        let shares_keys = || read.iter().any(|(f, l)| !l.before(first) && !last.before(f));
        if !overlaps(first, last) || misses_key || misses_other && !shares_keys() {
            continue;
        }
        read.push((first.clone(), last.clone()));
        sources.push(Source {
            recency,
            first_key: first.clone(),
            reading: Reading::NotStarted(entry),
        });
    }
    let skipped = flushed - read.len();
    for (i, memtable) in memtables.iter().enumerate() {
        let memtable = memtable.snapshot();
        // Laying out a block of every entry is only worth it if some key is in the range.
        if let (Some((first, _)), Some((last, _))) = (memtable.first(), memtable.last())
            && !overlaps(
                &Bound::of(first.iter().map(Value::as_ref)),
                &Bound::of(last.iter().map(Value::as_ref)),
            )
        {
            continue;
        }
        let block = Block::from_memtable(memtable, store.layout(), schema);
        let rows = rows_in(&block, &ranges.keys);
        if rows.is_empty() {
            continue;
        }
        sources.push(Source {
            recency: flushed + i,
            first_key: Bound::of(block.key(rows.start).values()),
            reading: Reading::Done(Some(block)),
        });
    }
    sources.sort_by(|a, b| a.first_key.cmp(&b.first_key));
    (sources, skipped)
}

/// The rows of `block` whose keys are in `range`.
///
/// Two galloping searches (see `first_not`): `start` from the first row, then `end` from `start`.
/// Each costs O(1) when its bound is past the last row, which it checks first, or at the row it
/// starts from, its first probe; otherwise O(log k), for a bound k rows from where it starts.
fn rows_in(block: &Block, range: &KeyRange) -> Range<usize> {
    let KeyRange::Within { low, high } = range else {
        return 0..0;
    };
    // A key is before a bound if it is in the columns the bound has; it's within the upper bound
    // if it's before it or ties with it there.
    let start = first_not(block, 0, block.len(), |key| key.cmp_prefix(low) == Ordering::Less);
    let end = if high.is_empty() {
        block.len()
    } else {
        first_not(block, start, block.len(), |key| key.cmp_prefix(high) != Ordering::Greater)
    };
    start..end
}

/// The first of `block`'s rows `from..to` whose key isn't `before`, or `to` if they all are.
/// The keys ascend, and `before` holds for every key up to some point, and none after it: as `key <
/// bound` does.
///
/// It looks 1, 2, 4... rows ahead until `before` stops holding, then halves back to where it did,
/// so a short run costs a comparison or two and a long one far fewer than its rows. A run that
/// takes all the rows, the usual case for sources that don't overlap, costs one.
fn first_not(
    block: &Block,
    from: usize,
    to: usize,
    mut before: impl FnMut(KeyRef) -> bool,
) -> usize {
    let mut is_before = |row| before(block.key(row));
    if from == to || is_before(to - 1) {
        return to;
    }
    // `before` holds for every row before `low`, and not for row `high`.
    let (mut low, mut high) = (from, to - 1);
    let mut step = 1;
    while low + step - 1 < high {
        let probe = low + step - 1;
        if is_before(probe) {
            low = probe + 1;
            step *= 2;
        } else {
            high = probe;
        }
    }
    while low < high {
        let middle = low + (high - low) / 2;
        if is_before(middle) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low
}
