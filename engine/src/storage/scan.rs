//! Merging a table's sstables and memtables into one ascending-key stream of rows, a batch at a
//! time: as pointers into their blocks, or as a run of a columnar block's rows.

use super::block::{Block, KeyRef};
use super::cache::Reservation;
use super::key::Bound;
use super::min_max;
use super::table::{SSTableEntry, TableStore};
use super::{KeyRange, Memtable, Ranges, Storage};
use crate::jit::Batch;
use crate::row::Value;
use std::cmp::Ordering;
use std::io;
use std::ops::{AddAssign, Range};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::runtime::Handle;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinHandle;

/// One source in a merge: an sstable or a memtable.
struct Source {
    recency: usize,
    /// Its first key, as the manifest stores it (see `key::Bound`).
    first_key: Bound,
    reading: Reading,
    /// The rows, once the scan has reached them.
    block: Option<Block>,
    /// The block's next row.
    next_row: usize,
    /// The row after the block's last row in the scan's range.
    end: usize,
}

/// How far the scan is with an sstable.
enum Reading {
    NotStarted(SSTableEntry),
    Started(ReadTask),
    /// The scan has reached it. Always so for a memtable.
    Reached,
}

/// A task reading an sstable, cancelled if it's dropped before it's done.
struct ReadTask(JoinHandle<io::Result<(Block, Reads)>>);

impl Drop for ReadTask {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl Source {
    fn has_rows(&self) -> bool {
        self.block.is_some() && self.next_row < self.end
    }

    /// The next row's key. Only called on a source that still has rows.
    fn front_key(&self) -> KeyRef<'_> {
        self.block.as_ref().expect("a source with rows has a block").key(self.next_row)
    }
}

/// What the compiled loop reads a batch from: pointers into a scan's blocks.
#[derive(Debug, Default)]
struct Pointers(Vec<*const u8>);

// SAFETY: what they point to is never written once loaded, and they're only read on whichever
// thread holds the scan they point into.
unsafe impl Send for Pointers {}
// SAFETY: as above; sharing them shares nothing that's written.
unsafe impl Sync for Pointers {}

/// A run of a columnar block's rows this long or longer is handed to the compiled loop where it is.
/// A shorter one, as sources that interleave make, is copied out instead, to share a batch with its
/// neighbours rather than cost a call of the loop each.
const MIN_COLUMN_RUN: usize = 64;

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
    /// Compressed bytes fetched from S3.
    pub fetched: usize,
    /// The same bytes, decompressed.
    pub decompressed: usize,
    /// Waiting for S3, or for another query fetching the same. Each sstable's, added up, though
    /// they're read at once; so are `decompress` and `load`.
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

/// An in-progress scan from `TableStore::scan_merged`. Rows come out of `next_batch` a batch at a
/// time, in ascending key order: as pointers to rows laid out as `TableStore::layout`, or, for a
/// columnar table, as runs of columns.
pub struct MergedScan {
    store: Arc<TableStore>,
    /// Every source, sorted by `first_key`. The window `first_open..next_to_open` holds the open
    /// ones: those before it have run out and those after it haven't been reached yet.
    sources: Vec<Source>,
    first_open: usize,
    next_to_open: usize,
    /// The first source that `read_ahead` hasn't got to.
    next_to_read: usize,
    /// A permit per sstable this may read at once.
    readers: Arc<Semaphore>,
    /// Blocks that ran out during the last batch. It may still point into them, so they're freed
    /// when the next batch starts.
    finished: Vec<Block>,
    /// Whether batches are runs of columns: the table is columnar.
    columnar: bool,
    /// The last batch: pointers to its rows, or to the columns of a run of `run_len` rows, as
    /// `jit::Batch` lists them.
    pointers: Pointers,
    run_len: usize,
    /// How many rows the last batch has, less a run's tombstones.
    live: usize,
    /// The short runs copied out for a batch of columns: each column's fields, and as many deleted
    /// flags, all unset.
    gathered: Vec<Vec<u8>>,
    gathered_deleted: Vec<u8>,
    /// The columns to read from each sstable: those asked for, and the key.
    needed: Arc<[bool]>,
    /// The keys to return (see `rows_in`).
    range: KeyRange,
    reads: Reads,
}

impl MergedScan {
    /// A scan over `sstables`, listed in flush order, and `memtables`, oldest first, reading the
    /// columns `needed` marks, of what's in `ranges`. Starts reading the first sstables.
    pub(super) fn new(
        store: Arc<TableStore>,
        sstables: Vec<SSTableEntry>,
        memtables: &[Arc<Memtable>],
        needed: &[bool],
        ranges: &Ranges,
    ) -> Self {
        let schema = store.schema();
        let columnar = schema.storage() == Storage::Columnar;
        let (sources, skipped) = sources(&store, sstables, memtables, ranges);
        // The merge itself reads the key.
        let mut needed = needed.to_vec();
        for &c in schema.key() {
            needed[c] = true;
        }

        let gathered = vec![Vec::new(); schema.columns().len()];

        let mut scan = MergedScan {
            store,
            sources,
            first_open: 0,
            next_to_open: 0,
            next_to_read: 0,
            readers: Arc::new(Semaphore::new(Handle::current().metrics().num_workers())),
            finished: Vec::new(),
            columnar,
            pointers: Pointers::default(),
            run_len: 0,
            live: 0,
            gathered,
            gathered_deleted: Vec::new(),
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

    /// The block of source `i`'s sstable, which the scan has reached, once it's read. `None` if it's
    /// a memtable.
    async fn finish_reading(&mut self, i: usize) -> io::Result<Option<Block>> {
        if let Reading::NotStarted(entry) = &self.sources[i].reading {
            // There was no room to read it ahead, but the scan can't go on without it.
            let reserved = self.store.cache().reserve(entry.size(&self.needed));
            self.start_reading(i, reserved, None);
        }
        self.next_to_read = self.next_to_read.max(i + 1);
        let Reading::Started(mut task) =
            std::mem::replace(&mut self.sources[i].reading, Reading::Reached)
        else {
            return Ok(None);
        };
        let waiting = Instant::now();
        let (block, reads) = (&mut task.0).await.map_err(io::Error::other)??;
        self.reads += reads;
        self.reads.wait += waiting.elapsed();
        self.read_ahead();
        Ok(Some(block))
    }

    /// What the scan has spent reading sstables so far.
    #[must_use]
    pub fn reads(&self) -> Reads {
        self.reads
    }

    /// Scans the next batch, of at most `max` rows, for `batch` to return. Returns `false` once the
    /// scan has run out. A batch stays valid, and so does any string in it, until the next call or
    /// the scan's end.
    ///
    /// Rows are taken a run at a time: once a source holds the smallest key, every row of its that
    /// comes before any other source's next key is taken without looking at the other sources
    /// again. Sources that barely overlap, as flushes of ever later times do, are then merged in a
    /// few runs rather than row by row.
    ///
    /// For a columnar table, a long run of a block held as columns is a batch by itself, read where
    /// it is; shorter runs are copied out into a batch together.
    ///
    /// # Errors
    /// If an sstable can't be fetched or loaded.
    ///
    /// # Panics
    /// Never: the source it takes rows from has a block.
    pub async fn next_batch(&mut self, max: usize) -> io::Result<bool> {
        self.finished.clear();
        self.pointers.0.clear();
        self.gathered.iter_mut().for_each(Vec::clear);
        self.live = 0;
        self.read_ahead();
        while self.live < max {
            let (mut smallest, mut runner_up) = self.smallest_newest();
            self.open_reached(&mut smallest, &mut runner_up).await?;
            let Some(newest) = smallest else {
                break;
            };
            let run = self.run(newest, runner_up, max - self.live);
            let block =
                self.sources[newest].block.as_ref().expect("a source with rows has a block");
            if !self.columnar {
                block.push_row_pointers(run.clone(), &mut self.pointers.0);
                self.live = self.pointers.0.len();
            } else if run.len() < MIN_COLUMN_RUN {
                self.live += block.gather(run.clone(), &self.needed, &mut self.gathered);
            } else if self.live == 0 {
                block.column_run(run.clone(), &mut self.pointers.0);
                self.run_len = run.len();
                self.live = run.len() - block.tombstones_in(run.clone());
                self.advance(newest, run.end);
                return Ok(true);
            } else {
                // The rows gathered so far go first; the run is found again next time.
                break;
            }
            self.advance(newest, run.end);
        }
        if self.columnar {
            // The gathered columns won't move now, so they can be pointed to.
            self.run_len = self.live;
            self.gathered_deleted.resize(self.live, 0);
            self.pointers.0.push(self.gathered_deleted.as_ptr());
            self.pointers.0.extend(self.gathered.iter().map(Vec::as_ptr));
        }
        Ok(self.live > 0)
    }

    /// The batch the last `next_batch` scanned, and how many rows it has that aren't tombstones.
    #[must_use]
    pub fn batch(&self) -> (Batch<'_>, usize) {
        let batch = if self.columnar {
            Batch::Columns { pointers: &self.pointers.0, len: self.run_len }
        } else {
            Batch::Rows(&self.pointers.0)
        };
        (batch, self.live)
    }

    /// In a single pass over the window, finds the most recent source holding the smallest key,
    /// dropping the older versions of that key. Also returns the runner-up: the source holding the
    /// next key after it.
    fn smallest_newest(&mut self) -> (Option<usize>, Option<usize>) {
        let (mut smallest, mut runner_up) = (None, None);
        for i in self.first_open..self.next_to_open {
            if self.sources[i].has_rows() {
                self.consider(i, &mut smallest, &mut runner_up);
            }
        }
        (smallest, runner_up)
    }

    /// Takes source `i`, which has rows, into the `smallest` and `runner_up` so far. Of two with the
    /// same key, the newer is the smallest, and the older's key is dropped.
    fn consider(&mut self, i: usize, smallest: &mut Option<usize>, runner_up: &mut Option<usize>) {
        let Some(s) = *smallest else {
            *smallest = Some(i);
            return;
        };
        match self.sources[i].front_key().cmp(&self.sources[s].front_key()) {
            Ordering::Greater => *runner_up = self.nearer(*runner_up, i),
            Ordering::Equal => {
                let (newer, older) = self.keep_newer(i, s);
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

    /// Opens each sstable whose range has started by `smallest`'s key, widening the window. A newly
    /// opened source starts at its first key in the scan's range, which isn't before its `first_key`,
    /// so it may beat `smallest`, tie with it, or come after it.
    async fn open_reached(
        &mut self,
        smallest: &mut Option<usize>,
        runner_up: &mut Option<usize>,
    ) -> io::Result<()> {
        while let Some(source) = self.sources.get(self.next_to_open)
            && smallest.is_none_or(|s| {
                source.first_key.compare(self.sources[s].front_key().values()) != Ordering::Greater
            })
        {
            let i = self.next_to_open;
            self.next_to_open += 1;
            if let Some(block) = self.finish_reading(i).await? {
                let rows = rows_in(&block, &self.range);
                self.sources[i].next_row = rows.start;
                self.sources[i].end = rows.end;
                // No row in the range (e.g. keys 5 and 20 for [10, 12]): the block is dropped.
                self.sources[i].block = (!rows.is_empty()).then_some(block);
            }
            if self.sources[i].has_rows() {
                self.consider(i, smallest, runner_up);
            }
        }
        Ok(())
    }

    /// Whichever of the runner-up so far and source `i` holds the smaller front key; `i` may have
    /// run out.
    fn nearer(&self, runner_up: Option<usize>, i: usize) -> Option<usize> {
        if !self.sources[i].has_rows() {
            return runner_up;
        }
        match runner_up {
            Some(r) if self.sources[r].front_key() <= self.sources[i].front_key() => Some(r),
            _ => Some(i),
        }
    }

    /// Heads `a` and `b` hold the same front key. Drops the older version, and returns the source
    /// holding the newer one, then the other.
    fn keep_newer(&mut self, a: usize, b: usize) -> (usize, usize) {
        let (older, newer) =
            if self.sources[a].recency < self.sources[b].recency { (a, b) } else { (b, a) };
        let next = self.sources[older].next_row + 1;
        self.advance(older, next);
        (newer, older)
    }

    /// Source `i`'s run, at most `max` rows of it. Source `i` holds the smallest key, alone. Its
    /// run is its rows before the nearest key of any other source: the runner-up's front key, or
    /// the next unopened sstable's `first_key`.
    fn run(&self, i: usize, runner_up: Option<usize>, max: usize) -> Range<usize> {
        let source = &self.sources[i];
        let block = source.block.as_ref().expect("a source with rows has a block");
        let runner_up = runner_up.map(|r| self.sources[r].front_key());
        let unopened = self.sources.get(self.next_to_open).map(|unopened| &unopened.first_key);

        let limit = source.end.min(source.next_row + max);
        let end = if runner_up.is_none() && unopened.is_none() {
            limit
        } else {
            // The front row is in the run: its key is the smallest. A row that may tie with the
            // unopened sstable's first key ends the run.
            first_not(block, source.next_row + 1, limit, |key| {
                runner_up.is_none_or(|r| key < r)
                    && unopened.is_none_or(|u| u.compare(key.values()) == Ordering::Greater)
            })
        };
        source.next_row..end
    }

    /// Moves source `i` on to its row `next`. A source that runs out retires its block, and the
    /// window closes past any run-out sources at its start.
    fn advance(&mut self, i: usize, next: usize) {
        let source = &mut self.sources[i];
        source.next_row = next;
        if !source.has_rows() {
            self.finished.extend(source.block.take());
        }
        while self.first_open < self.next_to_open && !self.sources[self.first_open].has_rows() {
            self.first_open += 1;
        }
    }
}

/// The sources of a scan of what's in `ranges`, sorted by `first_key`, and how many sstables it
/// skips as holding none of it. A source's recency is its position in flush order; the memtables,
/// oldest first, come after every sstable.
///
/// An sstable is skipped if its keys miss the key range, or its min and max miss a key column's
/// range. If they miss only another column's range, it's skipped only when no older sstable that's
/// read may share a key with it: it may hold a row's newer version or tombstone, and skipping it
/// would bring the old row back (see `min_max`). Memtables are newer than every sstable, so this
/// never concerns them.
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
        let misses = |c: usize| min_max::misses(entry.min_max[c].as_ref(), &ranges.columns[c]);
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
            block: None,
            next_row: 0,
            end: 0,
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
            reading: Reading::Reached,
            block: Some(block),
            next_row: rows.start,
            end: rows.end,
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
