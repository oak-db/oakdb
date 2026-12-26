//! The sections of sstables, decompressed and loaded, kept in memory for queries to share. A columnar
//! sstable has one per column and one of its deleted flags; a row sstable is a single one.
//!
//! An sstable never changes, so neither does a section, and every query that reads it shares it.
//! One in use stays, even past the cache's size. Of the others, the one unused the longest goes
//! first.

use super::scan::Reads;
use std::collections::{BTreeMap, HashMap};
use std::io;
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;
use tokio::sync::watch;

/// The engine's cache.
pub struct Cache {
    /// The most bytes of sections to keep.
    max_size: usize,
    contents: Mutex<Contents>,
    next_table: AtomicU64,
}

/// The engine's cache, as one table uses it.
pub struct TableCache {
    cache: Arc<Cache>,
    /// The table's number, which no other has.
    table: u64,
}

#[derive(Default)]
struct Contents {
    slots: HashMap<Key, Slot>,
    /// The sections no query uses, by when the last one let go of them.
    idle: BTreeMap<u64, Key>,
    /// Counts the times a section was let go of.
    clock: u64,
    /// How many bytes the sections take, with those being loaded.
    size: usize,
    /// How many bytes queries have reserved (see `Reservation`).
    reserved: usize,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    /// Its table's number (see `Cache::for_table`).
    table: u64,
    /// Its object's key.
    sstable: String,
    /// Its place in the sstable.
    section: usize,
}

enum Slot {
    /// A query is loading it. The channel gets why if the storage fails it, and closes once
    /// it's done or has given up.
    Loading(watch::Receiver<String>),
    Loaded {
        bytes: Arc<Vec<u8>>,
        users: usize,
        /// Its key in `Contents::idle`, while it has no users.
        idle_since: u64,
    },
}

/// A cached section in use, until it's dropped. Its bytes never move: its strings point into it.
pub(super) struct Section {
    key: Key,
    bytes: Arc<Vec<u8>>,
    cache: Arc<Cache>,
}

impl Deref for Section {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        let mut contents = self.cache.contents();
        let Contents { slots, idle, clock, .. } = &mut *contents;
        if let Some(Slot::Loaded { users, idle_since, .. }) = slots.get_mut(&self.key) {
            *users -= 1;
            if *users == 0 {
                *clock += 1;
                *idle_since = *clock;
                idle.insert(*clock, self.key.clone());
            }
        }
        self.cache.evict(contents);
    }
}

/// Room in the cache for the sections a query reads of an sstable, until it's done with them.
pub(super) struct Reservation {
    size: usize,
    cache: Arc<Cache>,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.cache.contents().reserved -= self.size;
    }
}

/// Sections a query is loading, which no other loads meanwhile. Those it hasn't loaded when it's
/// dropped are left for another to.
struct Claim {
    cache: Arc<Cache>,
    /// The sections, and their sizes.
    keys: Vec<(Key, usize)>,
    /// What those waiting listen to (see `Slot::Loading`). Closes when dropped, after `drop` here.
    loading: watch::Sender<String>,
}

impl Claim {
    /// Adds the sections claimed to the cache, as `loaded`, in order, and to `found`.
    fn fill(mut self, loaded: Vec<Vec<u8>>, found: &mut BTreeMap<usize, Section>) {
        debug_assert_eq!(self.keys.len(), loaded.len(), "every section claimed is loaded");
        let mut contents = self.cache.contents();
        for ((key, size), bytes) in self.keys.drain(..).zip(loaded) {
            debug_assert_eq!(size, bytes.len(), "decompressing checks the size");
            let bytes = Arc::new(bytes);
            let slot = Slot::Loaded { bytes: Arc::clone(&bytes), users: 1, idle_since: 0 };
            contents.slots.insert(key.clone(), slot);
            found.insert(key.section, Section { key, bytes, cache: Arc::clone(&self.cache) });
        }
    }

    /// Fails the queries waiting too, as loading failed with `error`: with the storage down, each
    /// would otherwise try in turn. Not if a section is corrupt, as it may not be one they need.
    fn fail(&self, error: &io::Error) {
        if error.kind() != io::ErrorKind::InvalidData {
            self.loading.send_replace(error.to_string());
        }
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        let mut contents = self.cache.contents();
        for (key, size) in &self.keys {
            contents.slots.remove(key);
            contents.size -= size;
        }
    }
}

impl Cache {
    /// An empty cache of `max_size` bytes, which only the sections in use may go past.
    #[must_use]
    pub fn new(max_size: usize) -> Self {
        Cache { max_size, contents: Mutex::default(), next_table: AtomicU64::new(0) }
    }

    /// The cache for a table just created or opened. No other table finds its sections, not even a
    /// later one of the same name, whose sstables are named alike.
    pub(super) fn for_table(self: &Arc<Self>) -> TableCache {
        let table = self.next_table.fetch_add(1, Ordering::Relaxed);
        TableCache { cache: Arc::clone(self), table }
    }

    fn contents(&self) -> MutexGuard<'_, Contents> {
        self.contents.lock().expect("nothing panics while holding it")
    }

    /// Removes idle sections until the rest fit, or none is left. Frees them once the lock is
    /// released, as that takes a while.
    fn evict(&self, mut contents: MutexGuard<'_, Contents>) {
        let mut evicted = Vec::new();
        while contents.size > self.max_size
            && let Some((_, key)) = contents.idle.pop_first()
        {
            if let Some(Slot::Loaded { bytes, .. }) = contents.slots.remove(&key) {
                contents.size -= bytes.len();
                evicted.push(bytes);
            }
        }
        drop(contents);
        drop(evicted);
    }
}

impl TableCache {
    /// Reserves `size` bytes, or `None` if the queries would then hold more than the cache's size.
    pub(super) fn try_reserve(&self, size: usize) -> Option<Reservation> {
        let mut contents = self.cache.contents();
        let reserved = contents.reserved.checked_add(size)?;
        if reserved > self.cache.max_size {
            return None;
        }
        contents.reserved = reserved;
        Some(Reservation { size, cache: Arc::clone(&self.cache) })
    }

    /// Reserves `size` bytes, even past the cache's size: for what a query can't go on without.
    pub(super) fn reserve(&self, size: usize) -> Reservation {
        self.cache.contents().reserved += size;
        Reservation { size, cache: Arc::clone(&self.cache) }
    }

    /// The `sections` of the table's `sstable`, by their place in it, each given with its
    /// decompressed size, adding what reading them took
    /// to `reads`. `load` loads those it's given, in order: the ones that aren't in the cache, nor
    /// being loaded by another query.
    ///
    /// # Errors
    /// If `load` fails, or another query's does that this one waits for. Nothing it was loading is
    /// cached then.
    pub(super) async fn sections<L>(
        &self,
        sstable: &str,
        sections: &[(usize, usize)],
        reads: &mut Reads,
        load: impl Fn(Vec<usize>) -> L,
    ) -> io::Result<BTreeMap<usize, Section>>
    where
        L: Future<Output = io::Result<(Vec<Vec<u8>>, Reads)>>,
    {
        reads.sections += sections.len();
        let mut found = BTreeMap::new();
        while found.len() < sections.len() {
            let (claim, loading) = self.find_or_claim(sstable, sections, &mut found, reads);
            // Its own come first, before waiting for another's: no two queries can then wait for
            // each other.
            if !claim.keys.is_empty() {
                let missing = claim.keys.iter().map(|(key, _)| key.section).collect();
                let (loaded, took) = load(missing).await.inspect_err(|e| claim.fail(e))?;
                *reads += took;
                claim.fill(loaded, &mut found);
            }
            if let Some(mut loading) = loading {
                let waiting = Instant::now();
                // Once it closes, this query loads what the other left, if it gave up.
                let failed = loading.changed().await.is_ok();
                reads.fetch += waiting.elapsed();
                if failed {
                    return Err(io::Error::other(loading.borrow().clone()));
                }
            }
        }
        Ok(found)
    }

    /// Adds to `found` those of `sections` it lacks that are in the cache. Claims those that nobody
    /// is loading, and returns how to wait for one of those somebody is.
    fn find_or_claim(
        &self,
        sstable: &str,
        sections: &[(usize, usize)],
        found: &mut BTreeMap<usize, Section>,
        reads: &mut Reads,
    ) -> (Claim, Option<watch::Receiver<String>>) {
        let (sender, receiver) = watch::channel(String::new());
        let mut claim = Claim { cache: Arc::clone(&self.cache), keys: Vec::new(), loading: sender };
        let mut loading = None;
        let mut contents = self.cache.contents();
        let Contents { slots, idle, size: cached, .. } = &mut *contents;
        for &(section, size) in sections {
            if found.contains_key(&section) {
                continue;
            }
            let key = Key { table: self.table, sstable: sstable.to_string(), section };
            match slots.get_mut(&key) {
                Some(Slot::Loaded { bytes, users, idle_since }) => {
                    if *users == 0 {
                        idle.remove(idle_since);
                    }
                    *users += 1;
                    reads.cached += 1;
                    reads.cached_size += bytes.len();
                    let bytes = Arc::clone(bytes);
                    found.insert(section, Section { key, bytes, cache: Arc::clone(&self.cache) });
                }
                Some(Slot::Loading(other)) => loading = Some(other.clone()),
                None => {
                    slots.insert(key.clone(), Slot::Loading(receiver.clone()));
                    claim.keys.push((key, size));
                    *cached += size;
                }
            }
        }
        // Makes room for what's claimed before it's loaded.
        self.cache.evict(contents);
        (claim, loading)
    }
}
