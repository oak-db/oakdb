use super::block::Block;
use super::cache::TableCache;
use super::scan::{MergedScan, Reads};
use super::{Memtable, ObjectStore, Ranges, fetch};
use futures_util::future::try_join_all;
use futures_util::{StreamExt, TryStreamExt, stream};
use language::schema::{Codecs, TableSchema};
use language::value::Value;
use std::collections::BTreeMap;
use std::io;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use storage::key::Bound;
use storage::layout::{self, Layout};
use storage::manifest::{self, SSTableEntry, SectionEntry};
use storage::min_max;
use storage::sstable::{self, Format, Section, StoredSection};
use tokio::runtime::Handle;
use tokio::sync::Mutex;
use tokio::task::{JoinSet, block_in_place, spawn_blocking};

const MANIFEST_KEY: &str = "manifest";

pub struct TableStore {
    /// Scoped to this table's prefix.
    objects: ObjectStore,
    schema: TableSchema,
    cache: TableCache,
    /// How a row sits in this table's blocks.
    layout: Layout,
    /// In recency order; `None` once the table is dropped.
    sstables: Mutex<Option<Vec<SSTableEntry>>>,
}

impl TableStore {
    /// Creates a new, empty table by writing its manifest.
    ///
    /// # Errors
    /// If the manifest can't be written.
    pub async fn create(
        objects: ObjectStore,
        schema: TableSchema,
        cache: TableCache,
    ) -> io::Result<Self> {
        let store = TableStore {
            objects,
            layout: Layout::of(&layout::fields(&schema)),
            schema,
            cache,
            sstables: Mutex::new(Some(Vec::new())),
        };
        store.write_manifest(&[]).await?;
        Ok(store)
    }

    /// Opens an existing table by reading its manifest.
    ///
    /// # Errors
    /// `NotFound` if there's no manifest, `InvalidData` if it's of a version this engine doesn't
    /// read, or any error reading or parsing it.
    pub async fn open(objects: ObjectStore, cache: TableCache) -> io::Result<Self> {
        let Some(bytes) = objects.get(MANIFEST_KEY).await? else {
            return Err(io::Error::new(io::ErrorKind::NotFound, "no manifest"));
        };
        let (schema, sstables) = manifest::read(&bytes)?;
        Ok(TableStore {
            objects,
            layout: Layout::of(&layout::fields(&schema)),
            schema,
            cache,
            sstables: Mutex::new(Some(sstables)),
        })
    }

    pub(super) fn cache(&self) -> &TableCache {
        &self.cache
    }

    pub fn schema(&self) -> &TableSchema {
        &self.schema
    }

    /// How a row sits in this table's blocks, and so in what a scan returns.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Writes the manifest: this store's schema, then `sstables`.
    async fn write_manifest(&self, sstables: &[SSTableEntry]) -> io::Result<()> {
        self.objects.put(MANIFEST_KEY, manifest::write(&self.schema, sstables)).await
    }

    /// Writes every entry in `memtable` to a new sstable object, and lists it in the manifest.
    ///
    /// # Errors
    /// If the table was dropped, or the sstable or the manifest can't be written. Then the manifest
    /// doesn't list the sstable, and a retry writes it again in its place.
    ///
    /// # Panics
    /// If the system clock is before the Unix epoch.
    pub async fn flush(&self, memtable: &Memtable) -> io::Result<()> {
        let entries = memtable.snapshot();
        // Sorted, so the first and last are the key bounds.
        let (Some((first_key, _)), Some((last_key, _))) = (entries.first(), entries.last()) else {
            return Ok(());
        };
        let first_key = Bound::of(first_key.iter().map(Value::as_ref));
        let last_key = Bound::of(last_key.iter().map(Value::as_ref));
        let entry_count = entries.len();

        // Going through a large memtable takes a while; keep it off the async worker.
        let min_max = block_in_place(|| min_max::of(&entries, &self.schema));
        let format = Format::of(self.schema.storage());
        let codecs: Vec<Codecs> =
            self.schema.columns().iter().map(|column| column.codecs.clone()).collect();
        let laid_out =
            block_in_place(|| sstable::lay_out(format, &entries, &self.schema, &codecs))?;
        // Freed before compressing, which takes memory of its own.
        drop(entries);
        let (stored, sections) = store_sections(laid_out).await?;
        let bytes = sstable::assemble(format, entry_count, stored);

        // Held until the manifest lists the sstable, so `destroy` can't miss it.
        let mut sstables = self.sstables.lock().await;
        let sstables = sstables.as_mut().ok_or_else(dropped)?;
        let sequence = sstables.len() as u64;
        let object_key = format!("{sequence}.sst");
        self.objects.put(&object_key, bytes).await?;

        let created_at_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock is before the Unix epoch")
            .as_millis();

        // Listed only once the manifest is written, so a failed write is retried at the same key
        // rather than listed twice.
        let mut with = sstables.clone();
        with.push(SSTableEntry {
            object_key,
            format,
            entry_count,
            first_key,
            last_key,
            min_max,
            created_at_unix_ms,
            codecs,
            sections,
        });
        self.write_manifest(&with).await?;
        *sstables = with;
        Ok(())
    }

    /// Starts a scan that merges every flushed `SSTable` (per the manifest) with `memtables`,
    /// oldest first, in ascending key order, streaming rows as output. Only the fields `needed`
    /// marks (see `layout::fields`), and the key, are sure to be read: a columnar sstable leaves the
    /// others as zeroes.
    ///
    /// Rows outside `ranges` may be left out, and sstables with none in it aren't read. The others
    /// are read ahead of the parts (see `MergedScan::read_ahead`).
    ///
    /// The memtables must be taken before this lists the sstables: a flush that finishes in between
    /// then leaves its rows in both, rather than in neither.
    ///
    /// # Errors
    /// If the table was dropped.
    pub async fn scan_merged(
        self: &Arc<Self>,
        memtables: &[Arc<Memtable>],
        needed: &[bool],
        ranges: &Ranges,
    ) -> io::Result<MergedScan> {
        let sstables = self.sstables.lock().await.clone().ok_or_else(dropped)?;
        Ok(MergedScan::new(Arc::clone(self), sstables, memtables, needed, ranges))
    }

    /// Reads one sstable, and returns what that took. Of a columnar one, only the fields `needed`
    /// marks, which the key's are among. What's in the cache isn't fetched.
    pub(super) async fn read_sstable(
        self: &Arc<Self>,
        entry: &SSTableEntry,
        needed: &[bool],
    ) -> io::Result<(Block, Reads)> {
        let mut reads = Reads { sstables: 1, ..Reads::default() };
        let wanted = entry.sections_for(needed);
        let load = |missing| self.load_sections(entry, missing);
        let sections = self
            .cache
            .sections(&entry.object_key, &wanted, &mut reads, load)
            .await
            .map_err(|e| io::Error::other(format!("{}: {e}", entry.object_key)))?;
        let block = match entry.format {
            Format::Rows => {
                Block::from_rows(sections, entry.entry_count, &self.layout, &self.schema)
            }
            Format::Columns => Block::from_columns(sections, entry.entry_count, &self.schema),
        };
        Ok((block, reads))
    }

    /// Fetches and loads the `missing` sections of an sstable, and returns what that took.
    ///
    /// Each stretch of them that sit together in the file is one request, and the requests are made
    /// at once. So is each section loaded, in a task of its own.
    async fn load_sections(
        &self,
        entry: &SSTableEntry,
        missing: Vec<usize>,
    ) -> io::Result<(Vec<Vec<u8>>, Reads)> {
        let start = Instant::now();
        let sections = sstable::locate(entry, &self.schema, &missing);
        let ranges: Vec<_> = sections.iter().map(|section| section.range.clone()).collect();
        let stretches = fetch::coalesce(&ranges);
        let requests = stretches
            .iter()
            .map(|stretch| self.objects.get_range(&entry.object_key, stretch.clone()));
        let fetched = Arc::new(try_join_all(requests).await?);
        let mut reads = Reads {
            fetched: fetched.iter().map(Vec::len).sum(),
            fetch: start.elapsed(),
            ..Reads::default()
        };

        let places = fetch::in_stretches(&ranges, &stretches);
        let mut loading = JoinSet::new();
        for (i, (section, (stretch, range))) in sections.into_iter().zip(places).enumerate() {
            let fetched = Arc::clone(&fetched);
            loading.spawn(async move { (i, load_section(section, &fetched[stretch][range])) });
        }
        // They finish in any order, and are returned in the file's.
        let mut sections = BTreeMap::new();
        while let Some(loaded) = loading.join_next().await {
            let (i, loaded) = loaded.map_err(io::Error::other)?;
            let (section, took) = loaded?;
            sections.insert(i, section);
            reads += took;
        }
        Ok((sections.into_values().collect(), reads))
    }

    /// Deletes the table: the manifest, then every object it references.
    ///
    /// # Errors
    /// If the storage fails a delete; objects deleted before it stay deleted, and those after it are
    /// left.
    pub async fn destroy(&self) -> io::Result<()> {
        // A flush after this fails, rather than writing them again.
        let sstables = self.sstables.lock().await.take().unwrap_or_default();
        // The manifest first, so nothing references what's left if a delete fails.
        self.objects.delete(MANIFEST_KEY).await?;
        for entry in &sstables {
            self.objects.delete(&entry.object_key).await?;
        }
        Ok(())
    }
}

/// Decompresses and decodes a `section`, `stored` so. Also returns what that took.
fn load_section(section: StoredSection, stored: &[u8]) -> io::Result<(Vec<u8>, Reads)> {
    let start = Instant::now();
    let bytes = section.decompress(stored)?;
    let decompress = start.elapsed();
    let start = Instant::now();
    let bytes = section.decode(bytes)?;
    let load = start.elapsed();
    let reads = Reads { decompressed: bytes.len(), decompress, load, ..Reads::default() };
    Ok((bytes, reads))
}

/// Why a table's store can't be used: the table was dropped.
fn dropped() -> io::Error {
    io::Error::new(io::ErrorKind::NotFound, "the table was dropped")
}

/// Compresses `sections`, as many at once as there are cores, and returns them in the same order,
/// with what the manifest says of each. Each can take seconds, so they run on tokio's blocking
/// threads, which leaves its workers to other statements.
async fn store_sections(sections: Vec<Section>) -> io::Result<(Vec<Vec<u8>>, Vec<SectionEntry>)> {
    let cores = Handle::current().metrics().num_workers();
    let mut stored: Vec<(usize, (Vec<u8>, SectionEntry))> =
        stream::iter(sections.into_iter().enumerate())
            .map(|(i, section)| async move {
                let stored = spawn_blocking(|| section.store()).await.map_err(io::Error::other)?;
                io::Result::Ok((i, stored?))
            })
            .buffer_unordered(cores)
            .try_collect()
            .await?;
    stored.sort_unstable_by_key(|&(i, _)| i);
    Ok(stored.into_iter().map(|(_, section)| section).unzip())
}
