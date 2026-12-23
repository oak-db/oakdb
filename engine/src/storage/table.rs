use super::block::Block;
use super::cache::TableCache;
use super::codecs::stored_columns;
use super::columns::{self, Section};
use super::compression::{checksum, compress, decompress};
use super::encoding::corrupt;
use super::key::Bound;
use super::manifest::{self, COLUMNS_V1, ROWS_V1, SSTableEntry, SectionEntry};
use super::min_max;
use super::rows;
use super::scan::{MergedScan, Reads};
use super::{Codec, Compression, Entry, Memtable, ObjectStore, Ranges, Storage, TableSchema};
use crate::jit::{self, layout::Layout};
use crate::row::Value;
use futures_util::future::try_join_all;
use futures_util::{StreamExt, TryStreamExt, stream};
use std::collections::BTreeMap;
use std::io;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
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
            layout: row_layout(&schema)?,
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
            layout: row_layout(&schema)?,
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
        let entry_count = entries.len() as u64;

        // Going through a large memtable takes a while; keep it off the async worker.
        let min_max = block_in_place(|| min_max::of(&entries, &self.schema));
        let encoded = encode(entries, &self.schema, &self.layout).await?;

        // Held until the manifest lists the sstable, so `destroy` can't miss it.
        let mut sstables = self.sstables.lock().await;
        let sstables = sstables.as_mut().ok_or_else(dropped)?;
        let sequence = sstables.len() as u64;
        let object_key = format!("{sequence}.sst");
        self.objects.put(&object_key, encoded.bytes).await?;

        let created_at_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock is before the Unix epoch")
            .as_millis();

        // Listed only once the manifest is written, so a failed write is retried at the same key
        // rather than listed twice.
        let mut with = sstables.clone();
        with.push(SSTableEntry {
            object_key,
            format_version: encoded.format_version,
            entry_count,
            first_key,
            last_key,
            min_max,
            created_at_unix_ms,
            codecs: encoded.codecs,
            sections: encoded.sections,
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
        // An sstable is read as the format it was written in, whatever the table's storage is now.
        let block = match entry.format_version {
            ROWS_V1 => self.read_rows(entry, &mut reads).await,
            COLUMNS_V1 => self.read_columns(entry, needed, &mut reads).await,
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsupported sstable format version {other} for {}", entry.object_key),
                ));
            }
        };
        let block = block.map_err(|e| io::Error::other(format!("{}: {e}", entry.object_key)))?;
        Ok((block, reads))
    }

    /// Reads a row sstable, which is a single section.
    async fn read_rows(&self, entry: &SSTableEntry, reads: &mut Reads) -> io::Result<Block> {
        let len = usize::try_from(entry.entry_count).map_err(io::Error::other)?;
        let &[section] = &entry.sections[..] else {
            return Err(corrupt("the manifest doesn't have its size"));
        };
        let load = |_| self.load_rows(entry, section, len);
        let mut sections =
            self.cache.sections(&entry.object_key, &[(0, section.size)], reads, load).await?;
        let section = sections.remove(&0).expect("the section asked for");
        Ok(Block::from_rows(section, len, &self.layout, &self.schema))
    }

    /// Reads the sections of a columnar sstable for the fields `needed` marks, and the deleted one,
    /// which is the last.
    async fn read_columns(
        &self,
        entry: &SSTableEntry,
        needed: &[bool],
        reads: &mut Reads,
    ) -> io::Result<Block> {
        let sections = needed.len() + 1;
        if entry.sections.len() != sections {
            return Err(corrupt("the manifest doesn't have its sections' lengths"));
        }
        let len = usize::try_from(entry.entry_count).map_err(io::Error::other)?;
        let wanted = entry.sections_for(needed);
        let load = |missing| self.load_columns(entry, len, missing);
        let sections = self.cache.sections(&entry.object_key, &wanted, reads, load).await?;
        Ok(Block::from_columns(sections, len, &self.schema))
    }

    /// Fetches and loads the `section` of a row sstable of `len` rows, and returns what that took.
    async fn load_rows(
        &self,
        entry: &SSTableEntry,
        section: SectionEntry,
        len: usize,
    ) -> io::Result<(Vec<Vec<u8>>, Reads)> {
        let start = Instant::now();
        let stored = self.objects.get(&entry.object_key).await?;
        let stored = stored
            .ok_or_else(|| io::Error::other("the manifest references it, but it's missing"))?;
        let mut reads = Reads { fetched: stored.len(), fetch: start.elapsed(), ..Reads::default() };

        let (bytes, took) = load_section(&stored, section, |mut bytes| {
            rows::decode(&mut bytes, len, &self.layout, &self.schema, &entry.codecs)?;
            Ok(bytes)
        })?;
        reads += took;
        Ok((vec![bytes], reads))
    }

    /// Fetches and loads the `missing` sections of a columnar sstable of `len` rows, and returns
    /// what that took.
    ///
    /// Each stretch of them that sit together in the file is one request, and the requests are made
    /// at once. So is each section loaded, in a task of its own.
    async fn load_columns(
        &self,
        entry: &SSTableEntry,
        len: usize,
        missing: Vec<usize>,
    ) -> io::Result<(Vec<Vec<u8>>, Reads)> {
        let start = Instant::now();
        let lengths: Vec<u64> = entry.sections.iter().map(|section| section.stored).collect();
        let ranges = columns::section_ranges(&lengths, &missing);
        let stretches = columns::coalesce(&ranges);
        let requests = stretches
            .iter()
            .map(|stretch| self.objects.get_range(&entry.object_key, stretch.clone()));
        let fetched = Arc::new(try_join_all(requests).await?);
        let mut reads = Reads {
            fetched: fetched.iter().map(Vec::len).sum(),
            fetch: start.elapsed(),
            ..Reads::default()
        };

        let places = columns::in_stretches(&ranges, &stretches);
        let stored = stored_columns(&self.schema, &entry.codecs, |_| 0);
        let mut loading = JoinSet::new();
        for (i, (stretch, range)) in missing.into_iter().zip(places) {
            let fetched = Arc::clone(&fetched);
            let (section, column) = (entry.sections[i], stored.get(i).cloned());
            loading.spawn(async move {
                let loaded = load_section(&fetched[stretch][range], section, |bytes| {
                    columns::decode(bytes, column, len, section.size)
                });
                (i, loaded)
            });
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

/// Checks and decompresses a `section`, `stored` so, and decodes it with `decode`. Also returns
/// what that took.
fn load_section(
    stored: &[u8],
    section: SectionEntry,
    decode: impl FnOnce(Vec<u8>) -> io::Result<Vec<u8>>,
) -> io::Result<(Vec<u8>, Reads)> {
    let start = Instant::now();
    if checksum(stored) != section.checksum {
        return Err(corrupt("its checksum doesn't match"));
    }
    let bytes = decompress(stored, section.compression, section.packed)?;
    let decompress = start.elapsed();
    let start = Instant::now();
    let bytes = decode(bytes)?;
    if bytes.len() != section.size {
        return Err(corrupt("it doesn't have the size the manifest says"));
    }
    let load = start.elapsed();
    let reads = Reads { decompressed: bytes.len(), decompress, load, ..Reads::default() };
    Ok((bytes, reads))
}

/// Why a table's store can't be used: the table was dropped.
fn dropped() -> io::Error {
    io::Error::new(io::ErrorKind::NotFound, "the table was dropped")
}

/// An sstable to write, and what the manifest says of it (see `SSTableEntry`).
struct Encoded {
    format_version: u32,
    bytes: Vec<u8>,
    codecs: Vec<Vec<Codec>>,
    sections: Vec<SectionEntry>,
}

/// `entries`, in ascending key order, as an sstable of a table of `schema`, whose rows are laid out
/// as `layout`. They're freed before a columnar one is compressed, which takes memory of its own.
async fn encode(entries: Vec<Entry>, schema: &TableSchema, layout: &Layout) -> io::Result<Encoded> {
    let codecs: Vec<Vec<Codec>> =
        schema.columns().iter().map(|column| column.codecs.clone()).collect();
    Ok(match schema.storage() {
        Storage::Tabular => {
            let compression = schema.compression();
            let (bytes, section) = block_in_place(|| {
                let rows = rows::encode(&entries, layout, schema, &codecs)?;
                let size = rows.len();
                store(rows, size, compression)
            })?;
            let sections = vec![section];
            Encoded { format_version: ROWS_V1, bytes, codecs, sections }
        }
        Storage::Columnar => {
            let rows = entries.len();
            let sections = block_in_place(|| columns::sections(&entries, schema, &codecs))?;
            drop(entries);
            let (bytes, sections) = compress_sections(sections).await?;
            let bytes = columns::file(rows, &bytes);
            Encoded { format_version: COLUMNS_V1, bytes, codecs, sections }
        }
    })
}

/// Compresses `sections`, as many at once as there are cores, and returns them in the same order,
/// with what the manifest says of each. Each can take seconds, so they run on tokio's blocking
/// threads, which leaves its workers to other statements.
async fn compress_sections(
    sections: Vec<Section>,
) -> io::Result<(Vec<Vec<u8>>, Vec<SectionEntry>)> {
    let cores = Handle::current().metrics().num_workers();
    let mut compressed: Vec<(usize, (Vec<u8>, SectionEntry))> =
        stream::iter(sections.into_iter().enumerate())
            .map(|(i, section)| async move {
                let compression = section.compression;
                let compress = move || {
                    let (bytes, size) = section.encode();
                    store(bytes, size, compression)
                };
                let compressed = spawn_blocking(compress).await.map_err(io::Error::other)?;
                io::Result::Ok((i, compressed?))
            })
            .buffer_unordered(cores)
            .try_collect()
            .await?;
    compressed.sort_unstable_by_key(|&(i, _)| i);
    Ok(compressed.into_iter().map(|(_, section)| section).unzip())
}

/// `bytes`, of a section of `size` bytes unpacked, compressed with `compression`, as the file holds
/// them, and what the manifest says of them.
fn store(
    bytes: Vec<u8>,
    size: usize,
    compression: Compression,
) -> io::Result<(Vec<u8>, SectionEntry)> {
    let packed = bytes.len();
    let stored = compress(bytes, compression)?;
    let section = SectionEntry {
        stored: stored.len() as u64,
        packed,
        size,
        compression,
        checksum: checksum(&stored),
    };
    Ok((stored, section))
}

fn row_layout(schema: &TableSchema) -> io::Result<Layout> {
    jit::layout::row_layout(&jit::layout::fields(schema)).map_err(io::Error::other)
}
