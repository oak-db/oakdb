use super::block::Block;
use super::columns::{self, Columns};
use super::compression::decompress;
use super::format::{Reader, Writer};
use super::key::Bound;
use super::rows;
use super::scan::{MergedScan, Reads};
use super::stats::ColumnStats;
use super::{ColumnRange, Entry, KeyRange, Memtable, ObjectStore, Storage, TableSchema};
use crate::jit::{self, layout::Layout};
use crate::row::Value;
use futures_util::future::try_join_all;
use std::io;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::Mutex;
use tokio::task::block_in_place;

const MANIFEST_KEY: &str = "manifest";

/// The manifest version this engine writes, and the only one it reads.
const CURRENT_MANIFEST_VERSION: u32 = 6;

// The formats an sstable can be in, recorded as its entry's `format_version`. Both formats share
// this one number space, and a number never changes meaning: a new version of either takes a fresh
// one.

/// Rows (see `block`).
const ROWS_V0: u32 = 0;
/// Columns (see `columns`).
const COLUMNS_V0: u32 = 1;

/// The manifest's record of one sstable.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct SSTableEntry {
    /// Its object's key, relative to the table's own prefix (e.g. `0.sst`).
    pub object_key: String,
    /// The format it was written in: `ROWS_V0` or `COLUMNS_V0`.
    pub format_version: u32,
    /// How many rows it holds, tombstones included.
    pub entry_count: u64,
    /// Its first and last keys, cut short (see `key::Bound`).
    pub first_key: Bound,
    pub last_key: Bound,
    /// Each column's least and greatest value (see `stats`).
    pub stats: Vec<Option<ColumnStats>>,
    /// When it was flushed.
    pub created_at_unix_ms: u128,
    /// For a columnar sstable, each section's compressed length (see `storage::columns`), to fetch
    /// only the sections a scan needs.
    pub sections: Vec<u64>,
}

/// What reading one sstable took, for `Reads`.
struct Timings {
    /// Compressed bytes fetched, and when they all were.
    fetched_len: usize,
    fetched: Instant,
    /// The same bytes decompressed, and when they all were.
    decompressed_len: usize,
    decompressed: Instant,
}

impl Timings {
    /// Adds this read, which started at `start` and whose loading ends now, to `reads`.
    fn record(&self, start: Instant, reads: &mut Reads) {
        reads.sstables += 1;
        reads.fetched += self.fetched_len;
        reads.decompressed += self.decompressed_len;
        reads.fetch += self.fetched - start;
        reads.decompress += self.decompressed - self.fetched;
        reads.load += self.decompressed.elapsed();
    }
}

pub struct TableStore {
    /// Scoped to this table's prefix.
    objects: ObjectStore,
    schema: TableSchema,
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
    pub async fn create(objects: ObjectStore, schema: TableSchema) -> io::Result<Self> {
        let store = TableStore {
            objects,
            layout: row_layout(&schema)?,
            schema,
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
    pub async fn open(objects: ObjectStore) -> io::Result<Self> {
        let Some(bytes) = objects.get(MANIFEST_KEY).await? else {
            return Err(io::Error::new(io::ErrorKind::NotFound, "no manifest"));
        };
        let (schema, sstables) = read_manifest(&bytes)?;
        Ok(TableStore {
            objects,
            layout: row_layout(&schema)?,
            schema,
            sstables: Mutex::new(Some(sstables)),
        })
    }

    pub fn schema(&self) -> &TableSchema {
        &self.schema
    }

    /// How a row sits in this table's blocks, and so in what a scan returns.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Writes the manifest (see `read_manifest`): this store's schema, then `sstables`.
    async fn write_manifest(&self, sstables: &[SSTableEntry]) -> io::Result<()> {
        let mut writer = Writer::default();
        writer.u32(CURRENT_MANIFEST_VERSION);
        let schema = &self.schema;
        writer.u8(match schema.storage() {
            Storage::Tabular => 0,
            Storage::Columnar => 1,
        });
        writer.len(schema.columns().len());
        for column in schema.columns() {
            writer.column(column);
        }
        writer.len(schema.key().len());
        for &c in schema.key() {
            writer.len(c);
        }
        writer.len(sstables.len());
        for sstable in sstables {
            writer.string(&sstable.object_key);
            writer.u32(sstable.format_version);
            writer.u64(sstable.entry_count);
            sstable.first_key.write(&mut writer);
            sstable.last_key.write(&mut writer);
            for stats in &sstable.stats {
                ColumnStats::write(stats.as_ref(), &mut writer);
            }
            writer.u128(sstable.created_at_unix_ms);
            writer.len(sstable.sections.len());
            for &section in &sstable.sections {
                writer.u64(section);
            }
        }
        self.objects.put(MANIFEST_KEY, writer.bytes).await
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

        // Encoding a large memtable takes seconds; keep it off the async worker.
        let ((format_version, compressed, sections), stats) = tokio::task::block_in_place(|| {
            let encoded = encode(&entries, &self.schema, &self.layout)?;
            io::Result::Ok((encoded, ColumnStats::of(&entries, &self.schema)))
        })?;

        // Held until the manifest lists the sstable, so `destroy` can't miss it.
        let mut sstables = self.sstables.lock().await;
        let sstables = sstables.as_mut().ok_or_else(dropped)?;
        let sequence = sstables.len() as u64;
        let object_key = format!("{sequence}.sst");
        self.objects.put(&object_key, compressed).await?;

        let created_at_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock is before the Unix epoch")
            .as_millis();

        // Listed only once the manifest is written, so a failed write is retried at the same key
        // rather than listed twice.
        let mut with = sstables.clone();
        with.push(SSTableEntry {
            object_key,
            format_version,
            entry_count,
            first_key,
            last_key,
            stats,
            created_at_unix_ms,
            sections,
        });
        self.write_manifest(&with).await?;
        *sstables = with;
        Ok(())
    }

    /// Starts a scan that merges every flushed `SSTable` (per the manifest) with `memtables`,
    /// oldest first, in ascending key order, streaming rows as output. Only the columns `needed`
    /// marks, and the key, are sure to be read: a columnar sstable leaves the others as zeroes.
    ///
    /// Rows whose keys are outside `range` may be left out, and sstables with no key in it, or no
    /// row whose values are in `columns`, aren't read.
    ///
    /// The memtables must be taken before this lists the sstables: a flush that finishes in between
    /// then leaves its rows in both, rather than in neither.
    ///
    /// # Errors
    /// If the table was dropped.
    pub async fn scan_merged(
        &self,
        memtables: &[Arc<Memtable>],
        needed: &[bool],
        range: &KeyRange,
        columns: &[ColumnRange],
    ) -> io::Result<MergedScan<'_>> {
        let sstables = self.sstables.lock().await.clone().ok_or_else(dropped)?;
        Ok(MergedScan::new(self, sstables, memtables, needed, range, columns))
    }

    /// Fetches and loads one sstable, adding what that took to `reads`. Of a columnar one, only the
    /// columns `needed` marks. Decompressing and loading take CPU, which would hold up the other
    /// requests on this async worker, so they're run off it.
    pub(super) async fn read_sstable(
        &self,
        entry: &SSTableEntry,
        needed: &[bool],
        reads: &mut Reads,
    ) -> io::Result<Block> {
        let named = |e: io::Error| io::Error::other(format!("{}: {e}", entry.object_key));
        let start = Instant::now();
        // An sstable is read as the format it was written in, whatever the table's storage is now.
        let (block, timings) = match entry.format_version {
            ROWS_V0 => {
                let compressed = self.fetch(entry).await?;
                let fetched = Instant::now();
                let bytes = block_in_place(|| decompress(&compressed)).map_err(named)?;
                let timings = Timings {
                    fetched_len: compressed.len(),
                    fetched,
                    decompressed_len: bytes.len(),
                    decompressed: Instant::now(),
                };
                let block = block_in_place(|| Block::from_rows(bytes, &self.layout, &self.schema));
                (block, timings)
            }
            COLUMNS_V0 => {
                let (columns, timings) = self.read_columns(entry, needed).await.map_err(named)?;
                let block = block_in_place(|| Block::from_columns(columns, &self.schema));
                (block, timings)
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsupported sstable format version {other} for {}", entry.object_key),
                ));
            }
        };
        let block = block.map_err(named)?;
        timings.record(start, reads);
        Ok(block)
    }

    /// The whole of the sstable `entry` names.
    async fn fetch(&self, entry: &SSTableEntry) -> io::Result<Vec<u8>> {
        self.objects.get(&entry.object_key).await?.ok_or_else(|| {
            io::Error::other(format!("manifest references missing object {}", entry.object_key))
        })
    }

    /// Fetches and decompresses the sections of a columnar sstable for the columns `needed` marks.
    ///
    /// Each stretch of needed sections that sit together in the file is one request, and the
    /// requests are made at once.
    async fn read_columns(
        &self,
        entry: &SSTableEntry,
        needed: &[bool],
    ) -> io::Result<(Columns, Timings)> {
        if entry.sections.len() != needed.len() + 1 {
            return Err(io::Error::other("the manifest doesn't have its sections' lengths"));
        }
        let ranges = columns::section_ranges(&entry.sections, needed);
        let stretches = columns::coalesce(ranges.iter().map(|(_, range)| range));
        let requests = stretches
            .iter()
            .map(|stretch| self.objects.get_range(&entry.object_key, stretch.clone()));
        let fetched = try_join_all(requests).await?;
        let fetched_at = Instant::now();

        let sections = columns::slice_sections(&ranges, &stretches, &fetched);
        let len = usize::try_from(entry.entry_count).map_err(io::Error::other)?;
        let columns = block_in_place(|| Columns::from_sections(len, needed.len(), &sections))?;
        let timings = Timings {
            fetched_len: fetched.iter().map(Vec::len).sum(),
            fetched: fetched_at,
            decompressed_len: columns.decompressed(),
            decompressed: Instant::now(),
        };
        Ok((columns, timings))
    }

    /// Deletes the table: the manifest, then every object it references.
    ///
    /// # Errors
    /// If S3 fails a delete; objects deleted before it stay deleted, and those after it are left.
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

/// The schema and sstables of a manifest of `bytes`, as `TableStore::write_manifest` wrote them:
/// its version, its storage, its columns, which ones make the key, then its sstables, each with
/// its key bounds and its columns' stats.
///
/// # Errors
/// `InvalidData` if it's of a version this engine doesn't read, or isn't a manifest.
fn read_manifest(bytes: &[u8]) -> io::Result<(TableSchema, Vec<SSTableEntry>)> {
    let mut reader = Reader::new("manifest", bytes);
    reader.version(CURRENT_MANIFEST_VERSION)?;
    let storage = match reader.u8()? {
        0 => Storage::Tabular,
        1 => Storage::Columnar,
        other => return Err(reader.corrupt(&format!("no storage is {other}"))),
    };
    let columns = (0..reader.len()?).map(|_| reader.column()).collect::<io::Result<Vec<_>>>()?;
    let key = (0..reader.len()?)
        .map(|_| {
            let c = reader.len()?;
            let column = columns.get(c).ok_or_else(|| reader.corrupt("its key isn't a column"))?;
            Ok(column.name.clone())
        })
        .collect::<io::Result<Vec<_>>>()?;
    let key: Vec<&str> = key.iter().map(String::as_str).collect();
    let schema = TableSchema::new(columns, &key, storage)
        .map_err(|e| reader.corrupt(&format!("its schema is invalid: {e}")))?;
    let types = schema.column_types();
    let key_types: Vec<_> = schema.key().iter().map(|&c| types[c]).collect();
    let sstables = (0..reader.len()?)
        .map(|_| {
            Ok(SSTableEntry {
                object_key: reader.string()?,
                format_version: reader.u32()?,
                entry_count: reader.u64()?,
                first_key: Bound::read(&mut reader, &key_types)?,
                last_key: Bound::read(&mut reader, &key_types)?,
                stats: types
                    .iter()
                    .map(|&data_type| ColumnStats::read(&mut reader, data_type))
                    .collect::<io::Result<_>>()?,
                created_at_unix_ms: reader.u128()?,
                sections: (0..reader.len()?).map(|_| reader.u64()).collect::<io::Result<_>>()?,
            })
        })
        .collect::<io::Result<Vec<_>>>()?;
    reader.finish()?;
    Ok((schema, sstables))
}

/// Why a table's store can't be used: the table was dropped.
fn dropped() -> io::Error {
    io::Error::new(io::ErrorKind::NotFound, "the table was dropped")
}

/// `entries`, in ascending key order, as an sstable of a table of `schema`, whose rows are laid out
/// as `layout`: its format version, its bytes, and for a columnar one, its sections' compressed
/// lengths.
fn encode(
    entries: &[Entry],
    schema: &TableSchema,
    layout: &Layout,
) -> io::Result<(u32, Vec<u8>, Vec<u64>)> {
    Ok(match schema.storage() {
        Storage::Tabular => (ROWS_V0, rows::encode(entries, layout, schema)?, Vec::new()),
        Storage::Columnar => {
            let (file, sections) = columns::encode(entries, schema)?;
            (COLUMNS_V0, file, sections)
        }
    })
}

fn row_layout(schema: &TableSchema) -> io::Result<Layout> {
    jit::layout::row_layout(&jit::layout::fields(schema)).map_err(io::Error::other)
}
