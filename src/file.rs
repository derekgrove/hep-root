//! TFile header, top directory, key list and object retrieval; trees (also
//! `TNtuple`) inside TDirectories (`tree_at`, `trees_listing`); any object by
//! its path (`key_at`) and one-dimensional histograms (`histogram_at`).

use std::collections::{BTreeMap, HashMap};
use std::ops::{Deref, Range};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::cursor::Cursor;
use crate::decompress::{decompress, decompress_prefix};
use crate::error::{Error, Result};
use crate::histogram::{parse_histogram1d, Histogram1D};
use crate::source::{ByteSource, Counting, ReadStats};
use crate::tree::{parse_tree, BasketCache, Tree};

#[derive(Debug, Clone)]
pub struct FileHeader {
    pub version: u32,
    pub begin: u64,
    pub end: u64,
    pub seek_free: u64,
    pub nbytes_free: u32,
    pub nfree: u32,
    pub nbytes_name: u32,
    pub units: u8,
    pub compress: u32,
    pub seek_info: u64,
    pub nbytes_info: u32,
    pub uuid: [u8; 16],
}

impl FileHeader {
    /// Whether the file uses 64-bit offsets (`fVersion >= 1_000_000`, compared as ROOT's signed `Int_t`).
    pub fn large(&self) -> bool {
        (self.version as i32) >= 1_000_000
    }

    pub fn root_version(&self) -> u32 {
        if self.large() {
            self.version - 1_000_000
        } else {
            self.version % 1_000_000
        }
    }

    pub fn uuid_string(&self) -> String {
        let u = &self.uuid;
        format!(
            "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]
        )
    }
}

#[derive(Debug, Clone)]
pub struct Key {
    pub nbytes: u32,
    pub version: u16,
    pub obj_len: u32,
    pub datime: u32,
    pub key_len: u16,
    pub cycle: u16,
    pub seek_key: u64,
    pub seek_pdir: u64,
    pub class_name: String,
    pub name: String,
    pub title: String,
}

impl Key {
    pub fn compressed(&self) -> bool {
        (self.nbytes as u64) < self.key_len as u64 + self.obj_len as u64
    }

    /// The error of reading this key's object, naming the key.
    pub(crate) fn error(&self, error: Error) -> Error {
        let named = |message| format!("{} {}: {message}", self.class_name, self.name);
        match error {
            Error::Format { offset, message } => Error::format(offset, named(message)),
            Error::Unsupported(message) => Error::Unsupported(named(message)),
            other => other,
        }
    }
}

/// Parse a `TKey` header at the cursor.
pub fn parse_key(c: &mut Cursor) -> Result<Key> {
    let nbytes = c.u32()?;
    let version = c.u16()?;
    let obj_len = c.u32()?;
    let datime = c.u32()?;
    let key_len = c.u16()?;
    let cycle = c.u16()?;
    let (seek_key, seek_pdir) = if (version as i16) > 1000 {
        (c.u64()?, c.u64()?)
    } else {
        (c.u32()? as u64, c.u32()? as u64)
    };
    let class_name = c.string()?;
    let name = c.string()?;
    let title = c.string()?;
    Ok(Key {
        nbytes,
        version,
        obj_len,
        datime,
        key_len,
        cycle,
        seek_key,
        seek_pdir,
        class_name,
        name,
        title,
    })
}

#[derive(Debug, Clone)]
pub struct Directory {
    pub version: u16,
    pub nbytes_keys: u32,
    pub nbytes_name: u32,
    pub seek_dir: u64,
    pub seek_parent: u64,
    pub seek_keys: u64,
}

/// Zero-copy slice into a coalesced read buffer (`Arc<Vec<u8>>`), avoiding per-span `.to_vec()`
/// copies and preventing memory amplification when requested spans overlap or lie within one
/// joined range.
#[derive(Clone)]
pub(crate) struct SpanBytes {
    buf: Arc<Vec<u8>>,
    range: Range<usize>,
}

impl SpanBytes {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.buf[self.range.clone()]
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.range.len()
    }

    #[cfg(test)]
    pub(crate) fn shares_backing(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.buf, &other.buf)
    }
}

impl Deref for SpanBytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for SpanBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

/// Read byte spans `(offset, length)` from `source`, coalescing spans within 8 KiB into ranges of
/// at most `MOST_JOINED`, returning zero-copy [`SpanBytes`] views into shared joined buffers.
pub(crate) fn read_span_slices_from<B: ByteSource + ?Sized>(
    source: &B,
    spans: &[(u64, u64)],
    what: &str,
) -> Result<Vec<SpanBytes>> {
    const GAP: u64 = 8 * 1024;
    if spans.is_empty() {
        return Ok(Vec::new());
    }
    let size = source.len();
    let mut asked = Vec::with_capacity(spans.len());
    for &(offset, len) in spans {
        let len_usize = usize::try_from(len)
            .ok()
            .filter(|_| offset.checked_add(len).is_some_and(|end| end <= size))
            .ok_or_else(|| {
                Error::format(offset, format!("{what} of {len} bytes at byte {offset} runs past the end of the file ({size} bytes)"))
            })?;
        asked.push((offset, len_usize));
    }
    let ranges = crate::source::joined(&asked, GAP);
    let raws: Vec<Arc<Vec<u8>>> = source
        .read_ranges(&ranges)?
        .into_iter()
        .map(Arc::new)
        .collect();
    if raws.len() != ranges.len() {
        return Err(Error::SourceChanged(format!(
            "source returned {} ranges for {} requested",
            raws.len(),
            ranges.len()
        )));
    }
    // Each span lies whole in the last range that begins at or before it.
    asked
        .iter()
        .map(|&(offset, len)| {
            let at = ranges
                .partition_point(|(first, _)| *first <= offset)
                .checked_sub(1)
                .ok_or_else(|| Error::format(offset, "span missing from joined ranges"))?;
            let from = usize::try_from(offset - ranges[at].0)
                .map_err(|_| Error::format(offset, "span offset overflow"))?;
            let end = from
                .checked_add(len)
                .ok_or_else(|| Error::format(offset, "span length overflow"))?;
            if end > raws[at].len() {
                return Err(Error::SourceChanged(format!(
                    "source returned {} bytes for range of {} bytes at byte {}",
                    raws[at].len(),
                    ranges[at].1,
                    ranges[at].0
                )));
            }
            Ok(SpanBytes {
                buf: Arc::clone(&raws[at]),
                range: from..end,
            })
        })
        .collect()
}

/// Maximum total `Key` entries kept across all cached subdirectories of one `RootFile`.
const MAX_CACHED_DIR_KEYS: usize = 200_000;
/// Maximum number of subdirectories kept in the per-file directory cache (bounds empty directories).
const MAX_CACHED_DIRS: usize = 4_096;

/// Parsed key lookup specification (`"name"` for highest cycle or `"name;cycle"` for an explicit cycle).
enum KeyQuery<'a> {
    Latest(&'a str),
    Cycle(&'a str, u16),
}

/// Parse `"name"` or `"name;cycle"` (strict ASCII positive `u16` cycle; rejects `;0` and non-numeric cycles).
fn parse_key_query(spec: &str) -> Result<KeyQuery<'_>> {
    let Some((name, cyc_str)) = spec.rsplit_once(';') else {
        return Ok(KeyQuery::Latest(spec));
    };
    if cyc_str.is_empty() || !cyc_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Error::KeyNotFound(format!("invalid key cycle in {spec:?}")));
    }
    let cycle: u16 = cyc_str
        .parse()
        .ok()
        .filter(|&c| c > 0)
        .ok_or_else(|| Error::KeyNotFound(format!("invalid key cycle in {spec:?}")))?;
    Ok(KeyQuery::Cycle(name, cycle))
}

/// Index entry for one key name inside a directory without duplicating `String` keys across cycles.
enum NameEntry {
    /// Only one key exists for this name (the common case).
    One { idx: usize, order_pos: usize },
    /// Multiple cycles exist for this name.
    Many {
        latest: usize,
        order_pos: usize,
        cycles: HashMap<u16, usize>,
    },
}

/// O(1) index over a directory's key list for both latest-cycle (`"name"`) and explicit-cycle
/// (`"name;cycle"`) lookups, plus first-appearance latest-cycle iteration order.
struct DirIndex {
    by_name: HashMap<String, NameEntry>,
    latest_order: Vec<usize>,
}

impl DirIndex {
    fn new(keys: &[Key]) -> Self {
        let mut by_name: HashMap<String, NameEntry> = HashMap::with_capacity(keys.len());
        let mut latest_order: Vec<usize> = Vec::with_capacity(keys.len());
        for (i, key) in keys.iter().enumerate() {
            match by_name.get_mut(&key.name) {
                None => {
                    let order_pos = latest_order.len();
                    latest_order.push(i);
                    by_name.insert(key.name.clone(), NameEntry::One { idx: i, order_pos });
                }
                Some(entry) => match entry {
                    NameEntry::One { idx, order_pos } => {
                        let first_idx = *idx;
                        let pos = *order_pos;
                        let mut cycles = HashMap::with_capacity(2);
                        cycles.insert(keys[first_idx].cycle, first_idx);
                        cycles.entry(key.cycle).or_insert(i);
                        let latest = if key.cycle > keys[first_idx].cycle {
                            latest_order[pos] = i;
                            i
                        } else {
                            first_idx
                        };
                        *entry = NameEntry::Many {
                            latest,
                            order_pos: pos,
                            cycles,
                        };
                    }
                    NameEntry::Many {
                        latest,
                        order_pos,
                        cycles,
                    } => {
                        cycles.entry(key.cycle).or_insert(i);
                        if key.cycle > keys[*latest].cycle {
                            *latest = i;
                            latest_order[*order_pos] = i;
                        }
                    }
                },
            }
        }
        DirIndex {
            by_name,
            latest_order,
        }
    }

    /// Resolve `"name"` or `"name;cycle"` in O(1); returns `Err` for malformed cycles and `Ok(None)` when absent.
    fn lookup<'a>(&self, keys: &'a [Key], spec: &str) -> Result<Option<&'a Key>> {
        let query = parse_key_query(spec)?;
        let idx = match query {
            KeyQuery::Latest(name) => self.by_name.get(name).map(|e| match e {
                NameEntry::One { idx, .. } => *idx,
                NameEntry::Many { latest, .. } => *latest,
            }),
            KeyQuery::Cycle(name, cycle) => self.by_name.get(name).and_then(|e| match e {
                NameEntry::One { idx, .. } => (keys[*idx].cycle == cycle).then_some(*idx),
                NameEntry::Many { cycles, .. } => cycles.get(&cycle).copied(),
            }),
        };
        Ok(idx.map(|i| &keys[i]))
    }
}

/// Cached subdirectory key list and O(1) name / cycle index.
struct DirListing {
    keys: Vec<Key>,
    index: DirIndex,
}

impl DirListing {
    fn new(keys: Vec<Key>) -> Self {
        let index = DirIndex::new(&keys);
        DirListing { keys, index }
    }

    fn get(&self, spec: &str) -> Result<Option<&Key>> {
        self.index.lookup(&self.keys, spec)
    }
}

/// Bounded LRU cache of subdirectory key lists, keyed by `TDirectory` `key.seek_key`.
#[derive(Default)]
struct DirCache {
    map: HashMap<u64, (Arc<DirListing>, u64)>,
    order: BTreeMap<u64, u64>,
    tick: u64,
    total_keys: usize,
}

impl DirCache {
    fn get(&mut self, seek_key: u64) -> Option<Arc<DirListing>> {
        let listing = self.map.get(&seek_key).map(|(l, _)| Arc::clone(l))?;
        self.tick += 1;
        let tick = self.tick;
        if let Some((_, last)) = self.map.get_mut(&seek_key) {
            self.order.remove(last);
            *last = tick;
            self.order.insert(tick, seek_key);
        }
        Some(listing)
    }

    fn insert(&mut self, seek_key: u64, listing: Arc<DirListing>) {
        let len = listing.keys.len();
        if len > MAX_CACHED_DIR_KEYS {
            return;
        }
        if let Some((old, last)) = self.map.insert(seek_key, (listing, 0)) {
            self.total_keys -= old.keys.len();
            self.order.remove(&last);
        }
        self.total_keys += len;
        self.tick += 1;
        let tick = self.tick;
        if let Some((_, last)) = self.map.get_mut(&seek_key) {
            *last = tick;
        }
        self.order.insert(tick, seek_key);
        while self.total_keys > MAX_CACHED_DIR_KEYS || self.order.len() > MAX_CACHED_DIRS {
            if let Some((_, oldest)) = self.order.pop_first() {
                if let Some((evicted, _)) = self.map.remove(&oldest) {
                    self.total_keys -= evicted.keys.len();
                }
            } else {
                break;
            }
        }
    }
}

pub struct RootFile<S: ByteSource> {
    source: Counting<S>,
    header: FileHeader,
    directory: Directory,
    keys: Vec<Key>,
    /// Recently decompressed baskets (RAW baskets hold 1-7 entries; paging
    /// through neighbours must not transfer or inflate the basket again).
    pub(crate) baskets: BasketCache,
    /// O(1) name and cycle index for top-level keys, built on first lookup (a flat shapes file
    /// holds hundreds of thousands of keys).
    names: OnceLock<DirIndex>,
    /// Bounded LRU cache of subdirectory key lists and latest-cycle indexes, keyed by `key.seek_key`.
    dir_cache: Mutex<DirCache>,
    /// Cached parsed file-level `TStreamerInfo` list, populated lazily on first use.
    streamer_infos_cache: OnceLock<Arc<Vec<crate::streamer_info::StreamerInfo>>>,
    /// Cached parsed streamer-info table, populated lazily on first use.
    streamer_table: OnceLock<Arc<crate::members::StreamerTable>>,
    /// Thread count for parallel basket and RNTuple page decompression (`0` = auto, `1` = single-threaded).
    decompression_threads: AtomicUsize,
}

/// A tree (a `TTree`, `TNtuple` or `TNtupleD`) found by `RootFile::trees_listing`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListedTree {
    /// `name`, or `dir/sub/name` inside TDirectories (what `RootFile::tree_at` takes).
    pub path: String,
    pub entries: i64,
    /// Top-level branches.
    pub branches: usize,
}

/// The trees and RNTuples of a file, breadth first: the top directory's in key order, then those one directory down
/// (directories in key order), and so on.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TreeListing {
    pub trees: Vec<ListedTree>,
    /// Paths of RNTuple keys (`ROOT::RNTuple`, read by `rntuple_at`; `ROOT::Experimental::RNTuple`, the pre-release format, which it refuses).
    pub rntuples: Vec<String>,
    /// Directories left unopened because of the listing's bounds (`LISTING_DEPTH`, `LISTING_DIRECTORIES`): trees
    /// inside them are not listed.
    pub unopened: usize,
}

/// How deep `trees_listing` looks: trees in `a/b/c/` are listed, `a/b/c/d/` is not opened.
pub const LISTING_DEPTH: usize = 3;
/// How many directories `trees_listing` opens at most. The directories of one level are opened together, so a
/// listing takes about three coalesced reads per level, not per directory (which matters over XRootD).
pub const LISTING_DIRECTORIES: usize = 64;

/// Whether a key's class is a tree: a `TTree`, or a `TNtuple`/`TNtupleD` (a TTree of float or double leaves).
pub fn is_tree(class: &str) -> bool {
    matches!(class, "TTree" | "TNtuple" | "TNtupleD")
}

/// The tree behind `key` from its object bytes: a `TTree`, or a `TNtuple`/`TNtupleD`, whose object is a version
/// header, then its TTree base, then `fNvar`.
fn tree_from_object(key: &Key, object: &[u8], origin: u64) -> Result<Tree> {
    let (record, origin) = tree_record(&key.class_name, object, origin)?;
    parse_tree(record, origin)
}

/// The TTree record in the object bytes of a tree of this class, and its origin.
pub(crate) fn tree_record<'a>(
    class: &str,
    object: &'a [u8],
    origin: u64,
) -> Result<(&'a [u8], u64)> {
    if class == "TTree" {
        return Ok((object, origin));
    }
    let mut c = Cursor::new(object, origin);
    c.version()?;
    let at = c.pos();
    Ok((&object[at..], origin + at as u64))
}

/// Whether a key's class is an RNTuple (ROOT 6.34+ `ROOT::RNTuple`, earlier `ROOT::Experimental::RNTuple`).
pub fn is_rntuple(class: &str) -> bool {
    matches!(class, "ROOT::RNTuple" | "ROOT::Experimental::RNTuple")
}

/// The key of each name with the highest cycle (a tree saved twice keeps its older copy as cycle 1), in the order
/// the names first appear.
pub fn latest_cycles(keys: &[Key]) -> Vec<&Key> {
    let mut out: Vec<&Key> = Vec::new();
    let mut at: HashMap<&str, usize> = HashMap::new();
    for key in keys {
        match at.get(key.name.as_str()) {
            Some(&i) if out[i].cycle < key.cycle => out[i] = key,
            Some(_) => {}
            None => {
                at.insert(&key.name, out.len());
                out.push(key);
            }
        }
    }
    out
}

/// Errors of the source itself (a listing stops on them) rather than of one object's contents (it skips those).
fn source_error(error: &Error) -> bool {
    matches!(
        error,
        Error::Io(_) | Error::Remote(_) | Error::SourceChanged(_)
    )
}

/// Enough for the header and the top directory record even under a long file name (a CMS ntuple name puts it near
/// byte 412), so a remote open costs two requests, not three.
const FIRST_READ: u64 = 2048;
/// Baskets kept per file across all branches (a RAW basket is up to ~10 MB inflated).
pub const DEFAULT_BASKET_CACHE: usize = 6;

#[cfg(feature = "remote")]
impl RootFile<crate::remote::RemoteFile> {
    /// Open a remote ROOT file at a `root://`, `davs://`, `https://`, or `http://` URL using
    /// default [`crate::remote::RemoteOptions`] (auto-discovering the local VOMS proxy).
    pub fn open_url(url: &str) -> Result<Self> {
        Self::open(crate::remote::RemoteFile::open(url)?)
    }

    /// Open a remote ROOT file with custom [`crate::remote::RemoteOptions`].
    pub fn open_url_with(url: &str, options: crate::remote::RemoteOptions) -> Result<Self> {
        Self::open(crate::remote::RemoteFile::open_with(url, options)?)
    }
}

#[cfg(feature = "remote")]
impl RootFile<crate::remote::AnySource> {
    /// Open either a local filesystem path (`file://` or plain path) or a remote URL (`root://`,
    /// `davs://`, `https://`, `http://`).
    pub fn open_any(location: &str) -> Result<Self> {
        Self::open(crate::remote::AnySource::open(location)?)
    }

    /// Open a local path or remote URL, reusing `client` for remote transfers.
    pub fn open_any_with(location: &str, client: &crate::remote::RemoteClient) -> Result<Self> {
        Self::open(crate::remote::AnySource::open_with(location, client)?)
    }
}

impl<S: ByteSource> RootFile<S> {
    pub fn open(source: S) -> Result<Self> {
        let source = Counting::new(source);
        let size = source.len();
        let first = FIRST_READ.min(size);
        let mut head = vec![0u8; first as usize];
        source.read_at(0, &mut head)?;
        let header = parse_header(&head)?;
        if header.end > size {
            return Err(Error::SourceChanged(format!(
                "header says the file ends at {} but the source has {size} bytes",
                header.end
            )));
        }

        // The directory record follows the key + name of the top directory.
        let dir_start = header
            .begin
            .checked_add(header.nbytes_name as u64)
            .filter(|&start| start < size)
            .ok_or_else(|| {
                Error::format(
                    header.begin,
                    format!("top directory starts past end of file ({size} bytes)"),
                )
            })?;
        let dir_len = 64u64;
        let dir_bytes = if dir_start
            .checked_add(dir_len)
            .is_some_and(|end| end <= head.len() as u64)
        {
            head[dir_start as usize..(dir_start + dir_len) as usize].to_vec()
        } else {
            let mut buf = vec![0u8; dir_len.min(size - dir_start) as usize];
            source.read_at(dir_start, &mut buf)?;
            buf
        };
        let directory = parse_directory(&dir_bytes, dir_start)?;

        let nbytes_keys = usize::try_from(directory.nbytes_keys)
            .ok()
            .filter(|&len| directory.seek_keys.checked_add(len as u64).is_some_and(|end| end <= size))
            .ok_or_else(|| {
                Error::format(
                    directory.seek_keys,
                    format!("top directory key list of {} bytes at byte {} runs past the end of the file ({size} bytes)", directory.nbytes_keys, directory.seek_keys),
                )
            })?;
        let mut list = vec![0u8; nbytes_keys];
        source.read_at(directory.seek_keys, &mut list)?;
        let keys = parse_key_list(&list, directory.seek_keys)?;
        Ok(RootFile {
            source,
            header,
            directory,
            keys,
            baskets: BasketCache::new(DEFAULT_BASKET_CACHE),
            names: OnceLock::new(),
            dir_cache: Mutex::new(DirCache::default()),
            streamer_infos_cache: OnceLock::new(),
            streamer_table: OnceLock::new(),
            decompression_threads: AtomicUsize::new(0),
        })
    }

    pub fn header(&self) -> &FileHeader {
        &self.header
    }

    pub fn directory(&self) -> &Directory {
        &self.directory
    }

    pub fn keys(&self) -> &[Key] {
        &self.keys
    }

    pub fn source(&self) -> &Counting<S> {
        &self.source
    }

    pub fn stats(&self) -> ReadStats {
        self.source.stats()
    }

    /// Enable or disable recording individual [`crate::source::ReadRange`] entries in
    /// [`ReadStats::ranges`] (disabled by default to avoid unbounded memory growth).
    /// Disabling tracing clears any recorded ranges; aggregate counters (`requests`, `bytes`,
    /// `range_count`) are always maintained.
    pub fn trace_ranges(&self, on: bool) {
        self.source.trace_ranges(on);
    }

    /// Set the thread count used for parallel basket and RNTuple page decompression.
    ///
    /// - `0` (default): automatic (`available_parallelism().min(8)`).
    /// - `1`: single-threaded (never spawns worker threads).
    /// - `N > 1`: up to `N` worker threads (capped at 32).
    ///
    /// Small reads below the parallel byte threshold or with fewer than two baskets/pages always
    /// run inline on the calling thread regardless of this setting.
    pub fn set_decompression_threads(&self, threads: usize) {
        self.decompression_threads.store(threads, Ordering::Relaxed);
    }

    /// Configured decompression thread setting (`0` = auto, `1` = single-threaded, `N > 1` = up to `N`).
    pub fn decompression_threads(&self) -> usize {
        self.decompression_threads.load(Ordering::Relaxed)
    }

    /// Cached file-level `TStreamerInfo` list, read and parsed from disk at most once per `RootFile`.
    pub(crate) fn cached_streamer_infos(
        &self,
    ) -> Result<Arc<Vec<crate::streamer_info::StreamerInfo>>> {
        if let Some(infos) = self.streamer_infos_cache.get() {
            return Ok(Arc::clone(infos));
        }
        let infos = Arc::new(self.streamer_infos()?);
        let _ = self.streamer_infos_cache.set(Arc::clone(&infos));
        Ok(self
            .streamer_infos_cache
            .get()
            .map(Arc::clone)
            .unwrap_or(infos))
    }

    /// Cached reusable [`crate::members::StreamerTable`] built from the file's `TStreamerInfo` list
    /// on first call.
    pub fn streamer_table(&self) -> Result<Arc<crate::members::StreamerTable>> {
        if let Some(table) = self.streamer_table.get() {
            return Ok(Arc::clone(table));
        }
        let infos = self.cached_streamer_infos()?;
        let table = Arc::new(crate::members::StreamerTable::new(&infos));
        let _ = self.streamer_table.set(Arc::clone(&table));
        Ok(self.streamer_table.get().map(Arc::clone).unwrap_or(table))
    }

    /// Read any `TKey` object generically through the file's `TStreamerInfo`-driven object engine.
    pub fn read_streamed(&self, key: &Key) -> Result<crate::members::StreamedObject> {
        let table = self.streamer_table()?;
        let (object, origin) = self.read_object(key)?;
        crate::members::parse_object_deep(&table, &key.class_name, &object, origin)
    }

    /// Read the object at `path` generically through the file's `TStreamerInfo`-driven object engine.
    pub fn read_streamed_at(&self, path: &str) -> Result<crate::members::StreamedObject> {
        self.read_streamed(&self.key_at(path)?)
    }

    pub fn read(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let size = self.source.len();
        if offset.checked_add(len as u64).is_none_or(|end| end > size) {
            return Err(Error::format(
                offset,
                format!("read of {len} bytes at byte {offset} runs past the end of the file ({size} bytes)"),
            ));
        }
        let mut buf = vec![0u8; len];
        self.source.read_at(offset, &mut buf)?;
        Ok(buf)
    }

    /// Lazily initialized O(1) index of the top-level directory's keys.
    fn root_index(&self) -> &DirIndex {
        self.names.get_or_init(|| DirIndex::new(&self.keys))
    }

    /// Top-level key matching `name` (`"obj"` for the highest cycle, or `"obj;cycle"` for an
    /// explicit cycle `>= 1`).
    pub fn key(&self, name: &str) -> Result<&Key> {
        self.root_index()
            .lookup(&self.keys, name)?
            .ok_or_else(|| Error::KeyNotFound(name.to_string()))
    }

    /// Cached handle to the top-level directory of this file.
    pub fn root_dir(&self) -> DirHandle<'_, S> {
        DirHandle {
            file: self,
            path: String::new(),
            source: DirSource::Root {
                keys: &self.keys,
                index: self.root_index(),
            },
        }
    }

    /// Cached handle to the `TDirectory` at `path` (`""` or `"/"` for the top directory, or
    /// `"dir/sub"` at any depth; leading, trailing, and repeated `/` separators are ignored).
    pub fn dir_at(&self, path: &str) -> Result<DirHandle<'_, S>> {
        let parts: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
        if parts.is_empty() {
            return Ok(self.root_dir());
        }
        let listing = self.walk_directory_parts(&parts, path.trim_matches('/'))?;
        Ok(DirHandle {
            file: self,
            path: parts.join("/"),
            source: DirSource::Sub(listing),
        })
    }

    /// Read and decompress the object behind `key`; returns the object bytes
    /// (without the key header) and the key length, which is the buffer
    /// origin for back-references inside the object.
    pub fn read_object(&self, key: &Key) -> Result<(Vec<u8>, u64)> {
        let raw = self.read(key.seek_key, key.nbytes as usize)?;
        object_from_raw(key, &raw)
    }

    /// The top-level tree `name` (a `TTree`, `TNtuple` or `TNtupleD`).
    pub fn tree(&self, name: &str) -> Result<Tree> {
        let key = self.key(name)?;
        if !is_tree(&key.class_name) {
            return Err(Error::KeyNotFound(format!(
                "{name} is a {} not a TTree",
                key.class_name
            )));
        }
        let (object, origin) = self.read_object(key)?;
        tree_from_object(key, &object, origin)
    }

    /// The tree at `path`: a top-level `name` or `dir/sub/name` inside TDirectories (the highest cycle of each
    /// name, as `key`). Any depth; a leading `/` is ignored.
    pub fn tree_at(&self, path: &str) -> Result<Tree> {
        let key = self.tree_key(path)?;
        let (object, origin) = self.read_object(&key)?;
        tree_from_object(&key, &object, origin)
    }

    /// A tree's entries without reading its branch records, which are most of a large tree's record (5.6 MB of a
    /// 275-branch ntuple): the record's first kilobytes hold fEntries, and zlib and zstd decode from the start. Any
    /// other compression, class or layout reads the whole tree, as `tree_at`.
    pub fn tree_entries(&self, path: &str) -> Result<i64> {
        let key = self.tree_key(path)?;
        if key.class_name == "TTree" {
            let raw = self.read(
                key.seek_key,
                (key.nbytes as usize).min(key.key_len as usize + 16 * 1024),
            )?;
            let body = raw.get(key.key_len as usize..).unwrap_or_default();
            let prefix = if key.compressed() {
                decompress_prefix(body, 4096)?
            } else {
                Some(body.to_vec())
            };
            if let Some(entries) = prefix.as_deref().and_then(crate::tree::entries_from_start) {
                return Ok(entries);
            }
        }
        Ok(self.tree_at(path)?.entries)
    }

    /// The key of the tree at `path`, as `tree_at` finds it.
    pub fn tree_key(&self, path: &str) -> Result<Key> {
        let key = self.key_at(path)?;
        if !is_tree(&key.class_name) {
            return Err(Error::KeyNotFound(format!(
                "{} is a {} not a TTree",
                path.trim_matches('/'),
                key.class_name
            )));
        }
        Ok(key)
    }

    /// Cached subdirectory listing for `key` (verified to be a `TDirectory*`).
    fn directory_listing(&self, key: &Key) -> Result<Arc<DirListing>> {
        if !key.class_name.starts_with("TDirectory") {
            return Err(Error::KeyNotFound(format!(
                "{} is a {} not a TDirectory",
                key.name, key.class_name
            )));
        }
        if let Some(hit) = self
            .dir_cache
            .lock()
            .expect("dir cache lock")
            .get(key.seek_key)
        {
            return Ok(hit);
        }
        let (object, origin) = self.read_object(key)?;
        let directory = parse_directory(&object, key.seek_key + origin)?;
        let keys = if directory.nbytes_keys == 0 {
            Vec::new()
        } else {
            parse_key_list(
                &self.read(directory.seek_keys, directory.nbytes_keys as usize)?,
                directory.seek_keys,
            )?
        };
        let listing = Arc::new(DirListing::new(keys));
        self.dir_cache
            .lock()
            .expect("dir cache lock")
            .insert(key.seek_key, Arc::clone(&listing));
        Ok(listing)
    }

    /// Walk non-empty directory segments `dirs`, returning the cached [`DirListing`] of the final directory.
    fn walk_directory_parts(&self, dirs: &[&str], display_path: &str) -> Result<Arc<DirListing>> {
        let mut current: Option<Arc<DirListing>> = None;
        for &dir in dirs {
            let key = match &current {
                None => self.root_index().lookup(&self.keys, dir)?.cloned(),
                Some(listing) => listing.get(dir)?.cloned(),
            };
            let key = key
                .filter(|k| k.class_name.starts_with("TDirectory"))
                .ok_or_else(|| Error::KeyNotFound(format!("{display_path}: no directory {dir}")))?;
            current = Some(self.directory_listing(&key)?);
        }
        Ok(current.expect("dirs is non-empty"))
    }

    /// Walk directory components in `path`, returning `None` for the top directory or the cached
    /// [`DirListing`] of the final subdirectory.
    fn directory_listing_at(&self, path: &str) -> Result<Option<Arc<DirListing>>> {
        let parts: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
        if parts.is_empty() {
            return Ok(None);
        }
        Ok(Some(
            self.walk_directory_parts(&parts, path.trim_matches('/'))?,
        ))
    }

    /// The key of the object at `path`: a top-level `name` or `dir/sub/name` inside TDirectories,
    /// selecting the highest cycle by default or a specific cycle via `"name;cycle"` (e.g.
    /// `"deep/a/b/h2;1"`). Any depth; leading, trailing, and repeated `/` separators are ignored.
    pub fn key_at(&self, path: &str) -> Result<Key> {
        let parts: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
        let Some((&name, dirs)) = parts.split_last() else {
            return Err(Error::KeyNotFound(path.trim_matches('/').to_string()));
        };
        if dirs.is_empty() {
            return self.key(name).cloned();
        }
        let listing = self.walk_directory_parts(dirs, &dirs.join("/"))?;
        listing
            .get(name)?
            .cloned()
            .ok_or_else(|| Error::KeyNotFound(parts.join("/")))
    }

    /// The keys of the TDirectory at `path` (`dir/sub`; `""` or `/` for the top directory), every cycle, in the
    /// order of its key list (`latest_cycles` keeps the highest cycle of each name).
    pub fn directory_keys_at(&self, path: &str) -> Result<Vec<Key>> {
        match self.directory_listing_at(path)? {
            None => Ok(self.keys.clone()),
            Some(listing) => Ok(listing.keys.clone()),
        }
    }

    /// The one-dimensional histogram (`TH1C`, `TH1S`, `TH1I`, `TH1L`, `TH1F`, `TH1D`) behind `key`.
    pub fn histogram(&self, key: &Key) -> Result<Histogram1D> {
        let (object, origin) = self.read_object(key)?;
        parse_histogram1d(&key.class_name, &object, origin).map_err(|e| match e {
            Error::Format { offset, message } => {
                Error::format(offset, format!("histogram {}: {message}", key.name))
            }
            other => other,
        })
    }

    /// The one-dimensional histogram (`TH1C` ... `TH1D`) at `path`, found as `key_at` finds it.
    pub fn histogram_at(&self, path: &str) -> Result<Histogram1D> {
        let key = self.key_at(path)?;
        self.histogram(&key)
    }

    /// The keys of the TDirectory behind `key`.
    pub fn directory_keys(&self, key: &Key) -> Result<Vec<Key>> {
        Ok(self.directory_listing(key)?.keys.clone())
    }

    /// Every tree of the file with its entries and top-level branches, and every RNTuple, looking at most
    /// `LISTING_DEPTH` directories down and opening at most `LISTING_DIRECTORIES` directories (the shallower first).
    /// A tree or directory that cannot be parsed is left out; a failing source is an error.
    pub fn trees_listing(&self) -> Result<TreeListing> {
        self.walk_trees(LISTING_DEPTH, LISTING_DIRECTORIES)
    }

    /// Breadth first, one level at a time: the trees of every directory of the level in one coalesced read, then the
    /// level's subdirectories in two (their records, then their key lists).
    fn walk_trees(&self, depth: usize, directories: usize) -> Result<TreeListing> {
        let mut listing = TreeListing::default();
        let mut budget = directories;
        // The directories of this level: (path prefix, keys).
        let mut level: Vec<(String, Vec<Key>)> = vec![(String::new(), self.keys.clone())];
        for down in 0..=depth {
            let mut trees: Vec<(String, &Key)> = Vec::new();
            let mut subdirectories: Vec<(String, &Key)> = Vec::new();
            for (prefix, keys) in &level {
                for key in latest_cycles(keys) {
                    let path = format!("{prefix}{}", key.name);
                    if is_tree(&key.class_name) {
                        trees.push((path, key));
                    } else if is_rntuple(&key.class_name) {
                        listing.rntuples.push(path);
                    } else if key.class_name.starts_with("TDirectory") {
                        subdirectories.push((path, key));
                    }
                }
            }
            let spans: Vec<(u64, u64)> = trees
                .iter()
                .map(|(_, k)| (k.seek_key, k.nbytes as u64))
                .collect();
            for ((path, key), raw) in trees.iter().zip(self.read_span_slices(&spans)?) {
                match object_from_raw(key, &raw)
                    .and_then(|(object, origin)| tree_from_object(key, &object, origin))
                {
                    Ok(tree) => listing.trees.push(ListedTree {
                        path: path.clone(),
                        entries: tree.entries,
                        branches: tree.branches.len(),
                    }),
                    Err(e) if source_error(&e) => return Err(e),
                    Err(_) => {}
                }
            }
            let open = if down < depth {
                subdirectories.len().min(budget)
            } else {
                0
            };
            budget -= open;
            listing.unopened += subdirectories.len() - open;
            let next = self.directories(&subdirectories[..open])?;
            level = next;
            if level.is_empty() {
                break;
            }
        }
        Ok(listing)
    }

    /// The keys of several TDirectories `(path, key)`, each as `("path/", keys)`, in two coalesced reads: their
    /// records, then their key lists. One that cannot be parsed is left out; a failing source is an error.
    fn directories(&self, directories: &[(String, &Key)]) -> Result<Vec<(String, Vec<Key>)>> {
        let spans: Vec<(u64, u64)> = directories
            .iter()
            .map(|(_, k)| (k.seek_key, k.nbytes as u64))
            .collect();
        let mut records = Vec::new();
        for ((path, key), raw) in directories.iter().zip(self.read_span_slices(&spans)?) {
            match object_from_raw(key, &raw)
                .and_then(|(object, origin)| parse_directory(&object, key.seek_key + origin))
            {
                Ok(directory) if directory.nbytes_keys > 0 => {
                    records.push((format!("{path}/"), key.seek_key, directory))
                }
                Ok(_) => {
                    self.dir_cache
                        .lock()
                        .expect("dir cache lock")
                        .insert(key.seek_key, Arc::new(DirListing::new(Vec::new())));
                }
                Err(e) if source_error(&e) => return Err(e),
                Err(_) => {}
            }
        }
        let spans: Vec<(u64, u64)> = records
            .iter()
            .map(|(_, _, d)| (d.seek_keys, d.nbytes_keys as u64))
            .collect();
        let mut out = Vec::new();
        for ((prefix, seek_key, directory), list) in
            records.into_iter().zip(self.read_span_slices(&spans)?)
        {
            match parse_key_list(&list, directory.seek_keys) {
                Ok(keys) => {
                    let listing = Arc::new(DirListing::new(keys.clone()));
                    self.dir_cache
                        .lock()
                        .expect("dir cache lock")
                        .insert(seek_key, listing);
                    out.push((prefix, keys));
                }
                Err(e) if source_error(&e) => return Err(e),
                Err(_) => {}
            }
        }
        Ok(out)
    }

    /// Several trees at once, their keys read in as few requests as possible
    /// (the metadata trees of a CMS file sit next to each other at its tail).
    /// Names without a tree key are skipped.
    pub fn trees(&self, names: &[&str]) -> Result<Vec<Tree>> {
        let keys: Vec<&Key> = names
            .iter()
            .filter_map(|n| self.key(n).ok())
            .filter(|k| is_tree(&k.class_name))
            .collect();
        let spans: Vec<(u64, u64)> = keys.iter().map(|k| (k.seek_key, k.nbytes as u64)).collect();
        let raws = self.read_span_slices(&spans)?;
        keys.iter()
            .zip(raws)
            .map(|(key, raw)| {
                let (object, origin) = object_from_raw(key, &raw)?;
                tree_from_object(key, &object, origin)
            })
            .collect()
    }

    /// Read byte spans `(offset, length)` as zero-copy [`SpanBytes`] views into shared coalesced buffers.
    pub(crate) fn read_span_slices(&self, spans: &[(u64, u64)]) -> Result<Vec<SpanBytes>> {
        read_span_slices_from(&self.source, spans, "read")
    }

    /// Read byte spans `(offset, length)`, merging spans at most 8 kB apart
    /// (one more read costs about what 8 kB more of one does, from the page
    /// cache) into ranges of at most `MOST_JOINED` (`source::joined`), asking for all ranges at
    /// once (`ByteSource::read_ranges`: one round trip over XRootD); returns
    /// each span's bytes in the order given.
    pub fn read_spans(&self, spans: &[(u64, u64)]) -> Result<Vec<Vec<u8>>> {
        let total: u64 = spans
            .iter()
            .try_fold(0u64, |acc, &(_, len)| acc.checked_add(len))
            .ok_or_else(|| Error::format(0, "requested byte spans total length overflows"))?;
        let budget = self.source.len().saturating_mul(2).max(1 << 20);
        if total > budget {
            return Err(Error::format(
                0,
                format!("requested spans total {total} bytes, exceeding overlap copy budget of {budget} bytes"),
            ));
        }
        let slices = self.read_span_slices(spans)?;
        Ok(slices.into_iter().map(|s| s.as_slice().to_vec()).collect())
    }
}

/// Backing storage for a [`DirHandle`]: borrows the top-level directory directly or shares a
/// cached subdirectory [`DirListing`] via `Arc`.
#[derive(Clone)]
enum DirSource<'a> {
    Root {
        keys: &'a [Key],
        index: &'a DirIndex,
    },
    Sub(Arc<DirListing>),
}

/// Cached handle to a `TDirectory` (or top-level file directory) inside a [`RootFile`].
///
/// Key lists and name/cycle indexes are backed by the file's directory cache so repeated lookups,
/// subdirectory navigation, and object reads avoid re-reading directory records from disk.
pub struct DirHandle<'a, S: ByteSource> {
    file: &'a RootFile<S>,
    path: String,
    source: DirSource<'a>,
}

impl<S: ByteSource> Clone for DirHandle<'_, S> {
    fn clone(&self) -> Self {
        DirHandle {
            file: self.file,
            path: self.path.clone(),
            source: self.source.clone(),
        }
    }
}

impl<'a, S: ByteSource> DirHandle<'a, S> {
    /// Underlying [`RootFile`].
    pub fn file(&self) -> &'a RootFile<S> {
        self.file
    }

    /// Normalized path of this directory (`""` for the top-level directory, or `"dir/sub"`).
    pub fn path(&self) -> &str {
        &self.path
    }

    /// All keys in this directory (every cycle, in file order).
    pub fn keys(&self) -> &[Key] {
        match &self.source {
            DirSource::Root { keys, .. } => keys,
            DirSource::Sub(listing) => &listing.keys,
        }
    }

    fn index(&self) -> &DirIndex {
        match &self.source {
            DirSource::Root { index, .. } => index,
            DirSource::Sub(listing) => &listing.index,
        }
    }

    /// Highest cycle of each key name in this directory, in first-appearance order.
    pub fn latest(&self) -> impl Iterator<Item = &Key> {
        let keys = self.keys();
        self.index().latest_order.iter().map(move |&i| &keys[i])
    }

    /// O(1) key lookup in this directory supporting both `"name"` (highest cycle) and
    /// `"name;cycle"` (explicit positive cycle `>= 1`).
    pub fn key(&self, name: &str) -> Result<&Key> {
        let keys = self.keys();
        self.index().lookup(keys, name)?.ok_or_else(|| {
            let full = if self.path.is_empty() {
                name.to_string()
            } else {
                format!("{}/{name}", self.path)
            };
            Error::KeyNotFound(full)
        })
    }

    /// Cached handle to subdirectory `name` (or relative path `"sub/nested"`) beneath this directory.
    pub fn dir(&self, name: &str) -> Result<DirHandle<'a, S>> {
        let parts: Vec<&str> = name.split('/').filter(|s| !s.is_empty()).collect();
        let Some((&first, rest)) = parts.split_first() else {
            return Err(Error::KeyNotFound(name.to_string()));
        };
        let first_key = self.key(first)?.clone();
        if !first_key.class_name.starts_with("TDirectory") {
            return Err(Error::KeyNotFound(format!(
                "{} is a {} not a TDirectory",
                first_key.name, first_key.class_name
            )));
        }
        let mut current = self.file.directory_listing(&first_key)?;
        for &seg in rest {
            let key = current
                .get(seg)?
                .cloned()
                .filter(|k| k.class_name.starts_with("TDirectory"))
                .ok_or_else(|| {
                    let prefix = if self.path.is_empty() {
                        parts.join("/")
                    } else {
                        format!("{}/{}", self.path, parts.join("/"))
                    };
                    Error::KeyNotFound(format!("{prefix}: no directory {seg}"))
                })?;
            current = self.file.directory_listing(&key)?;
        }
        let path = if self.path.is_empty() {
            parts.join("/")
        } else {
            format!("{}/{}", self.path, parts.join("/"))
        };
        Ok(DirHandle {
            file: self.file,
            path,
            source: DirSource::Sub(current),
        })
    }

    /// The tree (`TTree`, `TNtuple`, or `TNtupleD`) named `name` (`"t"` or `"t;cycle"`) in this directory.
    pub fn tree(&self, name: &str) -> Result<Tree> {
        let key = self.key(name)?;
        if !is_tree(&key.class_name) {
            return Err(Error::KeyNotFound(format!(
                "{name} is a {} not a TTree",
                key.class_name
            )));
        }
        let (object, origin) = self.file.read_object(key)?;
        tree_from_object(key, &object, origin)
    }

    /// The one-dimensional histogram (`TH1C`..=`TH1D`) named `name` in this directory.
    pub fn histogram(&self, name: &str) -> Result<Histogram1D> {
        self.file.histogram(self.key(name)?)
    }

    /// The two-dimensional histogram (`TH2C`..=`TH2D`) named `name` in this directory.
    pub fn histogram2d(&self, name: &str) -> Result<crate::histogram::Histogram2D> {
        self.file.histogram2d(self.key(name)?)
    }

    /// The three-dimensional histogram (`TH3C`..=`TH3D`) named `name` in this directory.
    pub fn histogram3d(&self, name: &str) -> Result<crate::histogram::Histogram3D> {
        self.file.histogram3d(self.key(name)?)
    }

    /// The histogram of any dimension (`TH1*`, `TH2*`, `TH3*`) named `name` in this directory.
    pub fn any_histogram(&self, name: &str) -> Result<crate::histogram::AnyHistogram> {
        self.file.any_histogram(self.key(name)?)
    }

    /// The `TProfile` named `name` in this directory.
    pub fn profile(&self, name: &str) -> Result<crate::profile::Profile> {
        self.file.profile(self.key(name)?)
    }

    /// The `TProfile2D` named `name` in this directory.
    pub fn profile2d(&self, name: &str) -> Result<crate::profile::Profile2D> {
        self.file.profile2d(self.key(name)?)
    }

    /// The `TProfile3D` named `name` in this directory.
    pub fn profile3d(&self, name: &str) -> Result<crate::profile::Profile3D> {
        self.file.profile3d(self.key(name)?)
    }

    /// The `TEfficiency` named `name` in this directory.
    pub fn efficiency(&self, name: &str) -> Result<crate::efficiency::Efficiency> {
        self.file.efficiency(self.key(name)?)
    }

    /// The graph (`TGraph`, `TGraphErrors`, `TGraphAsymmErrors`) named `name` in this directory.
    pub fn graph(&self, name: &str) -> Result<crate::graph::Graph> {
        self.file.graph(self.key(name)?)
    }

    /// The 2D graph (`TGraph2D*`) named `name` in this directory.
    pub fn graph2d(&self, name: &str) -> Result<crate::graph::Graph2D> {
        self.file.graph2d(self.key(name)?)
    }

    /// The Format 1.0 `ROOT::RNTuple` named `name` in this directory.
    pub fn rntuple(&self, name: &str) -> Result<crate::rntuple::RNTuple> {
        self.file.rntuple(self.key(name)?)
    }

    /// The `TParameter<T>` named `name` in this directory.
    pub fn parameter(&self, name: &str) -> Result<crate::analysis::Parameter> {
        self.file.parameter(self.key(name)?)
    }

    /// The `RooWorkspace` named `name` in this directory (hydrating external dataset trees in this directory).
    pub fn workspace(&self, name: &str) -> Result<crate::roofit::Workspace> {
        let key = self.key(name)?;
        if self.path.is_empty() {
            self.file.workspace(key)
        } else {
            self.file.workspace_at(&format!("{}/{name}", self.path))
        }
    }

    /// The `RooFitResult` named `name` in this directory.
    pub fn fit_result(&self, name: &str) -> Result<crate::roofit::FitResult> {
        self.file.fit_result(self.key(name)?)
    }

    /// Read any key named `name` in this directory generically through the file's `TStreamerInfo` engine.
    pub fn read_streamed(&self, name: &str) -> Result<crate::members::StreamedObject> {
        self.file.read_streamed(self.key(name)?)
    }
}

/// The object behind `key` from the key's on-disk bytes (`nbytes` from `seek_key`).
pub(crate) fn object_from_raw(key: &Key, raw: &[u8]) -> Result<(Vec<u8>, u64)> {
    let mut c = Cursor::new(raw, 0);
    let on_disk = parse_key(&mut c)
        .map_err(|e| Error::format(key.seek_key, format!("re-reading key {}: {e}", key.name)))?;
    // ROOT writes the class of a directory's own key header as `TDirectory` whatever the directory's class ("so that
    // the file can be read by ancient version of ROOT", TKey::FillBuffer), while the key lists of ROOT 5 files name
    // it `TDirectoryFile`: the two are the same class here.
    let directory = |class: &str| matches!(class, "TDirectory" | "TDirectoryFile");
    let same_class = on_disk.class_name == key.class_name
        || (directory(&on_disk.class_name) && directory(&key.class_name));
    if on_disk.name != key.name || !same_class || on_disk.obj_len != key.obj_len {
        return Err(Error::SourceChanged(format!(
            "key {} at {} no longer matches the directory listing",
            key.name, key.seek_key
        )));
    }
    let body = raw
        .get(key.key_len as usize..)
        .ok_or_else(|| Error::format(key.seek_key, "key shorter than its header"))?;
    let object = if key.compressed() {
        decompress(body, key.obj_len as usize)?
    } else {
        body.get(..key.obj_len as usize)
            .ok_or_else(|| Error::format(key.seek_key, "object shorter than its length"))?
            .to_vec()
    };
    Ok((object, key.key_len as u64))
}

pub fn parse_header(head: &[u8]) -> Result<FileHeader> {
    if head.len() < 4 || &head[0..4] != b"root" {
        return Err(Error::format(0, "not a ROOT file (missing 'root' magic)"));
    }
    let mut c = Cursor::new(head, 0);
    c.skip(4)?;
    let version = c.u32()?;
    let begin = c.u32()? as u64;
    let large = (version as i32) >= 1_000_000;
    let (end, seek_free) = if large {
        (c.u64()?, c.u64()?)
    } else {
        (c.u32()? as u64, c.u32()? as u64)
    };
    let nbytes_free = c.u32()?;
    let nfree = c.u32()?;
    let nbytes_name = c.u32()?;
    let units = c.u8()?;
    let compress = c.u32()?;
    let seek_info = if large { c.u64()? } else { c.u32()? as u64 };
    let nbytes_info = c.u32()?;
    let uuid_version = c.u16()?;
    let _ = uuid_version;
    let uuid: [u8; 16] = c.bytes(16)?.try_into().unwrap();
    Ok(FileHeader {
        version,
        begin,
        end,
        seek_free,
        nbytes_free,
        nfree,
        nbytes_name,
        units,
        compress,
        seek_info,
        nbytes_info,
        uuid,
    })
}

pub fn parse_directory(bytes: &[u8], origin: u64) -> Result<Directory> {
    let mut c = Cursor::new(bytes, origin);
    let version = c.u16()?;
    let _datime_c = c.u32()?;
    let _datime_m = c.u32()?;
    let nbytes_keys = c.u32()?;
    let nbytes_name = c.u32()?;
    let (seek_dir, seek_parent, seek_keys) = if (version as i16) > 1000 {
        (c.u64()?, c.u64()?, c.u64()?)
    } else {
        (c.u32()? as u64, c.u32()? as u64, c.u32()? as u64)
    };
    Ok(Directory {
        version,
        nbytes_keys,
        nbytes_name,
        seek_dir,
        seek_parent,
        seek_keys,
    })
}

pub fn parse_key_list(bytes: &[u8], origin: u64) -> Result<Vec<Key>> {
    // Shortest serialized TKey (32-bit seeks, three empty strings): 26 + 3 = 29 bytes.
    const MIN_KEY_BYTES: usize = 29;
    let mut c = Cursor::new(bytes, origin);
    let list_key = parse_key(&mut c)?;
    c.seek(list_key.key_len as usize)?;
    let n = c.u32()? as usize;
    if n > c.remaining() / MIN_KEY_BYTES {
        return Err(c.error(format!(
            "key list claims {n} keys in {} remaining bytes",
            c.remaining()
        )));
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(parse_key(&mut c)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::LocalFile;

    fn fixture(name: &str) -> RootFile<LocalFile> {
        RootFile::open(
            LocalFile::open(format!(
                "{}/tests/vectors/{name}",
                env!("CARGO_MANIFEST_DIR")
            ))
            .unwrap(),
        )
        .unwrap()
    }

    fn paths(listing: &TreeListing) -> Vec<&str> {
        listing.trees.iter().map(|t| t.path.as_str()).collect()
    }

    #[test]
    fn the_listing_is_bounded_in_depth_and_directories() {
        // uproot_flat.root, in key order: analysis, ntuple/Events, deep/a/b/t, deep/a/b/c/hidden, other.
        let file = fixture("uproot_flat.root");
        let walk = |depth, directories| {
            let listing = file.walk_trees(depth, directories).unwrap();
            (paths(&listing).join(" "), listing.unopened)
        };
        // Breadth first: the top directory's trees, then one level down, ...; `deep/a/b/c` is past 3 levels.
        assert_eq!(
            walk(LISTING_DEPTH, LISTING_DIRECTORIES),
            ("analysis other ntuple/Events deep/a/b/t".into(), 1)
        );
        assert_eq!(
            walk(4, LISTING_DIRECTORIES),
            (
                "analysis other ntuple/Events deep/a/b/t deep/a/b/c/hidden".into(),
                0
            )
        );
        assert_eq!(walk(0, LISTING_DIRECTORIES), ("analysis other".into(), 2));
        // One directory: `ntuple` (the first in key order); `deep` is not opened.
        assert_eq!(
            walk(LISTING_DEPTH, 1),
            ("analysis other ntuple/Events".into(), 1)
        );
        // `ntuple`, `deep`, `deep/a` use up three; `deep/a/b` is not opened.
        assert_eq!(
            walk(LISTING_DEPTH, 3),
            ("analysis other ntuple/Events".into(), 1)
        );
        assert_eq!(
            walk(LISTING_DEPTH, 4),
            ("analysis other ntuple/Events deep/a/b/t".into(), 1)
        );
        // A file whose only tree lies past the bounds is not said to hold none.
        let listing = fixture("stl_vectors.root")
            .walk_trees(0, LISTING_DIRECTORIES)
            .unwrap();
        assert_eq!((listing.trees.len(), listing.unopened), (0, 1));
    }

    #[test]
    fn rntuple_classes_and_latest_cycles() {
        assert!(is_rntuple("ROOT::RNTuple") && is_rntuple("ROOT::Experimental::RNTuple"));
        assert!(!is_rntuple("TTree") && !is_rntuple("ROOT::Experimental::RNTupleModel"));
        assert!(
            is_tree("TTree")
                && is_tree("TNtuple")
                && is_tree("TNtupleD")
                && !is_tree("TH1D")
                && !is_tree("ROOT::RNTuple")
        );
        let key = |name: &str, cycle: u16| Key {
            nbytes: 0,
            version: 0,
            obj_len: 0,
            datime: 0,
            key_len: 0,
            cycle,
            seek_key: cycle as u64,
            seek_pdir: 0,
            class_name: "TTree".into(),
            name: name.into(),
            title: String::new(),
        };
        let keys = [key("Events", 1), key("other", 1), key("Events", 2)];
        let latest: Vec<(&str, u16)> = latest_cycles(&keys)
            .iter()
            .map(|k| (k.name.as_str(), k.cycle))
            .collect();
        assert_eq!(latest, [("Events", 2), ("other", 1)]);
    }

    /// A key header as ROOT writes it (small file: 32-bit seeks), followed by `body`.
    fn key_bytes(class: &str, name: &str, key_len: u16, body: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((key_len as u32 + body.len() as u32).to_be_bytes()); // fNbytes
        b.extend(4u16.to_be_bytes()); // fVersion
        b.extend((body.len() as u32).to_be_bytes()); // fObjlen
        b.extend(0u32.to_be_bytes()); // fDatime
        b.extend(key_len.to_be_bytes());
        b.extend(1u16.to_be_bytes()); // fCycle
        b.extend(801u32.to_be_bytes()); // fSeekKey
        b.extend(100u32.to_be_bytes()); // fSeekPdir
        for s in [class, name, name] {
            b.push(s.len() as u8);
            b.extend(s.as_bytes());
        }
        assert!(b.len() <= key_len as usize);
        b.resize(key_len as usize, 0);
        b.extend(body);
        b
    }

    /// ROOT 5 files list a directory's key as `TDirectoryFile` while the key header at its position says
    /// `TDirectory` (in the space of the longer name, so the listed key length holds): the same key, not a changed
    /// file. Any other difference of class, name or length is still a changed source.
    #[test]
    fn a_directory_key_is_tdirectory_on_disk_and_tdirectoryfile_in_the_list() {
        let body: Vec<u8> = (0u8..60).collect();
        // "events" as ROOT 5.28 wrote it: key length 51, as if the class name were the 10 letters of TDirectory
        let listed = |class: &str| Key {
            nbytes: 111,
            version: 4,
            obj_len: 60,
            datime: 0,
            key_len: 51,
            cycle: 1,
            seek_key: 801,
            seek_pdir: 100,
            class_name: class.into(),
            name: "events".into(),
            title: "events".into(),
        };
        let raw = key_bytes("TDirectory", "events", 51, &body);
        for class in ["TDirectoryFile", "TDirectory"] {
            assert_eq!(
                object_from_raw(&listed(class), &raw).unwrap(),
                (body.clone(), 51),
                "{class}"
            );
        }
        let changed = |key: &Key, raw: &[u8]| {
            matches!(object_from_raw(key, raw), Err(Error::SourceChanged(_)))
        };
        assert!(changed(&listed("TH1F"), &raw));
        assert!(changed(
            &listed("TDirectoryFile"),
            &key_bytes("TH1F", "events", 51, &body)
        ));
        assert!(changed(
            &listed("TDirectoryFile"),
            &key_bytes("TDirectory", "other", 51, &body)
        ));
        assert!(changed(
            &Key {
                obj_len: 59,
                ..listed("TDirectoryFile")
            },
            &raw
        ));
    }

    #[test]
    fn dir_cache_serves_repeated_key_at_double_slash_and_checks_class() {
        let file = fixture("uproot_flat.root");
        let before = file.stats().requests;
        let expected = file.key_at("deep/a/b/t").unwrap();
        for _ in 0..1000 {
            let k = file.key_at("deep/a/b/t").unwrap();
            assert_eq!(k.seek_key, expected.seek_key);
        }
        // Double slashes and leading/trailing slashes resolve identically via cache.
        assert_eq!(
            file.key_at("/deep//a///b//t/").unwrap().seek_key,
            expected.seek_key
        );
        assert_eq!(
            file.directory_keys_at("deep//a//b").unwrap().len(),
            file.directory_keys_at("deep/a/b").unwrap().len()
        );
        let reads = file.stats().requests - before;
        assert!(
            reads <= 10,
            "1000 key_at calls should hit DirCache and make <= 10 reads, made {reads}"
        );

        // directory_keys refuses a non-TDirectory key cleanly.
        let tree_key = file.key("analysis").unwrap();
        assert!(matches!(
            file.directory_keys(tree_key),
            Err(Error::KeyNotFound(_))
        ));
    }

    #[test]
    fn read_span_slices_shares_joined_buffer_for_overlapping_spans() {
        let data: Vec<u8> = (0..4096u32).map(|i| (i * 37 % 251) as u8).collect();
        let src = crate::source::MemorySource(data.clone());
        let spans: Vec<(u64, u64)> = (0..200u64).map(|i| (i, 2000 - i)).collect();
        let slices = read_span_slices_from(&src, &spans, "test").unwrap();
        assert_eq!(slices.len(), 200);
        for (i, s) in slices.iter().enumerate() {
            assert!(
                s.shares_backing(&slices[0]),
                "span {i} should share one Arc<Vec<u8>>"
            );
            assert_eq!(s.as_slice(), &data[i..2000]);
        }
    }
}
