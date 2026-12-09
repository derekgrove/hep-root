//! Pure-Rust `hadd`-style ROOT file merger (`merge_files`, `merge_sources`).
//!
//! Merges multiple input ROOT files (local or arbitrary [`ByteSource`]s) into one output `TFile`
//! without C/C++ dependencies or `unsafe` code:
//! - Preserves full nested `TDirectory` hierarchies across all inputs in deterministic order,
//!   automatically upgrading to 64-bit `TFile` layout past [`crate::write::Options::large_file_threshold`].
//! - Streams histograms (`TH1C`..`TH3D`, including compatible float/double pairs such as `TH1F` + `TH1D`
//!   and `TH1::Add`-compatible `fSumw2` promotion), profiles (`TProfile`, `TProfile2D`, `TProfile3D`,
//!   promoting missing `fBinSumw2` with `fBinEntries`), `TEfficiency` (1D/2D/3D), graphs (`TGraph`,
//!   `TGraphErrors`, `TGraphAsymmErrors`), and metadata using constant-memory running folds.
//! - Merges `TParameter<T>` honoring ROOT `TParameter::EStatusBits` merge modes (`+` default sum, `*`
//!   multiply, `M` max, `m` min, `f` first, `l` last, and `Bool_t` specializations, clearing `kIsConst`
//!   when inputs differ), matching `hadd`.
//! - Deduplicates `TObjString` and `TNamed` metadata keys under [`MetadataConflictPolicy`].
//! - Merges `TTree` (`TNtuple`/`TNtupleD`) with branch-order independence, supporting **fast raw
//!   compressed-basket copying** across `ZL`/`L4`/`ZS`/`XZ`/uncompressed codecs under default
//!   [`TargetCompression::Inherit`] (like `hadd -fk`), or codec-verified fast copy / coalesced
//!   bounded-batch re-encoding under [`TargetCompression::Fixed`].
//! - Appends Format 1.0 `ROOT::RNTuple`s cluster-by-cluster with top-level field-order independence.
//! - Bounds open file descriptors in [`merge_files`] (LRU handle pool) and atomically replaces the
//!   output path while refusing to clobber any local input file.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufWriter, Seek, Write};
use std::ops::{Deref, Range};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use crate::analysis::{Named as ReadNamed, ObjString as ReadObjString, Parameter as ReadParameter};
use crate::bulk::Values;
use crate::columns::{vector_element, Kind};
use crate::cursor::{Cursor, BYTE_COUNT_MASK, CLASS_MASK, NEW_CLASS_TAG};
use crate::efficiency::Efficiency as ReadEfficiency;
use crate::error::{Error, Result};
use crate::file::{latest_cycles, parse_key, Key, RootFile};
use crate::graph::Graph as ReadGraph;
use crate::histogram::{AnyHistogram, Axis as ReadAxis, Histogram1D, Histogram2D, Histogram3D};
use crate::objects::{classify, ObjectKind};
use crate::profile::{Profile as ReadProfile, Profile2D as ReadProfile2D, Profile3D as ReadProfile3D, ProfileBins};
use crate::rntuple::{
    ColumnEncoding, ColumnType, Field as RNTupleField, FieldSpec, RNTuple, RNTupleSchema, RNTupleWriteOptions,
    Structure, MAX_FIELD_DEPTH,
};
use crate::source::{ByteSource, LocalFile};
use crate::tree::{Branch, Tree as ReadTree};
use crate::write::{
    BranchKind, BranchSpec, Column, Compression, Efficiency as WriteEfficiency, FileWriter, Graph as WriteGraph,
    GraphClass, Histogram as WriteHistogram, HistogramClass, Named as WriteNamed, ObjString as WriteObjString,
    Options as WriteOptions, Parameter as WriteParameter, ParameterValue as WriteParameterValue,
    Profile as WriteProfile, WriteError, DEFAULT_BASKET_SIZE, MAX_OBJECT_SIZE,
};

/// Maximum nested `TDirectory` depth accepted during merging.
const MAX_DIR_DEPTH: usize = 64;
/// Maximum number of distinct subdirectories accepted during merging.
const MAX_DIRECTORIES: usize = 100_000;
/// Maximum number of basket headers probed per coalesced read batch during fast-copy preflight.
const PREFLIGHT_BASKET_BATCH: usize = 4_096;
/// Initial header prefix probe length in bytes for on-disk `TBasket` inspection.
const BASKET_HEADER_PROBE: usize = 256;
/// Maximum raw basket payload bytes buffered in one coalesced read batch during fast-copy streaming.
const FAST_COPY_READ_BUDGET: usize = 16 * 1024 * 1024;
/// Maximum nesting depth when scanning `TTree` branch/leaf structures for counter maxima.
const MAX_TREE_SCAN_DEPTH: usize = 128;
/// Maximum local input files held open simultaneously by [`merge_files`] (prevents hitting `EMFILE` on macOS/Linux).
const MAX_OPEN_LOCAL_FILES: usize = 64;
/// Maximum inherited `TBranch::fBasketSize` carried from input trees during merging (guards hostile headers).
const MAX_INHERITED_BASKET_SIZE: usize = 16 * 1024 * 1024;
/// Default number of entries processed per batch when re-encoding `TTree`s or chunking huge RNTuple clusters.
pub const DEFAULT_TREE_BATCH_ENTRIES: usize = 65_536;

/// ROOT `TParameter::EStatusBits` flags controlling `TParameter<T>::Merge`.
const PARAM_K_MULTIPLY: u32 = 1 << 16;
const PARAM_K_MAX: u32 = 1 << 17;
const PARAM_K_MIN: u32 = 1 << 18;
const PARAM_K_FIRST: u32 = 1 << 19;
const PARAM_K_LAST: u32 = 1 << 20;
const PARAM_K_IS_CONST: u32 = 1 << 21;

/// How conflicting values for deduplicated metadata keys (`TObjString`, `TNamed`) across input files are handled.
///
/// Note that `TParameter<T>` keys are merged according to their ROOT `TParameter::EStatusBits` merge mode
/// (summing by default, matching `hadd`) rather than treated as conflicting metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MetadataConflictPolicy {
    /// Keep the value from the first input file that defines the key (default).
    #[default]
    KeepFirst,
    /// Return [`Error::Unsupported`] if two input files disagree on the metadata key's value.
    ErrorOnMismatch,
}

/// Policy when encountering a ROOT object, `TTree`, or `ROOT::RNTuple` whose class or schema cannot be merged
/// by [`merge_files`] or [`merge_sources`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnsupportedObjectPolicy {
    /// Fail the merge with [`Error::Unsupported`] naming the object path and class (default).
    #[default]
    Error,
    /// Skip unsupported object classes (for example `TProcessID`, `TList`, `TCanvas`, `THnSparse`,
    /// `RooWorkspace`) as well as `TTree`s/`ROOT::RNTuple`s containing unsupported branches, unread branches,
    /// or unsupported fields, recording each skipped `(path, class_name)` in [`MergeReport::objects_skipped`].
    Skip,
}

/// How [`merge_files`] and [`merge_sources`] choose the output compression codec and fast-copy
/// eligibility for `TTree` baskets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TargetCompression {
    /// Inherit the first input file's `fCompress` setting for the output header and re-encoded objects
    /// (falling back to `Compression::Zstd(3)` when the first input uses LZMA or an unknown codec),
    /// and allow verbatim fast-copy of any validated compressed (`ZL`, `L4`, `ZS`, `XZ`) or uncompressed
    /// `TBasket` regardless of codec across inputs and branches (default, matching `hadd -fk`).
    #[default]
    Inherit,
    /// Force a specific output [`Compression`] codec; re-encode any `TTree` whose baskets do not match
    /// this codec family.
    Fixed(Compression),
}

/// Configuration for [`merge_files`] and [`merge_sources`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MergeOptions {
    /// Output `TFile` writer options (compression, basket size, large-file threshold, timestamp, UUID).
    pub write: WriteOptions,
    /// Output Format 1.0 `ROOT::RNTuple` writer options (compression, page size, cluster size, checksums).
    pub rntuple: RNTupleWriteOptions,
    /// Compression selection strategy for the output file and fast-copy eligibility (default:
    /// [`TargetCompression::Inherit`]).
    pub target_compression: TargetCompression,
    /// Policy when two input files carry different values for the same deduplicated metadata key
    /// (`TObjString`, `TNamed`).
    pub metadata_conflict: MetadataConflictPolicy,
    /// Policy when an input file contains an object, `TTree`, or `ROOT::RNTuple` that cannot be merged
    /// (default: [`UnsupportedObjectPolicy::Error`]).
    pub unsupported_policy: UnsupportedObjectPolicy,
    /// Whether to copy raw compressed `TBasket` payloads verbatim without decompressing/recompressing when
    /// schemas, compression policy, and basket key-length invariants allow (default: `true`).
    pub fast_tree_copy: bool,
    /// Entry batch size used when re-encoding `TTree`s or chunking large RNTuple clusters (default: `65_536`).
    pub tree_batch_entries: usize,
    /// Skip all `TTree`/`TNtuple`/`TNtupleD` keys during merge (matching `hadd -T`; default: `false`).
    pub skip_trees: bool,
    /// If non-empty, only merge `TTree` keys whose path or name matches one of these entries.
    pub include_trees: Vec<String>,
    /// Exclude any `TTree` key whose path or name matches one of these entries.
    pub exclude_trees: Vec<String>,
    /// Tracks whether `with_basket_size` was explicitly called on this options value.
    explicit_basket_size: bool,
}

impl Default for MergeOptions {
    fn default() -> Self {
        MergeOptions {
            write: WriteOptions::default(),
            rntuple: RNTupleWriteOptions::default(),
            target_compression: TargetCompression::Inherit,
            metadata_conflict: MetadataConflictPolicy::KeepFirst,
            unsupported_policy: UnsupportedObjectPolicy::Error,
            fast_tree_copy: true,
            tree_batch_entries: DEFAULT_TREE_BATCH_ENTRIES,
            skip_trees: false,
            include_trees: Vec::new(),
            exclude_trees: Vec::new(),
            explicit_basket_size: false,
        }
    }
}

impl MergeOptions {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the target compression strategy ([`TargetCompression::Inherit`] or [`TargetCompression::Fixed`]).
    pub fn with_target_compression(mut self, target: TargetCompression) -> Self {
        self.target_compression = target;
        if let TargetCompression::Fixed(compression) = target {
            self.write.compression = compression;
            self.rntuple.compression = compression;
        }
        self
    }

    /// Force a specific output compression codec for both `TFile` objects/trees and `ROOT::RNTuple`s
    /// (sets [`Self::target_compression`] to [`TargetCompression::Fixed`]).
    pub fn with_compression(mut self, compression: Compression) -> Self {
        self.target_compression = TargetCompression::Fixed(compression);
        self.write.compression = compression;
        self.rntuple.compression = compression;
        self
    }

    /// Set the conflict policy for deduplicated metadata keys (`TObjString`, `TNamed`).
    pub fn with_metadata_conflict(mut self, policy: MetadataConflictPolicy) -> Self {
        self.metadata_conflict = policy;
        self
    }

    /// Set how unsupported object classes and unmergeable trees/RNTuples encountered in input files are handled.
    pub fn with_unsupported_policy(mut self, policy: UnsupportedObjectPolicy) -> Self {
        self.unsupported_policy = policy;
        self
    }

    /// Enable or disable fast raw compressed-basket copying for `TTree`s.
    pub fn with_fast_tree_copy(mut self, fast_tree_copy: bool) -> Self {
        self.fast_tree_copy = fast_tree_copy;
        self
    }

    /// Set whether to skip all `TTree`s during merging (like `hadd -T`).
    pub fn with_skip_trees(mut self, skip_trees: bool) -> Self {
        self.skip_trees = skip_trees;
        self
    }

    /// Only merge `TTree` keys whose full path (e.g. `"dir/Events"`) or key name matches an entry in `trees`.
    pub fn with_include_trees<I, S>(mut self, trees: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.include_trees = trees.into_iter().map(Into::into).collect();
        self
    }

    /// Exclude any `TTree` key whose full path or key name matches an entry in `trees`.
    pub fn with_exclude_trees<I, S>(mut self, trees: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.exclude_trees = trees.into_iter().map(Into::into).collect();
        self
    }

    /// Set the byte offset at which the output file automatically upgrades to 64-bit `TFile` layout.
    pub fn with_large_file_threshold(mut self, threshold: u64) -> Self {
        self.write.large_file_threshold = threshold;
        self
    }

    /// Set the target uncompressed basket size for merged `TTree`s (overrides inheriting input `fBasketSize`).
    pub fn with_basket_size(mut self, basket_size: usize) -> Self {
        self.write.basket_size = basket_size;
        self.explicit_basket_size = true;
        self
    }

    /// Set the entry batch size for `TTree` re-encoding and chunked RNTuple reads.
    pub fn with_tree_batch_entries(mut self, batch_entries: usize) -> Self {
        self.tree_batch_entries = batch_entries;
        self
    }

    /// Set a fixed UTC timestamp (seconds since 1970, years 1995..=2058) for deterministic output.
    pub fn with_time(mut self, time: u64) -> Self {
        self.write.time = Some(time);
        self.rntuple.time = Some(time);
        self
    }

    /// Set a fixed file UUID for deterministic output.
    pub fn with_uuid(mut self, uuid: [u8; 16]) -> Self {
        self.write.uuid = Some(uuid);
        self.rntuple.uuid = Some(uuid);
        self
    }

    /// Replace the underlying [`WriteOptions`].
    pub fn with_write_options(mut self, write: WriteOptions) -> Self {
        self.write = write;
        self
    }

    /// Replace the underlying [`RNTupleWriteOptions`].
    pub fn with_rntuple_options(mut self, rntuple: RNTupleWriteOptions) -> Self {
        self.rntuple = rntuple;
        self
    }
}

/// Summary of objects merged by [`merge_files`] or [`merge_sources`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MergeReport {
    /// Number of input files merged.
    pub files_merged: usize,
    /// Number of non-tree, non-RNTuple objects merged (histograms, profiles, efficiencies, graphs, metadata).
    pub objects_merged: usize,
    /// Total number of `TTree`s merged (`trees_fast_copied + trees_reencoded`).
    pub trees_merged: usize,
    /// Number of `TTree`s merged via fast raw compressed-basket copying.
    pub trees_fast_copied: usize,
    /// Number of `TTree`s merged via bounded-batch decode and re-encoding.
    pub trees_reencoded: usize,
    /// Number of Format 1.0 `ROOT::RNTuple`s merged.
    pub rntuples_merged: usize,
    /// Number of non-root subdirectories created in the output file.
    pub directories_created: usize,
    /// Unsupported objects, trees, or RNTuples skipped under [`UnsupportedObjectPolicy::Skip`], as `(path, class_name)`.
    pub objects_skipped: Vec<(String, String)>,
}

// ---------------------------------------------------------------------------
// InputSet abstraction & bounded-FD local file LRU cache
// ---------------------------------------------------------------------------

trait InputSet {
    type Source: ByteSource;
    fn len(&self) -> usize;
    fn with_file<R>(&self, idx: usize, f: impl FnOnce(&RootFile<Self::Source>) -> Result<R>) -> Result<R>;
}

impl<S: ByteSource> InputSet for [RootFile<S>] {
    type Source = S;

    fn len(&self) -> usize {
        self.len()
    }

    fn with_file<R>(&self, idx: usize, f: impl FnOnce(&RootFile<S>) -> Result<R>) -> Result<R> {
        f(&self[idx])
    }
}

#[derive(Default)]
struct LocalFileCache {
    entries: HashMap<usize, (Rc<RootFile<LocalFile>>, u64)>,
    lru: BTreeMap<u64, usize>,
    tick: u64,
}

impl LocalFileCache {
    fn get(&mut self, idx: usize) -> Option<Rc<RootFile<LocalFile>>> {
        let (rf, last_tick) = self.entries.get_mut(&idx)?;
        self.lru.remove(last_tick);
        self.tick += 1;
        *last_tick = self.tick;
        self.lru.insert(self.tick, idx);
        Some(Rc::clone(rf))
    }

    fn insert(&mut self, idx: usize, rf: Rc<RootFile<LocalFile>>) {
        if let Some((_, old_tick)) = self.entries.remove(&idx) {
            self.lru.remove(&old_tick);
        }
        while self.entries.len() >= MAX_OPEN_LOCAL_FILES {
            let Some((_, oldest_idx)) = self.lru.pop_first() else {
                break;
            };
            self.entries.remove(&oldest_idx);
        }
        self.tick += 1;
        self.lru.insert(self.tick, idx);
        self.entries.insert(idx, (rf, self.tick));
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
    }
}

/// Lazy local input collection keeping at most [`MAX_OPEN_LOCAL_FILES`] file descriptors open at once.
struct LazyLocalFiles {
    paths: Vec<PathBuf>,
    cache: RefCell<LocalFileCache>,
}

impl LazyLocalFiles {
    fn new(paths: Vec<PathBuf>) -> Self {
        LazyLocalFiles { paths, cache: RefCell::new(LocalFileCache::default()) }
    }

    fn close_all(&self) {
        self.cache.borrow_mut().clear();
    }
}

impl InputSet for LazyLocalFiles {
    type Source = LocalFile;

    fn len(&self) -> usize {
        self.paths.len()
    }

    fn with_file<R>(&self, idx: usize, f: impl FnOnce(&RootFile<LocalFile>) -> Result<R>) -> Result<R> {
        let hit = self.cache.borrow_mut().get(idx);
        let rf = match hit {
            Some(rf) => rf,
            None => {
                // Evict before opening a new descriptor if already at capacity so we never exceed
                // MAX_OPEN_LOCAL_FILES open input FDs even transiently.
                {
                    let mut cache = self.cache.borrow_mut();
                    while cache.entries.len() >= MAX_OPEN_LOCAL_FILES {
                        let Some((_, oldest_idx)) = cache.lru.pop_first() else {
                            break;
                        };
                        cache.entries.remove(&oldest_idx);
                    }
                }
                let opened = Rc::new(RootFile::open(LocalFile::open(&self.paths[idx])?)?);
                self.cache.borrow_mut().insert(idx, Rc::clone(&opened));
                opened
            }
        };
        f(&rf)
    }
}

#[cfg(feature = "remote")]
fn local_input_path(loc: &str) -> Option<PathBuf> {
    if crate::source::is_remote_url(loc) {
        return None;
    }
    Some(match crate::source::strip_file_url(loc) {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(loc),
    })
}

fn validate_merge_options(options: &MergeOptions) -> Result<()> {
    let _ = crate::write::checked_threshold(&options.write).map_err(map_write_err)?;
    if let TargetCompression::Fixed(c) = options.target_compression {
        let _ = c.setting().map_err(map_write_err)?;
    }
    let _ = options.write.compression.setting().map_err(map_write_err)?;
    let _ = options.rntuple.compression.setting().map_err(map_write_err)?;
    Ok(())
}

fn compression_from_header(fcompress: u32) -> Compression {
    let setting = fcompress as i32;
    if setting <= 0 {
        return Compression::None;
    }
    if setting < 100 {
        return Compression::Zlib((setting as u32).clamp(1, 9));
    }
    let algo = setting / 100;
    let level = (setting % 100) as u32;
    if level == 0 {
        return Compression::None;
    }
    match algo {
        1 | 3 => Compression::Zlib(level.clamp(1, 9)),
        4 => Compression::Lz4(level.clamp(1, 9)),
        5 => Compression::Zstd(level.clamp(1, 22)),
        // LZMA (2xx) or unknown codec: fast-copy baskets verbatim and fall back to Zstd(3) for re-encoded objects.
        _ => Compression::Zstd(3),
    }
}

/// Merge ROOT files `inputs` into `output` (created or atomically replaced; refuses if `output`
/// matches any local input file).
///
/// Opens local input files through a bounded LRU handle pool (at most 64 simultaneous open FDs),
/// allowing merges of hundreds or thousands of local files without hitting OS `ulimit -n` limits.
///
/// When the `remote` Cargo feature is enabled, elements of `inputs` may be local paths or remote
/// URLs (`root://`, `davs://`, `https://`, `http://`); all remote inputs share one
/// [`crate::remote::RemoteClient`].
pub fn merge_files<P: AsRef<Path>>(
    inputs: &[P],
    output: impl AsRef<Path>,
    options: &MergeOptions,
) -> Result<MergeReport> {
    if inputs.is_empty() {
        return Err(Error::Unsupported("merge requires at least one input ROOT file".into()));
    }
    validate_merge_options(options)?;
    #[cfg(feature = "remote")]
    {
        if inputs.iter().any(|p| p.as_ref().to_str().is_some_and(crate::source::is_remote_url)) {
            let locs: Vec<String> = inputs
                .iter()
                .map(|p| p.as_ref().to_string_lossy().into_owned())
                .collect();
            return merge_files_with_remote(&locs, output, options, &crate::remote::RemoteOptions::default());
        }
    }
    let out_path = output.as_ref();
    let file_name = out_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let paths: Vec<PathBuf> = inputs
        .iter()
        .map(|p| {
            let path = p.as_ref();
            if let Some(stripped) = path.to_str().and_then(crate::source::strip_file_url) {
                PathBuf::from(stripped)
            } else {
                path.to_path_buf()
            }
        })
        .collect();
    let local_refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let open_paths = paths.clone();

    crate::write::write_replacing(
        out_path,
        &local_refs,
        |p| Error::Unsupported(format!("output path {} matches an input file", p.display())),
        move |file| {
            let lazy = LazyLocalFiles::new(open_paths);
            let (mut writer, report) = merge_input_set(&lazy, BufWriter::new(file), &file_name, options)?;
            writer
                .flush()
                .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", out_path.display())))?;
            drop(writer);
            lazy.close_all();
            drop(lazy);
            Ok(report)
        },
    )
}

/// Merge local paths and/or remote URLs (`root://`, `davs://`, `https://`, `http://`) into local
/// `output` (atomically replaced; refuses if `output` matches any local input), sharing one
/// [`crate::remote::RemoteClient`] configured by `remote`.
#[cfg(feature = "remote")]
pub fn merge_files_with_remote<S: AsRef<str>>(
    inputs: &[S],
    output: impl AsRef<Path>,
    options: &MergeOptions,
    remote: &crate::remote::RemoteOptions,
) -> Result<MergeReport> {
    if inputs.is_empty() {
        return Err(Error::Unsupported("merge requires at least one input ROOT file".into()));
    }
    validate_merge_options(options)?;
    let out_path = output.as_ref();
    let file_name = out_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let local_paths: Vec<PathBuf> = inputs.iter().filter_map(|s| local_input_path(s.as_ref())).collect();
    let local_refs: Vec<&Path> = local_paths.iter().map(PathBuf::as_path).collect();

    crate::write::write_replacing(
        out_path,
        &local_refs,
        |p| Error::Unsupported(format!("output path {} matches an input file", p.display())),
        |file| {
            let sources = crate::remote::AnySource::open_many(inputs, remote)?;
            let opened = sources
                .into_iter()
                .map(RootFile::open)
                .collect::<Result<Vec<_>>>()?;
            let (mut writer, report) = merge_input_set(opened.as_slice(), BufWriter::new(file), &file_name, options)?;
            writer
                .flush()
                .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", out_path.display())))?;
            drop(writer);
            drop(opened);
            Ok(report)
        },
    )
}

/// Merge opened [`RootFile`] sources into any `Write + Seek` sink, recording `file_name` in the top `TFile` key.
pub fn merge_sources<S: ByteSource, W: Write + Seek>(
    inputs: &[RootFile<S>],
    writer: W,
    file_name: &str,
    options: &MergeOptions,
) -> Result<(W, MergeReport)> {
    merge_input_set(inputs, writer, file_name, options)
}

fn merge_input_set<I: InputSet + ?Sized, W: Write + Seek>(
    inputs: &I,
    writer: W,
    file_name: &str,
    options: &MergeOptions,
) -> Result<(W, MergeReport)> {
    if inputs.len() == 0 {
        return Err(Error::Unsupported("merge requires at least one input ROOT file".into()));
    }
    validate_merge_options(options)?;

    let (eff_write, eff_rntuple) = match options.target_compression {
        TargetCompression::Inherit => {
            let first_compress = inputs.with_file(0, |f| Ok(f.header().compress))?;
            let inherited = compression_from_header(first_compress);
            let mut w = options.write.clone();
            w.compression = inherited;
            let mut r = options.rntuple.clone();
            r.compression = inherited;
            (w, r)
        }
        TargetCompression::Fixed(c) => {
            let mut w = options.write.clone();
            w.compression = c;
            (w, options.rntuple.clone())
        }
    };

    let (plan, objects_skipped) = build_merge_plan(inputs, options.unsupported_policy)?;
    let mut fw = FileWriter::new(writer, file_name, &eff_write).map_err(map_write_err)?;
    let mut report = MergeReport { files_merged: inputs.len(), objects_skipped, ..MergeReport::default() };

    execute_dir_plan(inputs, &plan, "", &mut fw, options, &eff_rntuple, &mut report)?;

    let out_writer = fw.finish().map_err(map_write_err)?;
    Ok((out_writer, report))
}

fn map_write_err(e: WriteError) -> Error {
    match e {
        WriteError::Io(io) => Error::Io(io),
        WriteError::Invalid(msg) => Error::Unsupported(format!("cannot write merged output: {msg}")),
        WriteError::TooLarge { bytes, limit } => {
            Error::Unsupported(format!("merged output reached {bytes} bytes, exceeding limit {limit}"))
        }
    }
}

fn f64_eq(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

// ---------------------------------------------------------------------------
// Directory & key union planning
// ---------------------------------------------------------------------------

enum DirEntryPlan {
    Dir(DirPlan),
    Obj(ObjPlan),
}

struct DirPlan {
    name: String,
    entries: Vec<DirEntryPlan>,
    index: HashMap<String, usize>,
}

struct ObjPlan {
    name: String,
    kind: ObjectKind,
    first_class: String,
    sources: Vec<(usize, Key)>,
}

impl DirPlan {
    fn new(name: String) -> Self {
        DirPlan { name, entries: Vec::new(), index: HashMap::new() }
    }
}

fn build_merge_plan<I: InputSet + ?Sized>(
    inputs: &I,
    unsupported_policy: UnsupportedObjectPolicy,
) -> Result<(DirPlan, Vec<(String, String)>)> {
    let mut root = DirPlan::new(String::new());
    let mut total_dirs = 0usize;
    let mut skipped = Vec::new();
    let mut skipped_paths: HashMap<String, String> = HashMap::new();
    for file_idx in 0..inputs.len() {
        inputs.with_file(file_idx, |file| {
            let mut active_seeks = HashSet::new();
            active_seeks.insert(file.header().begin);
            collect_dir_keys(
                file,
                file_idx,
                file.keys(),
                "",
                0,
                unsupported_policy,
                &mut active_seeks,
                &mut total_dirs,
                &mut skipped,
                &mut skipped_paths,
                &mut root,
            )
        })?;
    }
    Ok((root, skipped))
}

#[allow(clippy::too_many_arguments)]
fn collect_dir_keys<S: ByteSource>(
    file: &RootFile<S>,
    file_idx: usize,
    raw_keys: &[Key],
    dir_path: &str,
    depth: usize,
    unsupported_policy: UnsupportedObjectPolicy,
    active_seeks: &mut HashSet<u64>,
    total_dirs: &mut usize,
    skipped: &mut Vec<(String, String)>,
    skipped_paths: &mut HashMap<String, String>,
    plan: &mut DirPlan,
) -> Result<()> {
    for key in latest_cycles(raw_keys) {
        if key.name.is_empty() || key.name.contains('/') {
            return Err(Error::Unsupported(format!(
                "key {:?} in directory {:?}: invalid key name for merging",
                key.name, dir_path
            )));
        }
        let full_path = join_path(dir_path, &key.name);
        let kind = classify(&key.class_name);
        if kind == ObjectKind::Directory {
            if let Some(prev_class) = skipped_paths.get(&full_path) {
                return Err(Error::Unsupported(format!(
                    "path {full_path:?}: TDirectory in input file {file_idx} conflicts with {prev_class} in an earlier file"
                )));
            }
            let next_depth = depth + 1;
            if next_depth > MAX_DIR_DEPTH {
                return Err(Error::Unsupported(format!(
                    "directory {full_path:?} exceeds maximum merge nesting depth ({MAX_DIR_DEPTH})"
                )));
            }
            if !active_seeks.insert(key.seek_key) {
                return Err(Error::format(
                    key.seek_key,
                    format!("directory cycle detected at {full_path:?}"),
                ));
            }
            let entry_idx = match plan.index.get(&key.name).copied() {
                Some(idx) => {
                    if let DirEntryPlan::Obj(obj) = &plan.entries[idx] {
                        return Err(Error::Unsupported(format!(
                            "path {full_path:?}: TDirectory in input file {file_idx} conflicts with {} in an earlier file",
                            obj.first_class
                        )));
                    }
                    idx
                }
                None => {
                    *total_dirs = total_dirs
                        .checked_add(1)
                        .filter(|&n| n <= MAX_DIRECTORIES)
                        .ok_or_else(|| Error::Unsupported(format!("directory count exceeds merge limit ({MAX_DIRECTORIES})")))?;
                    let idx = plan.entries.len();
                    plan.index.insert(key.name.clone(), idx);
                    plan.entries.push(DirEntryPlan::Dir(DirPlan::new(key.name.clone())));
                    idx
                }
            };
            let sub_keys = file.directory_keys(key)?;
            if let DirEntryPlan::Dir(sub_plan) = &mut plan.entries[entry_idx] {
                collect_dir_keys(
                    file,
                    file_idx,
                    &sub_keys,
                    &full_path,
                    next_depth,
                    unsupported_policy,
                    active_seeks,
                    total_dirs,
                    skipped,
                    skipped_paths,
                    sub_plan,
                )?;
            }
            active_seeks.remove(&key.seek_key);
        } else {
            if let Err(err) = ensure_supported_kind(&full_path, &key.class_name, kind) {
                match unsupported_policy {
                    UnsupportedObjectPolicy::Error => return Err(err),
                    UnsupportedObjectPolicy::Skip => {
                        if let Some(&idx) = plan.index.get(&key.name) {
                            let prev = match &plan.entries[idx] {
                                DirEntryPlan::Dir(_) => "TDirectory",
                                DirEntryPlan::Obj(obj) => obj.first_class.as_str(),
                            };
                            return Err(Error::Unsupported(format!(
                                "path {full_path:?}: {} in input file {file_idx} conflicts with {prev} in an earlier file",
                                key.class_name
                            )));
                        }
                        if skipped_paths.get(&full_path).is_none() {
                            skipped_paths.insert(full_path.clone(), key.class_name.clone());
                            skipped.push((full_path, key.class_name.clone()));
                        }
                        continue;
                    }
                }
            }
            if let Some(prev_class) = skipped_paths.get(&full_path) {
                return Err(Error::Unsupported(format!(
                    "path {full_path:?}: {} in input file {file_idx} conflicts with {prev_class} in an earlier file",
                    key.class_name
                )));
            }
            match plan.index.get(&key.name).copied() {
                Some(idx) => match &mut plan.entries[idx] {
                    DirEntryPlan::Dir(_) => {
                        return Err(Error::Unsupported(format!(
                            "path {full_path:?}: {} in input file {file_idx} conflicts with TDirectory in an earlier file",
                            key.class_name
                        )));
                    }
                    DirEntryPlan::Obj(obj) => {
                        if obj.kind != kind {
                            return Err(Error::Unsupported(format!(
                                "path {full_path:?}: incompatible object types across files ({} vs {})",
                                obj.first_class, key.class_name
                            )));
                        }
                        obj.sources.push((file_idx, key.clone()));
                    }
                },
                None => {
                    let idx = plan.entries.len();
                    plan.index.insert(key.name.clone(), idx);
                    plan.entries.push(DirEntryPlan::Obj(ObjPlan {
                        name: key.name.clone(),
                        kind,
                        first_class: key.class_name.clone(),
                        sources: vec![(file_idx, key.clone())],
                    }));
                }
            }
        }
    }
    Ok(())
}

fn join_path(dir: &str, name: &str) -> String {
    if dir.is_empty() {
        name.to_string()
    } else {
        format!("{dir}/{name}")
    }
}

fn ensure_supported_kind(path: &str, class: &str, kind: ObjectKind) -> Result<()> {
    match kind {
        ObjectKind::Histogram { .. }
        | ObjectKind::Profile { .. }
        | ObjectKind::Efficiency
        | ObjectKind::Graph
        | ObjectKind::Tree
        | ObjectKind::Parameter
        | ObjectKind::ObjString
        | ObjectKind::Named => Ok(()),
        ObjectKind::RNTuple => {
            if class == "ROOT::RNTuple" {
                Ok(())
            } else {
                Err(Error::Unsupported(format!(
                    "path {path:?}: pre-release RNTuple class {class} cannot be merged (Format 1.0 ROOT::RNTuple required)"
                )))
            }
        }
        _ => Err(Error::Unsupported(format!(
            "path {path:?}: merging object of class {class} ({kind:?}) is not supported"
        ))),
    }
}

fn tree_matches_pattern(full_path: &str, key_name: &str, pattern: &str) -> bool {
    let pat = pattern.trim_matches('/');
    if pat.is_empty() {
        return false;
    }
    if pat.contains('/') {
        pat == full_path
    } else {
        pat == full_path || pat == key_name
    }
}

fn should_merge_tree(full_path: &str, key_name: &str, options: &MergeOptions) -> bool {
    if options.skip_trees {
        return false;
    }
    if !options.include_trees.is_empty()
        && !options.include_trees.iter().any(|p| tree_matches_pattern(full_path, key_name, p))
    {
        return false;
    }
    if options.exclude_trees.iter().any(|p| tree_matches_pattern(full_path, key_name, p)) {
        return false;
    }
    true
}

fn execute_dir_plan<I: InputSet + ?Sized, W: Write + Seek>(
    inputs: &I,
    plan: &DirPlan,
    dir_path: &str,
    fw: &mut FileWriter<W>,
    options: &MergeOptions,
    eff_rntuple: &RNTupleWriteOptions,
    report: &mut MergeReport,
) -> Result<()> {
    for entry in &plan.entries {
        match entry {
            DirEntryPlan::Dir(sub) => {
                let sub_path = join_path(dir_path, &sub.name);
                fw.mkdir(&sub_path).map_err(map_write_err)?;
                report.directories_created += 1;
                execute_dir_plan(inputs, sub, &sub_path, fw, options, eff_rntuple, report)?;
            }
            DirEntryPlan::Obj(obj) => {
                let full_path = join_path(dir_path, &obj.name);
                match obj.kind {
                    ObjectKind::Histogram { dimension } => {
                        merge_histograms(inputs, dir_path, &full_path, &obj.name, dimension, &obj.sources, fw)?;
                        report.objects_merged += 1;
                    }
                    ObjectKind::Profile { dimension } => {
                        merge_profiles(inputs, dir_path, &full_path, &obj.name, dimension, &obj.sources, fw)?;
                        report.objects_merged += 1;
                    }
                    ObjectKind::Efficiency => {
                        merge_efficiencies(inputs, dir_path, &full_path, &obj.name, &obj.sources, fw)?;
                        report.objects_merged += 1;
                    }
                    ObjectKind::Graph => {
                        merge_graphs(inputs, dir_path, &full_path, &obj.name, &obj.sources, fw)?;
                        report.objects_merged += 1;
                    }
                    ObjectKind::Parameter => {
                        merge_parameters(inputs, dir_path, &full_path, &obj.name, &obj.sources, fw)?;
                        report.objects_merged += 1;
                    }
                    ObjectKind::ObjString => {
                        merge_obj_strings(inputs, dir_path, &full_path, &obj.name, &obj.sources, options, fw)?;
                        report.objects_merged += 1;
                    }
                    ObjectKind::Named => {
                        merge_nameds(inputs, dir_path, &full_path, &obj.name, &obj.sources, options, fw)?;
                        report.objects_merged += 1;
                    }
                    ObjectKind::Tree => {
                        if !should_merge_tree(&full_path, &obj.name, options) {
                            continue;
                        }
                        match merge_trees(inputs, dir_path, &full_path, &obj.name, &obj.sources, options, fw)? {
                            TreeMergeResult::FastCopied => {
                                report.trees_merged += 1;
                                report.trees_fast_copied += 1;
                            }
                            TreeMergeResult::Reencoded => {
                                report.trees_merged += 1;
                                report.trees_reencoded += 1;
                            }
                            TreeMergeResult::Skipped => {
                                report.objects_skipped.push((full_path, obj.first_class.clone()));
                            }
                        }
                    }
                    ObjectKind::RNTuple => {
                        if merge_rntuples(inputs, dir_path, &full_path, &obj.name, &obj.sources, options, eff_rntuple, fw)? {
                            report.rntuples_merged += 1;
                        } else {
                            report.objects_skipped.push((full_path, obj.first_class.clone()));
                        }
                    }
                    _ => {
                        return Err(Error::Unsupported(format!(
                            "path {full_path:?}: merging {} is not supported",
                            obj.first_class
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Axis compatibility helpers
// ---------------------------------------------------------------------------

fn axes_equal(a: &ReadAxis, b: &ReadAxis) -> bool {
    if a.bins != b.bins || !f64_eq(a.min, b.min) || !f64_eq(a.max, b.max) {
        return false;
    }
    if a.edges.len() != b.edges.len() || !a.edges.iter().zip(&b.edges).all(|(&x, &y)| f64_eq(x, y)) {
        return false;
    }
    if a.labels.len() != b.labels.len() {
        return false;
    }
    if a.labels == b.labels {
        return true;
    }
    let mut la = a.labels.clone();
    let mut lb = b.labels.clone();
    la.sort_unstable();
    lb.sort_unstable();
    la == lb
}

fn check_axis_compat(path: &str, axis_name: &str, expected: &ReadAxis, got: &ReadAxis) -> Result<()> {
    if !axes_equal(expected, got) {
        return Err(Error::Unsupported(format!(
            "path {path:?}: incompatible {axis_name} axis across input files ({} bins [{}, {}] vs {} bins [{}, {}])",
            expected.bins, expected.min, expected.max, got.bins, got.min, got.max
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Histograms (TH1 / TH2 / TH3) — streaming running fold
// ---------------------------------------------------------------------------

fn hist_classes_compatible(first: &str, other: &str) -> bool {
    first == other
        || matches!(
            (first, other),
            ("TH1F", "TH1D")
                | ("TH1D", "TH1F")
                | ("TH2F", "TH2D")
                | ("TH2D", "TH2F")
                | ("TH3F", "TH3D")
                | ("TH3D", "TH3F")
        )
}

struct HistAccum {
    dim: usize,
    first_class: String,
    axes: Vec<ReadAxis>,
    template: WriteHistogram,
    cells: usize,
    contents: Vec<f64>,
    sumw2: Vec<f64>,
    /// Running `sum(|c[i]|)` maintained while `has_sumw2 == false` so late `fSumw2` promotion
    /// stays exact even when signed bin weights cancelled across earlier inputs.
    sum_abs_contents: Vec<f64>,
    has_sumw2: bool,
    entries: f64,
    stats: Vec<f64>,
}

impl HistAccum {
    fn from_first(full_path: &str, first: &AnyHistogram) -> Result<Self> {
        let dim = first.dimension();
        let (first_class, axes, template, cells, stats_len) = match first {
            AnyHistogram::One(h) => {
                let class = HistogramClass::from_name(&h.class_name)
                    .filter(|c| c.dimension() == 1)
                    .ok_or_else(|| {
                        Error::Unsupported(format!("path {full_path:?}: unsupported histogram class {}", h.class_name))
                    })?;
                let mut tmpl = WriteHistogram::from(h);
                tmpl.class = class;
                (h.class_name.clone(), vec![h.x_axis.clone()], tmpl, h.contents.len(), 4usize)
            }
            AnyHistogram::Two(h) => {
                let class = HistogramClass::from_name(&h.class_name)
                    .filter(|c| c.dimension() == 2)
                    .ok_or_else(|| {
                        Error::Unsupported(format!("path {full_path:?}: unsupported histogram class {}", h.class_name))
                    })?;
                let mut tmpl = WriteHistogram::from(h);
                tmpl.class = class;
                (
                    h.class_name.clone(),
                    vec![h.x_axis.clone(), h.y_axis.clone()],
                    tmpl,
                    h.contents.len(),
                    7usize,
                )
            }
            AnyHistogram::Three(h) => {
                let class = HistogramClass::from_name(&h.class_name)
                    .filter(|c| c.dimension() == 3)
                    .ok_or_else(|| {
                        Error::Unsupported(format!("path {full_path:?}: unsupported histogram class {}", h.class_name))
                    })?;
                let mut tmpl = WriteHistogram::from(h);
                tmpl.class = class;
                (
                    h.class_name.clone(),
                    vec![h.x_axis.clone(), h.y_axis.clone(), h.z_axis.clone()],
                    tmpl,
                    h.contents.len(),
                    11usize,
                )
            }
        };
        let mut acc = HistAccum {
            dim,
            first_class,
            axes,
            template,
            cells,
            contents: vec![0.0; cells],
            sumw2: Vec::new(),
            sum_abs_contents: vec![0.0; cells],
            has_sumw2: false,
            entries: 0.0,
            stats: vec![0.0; stats_len],
        };
        acc.add(full_path, first)?;
        Ok(acc)
    }

    fn add(&mut self, full_path: &str, h: &AnyHistogram) -> Result<()> {
        if h.dimension() != self.dim {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: histogram dimension mismatch ({}D vs {}D)",
                self.dim,
                h.dimension()
            )));
        }
        let (c, s, entries, hs) = match h {
            AnyHistogram::One(h1) => {
                if !hist_classes_compatible(&self.first_class, &h1.class_name) {
                    return Err(Error::Unsupported(format!(
                        "path {full_path:?}: histogram class mismatch across files ({} vs {})",
                        self.first_class, h1.class_name
                    )));
                }
                check_axis_compat(full_path, "x", &self.axes[0], &h1.x_axis)?;
                let hs = h1_stats(h1);
                (h1.contents.as_slice(), h1.sumw2.as_slice(), h1.entries, hs)
            }
            AnyHistogram::Two(h2) => {
                if !hist_classes_compatible(&self.first_class, &h2.class_name) {
                    return Err(Error::Unsupported(format!(
                        "path {full_path:?}: histogram class mismatch across files ({} vs {})",
                        self.first_class, h2.class_name
                    )));
                }
                check_axis_compat(full_path, "x", &self.axes[0], &h2.x_axis)?;
                check_axis_compat(full_path, "y", &self.axes[1], &h2.y_axis)?;
                let hs = h2_stats(h2);
                (h2.contents.as_slice(), h2.sumw2.as_slice(), h2.entries, hs)
            }
            AnyHistogram::Three(h3) => {
                if !hist_classes_compatible(&self.first_class, &h3.class_name) {
                    return Err(Error::Unsupported(format!(
                        "path {full_path:?}: histogram class mismatch across files ({} vs {})",
                        self.first_class, h3.class_name
                    )));
                }
                check_axis_compat(full_path, "x", &self.axes[0], &h3.x_axis)?;
                check_axis_compat(full_path, "y", &self.axes[1], &h3.y_axis)?;
                check_axis_compat(full_path, "z", &self.axes[2], &h3.z_axis)?;
                let hs = h3_stats(h3);
                (h3.contents.as_slice(), h3.sumw2.as_slice(), h3.entries, hs)
            }
        };
        if c.len() != self.cells {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: histogram cell count mismatch ({} vs {})",
                self.cells,
                c.len()
            )));
        }
        if !s.is_empty() && s.len() != self.cells {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: histogram sumw2 length {} disagrees with {} cells",
                s.len(),
                self.cells
            )));
        }
        for (dst, &val) in self.contents.iter_mut().zip(c) {
            *dst += val;
        }
        if !self.has_sumw2 {
            if !s.is_empty() {
                self.has_sumw2 = true;
                self.sumw2 = std::mem::take(&mut self.sum_abs_contents);
                for (dst, &val) in self.sumw2.iter_mut().zip(s) {
                    *dst += val;
                }
            } else {
                for (dst, &val) in self.sum_abs_contents.iter_mut().zip(c) {
                    *dst += val.abs();
                }
            }
        } else if s.is_empty() {
            for (dst, &val) in self.sumw2.iter_mut().zip(c) {
                *dst += val.abs();
            }
        } else {
            for (dst, &val) in self.sumw2.iter_mut().zip(s) {
                *dst += val;
            }
        }
        self.entries += entries;
        for (dst, val) in self.stats.iter_mut().zip(hs) {
            *dst += val;
        }
        Ok(())
    }

    fn finish(mut self) -> WriteHistogram {
        self.template.contents = self.contents;
        self.template.sumw2 = if self.has_sumw2 { self.sumw2 } else { Vec::new() };
        self.template.entries = Some(self.entries);
        self.template.stats = Some(self.stats);
        self.template
    }
}

fn h1_stats(h: &Histogram1D) -> Vec<f64> {
    // Only recompute from bin centers when BOTH tsumw and tsumw2 are zero (SetBinContent without Fill);
    // signed MC weights that cancel to tsumw == 0 keep tsumw2 > 0 and must preserve their stored stats.
    if h.tsumw == 0.0 && h.tsumw2 == 0.0 && h.entries > 0.0 {
        let mut wh = WriteHistogram::from(h);
        wh.stats = None;
        wh.statistics().1
    } else {
        vec![h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2]
    }
}

fn h2_stats(h: &Histogram2D) -> Vec<f64> {
    if h.tsumw == 0.0 && h.tsumw2 == 0.0 && h.entries > 0.0 {
        let mut wh = WriteHistogram::from(h);
        wh.stats = None;
        wh.statistics().1
    } else {
        vec![h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy]
    }
}

fn h3_stats(h: &Histogram3D) -> Vec<f64> {
    if h.tsumw == 0.0 && h.tsumw2 == 0.0 && h.entries > 0.0 {
        let mut wh = WriteHistogram::from(h);
        wh.stats = None;
        wh.statistics().1
    } else {
        vec![
            h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy, h.tsumwz, h.tsumwz2, h.tsumwxz,
            h.tsumwyz,
        ]
    }
}

fn merge_histograms<I: InputSet + ?Sized, W: Write + Seek>(
    inputs: &I,
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    dimension: usize,
    sources: &[(usize, Key)],
    fw: &mut FileWriter<W>,
) -> Result<()> {
    let mut acc: Option<HistAccum> = None;
    for (file_idx, key) in sources {
        let h = inputs.with_file(*file_idx, |f| f.any_histogram(key))?;
        if h.dimension() != dimension {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: histogram dimension mismatch ({dimension} vs {})",
                h.dimension()
            )));
        }
        match &mut acc {
            None => acc = Some(HistAccum::from_first(full_path, &h)?),
            Some(a) => a.add(full_path, &h)?,
        }
    }
    let mut merged = acc.expect("sources is non-empty").finish();
    merged.name = key_name.to_string();
    fw.add_histogram(dir_path, &merged).map_err(map_write_err)
}

// ---------------------------------------------------------------------------
// Profiles (TProfile / TProfile2D / TProfile3D) — streaming running fold
// ---------------------------------------------------------------------------

struct ProfileBinsAccum {
    cells: usize,
    error_mode: crate::profile::ProfileErrorMode,
    sum_wy: Vec<f64>,
    sum_wy2: Vec<f64>,
    bin_entries: Vec<f64>,
    bin_sumw2: Vec<f64>,
    has_bin_sumw2: bool,
}

impl ProfileBinsAccum {
    fn from_first(full_path: &str, b: &ProfileBins) -> Result<Self> {
        let cells = b.sum_wy.len();
        let mut acc = ProfileBinsAccum {
            cells,
            error_mode: b.error_mode,
            sum_wy: vec![0.0; cells],
            sum_wy2: vec![0.0; cells],
            bin_entries: vec![0.0; cells],
            bin_sumw2: Vec::new(),
            has_bin_sumw2: false,
        };
        acc.add(full_path, b)?;
        Ok(acc)
    }

    fn add(&mut self, full_path: &str, b: &ProfileBins) -> Result<()> {
        if b.error_mode != self.error_mode {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: profile error mode mismatch ({:?} vs {:?})",
                self.error_mode, b.error_mode
            )));
        }
        if b.sum_wy.len() != self.cells || b.sum_wy2.len() != self.cells || b.bin_entries.len() != self.cells {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: profile cell count mismatch across files"
            )));
        }
        if !b.bin_sumw2.is_empty() && b.bin_sumw2.len() != self.cells {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: profile bin_sumw2 length {} disagrees with {} cells",
                b.bin_sumw2.len(),
                self.cells
            )));
        }
        if !self.has_bin_sumw2 && !b.bin_sumw2.is_empty() {
            // Promote all previously accumulated unweighted profiles using their summed bin_entries
            // BEFORE adding the current profile's bin_entries.
            self.has_bin_sumw2 = true;
            self.bin_sumw2 = self.bin_entries.clone();
        }
        for i in 0..self.cells {
            self.sum_wy[i] += b.sum_wy[i];
            self.sum_wy2[i] += b.sum_wy2[i];
            self.bin_entries[i] += b.bin_entries[i];
        }
        if self.has_bin_sumw2 {
            let src = if b.bin_sumw2.is_empty() { &b.bin_entries } else { &b.bin_sumw2 };
            for (dst, &val) in self.bin_sumw2.iter_mut().zip(src) {
                *dst += val;
            }
        }
        Ok(())
    }
}

fn p1_stats(p: &ReadProfile) -> Vec<f64> {
    let h = &p.histogram;
    if h.tsumw == 0.0 && h.tsumw2 == 0.0 && h.entries > 0.0 {
        let mut wp = WriteProfile::from(p);
        wp.histogram.stats = None;
        wp.statistics().1
    } else {
        vec![h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, p.tsumwy, p.tsumwy2]
    }
}

fn p2_stats(p: &ReadProfile2D) -> Vec<f64> {
    let h = &p.histogram;
    if h.tsumw == 0.0 && h.tsumw2 == 0.0 && h.entries > 0.0 {
        let mut wp = WriteProfile::from(p);
        wp.histogram.stats = None;
        wp.statistics().1
    } else {
        vec![h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy, p.tsumwz, p.tsumwz2]
    }
}

fn p3_stats(p: &ReadProfile3D) -> Vec<f64> {
    let h = &p.histogram;
    if h.tsumw == 0.0 && h.tsumw2 == 0.0 && h.entries > 0.0 {
        let mut wp = WriteProfile::from(p);
        wp.histogram.stats = None;
        wp.statistics().1
    } else {
        vec![
            h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy, h.tsumwz, h.tsumwz2, h.tsumwxz,
            h.tsumwyz, p.tsumwt, p.tsumwt2,
        ]
    }
}

fn merge_profiles<I: InputSet + ?Sized, W: Write + Seek>(
    inputs: &I,
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    dimension: usize,
    sources: &[(usize, Key)],
    fw: &mut FileWriter<W>,
) -> Result<()> {
    let mut merged = match dimension {
        1 => {
            let first = inputs.with_file(sources[0].0, |f| f.profile(&sources[0].1))?;
            let x_axis = first.histogram.x_axis.clone();
            let (y_min, y_max) = (first.y_min, first.y_max);
            let mut mb = ProfileBinsAccum::from_first(full_path, &first.bins)?;
            let mut entries = first.histogram.entries;
            let mut stats = [0.0f64; 6];
            for (dst, val) in stats.iter_mut().zip(p1_stats(&first)) {
                *dst += val;
            }
            let mut out = WriteProfile::from(&first);
            drop(first);

            for (fi, key) in &sources[1..] {
                let p = inputs.with_file(*fi, |f| f.profile(key))?;
                check_axis_compat(full_path, "x", &x_axis, &p.histogram.x_axis)?;
                if !f64_eq(y_min, p.y_min) || !f64_eq(y_max, p.y_max) {
                    return Err(Error::Unsupported(format!(
                        "path {full_path:?}: TProfile y range mismatch ([{y_min}, {y_max}] vs [{}, {}])",
                        p.y_min, p.y_max
                    )));
                }
                mb.add(full_path, &p.bins)?;
                entries += p.histogram.entries;
                for (dst, val) in stats.iter_mut().zip(p1_stats(&p)) {
                    *dst += val;
                }
            }
            out.histogram.contents = mb.sum_wy;
            out.histogram.sumw2 = mb.sum_wy2;
            out.histogram.entries = Some(entries);
            out.histogram.stats = Some(stats.to_vec());
            out.bin_entries = mb.bin_entries;
            out.bin_sumw2 = if mb.has_bin_sumw2 { mb.bin_sumw2 } else { Vec::new() };
            out
        }
        2 => {
            let first = inputs.with_file(sources[0].0, |f| f.profile2d(&sources[0].1))?;
            let x_axis = first.histogram.x_axis.clone();
            let y_axis = first.histogram.y_axis.clone();
            let (z_min, z_max) = (first.z_min, first.z_max);
            let mut mb = ProfileBinsAccum::from_first(full_path, &first.bins)?;
            let mut entries = first.histogram.entries;
            let mut stats = [0.0f64; 9];
            for (dst, val) in stats.iter_mut().zip(p2_stats(&first)) {
                *dst += val;
            }
            let mut out = WriteProfile::from(&first);
            drop(first);

            for (fi, key) in &sources[1..] {
                let p = inputs.with_file(*fi, |f| f.profile2d(key))?;
                check_axis_compat(full_path, "x", &x_axis, &p.histogram.x_axis)?;
                check_axis_compat(full_path, "y", &y_axis, &p.histogram.y_axis)?;
                if !f64_eq(z_min, p.z_min) || !f64_eq(z_max, p.z_max) {
                    return Err(Error::Unsupported(format!(
                        "path {full_path:?}: TProfile2D z range mismatch ([{z_min}, {z_max}] vs [{}, {}])",
                        p.z_min, p.z_max
                    )));
                }
                mb.add(full_path, &p.bins)?;
                entries += p.histogram.entries;
                for (dst, val) in stats.iter_mut().zip(p2_stats(&p)) {
                    *dst += val;
                }
            }
            out.histogram.contents = mb.sum_wy;
            out.histogram.sumw2 = mb.sum_wy2;
            out.histogram.entries = Some(entries);
            out.histogram.stats = Some(stats.to_vec());
            out.bin_entries = mb.bin_entries;
            out.bin_sumw2 = if mb.has_bin_sumw2 { mb.bin_sumw2 } else { Vec::new() };
            out
        }
        3 => {
            let first = inputs.with_file(sources[0].0, |f| f.profile3d(&sources[0].1))?;
            let x_axis = first.histogram.x_axis.clone();
            let y_axis = first.histogram.y_axis.clone();
            let z_axis = first.histogram.z_axis.clone();
            let (t_min, t_max) = (first.t_min, first.t_max);
            let mut mb = ProfileBinsAccum::from_first(full_path, &first.bins)?;
            let mut entries = first.histogram.entries;
            let mut stats = [0.0f64; 13];
            for (dst, val) in stats.iter_mut().zip(p3_stats(&first)) {
                *dst += val;
            }
            let mut out = WriteProfile::from(&first);
            drop(first);

            for (fi, key) in &sources[1..] {
                let p = inputs.with_file(*fi, |f| f.profile3d(key))?;
                check_axis_compat(full_path, "x", &x_axis, &p.histogram.x_axis)?;
                check_axis_compat(full_path, "y", &y_axis, &p.histogram.y_axis)?;
                check_axis_compat(full_path, "z", &z_axis, &p.histogram.z_axis)?;
                if !f64_eq(t_min, p.t_min) || !f64_eq(t_max, p.t_max) {
                    return Err(Error::Unsupported(format!(
                        "path {full_path:?}: TProfile3D t range mismatch ([{t_min}, {t_max}] vs [{}, {}])",
                        p.t_min, p.t_max
                    )));
                }
                mb.add(full_path, &p.bins)?;
                entries += p.histogram.entries;
                for (dst, val) in stats.iter_mut().zip(p3_stats(&p)) {
                    *dst += val;
                }
            }
            out.histogram.contents = mb.sum_wy;
            out.histogram.sumw2 = mb.sum_wy2;
            out.histogram.entries = Some(entries);
            out.histogram.stats = Some(stats.to_vec());
            out.bin_entries = mb.bin_entries;
            out.bin_sumw2 = if mb.has_bin_sumw2 { mb.bin_sumw2 } else { Vec::new() };
            out
        }
        other => {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: unsupported profile dimension {other}"
            )));
        }
    };
    merged.histogram.name = key_name.to_string();
    fw.add_profile(dir_path, &merged).map_err(map_write_err)
}

// ---------------------------------------------------------------------------
// TEfficiency (1D / 2D / 3D) — streaming running fold
// ---------------------------------------------------------------------------

fn beta_params_eq(a: &[(f64, f64)], b: &[(f64, f64)]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&(a1, b1), &(a2, b2))| f64_eq(a1, a2) && f64_eq(b1, b2))
}

fn merge_efficiencies<I: InputSet + ?Sized, W: Write + Seek>(
    inputs: &I,
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    sources: &[(usize, Key)],
    fw: &mut FileWriter<W>,
) -> Result<()> {
    let first: ReadEfficiency = inputs.with_file(sources[0].0, |f| f.efficiency(&sources[0].1))?;
    let passed_label = format!("{full_path} (passed)");
    let total_label = format!("{full_path} (total)");
    let mut passed_acc = HistAccum::from_first(&passed_label, &first.passed)?;
    let mut total_acc = HistAccum::from_first(&total_label, &first.total)?;
    let mut out = WriteEfficiency::from(&first);

    for (fi, key) in &sources[1..] {
        let e = inputs.with_file(*fi, |f| f.efficiency(key))?;
        if e.statistic != first.statistic
            || !f64_eq(e.confidence_level, first.confidence_level)
            || !f64_eq(e.beta_alpha, first.beta_alpha)
            || !f64_eq(e.beta_beta, first.beta_beta)
            || !beta_params_eq(&e.beta_bin_parameters, &first.beta_bin_parameters)
            || !f64_eq(e.weight, first.weight)
            || e.uses_weights != first.uses_weights
            || e.is_bayesian != first.is_bayesian
            || e.posterior_mode != first.posterior_mode
            || e.shortest_interval != first.shortest_interval
            || e.uses_bin_prior != first.uses_bin_prior
        {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: incompatible TEfficiency settings across input files"
            )));
        }
        passed_acc.add(&passed_label, &e.passed)?;
        total_acc.add(&total_label, &e.total)?;
    }

    out.name = key_name.to_string();
    out.passed = passed_acc.finish();
    out.total = total_acc.finish();
    fw.add_efficiency(dir_path, &out).map_err(map_write_err)
}

// ---------------------------------------------------------------------------
// Graphs (TGraph / TGraphErrors / TGraphAsymmErrors) — streaming running fold
// ---------------------------------------------------------------------------

fn merge_graphs<I: InputSet + ?Sized, W: Write + Seek>(
    inputs: &I,
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    sources: &[(usize, Key)],
    fw: &mut FileWriter<W>,
) -> Result<()> {
    let first: ReadGraph = inputs.with_file(sources[0].0, |f| f.graph(&sources[0].1))?;
    let class = match first.class_name.as_str() {
        "TGraph" => GraphClass::TGraph,
        "TGraphErrors" => GraphClass::TGraphErrors,
        "TGraphAsymmErrors" => GraphClass::TGraphAsymmErrors,
        other => {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: unsupported graph class {other}"
            )));
        }
    };
    let arrays_per_pt = match class {
        GraphClass::TGraph => 2u64,
        GraphClass::TGraphErrors => 4u64,
        GraphClass::TGraphAsymmErrors => 6u64,
    };
    let first_class = first.class_name;
    let first_title = first.title;
    let first_min = first.minimum;
    let first_max = first.maximum;

    let mut total_pts = 0usize;
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut ex_low = Vec::new();
    let mut ex_high = Vec::new();
    let mut ey_low = Vec::new();
    let mut ey_high = Vec::new();

    let mut append_graph = |g_class: &str,
                            gx: &[f64],
                            gy: &[f64],
                            gex_lo: &[f64],
                            gex_hi: &[f64],
                            gey_lo: &[f64],
                            gey_hi: &[f64]|
     -> Result<()> {
        if g_class != first_class {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: graph class mismatch across files ({first_class} vs {g_class})"
            )));
        }
        total_pts = total_pts
            .checked_add(gx.len())
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(|| Error::Unsupported(format!("path {full_path:?}: merged graph point count overflows")))?;
        let est_bytes = (total_pts as u64)
            .checked_mul(8 * arrays_per_pt)
            .and_then(|b| b.checked_add(1024))
            .ok_or_else(|| Error::Unsupported(format!("path {full_path:?}: merged graph size overflows")))?;
        if est_bytes > MAX_OBJECT_SIZE as u64 {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: merged graph would take ~{est_bytes} bytes, exceeding single-object limit {MAX_OBJECT_SIZE}"
            )));
        }
        x.extend_from_slice(gx);
        y.extend_from_slice(gy);
        if class != GraphClass::TGraph {
            ex_low.extend_from_slice(gex_lo);
            ex_high.extend_from_slice(gex_hi);
            ey_low.extend_from_slice(gey_lo);
            ey_high.extend_from_slice(gey_hi);
        }
        Ok(())
    };

    append_graph(
        &first_class,
        &first.x,
        &first.y,
        &first.ex_low,
        &first.ex_high,
        &first.ey_low,
        &first.ey_high,
    )?;

    for (fi, key) in &sources[1..] {
        let g = inputs.with_file(*fi, |f| f.graph(key))?;
        append_graph(
            &g.class_name,
            &g.x,
            &g.y,
            &g.ex_low,
            &g.ex_high,
            &g.ey_low,
            &g.ey_high,
        )?;
    }

    let mut out = match class {
        GraphClass::TGraph => WriteGraph::new(key_name, &first_title, x, y),
        GraphClass::TGraphErrors => WriteGraph::with_errors(key_name, &first_title, x, y, ex_low, ey_low),
        GraphClass::TGraphAsymmErrors => {
            WriteGraph::with_asymmetric_errors(key_name, &first_title, x, y, ex_low, ex_high, ey_low, ey_high)
        }
    };
    out.minimum = first_min;
    out.maximum = first_max;
    fw.add_graph(dir_path, &out).map_err(map_write_err)
}

// ---------------------------------------------------------------------------
// Metadata keys: TParameter<T> (hadd-compatible merge), TObjString, TNamed
// ---------------------------------------------------------------------------

fn write_param_value_same_type(a: WriteParameterValue, b: WriteParameterValue) -> bool {
    std::mem::discriminant(&a) == std::mem::discriminant(&b)
}

fn write_param_value_eq(a: WriteParameterValue, b: WriteParameterValue) -> bool {
    match (a, b) {
        (WriteParameterValue::Bool(x), WriteParameterValue::Bool(y)) => x == y,
        (WriteParameterValue::I32(x), WriteParameterValue::I32(y)) => x == y,
        (WriteParameterValue::I64(x), WriteParameterValue::I64(y)) => x == y,
        (WriteParameterValue::F32(x), WriteParameterValue::F32(y)) => x == y || (x.is_nan() && y.is_nan()),
        (WriteParameterValue::F64(x), WriteParameterValue::F64(y)) => f64_eq(x, y),
        _ => false,
    }
}

fn merge_param_values(
    full_path: &str,
    acc: WriteParameterValue,
    next: WriteParameterValue,
    mode_bits: u32,
) -> Result<WriteParameterValue> {
    let multiply = (mode_bits & PARAM_K_MULTIPLY) != 0;
    let max = (mode_bits & PARAM_K_MAX) != 0;
    let min = (mode_bits & PARAM_K_MIN) != 0;
    let first = (mode_bits & PARAM_K_FIRST) != 0;
    let last = (mode_bits & PARAM_K_LAST) != 0;

    Ok(match (acc, next) {
        // Exact match to ROOT TParameter<Bool_t>::Merge specialization in TParameter.h.
        (WriteParameterValue::Bool(a), WriteParameterValue::Bool(b)) => {
            let v = if multiply || min {
                a && b
            } else if last {
                b
            } else if !first || max {
                a || b
            } else {
                a
            };
            WriteParameterValue::Bool(v)
        }
        (WriteParameterValue::I32(a), WriteParameterValue::I32(b)) => {
            let v = if multiply {
                a.checked_mul(b).ok_or_else(|| {
                    Error::Unsupported(format!(
                        "path {full_path:?}: TParameter<int> multiplication overflow ({a} * {b})"
                    ))
                })?
            } else if max {
                if b > a { b } else { a }
            } else if min {
                if b < a { b } else { a }
            } else if last {
                b
            } else if !first {
                a.checked_add(b).ok_or_else(|| {
                    Error::Unsupported(format!(
                        "path {full_path:?}: TParameter<int> addition overflow ({a} + {b})"
                    ))
                })?
            } else {
                a
            };
            WriteParameterValue::I32(v)
        }
        (WriteParameterValue::I64(a), WriteParameterValue::I64(b)) => {
            let v = if multiply {
                a.checked_mul(b).ok_or_else(|| {
                    Error::Unsupported(format!(
                        "path {full_path:?}: TParameter<Long64_t> multiplication overflow ({a} * {b})"
                    ))
                })?
            } else if max {
                if b > a { b } else { a }
            } else if min {
                if b < a { b } else { a }
            } else if last {
                b
            } else if !first {
                a.checked_add(b).ok_or_else(|| {
                    Error::Unsupported(format!(
                        "path {full_path:?}: TParameter<Long64_t> addition overflow ({a} + {b})"
                    ))
                })?
            } else {
                a
            };
            WriteParameterValue::I64(v)
        }
        (WriteParameterValue::F32(a), WriteParameterValue::F32(b)) => {
            let v = if multiply {
                a * b
            } else if max {
                if b > a { b } else { a }
            } else if min {
                if b < a { b } else { a }
            } else if last {
                b
            } else if !first {
                a + b
            } else {
                a
            };
            WriteParameterValue::F32(v)
        }
        (WriteParameterValue::F64(a), WriteParameterValue::F64(b)) => {
            let v = if multiply {
                a * b
            } else if max {
                if b > a { b } else { a }
            } else if min {
                if b < a { b } else { a }
            } else if last {
                b
            } else if !first {
                a + b
            } else {
                a
            };
            WriteParameterValue::F64(v)
        }
        (a, b) => {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: TParameter type mismatch across input files ({} vs {})",
                a.class_name(),
                b.class_name()
            )));
        }
    })
}

fn merge_parameters<I: InputSet + ?Sized, W: Write + Seek>(
    inputs: &I,
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    sources: &[(usize, Key)],
    fw: &mut FileWriter<W>,
) -> Result<()> {
    let p0: ReadParameter = inputs.with_file(sources[0].0, |f| f.parameter(&sources[0].1))?;
    let wp0 = WriteParameter::try_from(&p0).map_err(map_write_err)?;
    let first_val = wp0.value;
    let first_class = wp0.class_name();
    let mode_bits = wp0.bits;
    let mut out_bits = wp0.bits;
    let mut acc_val = wp0.value;

    for (fi, key) in &sources[1..] {
        let p: ReadParameter = inputs.with_file(*fi, |f| f.parameter(key))?;
        let wp = WriteParameter::try_from(&p).map_err(map_write_err)?;
        if !write_param_value_same_type(acc_val, wp.value) {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: TParameter type mismatch across input files ({first_class} vs {})",
                wp.class_name()
            )));
        }
        if !write_param_value_eq(first_val, wp.value) {
            out_bits &= !PARAM_K_IS_CONST;
        }
        acc_val = merge_param_values(full_path, acc_val, wp.value, mode_bits)?;
    }

    let out = WriteParameter::new(key_name, acc_val).with_bits(out_bits);
    fw.add_parameter(dir_path, &out).map_err(map_write_err)
}

fn merge_obj_strings<I: InputSet + ?Sized, W: Write + Seek>(
    inputs: &I,
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    sources: &[(usize, Key)],
    options: &MergeOptions,
    fw: &mut FileWriter<W>,
) -> Result<()> {
    let first: ReadObjString = inputs.with_file(sources[0].0, |f| f.obj_string(&sources[0].1))?;
    for (fi, key) in &sources[1..] {
        let item = inputs.with_file(*fi, |f| f.obj_string(key))?;
        if item != first {
            match options.metadata_conflict {
                MetadataConflictPolicy::KeepFirst => {}
                MetadataConflictPolicy::ErrorOnMismatch => {
                    return Err(Error::Unsupported(format!(
                        "path {full_path:?}: metadata conflict on TObjString ({:?} vs {:?})",
                        first.value, item.value
                    )));
                }
            }
        }
    }
    let out = WriteObjString::from(&first);
    fw.add_obj_string(dir_path, key_name, &out).map_err(map_write_err)
}

fn merge_nameds<I: InputSet + ?Sized, W: Write + Seek>(
    inputs: &I,
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    sources: &[(usize, Key)],
    options: &MergeOptions,
    fw: &mut FileWriter<W>,
) -> Result<()> {
    let first: ReadNamed = inputs.with_file(sources[0].0, |f| f.named(&sources[0].1))?;
    for (fi, key) in &sources[1..] {
        let item = inputs.with_file(*fi, |f| f.named(key))?;
        if item != first {
            match options.metadata_conflict {
                MetadataConflictPolicy::KeepFirst => {}
                MetadataConflictPolicy::ErrorOnMismatch => {
                    return Err(Error::Unsupported(format!(
                        "path {full_path:?}: metadata conflict on TNamed (({:?}, {:?}) vs ({:?}, {:?}))",
                        first.name, first.title, item.name, item.title
                    )));
                }
            }
        }
    }
    let out = WriteNamed::from(&first);
    fw.add_named_as(dir_path, key_name, &out).map_err(map_write_err)
}

// ---------------------------------------------------------------------------
// TTree merging: schema validation, fast raw-basket copy, and bounded fallback
// ---------------------------------------------------------------------------

enum TreeMergeResult {
    FastCopied,
    Reencoded,
    Skipped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CodecFamily {
    None,
    Zlib,
    Lzma,
    Lz4,
    Zstd,
    Other(i32),
}

fn codec_family(setting: i32) -> CodecFamily {
    if setting <= 0 {
        return CodecFamily::None;
    }
    if setting < 100 {
        return CodecFamily::Zlib;
    }
    let algo = setting / 100;
    let level = setting % 100;
    if level == 0 {
        return CodecFamily::None;
    }
    match algo {
        1 | 3 => CodecFamily::Zlib,
        2 => CodecFamily::Lzma,
        4 => CodecFamily::Lz4,
        5 => CodecFamily::Zstd,
        other => CodecFamily::Other(other),
    }
}

/// ROOT `TBranch::fCompress`: `< 0` (`-1`) inherits the enclosing file's `fCompress`, while `>= 0`
/// is an explicit per-branch setting (`0` = explicitly uncompressed).
fn effective_branch_codec(file_compress: u32, branch_compress: i32) -> CodecFamily {
    let setting = if branch_compress >= 0 { branch_compress } else { file_compress as i32 };
    codec_family(setting)
}

fn basic_cpp_kind(name: &str) -> Option<Kind> {
    let bare = name.trim();
    let bare = bare.strip_prefix("std::").unwrap_or(bare);
    Some(match bare {
        "bool" | "Bool_t" => Kind::Bool,
        "char" | "signed char" | "Char_t" | "int8_t" => Kind::I8,
        "unsigned char" | "UChar_t" | "uint8_t" => Kind::U8,
        "short" | "short int" | "Short_t" | "int16_t" => Kind::I16,
        "unsigned short" | "unsigned short int" | "UShort_t" | "uint16_t" => Kind::U16,
        "int" | "Int_t" | "int32_t" => Kind::I32,
        "unsigned int" | "unsigned" | "UInt_t" | "uint32_t" => Kind::U32,
        "long" | "long int" | "long long" | "Long_t" | "Long64_t" | "int64_t" => Kind::I64,
        "unsigned long" | "unsigned long int" | "unsigned long long" | "ULong_t" | "ULong64_t" | "uint64_t" => {
            Kind::U64
        }
        "float" | "Float_t" => Kind::F32,
        "double" | "Double_t" => Kind::F64,
        _ => return None,
    })
}

fn is_integer_counter_kind(kind: Kind) -> bool {
    matches!(
        kind,
        Kind::I8 | Kind::U8 | Kind::I16 | Kind::U16 | Kind::I32 | Kind::U32 | Kind::I64 | Kind::U64
    )
}

fn branch_to_spec(full_path: &str, branch: &Branch) -> Result<BranchSpec> {
    if !branch.branches.is_empty() {
        return Err(Error::Unsupported(format!(
            "tree {full_path:?}: split branch {:?} with {} sub-branches cannot be merged",
            branch.name,
            branch.branches.len()
        )));
    }
    let [leaf] = branch.leaves.as_slice() else {
        return Err(Error::Unsupported(format!(
            "tree {full_path:?}: branch {:?} has {} leaves (expected 1)",
            branch.name,
            branch.leaves.len()
        )));
    };
    if branch.kind == "TBranchElement" {
        if !matches!(branch.element_type, -1 | 0)
            || branch.streamer_type != -1
            || leaf.class != "TLeafElement"
            || leaf.len != 1
            || leaf.count.is_some()
        {
            return Err(Error::Unsupported(format!(
                "tree {full_path:?}: branch {:?} (TBranchElement {}, fType={}, fStreamerType={}) is not supported for merging",
                branch.name, branch.class_name, branch.element_type, branch.streamer_type
            )));
        }
        let class = branch.class_name.trim();
        let bare = class.strip_prefix("std::").unwrap_or(class);
        let kind = if bare == "string" {
            BranchKind::StdString
        } else if bare == "TString" {
            BranchKind::TString
        } else if let Some(elem) = vector_element(class) {
            if let Some(k) = basic_cpp_kind(elem) {
                BranchKind::Vector(k)
            } else {
                let elem_bare = elem.trim().strip_prefix("std::").unwrap_or(elem.trim());
                if elem_bare == "string" {
                    BranchKind::VectorString
                } else {
                    return Err(Error::Unsupported(format!(
                        "tree {full_path:?}: branch {:?} ({class}) is not supported for merging",
                        branch.name
                    )));
                }
            }
        } else {
            return Err(Error::Unsupported(format!(
                "tree {full_path:?}: branch {:?} ({class}) is not supported for merging",
                branch.name
            )));
        };
        return Ok(BranchSpec::new(branch.name.clone(), kind));
    }

    if branch.kind != "TBranch" {
        return Err(Error::Unsupported(format!(
            "tree {full_path:?}: branch {:?} has unsupported kind {}",
            branch.name, branch.kind
        )));
    }
    let kind = match leaf.class.as_str() {
        "TLeafO" => Kind::Bool,
        "TLeafB" => {
            if leaf.unsigned {
                Kind::U8
            } else {
                Kind::I8
            }
        }
        "TLeafS" => {
            if leaf.unsigned {
                Kind::U16
            } else {
                Kind::I16
            }
        }
        "TLeafI" => {
            if leaf.unsigned {
                Kind::U32
            } else {
                Kind::I32
            }
        }
        "TLeafG" | "TLeafL" => {
            if leaf.unsigned {
                Kind::U64
            } else {
                Kind::I64
            }
        }
        "TLeafF" => Kind::F32,
        "TLeafD" => Kind::F64,
        other => {
            return Err(Error::Unsupported(format!(
                "tree {full_path:?}: branch {:?} has unsupported leaf class {other} for merging",
                branch.name
            )));
        }
    };
    let bkind = if let Some(counter) = &leaf.count {
        if leaf.len != 1 {
            return Err(Error::Unsupported(format!(
                "tree {full_path:?}: counted branch {:?} with fixed inner dimension {} is not supported",
                branch.name, leaf.len
            )));
        }
        BranchKind::CountedArray { kind, counter: counter.clone() }
    } else if leaf.len > 1 {
        let len = usize::try_from(leaf.len).map_err(|_| {
            Error::Unsupported(format!(
                "tree {full_path:?}: branch {:?} has invalid fixed length {}",
                branch.name, leaf.len
            ))
        })?;
        BranchKind::FixedArray { kind, len }
    } else if leaf.len == 1 {
        BranchKind::Scalar(kind)
    } else {
        return Err(Error::Unsupported(format!(
            "tree {full_path:?}: branch {:?} has invalid leaf length {}",
            branch.name, leaf.len
        )));
    };
    Ok(BranchSpec::new(branch.name.clone(), bkind))
}

fn tree_to_specs(full_path: &str, tree: &ReadTree) -> Result<Vec<BranchSpec>> {
    if !tree.unread_branches.is_empty() {
        let summary: Vec<String> = tree
            .unread_branches
            .iter()
            .take(4)
            .map(|u| format!("{} ({})", u.name, u.class_name))
            .collect();
        return Err(Error::Unsupported(format!(
            "tree {full_path:?}: contains {} unread branch(es) that cannot be merged ({})",
            tree.unread_branches.len(),
            summary.join(", ")
        )));
    }
    if tree.branches.is_empty() {
        return Err(Error::Unsupported(format!("tree {full_path:?}: tree has no branches")));
    }
    let mut specs = Vec::with_capacity(tree.branches.len());
    let mut seen: HashSet<&str> = HashSet::with_capacity(tree.branches.len());
    for b in &tree.branches {
        if !seen.insert(b.name.as_str()) {
            return Err(Error::Unsupported(format!(
                "tree {full_path:?}: duplicate branch name {:?} cannot be merged",
                b.name
            )));
        }
        specs.push(branch_to_spec(full_path, b)?);
    }
    Ok(specs)
}

/// Verified metadata for one on-disk `TBasket` approved for fast raw-payload copying.
#[derive(Debug, Clone, Copy)]
struct VerifiedRawBasket {
    file_idx: usize,
    branch_idx: usize,
    seek: u64,
    nbytes: usize,
    src_key_len: usize,
    obj_len: usize,
    dst_last: usize,
    buffer_size: usize,
    nev_buf_size: i32,
    nev_buf: usize,
    global_first_entry: u64,
}

fn magic_matches_any_valid(magic: &[u8]) -> bool {
    magic.len() >= 2 && matches!(&magic[..2], b"ZL" | b"L4" | b"ZS" | b"XZ")
}

fn magic_matches_codec(magic: &[u8], target: CodecFamily) -> bool {
    if magic.len() < 2 {
        return false;
    }
    match target {
        CodecFamily::Zlib => &magic[..2] == b"ZL",
        CodecFamily::Lz4 => &magic[..2] == b"L4",
        CodecFamily::Zstd => &magic[..2] == b"ZS",
        CodecFamily::Lzma => &magic[..2] == b"XZ",
        _ => false,
    }
}

fn verify_compressed_blocks(payload: &[u8], expected_obj_len: usize, required_codec: Option<CodecFamily>) -> bool {
    let mut pos = 0usize;
    let mut total_uncomp = 0usize;
    while pos < payload.len() {
        let Some(hdr) = payload.get(pos..pos + 9) else {
            return false;
        };
        let magic_ok = match required_codec {
            Some(target) => magic_matches_codec(hdr, target),
            None => magic_matches_any_valid(hdr),
        };
        if !magic_ok {
            return false;
        }
        let comp = hdr[3] as usize | ((hdr[4] as usize) << 8) | ((hdr[5] as usize) << 16);
        let uncomp = hdr[6] as usize | ((hdr[7] as usize) << 8) | ((hdr[8] as usize) << 16);
        let Some(next) = pos.checked_add(9).and_then(|p| p.checked_add(comp)) else {
            return false;
        };
        if next > payload.len() {
            return false;
        }
        let Some(new_uncomp) = total_uncomp.checked_add(uncomp) else {
            return false;
        };
        total_uncomp = new_uncomp;
        pos = next;
    }
    pos == payload.len() && total_uncomp == expected_obj_len
}

fn dst_basket_key_len(branch: &str, tree: &str) -> usize {
    let sl = |s: &str| s.len() + if s.len() < 255 { 1 } else { 5 };
    34 + sl("TBasket") + sl(branch) + sl(tree) + 19
}

struct SpanSlice {
    buf: Arc<Vec<u8>>,
    range: Range<usize>,
}

impl Deref for SpanSlice {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        &self.buf[self.range.clone()]
    }
}

/// Read byte spans `(offset, length)` with zero gap joining so preflight basket-header probes
/// never pull intervening basket payloads into memory or over the network.
fn read_spans_zero_gap<S: ByteSource>(file: &RootFile<S>, spans: &[(u64, u64)]) -> Result<Vec<SpanSlice>> {
    if spans.is_empty() {
        return Ok(Vec::new());
    }
    let source = file.source();
    let size = source.len();
    let mut asked = Vec::with_capacity(spans.len());
    for &(offset, len) in spans {
        let len_usize = usize::try_from(len)
            .ok()
            .filter(|_| offset.checked_add(len).is_some_and(|end| end <= size))
            .ok_or_else(|| {
                Error::format(
                    offset,
                    format!("preflight read of {len} bytes at byte {offset} runs past the end of the file ({size} bytes)"),
                )
            })?;
        asked.push((offset, len_usize));
    }
    let ranges = crate::source::joined(&asked, 0);
    let raws: Vec<Arc<Vec<u8>>> = source.read_ranges(&ranges)?.into_iter().map(Arc::new).collect();
    if raws.len() != ranges.len() {
        return Err(Error::SourceChanged(format!(
            "source returned {} ranges for {} requested",
            raws.len(),
            ranges.len()
        )));
    }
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
            Ok(SpanSlice { buf: Arc::clone(&raws[at]), range: from..end })
        })
        .collect()
}

/// Preflight all baskets of all input trees to decide whether fast raw-basket copying can succeed cleanly.
/// Returns `Ok(Some(plan))` when every basket passes every invariant, `Ok(None)` when we must fall back
/// to bounded-batch decode/re-encode, or `Err` on I/O/corruption errors.
#[allow(clippy::too_many_arguments)]
fn preflight_fast_copy<I: InputSet + ?Sized>(
    inputs: &I,
    sources: &[(usize, Key)],
    trees: &[ReadTree],
    branch_maps: &[Vec<usize>],
    key_name: &str,
    specs: &[BranchSpec],
    target_compression: TargetCompression,
) -> Result<Option<Vec<VerifiedRawBasket>>> {
    let required_codec: Option<CodecFamily> = match target_compression {
        TargetCompression::Inherit => None,
        TargetCompression::Fixed(c) => {
            let setting = c.setting().map_err(map_write_err)?;
            let fam = codec_family(setting);
            if matches!(fam, CodecFamily::Lzma | CodecFamily::Other(_)) {
                return Ok(None);
            }
            Some(fam)
        }
    };

    // 1. Metadata eligibility checks across every input tree and branch (aligned by canonical branch name).
    let mut pending: Vec<(usize, usize, usize, u64, usize, u64, i64)> = Vec::new();
    let mut global_offset = 0u64;
    for ((&(file_idx, _), tree), bmap) in sources.iter().zip(trees).zip(branch_maps) {
        let file_compress = if required_codec.is_some() {
            inputs.with_file(file_idx, |f| Ok(f.header().compress))?
        } else {
            0
        };
        let tree_entries = u64::try_from(tree.entries).map_err(|_| {
            Error::format(0, format!("tree {key_name:?} has negative entries {}", tree.entries))
        })?;
        for (b_idx, spec) in specs.iter().enumerate() {
            let branch = &tree.branches[bmap[b_idx]];
            if !branch.embedded_baskets.is_empty() || branch.kept_unread.is_some() {
                return Ok(None);
            }
            if branch.write_basket < 0 {
                return Ok(None);
            }
            let is_var = spec.kind.is_variable();
            if is_var != (branch.entry_offset_len > 0) {
                return Ok(None);
            }
            if let Some(req_codec) = required_codec {
                if effective_branch_codec(file_compress, branch.compress) != req_codec {
                    return Ok(None);
                }
            }
            let wb = branch.write_basket as usize;
            if tree_entries == 0 {
                if wb != 0 {
                    return Ok(None);
                }
                continue;
            }
            if wb == 0
                || branch.basket_seek.len() < wb
                || branch.basket_bytes.len() < wb
                || branch.basket_entry.len() <= wb
            {
                return Ok(None);
            }
            if branch.basket_entry[0] != 0 || branch.basket_entry[wb] != tree.entries {
                return Ok(None);
            }
            for bi in 0..wb {
                let seek = branch.basket_seek[bi];
                let nbytes = branch.basket_bytes[bi];
                let first = branch.basket_entry[bi];
                let next = branch.basket_entry[bi + 1];
                if seek <= 0 || nbytes <= 0 || first < 0 || next <= first {
                    return Ok(None);
                }
                let expected_nev = next - first;
                let global_first = global_offset.checked_add(first as u64).ok_or_else(|| {
                    Error::Unsupported(format!("tree {key_name:?}: merged entry count overflows u64"))
                })?;
                pending.push((file_idx, b_idx, bi, seek as u64, nbytes as usize, global_first, expected_nev));
            }
        }
        global_offset = global_offset.checked_add(tree_entries).ok_or_else(|| {
            Error::Unsupported(format!("tree {key_name:?}: merged entry count overflows u64"))
        })?;
    }

    // 2. Deterministic zero-gap header preflight per file in bounded chunks (does not load full basket payloads).
    let dst_key_lens: Vec<usize> = specs.iter().map(|s| dst_basket_key_len(&s.name, key_name)).collect();
    let mut verified = Vec::with_capacity(pending.len());

    // Group indices by file_idx in deterministic BTreeMap order while preserving chronological order in `verified`.
    let mut per_file: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (pos, &(file_idx, _, _, _, _, _, _)) in pending.iter().enumerate() {
        per_file.entry(file_idx).or_default().push(pos);
    }
    let mut results: Vec<Option<VerifiedRawBasket>> = vec![None; pending.len()];

    for (&file_idx, positions) in &per_file {
        let keep_going = inputs.with_file(file_idx, |file| {
            for chunk in positions.chunks(PREFLIGHT_BASKET_BATCH) {
                let spans: Vec<(u64, u64)> = chunk
                    .iter()
                    .map(|&p| {
                        let (_, _, _, seek, nbytes, _, _) = pending[p];
                        (seek, (nbytes.min(BASKET_HEADER_PROBE)) as u64)
                    })
                    .collect();
                let probes = read_spans_zero_gap(file, &spans)?;
                for (&p, probe) in chunk.iter().zip(probes) {
                    let (_, b_idx, _, seek, nbytes, global_first, expected_nev) = pending[p];
                    let spec = &specs[b_idx];
                    let dst_kl = dst_key_lens[b_idx];

                    // Parse TKey + 19-byte TBasket header; if the header + first 9 payload bytes exceeded our initial
                    // 256-byte probe (e.g. very long branch/tree names), re-read just enough bytes.
                    let mut owned_buf: Option<Vec<u8>>;
                    let mut hdr_slice: &[u8] = &probe;
                    let parsed_key = match parse_key(&mut Cursor::new(hdr_slice, seek)) {
                        Ok(k) => k,
                        Err(_) => {
                            let extra = nbytes.min(i16::MAX as usize + 32);
                            owned_buf = Some(file.read(seek, extra)?);
                            hdr_slice = owned_buf.as_deref().unwrap();
                            match parse_key(&mut Cursor::new(hdr_slice, seek)) {
                                Ok(k) => k,
                                Err(_) => return Ok(false),
                            }
                        }
                    };
                    let src_kl = parsed_key.key_len as usize;
                    let need = src_kl.saturating_add(9).min(nbytes);
                    if hdr_slice.len() < need {
                        owned_buf = Some(file.read(seek, need)?);
                        hdr_slice = owned_buf.as_deref().unwrap();
                    }

                    let mut c = Cursor::new(hdr_slice, seek);
                    let Ok(src_key) = parse_key(&mut c) else {
                        return Ok(false);
                    };
                    if src_key.seek_key != seek
                        || src_key.nbytes as usize != nbytes
                        || src_key.class_name != "TBasket"
                        || src_key.name != spec.name
                    {
                        return Ok(false);
                    }
                    let (Ok(tb_ver), Ok(buf_size), Ok(nev_buf_size), Ok(nev_buf), Ok(src_last), Ok(flag)) =
                        (c.u16(), c.i32(), c.i32(), c.i32(), c.i32(), c.u8())
                    else {
                        return Ok(false);
                    };
                    if !(2..=3).contains(&tb_ver)
                        || nev_buf_size < 0
                        || nev_buf <= 0
                        || i64::from(nev_buf) != expected_nev
                        || flag != 0
                        || c.pos() > src_kl
                        || src_kl > nbytes
                    {
                        return Ok(false);
                    }
                    let obj_len = src_key.obj_len as usize;
                    let payload_len = nbytes - src_kl;
                    if obj_len > MAX_OBJECT_SIZE || payload_len > obj_len {
                        return Ok(false);
                    }
                    let Some(src_data_len) = usize::try_from(src_last).ok().and_then(|l| l.checked_sub(src_kl)) else {
                        return Ok(false);
                    };
                    if src_data_len > obj_len {
                        return Ok(false);
                    }

                    // CRITICAL ROOT FORMAT RULE:
                    // - Fixed-size branches (entry_offset_len <= 0): payload has NO key-length-relative offsets,
                    //   so raw bytes copy verbatim even across 32-bit <-> 64-bit key-length changes; update fLast!
                    // - Variable-size branches (entry_offset_len > 0): entry-offset table inside payload is shifted
                    //   by key_len, so raw bytes can ONLY copy verbatim when src_key_len == dst_key_len and identical
                    //   branch name / tree title; otherwise fall back to re-encode!
                    let dst_last = if spec.kind.is_variable() {
                        if src_kl != dst_kl || src_key.title != key_name {
                            return Ok(false);
                        }
                        src_last as usize
                    } else {
                        let Some(width) = spec.kind.fixed_entry_width() else {
                            return Ok(false);
                        };
                        let Some(expected_bytes) = (nev_buf as usize).checked_mul(width) else {
                            return Ok(false);
                        };
                        if src_data_len != obj_len || src_data_len != expected_bytes {
                            return Ok(false);
                        }
                        let Some(l) = dst_kl.checked_add(src_data_len) else {
                            return Ok(false);
                        };
                        l
                    };

                    // Compression compatibility check on actual basket payload header(s).
                    let is_compressed = payload_len < obj_len;
                    match required_codec {
                        Some(CodecFamily::None) => {
                            if is_compressed {
                                return Ok(false);
                            }
                        }
                        Some(CodecFamily::Zlib | CodecFamily::Lz4 | CodecFamily::Zstd) | None => {
                            if is_compressed {
                                let Some(first_hdr) = hdr_slice.get(src_kl..src_kl + 9) else {
                                    return Ok(false);
                                };
                                let magic_ok = match required_codec {
                                    Some(tc) => magic_matches_codec(first_hdr, tc),
                                    None => magic_matches_any_valid(first_hdr),
                                };
                                if !magic_ok {
                                    return Ok(false);
                                }
                                let comp0 = first_hdr[3] as usize
                                    | ((first_hdr[4] as usize) << 8)
                                    | ((first_hdr[5] as usize) << 16);
                                let uncomp0 = first_hdr[6] as usize
                                    | ((first_hdr[7] as usize) << 8)
                                    | ((first_hdr[8] as usize) << 16);
                                let Some(end0) = 9usize.checked_add(comp0) else {
                                    return Ok(false);
                                };
                                if end0 == payload_len {
                                    if uncomp0 != obj_len {
                                        return Ok(false);
                                    }
                                } else if end0 < payload_len {
                                    // Multi-block (>16 MiB) compressed basket: verify full block chain.
                                    let full_payload = file.read(seek + src_kl as u64, payload_len)?;
                                    if !verify_compressed_blocks(&full_payload, obj_len, required_codec) {
                                        return Ok(false);
                                    }
                                } else {
                                    return Ok(false);
                                }
                            }
                        }
                        _ => return Ok(false),
                    }

                    let buffer_size = if buf_size > 0 { buf_size as usize } else { DEFAULT_BASKET_SIZE };
                    results[p] = Some(VerifiedRawBasket {
                        file_idx,
                        branch_idx: b_idx,
                        seek,
                        nbytes,
                        src_key_len: src_kl,
                        obj_len,
                        dst_last,
                        buffer_size,
                        nev_buf_size,
                        nev_buf: nev_buf as usize,
                        global_first_entry: global_first,
                    });
                }
            }
            Ok(true)
        })?;
        if !keep_going {
            return Ok(None);
        }
    }

    for item in results {
        let Some(v) = item else {
            return Ok(None);
        };
        verified.push(v);
    }
    Ok(Some(verified))
}

/// Extract `fMaximum` for integer counter branches (`TLeafB`/`TLeafS`/`TLeafI`/`TLeafL`/`TLeafG`)
/// directly from a `TTree`/`TNtuple` record without reading baskets.
/// Omits any counter whose leaf does not have `fIsRange` set (caller then scans the counter column).
fn extract_counter_maxima_from_tree_record<S: ByteSource>(
    file: &RootFile<S>,
    key: &Key,
    counter_names: &HashSet<&str>,
) -> Result<HashMap<String, i32>> {
    if counter_names.is_empty() {
        return Ok(HashMap::new());
    }
    let (object, origin) = file.read_object(key)?;
    let (slice, slice_origin) = if key.class_name == "TTree" {
        (object.as_slice(), origin)
    } else {
        let mut c = Cursor::new(&object, origin);
        c.version()?;
        let at = c.pos();
        (&object[at..], origin + at as u64)
    };
    let mut c = Cursor::new(slice, slice_origin);
    let mut classes: HashMap<u64, String> = HashMap::new();
    let header = c.version()?;
    let version = header.version;
    if !(16..=20).contains(&version) {
        return Ok(HashMap::new());
    }
    let _ = c.tnamed()?;
    c.skip_versioned("TAttLine")?;
    c.skip_versioned("TAttFill")?;
    c.skip_versioned("TAttMarker")?;
    let _entries = c.i64()?;
    let _tot = c.i64()?;
    let _zip = c.i64()?;
    let _saved = c.i64()?;
    if version >= 18 {
        let _flushed = c.i64()?;
    }
    let _weight = c.f64()?;
    let _ti = c.i32()?;
    let _sf = c.i32()?;
    let _up = c.i32()?;
    if version >= 17 {
        let _deol = c.i32()?;
    }
    let n_cluster_range = if version >= 19 { c.i32()? } else { 0 };
    let _me = c.i64()?;
    let _mel = c.i64()?;
    let _mvs = c.i64()?;
    let _as = c.i64()?;
    if version >= 18 {
        let _af = c.i64()?;
    }
    let _est = c.i64()?;
    if version >= 19 {
        if n_cluster_range < 0 {
            return Ok(HashMap::new());
        }
        if c.u8()? != 0 {
            let _ = c.i64_array(n_cluster_range as usize)?;
        }
        if c.u8()? != 0 {
            let _ = c.i64_array(n_cluster_range as usize)?;
        }
    }
    if version >= 20 {
        c.skip_versioned("TIOFeatures")?;
    }
    let mut maxima = HashMap::new();
    scan_branches_for_counter_maxima(&mut c, &mut classes, counter_names, &mut maxima, 0)?;
    Ok(maxima)
}

enum RawObjAny {
    Null,
    Ref,
    Object { class: String, end: usize },
}

fn scan_object_any(c: &mut Cursor, classes: &mut HashMap<u64, String>) -> Result<RawObjAny> {
    let beginning = c.displacement();
    let first = c.u32()?;
    let (count_end, tag) = if first & BYTE_COUNT_MASK != 0 && first != NEW_CLASS_TAG {
        let count = (first & !BYTE_COUNT_MASK) as usize;
        let end = c
            .pos()
            .checked_add(count)
            .filter(|&e| e <= c.pos() + c.remaining())
            .ok_or_else(|| c.error("object byte count runs past buffer"))?;
        let tag_pos = c.displacement();
        (Some((end, tag_pos)), c.u32()?)
    } else {
        (None, first)
    };
    if tag == 0 {
        return Ok(RawObjAny::Null);
    }
    if tag & CLASS_MASK == 0 {
        return Ok(RawObjAny::Ref);
    }
    let Some((end, tag_pos)) = count_end else {
        return Err(c.error("object without byte count"));
    };
    let class = if tag == NEW_CLASS_TAG {
        let name = c.cstring()?;
        classes.insert(tag_pos.saturating_add(2), name.clone());
        name
    } else {
        let key = (tag & !CLASS_MASK) as u64;
        classes.get(&key).cloned().unwrap_or_default()
    };
    classes.insert(beginning.saturating_add(2), class.clone());
    Ok(RawObjAny::Object { class, end })
}

fn scan_branches_for_counter_maxima(
    c: &mut Cursor,
    classes: &mut HashMap<u64, String>,
    counter_names: &HashSet<&str>,
    maxima: &mut HashMap<String, i32>,
    depth: usize,
) -> Result<()> {
    if depth > MAX_TREE_SCAN_DEPTH {
        return Ok(());
    }
    let header = c.version()?;
    c.tobject()?;
    let _ = c.string()?;
    let n = c.i32()?.max(0) as usize;
    let _lb = c.i32()?;
    for _ in 0..n {
        if let RawObjAny::Object { class, end } = scan_object_any(c, classes)? {
            if class == "TBranch" {
                let bver = c.version()?;
                if (11..=13).contains(&bver.version) {
                    let (bname, _) = c.tnamed()?;
                    c.skip_versioned("TAttFill")?;
                    let _ = (c.i32()?, c.i32()?, c.i32()?, c.i32()?, c.i64()?);
                    if bver.version >= 13 {
                        c.skip_versioned("TIOFeatures")?;
                    }
                    let _ = (c.i32()?, c.i32()?, c.i32()?, c.i64()?, c.i64()?, c.i64()?, c.i64()?);
                    // Skip fBranches (TObjArray)
                    let sb = c.version()?;
                    if let Some(sb_end) = sb.end {
                        c.seek(sb_end)?;
                    }
                    // Always scan fLeaves so class back-references (e.g. TLeafI registered on an earlier
                    // non-counter branch) are recorded in `classes`.
                    let lh = c.version()?;
                    c.tobject()?;
                    let _ = c.string()?;
                    let ln = c.i32()?.max(0) as usize;
                    let _ = c.i32()?;
                    let want = counter_names.contains(bname.as_str());
                    for _ in 0..ln {
                        if let RawObjAny::Object { class: lcls, end: lend } = scan_object_any(c, classes)? {
                            if want && matches!(lcls.as_str(), "TLeafB" | "TLeafS" | "TLeafI" | "TLeafL" | "TLeafG") {
                                let lv = c.version()?;
                                if lv.version == 1 {
                                    let base = c.version()?;
                                    let _ = c.tnamed()?;
                                    let _ = (c.i32()?, c.i32()?, c.i32()?);
                                    let is_range = c.u8()?;
                                    let unsigned = c.u8()? != 0;
                                    if let Some(base_end) = base.end {
                                        c.seek(base_end)?;
                                    }
                                    let max_opt: Option<u64> = match lcls.as_str() {
                                        "TLeafB" => {
                                            let _min = c.u8()?;
                                            let max = c.u8()?;
                                            if unsigned {
                                                Some(u64::from(max))
                                            } else {
                                                let s = max as i8;
                                                (s >= 0).then_some(s as u64)
                                            }
                                        }
                                        "TLeafS" => {
                                            let _min = c.u16()?;
                                            let max = c.u16()?;
                                            if unsigned {
                                                Some(u64::from(max))
                                            } else {
                                                let s = max as i16;
                                                (s >= 0).then_some(s as u64)
                                            }
                                        }
                                        "TLeafI" => {
                                            let _min = c.u32()?;
                                            let max = c.u32()?;
                                            if unsigned {
                                                Some(u64::from(max))
                                            } else {
                                                let s = max as i32;
                                                (s >= 0).then_some(s as u64)
                                            }
                                        }
                                        "TLeafL" | "TLeafG" => {
                                            let _min = c.u64()?;
                                            let max = c.u64()?;
                                            if unsigned {
                                                Some(max)
                                            } else {
                                                let s = max as i64;
                                                (s >= 0).then_some(s as u64)
                                            }
                                        }
                                        _ => None,
                                    };
                                    if is_range != 0 {
                                        if let Some(val) = max_opt {
                                            let clamped = val.min(i32::MAX as u64) as i32;
                                            let entry = maxima.entry(bname.clone()).or_insert(0);
                                            if clamped > *entry {
                                                *entry = clamped;
                                            }
                                        }
                                    }
                                }
                            }
                            c.seek(lend)?;
                        }
                    }
                    if let Some(lh_end) = lh.end {
                        c.seek(lh_end)?;
                    }
                }
            }
            c.seek(end)?;
        }
    }
    if let Some(end) = header.end {
        c.seek(end)?;
    }
    Ok(())
}

/// Merge a `TTree`/`TNtuple`/`TNtupleD`.
fn merge_trees<I: InputSet + ?Sized, W: Write + Seek>(
    inputs: &I,
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    sources: &[(usize, Key)],
    options: &MergeOptions,
    fw: &mut FileWriter<W>,
) -> Result<TreeMergeResult> {
    let mut trees = Vec::with_capacity(sources.len());
    for (fi, _) in sources {
        match inputs.with_file(*fi, |f| f.tree_at(full_path)) {
            Ok(t) => trees.push(t),
            Err(Error::Unsupported(_)) if options.unsupported_policy == UnsupportedObjectPolicy::Skip => {
                return Ok(TreeMergeResult::Skipped);
            }
            Err(e) => return Err(e),
        }
    }

    // Validate first tree's branch specs (skippable under UnsupportedObjectPolicy::Skip).
    let specs = match tree_to_specs(full_path, &trees[0]) {
        Ok(s) => s,
        Err(Error::Unsupported(_)) if options.unsupported_policy == UnsupportedObjectPolicy::Skip => {
            return Ok(TreeMergeResult::Skipped);
        }
        Err(e) => return Err(e),
    };

    // Align every input tree's branches by name (independent of branch ordering across files).
    let mut branch_maps: Vec<Vec<usize>> = Vec::with_capacity(trees.len());
    branch_maps.push((0..specs.len()).collect());

    for (idx, t) in trees.iter().enumerate().skip(1) {
        let other_specs = match tree_to_specs(full_path, t) {
            Ok(s) => s,
            Err(Error::Unsupported(_)) if options.unsupported_policy == UnsupportedObjectPolicy::Skip => {
                return Ok(TreeMergeResult::Skipped);
            }
            Err(e) => return Err(e),
        };
        if other_specs.len() != specs.len() {
            return Err(Error::Unsupported(format!(
                "tree {full_path:?}: branch count mismatch in input file {idx} ({} vs {})",
                other_specs.len(),
                specs.len()
            )));
        }
        let by_name: HashMap<&str, usize> = other_specs
            .iter()
            .enumerate()
            .map(|(i, s)| (s.name.as_str(), i))
            .collect();
        let mut bmap = Vec::with_capacity(specs.len());
        for spec in &specs {
            let Some(&src_idx) = by_name.get(spec.name.as_str()) else {
                return Err(Error::Unsupported(format!(
                    "tree {full_path:?}: branch {:?} missing in input file {idx}",
                    spec.name
                )));
            };
            if other_specs[src_idx] != *spec {
                return Err(Error::Unsupported(format!(
                    "tree {full_path:?}: branch {:?} schema mismatch in input file {idx}",
                    spec.name
                )));
            }
            bmap.push(src_idx);
        }
        branch_maps.push(bmap);
    }

    // Pre-validate counted-array counter ordering/type before creating a TreeWriter so unsupported
    // layouts (e.g. counter declared after counted branch or non-integer counter) can be cleanly
    // skipped under UnsupportedObjectPolicy::Skip without touching FileWriter.
    {
        let mut seen_counters: HashMap<&str, Kind> = HashMap::with_capacity(specs.len());
        for spec in &specs {
            if let BranchKind::CountedArray { counter, .. } = &spec.kind {
                let valid = seen_counters
                    .get(counter.as_str())
                    .copied()
                    .is_some_and(is_integer_counter_kind);
                if !valid {
                    if options.unsupported_policy == UnsupportedObjectPolicy::Skip {
                        return Ok(TreeMergeResult::Skipped);
                    }
                    return Err(Error::Unsupported(format!(
                        "tree {full_path:?}: counted branch {:?} references counter {counter:?}, which must appear as an earlier integer scalar branch",
                        spec.name
                    )));
                }
            }
            if let BranchKind::Scalar(k) = spec.kind {
                seen_counters.insert(spec.name.as_str(), k);
            }
        }
    }

    let mut total_entries = 0u64;
    for t in &trees {
        let e = u64::try_from(t.entries).map_err(|_| {
            Error::format(0, format!("tree {full_path:?} has negative entry count {}", t.entries))
        })?;
        total_entries = total_entries
            .checked_add(e)
            .filter(|&sum| sum <= i64::MAX as u64)
            .ok_or_else(|| Error::Unsupported(format!("tree {full_path:?}: merged entry count overflows i64")))?;
    }
    let tree_title = trees[0].title.clone();

    // Preserve input fBasketSize unless caller explicitly requested a custom basket size.
    let inherited_basket_size = if options.explicit_basket_size
        || (options.write.basket_size != DEFAULT_BASKET_SIZE && options.write.basket_size != 0)
    {
        options.write.basket_size
    } else {
        trees[0]
            .branches
            .iter()
            .filter_map(|b| usize::try_from(b.basket_size).ok().filter(|&sz| sz > 0))
            .max()
            .map(|sz| sz.min(MAX_INHERITED_BASKET_SIZE))
            .unwrap_or(DEFAULT_BASKET_SIZE)
    };

    // Identify counter branches across all 8 integer scalar kinds (referenced by any CountedArray branch).
    let counter_branch_indices: HashMap<&str, (usize, Kind)> = specs
        .iter()
        .enumerate()
        .filter_map(|(i, s)| match s.kind {
            BranchKind::Scalar(k) if is_integer_counter_kind(k) => Some((s.name.as_str(), (i, k))),
            _ => None,
        })
        .collect();
    let mut used_counters: HashSet<&str> = HashSet::new();
    for s in &specs {
        if let BranchKind::CountedArray { counter, .. } = &s.kind {
            used_counters.insert(counter.as_str());
        }
    }

    // Try fast raw compressed-basket copy when enabled.
    if options.fast_tree_copy {
        if let Some(plan) = preflight_fast_copy(
            inputs,
            sources,
            &trees,
            &branch_maps,
            key_name,
            &specs,
            options.target_compression,
        )? {
            // Compute counter leaf maxima across all input trees (from TLeaf*::fMaximum, zero basket reads
            // when available; falling back to scanning only the counter column if fIsRange was unset).
            let mut counter_max: HashMap<usize, i32> = HashMap::new();
            if !used_counters.is_empty() {
                for (((fi, key), tree), bmap) in sources.iter().zip(&trees).zip(&branch_maps) {
                    inputs.with_file(*fi, |file| {
                        let parsed = extract_counter_maxima_from_tree_record(file, key, &used_counters)?;
                        for &cname in &used_counters {
                            let Some(&(b_idx, kind)) = counter_branch_indices.get(cname) else {
                                continue;
                            };
                            let m = if let Some(&v) = parsed.get(cname) {
                                v
                            } else {
                                scan_counter_branch_max(
                                    file,
                                    &tree.branches[bmap[b_idx]],
                                    kind,
                                    tree.entries,
                                    options.tree_batch_entries,
                                )?
                            };
                            let slot = counter_max.entry(b_idx).or_insert(0);
                            if m > *slot {
                                *slot = m;
                            }
                        }
                        Ok(())
                    })?;
                }
            }

            let mut tw = fw
                .create_tree(dir_path, key_name, &tree_title, specs)
                .map_err(map_write_err)?;
            tw.basket_size = inherited_basket_size;

            // Stream baskets in bounded read chunks per file (no decompression, no recompression, zero-copy views).
            let mut cursor = 0usize;
            while cursor < plan.len() {
                let file_idx = plan[cursor].file_idx;
                let mut batch_end = cursor;
                let mut budget = 0usize;
                while batch_end < plan.len() && plan[batch_end].file_idx == file_idx {
                    let sz = plan[batch_end].nbytes;
                    if batch_end > cursor && budget.saturating_add(sz) > FAST_COPY_READ_BUDGET {
                        break;
                    }
                    budget = budget.saturating_add(sz);
                    batch_end += 1;
                }
                let spans: Vec<(u64, u64)> = plan[cursor..batch_end]
                    .iter()
                    .map(|b| (b.seek, b.nbytes as u64))
                    .collect();
                inputs.with_file(file_idx, |file| {
                    let raws = file.read_span_slices(&spans)?;
                    for (bk, raw) in plan[cursor..batch_end].iter().zip(raws) {
                        let payload = raw.as_slice().get(bk.src_key_len..).ok_or_else(|| {
                            Error::format(bk.seek, "raw basket shorter than its key header during fast copy")
                        })?;
                        tw.append_raw_basket(
                            bk.branch_idx,
                            bk.buffer_size,
                            bk.nev_buf_size,
                            bk.nev_buf,
                            bk.global_first_entry,
                            bk.obj_len,
                            bk.dst_last,
                            payload,
                        )
                        .map_err(map_write_err)?;
                    }
                    Ok(())
                })?;
                cursor = batch_end;
            }
            for (b_idx, max_val) in counter_max {
                tw.raise_counter_max(b_idx, max_val);
            }
            tw.set_total_entries(total_entries).map_err(map_write_err)?;
            tw.finish().map_err(map_write_err)?;
            return Ok(TreeMergeResult::FastCopied);
        }
    }

    // Fallback path: bounded-batch decode and re-encode with coalesced multi-branch numeric reads.
    let numeric_spec_indices: Vec<usize> = specs
        .iter()
        .enumerate()
        .filter_map(|(i, s)| match s.kind {
            BranchKind::Scalar(_)
            | BranchKind::FixedArray { .. }
            | BranchKind::CountedArray { .. }
            | BranchKind::Vector(_) => Some(i),
            BranchKind::StdString | BranchKind::TString | BranchKind::VectorString => None,
        })
        .collect();
    let string_spec_indices: Vec<usize> = specs
        .iter()
        .enumerate()
        .filter_map(|(i, s)| match s.kind {
            BranchKind::StdString | BranchKind::TString | BranchKind::VectorString => Some(i),
            _ => None,
        })
        .collect();

    let mut tw = fw
        .create_tree(dir_path, key_name, &tree_title, specs.clone())
        .map_err(map_write_err)?;
    tw.basket_size = inherited_basket_size;

    let batch_size = i64::try_from(options.tree_batch_entries).unwrap_or(i64::MAX).max(1);
    for (((fi, _), tree), bmap) in sources.iter().zip(&trees).zip(&branch_maps) {
        if tree.entries == 0 {
            continue;
        }
        let numeric_branches: Vec<&Branch> = numeric_spec_indices
            .iter()
            .map(|&si| &tree.branches[bmap[si]])
            .collect();
        inputs.with_file(*fi, |file| {
            let mut start = 0i64;
            while start < tree.entries {
                let stop = start.saturating_add(batch_size).min(tree.entries);
                let mut col_slots: Vec<Option<Column>> = vec![None; specs.len()];
                if !numeric_branches.is_empty() {
                    let batch_vals = file.read_branches(&numeric_branches, start, stop)?;
                    for (&si, vals) in numeric_spec_indices.iter().zip(batch_vals) {
                        let branch = &tree.branches[bmap[si]];
                        col_slots[si] = Some(values_to_branch_column(branch, &specs[si], vals)?);
                    }
                }
                for &si in &string_spec_indices {
                    let branch = &tree.branches[bmap[si]];
                    let col = match &specs[si].kind {
                        BranchKind::StdString => Column::StdString(file.read_strings(branch, start, stop)?),
                        BranchKind::TString => Column::TString(file.read_strings(branch, start, stop)?),
                        BranchKind::VectorString => Column::VectorString(file.read_string_vectors(branch, start, stop)?),
                        _ => unreachable!("string_spec_indices only holds string kinds"),
                    };
                    col_slots[si] = Some(col);
                }
                let cols: Vec<Column> = col_slots.into_iter().map(|c| c.expect("every column populated")).collect();
                tw.fill_batch(&cols).map_err(map_write_err)?;
                start = stop;
            }
            Ok(())
        })?;
    }
    tw.finish().map_err(map_write_err)?;
    Ok(TreeMergeResult::Reencoded)
}

fn scan_counter_branch_max<S: ByteSource>(
    file: &RootFile<S>,
    branch: &Branch,
    kind: Kind,
    entries: i64,
    batch_entries: usize,
) -> Result<i32> {
    let step = i64::try_from(batch_entries).unwrap_or(i64::MAX).max(1);
    let mut start = 0i64;
    let mut max_val = 0i32;
    while start < entries {
        let stop = start.saturating_add(step).min(entries);
        let vals = file.read_range(branch, start, stop)?;
        let update_signed = |v: i64, max_val: &mut i32| -> Result<()> {
            if v < 0 {
                return Err(Error::format(0, format!("counter branch {:?} has negative count {v}", branch.name)));
            }
            let clamped = (v as u64).min(i32::MAX as u64) as i32;
            if clamped > *max_val {
                *max_val = clamped;
            }
            Ok(())
        };
        let update_unsigned = |v: u64, max_val: &mut i32| {
            let clamped = v.min(i32::MAX as u64) as i32;
            if clamped > *max_val {
                *max_val = clamped;
            }
        };
        match kind {
            Kind::I8 => {
                for v in vals.to_i8_vec()? {
                    update_signed(i64::from(v), &mut max_val)?;
                }
            }
            Kind::U8 => {
                for v in vals.to_u8_vec()? {
                    update_unsigned(u64::from(v), &mut max_val);
                }
            }
            Kind::I16 => {
                for v in vals.to_i16_vec()? {
                    update_signed(i64::from(v), &mut max_val)?;
                }
            }
            Kind::U16 => {
                for v in vals.to_u16_vec()? {
                    update_unsigned(u64::from(v), &mut max_val);
                }
            }
            Kind::I32 => {
                for v in vals.to_i32_vec()? {
                    update_signed(i64::from(v), &mut max_val)?;
                }
            }
            Kind::U32 => {
                for v in vals.to_u32_vec()? {
                    update_unsigned(u64::from(v), &mut max_val);
                }
            }
            Kind::I64 => {
                for v in vals.to_i64_vec()? {
                    update_signed(v, &mut max_val)?;
                }
            }
            Kind::U64 => {
                for v in vals.to_u64_vec()? {
                    update_unsigned(v, &mut max_val);
                }
            }
            _ => {
                return Err(Error::Unsupported(format!(
                    "counter branch {:?} has non-integer kind {:?}",
                    branch.name, kind
                )));
            }
        }
        start = stop;
    }
    Ok(max_val)
}

fn values_to_scalar_column(vals: Values, kind: Kind) -> Result<Column> {
    Ok(match kind {
        Kind::Bool => Column::Bool(vals.to_bool_vec()?),
        Kind::I8 => Column::I8(vals.to_i8_vec()?),
        Kind::U8 => Column::U8(vals.to_u8_vec()?),
        Kind::I16 => Column::I16(vals.to_i16_vec()?),
        Kind::U16 => Column::U16(vals.to_u16_vec()?),
        Kind::I32 => Column::I32(vals.to_i32_vec()?),
        Kind::U32 => Column::U32(vals.to_u32_vec()?),
        Kind::I64 => Column::I64(vals.to_i64_vec()?),
        Kind::U64 => Column::U64(vals.to_u64_vec()?),
        Kind::F32 => Column::F32(vals.to_f32_vec()?),
        Kind::F64 => Column::F64(vals.to_f64_vec()?),
    })
}

fn values_to_branch_column(branch: &Branch, spec: &BranchSpec, vals: Values) -> Result<Column> {
    match &spec.kind {
        BranchKind::Scalar(kind) => values_to_scalar_column(vals, *kind),
        BranchKind::FixedArray { kind, len } => Ok(Column::FixedArray { kind: *kind, len: *len, values: vals.bytes }),
        BranchKind::CountedArray { kind, counter } => {
            let counts = vals
                .counts
                .ok_or_else(|| Error::format(0, format!("counted branch {:?} read without entry counts", branch.name)))?;
            Ok(Column::Counted { counter: counter.clone(), kind: *kind, counts, values: vals.bytes })
        }
        BranchKind::Vector(kind) => {
            let counts = vals
                .counts
                .ok_or_else(|| Error::format(0, format!("vector branch {:?} read without entry counts", branch.name)))?;
            Ok(Column::Vector { kind: *kind, counts, values: vals.bytes })
        }
        _ => unreachable!("values_to_branch_column only called for numeric branch kinds"),
    }
}

// ---------------------------------------------------------------------------
// Format 1.0 ROOT::RNTuple merging
// ---------------------------------------------------------------------------

fn is_writable_column_type(ct: ColumnType) -> bool {
    matches!(
        ct,
        ColumnType::Bit
            | ColumnType::Byte
            | ColumnType::Char
            | ColumnType::Int8
            | ColumnType::UInt8
            | ColumnType::Int16
            | ColumnType::UInt16
            | ColumnType::Int32
            | ColumnType::UInt32
            | ColumnType::Int64
            | ColumnType::UInt64
            | ColumnType::Real32
            | ColumnType::Real64
            | ColumnType::Index32
            | ColumnType::Index64
            | ColumnType::SplitInt16
            | ColumnType::SplitUInt16
            | ColumnType::SplitInt32
            | ColumnType::SplitUInt32
            | ColumnType::SplitInt64
            | ColumnType::SplitUInt64
            | ColumnType::SplitReal32
            | ColumnType::SplitReal64
            | ColumnType::SplitIndex32
            | ColumnType::SplitIndex64
    )
}

fn primary_column_type(nt: &RNTuple, field: &RNTupleField) -> Option<ColumnType> {
    field
        .columns
        .iter()
        .map(|&cid| &nt.columns[cid])
        .find(|col| col.representation == 0 && col.index == 0)
        .map(|col| col.column_type)
}

fn reconstruct_field_spec(
    nt: &RNTuple,
    field_id: usize,
    full_path: &str,
    depth: usize,
) -> Result<(FieldSpec, Option<ColumnType>)> {
    if depth > MAX_FIELD_DEPTH {
        return Err(Error::Unsupported(format!(
            "RNTuple {full_path:?}: field nesting depth exceeds {MAX_FIELD_DEPTH}"
        )));
    }
    let f = &nt.fields[field_id];
    if f.projected_from.is_some() {
        return Err(Error::Unsupported(format!(
            "RNTuple {full_path:?}: projected field {:?} cannot be merged",
            nt.path(field_id)
        )));
    }
    let primary_ct = primary_column_type(nt, f).filter(|&ct| is_writable_column_type(ct));

    match f.structure {
        Structure::Plain => {
            if f.repetitions > 0 {
                if f.children.len() != 1 {
                    return Err(Error::Unsupported(format!(
                        "RNTuple {full_path:?}: repetitive field {:?} ({}) with {} subfields is not supported for merging",
                        nt.path(field_id),
                        f.type_name,
                        f.children.len()
                    )));
                }
                let size = usize::try_from(f.repetitions).map_err(|_| {
                    Error::Unsupported(format!(
                        "RNTuple {full_path:?}: array field {:?} repetition count {} overflows usize",
                        nt.path(field_id),
                        f.repetitions
                    ))
                })?;
                if size == 0 {
                    return Err(Error::Unsupported(format!(
                        "RNTuple {full_path:?}: array field {:?} has size 0",
                        nt.path(field_id)
                    )));
                }
                let (item, _) = reconstruct_field_spec(nt, f.children[0], full_path, depth + 1)?;
                return Ok((FieldSpec::array(size, item), None));
            }
            if f.type_name == "std::string" {
                return Ok((FieldSpec::String, primary_ct));
            }
            if !f.children.is_empty() {
                return Err(Error::Unsupported(format!(
                    "RNTuple {full_path:?}: plain wrapper field {:?} ({}) is not supported for merging",
                    nt.path(field_id),
                    f.type_name
                )));
            }
            let leaf = match f.type_name.as_str() {
                "bool" => FieldSpec::Bool,
                "char" => FieldSpec::Char,
                "std::byte" => FieldSpec::Byte,
                "std::int8_t" | "int8_t" => FieldSpec::I8,
                "std::uint8_t" | "uint8_t" => FieldSpec::U8,
                "std::int16_t" | "int16_t" => FieldSpec::I16,
                "std::uint16_t" | "uint16_t" => FieldSpec::U16,
                "std::int32_t" | "int32_t" => FieldSpec::I32,
                "std::uint32_t" | "uint32_t" => FieldSpec::U32,
                "std::int64_t" | "int64_t" => FieldSpec::I64,
                "std::uint64_t" | "uint64_t" => FieldSpec::U64,
                "float" => FieldSpec::F32,
                "double" => FieldSpec::F64,
                other => {
                    return Err(Error::Unsupported(format!(
                        "RNTuple {full_path:?}: field {:?} has unsupported type {other:?} for merging",
                        nt.path(field_id)
                    )));
                }
            };
            Ok((leaf, primary_ct))
        }
        Structure::Collection => {
            if f.children.len() != 1 {
                return Err(Error::Unsupported(format!(
                    "RNTuple {full_path:?}: collection field {:?} ({}) has {} subfields (expected 1)",
                    nt.path(field_id),
                    f.type_name,
                    f.children.len()
                )));
            }
            let (item, _) = reconstruct_field_spec(nt, f.children[0], full_path, depth + 1)?;
            let spec = if f.type_name.starts_with("std::optional<") {
                FieldSpec::optional(item)
            } else if f.type_name.starts_with("ROOT::VecOps::RVec<") {
                FieldSpec::rvec(item)
            } else if f.type_name.starts_with("std::vector<") || f.type_name.is_empty() {
                FieldSpec::vector(item)
            } else {
                return Err(Error::Unsupported(format!(
                    "RNTuple {full_path:?}: collection field {:?} of type {:?} is not supported for merging",
                    nt.path(field_id),
                    f.type_name
                )));
            };
            Ok((spec, primary_ct))
        }
        Structure::Record => {
            let mut members = Vec::with_capacity(f.children.len());
            for &cid in &f.children {
                let child = &nt.fields[cid];
                let (cspec, _) = reconstruct_field_spec(nt, cid, full_path, depth + 1)?;
                members.push((child.name.clone(), cspec));
            }
            Ok((FieldSpec::record(f.type_name.clone(), members), None))
        }
        other => Err(Error::Unsupported(format!(
            "RNTuple {full_path:?}: field {:?} has unsupported structure {other:?} for merging",
            nt.path(field_id)
        ))),
    }
}

fn is_index_column_type(ct: ColumnType) -> bool {
    matches!(
        ct,
        ColumnType::Index32 | ColumnType::Index64 | ColumnType::SplitIndex32 | ColumnType::SplitIndex64
    )
}

fn leaf_column_type_compatible(spec: &FieldSpec, ct: ColumnType) -> bool {
    match spec {
        FieldSpec::Bool => matches!(ct, ColumnType::Bit),
        FieldSpec::Char => matches!(ct, ColumnType::Char | ColumnType::Int8),
        FieldSpec::Byte => matches!(ct, ColumnType::Byte | ColumnType::UInt8),
        FieldSpec::I8 => matches!(ct, ColumnType::Int8),
        FieldSpec::U8 => matches!(ct, ColumnType::UInt8),
        FieldSpec::I16 => matches!(ct, ColumnType::Int16 | ColumnType::SplitInt16),
        FieldSpec::U16 => matches!(ct, ColumnType::UInt16 | ColumnType::SplitUInt16),
        FieldSpec::I32 => matches!(ct, ColumnType::Int32 | ColumnType::SplitInt32),
        FieldSpec::U32 => matches!(ct, ColumnType::UInt32 | ColumnType::SplitUInt32),
        FieldSpec::I64 => matches!(ct, ColumnType::Int64 | ColumnType::SplitInt64),
        FieldSpec::U64 => matches!(ct, ColumnType::UInt64 | ColumnType::SplitUInt64),
        FieldSpec::F32 => matches!(ct, ColumnType::Real32 | ColumnType::SplitReal32),
        FieldSpec::F64 => matches!(ct, ColumnType::Real64 | ColumnType::SplitReal64),
        FieldSpec::String => is_index_column_type(ct),
        _ => false,
    }
}

/// Apply an explicit primary column encoding when all inputs agree on the same writable column type.
fn apply_agreed_encoding(
    ntuples: &[RNTuple],
    field_ids: &[usize],
    spec: FieldSpec,
    depth: usize,
) -> FieldSpec {
    if depth > MAX_FIELD_DEPTH {
        return spec;
    }
    let first_ct = primary_column_type(&ntuples[0], &ntuples[0].fields[field_ids[0]])
        .filter(|&ct| is_writable_column_type(ct));
    let agreed_ct = first_ct.filter(|&ct| {
        ntuples[1..].iter().zip(&field_ids[1..]).all(|(nt, &fid)| {
            primary_column_type(nt, &nt.fields[fid]) == Some(ct)
        })
    });
    match spec {
        FieldSpec::Array { size, item } => {
            let child_ids: Vec<usize> = ntuples
                .iter()
                .zip(field_ids)
                .map(|(nt, &fid)| nt.fields[fid].children[0])
                .collect();
            let item = apply_agreed_encoding(ntuples, &child_ids, *item, depth + 1);
            FieldSpec::array(size, item)
        }
        FieldSpec::Record { type_name, fields } => {
            let new_fields = fields
                .into_iter()
                .enumerate()
                .map(|(idx, (mname, mspec))| {
                    let child_ids: Vec<usize> = ntuples
                        .iter()
                        .zip(field_ids)
                        .map(|(nt, &fid)| nt.fields[fid].children[idx])
                        .collect();
                    (mname, apply_agreed_encoding(ntuples, &child_ids, mspec, depth + 1))
                })
                .collect();
            FieldSpec::Record { type_name, fields: new_fields }
        }
        FieldSpec::Vector(item) => {
            let child_ids: Vec<usize> = ntuples
                .iter()
                .zip(field_ids)
                .map(|(nt, &fid)| nt.fields[fid].children[0])
                .collect();
            let item = apply_agreed_encoding(ntuples, &child_ids, *item, depth + 1);
            let s = FieldSpec::vector(item);
            match agreed_ct.filter(|&ct| is_index_column_type(ct)) {
                Some(ct) => s.with_encoding(ColumnEncoding::Explicit(ct)),
                None => s,
            }
        }
        FieldSpec::RVec(item) => {
            let child_ids: Vec<usize> = ntuples
                .iter()
                .zip(field_ids)
                .map(|(nt, &fid)| nt.fields[fid].children[0])
                .collect();
            let item = apply_agreed_encoding(ntuples, &child_ids, *item, depth + 1);
            let s = FieldSpec::rvec(item);
            match agreed_ct.filter(|&ct| is_index_column_type(ct)) {
                Some(ct) => s.with_encoding(ColumnEncoding::Explicit(ct)),
                None => s,
            }
        }
        FieldSpec::Optional(item) => {
            let child_ids: Vec<usize> = ntuples
                .iter()
                .zip(field_ids)
                .map(|(nt, &fid)| nt.fields[fid].children[0])
                .collect();
            let item = apply_agreed_encoding(ntuples, &child_ids, *item, depth + 1);
            let s = FieldSpec::optional(item);
            match agreed_ct.filter(|&ct| is_index_column_type(ct)) {
                Some(ct) => s.with_encoding(ColumnEncoding::Explicit(ct)),
                None => s,
            }
        }
        leaf => match agreed_ct.filter(|&ct| leaf_column_type_compatible(&leaf, ct)) {
            Some(ct) => leaf.with_encoding(ColumnEncoding::Explicit(ct)),
            None => leaf,
        },
    }
}

fn reconstruct_rntuple_schema(nt: &RNTuple, full_path: &str) -> Result<RNTupleSchema> {
    let mut schema = RNTupleSchema::new().with_description(&nt.description);
    let mut seen: HashSet<&str> = HashSet::new();
    for top in nt.top_fields() {
        if !seen.insert(top.name.as_str()) {
            return Err(Error::Unsupported(format!(
                "RNTuple {full_path:?}: duplicate top-level field {:?} cannot be merged",
                top.name
            )));
        }
        let (spec, _) = reconstruct_field_spec(nt, top.id, full_path, 1)?;
        schema.add_field(&top.name, spec);
    }
    Ok(schema)
}

fn rntuple_field_trees_equal(a: &RNTuple, a_id: usize, b: &RNTuple, b_id: usize, depth: usize) -> bool {
    if depth > MAX_FIELD_DEPTH {
        return false;
    }
    let fa = &a.fields[a_id];
    let fb = &b.fields[b_id];
    if fa.name != fb.name
        || fa.structure != fb.structure
        || fa.type_name != fb.type_name
        || fa.repetitions != fb.repetitions
        || fa.children.len() != fb.children.len()
    {
        return false;
    }
    fa.children
        .iter()
        .zip(&fb.children)
        .all(|(&ca, &cb)| rntuple_field_trees_equal(a, ca, b, cb, depth + 1))
}

/// Compare two RNTuple schemas aligning top-level fields by name (independent of field order).
fn rntuple_schemas_equal_by_name(a: &RNTuple, b: &RNTuple) -> bool {
    let ta = a.top_fields();
    let tb = b.top_fields();
    if ta.len() != tb.len() {
        return false;
    }
    let mut b_by_name: HashMap<&str, usize> = HashMap::with_capacity(tb.len());
    for fb in &tb {
        if b_by_name.insert(fb.name.as_str(), fb.id).is_some() {
            return false;
        }
    }
    ta.iter().all(|fa| {
        b_by_name
            .get(fa.name.as_str())
            .is_some_and(|&fb_id| rntuple_field_trees_equal(a, fa.id, b, fb_id, 1))
    })
}

/// Merge a Format 1.0 `ROOT::RNTuple`. Returns `Ok(true)` when merged, `Ok(false)` when skipped
/// under [`UnsupportedObjectPolicy::Skip`].
#[allow(clippy::too_many_arguments)]
fn merge_rntuples<I: InputSet + ?Sized, W: Write + Seek>(
    inputs: &I,
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    sources: &[(usize, Key)],
    options: &MergeOptions,
    eff_rntuple: &RNTupleWriteOptions,
    fw: &mut FileWriter<W>,
) -> Result<bool> {
    let mut ntuples: Vec<RNTuple> = Vec::with_capacity(sources.len());
    for (fi, key) in sources {
        match inputs.with_file(*fi, |f| f.rntuple(key)) {
            Ok(nt) => ntuples.push(nt),
            Err(Error::Unsupported(_)) if options.unsupported_policy == UnsupportedObjectPolicy::Skip => {
                return Ok(false);
            }
            Err(e) => return Err(e),
        }
    }
    let base_schema = match reconstruct_rntuple_schema(&ntuples[0], full_path) {
        Ok(s) => s,
        Err(Error::Unsupported(_)) if options.unsupported_policy == UnsupportedObjectPolicy::Skip => {
            return Ok(false);
        }
        Err(e) => return Err(e),
    };
    for (idx, nt) in ntuples.iter().enumerate().skip(1) {
        // Validate reconstructibility first so unsupported fields (e.g. projected/variant/streamer)
        // honor UnsupportedObjectPolicy::Skip cleanly.
        match reconstruct_rntuple_schema(nt, full_path) {
            Ok(_) => {}
            Err(Error::Unsupported(_)) if options.unsupported_policy == UnsupportedObjectPolicy::Skip => {
                return Ok(false);
            }
            Err(e) => return Err(e),
        }
        if !rntuple_schemas_equal_by_name(&ntuples[0], nt) {
            return Err(Error::Unsupported(format!(
                "RNTuple {full_path:?}: schema mismatch in input file {idx}"
            )));
        }
    }

    // Map each input RNTuple's top-level field names to field IDs for name-aligned encoding checks.
    let top_id_maps: Vec<HashMap<&str, usize>> = ntuples
        .iter()
        .map(|nt| nt.top_fields().into_iter().map(|f| (f.name.as_str(), f.id)).collect())
        .collect();

    // Preserve agreed writable column encodings when all inputs use the same column types.
    let mut final_schema = RNTupleSchema::new().with_description(&base_schema.description);
    for (fname, fspec) in base_schema.fields {
        let top_ids: Vec<usize> = top_id_maps
            .iter()
            .map(|m| *m.get(fname.as_str()).expect("validated matching top-level field names"))
            .collect();
        let encoded_spec = apply_agreed_encoding(&ntuples, &top_ids, fspec, 1);
        final_schema.add_field(fname, encoded_spec);
    }

    let top_names: Vec<String> = final_schema.fields.iter().map(|(n, _)| n.clone()).collect();
    let top_refs: Vec<&str> = top_names.iter().map(String::as_str).collect();
    let mut stream = fw
        .create_rntuple(dir_path, key_name, final_schema, eff_rntuple.clone())
        .map_err(map_write_err)?;

    let chunk_entries = options.tree_batch_entries.max(1) as u64;
    let preserve_input_clusters = eff_rntuple.cluster_entries == 0;

    for ((fi, _), nt) in sources.iter().zip(&ntuples) {
        inputs.with_file(*fi, |file| {
            for cluster in &nt.clusters {
                if cluster.entries == 0 {
                    continue;
                }
                if top_names.is_empty() {
                    // Empty-schema RNTuple: advance cluster entries in O(clusters) with strict cluster bound
                    // (avoids infinite loop on huge cluster.entries and preserves entry counts on valid empty RNTuples).
                    stream.fill_empty(cluster.entries).map_err(map_write_err)?;
                } else {
                    let cluster_end = cluster.first_entry.checked_add(cluster.entries).ok_or_else(|| {
                        Error::format(
                            nt.anchor.seek_footer,
                            format!("RNTuple {full_path:?}: cluster entry range overflow"),
                        )
                    })?;
                    let mut cur = cluster.first_entry;
                    while cur < cluster_end {
                        let next = cur.saturating_add(chunk_entries).min(cluster_end);
                        let cols = file.read_fields(nt, &top_refs, cur, next)?;
                        stream.fill_batch(&cols).map_err(map_write_err)?;
                        cur = next;
                    }
                }
                if preserve_input_clusters {
                    stream.commit_cluster().map_err(map_write_err)?;
                }
            }
            Ok(())
        })?;
    }

    stream.finish().map_err(map_write_err)?;
    Ok(true)
}
