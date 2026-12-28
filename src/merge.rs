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
use crate::cursor::{Cursor, BYTE_COUNT_MASK, CLASS_MASK, MAP_OFFSET, NEW_CLASS_TAG};
use crate::efficiency::Efficiency as ReadEfficiency;
use crate::error::{Error, Result};
use crate::file::{latest_cycles, parse_key, Key, RootFile};
use crate::graph::Graph as ReadGraph;
use crate::histogram::{AnyHistogram, Axis as ReadAxis, Histogram1D, Histogram2D, Histogram3D};
use crate::objects::{classify, ObjectKind};
use crate::profile::{
    Profile as ReadProfile, Profile2D as ReadProfile2D, Profile3D as ReadProfile3D, ProfileBins,
};
use crate::rntuple::{
    read_blobs, xxh3, ColumnEncoding, ColumnType, Field as RNTupleField, FieldSpec, RNTuple,
    RNTupleSchema, RNTupleWriteOptions, SealedColumn, SealedPage, Structure, MAX_FIELD_DEPTH,
};
use crate::source::{ByteSource, LocalFile};
use crate::tree::{Branch, Tree as ReadTree};
use crate::write::{
    BranchKind, BranchSpec, Column, Compression, Efficiency as WriteEfficiency, FileWriter,
    Graph as WriteGraph, GraphClass, Histogram as WriteHistogram, HistogramClass,
    Named as WriteNamed, ObjString as WriteObjString, Options as WriteOptions,
    Parameter as WriteParameter, ParameterValue as WriteParameterValue, Profile as WriteProfile,
    WriteError, DEFAULT_BASKET_SIZE, MAX_OBJECT_SIZE,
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
    fn with_file<R>(
        &self,
        idx: usize,
        f: impl FnOnce(&RootFile<Self::Source>) -> Result<R>,
    ) -> Result<R>;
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
        LazyLocalFiles {
            paths,
            cache: RefCell::new(LocalFileCache::default()),
        }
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

    fn with_file<R>(
        &self,
        idx: usize,
        f: impl FnOnce(&RootFile<LocalFile>) -> Result<R>,
    ) -> Result<R> {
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
    let _ = options
        .rntuple
        .compression
        .setting()
        .map_err(map_write_err)?;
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
        return Err(Error::Unsupported(
            "merge requires at least one input ROOT file".into(),
        ));
    }
    validate_merge_options(options)?;
    #[cfg(feature = "remote")]
    {
        if inputs.iter().any(|p| {
            p.as_ref()
                .to_str()
                .is_some_and(crate::source::is_remote_url)
        }) {
            let locs: Vec<String> = inputs
                .iter()
                .map(|p| p.as_ref().to_string_lossy().into_owned())
                .collect();
            return merge_files_with_remote(
                &locs,
                output,
                options,
                &crate::remote::RemoteOptions::default(),
            );
        }
    }
    let out_path = output.as_ref();
    let file_name = out_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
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
            let (mut writer, report) =
                merge_input_set(&lazy, BufWriter::new(file), &file_name, options)?;
            writer.flush().map_err(|e| {
                std::io::Error::new(e.kind(), format!("{}: {e}", out_path.display()))
            })?;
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
        return Err(Error::Unsupported(
            "merge requires at least one input ROOT file".into(),
        ));
    }
    validate_merge_options(options)?;
    let out_path = output.as_ref();
    let file_name = out_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let local_paths: Vec<PathBuf> = inputs
        .iter()
        .filter_map(|s| local_input_path(s.as_ref()))
        .collect();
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
            let (mut writer, report) =
                merge_input_set(opened.as_slice(), BufWriter::new(file), &file_name, options)?;
            writer.flush().map_err(|e| {
                std::io::Error::new(e.kind(), format!("{}: {e}", out_path.display()))
            })?;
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
        return Err(Error::Unsupported(
            "merge requires at least one input ROOT file".into(),
        ));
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
    let mut report = MergeReport {
        files_merged: inputs.len(),
        objects_skipped,
        ..MergeReport::default()
    };

    schema_agnostic_tree::merge_input_streamer_infos(inputs, &mut fw)?;

    execute_dir_plan(
        inputs,
        &plan,
        "",
        &mut fw,
        options,
        eff_write.compression,
        &eff_rntuple,
        &mut report,
    )?;

    let out_writer = fw.finish().map_err(map_write_err)?;
    Ok((out_writer, report))
}

fn map_write_err(e: WriteError) -> Error {
    match e {
        WriteError::Io(io) => Error::Io(io),
        WriteError::Invalid(msg) => {
            Error::Unsupported(format!("cannot write merged output: {msg}"))
        }
        WriteError::TooLarge { bytes, limit } => Error::Unsupported(format!(
            "merged output reached {bytes} bytes, exceeding limit {limit}"
        )),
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
        DirPlan {
            name,
            entries: Vec::new(),
            index: HashMap::new(),
        }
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
                        .ok_or_else(|| {
                            Error::Unsupported(format!(
                                "directory count exceeds merge limit ({MAX_DIRECTORIES})"
                            ))
                        })?;
                    let idx = plan.entries.len();
                    plan.index.insert(key.name.clone(), idx);
                    plan.entries
                        .push(DirEntryPlan::Dir(DirPlan::new(key.name.clone())));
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
        && !options
            .include_trees
            .iter()
            .any(|p| tree_matches_pattern(full_path, key_name, p))
    {
        return false;
    }
    if options
        .exclude_trees
        .iter()
        .any(|p| tree_matches_pattern(full_path, key_name, p))
    {
        return false;
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn execute_dir_plan<I: InputSet + ?Sized, W: Write + Seek>(
    inputs: &I,
    plan: &DirPlan,
    dir_path: &str,
    fw: &mut FileWriter<W>,
    options: &MergeOptions,
    eff_compression: Compression,
    eff_rntuple: &RNTupleWriteOptions,
    report: &mut MergeReport,
) -> Result<()> {
    for entry in &plan.entries {
        match entry {
            DirEntryPlan::Dir(sub) => {
                let sub_path = join_path(dir_path, &sub.name);
                fw.mkdir(&sub_path).map_err(map_write_err)?;
                report.directories_created += 1;
                execute_dir_plan(
                    inputs,
                    sub,
                    &sub_path,
                    fw,
                    options,
                    eff_compression,
                    eff_rntuple,
                    report,
                )?;
            }
            DirEntryPlan::Obj(obj) => {
                let full_path = join_path(dir_path, &obj.name);
                match obj.kind {
                    ObjectKind::Histogram { dimension } => {
                        merge_histograms(
                            inputs,
                            dir_path,
                            &full_path,
                            &obj.name,
                            dimension,
                            &obj.sources,
                            fw,
                        )?;
                        report.objects_merged += 1;
                    }
                    ObjectKind::Profile { dimension } => {
                        merge_profiles(
                            inputs,
                            dir_path,
                            &full_path,
                            &obj.name,
                            dimension,
                            &obj.sources,
                            fw,
                        )?;
                        report.objects_merged += 1;
                    }
                    ObjectKind::Efficiency => {
                        merge_efficiencies(
                            inputs,
                            dir_path,
                            &full_path,
                            &obj.name,
                            &obj.sources,
                            fw,
                        )?;
                        report.objects_merged += 1;
                    }
                    ObjectKind::Graph => {
                        merge_graphs(inputs, dir_path, &full_path, &obj.name, &obj.sources, fw)?;
                        report.objects_merged += 1;
                    }
                    ObjectKind::Parameter => {
                        merge_parameters(
                            inputs,
                            dir_path,
                            &full_path,
                            &obj.name,
                            &obj.sources,
                            fw,
                        )?;
                        report.objects_merged += 1;
                    }
                    ObjectKind::ObjString => {
                        merge_obj_strings(
                            inputs,
                            dir_path,
                            &full_path,
                            &obj.name,
                            &obj.sources,
                            options,
                            fw,
                        )?;
                        report.objects_merged += 1;
                    }
                    ObjectKind::Named => {
                        merge_nameds(
                            inputs,
                            dir_path,
                            &full_path,
                            &obj.name,
                            &obj.sources,
                            options,
                            fw,
                        )?;
                        report.objects_merged += 1;
                    }
                    ObjectKind::Tree => {
                        if !should_merge_tree(&full_path, &obj.name, options) {
                            continue;
                        }
                        match merge_trees(
                            inputs,
                            dir_path,
                            &full_path,
                            &obj.name,
                            &obj.sources,
                            options,
                            eff_compression,
                            fw,
                        )? {
                            TreeMergeResult::FastCopied => {
                                report.trees_merged += 1;
                                report.trees_fast_copied += 1;
                            }
                            TreeMergeResult::Reencoded => {
                                report.trees_merged += 1;
                                report.trees_reencoded += 1;
                            }
                            TreeMergeResult::Skipped => {
                                report
                                    .objects_skipped
                                    .push((full_path, obj.first_class.clone()));
                            }
                        }
                    }
                    ObjectKind::RNTuple => {
                        if merge_rntuples(
                            inputs,
                            dir_path,
                            &full_path,
                            &obj.name,
                            &obj.sources,
                            options,
                            eff_rntuple,
                            fw,
                        )? {
                            report.rntuples_merged += 1;
                        } else {
                            report
                                .objects_skipped
                                .push((full_path, obj.first_class.clone()));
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
    if a.edges.len() != b.edges.len() || !a.edges.iter().zip(&b.edges).all(|(&x, &y)| f64_eq(x, y))
    {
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

fn check_axis_compat(
    path: &str,
    axis_name: &str,
    expected: &ReadAxis,
    got: &ReadAxis,
) -> Result<()> {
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
                        Error::Unsupported(format!(
                            "path {full_path:?}: unsupported histogram class {}",
                            h.class_name
                        ))
                    })?;
                let mut tmpl = WriteHistogram::from(h);
                tmpl.class = class;
                (
                    h.class_name.clone(),
                    vec![h.x_axis.clone()],
                    tmpl,
                    h.contents.len(),
                    4usize,
                )
            }
            AnyHistogram::Two(h) => {
                let class = HistogramClass::from_name(&h.class_name)
                    .filter(|c| c.dimension() == 2)
                    .ok_or_else(|| {
                        Error::Unsupported(format!(
                            "path {full_path:?}: unsupported histogram class {}",
                            h.class_name
                        ))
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
                        Error::Unsupported(format!(
                            "path {full_path:?}: unsupported histogram class {}",
                            h.class_name
                        ))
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
        self.template.sumw2 = if self.has_sumw2 {
            self.sumw2
        } else {
            Vec::new()
        };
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
        vec![
            h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy,
        ]
    }
}

fn h3_stats(h: &Histogram3D) -> Vec<f64> {
    if h.tsumw == 0.0 && h.tsumw2 == 0.0 && h.entries > 0.0 {
        let mut wh = WriteHistogram::from(h);
        wh.stats = None;
        wh.statistics().1
    } else {
        vec![
            h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy, h.tsumwz,
            h.tsumwz2, h.tsumwxz, h.tsumwyz,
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
        if b.sum_wy.len() != self.cells
            || b.sum_wy2.len() != self.cells
            || b.bin_entries.len() != self.cells
        {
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
            let src = if b.bin_sumw2.is_empty() {
                &b.bin_entries
            } else {
                &b.bin_sumw2
            };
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
        vec![
            h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy, p.tsumwz,
            p.tsumwz2,
        ]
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
            h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy, h.tsumwz,
            h.tsumwz2, h.tsumwxz, h.tsumwyz, p.tsumwt, p.tsumwt2,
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
            out.bin_sumw2 = if mb.has_bin_sumw2 {
                mb.bin_sumw2
            } else {
                Vec::new()
            };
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
            out.bin_sumw2 = if mb.has_bin_sumw2 {
                mb.bin_sumw2
            } else {
                Vec::new()
            };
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
            out.bin_sumw2 = if mb.has_bin_sumw2 {
                mb.bin_sumw2
            } else {
                Vec::new()
            };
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
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(&(a1, b1), &(a2, b2))| f64_eq(a1, a2) && f64_eq(b1, b2))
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
            .ok_or_else(|| {
                Error::Unsupported(format!(
                    "path {full_path:?}: merged graph point count overflows"
                ))
            })?;
        let est_bytes = (total_pts as u64)
            .checked_mul(8 * arrays_per_pt)
            .and_then(|b| b.checked_add(1024))
            .ok_or_else(|| {
                Error::Unsupported(format!("path {full_path:?}: merged graph size overflows"))
            })?;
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
        GraphClass::TGraphErrors => {
            WriteGraph::with_errors(key_name, &first_title, x, y, ex_low, ey_low)
        }
        GraphClass::TGraphAsymmErrors => WriteGraph::with_asymmetric_errors(
            key_name,
            &first_title,
            x,
            y,
            ex_low,
            ex_high,
            ey_low,
            ey_high,
        ),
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
        (WriteParameterValue::F32(x), WriteParameterValue::F32(y)) => {
            x == y || (x.is_nan() && y.is_nan())
        }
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
                if b > a {
                    b
                } else {
                    a
                }
            } else if min {
                if b < a {
                    b
                } else {
                    a
                }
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
                if b > a {
                    b
                } else {
                    a
                }
            } else if min {
                if b < a {
                    b
                } else {
                    a
                }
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
                if b > a {
                    b
                } else {
                    a
                }
            } else if min {
                if b < a {
                    b
                } else {
                    a
                }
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
                if b > a {
                    b
                } else {
                    a
                }
            } else if min {
                if b < a {
                    b
                } else {
                    a
                }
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
    fw.add_obj_string(dir_path, key_name, &out)
        .map_err(map_write_err)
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
    fw.add_named_as(dir_path, key_name, &out)
        .map_err(map_write_err)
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
    let setting = if branch_compress >= 0 {
        branch_compress
    } else {
        file_compress as i32
    };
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
        "unsigned long" | "unsigned long int" | "unsigned long long" | "ULong_t" | "ULong64_t"
        | "uint64_t" => Kind::U64,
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
        BranchKind::CountedArray {
            kind,
            counter: counter.clone(),
        }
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
        return Err(Error::Unsupported(format!(
            "tree {full_path:?}: tree has no branches"
        )));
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

fn verify_compressed_blocks(
    payload: &[u8],
    expected_obj_len: usize,
    required_codec: Option<CodecFamily>,
) -> bool {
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
fn read_spans_zero_gap<S: ByteSource>(
    file: &RootFile<S>,
    spans: &[(u64, u64)],
) -> Result<Vec<SpanSlice>> {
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
            Ok(SpanSlice {
                buf: Arc::clone(&raws[at]),
                range: from..end,
            })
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
            Error::format(
                0,
                format!("tree {key_name:?} has negative entries {}", tree.entries),
            )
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
                    Error::Unsupported(format!(
                        "tree {key_name:?}: merged entry count overflows u64"
                    ))
                })?;
                pending.push((
                    file_idx,
                    b_idx,
                    bi,
                    seek as u64,
                    nbytes as usize,
                    global_first,
                    expected_nev,
                ));
            }
        }
        global_offset = global_offset.checked_add(tree_entries).ok_or_else(|| {
            Error::Unsupported(format!(
                "tree {key_name:?}: merged entry count overflows u64"
            ))
        })?;
    }

    // 2. Deterministic zero-gap header preflight per file in bounded chunks (does not load full basket payloads).
    let dst_key_lens: Vec<usize> = specs
        .iter()
        .map(|s| dst_basket_key_len(&s.name, key_name))
        .collect();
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
                    let (
                        Ok(tb_ver),
                        Ok(buf_size),
                        Ok(nev_buf_size),
                        Ok(nev_buf),
                        Ok(src_last),
                        Ok(flag),
                    ) = (c.u16(), c.i32(), c.i32(), c.i32(), c.i32(), c.u8())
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
                    let Some(src_data_len) = usize::try_from(src_last)
                        .ok()
                        .and_then(|l| l.checked_sub(src_kl))
                    else {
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
                                    let full_payload =
                                        file.read(seek + src_kl as u64, payload_len)?;
                                    if !verify_compressed_blocks(
                                        &full_payload,
                                        obj_len,
                                        required_codec,
                                    ) {
                                        return Ok(false);
                                    }
                                } else {
                                    return Ok(false);
                                }
                            }
                        }
                        _ => return Ok(false),
                    }

                    let buffer_size = if buf_size > 0 {
                        buf_size as usize
                    } else {
                        DEFAULT_BASKET_SIZE
                    };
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
                    let _ = (
                        c.i32()?,
                        c.i32()?,
                        c.i32()?,
                        c.i64()?,
                        c.i64()?,
                        c.i64()?,
                        c.i64()?,
                    );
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
                        if let RawObjAny::Object {
                            class: lcls,
                            end: lend,
                        } = scan_object_any(c, classes)?
                        {
                            if want
                                && matches!(
                                    lcls.as_str(),
                                    "TLeafB" | "TLeafS" | "TLeafI" | "TLeafL" | "TLeafG"
                                )
                            {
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
#[allow(clippy::too_many_arguments)]
fn merge_trees<I: InputSet + ?Sized, W: Write + Seek>(
    inputs: &I,
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    sources: &[(usize, Key)],
    options: &MergeOptions,
    eff_compression: Compression,
    fw: &mut FileWriter<W>,
) -> Result<TreeMergeResult> {
    let mut trees = Vec::with_capacity(sources.len());
    for (fi, _) in sources {
        match inputs.with_file(*fi, |f| f.tree_at(full_path)) {
            Ok(t) => trees.push(t),
            Err(Error::Unsupported(_))
                if options.unsupported_policy == UnsupportedObjectPolicy::Skip =>
            {
                return Ok(TreeMergeResult::Skipped);
            }
            Err(e) => return Err(e),
        }
    }

    if options.fast_tree_copy
        && schema_agnostic_tree::try_schema_agnostic_tree_merge(
            inputs,
            dir_path,
            full_path,
            key_name,
            sources,
            &trees,
            options,
            eff_compression,
            fw,
        )?
        .is_some()
    {
        return Ok(TreeMergeResult::FastCopied);
    }

    // Validate first tree's branch specs (skippable under UnsupportedObjectPolicy::Skip).
    let specs = match tree_to_specs(full_path, &trees[0]) {
        Ok(s) => s,
        Err(Error::Unsupported(_))
            if options.unsupported_policy == UnsupportedObjectPolicy::Skip =>
        {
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
            Err(Error::Unsupported(_))
                if options.unsupported_policy == UnsupportedObjectPolicy::Skip =>
            {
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
            Error::format(
                0,
                format!("tree {full_path:?} has negative entry count {}", t.entries),
            )
        })?;
        total_entries = total_entries
            .checked_add(e)
            .filter(|&sum| sum <= i64::MAX as u64)
            .ok_or_else(|| {
                Error::Unsupported(format!(
                    "tree {full_path:?}: merged entry count overflows i64"
                ))
            })?;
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
                        let parsed =
                            extract_counter_maxima_from_tree_record(file, key, &used_counters)?;
                        for &cname in &used_counters {
                            let Some(&(b_idx, kind)) = counter_branch_indices.get(cname) else {
                                continue;
                            };
                            let m = if let Some(&v) = parsed.get(cname) {
                                v
                            } else {
                                scan_counter_branch_max(
                                    file,
                                    tree,
                                    &tree.branches[bmap[b_idx]],
                                    kind,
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
                            Error::format(
                                bk.seek,
                                "raw basket shorter than its key header during fast copy",
                            )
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

    let batch_size = i64::try_from(options.tree_batch_entries)
        .unwrap_or(i64::MAX)
        .max(1);
    for (((fi, _), tree), bmap) in sources.iter().zip(&trees).zip(&branch_maps) {
        if tree.entries == 0 {
            continue;
        }
        let numeric_branches: Vec<&Branch> = numeric_spec_indices
            .iter()
            .map(|&si| &tree.branches[bmap[si]])
            .collect();
        inputs.with_file(*fi, |file| {
            if !numeric_branches.is_empty() {
                let mut batches = file.iter_branches(tree, &numeric_branches, batch_size)?;
                while let Some(res) = batches.next_with_range() {
                    let (range, batch_vals) = res?;
                    let (start, stop) = (range.start, range.end);
                    let mut col_slots: Vec<Option<Column>> = vec![None; specs.len()];
                    for (&si, vals) in numeric_spec_indices.iter().zip(batch_vals) {
                        let branch = &tree.branches[bmap[si]];
                        col_slots[si] = Some(values_to_branch_column(branch, &specs[si], vals)?);
                    }
                    for &si in &string_spec_indices {
                        let branch = &tree.branches[bmap[si]];
                        let col = match &specs[si].kind {
                            BranchKind::StdString => {
                                Column::StdString(file.read_strings(branch, start, stop)?)
                            }
                            BranchKind::TString => {
                                Column::TString(file.read_strings(branch, start, stop)?)
                            }
                            BranchKind::VectorString => {
                                Column::VectorString(file.read_string_vectors(branch, start, stop)?)
                            }
                            _ => unreachable!("string_spec_indices only holds string kinds"),
                        };
                        col_slots[si] = Some(col);
                    }
                    let cols: Vec<Column> = col_slots
                        .into_iter()
                        .map(|c| c.expect("every column populated"))
                        .collect();
                    tw.fill_batch(&cols).map_err(map_write_err)?;
                }
            } else {
                for range in tree.cluster_ranges(batch_size) {
                    let (start, stop) = (range.start, range.end);
                    let mut col_slots: Vec<Option<Column>> = vec![None; specs.len()];
                    for &si in &string_spec_indices {
                        let branch = &tree.branches[bmap[si]];
                        let col = match &specs[si].kind {
                            BranchKind::StdString => {
                                Column::StdString(file.read_strings(branch, start, stop)?)
                            }
                            BranchKind::TString => {
                                Column::TString(file.read_strings(branch, start, stop)?)
                            }
                            BranchKind::VectorString => {
                                Column::VectorString(file.read_string_vectors(branch, start, stop)?)
                            }
                            _ => unreachable!("string_spec_indices only holds string kinds"),
                        };
                        col_slots[si] = Some(col);
                    }
                    let cols: Vec<Column> = col_slots
                        .into_iter()
                        .map(|c| c.expect("every column populated"))
                        .collect();
                    tw.fill_batch(&cols).map_err(map_write_err)?;
                }
            }
            Ok(())
        })?;
    }
    tw.finish().map_err(map_write_err)?;
    Ok(TreeMergeResult::Reencoded)
}

fn scan_counter_branch_max<S: ByteSource>(
    file: &RootFile<S>,
    tree: &ReadTree,
    branch: &Branch,
    kind: Kind,
    batch_entries: usize,
) -> Result<i32> {
    let step = i64::try_from(batch_entries).unwrap_or(i64::MAX).max(1);
    let mut max_val = 0i32;
    let batches = file.iter_branches(tree, &[branch], step)?;
    for res in batches {
        let mut batch_vals = res?;
        let vals = batch_vals.pop().expect("single branch batch");
        let update_signed = |v: i64, max_val: &mut i32| -> Result<()> {
            if v < 0 {
                return Err(Error::format(
                    0,
                    format!("counter branch {:?} has negative count {v}", branch.name),
                ));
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
        BranchKind::FixedArray { kind, len } => Ok(Column::FixedArray {
            kind: *kind,
            len: *len,
            values: vals.bytes,
        }),
        BranchKind::CountedArray { kind, counter } => {
            let counts = vals.counts.ok_or_else(|| {
                Error::format(
                    0,
                    format!("counted branch {:?} read without entry counts", branch.name),
                )
            })?;
            Ok(Column::Counted {
                counter: counter.clone(),
                kind: *kind,
                counts,
                values: vals.bytes,
            })
        }
        BranchKind::Vector(kind) => {
            let counts = vals.counts.ok_or_else(|| {
                Error::format(
                    0,
                    format!("vector branch {:?} read without entry counts", branch.name),
                )
            })?;
            Ok(Column::Vector {
                kind: *kind,
                counts,
                values: vals.bytes,
            })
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
        ColumnType::Index32
            | ColumnType::Index64
            | ColumnType::SplitIndex32
            | ColumnType::SplitIndex64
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
        ntuples[1..]
            .iter()
            .zip(&field_ids[1..])
            .all(|(nt, &fid)| primary_column_type(nt, &nt.fields[fid]) == Some(ct))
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
                    (
                        mname,
                        apply_agreed_encoding(ntuples, &child_ids, mspec, depth + 1),
                    )
                })
                .collect();
            FieldSpec::Record {
                type_name,
                fields: new_fields,
            }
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

fn rntuple_field_trees_equal(
    a: &RNTuple,
    a_id: usize,
    b: &RNTuple,
    b_id: usize,
    depth: usize,
) -> bool {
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

/// Compute the physical `ColumnType` list emitted by `RNTupleWriter`'s `CompiledSchema` DFS.
fn expected_rntuple_columns(schema: &RNTupleSchema) -> Option<Vec<ColumnType>> {
    fn visit(mut spec: &FieldSpec, depth: usize, out: &mut Vec<ColumnType>) -> Option<()> {
        if depth > MAX_FIELD_DEPTH {
            return None;
        }
        let mut encoding: Option<ColumnEncoding> = None;
        loop {
            match spec {
                FieldSpec::Encoded {
                    spec: inner,
                    encoding: enc,
                } => {
                    if encoding.is_some() {
                        return None;
                    }
                    encoding = Some(*enc);
                    spec = inner.as_ref();
                }
                FieldSpec::Annotated { spec: inner, .. } => {
                    spec = inner.as_ref();
                }
                _ => break,
            }
        }
        let enc = encoding.unwrap_or(ColumnEncoding::Default);
        let resolve_leaf = |def: ColumnType, plain: ColumnType| match enc {
            ColumnEncoding::Default => def,
            ColumnEncoding::Plain => plain,
            ColumnEncoding::Explicit(ct) => ct,
        };
        let resolve_idx = || match enc {
            ColumnEncoding::Default => ColumnType::SplitIndex64,
            ColumnEncoding::Plain => ColumnType::Index64,
            ColumnEncoding::Explicit(ct) => ct,
        };
        match spec {
            FieldSpec::Bool => out.push(resolve_leaf(ColumnType::Bit, ColumnType::Bit)),
            FieldSpec::Char => out.push(resolve_leaf(ColumnType::Char, ColumnType::Char)),
            FieldSpec::Byte => out.push(resolve_leaf(ColumnType::Byte, ColumnType::Byte)),
            FieldSpec::I8 => out.push(resolve_leaf(ColumnType::Int8, ColumnType::Int8)),
            FieldSpec::U8 => out.push(resolve_leaf(ColumnType::UInt8, ColumnType::UInt8)),
            FieldSpec::I16 => out.push(resolve_leaf(ColumnType::SplitInt16, ColumnType::Int16)),
            FieldSpec::U16 => out.push(resolve_leaf(ColumnType::SplitUInt16, ColumnType::UInt16)),
            FieldSpec::I32 => out.push(resolve_leaf(ColumnType::SplitInt32, ColumnType::Int32)),
            FieldSpec::U32 => out.push(resolve_leaf(ColumnType::SplitUInt32, ColumnType::UInt32)),
            FieldSpec::I64 => out.push(resolve_leaf(ColumnType::SplitInt64, ColumnType::Int64)),
            FieldSpec::U64 => out.push(resolve_leaf(ColumnType::SplitUInt64, ColumnType::UInt64)),
            FieldSpec::F32 => out.push(resolve_leaf(ColumnType::SplitReal32, ColumnType::Real32)),
            FieldSpec::F64 => out.push(resolve_leaf(ColumnType::SplitReal64, ColumnType::Real64)),
            FieldSpec::String => {
                out.push(resolve_idx());
                out.push(ColumnType::Char);
            }
            FieldSpec::Vector(item) | FieldSpec::RVec(item) | FieldSpec::Optional(item) => {
                out.push(resolve_idx());
                visit(item, depth + 1, out)?;
            }
            FieldSpec::Array { item, .. } => {
                visit(item, depth + 1, out)?;
            }
            FieldSpec::Record { fields, .. } => {
                for (_, mspec) in fields {
                    visit(mspec, depth + 1, out)?;
                }
            }
            FieldSpec::Encoded { .. } | FieldSpec::Annotated { .. } => unreachable!(),
        }
        Some(())
    }
    let mut out = Vec::new();
    for (_, spec) in &schema.fields {
        visit(spec, 1, &mut out)?;
    }
    Some(out)
}

/// Map output physical column indices to input `RNTuple` column IDs when top-level field order,
/// physical column types/bits, and single-representation invariants match verbatim.
fn input_rntuple_sealed_column_map(
    nt: &RNTuple,
    top_names: &[String],
    expected_cols: &[ColumnType],
) -> Option<Vec<usize>> {
    let top = nt.top_fields();
    if top.len() != top_names.len() || !top.iter().zip(top_names).all(|(f, name)| f.name == *name) {
        return None;
    }

    fn check_col(
        nt: &RNTuple,
        cid: usize,
        expected_index: u16,
        expected_ct: ColumnType,
    ) -> Option<usize> {
        let col = nt.columns.get(cid)?;
        let expected_bits = expected_ct.fixed_bits()?;
        if col.representation != 0
            || col.index != expected_index
            || col.column_type != expected_ct
            || col.bits != expected_bits
            || col.first_element != 0
            || col.suppressed_until_first
            || col.value_range.is_some()
        {
            return None;
        }
        Some(col.id)
    }

    fn walk(
        nt: &RNTuple,
        fid: usize,
        expected_cols: &[ColumnType],
        depth: usize,
        out: &mut Vec<usize>,
    ) -> Option<()> {
        if depth > MAX_FIELD_DEPTH {
            return None;
        }
        let f = nt.fields.get(fid)?;
        if f.projected_from.is_some() {
            return None;
        }
        match f.structure {
            Structure::Plain if f.repetitions > 0 => {
                if !f.columns.is_empty() || f.children.len() != 1 {
                    return None;
                }
                walk(nt, f.children[0], expected_cols, depth + 1, out)?;
            }
            Structure::Plain if f.type_name == "std::string" => {
                if !f.children.is_empty() || f.columns.len() != 2 {
                    return None;
                }
                let c0 = check_col(nt, f.columns[0], 0, *expected_cols.get(out.len())?)?;
                out.push(c0);
                let c1 = check_col(nt, f.columns[1], 1, *expected_cols.get(out.len())?)?;
                out.push(c1);
            }
            Structure::Plain => {
                if !f.children.is_empty() || f.columns.len() != 1 {
                    return None;
                }
                let c0 = check_col(nt, f.columns[0], 0, *expected_cols.get(out.len())?)?;
                out.push(c0);
            }
            Structure::Collection => {
                if f.children.len() != 1 || f.columns.len() != 1 {
                    return None;
                }
                let c0 = check_col(nt, f.columns[0], 0, *expected_cols.get(out.len())?)?;
                out.push(c0);
                walk(nt, f.children[0], expected_cols, depth + 1, out)?;
            }
            Structure::Record => {
                if !f.columns.is_empty() {
                    return None;
                }
                for &cid in &f.children {
                    walk(nt, cid, expected_cols, depth + 1, out)?;
                }
            }
            _ => return None,
        }
        Some(())
    }

    let mut out = Vec::with_capacity(expected_cols.len());
    for f in top {
        walk(nt, f.id, expected_cols, 1, &mut out)?;
    }
    if out.len() != expected_cols.len() || nt.columns.len() != expected_cols.len() {
        return None;
    }
    Some(out)
}

fn rntuple_packed_page_len(elements: u32, bits: u16) -> Option<usize> {
    let bytes = (elements as u64).checked_mul(bits as u64)?.checked_add(7)? / 8;
    usize::try_from(bytes).ok()
}

struct SealedRNTuplePlan {
    col_maps: Vec<Vec<usize>>,
    required_codec: Option<CodecFamily>,
    empty_col_compression: Option<u32>,
}

/// Preflight whether all input RNTuples can be merged by copying raw sealed pages directly via
/// `RNTupleWriter::append_sealed_cluster` without decompressing or re-encoding.
fn preflight_rntuple_sealed_copy(
    ntuples: &[RNTuple],
    top_names: &[String],
    final_schema: &RNTupleSchema,
    options: &MergeOptions,
    eff_rntuple: &RNTupleWriteOptions,
) -> Result<Option<SealedRNTuplePlan>> {
    if eff_rntuple.cluster_entries != 0 || top_names.is_empty() {
        return Ok(None);
    }
    let Some(expected_cols) = expected_rntuple_columns(final_schema) else {
        return Ok(None);
    };
    let (required_codec, empty_col_compression) = match options.target_compression {
        TargetCompression::Inherit => (None, None),
        TargetCompression::Fixed(_) => {
            let setting = eff_rntuple.compression.setting().map_err(map_write_err)?;
            let fam = codec_family(setting);
            if matches!(fam, CodecFamily::Lzma | CodecFamily::Other(_)) {
                return Ok(None);
            }
            let eff = eff_rntuple
                .compression
                .effective_setting()
                .map_err(map_write_err)? as u32;
            (Some(fam), Some(eff))
        }
    };

    let mut col_maps = Vec::with_capacity(ntuples.len());
    for nt in ntuples {
        let Some(col_map) = input_rntuple_sealed_column_map(nt, top_names, &expected_cols) else {
            return Ok(None);
        };
        for cluster in &nt.clusters {
            if cluster.entries == 0 {
                continue;
            }
            if cluster.entries >= (1u64 << 56) || cluster.columns.len() != nt.columns.len() {
                return Ok(None);
            }
            for &in_cid in &col_map {
                let col = &nt.columns[in_cid];
                let range = &cluster.columns[in_cid];
                if range.suppressed || range.zeros != 0 || range.unknown_zeros {
                    return Ok(None);
                }
                let col_fam = codec_family(range.compression as i32);
                if let Some(req_fam) = required_codec {
                    if !range.pages.is_empty() && col_fam != req_fam {
                        return Ok(None);
                    }
                } else if range.compression != 0 && matches!(col_fam, CodecFamily::Other(_)) {
                    return Ok(None);
                }
                for page in &range.pages {
                    if page.elements == 0 || page.elements > i32::MAX as u32 {
                        return Ok(None);
                    }
                    let Some(uncomp_len) = rntuple_packed_page_len(page.elements, col.bits) else {
                        return Ok(None);
                    };
                    let Ok(body_len) = usize::try_from(page.locator.size) else {
                        return Ok(None);
                    };
                    if body_len > uncomp_len {
                        return Ok(None);
                    }
                    if range.compression == 0 && body_len != uncomp_len {
                        return Ok(None);
                    }
                    let csum_bytes = if page.checksum { 8usize } else { 0usize };
                    let Some(raw_len) = body_len.checked_add(csum_bytes) else {
                        return Ok(None);
                    };
                    let Some(obj_len) = uncomp_len.checked_add(csum_bytes) else {
                        return Ok(None);
                    };
                    if raw_len > MAX_OBJECT_SIZE || obj_len > MAX_OBJECT_SIZE {
                        return Ok(None);
                    }
                }
            }
        }
        col_maps.push(col_map);
    }

    Ok(Some(SealedRNTuplePlan {
        col_maps,
        required_codec,
        empty_col_compression,
    }))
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
            Err(Error::Unsupported(_))
                if options.unsupported_policy == UnsupportedObjectPolicy::Skip =>
            {
                return Ok(false);
            }
            Err(e) => return Err(e),
        }
    }
    let base_schema = match reconstruct_rntuple_schema(&ntuples[0], full_path) {
        Ok(s) => s,
        Err(Error::Unsupported(_))
            if options.unsupported_policy == UnsupportedObjectPolicy::Skip =>
        {
            return Ok(false);
        }
        Err(e) => return Err(e),
    };
    for (idx, nt) in ntuples.iter().enumerate().skip(1) {
        // Validate reconstructibility first so unsupported fields (e.g. projected/variant/streamer)
        // honor UnsupportedObjectPolicy::Skip cleanly.
        match reconstruct_rntuple_schema(nt, full_path) {
            Ok(_) => {}
            Err(Error::Unsupported(_))
                if options.unsupported_policy == UnsupportedObjectPolicy::Skip =>
            {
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
        .map(|nt| {
            nt.top_fields()
                .into_iter()
                .map(|f| (f.name.as_str(), f.id))
                .collect()
        })
        .collect();

    // Preserve agreed writable column encodings when all inputs use the same column types.
    let mut final_schema = RNTupleSchema::new().with_description(&base_schema.description);
    for (fname, fspec) in base_schema.fields {
        let top_ids: Vec<usize> = top_id_maps
            .iter()
            .map(|m| {
                *m.get(fname.as_str())
                    .expect("validated matching top-level field names")
            })
            .collect();
        let encoded_spec = apply_agreed_encoding(&ntuples, &top_ids, fspec, 1);
        final_schema.add_field(fname, encoded_spec);
    }

    let top_names: Vec<String> = final_schema.fields.iter().map(|(n, _)| n.clone()).collect();
    let sealed_plan =
        preflight_rntuple_sealed_copy(&ntuples, &top_names, &final_schema, options, eff_rntuple)?;

    let top_refs: Vec<&str> = top_names.iter().map(String::as_str).collect();
    let mut stream = fw
        .create_rntuple(dir_path, key_name, final_schema, eff_rntuple.clone())
        .map_err(map_write_err)?;

    if let Some(plan) = sealed_plan {
        for (((fi, _), nt), col_map) in sources.iter().zip(&ntuples).zip(&plan.col_maps) {
            inputs.with_file(*fi, |file| {
                for (cluster_idx, cluster) in nt.clusters.iter().enumerate() {
                    if cluster.entries == 0 {
                        continue;
                    }
                    let mut spans: Vec<(u64, u64)> = Vec::new();
                    for &in_cid in col_map {
                        let range = &cluster.columns[in_cid];
                        for page in &range.pages {
                            let csum = if page.checksum { 8u64 } else { 0u64 };
                            spans.push((page.locator.offset, page.locator.size + csum));
                        }
                    }
                    let what = format!("RNTuple {full_path:?} sealed cluster {cluster_idx}");
                    let blobs = read_blobs(file.source(), &spans, nt.anchor.max_key_size, &what)?;
                    let mut blob_iter = blobs.into_iter();
                    let mut sealed_cols = Vec::with_capacity(col_map.len());
                    for &in_cid in col_map {
                        let col = &nt.columns[in_cid];
                        let range = &cluster.columns[in_cid];
                        let expected_fam = match plan.required_codec {
                            Some(f) => Some(f),
                            None => (range.compression != 0).then(|| codec_family(range.compression as i32)),
                        };
                        let mut pages = Vec::with_capacity(range.pages.len());
                        for (p_idx, page) in range.pages.iter().enumerate() {
                            let blob = blob_iter.next().expect("one blob per requested page span");
                            let body_len = page.locator.size as usize;
                            let csum_bytes = if page.checksum { 8usize } else { 0usize };
                            if blob.len() != body_len + csum_bytes {
                                return Err(Error::format(
                                    page.locator.offset,
                                    format!(
                                        "RNTuple {full_path:?} cluster {cluster_idx} col {in_cid} page {p_idx}: read {} bytes, expected {}",
                                        blob.len(),
                                        body_len + csum_bytes
                                    ),
                                ));
                            }
                            let (body, tail) = blob.split_at(body_len);
                            if page.checksum {
                                let stored = u64::from_le_bytes(tail.try_into().unwrap());
                                let actual = xxh3(body);
                                if actual != stored {
                                    return Err(Error::format(
                                        page.locator.offset,
                                        format!(
                                            "RNTuple {full_path:?} cluster {cluster_idx} col {in_cid} page {p_idx}: checksum {stored:016x} does not match page ({actual:016x})"
                                        ),
                                    ));
                                }
                            }
                            let uncomp_len = rntuple_packed_page_len(page.elements, col.bits)
                                .expect("validated in sealed preflight");
                            if body.len() < uncomp_len && !verify_compressed_blocks(body, uncomp_len, expected_fam) {
                                return Err(Error::format(
                                    page.locator.offset,
                                    format!(
                                        "RNTuple {full_path:?} cluster {cluster_idx} col {in_cid} page {p_idx}: invalid compressed block header"
                                    ),
                                ));
                            }
                            pages.push(SealedPage {
                                elements: page.elements,
                                uncompressed_len: uncomp_len,
                                checksum: page.checksum,
                                payload: blob.to_vec(),
                            });
                        }
                        let compression = if pages.is_empty() {
                            plan.empty_col_compression.unwrap_or(range.compression)
                        } else {
                            range.compression
                        };
                        sealed_cols.push(SealedColumn { compression, pages });
                    }
                    stream
                        .writer
                        .append_sealed_cluster(cluster.entries, &sealed_cols)
                        .map_err(map_write_err)?;
                }
                Ok(())
            })?;
        }
        stream.finish().map_err(map_write_err)?;
        return Ok(true);
    }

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
                    let cluster_end = cluster
                        .first_entry
                        .checked_add(cluster.entries)
                        .ok_or_else(|| {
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

// ---------------------------------------------------------------------------
// F2: Schema-agnostic TTree / TNtuple / TNtupleD fast-copy merger & record patcher
// ---------------------------------------------------------------------------

mod schema_agnostic_tree {
    use super::*;

    const MAX_PATCH_BRANCHES: usize = 100_000;
    const MAX_PATCH_CLUSTER_RANGES: usize = 100_000;
    const MAX_TLIST_ITEMS: usize = 100_000;
    const MAX_TLIST_DEPTH: usize = 16;

    /// Placement metadata returned when a raw `TBasket` payload is written to the output `TFile`.
    #[derive(Debug, Clone, Copy)]
    pub(super) struct PlacedRawBasket {
        pub seek: u64,
        pub nbytes: usize,
        pub tot_bytes: usize,
        pub first_entry: u64,
    }

    /// Minimal sink interface required by the schema-agnostic `TTree` fast-copy merger.
    pub(super) trait RawTreeSink {
        fn dir_seek(&mut self, dir: &str) -> Result<u64>;
        fn merge_streamer_infos(&mut self, data: &[u8], origin: usize) -> Result<()>;
        #[allow(clippy::too_many_arguments)]
        fn write_raw_basket_payload(
            &mut self,
            branch: &str,
            tree: &str,
            pdir: u64,
            cycle: i16,
            buffer_size: usize,
            nev_buf_size: i32,
            nev_buf: usize,
            first_entry: u64,
            obj_len: usize,
            last: usize,
            raw_payload: &[u8],
        ) -> Result<PlacedRawBasket>;
        fn add_raw_object(
            &mut self,
            dir: &str,
            class: &str,
            name: &str,
            title: &str,
            build_record: impl FnOnce(usize) -> std::result::Result<Vec<u8>, WriteError>,
        ) -> Result<()>;
    }

    impl<W: Write + Seek> RawTreeSink for FileWriter<W> {
        fn dir_seek(&mut self, dir: &str) -> Result<u64> {
            FileWriter::dir_seek(self, dir).map_err(map_write_err)
        }

        fn merge_streamer_infos(&mut self, data: &[u8], origin: usize) -> Result<()> {
            FileWriter::merge_streamer_infos(self, data, origin).map_err(map_write_err)
        }

        fn write_raw_basket_payload(
            &mut self,
            branch: &str,
            tree: &str,
            pdir: u64,
            cycle: i16,
            buffer_size: usize,
            nev_buf_size: i32,
            nev_buf: usize,
            first_entry: u64,
            obj_len: usize,
            last: usize,
            raw_payload: &[u8],
        ) -> Result<PlacedRawBasket> {
            let p = FileWriter::write_raw_basket_payload(
                self,
                branch,
                tree,
                pdir,
                cycle,
                buffer_size,
                nev_buf_size,
                nev_buf,
                first_entry,
                obj_len,
                last,
                raw_payload,
            )
            .map_err(map_write_err)?;
            Ok(PlacedRawBasket {
                seek: p.seek,
                nbytes: p.nbytes,
                tot_bytes: p.tot_bytes,
                first_entry: p.first_entry,
            })
        }

        fn add_raw_object(
            &mut self,
            dir: &str,
            class: &str,
            name: &str,
            title: &str,
            build_record: impl FnOnce(usize) -> std::result::Result<Vec<u8>, WriteError>,
        ) -> Result<()> {
            FileWriter::add_raw_object(self, dir, class, name, title, build_record)
                .map_err(map_write_err)
        }
    }

    /// Read the decompressed raw `StreamerInfo` `TList` payload and its key-length origin from `file`.
    pub(super) fn read_raw_streamer_info<S: ByteSource>(
        file: &RootFile<S>,
    ) -> Result<Option<(Vec<u8>, usize)>> {
        let hdr = file.header();
        if hdr.seek_info == 0 || hdr.nbytes_info == 0 {
            return Ok(None);
        }
        let raw = file.read(hdr.seek_info, hdr.nbytes_info as usize)?;
        let mut c = Cursor::new(&raw, hdr.seek_info);
        let key = parse_key(&mut c)?;
        let kl = key.key_len as usize;
        let body = raw
            .get(kl..)
            .ok_or_else(|| Error::format(hdr.seek_info, "StreamerInfo key shorter than key_len"))?;
        let obj = if key.compressed() {
            crate::decompress::decompress(body, key.obj_len as usize)?
        } else {
            body.get(..key.obj_len as usize)
                .ok_or_else(|| {
                    Error::format(
                        hdr.seek_info,
                        "uncompressed StreamerInfo shorter than obj_len",
                    )
                })?
                .to_vec()
        };
        Ok(Some((obj, kl)))
    }

    /// Merge raw `StreamerInfo` lists from all input files into `sink`.
    pub(super) fn merge_input_streamer_infos<I: InputSet + ?Sized, Sink: RawTreeSink>(
        inputs: &I,
        sink: &mut Sink,
    ) -> Result<()> {
        for fi in 0..inputs.len() {
            if let Some((data, origin)) = inputs.with_file(fi, read_raw_streamer_info)? {
                sink.merge_streamer_infos(&data, origin)?;
            }
        }
        Ok(())
    }

    /// Flattened DFS pre-order view of a `TTree`'s recursive branch hierarchy.
    struct FlatBranch<'a> {
        path_key: String,
        branch: &'a Branch,
    }

    fn flatten_branch_tree<'a>(tree: &'a ReadTree) -> Option<Vec<FlatBranch<'a>>> {
        fn visit<'a>(
            branches: &'a [Branch],
            prefix: &str,
            depth: usize,
            seen: &mut HashSet<String>,
            out: &mut Vec<FlatBranch<'a>>,
        ) -> Option<()> {
            if depth > MAX_TREE_SCAN_DEPTH {
                return None;
            }
            for b in branches {
                if out.len() >= MAX_PATCH_BRANCHES {
                    return None;
                }
                let path_key = if prefix.is_empty() {
                    b.name.clone()
                } else {
                    format!("{prefix}\x00{}", b.name)
                };
                if !seen.insert(path_key.clone()) {
                    return None;
                }
                out.push(FlatBranch {
                    path_key: path_key.clone(),
                    branch: b,
                });
                visit(&b.branches, &path_key, depth + 1, seen, out)?;
            }
            Some(())
        }
        if tree.branches.is_empty()
            || !tree.unread_branches.is_empty()
            || !(16..=20).contains(&tree.version)
        {
            return None;
        }
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        visit(&tree.branches, "", 0, &mut seen, &mut out)?;
        Some(out)
    }

    /// Strict schema compatibility between two branches matched by full path across input trees.
    fn branches_schema_compatible(a: &Branch, b: &Branch) -> bool {
        if a.name != b.name
            || a.kind != b.kind
            || !matches!(a.kind.as_str(), "TBranch" | "TBranchElement")
            || a.branches.len() != b.branches.len()
            || (a.entry_offset_len > 0) != (b.entry_offset_len > 0)
            || a.kept_unread.is_some()
            || b.kept_unread.is_some()
            || a.first_entry != 0
            || b.first_entry != 0
            || a.leaves.len() != b.leaves.len()
        {
            return false;
        }
        if a.kind == "TBranchElement"
            && (a.class_name != b.class_name
                || a.class_version != b.class_version
                || a.checksum != b.checksum
                || a.element_type != b.element_type
                || a.streamer_type != b.streamer_type
                || a.element_id != b.element_id)
        {
            return false;
        }
        a.leaves.iter().zip(&b.leaves).all(|(la, lb)| {
            la.name == lb.name
                && la.class == lb.class
                && la.len == lb.len
                && la.offset == lb.offset
                && la.unsigned == lb.unsigned
                && la.element_type == lb.element_type
                && la.count == lb.count
        })
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum LeafRange {
        Signed(i64, i64),
        Unsigned(u64, u64),
    }

    impl LeafRange {
        fn merge(self, other: Self) -> Option<Self> {
            match (self, other) {
                (LeafRange::Signed(a_min, a_max), LeafRange::Signed(b_min, b_max)) => {
                    Some(LeafRange::Signed(a_min.min(b_min), a_max.max(b_max)))
                }
                (LeafRange::Unsigned(a_min, a_max), LeafRange::Unsigned(b_min, b_max)) => {
                    Some(LeafRange::Unsigned(a_min.min(b_min), a_max.max(b_max)))
                }
                _ => None,
            }
        }
    }

    #[derive(Debug, Default)]
    struct TreeRecordExtras {
        saved_bytes: i64,
        flushed_bytes: i64,
        has_external_file: bool,
        /// Per branch `path_key` -> `TBranchElement::fMaximum`.
        element_max: HashMap<String, i32>,
        /// Per `(branch path_key, leaf_idx)` -> `LeafRange` when `fIsRange != 0`.
        leaf_ranges: HashMap<(String, usize), LeafRange>,
        /// Fallback by leaf name for inline `fLeafCount` counter leaves.
        leaf_ranges_by_name: HashMap<String, LeafRange>,
    }

    fn read_leaf_range_values(
        c: &mut Cursor,
        cls: &str,
        unsigned: bool,
    ) -> Result<Option<LeafRange>> {
        Ok(match cls {
            "TLeafB" => {
                let min = c.u8()?;
                let max = c.u8()?;
                Some(if unsigned {
                    LeafRange::Unsigned(u64::from(min), u64::from(max))
                } else {
                    LeafRange::Signed(i64::from(min as i8), i64::from(max as i8))
                })
            }
            "TLeafS" => {
                let min = c.u16()?;
                let max = c.u16()?;
                Some(if unsigned {
                    LeafRange::Unsigned(u64::from(min), u64::from(max))
                } else {
                    LeafRange::Signed(i64::from(min as i16), i64::from(max as i16))
                })
            }
            "TLeafI" => {
                let min = c.u32()?;
                let max = c.u32()?;
                Some(if unsigned {
                    LeafRange::Unsigned(u64::from(min), u64::from(max))
                } else {
                    LeafRange::Signed(i64::from(min as i32), i64::from(max as i32))
                })
            }
            "TLeafL" | "TLeafG" => {
                let min = c.u64()?;
                let max = c.u64()?;
                Some(if unsigned {
                    LeafRange::Unsigned(min, max)
                } else {
                    LeafRange::Signed(min as i64, max as i64)
                })
            }
            _ => None,
        })
    }

    /// Scan one `TTree`/`TNtuple`/`TNtupleD` decompressed record to collect `fSavedBytes`, `fFlushedBytes`,
    /// `TBranchElement::fMaximum`, `TLeaf*::fMinimum/fMaximum`, and external-file (`fFileName`) flags.
    fn extract_tree_bookkeeping(
        object: &[u8],
        origin: u64,
        class_name: &str,
    ) -> Result<Option<TreeRecordExtras>> {
        let (slice, slice_origin) = match class_name {
            "TTree" => (object, origin),
            "TNtuple" | "TNtupleD" => {
                let mut c = Cursor::new(object, origin);
                let _ = c.version()?;
                let at = c.pos();
                (&object[at..], origin + at as u64)
            }
            _ => return Ok(None),
        };
        let mut c = Cursor::new(slice, slice_origin);
        let mut classes: HashMap<u64, String> = HashMap::new();
        let hdr = c.version()?;
        if !(16..=20).contains(&hdr.version) {
            return Ok(None);
        }
        let _ = c.tnamed()?;
        c.skip_versioned("TAttLine")?;
        c.skip_versioned("TAttFill")?;
        c.skip_versioned("TAttMarker")?;
        let _entries = c.i64()?;
        let _tot = c.i64()?;
        let _zip = c.i64()?;
        let saved_bytes = c.i64()?;
        let flushed_bytes = if hdr.version >= 18 { c.i64()? } else { 0 };
        let _weight = c.f64()?;
        let _ = (c.i32()?, c.i32()?, c.i32()?);
        if hdr.version >= 17 {
            let _ = c.i32()?;
        }
        let ncr = if hdr.version >= 19 { c.i32()? } else { 0 };
        let _ = (c.i64()?, c.i64()?, c.i64()?, c.i64()?);
        if hdr.version >= 18 {
            let _ = c.i64()?;
        }
        let _ = c.i64()?;
        if hdr.version >= 19 {
            if ncr < 0 {
                return Ok(None);
            }
            if c.u8()? != 0 {
                let _ = c.i64_array(ncr as usize)?;
            }
            if c.u8()? != 0 {
                let _ = c.i64_array(ncr as usize)?;
            }
        }
        if hdr.version >= 20 {
            c.skip_versioned("TIOFeatures")?;
        }
        let mut extras = TreeRecordExtras {
            saved_bytes,
            flushed_bytes,
            ..TreeRecordExtras::default()
        };
        if !scan_branch_array_bookkeeping(&mut c, &mut classes, "", 0, &mut extras)? {
            return Ok(None);
        }
        Ok(Some(extras))
    }

    fn scan_leaf_any_bookkeeping(
        c: &mut Cursor,
        classes: &mut HashMap<u64, String>,
        path_key: &str,
        leaf_idx: Option<usize>,
        depth: usize,
        extras: &mut TreeRecordExtras,
    ) -> Result<()> {
        if depth > MAX_TREE_SCAN_DEPTH {
            return Ok(());
        }
        if let RawObjAny::Object { class, end } = scan_object_any(c, classes)? {
            if class.starts_with("TLeaf") {
                let lv = c.version()?;
                let base = c.version()?;
                let (lname, _) = c.tnamed()?;
                let _ = (c.i32()?, c.i32()?, c.i32()?);
                let is_range = c.u8()?;
                let unsigned = c.u8()? != 0;
                // Recurse into fLeafCount in case an inline counter leaf lives there.
                scan_leaf_any_bookkeeping(c, classes, path_key, None, depth + 1, extras)?;
                if let Some(base_end) = base.end {
                    c.seek(base_end)?;
                }
                if is_range != 0 && lv.version == 1 {
                    if let Some(range) = read_leaf_range_values(c, &class, unsigned)? {
                        if let Some(li) = leaf_idx {
                            extras.leaf_ranges.insert((path_key.to_string(), li), range);
                        }
                        extras
                            .leaf_ranges_by_name
                            .entry(lname)
                            .and_modify(|prev| {
                                if let Some(merged) = prev.merge(range) {
                                    *prev = merged;
                                }
                            })
                            .or_insert(range);
                    }
                }
            }
            c.seek(end)?;
        }
        Ok(())
    }

    fn scan_branch_array_bookkeeping(
        c: &mut Cursor,
        classes: &mut HashMap<u64, String>,
        prefix: &str,
        depth: usize,
        extras: &mut TreeRecordExtras,
    ) -> Result<bool> {
        if depth > MAX_TREE_SCAN_DEPTH {
            return Ok(false);
        }
        let header = c.version()?;
        if header.version != 3 {
            return Ok(false);
        }
        c.tobject()?;
        let _ = c.string()?;
        let n = c.i32()?;
        let _ = c.i32()?;
        if n < 0 {
            return Ok(false);
        }
        for _ in 0..n as usize {
            match scan_object_any(c, classes)? {
                RawObjAny::Null | RawObjAny::Ref => {}
                RawObjAny::Object { class, end } => {
                    if class != "TBranch" && class != "TBranchElement" {
                        return Ok(false);
                    }
                    let element = class == "TBranchElement";
                    let outer = c.version()?;
                    let (elem_ver, bver) = if element {
                        if !(8..=10).contains(&outer.version) {
                            return Ok(false);
                        }
                        (outer.version, c.version()?)
                    } else {
                        (outer.version, outer)
                    };
                    if !(11..=13).contains(&bver.version) {
                        return Ok(false);
                    }
                    let (bname, _) = c.tnamed()?;
                    let path_key = if prefix.is_empty() {
                        bname
                    } else {
                        format!("{prefix}\x00{bname}")
                    };
                    c.skip_versioned("TAttFill")?;
                    let _ = (c.i32()?, c.i32()?, c.i32()?, c.i32()?, c.i64()?);
                    if bver.version >= 13 {
                        c.skip_versioned("TIOFeatures")?;
                    }
                    let _offset = c.i32()?;
                    let max_baskets = c.i32()?;
                    if max_baskets < 0 {
                        return Ok(false);
                    }
                    let _ = (c.i32()?, c.i64()?, c.i64()?, c.i64()?, c.i64()?);
                    if !scan_branch_array_bookkeeping(c, classes, &path_key, depth + 1, extras)? {
                        return Ok(false);
                    }
                    // Scan fLeaves
                    let lh = c.version()?;
                    c.tobject()?;
                    let _ = c.string()?;
                    let ln = c.i32()?;
                    let _ = c.i32()?;
                    if ln < 0 {
                        return Ok(false);
                    }
                    for li in 0..ln as usize {
                        scan_leaf_any_bookkeeping(c, classes, &path_key, Some(li), 0, extras)?;
                    }
                    if let Some(lh_end) = lh.end {
                        c.seek(lh_end)?;
                    }
                    // Scan fBaskets (recording any class tags)
                    let bh = c.version()?;
                    c.tobject()?;
                    let _ = c.string()?;
                    let bn = c.i32()?;
                    let _ = c.i32()?;
                    if bn < 0 {
                        return Ok(false);
                    }
                    for _ in 0..bn as usize {
                        if let RawObjAny::Object { end: bend, .. } = scan_object_any(c, classes)? {
                            c.seek(bend)?;
                        }
                    }
                    if let Some(bh_end) = bh.end {
                        c.seek(bh_end)?;
                    }
                    let mb = max_baskets as usize;
                    if c.u8()? != 0 {
                        let _ = c.i32_array(mb)?;
                    }
                    if c.u8()? != 0 {
                        let _ = c.i64_array(mb)?;
                    }
                    match c.u8()? {
                        0 => {}
                        1 | 2 => {
                            let _ = c.i64_array(mb)?;
                        }
                        _ => return Ok(false),
                    }
                    let file_name = c.string()?;
                    if !file_name.is_empty() {
                        extras.has_external_file = true;
                    }
                    if let Some(bend) = bver.end {
                        c.seek(bend)?;
                    }
                    if element {
                        let _ = c.string()?; // fClassName
                        let _ = c.string()?; // fParentName
                        let _ = c.string()?; // fClonesName
                        let _ = c.u32()?; // fCheckSum
                        if elem_ver >= 10 {
                            let _ = c.i16()?;
                        } else {
                            let _ = c.i32()?;
                        }
                        let _ = (c.i32()?, c.i32()?, c.i32()?); // fID, fType, fStreamerType
                        if c.pos() + 4 <= end {
                            let fmax = c.i32()?;
                            extras.element_max.insert(path_key, fmax);
                        }
                    }
                    c.seek(end)?;
                }
            }
        }
        if let Some(end) = header.end {
            c.seek(end)?;
        }
        Ok(true)
    }

    enum PlannedBasket {
        OnDisk {
            file_idx: usize,
            branch_idx: usize,
            branch_name: String,
            tb_title: String,
            seek: u64,
            nbytes: usize,
            src_key_len: usize,
            obj_len: usize,
            dst_last: usize,
            buffer_size: usize,
            nev_buf_size: i32,
            nev_buf: usize,
            global_first_entry: u64,
        },
        Embedded {
            branch_idx: usize,
            branch_name: String,
            tb_title: String,
            buffer_size: usize,
            nev_buf_size: i32,
            nev_buf: usize,
            global_first_entry: u64,
            obj_len: usize,
            dst_last: usize,
            payload: Vec<u8>,
        },
    }

    fn materialize_embedded_basket(
        branch: &Branch,
        emb: &crate::tree::Basket,
        key_name: &str,
        global_first_entry: u64,
        compression: Compression,
    ) -> Option<PlannedBasket> {
        if emb.nev_buf <= 0 {
            return None;
        }
        let tb_title = if emb.key.title.is_empty() {
            key_name.to_string()
        } else {
            emb.key.title.clone()
        };
        let dst_kl = dst_basket_key_len(&branch.name, &tb_title);
        if dst_kl > i16::MAX as usize {
            return None;
        }
        let src_kl = emb.key.key_len as usize;
        let border = usize::try_from(emb.last).ok()?.checked_sub(src_kl)?;
        if border > emb.data.len() {
            return None;
        }
        let nev = emb.nev_buf as usize;
        let (uncomp, nev_buf_size) = if branch.entry_offset_len <= 0 {
            if border != emb.data.len() || border % nev != 0 {
                return None;
            }
            (emb.data.clone(), 0i32)
        } else {
            if emb.data.len() < border + 4 {
                return None;
            }
            let n = i32::from_be_bytes(emb.data[border..border + 4].try_into().ok()?);
            if n < emb.nev_buf {
                return None;
            }
            let table_bytes = (n as usize).checked_mul(4)?;
            let expected_len = border.checked_add(4)?.checked_add(table_bytes)?;
            if emb.data.len() != expected_len {
                return None;
            }
            let delta = (dst_kl as i64).checked_sub(src_kl as i64)?;
            if delta != 0 && branch.kind != "TBranch" {
                // Only rebase TBranch offset tables when key_len changes; TBranchElement entries may carry
                // internal buffer displacements relative to key_len.
                return None;
            }
            let mut buf = emb.data.clone();
            if delta != 0 {
                for i in 0..nev {
                    let pos = border + 4 + i * 4;
                    let old_off = i32::from_be_bytes(buf[pos..pos + 4].try_into().ok()?);
                    if old_off < src_kl as i32 || old_off > emb.last {
                        return None;
                    }
                    let new_off = i32::try_from((old_off as i64).checked_add(delta)?).ok()?;
                    buf[pos..pos + 4].copy_from_slice(&new_off.to_be_bytes());
                }
            }
            (buf, branch.entry_offset_len)
        };
        if uncomp.len() > MAX_OBJECT_SIZE {
            return None;
        }
        let dst_last = dst_kl.checked_add(border)?;
        if dst_last - dst_kl > uncomp.len() {
            return None;
        }
        let obj_len = uncomp.len();
        let payload = crate::write::compress::pack(
            &uncomp,
            compression,
            crate::write::compress::COMPRESS_ABOVE,
        )
        .into_owned();
        let buffer_size = if branch.basket_size > 0 {
            branch.basket_size as usize
        } else {
            DEFAULT_BASKET_SIZE
        };
        Some(PlannedBasket::Embedded {
            branch_idx: 0, // filled by caller
            branch_name: branch.name.clone(),
            tb_title,
            buffer_size,
            nev_buf_size,
            nev_buf: nev,
            global_first_entry,
            obj_len,
            dst_last,
            payload,
        })
    }

    /// Combine `fClusterRangeEnd` / `fClusterSize` arrays across input trees (matching ROOT `TTree::CopyClusterRange`).
    pub(super) fn combine_cluster_ranges(trees: &[ReadTree]) -> Option<(Vec<i64>, Vec<i64>)> {
        let any_ranges = trees.iter().any(|t| !t.cluster_range_end.is_empty());
        if !any_ranges {
            return Some((Vec::new(), Vec::new()));
        }
        let mut ends = Vec::new();
        let mut sizes = Vec::new();
        let mut cum = 0i64;
        for t in trees {
            if t.entries <= 0 {
                continue;
            }
            if t.cluster_range_end.len() != t.cluster_size.len() {
                return None;
            }
            let mut last_covered = -1i64;
            for (&raw_end, &sz) in t.cluster_range_end.iter().zip(&t.cluster_size) {
                if raw_end < 0 || raw_end >= t.entries || raw_end < last_covered || sz <= 0 {
                    return None;
                }
                if ends.len() >= MAX_PATCH_CLUSTER_RANGES {
                    return None;
                }
                let shifted = cum.checked_add(raw_end)?;
                ends.push(shifted);
                sizes.push(sz);
                last_covered = raw_end;
            }
            if last_covered < t.entries - 1 {
                if ends.len() >= MAX_PATCH_CLUSTER_RANGES {
                    return None;
                }
                let fallback_sz = if t.auto_flush > 0 {
                    t.auto_flush
                } else {
                    t.entries
                };
                let shifted = cum.checked_add(t.entries - 1)?;
                ends.push(shifted);
                sizes.push(fallback_sz);
            }
            cum = cum.checked_add(t.entries)?;
        }
        Some((ends, sizes))
    }

    pub(super) struct PatchedBranchData {
        pub entries: i64,
        pub entry_number: i64,
        pub tot_bytes: i64,
        pub zip_bytes: i64,
        pub baskets: Vec<PlacedRawBasket>,
        pub element_max: Option<i32>,
        pub leaf_ranges: HashMap<usize, LeafRange>,
    }

    pub(super) struct PatchedTreeStats {
        pub entries: i64,
        pub tot_bytes: i64,
        pub zip_bytes: i64,
        pub saved_bytes: i64,
        pub flushed_bytes: i64,
        pub cluster_range_end: Vec<i64>,
        pub cluster_size: Vec<i64>,
        pub multi_input: bool,
        pub leaf_ranges_by_name: HashMap<String, LeafRange>,
    }

    #[derive(Debug)]
    enum PatchErr {
        Bail,
        Overflow(String),
    }

    type PatchResult<T> = std::result::Result<T, PatchErr>;

    struct PatchBuf {
        dst: Vec<u8>,
        dst_origin: usize,
        src_classes: HashMap<u64, String>,
        dst_class_tags: HashMap<String, u32>,
        obj_map: HashMap<u64, u64>,
    }

    impl PatchBuf {
        fn new(dst_origin: usize, cap: usize) -> Self {
            PatchBuf {
                dst: Vec::with_capacity(cap),
                dst_origin,
                src_classes: HashMap::new(),
                dst_class_tags: HashMap::new(),
                obj_map: HashMap::new(),
            }
        }

        #[inline]
        fn disp(&self) -> PatchResult<u64> {
            let d = self
                .dst_origin
                .checked_add(self.dst.len())
                .ok_or_else(|| PatchErr::Overflow("patched TTree record offset overflow".into()))?;
            if d + MAP_OFFSET as usize > MAX_OBJECT_SIZE {
                return Err(PatchErr::Overflow(format!(
                    "patched TTree record exceeds ROOT kMaxMapCount ({MAX_OBJECT_SIZE} bytes)"
                )));
            }
            Ok(d as u64)
        }

        #[inline]
        fn u8(&mut self, v: u8) {
            self.dst.push(v);
        }
        #[inline]
        fn u16(&mut self, v: u16) {
            self.dst.extend_from_slice(&v.to_be_bytes());
        }
        #[inline]
        fn i16(&mut self, v: i16) {
            self.dst.extend_from_slice(&v.to_be_bytes());
        }
        #[inline]
        fn u32(&mut self, v: u32) {
            self.dst.extend_from_slice(&v.to_be_bytes());
        }
        #[inline]
        fn i32(&mut self, v: i32) {
            self.dst.extend_from_slice(&v.to_be_bytes());
        }
        #[inline]
        fn u64(&mut self, v: u64) {
            self.dst.extend_from_slice(&v.to_be_bytes());
        }
        #[inline]
        fn i64(&mut self, v: i64) {
            self.dst.extend_from_slice(&v.to_be_bytes());
        }
        #[inline]
        fn bytes(&mut self, b: &[u8]) {
            self.dst.extend_from_slice(b);
        }
        fn tstring(&mut self, s: &str) -> PatchResult<()> {
            let b = s.as_bytes();
            if b.len() < 255 {
                self.u8(b.len() as u8);
            } else {
                let len = i32::try_from(b.len())
                    .map_err(|_| PatchErr::Overflow("TString length overflow".into()))?;
                self.u8(255);
                self.i32(len);
            }
            self.bytes(b);
            Ok(())
        }

        fn start_count(&mut self) -> usize {
            let at = self.dst.len();
            self.u32(0);
            at
        }

        fn close_count(&mut self, at: usize) -> PatchResult<()> {
            let len = self.dst.len() - at - 4;
            if len > MAX_OBJECT_SIZE {
                return Err(PatchErr::Overflow(format!(
                    "patched TTree object byte count ({len}) exceeds ROOT limit ({MAX_OBJECT_SIZE})"
                )));
            }
            self.dst[at..at + 4].copy_from_slice(&((len as u32) | BYTE_COUNT_MASK).to_be_bytes());
            Ok(())
        }

        fn start_versioned(&mut self, version: u16) -> usize {
            let at = self.start_count();
            self.u16(version);
            at
        }

        fn copy_bytes(&mut self, c: &mut Cursor, n: usize) -> PatchResult<()> {
            let b = c.bytes(n).map_err(|_| PatchErr::Bail)?;
            self.bytes(b);
            Ok(())
        }

        fn copy_versioned(&mut self, c: &mut Cursor) -> PatchResult<()> {
            let start = c.pos();
            let hdr = c.version().map_err(|_| PatchErr::Bail)?;
            let end = hdr.end.ok_or(PatchErr::Bail)?;
            c.seek(start).map_err(|_| PatchErr::Bail)?;
            self.copy_bytes(c, end - start)
        }

        fn copy_tstring(&mut self, c: &mut Cursor) -> PatchResult<String> {
            let start = c.pos();
            let s = c.string().map_err(|_| PatchErr::Bail)?;
            let end = c.pos();
            c.seek(start).map_err(|_| PatchErr::Bail)?;
            self.copy_bytes(c, end - start)?;
            Ok(s)
        }

        /// Parse a `WriteObjectAny` header from `c`, recording source class tags into `self.src_classes`.
        fn read_src_obj_any(&mut self, c: &mut Cursor) -> PatchResult<SrcObjAny> {
            let old_beg = c.displacement();
            let first = c.u32().map_err(|_| PatchErr::Bail)?;
            let (count_end, tag) = if first & BYTE_COUNT_MASK != 0 && first != NEW_CLASS_TAG {
                let count = (first & !BYTE_COUNT_MASK) as usize;
                let end = c
                    .pos()
                    .checked_add(count)
                    .filter(|&e| e <= c.pos() + c.remaining())
                    .ok_or(PatchErr::Bail)?;
                let tag_pos = c.displacement();
                (Some((end, tag_pos)), c.u32().map_err(|_| PatchErr::Bail)?)
            } else {
                (None, first)
            };
            if tag == 0 {
                return Ok(SrcObjAny::Null);
            }
            if tag & CLASS_MASK == 0 {
                return Ok(SrcObjAny::Ref(tag as u64));
            }
            let Some((end, tag_pos)) = count_end else {
                return Err(PatchErr::Bail);
            };
            let class = if tag == NEW_CLASS_TAG {
                let name = c.cstring().map_err(|_| PatchErr::Bail)?;
                self.src_classes
                    .insert(tag_pos.saturating_add(MAP_OFFSET), name.clone());
                name
            } else {
                let key = (tag & !CLASS_MASK) as u64;
                self.src_classes.get(&key).cloned().ok_or(PatchErr::Bail)?
            };
            let old_id = old_beg.saturating_add(MAP_OFFSET);
            self.src_classes.insert(old_id, class.clone());
            if c.pos() > end {
                return Err(PatchErr::Bail);
            }
            Ok(SrcObjAny::Object { class, end, old_id })
        }

        /// Emit a `WriteObjectAny` object header for `class`, register `old_id -> new_id` in `obj_map`,
        /// and return the byte-count slot offset to close with `close_count`.
        fn begin_dst_obj(&mut self, class: &str, old_id: u64) -> PatchResult<usize> {
            let new_beg = self.disp()?;
            let new_id = new_beg + MAP_OFFSET;
            let count_at = self.start_count();
            let new_tag_pos = self.disp()?;
            if let Some(&tag) = self.dst_class_tags.get(class) {
                self.u32(CLASS_MASK | tag);
            } else {
                let tag = u32::try_from(new_tag_pos + MAP_OFFSET)
                    .map_err(|_| PatchErr::Overflow("class tag overflows u32".into()))?;
                if tag & CLASS_MASK != 0 || tag & BYTE_COUNT_MASK != 0 {
                    return Err(PatchErr::Overflow(
                        "class tag exceeds 30-bit ROOT limit".into(),
                    ));
                }
                self.dst_class_tags.insert(class.to_string(), tag);
                self.u32(NEW_CLASS_TAG);
                self.bytes(class.as_bytes());
                self.u8(0);
            }
            self.obj_map.insert(old_id, new_id);
            Ok(count_at)
        }

        fn emit_rebased_ref(&mut self, old_ref: u64) -> PatchResult<()> {
            let &new_ref = self.obj_map.get(&old_ref).ok_or(PatchErr::Bail)?;
            let r = u32::try_from(new_ref)
                .map_err(|_| PatchErr::Overflow("object reference overflows u32".into()))?;
            if r == 0 || r & CLASS_MASK != 0 || r & BYTE_COUNT_MASK != 0 {
                return Err(PatchErr::Overflow(
                    "object reference exceeds 30-bit ROOT limit".into(),
                ));
            }
            self.u32(r);
            Ok(())
        }
    }

    enum SrcObjAny {
        Null,
        Ref(u64),
        Object {
            class: String,
            end: usize,
            old_id: u64,
        },
    }

    fn write_leaf_range_values(p: &mut PatchBuf, cls: &str, range: LeafRange) -> PatchResult<()> {
        match (cls, range) {
            ("TLeafB", LeafRange::Signed(min, max)) => {
                p.u8((min.clamp(i8::MIN as i64, i8::MAX as i64) as i8) as u8);
                p.u8((max.clamp(i8::MIN as i64, i8::MAX as i64) as i8) as u8);
            }
            ("TLeafB", LeafRange::Unsigned(min, max)) => {
                p.u8(min.min(u8::MAX as u64) as u8);
                p.u8(max.min(u8::MAX as u64) as u8);
            }
            ("TLeafS", LeafRange::Signed(min, max)) => {
                p.i16(min.clamp(i16::MIN as i64, i16::MAX as i64) as i16);
                p.i16(max.clamp(i16::MIN as i64, i16::MAX as i64) as i16);
            }
            ("TLeafS", LeafRange::Unsigned(min, max)) => {
                p.u16(min.min(u16::MAX as u64) as u16);
                p.u16(max.min(u16::MAX as u64) as u16);
            }
            ("TLeafI", LeafRange::Signed(min, max)) => {
                p.i32(min.clamp(i32::MIN as i64, i32::MAX as i64) as i32);
                p.i32(max.clamp(i32::MIN as i64, i32::MAX as i64) as i32);
            }
            ("TLeafI", LeafRange::Unsigned(min, max)) => {
                p.u32(min.min(u32::MAX as u64) as u32);
                p.u32(max.min(u32::MAX as u64) as u32);
            }
            ("TLeafL" | "TLeafG", LeafRange::Signed(min, max)) => {
                p.i64(min);
                p.i64(max);
            }
            ("TLeafL" | "TLeafG", LeafRange::Unsigned(min, max)) => {
                p.u64(min);
                p.u64(max);
            }
            _ => return Err(PatchErr::Bail),
        }
        Ok(())
    }

    fn is_known_pointer_free_leaf(cls: &str) -> bool {
        matches!(
            cls,
            "TLeaf"
                | "TLeafO"
                | "TLeafB"
                | "TLeafS"
                | "TLeafI"
                | "TLeafL"
                | "TLeafG"
                | "TLeafF"
                | "TLeafD"
                | "TLeafF16"
                | "TLeafD32"
                | "TLeafC"
                | "TLeafElement"
                | "TLeafObject"
        )
    }

    fn patch_leaf_any(
        c: &mut Cursor,
        p: &mut PatchBuf,
        branch_leaf_ranges: Option<&HashMap<usize, LeafRange>>,
        leaf_idx: Option<usize>,
        global_leaf_ranges: &HashMap<String, LeafRange>,
        depth: usize,
    ) -> PatchResult<()> {
        if depth > MAX_TREE_SCAN_DEPTH {
            return Err(PatchErr::Bail);
        }
        match p.read_src_obj_any(c)? {
            SrcObjAny::Null => {
                p.u32(0);
                Ok(())
            }
            SrcObjAny::Ref(old_ref) => p.emit_rebased_ref(old_ref),
            SrcObjAny::Object { class, end, old_id } => {
                if !is_known_pointer_free_leaf(&class) {
                    return Err(PatchErr::Bail);
                }
                let obj_at = p.begin_dst_obj(&class, old_id)?;
                let lv = c.version().map_err(|_| PatchErr::Bail)?;
                let lv_end = lv.end.ok_or(PatchErr::Bail)?;
                let lv_at = p.start_versioned(lv.version);

                let (is_range, unsigned, lname, base_end) = if class == "TLeaf" {
                    // Direct TLeaf base record
                    let tn_start = c.pos();
                    let (lname, _) = c.tnamed().map_err(|_| PatchErr::Bail)?;
                    let tn_end = c.pos();
                    c.seek(tn_start).map_err(|_| PatchErr::Bail)?;
                    p.copy_bytes(c, tn_end - tn_start)?;
                    p.copy_bytes(c, 12)?; // fLen, fLenType, fOffset
                    let is_range = c.u8().map_err(|_| PatchErr::Bail)?;
                    let unsigned = c.u8().map_err(|_| PatchErr::Bail)?;
                    p.u8(is_range);
                    p.u8(unsigned);
                    patch_leaf_any(c, p, None, None, global_leaf_ranges, depth + 1)?;
                    (is_range, unsigned != 0, lname, lv_end)
                } else {
                    let base = c.version().map_err(|_| PatchErr::Bail)?;
                    let base_end = base.end.ok_or(PatchErr::Bail)?;
                    let base_at = p.start_versioned(base.version);
                    let tn_start = c.pos();
                    let (lname, _) = c.tnamed().map_err(|_| PatchErr::Bail)?;
                    let tn_end = c.pos();
                    c.seek(tn_start).map_err(|_| PatchErr::Bail)?;
                    p.copy_bytes(c, tn_end - tn_start)?;
                    p.copy_bytes(c, 12)?; // fLen, fLenType, fOffset
                    let is_range = c.u8().map_err(|_| PatchErr::Bail)?;
                    let unsigned = c.u8().map_err(|_| PatchErr::Bail)?;
                    p.u8(is_range);
                    p.u8(unsigned);
                    patch_leaf_any(c, p, None, None, global_leaf_ranges, depth + 1)?;
                    if c.pos() > base_end {
                        return Err(PatchErr::Bail);
                    }
                    p.copy_bytes(c, base_end - c.pos())?;
                    p.close_count(base_at)?;
                    (is_range, unsigned != 0, lname, base_end)
                };

                if c.pos() != base_end {
                    return Err(PatchErr::Bail);
                }

                if is_range != 0
                    && lv.version == 1
                    && matches!(
                        class.as_str(),
                        "TLeafB" | "TLeafS" | "TLeafI" | "TLeafL" | "TLeafG"
                    )
                {
                    let src_range = read_leaf_range_values(c, &class, unsigned)
                        .map_err(|_| PatchErr::Bail)?
                        .ok_or(PatchErr::Bail)?;
                    let merged = leaf_idx
                        .and_then(|li| branch_leaf_ranges.and_then(|m| m.get(&li).copied()))
                        .or_else(|| global_leaf_ranges.get(&lname).copied())
                        .and_then(|r| src_range.merge(r))
                        .unwrap_or(src_range);
                    write_leaf_range_values(p, &class, merged)?;
                    if c.pos() > lv_end {
                        return Err(PatchErr::Bail);
                    }
                    p.copy_bytes(c, lv_end - c.pos())?;
                } else {
                    if c.pos() > lv_end {
                        return Err(PatchErr::Bail);
                    }
                    p.copy_bytes(c, lv_end - c.pos())?;
                }
                p.close_count(lv_at)?;
                if c.pos() > end {
                    return Err(PatchErr::Bail);
                }
                p.copy_bytes(c, end - c.pos())?;
                p.close_count(obj_at)?;
                Ok(())
            }
        }
    }

    fn patch_leaf_array(
        c: &mut Cursor,
        p: &mut PatchBuf,
        branch_leaf_ranges: Option<&HashMap<usize, LeafRange>>,
        global_leaf_ranges: &HashMap<String, LeafRange>,
    ) -> PatchResult<()> {
        let hdr = c.version().map_err(|_| PatchErr::Bail)?;
        if hdr.version != 3 {
            return Err(PatchErr::Bail);
        }
        let hdr_end = hdr.end.ok_or(PatchErr::Bail)?;
        let at = p.start_versioned(hdr.version);
        p.copy_bytes(c, 10)?; // TObject
        let _ = p.copy_tstring(c)?;
        let n = c.i32().map_err(|_| PatchErr::Bail)?;
        let lb = c.i32().map_err(|_| PatchErr::Bail)?;
        if n < 0 {
            return Err(PatchErr::Bail);
        }
        p.i32(n);
        p.i32(lb);
        for li in 0..n as usize {
            patch_leaf_any(c, p, branch_leaf_ranges, Some(li), global_leaf_ranges, 0)?;
        }
        if c.pos() != hdr_end {
            return Err(PatchErr::Bail);
        }
        p.close_count(at)
    }

    fn patch_branch_array(
        c: &mut Cursor,
        p: &mut PatchBuf,
        branch_patches: &[PatchedBranchData],
        next_branch_idx: &mut usize,
        global_leaf_ranges: &HashMap<String, LeafRange>,
        depth: usize,
    ) -> PatchResult<()> {
        if depth > MAX_TREE_SCAN_DEPTH {
            return Err(PatchErr::Bail);
        }
        let hdr = c.version().map_err(|_| PatchErr::Bail)?;
        if hdr.version != 3 {
            return Err(PatchErr::Bail);
        }
        let hdr_end = hdr.end.ok_or(PatchErr::Bail)?;
        let arr_at = p.start_versioned(hdr.version);
        p.copy_bytes(c, 10)?; // TObject
        let _ = p.copy_tstring(c)?;
        let n = c.i32().map_err(|_| PatchErr::Bail)?;
        let lb = c.i32().map_err(|_| PatchErr::Bail)?;
        if n < 0 {
            return Err(PatchErr::Bail);
        }
        p.i32(n);
        p.i32(lb);
        for _ in 0..n as usize {
            match p.read_src_obj_any(c)? {
                SrcObjAny::Null => p.u32(0),
                SrcObjAny::Ref(old_ref) => p.emit_rebased_ref(old_ref)?,
                SrcObjAny::Object { class, end, old_id } => {
                    if class != "TBranch" && class != "TBranchElement" {
                        return Err(PatchErr::Bail);
                    }
                    let b_idx = *next_branch_idx;
                    if b_idx >= branch_patches.len() {
                        return Err(PatchErr::Bail);
                    }
                    *next_branch_idx += 1;
                    let obj_at = p.begin_dst_obj(&class, old_id)?;
                    patch_branch_body(
                        c,
                        p,
                        &class,
                        end,
                        b_idx,
                        branch_patches,
                        next_branch_idx,
                        global_leaf_ranges,
                        depth + 1,
                    )?;
                    p.close_count(obj_at)?;
                }
            }
        }
        if c.pos() != hdr_end {
            return Err(PatchErr::Bail);
        }
        p.close_count(arr_at)
    }

    #[allow(clippy::too_many_arguments)]
    fn patch_branch_body(
        c: &mut Cursor,
        p: &mut PatchBuf,
        class: &str,
        obj_end: usize,
        b_idx: usize,
        branch_patches: &[PatchedBranchData],
        next_branch_idx: &mut usize,
        global_leaf_ranges: &HashMap<String, LeafRange>,
        depth: usize,
    ) -> PatchResult<()> {
        let element = class == "TBranchElement";
        let (outer_ver, outer_end, outer_at, bver) = if element {
            let outer = c.version().map_err(|_| PatchErr::Bail)?;
            if !(8..=10).contains(&outer.version) {
                return Err(PatchErr::Bail);
            }
            let outer_end = outer.end.ok_or(PatchErr::Bail)?;
            let outer_at = p.start_versioned(outer.version);
            let bver = c.version().map_err(|_| PatchErr::Bail)?;
            (Some(outer.version), Some(outer_end), Some(outer_at), bver)
        } else {
            (None, None, None, c.version().map_err(|_| PatchErr::Bail)?)
        };
        if !(11..=13).contains(&bver.version) {
            return Err(PatchErr::Bail);
        }
        let bver_end = bver.end.ok_or(PatchErr::Bail)?;
        let bver_at = p.start_versioned(bver.version);

        let patch = &branch_patches[b_idx];
        let written = patch.baskets.len();
        let written_i32 = i32::try_from(written)
            .map_err(|_| PatchErr::Overflow("basket count overflows i32".into()))?;

        // TNamed, TAttFill
        p.copy_versioned(c)?;
        p.copy_versioned(c)?;
        // fCompress, fBasketSize, fEntryOffsetLen
        p.copy_bytes(c, 12)?;
        // fWriteBasket, fEntryNumber
        let _src_wb = c.i32().map_err(|_| PatchErr::Bail)?;
        let _src_enum = c.i64().map_err(|_| PatchErr::Bail)?;
        p.i32(written_i32);
        p.i64(patch.entry_number);
        // fIOFeatures (v13+)
        if bver.version >= 13 {
            p.copy_versioned(c)?;
        }
        // fOffset
        p.copy_bytes(c, 4)?;
        // fMaxBaskets
        let src_max_baskets = c.i32().map_err(|_| PatchErr::Bail)?;
        if src_max_baskets < 0 {
            return Err(PatchErr::Bail);
        }
        let dst_max_baskets = if written == 0 {
            (src_max_baskets as usize).max(10)
        } else {
            written
                .checked_add(1)
                .ok_or_else(|| PatchErr::Overflow("fMaxBaskets overflow".into()))?
                .max(10)
        };
        let dst_max_baskets_i32 = i32::try_from(dst_max_baskets)
            .map_err(|_| PatchErr::Overflow("fMaxBaskets overflows i32".into()))?;
        p.i32(dst_max_baskets_i32);
        // fSplitLevel
        p.copy_bytes(c, 4)?;
        // fEntries, fFirstEntry, fTotBytes, fZipBytes
        let _src_entries = c.i64().map_err(|_| PatchErr::Bail)?;
        let src_first = c.i64().map_err(|_| PatchErr::Bail)?;
        let _src_tot = c.i64().map_err(|_| PatchErr::Bail)?;
        let _src_zip = c.i64().map_err(|_| PatchErr::Bail)?;
        p.i64(patch.entries);
        p.i64(src_first);
        p.i64(patch.tot_bytes);
        p.i64(patch.zip_bytes);

        // fBranches (recursive!)
        patch_branch_array(
            c,
            p,
            branch_patches,
            next_branch_idx,
            global_leaf_ranges,
            depth,
        )?;
        // fLeaves
        patch_leaf_array(c, p, Some(&patch.leaf_ranges), global_leaf_ranges)?;

        // fBaskets: scan source to keep src_classes synced, emit cleared null-pointer array.
        let bh = c.version().map_err(|_| PatchErr::Bail)?;
        if bh.version != 3 {
            return Err(PatchErr::Bail);
        }
        let bh_end = bh.end.ok_or(PatchErr::Bail)?;
        let bh_at = p.start_versioned(bh.version);
        p.copy_bytes(c, 10)?; // TObject
        let _ = p.copy_tstring(c)?; // name
        let src_bn = c.i32().map_err(|_| PatchErr::Bail)?;
        let src_blb = c.i32().map_err(|_| PatchErr::Bail)?;
        if src_bn < 0 {
            return Err(PatchErr::Bail);
        }
        for _ in 0..src_bn as usize {
            if let SrcObjAny::Object { end: bend, .. } = p.read_src_obj_any(c)? {
                c.seek(bend).map_err(|_| PatchErr::Bail)?;
            }
        }
        if c.pos() != bh_end {
            return Err(PatchErr::Bail);
        }
        let dst_basket_slots: i32 = if written == 0 {
            0
        } else {
            i32::try_from(written + 1)
                .map_err(|_| PatchErr::Overflow("fBaskets slot count overflows i32".into()))?
        };
        p.i32(dst_basket_slots);
        p.i32(src_blb);
        for _ in 0..dst_basket_slots {
            p.u32(0);
        }
        p.close_count(bh_at)?;

        // fBasketBytes, fBasketEntry, fBasketSeek
        let src_mb = src_max_baskets as usize;
        let has_bytes = c.u8().map_err(|_| PatchErr::Bail)?;
        if has_bytes != 0 {
            let _ = c.i32_array(src_mb).map_err(|_| PatchErr::Bail)?;
        }
        let has_entry = c.u8().map_err(|_| PatchErr::Bail)?;
        if has_entry != 0 {
            let _ = c.i64_array(src_mb).map_err(|_| PatchErr::Bail)?;
        }
        let has_seek = c.u8().map_err(|_| PatchErr::Bail)?;
        match has_seek {
            0 => {}
            1 | 2 => {
                let _ = c.i64_array(src_mb).map_err(|_| PatchErr::Bail)?;
            }
            _ => return Err(PatchErr::Bail),
        }

        if written == 0 && has_bytes == 0 && has_entry == 0 && has_seek == 0 {
            p.u8(0);
            p.u8(0);
            p.u8(0);
        } else {
            // fBasketBytes
            p.u8(1);
            for bk in &patch.baskets {
                let nb = i32::try_from(bk.nbytes)
                    .map_err(|_| PatchErr::Overflow("basket nbytes overflows i32".into()))?;
                p.i32(nb);
            }
            for _ in written..dst_max_baskets {
                p.i32(0);
            }
            // fBasketEntry
            p.u8(1);
            if written == 0 {
                for _ in 0..dst_max_baskets {
                    p.i64(0);
                }
            } else {
                for bk in &patch.baskets {
                    let fe = i64::try_from(bk.first_entry).map_err(|_| {
                        PatchErr::Overflow("basket first_entry overflows i64".into())
                    })?;
                    p.i64(fe);
                }
                p.i64(patch.entries);
                for _ in (written + 1)..dst_max_baskets {
                    p.i64(0);
                }
            }
            // fBasketSeek
            p.u8(1);
            for bk in &patch.baskets {
                let sk = i64::try_from(bk.seek)
                    .map_err(|_| PatchErr::Overflow("basket seek overflows i64".into()))?;
                p.i64(sk);
            }
            for _ in written..dst_max_baskets {
                p.i64(0);
            }
        }

        // fFileName (must be empty; emit empty)
        let fname = c.string().map_err(|_| PatchErr::Bail)?;
        if !fname.is_empty() {
            return Err(PatchErr::Bail);
        }
        p.tstring("")?;

        if c.pos() != bver_end {
            return Err(PatchErr::Bail);
        }
        p.close_count(bver_at)?;

        if let (Some(ever), Some(oend), Some(oat)) = (outer_ver, outer_end, outer_at) {
            // TBranchElement trailing fields: fClassName, fParentName, fClonesName
            let _ = p.copy_tstring(c)?;
            let _ = p.copy_tstring(c)?;
            let _ = p.copy_tstring(c)?;
            // fCheckSum (4), fClassVersion (2 if v10 else 4), fID (4), fType (4), fStreamerType (4)
            let fixed_len = if ever >= 10 { 4 + 2 + 12 } else { 4 + 4 + 12 };
            p.copy_bytes(c, fixed_len)?;
            // fMaximum (i32)
            if c.pos() < oend {
                let src_max = c.i32().map_err(|_| PatchErr::Bail)?;
                let dst_max = patch.element_max.map_or(src_max, |m| m.max(src_max));
                p.i32(dst_max);
            }
            // fBranchCount (TBranchElement*)
            if c.pos() < oend {
                match p.read_src_obj_any(c)? {
                    SrcObjAny::Null => p.u32(0),
                    SrcObjAny::Ref(old_ref) => p.emit_rebased_ref(old_ref)?,
                    SrcObjAny::Object { .. } => return Err(PatchErr::Bail),
                }
            }
            // fBranchCount2 (TBranchElement*)
            if c.pos() < oend {
                match p.read_src_obj_any(c)? {
                    SrcObjAny::Null => p.u32(0),
                    SrcObjAny::Ref(old_ref) => p.emit_rebased_ref(old_ref)?,
                    SrcObjAny::Object { .. } => return Err(PatchErr::Bail),
                }
            }
            if c.pos() != oend {
                return Err(PatchErr::Bail);
            }
            p.close_count(oat)?;
        }

        if c.pos() != obj_end {
            return Err(PatchErr::Bail);
        }
        Ok(())
    }

    fn is_pointer_free_metadata_class(cls: &str) -> bool {
        matches!(cls, "TNamed" | "TObjString" | "TString" | "TObject")
            || cls.starts_with("TParameter<")
    }

    fn patch_optional_tlist(c: &mut Cursor, p: &mut PatchBuf, depth: usize) -> PatchResult<()> {
        if depth > MAX_TLIST_DEPTH {
            return Err(PatchErr::Bail);
        }
        match p.read_src_obj_any(c)? {
            SrcObjAny::Null => {
                p.u32(0);
                Ok(())
            }
            SrcObjAny::Ref(old_ref) => p.emit_rebased_ref(old_ref),
            SrcObjAny::Object { class, end, old_id } => {
                if class != "TList" && class != "THashList" {
                    return Err(PatchErr::Bail);
                }
                let obj_at = p.begin_dst_obj(&class, old_id)?;
                let hdr = c.version().map_err(|_| PatchErr::Bail)?;
                if hdr.version != 4 && hdr.version != 5 {
                    return Err(PatchErr::Bail);
                }
                let hdr_end = hdr.end.ok_or(PatchErr::Bail)?;
                let list_at = p.start_versioned(hdr.version);
                p.copy_bytes(c, 10)?; // TObject
                let _ = p.copy_tstring(c)?; // name
                let n = c.i32().map_err(|_| PatchErr::Bail)?;
                if n < 0 || (n as usize) > MAX_TLIST_ITEMS {
                    return Err(PatchErr::Bail);
                }
                p.i32(n);
                for _ in 0..n as usize {
                    match p.read_src_obj_any(c)? {
                        SrcObjAny::Null => p.u32(0),
                        SrcObjAny::Ref(old_ref) => p.emit_rebased_ref(old_ref)?,
                        SrcObjAny::Object {
                            class: icls,
                            end: iend,
                            old_id: iid,
                        } => {
                            if icls == "TList" || icls == "THashList" {
                                // Recurse by rewinding? No, handle nested list body inline cleanly:
                                let nested_at = p.begin_dst_obj(&icls, iid)?;
                                patch_tlist_body(c, p, iend, depth + 1)?;
                                p.close_count(nested_at)?;
                            } else if is_pointer_free_metadata_class(&icls) {
                                let iat = p.begin_dst_obj(&icls, iid)?;
                                p.copy_bytes(c, iend - c.pos())?;
                                p.close_count(iat)?;
                            } else {
                                return Err(PatchErr::Bail);
                            }
                        }
                    }
                    // Option string for TList item (v5 uses TString length rule; v4 uses single u8)
                    let opt_len_b = c.u8().map_err(|_| PatchErr::Bail)?;
                    p.u8(opt_len_b);
                    let opt_len = if hdr.version >= 5 && opt_len_b == 255 {
                        let l = c.i32().map_err(|_| PatchErr::Bail)?;
                        if l < 0 {
                            return Err(PatchErr::Bail);
                        }
                        p.i32(l);
                        l as usize
                    } else {
                        opt_len_b as usize
                    };
                    p.copy_bytes(c, opt_len)?;
                }
                if c.pos() != hdr_end {
                    return Err(PatchErr::Bail);
                }
                p.close_count(list_at)?;
                if c.pos() != end {
                    return Err(PatchErr::Bail);
                }
                p.close_count(obj_at)
            }
        }
    }

    fn patch_tlist_body(
        c: &mut Cursor,
        p: &mut PatchBuf,
        end: usize,
        depth: usize,
    ) -> PatchResult<()> {
        if depth > MAX_TLIST_DEPTH {
            return Err(PatchErr::Bail);
        }
        let hdr = c.version().map_err(|_| PatchErr::Bail)?;
        if hdr.version != 4 && hdr.version != 5 {
            return Err(PatchErr::Bail);
        }
        let hdr_end = hdr.end.ok_or(PatchErr::Bail)?;
        let list_at = p.start_versioned(hdr.version);
        p.copy_bytes(c, 10)?;
        let _ = p.copy_tstring(c)?;
        let n = c.i32().map_err(|_| PatchErr::Bail)?;
        if n < 0 || (n as usize) > MAX_TLIST_ITEMS {
            return Err(PatchErr::Bail);
        }
        p.i32(n);
        for _ in 0..n as usize {
            match p.read_src_obj_any(c)? {
                SrcObjAny::Null => p.u32(0),
                SrcObjAny::Ref(old_ref) => p.emit_rebased_ref(old_ref)?,
                SrcObjAny::Object {
                    class: icls,
                    end: iend,
                    old_id: iid,
                } => {
                    if icls == "TList" || icls == "THashList" {
                        let nested_at = p.begin_dst_obj(&icls, iid)?;
                        patch_tlist_body(c, p, iend, depth + 1)?;
                        p.close_count(nested_at)?;
                    } else if is_pointer_free_metadata_class(&icls) {
                        let iat = p.begin_dst_obj(&icls, iid)?;
                        p.copy_bytes(c, iend - c.pos())?;
                        p.close_count(iat)?;
                    } else {
                        return Err(PatchErr::Bail);
                    }
                }
            }
            let opt_len_b = c.u8().map_err(|_| PatchErr::Bail)?;
            p.u8(opt_len_b);
            let opt_len = if hdr.version >= 5 && opt_len_b == 255 {
                let l = c.i32().map_err(|_| PatchErr::Bail)?;
                if l < 0 {
                    return Err(PatchErr::Bail);
                }
                p.i32(l);
                l as usize
            } else {
                opt_len_b as usize
            };
            p.copy_bytes(c, opt_len)?;
        }
        if c.pos() != hdr_end {
            return Err(PatchErr::Bail);
        }
        p.close_count(list_at)?;
        if c.pos() != end {
            return Err(PatchErr::Bail);
        }
        Ok(())
    }

    /// Structurally patch input 0's decompressed `TTree`/`TNtuple`/`TNtupleD` record bytes for output key length
    /// `dst_origin`, updating tree totals, cluster ranges, recursive branch bookkeeping, cleared `fBaskets`,
    /// counter maxima, all byte-count headers, and all `TBufferFile` class/object back-references.
    ///
    /// Returns:
    /// - `Ok(Some(bytes))` on success,
    /// - `Ok(None)` when the template carries an unsupported trailing structure (caller falls back cleanly),
    /// - `Err(WriteError)` when output limits (such as `MAX_OBJECT_SIZE`) are exceeded.
    pub(super) fn patch_tree_record(
        class_name: &str,
        template: &[u8],
        src_origin: u64,
        dst_origin: usize,
        stats: &PatchedTreeStats,
        branch_patches: &[PatchedBranchData],
    ) -> std::result::Result<Option<Vec<u8>>, WriteError> {
        let res = (|| -> PatchResult<Vec<u8>> {
            let mut c = Cursor::new(template, src_origin);
            let mut p = PatchBuf::new(dst_origin, template.len() + 256);

            let outer_wrap = match class_name {
                "TTree" => None,
                "TNtuple" | "TNtupleD" => {
                    let oh = c.version().map_err(|_| PatchErr::Bail)?;
                    let oend = oh.end.ok_or(PatchErr::Bail)?;
                    let oat = p.start_versioned(oh.version);
                    Some((oend, oat))
                }
                _ => return Err(PatchErr::Bail),
            };

            let hdr = c.version().map_err(|_| PatchErr::Bail)?;
            let version = hdr.version;
            if !(16..=20).contains(&version) {
                return Err(PatchErr::Bail);
            }
            let hdr_end = hdr.end.ok_or(PatchErr::Bail)?;
            let tree_at = p.start_versioned(version);

            // TNamed, TAttLine, TAttFill, TAttMarker
            p.copy_versioned(&mut c)?;
            p.copy_versioned(&mut c)?;
            p.copy_versioned(&mut c)?;
            p.copy_versioned(&mut c)?;

            // fEntries, fTotBytes, fZipBytes, fSavedBytes, [fFlushedBytes]
            let _ = (
                c.i64().map_err(|_| PatchErr::Bail)?,
                c.i64().map_err(|_| PatchErr::Bail)?,
                c.i64().map_err(|_| PatchErr::Bail)?,
                c.i64().map_err(|_| PatchErr::Bail)?,
            );
            p.i64(stats.entries);
            p.i64(stats.tot_bytes);
            p.i64(stats.zip_bytes);
            p.i64(stats.saved_bytes);
            if version >= 18 {
                let _ = c.i64().map_err(|_| PatchErr::Bail)?;
                p.i64(stats.flushed_bytes);
            }

            // fWeight (8), fTimerInterval (4), fScanField (4), fUpdate (4), [fDefaultEntryOffsetLen (4)]
            p.copy_bytes(&mut c, if version >= 17 { 24 } else { 20 })?;

            // fNClusterRange (v19+)
            let src_ncr = if version >= 19 {
                let n = c.i32().map_err(|_| PatchErr::Bail)?;
                if n < 0 {
                    return Err(PatchErr::Bail);
                }
                let dst_ncr = i32::try_from(stats.cluster_range_end.len())
                    .map_err(|_| PatchErr::Overflow("fNClusterRange overflows i32".into()))?;
                p.i32(dst_ncr);
                n as usize
            } else {
                0
            };

            // fMaxEntries, fMaxEntryLoop, fMaxVirtualSize, fAutoSave, [fAutoFlush], fEstimate
            p.copy_bytes(&mut c, if version >= 18 { 48 } else { 40 })?;

            // fClusterRangeEnd, fClusterSize (v19+)
            if version >= 19 {
                if c.u8().map_err(|_| PatchErr::Bail)? != 0 {
                    let _ = c.i64_array(src_ncr).map_err(|_| PatchErr::Bail)?;
                }
                if c.u8().map_err(|_| PatchErr::Bail)? != 0 {
                    let _ = c.i64_array(src_ncr).map_err(|_| PatchErr::Bail)?;
                }
                if stats.cluster_range_end.is_empty() {
                    p.u8(0);
                    p.u8(0);
                } else {
                    if stats.cluster_range_end.len() != stats.cluster_size.len() {
                        return Err(PatchErr::Bail);
                    }
                    p.u8(1);
                    for &e in &stats.cluster_range_end {
                        p.i64(e);
                    }
                    p.u8(1);
                    for &s in &stats.cluster_size {
                        p.i64(s);
                    }
                }
            }

            // fIOFeatures (v20+)
            if version >= 20 {
                p.copy_versioned(&mut c)?;
            }

            // fBranches (recursive)
            let mut next_branch_idx = 0usize;
            patch_branch_array(
                &mut c,
                &mut p,
                branch_patches,
                &mut next_branch_idx,
                &stats.leaf_ranges_by_name,
                0,
            )?;
            if next_branch_idx != branch_patches.len() {
                return Err(PatchErr::Bail);
            }

            // fLeaves (rebased references to leaves inside fBranches)
            patch_leaf_array(&mut c, &mut p, None, &stats.leaf_ranges_by_name)?;

            // fAliases (TList*)
            patch_optional_tlist(&mut c, &mut p, 0)?;

            // fIndexValues (TArrayD) & fIndex (TArrayI)
            let n_iv = c.i32().map_err(|_| PatchErr::Bail)?;
            if n_iv < 0 {
                return Err(PatchErr::Bail);
            }
            let iv_bytes_len = (n_iv as usize).checked_mul(8).ok_or(PatchErr::Bail)?;
            let iv_bytes = c.bytes(iv_bytes_len).map_err(|_| PatchErr::Bail)?;
            let n_idx = c.i32().map_err(|_| PatchErr::Bail)?;
            if n_idx < 0 {
                return Err(PatchErr::Bail);
            }
            let idx_bytes_len = (n_idx as usize).checked_mul(4).ok_or(PatchErr::Bail)?;
            let idx_bytes = c.bytes(idx_bytes_len).map_err(|_| PatchErr::Bail)?;
            if stats.multi_input {
                p.i32(0);
                p.i32(0);
            } else {
                p.i32(n_iv);
                p.bytes(iv_bytes);
                p.i32(n_idx);
                p.bytes(idx_bytes);
            }

            // fTreeIndex (TVirtualIndex*)
            match p.read_src_obj_any(&mut c)? {
                SrcObjAny::Null => p.u32(0),
                SrcObjAny::Ref(_) => {
                    if stats.multi_input {
                        p.u32(0);
                    } else {
                        return Err(PatchErr::Bail);
                    }
                }
                SrcObjAny::Object { end, .. } => {
                    if stats.multi_input {
                        c.seek(end).map_err(|_| PatchErr::Bail)?;
                        p.u32(0);
                    } else {
                        return Err(PatchErr::Bail);
                    }
                }
            }

            // fFriends (TList*)
            patch_optional_tlist(&mut c, &mut p, 0)?;

            // fUserInfo (TList*)
            patch_optional_tlist(&mut c, &mut p, 0)?;

            // fBranchRef (TBranchRef* — must be null; non-null carries stale internal basket seeks)
            match p.read_src_obj_any(&mut c)? {
                SrcObjAny::Null => p.u32(0),
                SrcObjAny::Ref(_) | SrcObjAny::Object { .. } => return Err(PatchErr::Bail),
            }

            if c.pos() != hdr_end {
                return Err(PatchErr::Bail);
            }
            p.close_count(tree_at)?;

            if let Some((oend, oat)) = outer_wrap {
                if c.pos() > oend {
                    return Err(PatchErr::Bail);
                }
                // TNtuple / TNtupleD trailing fNvar (i32)
                let rem = oend - c.pos();
                p.copy_bytes(&mut c, rem)?;
                p.close_count(oat)?;
            }

            if !c.at_end() {
                return Err(PatchErr::Bail);
            }
            if p.dst.len() > MAX_OBJECT_SIZE {
                return Err(PatchErr::Overflow(format!(
                    "patched TTree record ({} bytes) exceeds ROOT limit ({MAX_OBJECT_SIZE})",
                    p.dst.len()
                )));
            }
            Ok(p.dst)
        })();

        match res {
            Ok(bytes) => Ok(Some(bytes)),
            Err(PatchErr::Bail) => Ok(None),
            Err(PatchErr::Overflow(msg)) => Err(WriteError::Invalid(msg)),
        }
    }

    /// Attempt to merge a `TTree`/`TNtuple`/`TNtupleD` via schema-agnostic raw basket copying and
    /// structural `TTree` record patching.
    ///
    /// Returns:
    /// - `Ok(Some(()))` when the tree was merged cleanly into `sink`,
    /// - `Ok(None)` when the inputs are ineligible for schema-agnostic fast copy (e.g. compression
    ///   mismatch under `TargetCompression::Fixed`, schema mismatch, external branch files, unsupported
    ///   `fBranchRef`/`fUserInfo` graph), so the caller can fall back to the `TreeWriter` re-encode path,
    /// - `Err(_)` on I/O, corruption, or output limit errors.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_schema_agnostic_tree_merge<I: InputSet + ?Sized, Sink: RawTreeSink>(
        inputs: &I,
        dir_path: &str,
        full_path: &str,
        key_name: &str,
        sources: &[(usize, Key)],
        trees: &[ReadTree],
        options: &MergeOptions,
        eff_compression: Compression,
        sink: &mut Sink,
    ) -> Result<Option<()>> {
        if sources.is_empty() || sources.len() != trees.len() {
            return Ok(None);
        }
        let class_name = sources[0].1.class_name.as_str();
        if !matches!(class_name, "TTree" | "TNtuple" | "TNtupleD") {
            return Ok(None);
        }
        if sources.iter().any(|(_, k)| k.class_name != class_name) {
            return Ok(None);
        }

        let required_codec: Option<CodecFamily> = match options.target_compression {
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

        // 1. Flatten & validate recursive branch hierarchy compatibility across all inputs.
        let Some(base_flat) = flatten_branch_tree(&trees[0]) else {
            return Ok(None);
        };
        let n_branches = base_flat.len();
        let mut aligned: Vec<Vec<&Branch>> = Vec::with_capacity(trees.len());
        aligned.push(base_flat.iter().map(|fb| fb.branch).collect());
        for t in &trees[1..] {
            let Some(other_flat) = flatten_branch_tree(t) else {
                return Ok(None);
            };
            if other_flat.len() != n_branches {
                return Ok(None);
            }
            let by_path: HashMap<&str, &Branch> = other_flat
                .iter()
                .map(|fb| (fb.path_key.as_str(), fb.branch))
                .collect();
            let mut row = Vec::with_capacity(n_branches);
            for fb in &base_flat {
                let Some(&other_b) = by_path.get(fb.path_key.as_str()) else {
                    return Ok(None);
                };
                if !branches_schema_compatible(fb.branch, other_b) {
                    return Ok(None);
                }
                row.push(other_b);
            }
            aligned.push(row);
        }

        // 2. Read input 0 template record and collect bookkeeping extras across all inputs.
        let (template_bytes, template_origin) =
            inputs.with_file(sources[0].0, |f| f.read_object(&sources[0].1))?;
        let mut total_entries = 0i64;
        let mut total_saved = 0i64;
        let mut total_flushed = 0i64;
        let mut branch_elem_max: Vec<Option<i32>> = vec![None; n_branches];
        let mut branch_leaf_ranges: Vec<HashMap<usize, LeafRange>> =
            vec![HashMap::new(); n_branches];
        let mut global_leaf_ranges: HashMap<String, LeafRange> = HashMap::new();

        for (in_idx, ((fi, key), tree)) in sources.iter().zip(trees).enumerate() {
            if tree.entries < 0 {
                return Err(Error::format(
                    key.seek_key,
                    format!(
                        "tree {full_path:?} has negative entry count {}",
                        tree.entries
                    ),
                ));
            }
            total_entries = total_entries.checked_add(tree.entries).ok_or_else(|| {
                Error::Unsupported(format!(
                    "tree {full_path:?}: merged entry count overflows i64"
                ))
            })?;

            let extras_opt = if in_idx == 0 {
                extract_tree_bookkeeping(&template_bytes, template_origin, class_name)?
            } else {
                inputs.with_file(*fi, |f| {
                    let (obj, orig) = f.read_object(key)?;
                    extract_tree_bookkeeping(&obj, orig, class_name)
                })?
            };
            let Some(extras) = extras_opt else {
                return Ok(None);
            };
            if extras.has_external_file {
                return Ok(None);
            }
            total_saved = total_saved.saturating_add(extras.saved_bytes);
            total_flushed = total_flushed.saturating_add(extras.flushed_bytes);

            for (b_idx, fb) in base_flat.iter().enumerate() {
                if let Some(&m) = extras.element_max.get(&fb.path_key) {
                    branch_elem_max[b_idx] =
                        Some(branch_elem_max[b_idx].map_or(m, |prev| prev.max(m)));
                }
                for li in 0..fb.branch.leaves.len() {
                    if let Some(&r) = extras.leaf_ranges.get(&(fb.path_key.clone(), li)) {
                        branch_leaf_ranges[b_idx]
                            .entry(li)
                            .and_modify(|prev| {
                                if let Some(m) = prev.merge(r) {
                                    *prev = m;
                                }
                            })
                            .or_insert(r);
                    }
                }
            }
            for (lname, r) in extras.leaf_ranges_by_name {
                global_leaf_ranges
                    .entry(lname)
                    .and_modify(|prev| {
                        if let Some(m) = prev.merge(r) {
                            *prev = m;
                        }
                    })
                    .or_insert(r);
            }
        }

        let Some((cluster_range_end, cluster_size)) = combine_cluster_ranges(trees) else {
            return Ok(None);
        };

        // 3. Plan on-disk & embedded baskets across all inputs and all recursive branches.
        let mut branch_entries_sum = vec![0i64; n_branches];
        let mut branch_entry_num_sum = vec![0i64; n_branches];
        let mut branch_has_baskets = vec![None::<bool>; n_branches];

        enum PendingItem {
            Disk {
                file_idx: usize,
                branch_idx: usize,
                seek: u64,
                nbytes: usize,
                global_first_entry: u64,
                expected_nev: i64,
                branch_name: String,
                is_variable: bool,
            },
            Embedded(PlannedBasket),
        }

        let mut pending: Vec<PendingItem> = Vec::new();
        let mut global_offset = 0u64;

        for (in_idx, (&(file_idx, _), tree)) in sources.iter().zip(trees).enumerate() {
            let file_compress = if required_codec.is_some() {
                inputs.with_file(file_idx, |f| Ok(f.header().compress))?
            } else {
                0
            };
            let tree_entries_u64 = tree.entries as u64;
            for b_idx in 0..n_branches {
                let branch = aligned[in_idx][b_idx];
                if branch.write_basket < 0 || branch.entries < 0 || branch.entry_number < 0 {
                    return Ok(None);
                }
                branch_entries_sum[b_idx] = branch_entries_sum[b_idx]
                    .checked_add(branch.entries)
                    .ok_or_else(|| {
                    Error::Unsupported(format!(
                        "tree {full_path:?}: branch entry count overflows i64"
                    ))
                })?;
                branch_entry_num_sum[b_idx] = branch_entry_num_sum[b_idx]
                    .checked_add(branch.entry_number)
                    .ok_or_else(|| {
                        Error::Unsupported(format!(
                            "tree {full_path:?}: branch entry number overflows i64"
                        ))
                    })?;

                let wb = branch.write_basket as usize;
                let has_disk = wb > 0;
                let has_emb = !branch.embedded_baskets.is_empty();

                if tree.entries == 0 {
                    if has_disk || has_emb {
                        return Ok(None);
                    }
                    continue;
                }

                if !has_disk && !has_emb {
                    // Container-only parent branch (e.g. split struct container) or basketless empty branch.
                    if branch_has_baskets[b_idx] == Some(true) {
                        return Ok(None);
                    }
                    if branch.branches.is_empty()
                        && (branch.tot_bytes != 0 || branch.zip_bytes != 0)
                    {
                        return Ok(None);
                    }
                    branch_has_baskets[b_idx] = Some(false);
                    continue;
                }

                if branch_has_baskets[b_idx] == Some(false) {
                    return Ok(None);
                }
                branch_has_baskets[b_idx] = Some(true);

                if branch.entries != tree.entries {
                    return Ok(None);
                }

                if has_disk {
                    if let Some(req_codec) = required_codec {
                        if effective_branch_codec(file_compress, branch.compress) != req_codec {
                            return Ok(None);
                        }
                    }
                    if branch.basket_seek.len() < wb
                        || branch.basket_bytes.len() < wb
                        || branch.basket_entry.len() <= wb
                        || branch.basket_entry[0] != 0
                    {
                        return Ok(None);
                    }
                }

                let disk_end_entry = if has_disk { branch.basket_entry[wb] } else { 0 };
                if !has_emb && disk_end_entry != tree.entries {
                    return Ok(None);
                }

                let is_variable = branch.entry_offset_len > 0;
                for bi in 0..wb {
                    let seek = branch.basket_seek[bi];
                    let nbytes = branch.basket_bytes[bi];
                    let first = branch.basket_entry[bi];
                    let next = branch.basket_entry[bi + 1];
                    if seek <= 0 || nbytes <= 0 || first < 0 || next <= first {
                        return Ok(None);
                    }
                    let global_first =
                        global_offset.checked_add(first as u64).ok_or_else(|| {
                            Error::Unsupported(format!(
                                "tree {full_path:?}: merged entry count overflows u64"
                            ))
                        })?;
                    pending.push(PendingItem::Disk {
                        file_idx,
                        branch_idx: b_idx,
                        seek: seek as u64,
                        nbytes: nbytes as usize,
                        global_first_entry: global_first,
                        expected_nev: next - first,
                        branch_name: branch.name.clone(),
                        is_variable,
                    });
                }

                // Materialize any embedded baskets kept inside fBaskets (contiguously from disk_end_entry to tree.entries).
                let mut cursor_entry = disk_end_entry;
                for emb in &branch.embedded_baskets {
                    if emb.first_entry != cursor_entry || emb.nev_buf <= 0 {
                        return Ok(None);
                    }
                    let global_first =
                        global_offset
                            .checked_add(cursor_entry as u64)
                            .ok_or_else(|| {
                                Error::Unsupported(format!(
                                    "tree {full_path:?}: merged entry count overflows u64"
                                ))
                            })?;
                    let Some(mut planned) = materialize_embedded_basket(
                        branch,
                        emb,
                        key_name,
                        global_first,
                        eff_compression,
                    ) else {
                        return Ok(None);
                    };
                    if let PlannedBasket::Embedded {
                        ref mut branch_idx, ..
                    } = planned
                    {
                        *branch_idx = b_idx;
                    }
                    pending.push(PendingItem::Embedded(planned));
                    cursor_entry = cursor_entry
                        .checked_add(i64::from(emb.nev_buf))
                        .ok_or_else(|| {
                            Error::Unsupported(format!(
                                "tree {full_path:?}: embedded basket entry count overflows i64"
                            ))
                        })?;
                }
                if cursor_entry != tree.entries {
                    return Ok(None);
                }
            }
            global_offset = global_offset.checked_add(tree_entries_u64).ok_or_else(|| {
                Error::Unsupported(format!(
                    "tree {full_path:?}: merged entry count overflows u64"
                ))
            })?;
        }

        // 4. Deterministic zero-gap preflight header probe for every on-disk basket.
        let mut per_file: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (pos, item) in pending.iter().enumerate() {
            if let PendingItem::Disk { file_idx, .. } = item {
                per_file.entry(*file_idx).or_default().push(pos);
            }
        }
        let mut resolved: Vec<Option<PlannedBasket>> = (0..pending.len()).map(|_| None).collect();
        for (pos, item) in pending.iter_mut().enumerate() {
            if let PendingItem::Embedded(_) = item {
                // Move out into resolved below after disk preflight; mark via placeholder swap.
                let placeholder = PendingItem::Disk {
                    file_idx: 0,
                    branch_idx: 0,
                    seek: 0,
                    nbytes: 0,
                    global_first_entry: 0,
                    expected_nev: 0,
                    branch_name: String::new(),
                    is_variable: false,
                };
                if let PendingItem::Embedded(pb) = std::mem::replace(item, placeholder) {
                    resolved[pos] = Some(pb);
                }
            }
        }

        for (&file_idx, positions) in &per_file {
            let ok = inputs.with_file(file_idx, |file| {
                for chunk in positions.chunks(PREFLIGHT_BASKET_BATCH) {
                    let spans: Vec<(u64, u64)> = chunk
                        .iter()
                        .map(|&p| match &pending[p] {
                            PendingItem::Disk { seek, nbytes, .. } => {
                                (*seek, (*nbytes).min(BASKET_HEADER_PROBE) as u64)
                            }
                            PendingItem::Embedded(_) => unreachable!(),
                        })
                        .collect();
                    let probes = read_spans_zero_gap(file, &spans)?;
                    for (&p, probe) in chunk.iter().zip(probes) {
                        let PendingItem::Disk {
                            branch_idx,
                            seek,
                            nbytes,
                            global_first_entry,
                            expected_nev,
                            ref branch_name,
                            is_variable,
                            ..
                        } = pending[p]
                        else {
                            unreachable!();
                        };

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
                            || src_key.name != *branch_name
                        {
                            return Ok(false);
                        }
                        let (
                            Ok(tb_ver),
                            Ok(buf_size),
                            Ok(nev_buf_size),
                            Ok(nev_buf),
                            Ok(src_last),
                            Ok(flag),
                        ) = (c.u16(), c.i32(), c.i32(), c.i32(), c.i32(), c.u8())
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
                        let Some(src_data_len) = usize::try_from(src_last)
                            .ok()
                            .and_then(|l| l.checked_sub(src_kl))
                        else {
                            return Ok(false);
                        };
                        if src_data_len > obj_len {
                            return Ok(false);
                        }

                        let tb_title = src_key.title.clone();
                        let dst_kl = dst_basket_key_len(branch_name, &tb_title);
                        if dst_kl > i16::MAX as usize {
                            return Ok(false);
                        }
                        let dst_last = if is_variable {
                            if src_kl != dst_kl {
                                return Ok(false);
                            }
                            src_last as usize
                        } else {
                            if src_data_len != obj_len || src_data_len % (nev_buf as usize) != 0 {
                                return Ok(false);
                            }
                            let Some(l) = dst_kl.checked_add(src_data_len) else {
                                return Ok(false);
                            };
                            l
                        };

                        let is_compressed = payload_len < obj_len;
                        match required_codec {
                            Some(CodecFamily::None) => {
                                if is_compressed {
                                    return Ok(false);
                                }
                            }
                            Some(CodecFamily::Zlib | CodecFamily::Lz4 | CodecFamily::Zstd)
                            | None => {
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
                                        let full_payload =
                                            file.read(seek + src_kl as u64, payload_len)?;
                                        if !verify_compressed_blocks(
                                            &full_payload,
                                            obj_len,
                                            required_codec,
                                        ) {
                                            return Ok(false);
                                        }
                                    } else {
                                        return Ok(false);
                                    }
                                }
                            }
                            _ => return Ok(false),
                        }

                        let buffer_size = if buf_size > 0 {
                            buf_size as usize
                        } else {
                            DEFAULT_BASKET_SIZE
                        };
                        resolved[p] = Some(PlannedBasket::OnDisk {
                            file_idx,
                            branch_idx,
                            branch_name: branch_name.clone(),
                            tb_title,
                            seek,
                            nbytes,
                            src_key_len: src_kl,
                            obj_len,
                            dst_last,
                            buffer_size,
                            nev_buf_size,
                            nev_buf: nev_buf as usize,
                            global_first_entry,
                        });
                    }
                }
                Ok(true)
            })?;
            if !ok {
                return Ok(None);
            }
        }

        let mut plan = Vec::with_capacity(resolved.len());
        for item in resolved {
            let Some(pb) = item else {
                return Ok(None);
            };
            plan.push(pb);
        }

        // 5. Dry-run structural patch check BEFORE writing any baskets to `sink` so any unsupported
        //    trailing field (`fBranchRef`, complex `fUserInfo`, etc.) bails cleanly with zero side effects!
        let mut dry_patches: Vec<PatchedBranchData> = (0..n_branches)
            .map(|b_idx| PatchedBranchData {
                entries: branch_entries_sum[b_idx],
                entry_number: branch_entry_num_sum[b_idx],
                tot_bytes: 0,
                zip_bytes: 0,
                baskets: Vec::new(),
                element_max: branch_elem_max[b_idx],
                leaf_ranges: branch_leaf_ranges[b_idx].clone(),
            })
            .collect();
        for pb in &plan {
            let (b_idx, nbytes, obj_len, first_entry) = match pb {
                PlannedBasket::OnDisk {
                    branch_idx,
                    nbytes,
                    obj_len,
                    global_first_entry,
                    ..
                } => (*branch_idx, *nbytes, *obj_len, *global_first_entry),
                PlannedBasket::Embedded {
                    branch_idx,
                    payload,
                    obj_len,
                    global_first_entry,
                    ..
                } => (*branch_idx, payload.len(), *obj_len, *global_first_entry),
            };
            dry_patches[b_idx].baskets.push(PlacedRawBasket {
                seek: 100,
                nbytes,
                tot_bytes: obj_len,
                first_entry,
            });
        }
        let dry_stats = PatchedTreeStats {
            entries: total_entries,
            tot_bytes: 0,
            zip_bytes: 0,
            saved_bytes: total_saved,
            flushed_bytes: total_flushed,
            cluster_range_end: cluster_range_end.clone(),
            cluster_size: cluster_size.clone(),
            multi_input: sources.len() > 1,
            leaf_ranges_by_name: global_leaf_ranges.clone(),
        };
        if patch_tree_record(
            class_name,
            &template_bytes,
            template_origin,
            template_origin as usize,
            &dry_stats,
            &dry_patches,
        )
        .map_err(map_write_err)?
        .is_none()
        {
            return Ok(None);
        }

        // 6. Stream baskets to `sink` in bounded coalesced read chunks per file (no decompression/recompression).
        let pdir = sink.dir_seek(dir_path)?;
        let mut placed_by_branch: Vec<Vec<PlacedRawBasket>> = vec![Vec::new(); n_branches];
        let mut cursor = 0usize;
        while cursor < plan.len() {
            match &plan[cursor] {
                PlannedBasket::Embedded {
                    branch_idx,
                    branch_name,
                    tb_title,
                    buffer_size,
                    nev_buf_size,
                    nev_buf,
                    global_first_entry,
                    obj_len,
                    dst_last,
                    payload,
                } => {
                    let cycle = placed_by_branch[*branch_idx].len().min(i16::MAX as usize) as i16;
                    let placed = sink.write_raw_basket_payload(
                        branch_name,
                        tb_title,
                        pdir,
                        cycle,
                        *buffer_size,
                        *nev_buf_size,
                        *nev_buf,
                        *global_first_entry,
                        *obj_len,
                        *dst_last,
                        payload,
                    )?;
                    placed_by_branch[*branch_idx].push(placed);
                    cursor += 1;
                }
                PlannedBasket::OnDisk { file_idx, .. } => {
                    let cur_file = *file_idx;
                    let mut batch_end = cursor;
                    let mut budget = 0usize;
                    while batch_end < plan.len() {
                        let PlannedBasket::OnDisk {
                            file_idx: f2,
                            nbytes,
                            ..
                        } = &plan[batch_end]
                        else {
                            break;
                        };
                        if *f2 != cur_file {
                            break;
                        }
                        if batch_end > cursor
                            && budget.saturating_add(*nbytes) > FAST_COPY_READ_BUDGET
                        {
                            break;
                        }
                        budget = budget.saturating_add(*nbytes);
                        batch_end += 1;
                    }
                    let spans: Vec<(u64, u64)> = plan[cursor..batch_end]
                        .iter()
                        .map(|pb| match pb {
                            PlannedBasket::OnDisk { seek, nbytes, .. } => (*seek, *nbytes as u64),
                            PlannedBasket::Embedded { .. } => unreachable!(),
                        })
                        .collect();
                    inputs.with_file(cur_file, |file| {
                        let raws = file.read_span_slices(&spans)?;
                        for (pb, raw) in plan[cursor..batch_end].iter().zip(raws) {
                            let PlannedBasket::OnDisk {
                                branch_idx,
                                branch_name,
                                tb_title,
                                seek,
                                src_key_len,
                                obj_len,
                                dst_last,
                                buffer_size,
                                nev_buf_size,
                                nev_buf,
                                global_first_entry,
                                ..
                            } = pb
                            else {
                                unreachable!();
                            };
                            let payload = raw.as_slice().get(*src_key_len..).ok_or_else(|| {
                                Error::format(
                                    *seek,
                                    "raw basket shorter than its key header during fast copy",
                                )
                            })?;
                            let cycle =
                                placed_by_branch[*branch_idx].len().min(i16::MAX as usize) as i16;
                            let placed = sink.write_raw_basket_payload(
                                branch_name,
                                tb_title,
                                pdir,
                                cycle,
                                *buffer_size,
                                *nev_buf_size,
                                *nev_buf,
                                *global_first_entry,
                                *obj_len,
                                *dst_last,
                                payload,
                            )?;
                            placed_by_branch[*branch_idx].push(placed);
                        }
                        Ok(())
                    })?;
                    cursor = batch_end;
                }
            }
        }

        // 7. Build final PatchedBranchData & PatchedTreeStats and emit the patched TTree record.
        let mut tree_tot_bytes = 0i64;
        let mut tree_zip_bytes = 0i64;
        let mut branch_patches = Vec::with_capacity(n_branches);
        for b_idx in 0..n_branches {
            let baskets = std::mem::take(&mut placed_by_branch[b_idx]);
            let b_tot: i64 = baskets
                .iter()
                .fold(0i64, |acc, bk| acc.saturating_add(bk.tot_bytes as i64));
            let b_zip: i64 = baskets
                .iter()
                .fold(0i64, |acc, bk| acc.saturating_add(bk.nbytes as i64));
            tree_tot_bytes = tree_tot_bytes.saturating_add(b_tot);
            tree_zip_bytes = tree_zip_bytes.saturating_add(b_zip);
            branch_patches.push(PatchedBranchData {
                entries: branch_entries_sum[b_idx],
                entry_number: branch_entry_num_sum[b_idx],
                tot_bytes: b_tot,
                zip_bytes: b_zip,
                baskets,
                element_max: branch_elem_max[b_idx],
                leaf_ranges: std::mem::take(&mut branch_leaf_ranges[b_idx]),
            });
        }
        let final_stats = PatchedTreeStats {
            entries: total_entries,
            tot_bytes: tree_tot_bytes,
            zip_bytes: tree_zip_bytes,
            saved_bytes: total_saved,
            flushed_bytes: total_flushed,
            cluster_range_end,
            cluster_size,
            multi_input: sources.len() > 1,
            leaf_ranges_by_name: global_leaf_ranges,
        };
        let tree_title = trees[0].title.clone();
        sink.add_raw_object(dir_path, class_name, key_name, &tree_title, |dst_origin| {
            patch_tree_record(
                class_name,
                &template_bytes,
                template_origin,
                dst_origin,
                &final_stats,
                &branch_patches,
            )?
            .ok_or_else(|| {
                WriteError::Invalid(format!(
                    "tree {full_path:?}: failed to patch template record"
                ))
            })
        })?;

        Ok(Some(()))
    }
}

#[cfg(test)]
mod tests {
    use super::schema_agnostic_tree::*;
    use super::*;
    use crate::source::MemorySource;
    use crate::write::{Directory, Options, Tree as WriteTree};

    /// Minimal pure-Rust 64-bit ROOT `TFile` sink implementing [`RawTreeSink`] for end-to-end
    /// unit testing of the F2 schema-agnostic `TTree` fast-copy engine and ROOT 6.38 verification.
    struct TestRawFileSink {
        buf: Vec<u8>,
        file_name: String,
        compression: Compression,
        keys: Vec<Vec<u8>>,
        streamer_info: Option<(Vec<u8>, usize)>,
        baskets_written: usize,
    }

    impl TestRawFileSink {
        fn new(file_name: &str, compression: Compression) -> Self {
            fn tstr_len(s: &str) -> usize {
                s.len() + if s.len() < 255 { 1 } else { 5 }
            }
            let top_kl = 26 + tstr_len("TFile") + tstr_len(file_name) + tstr_len("");
            let top_names_len = tstr_len(file_name) + tstr_len("");
            let dir_rec_len = 60usize; // TDirectory v5/v1005
            let top_nbytes = top_kl + top_names_len + dir_rec_len;
            let mut buf = vec![0u8; 100 + top_nbytes];
            // Fill minimal 32-bit top TKey at offset 100
            let mut kh = Vec::with_capacity(top_kl);
            kh.extend_from_slice(&(top_nbytes as i32).to_be_bytes());
            kh.extend_from_slice(&4i16.to_be_bytes());
            kh.extend_from_slice(&((top_names_len + dir_rec_len) as i32).to_be_bytes());
            kh.extend_from_slice(&0x6000_0000u32.to_be_bytes()); // datime
            kh.extend_from_slice(&(top_kl as i16).to_be_bytes());
            kh.extend_from_slice(&1i16.to_be_bytes());
            kh.extend_from_slice(&100i32.to_be_bytes());
            kh.extend_from_slice(&0i32.to_be_bytes());
            Self::push_tstr(&mut kh, "TFile");
            Self::push_tstr(&mut kh, file_name);
            Self::push_tstr(&mut kh, "");
            assert_eq!(kh.len(), top_kl);
            buf[100..100 + top_kl].copy_from_slice(&kh);
            let mut tn = Vec::new();
            Self::push_tstr(&mut tn, file_name);
            Self::push_tstr(&mut tn, "");
            buf[100 + top_kl..100 + top_kl + tn.len()].copy_from_slice(&tn);
            TestRawFileSink {
                buf,
                file_name: file_name.to_string(),
                compression,
                keys: Vec::new(),
                streamer_info: None,
                baskets_written: 0,
            }
        }

        fn push_tstr(out: &mut Vec<u8>, s: &str) {
            let b = s.as_bytes();
            if b.len() < 255 {
                out.push(b.len() as u8);
            } else {
                out.push(255);
                out.extend_from_slice(&(b.len() as i32).to_be_bytes());
            }
            out.extend_from_slice(b);
        }

        fn tstr_len(s: &str) -> usize {
            s.len() + if s.len() < 255 { 1 } else { 5 }
        }

        #[allow(clippy::too_many_arguments)]
        fn key_hdr(
            large: bool,
            nbytes: usize,
            objlen: usize,
            cycle: i16,
            seek: u64,
            pdir: u64,
            class: &str,
            name: &str,
            title: &str,
        ) -> Vec<u8> {
            let fixed = if large { 34 } else { 26 };
            let kl = fixed + Self::tstr_len(class) + Self::tstr_len(name) + Self::tstr_len(title);
            let mut h = Vec::with_capacity(kl);
            h.extend_from_slice(&(nbytes as i32).to_be_bytes());
            h.extend_from_slice(&(if large { 1004i16 } else { 4i16 }).to_be_bytes());
            h.extend_from_slice(&(objlen as i32).to_be_bytes());
            h.extend_from_slice(&0x6000_0000u32.to_be_bytes());
            h.extend_from_slice(&(kl as i16).to_be_bytes());
            h.extend_from_slice(&cycle.to_be_bytes());
            if large {
                h.extend_from_slice(&(seek as i64).to_be_bytes());
                h.extend_from_slice(&(pdir as i64).to_be_bytes());
            } else {
                h.extend_from_slice(&(seek as i32).to_be_bytes());
                h.extend_from_slice(&(pdir as i32).to_be_bytes());
            }
            Self::push_tstr(&mut h, class);
            Self::push_tstr(&mut h, name);
            Self::push_tstr(&mut h, title);
            debug_assert_eq!(h.len(), kl);
            h
        }

        fn finish(mut self) -> Vec<u8> {
            // 1. Write KeysList
            let seek_keys = self.buf.len() as u64;
            let mut kl_body = Vec::new();
            kl_body.extend_from_slice(&(self.keys.len() as i32).to_be_bytes());
            for k in &self.keys {
                kl_body.extend_from_slice(k);
            }
            let kl_hdr_len =
                34 + Self::tstr_len("TFile") + Self::tstr_len(&self.file_name) + Self::tstr_len("");
            let nbytes_keys = kl_hdr_len + kl_body.len();
            let kl_hdr = Self::key_hdr(
                true,
                nbytes_keys,
                kl_body.len(),
                1,
                seek_keys,
                100,
                "TFile",
                &self.file_name,
                "",
            );
            self.buf.extend_from_slice(&kl_hdr);
            self.buf.extend_from_slice(&kl_body);

            // 2. Write StreamerInfo (matching source origin key_len so internal class tags stay valid!)
            let (seek_info, nbytes_info) =
                if let Some((si_data, si_origin)) = self.streamer_info.take() {
                    let si_large = si_origin == 72;
                    let si_kl = (if si_large { 34 } else { 26 })
                        + Self::tstr_len("TList")
                        + Self::tstr_len("StreamerInfo")
                        + Self::tstr_len("Doubly linked list");
                    assert_eq!(
                        si_kl, si_origin,
                        "StreamerInfo key_len must match source origin"
                    );
                    let seek = self.buf.len() as u64;
                    let packed = crate::write::compress::pack(
                        &si_data,
                        self.compression,
                        crate::write::compress::COMPRESS_ABOVE,
                    );
                    let nbytes = si_kl + packed.len();
                    let hdr = Self::key_hdr(
                        si_large,
                        nbytes,
                        si_data.len(),
                        1,
                        seek,
                        100,
                        "TList",
                        "StreamerInfo",
                        "Doubly linked list",
                    );
                    self.buf.extend_from_slice(&hdr);
                    self.buf.extend_from_slice(&packed);
                    (seek, nbytes as u32)
                } else {
                    (0u64, 0u32)
                };

            // 3. Write FreeSegments
            let seek_free = self.buf.len() as u64;
            let free_kl =
                34 + Self::tstr_len("TFile") + Self::tstr_len(&self.file_name) + Self::tstr_len("");
            let mut free_body = Vec::new();
            let end = seek_free + (free_kl + 18) as u64;
            free_body.extend_from_slice(&1001i16.to_be_bytes());
            free_body.extend_from_slice(&(end as i64).to_be_bytes());
            free_body.extend_from_slice(&2_000_000_000i64.to_be_bytes());
            let nbytes_free = free_kl + free_body.len();
            let free_hdr = Self::key_hdr(
                true,
                nbytes_free,
                free_body.len(),
                1,
                seek_free,
                100,
                "TFile",
                &self.file_name,
                "",
            );
            self.buf.extend_from_slice(&free_hdr);
            self.buf.extend_from_slice(&free_body);
            let actual_end = self.buf.len() as u64;
            assert_eq!(actual_end, end);

            // 4. Patch top TDirectory record (v1005 64-bit, 60 bytes)
            let top_kl =
                26 + Self::tstr_len("TFile") + Self::tstr_len(&self.file_name) + Self::tstr_len("");
            let top_names_len = Self::tstr_len(&self.file_name) + Self::tstr_len("");
            let nbytes_name = top_kl + top_names_len;
            let mut dir = Vec::with_capacity(60);
            dir.extend_from_slice(&1005i16.to_be_bytes()); // v1005 (64-bit)
            dir.extend_from_slice(&0x6000_0000u32.to_be_bytes());
            dir.extend_from_slice(&0x6000_0000u32.to_be_bytes());
            dir.extend_from_slice(&(nbytes_keys as i32).to_be_bytes());
            dir.extend_from_slice(&(nbytes_name as i32).to_be_bytes());
            dir.extend_from_slice(&100i64.to_be_bytes()); // fSeekDir
            dir.extend_from_slice(&0i64.to_be_bytes()); // fSeekParent
            dir.extend_from_slice(&(seek_keys as i64).to_be_bytes()); // fSeekKeys
            dir.extend_from_slice(&1i16.to_be_bytes()); // TUUID version
            dir.extend_from_slice(&[0x42u8; 16]);
            assert_eq!(dir.len(), 60);
            self.buf[100 + nbytes_name..100 + nbytes_name + 60].copy_from_slice(&dir);

            // 5. Patch 100-byte TFile header (64-bit fVersion = 1_638_04)
            let mut fh = vec![0u8; 100];
            fh[0..4].copy_from_slice(b"root");
            fh[4..8].copy_from_slice(&(1_000_000 + 63804i32).to_be_bytes());
            fh[8..12].copy_from_slice(&100u32.to_be_bytes());
            fh[12..20].copy_from_slice(&actual_end.to_be_bytes());
            fh[20..28].copy_from_slice(&seek_free.to_be_bytes());
            fh[28..32].copy_from_slice(&(nbytes_free as u32).to_be_bytes());
            fh[32..36].copy_from_slice(&1u32.to_be_bytes()); // nfree
            fh[36..40].copy_from_slice(&(nbytes_name as u32).to_be_bytes());
            fh[40] = 8; // units
            let comp = self.compression.effective_setting().unwrap() as u32;
            fh[41..45].copy_from_slice(&comp.to_be_bytes());
            fh[45..53].copy_from_slice(&seek_info.to_be_bytes());
            fh[53..57].copy_from_slice(&nbytes_info.to_be_bytes());
            fh[57..59].copy_from_slice(&1i16.to_be_bytes()); // UUID version
            fh[59..75].copy_from_slice(&[0x42u8; 16]);
            self.buf[0..100].copy_from_slice(&fh);
            self.buf
        }
    }

    impl RawTreeSink for TestRawFileSink {
        fn dir_seek(&mut self, dir: &str) -> Result<u64> {
            assert!(
                dir.is_empty(),
                "TestRawFileSink only supports root directory"
            );
            Ok(100)
        }

        fn merge_streamer_infos(&mut self, data: &[u8], origin: usize) -> Result<()> {
            if self.streamer_info.is_none() {
                self.streamer_info = Some((data.to_vec(), origin));
            }
            Ok(())
        }

        fn write_raw_basket_payload(
            &mut self,
            branch: &str,
            tree: &str,
            pdir: u64,
            cycle: i16,
            buffer_size: usize,
            nev_buf_size: i32,
            nev_buf: usize,
            first_entry: u64,
            obj_len: usize,
            last: usize,
            raw_payload: &[u8],
        ) -> Result<PlacedRawBasket> {
            let kl = dst_basket_key_len(branch, tree);
            let nbytes = kl + raw_payload.len();
            let seek = self.buf.len() as u64;
            let mut h = Vec::with_capacity(kl);
            h.extend_from_slice(&(nbytes as i32).to_be_bytes());
            h.extend_from_slice(&1004i16.to_be_bytes());
            h.extend_from_slice(&(obj_len as i32).to_be_bytes());
            h.extend_from_slice(&0x6000_0000u32.to_be_bytes());
            h.extend_from_slice(&(kl as i16).to_be_bytes());
            h.extend_from_slice(&cycle.to_be_bytes());
            h.extend_from_slice(&(seek as i64).to_be_bytes());
            h.extend_from_slice(&(pdir as i64).to_be_bytes());
            Self::push_tstr(&mut h, "TBasket");
            Self::push_tstr(&mut h, branch);
            Self::push_tstr(&mut h, tree);
            // 19-byte TBasket v3 header
            h.extend_from_slice(&3u16.to_be_bytes());
            h.extend_from_slice(&(buffer_size as i32).to_be_bytes());
            h.extend_from_slice(&nev_buf_size.to_be_bytes());
            h.extend_from_slice(&(nev_buf as i32).to_be_bytes());
            h.extend_from_slice(&(last as i32).to_be_bytes());
            h.push(0u8);
            assert_eq!(h.len(), kl);
            self.buf.extend_from_slice(&h);
            self.buf.extend_from_slice(raw_payload);
            self.baskets_written += 1;
            Ok(PlacedRawBasket {
                seek,
                nbytes,
                tot_bytes: kl + obj_len,
                first_entry,
            })
        }

        fn add_raw_object(
            &mut self,
            dir: &str,
            class: &str,
            name: &str,
            title: &str,
            build_record: impl FnOnce(usize) -> std::result::Result<Vec<u8>, WriteError>,
        ) -> Result<()> {
            assert!(dir.is_empty());
            let kl = 34 + Self::tstr_len(class) + Self::tstr_len(name) + Self::tstr_len(title);
            let record = build_record(kl).map_err(map_write_err)?;
            let packed = crate::write::compress::pack(
                &record,
                self.compression,
                crate::write::compress::COMPRESS_ABOVE,
            );
            let nbytes = kl + packed.len();
            let seek = self.buf.len() as u64;
            let hdr = Self::key_hdr(true, nbytes, record.len(), 1, seek, 100, class, name, title);
            self.buf.extend_from_slice(&hdr);
            self.buf.extend_from_slice(&packed);
            self.keys.push(hdr);
            Ok(())
        }
    }

    fn fixture_rf(name: &str) -> RootFile<LocalFile> {
        let p = format!("{}/tests/vectors/{name}", env!("CARGO_MANIFEST_DIR"));
        RootFile::open(LocalFile::open(&p).unwrap()).unwrap()
    }

    #[test]
    fn f2_schema_agnostic_merge_tree_v05_nested_vectors_split_structs_and_packed_floats() {
        let f1 = fixture_rf("tree_v05.root");
        let f2 = fixture_rf("tree_v05.root");
        let k1 = f1.key("Events").unwrap().clone();
        let k2 = f2.key("Events").unwrap().clone();
        let t1 = f1.tree("Events").unwrap();
        let t2 = f2.tree("Events").unwrap();
        let orig_n = t1.entries;

        let files = [f1, f2];
        let mut sink = TestRawFileSink::new("v05_merged.root", Compression::Zstd(1));
        merge_input_streamer_infos(files.as_slice(), &mut sink).unwrap();
        let merged = try_schema_agnostic_tree_merge(
            files.as_slice(),
            "",
            "Events",
            "Events",
            &[(0, k1), (1, k2)],
            &[t1, t2],
            &MergeOptions::default(),
            Compression::Zstd(1),
            &mut sink,
        )
        .unwrap();
        assert!(
            merged.is_some(),
            "tree_v05.root must merge via F2 schema-agnostic fast copy"
        );

        let out = RootFile::open(MemorySource(sink.finish())).unwrap();
        let ot = out.tree("Events").unwrap();
        assert_eq!(ot.entries, orig_n * 2);

        // Verify EVERY leaf-bearing branch in tree_v05.root (including nested vectors, split structs,
        // strings, and packed floats) reads back exact duplicated bytes across both halves!
        fn check_branches(
            f0: &RootFile<LocalFile>,
            out: &RootFile<MemorySource>,
            orig_bs: &[Branch],
            merged_bs: &[Branch],
            orig_n: i64,
            checked: &mut usize,
        ) {
            assert_eq!(orig_bs.len(), merged_bs.len());
            for (ob, mb) in orig_bs.iter().zip(merged_bs) {
                assert_eq!(ob.name, mb.name);
                if ob.write_basket > 0 || !ob.embedded_baskets.is_empty() {
                    assert_eq!(mb.entries, orig_n * 2, "branch {}", ob.name);
                    for i in 0..orig_n {
                        let orig_bytes = f0.read_entry(ob, i).unwrap();
                        assert_eq!(
                            out.read_entry(mb, i).unwrap(),
                            orig_bytes,
                            "branch {} entry {i}",
                            ob.name
                        );
                        assert_eq!(
                            out.read_entry(mb, orig_n + i).unwrap(),
                            orig_bytes,
                            "branch {} entry {}",
                            ob.name,
                            orig_n + i
                        );
                    }
                    *checked += 1;
                }
                check_branches(f0, out, &ob.branches, &mb.branches, orig_n, checked);
            }
        }
        let orig_t = files[0].tree("Events").unwrap();
        let mut checked = 0usize;
        check_branches(
            &files[0],
            &out,
            &orig_t.branches,
            &ot.branches,
            orig_n,
            &mut checked,
        );
        assert!(
            checked >= 10,
            "expected >= 10 data-bearing branches checked, got {checked}"
        );
    }

    #[test]
    fn f2_schema_agnostic_merge_embedded_baskets_and_origin_rebase() {
        let f1 = fixture_rf("embedded_basket.root");
        let f2 = fixture_rf("embedded_basket.root");
        let k1 = f1.key("Events").unwrap().clone();
        let k2 = f2.key("Events").unwrap().clone();
        let t1 = f1.tree("Events").unwrap();
        let t2 = f2.tree("Events").unwrap();
        assert!(
            t1.branches.iter().any(|b| !b.embedded_baskets.is_empty()),
            "fixture must carry embedded baskets"
        );
        let orig_n = t1.entries;
        let orig_branches: Vec<String> = t1.branches.iter().map(|b| b.name.clone()).collect();

        let files = [f1, f2];
        let mut sink = TestRawFileSink::new("emb_merged.root", Compression::None);
        merge_input_streamer_infos(files.as_slice(), &mut sink).unwrap();
        let merged = try_schema_agnostic_tree_merge(
            files.as_slice(),
            "",
            "Events",
            "Events",
            &[(0, k1.clone()), (1, k2)],
            &[t1, t2],
            &MergeOptions::default(),
            Compression::None,
            &mut sink,
        )
        .unwrap();
        assert!(
            merged.is_some(),
            "embedded_basket.root must merge via F2 materializing embedded baskets"
        );

        let out = RootFile::open(MemorySource(sink.finish())).unwrap();
        let ot = out.tree("Events").unwrap();
        assert_eq!(ot.entries, orig_n * 2);
        let orig_t = files[0].tree("Events").unwrap();
        for bname in &orig_branches {
            let ob = orig_t.branch(bname).unwrap();
            let mb = ot.branch(bname).unwrap();
            assert!(
                mb.embedded_baskets.is_empty(),
                "branch {bname} must have cleared fBaskets"
            );
            assert!(
                mb.write_basket >= 2,
                "branch {bname} must have materialized baskets on disk"
            );
            for i in 0..orig_n {
                let raw = files[0].read_entry(ob, i).unwrap();
                assert_eq!(out.read_entry(mb, i).unwrap(), raw, "{bname}[{i}]");
                assert_eq!(
                    out.read_entry(mb, orig_n + i).unwrap(),
                    raw,
                    "{bname}[{}]",
                    orig_n + i
                );
            }
        }

        // Explicitly verify origin rebasing (+8 bytes: 32-bit -> 64-bit TKey) & truncated template bailout.
        let (raw_rec, src_orig) = files[0].read_object(&k1).unwrap();
        let zero_branch = |e: i64| PatchedBranchData {
            entries: e,
            entry_number: e,
            tot_bytes: 0,
            zip_bytes: 0,
            baskets: Vec::new(),
            element_max: None,
            leaf_ranges: HashMap::new(),
        };
        let stats = PatchedTreeStats {
            entries: 0,
            tot_bytes: 0,
            zip_bytes: 0,
            saved_bytes: 0,
            flushed_bytes: 0,
            cluster_range_end: Vec::new(),
            cluster_size: Vec::new(),
            multi_input: true,
            leaf_ranges_by_name: HashMap::new(),
        };
        let n_b = files[0].tree("Events").unwrap().branches.len();
        let bpatches: Vec<_> = (0..n_b).map(|_| zero_branch(0)).collect();
        let shifted_orig = (src_orig as usize) + 8;
        let rebased =
            patch_tree_record("TTree", &raw_rec, src_orig, shifted_orig, &stats, &bpatches)
                .unwrap()
                .expect("origin-shifted rebase must succeed");
        let parsed = crate::tree::parse_tree(&rebased, shifted_orig as u64).unwrap();
        assert_eq!(parsed.branches.len(), n_b);

        // Truncated template must bail cleanly without panicking.
        for cut in [0, 4, 10, raw_rec.len() / 2, raw_rec.len() - 1] {
            let res = patch_tree_record(
                "TTree",
                &raw_rec[..cut],
                src_orig,
                shifted_orig,
                &stats,
                &bpatches,
            );
            assert!(
                matches!(res, Ok(None)),
                "truncated len {cut} must cleanly bail"
            );
        }
    }

    #[test]
    fn f2_schema_agnostic_compatibility_reordered_branches_and_cluster_ranges() {
        // 1. Reordered branches + counted-array counter leaf fMaximum update across inputs
        let make =
            |order_ab: bool, n_vals: Vec<i32>, pt_rows: Vec<Vec<f32>>| -> RootFile<MemorySource> {
                let mut d = Directory::new();
                let c_n = ("n".to_string(), Column::I32(n_vals));
                let c_pt = ("pt".to_string(), Column::counted_f32("n", pt_rows));
                let c_x = ("x".to_string(), Column::F64(vec![1.0; c_n.1.len()]));
                let cols = if order_ab {
                    vec![c_n, c_pt, c_x]
                } else {
                    vec![c_x, c_n, c_pt]
                };
                d.add_tree(WriteTree::new("T", cols)).unwrap();
                RootFile::open(MemorySource(
                    d.to_bytes("in.root", &Options::default()).unwrap(),
                ))
                .unwrap()
            };
        let f1 = make(true, vec![2, 1], vec![vec![1.0, 2.0], vec![3.0]]);
        let f2 = make(false, vec![4], vec![vec![4.0, 5.0, 6.0, 7.0]]);
        let k1 = f1.key("T").unwrap().clone();
        let k2 = f2.key("T").unwrap().clone();
        let t1 = f1.tree("T").unwrap();
        let t2 = f2.tree("T").unwrap();
        let files = [f1, f2];
        let mut sink = TestRawFileSink::new("reord.root", Compression::None);
        merge_input_streamer_infos(files.as_slice(), &mut sink).unwrap();
        assert!(try_schema_agnostic_tree_merge(
            files.as_slice(),
            "",
            "T",
            "T",
            &[(0, k1), (1, k2)],
            &[t1, t2],
            &MergeOptions::default(),
            Compression::None,
            &mut sink,
        )
        .unwrap()
        .is_some());

        let out = RootFile::open(MemorySource(sink.finish())).unwrap();
        let ot = out.tree("T").unwrap();
        assert_eq!(ot.entries, 3);
        let pts = out.read_range(ot.branch("pt").unwrap(), 0, 3).unwrap();
        assert_eq!(pts.counts.as_deref(), Some(&[2usize, 1, 4][..]));
        assert_eq!(
            pts.to_f32_vec().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        );
        // Confirm TLeafI::fMaximum on counter branch `n` was raised to max(2, 4) = 4!
        let mut cset = HashSet::new();
        cset.insert("n");
        let maxima =
            extract_counter_maxima_from_tree_record(&out, out.key("T").unwrap(), &cset).unwrap();
        assert_eq!(maxima.get("n").copied(), Some(4));

        // 2. Incompatible leaf type must return Ok(None) with ZERO baskets written
        let mut d_bad = Directory::new();
        d_bad
            .add_tree(WriteTree::new(
                "T",
                vec![
                    ("n".into(), Column::I64(vec![1])), // I64 vs I32 mismatch
                    ("pt".into(), Column::counted_f32("n", vec![vec![9.0]])),
                    ("x".into(), Column::F64(vec![2.0])),
                ],
            ))
            .unwrap();
        let f_bad = RootFile::open(MemorySource(
            d_bad.to_bytes("bad.root", &Options::default()).unwrap(),
        ))
        .unwrap();
        let kb = f_bad.key("T").unwrap().clone();
        let tb = f_bad.tree("T").unwrap();
        let k0 = files[0].key("T").unwrap().clone();
        let t0 = files[0].tree("T").unwrap();
        let bad_pair = [
            RootFile::open(MemorySource({
                let mut d = Directory::new();
                d.add_tree(WriteTree::new(
                    "T",
                    vec![
                        ("n".into(), Column::I32(vec![1])),
                        ("pt".into(), Column::counted_f32("n", vec![vec![1.0]])),
                        ("x".into(), Column::F64(vec![1.0])),
                    ],
                ))
                .unwrap();
                d.to_bytes("ok.root", &Options::default()).unwrap()
            }))
            .unwrap(),
            f_bad,
        ];
        let mut sink_bad = TestRawFileSink::new("bad_out.root", Compression::None);
        let res = try_schema_agnostic_tree_merge(
            bad_pair.as_slice(),
            "",
            "T",
            "T",
            &[(0, k0), (1, kb)],
            &[t0, tb],
            &MergeOptions::default(),
            Compression::None,
            &mut sink_bad,
        )
        .unwrap();
        assert!(res.is_none());
        assert_eq!(
            sink_bad.baskets_written, 0,
            "incompatible schema must write zero baskets"
        );

        // 3. Cluster range splicing across ranged and unranged trees
        let mut tr1 = ReadTree::with_branches("T", &["x"]);
        tr1.entries = 100;
        tr1.auto_flush = 50;
        tr1.cluster_range_end = vec![49];
        tr1.cluster_size = vec![25];
        let mut tr2 = ReadTree::with_branches("T", &["x"]);
        tr2.entries = 60;
        tr2.auto_flush = 30;
        let (ends, sizes) = combine_cluster_ranges(&[tr1, tr2]).unwrap();
        assert_eq!(ends, vec![49, 99, 159]);
        assert_eq!(sizes, vec![25, 50, 30]);
    }

    #[test]
    #[ignore = "empirical test using local CMS NanoAOD v9/v15 reference files and optional dump dir"]
    fn f2_empirical_merge_local_nanoaod_v9_and_v15() {
        let cases = [
            (
                "/Users/derekgrove/Data/sagitta-data/reference/data-2016H-charmonium/NANOAOD-v9.root",
                "nano_v9",
            ),
            (
                "/Users/derekgrove/Data/sagitta-data/reference/data-2022D-muon-357538-51/NANOAOD-v15.root",
                "nano_v15",
            ),
        ];
        let dump_dir = std::env::var("HEP_F2_DUMP_DIR").ok();
        for (path, tag) in cases {
            if !Path::new(path).exists() {
                continue;
            }
            let f1 = RootFile::open(LocalFile::open(path).unwrap()).unwrap();
            let f2 = RootFile::open(LocalFile::open(path).unwrap()).unwrap();
            let files = [f1, f2];
            let mut sink =
                TestRawFileSink::new(&format!("{tag}_merged.root"), Compression::Zstd(1));
            merge_input_streamer_infos(files.as_slice(), &mut sink).unwrap();
            let tree_names = [
                "Events",
                "Runs",
                "LuminosityBlocks",
                "MetaData",
                "ParameterSets",
            ];
            let mut orig_counts = Vec::new();
            for tn in tree_names {
                let k1 = files[0].key(tn).unwrap().clone();
                let k2 = files[1].key(tn).unwrap().clone();
                let t1 = files[0].tree(tn).unwrap();
                let t2 = files[1].tree(tn).unwrap();
                orig_counts.push((tn, t1.entries));
                let res = try_schema_agnostic_tree_merge(
                    files.as_slice(),
                    "",
                    tn,
                    tn,
                    &[(0, k1), (1, k2)],
                    &[t1, t2],
                    &MergeOptions::default(),
                    Compression::Zstd(1),
                    &mut sink,
                )
                .unwrap();
                assert!(
                    res.is_some(),
                    "{tag}: tree {tn} must merge via F2 schema-agnostic fast copy"
                );
            }
            let out_bytes = sink.finish();
            if let Some(dir) = &dump_dir {
                std::fs::write(
                    Path::new(dir).join(format!("{tag}_merged.root")),
                    &out_bytes,
                )
                .unwrap();
            }
            let out = RootFile::open(MemorySource(out_bytes)).unwrap();
            for (tn, orig_n) in orig_counts {
                let ot = out.tree(tn).unwrap();
                assert_eq!(ot.entries, orig_n * 2, "{tag}/{tn} entries");
            }
        }
    }

    #[test]
    fn f2_schema_agnostic_merge_objects_fixture_tweight_preservation() {
        // 1. Merge tests/vectors/analysis_objects.root (unsplit custom object branches) with itself via F2.
        let f1 = fixture_rf("analysis_objects.root");
        let f2 = fixture_rf("analysis_objects.root");
        let k1 = f1.key("events").unwrap().clone();
        let k2 = f2.key("events").unwrap().clone();
        let t1 = f1.tree("events").unwrap();
        let t2 = f2.tree("events").unwrap();
        let orig_n = t1.entries;
        let files = [f1, f2];
        let mut sink = TestRawFileSink::new("objects_merged.root", Compression::Zstd(1));
        merge_input_streamer_infos(files.as_slice(), &mut sink).unwrap();
        assert!(
            try_schema_agnostic_tree_merge(
                files.as_slice(),
                "",
                "events",
                "events",
                &[(0, k1), (1, k2)],
                &[t1, t2],
                &MergeOptions::default(),
                Compression::Zstd(1),
                &mut sink,
            )
            .unwrap()
            .is_some(),
            "analysis_objects.root/events must merge via F2"
        );
        let out = RootFile::open(MemorySource(sink.finish())).unwrap();
        let ot = out.tree("events").unwrap();
        assert_eq!(ot.entries, orig_n * 2);

        // 2. Verify fWeight != 1.0 is preserved verbatim in patched TTree record.
        let mut d = Directory::new();
        d.add_tree(WriteTree::new(
            "W",
            vec![("x".into(), Column::F32(vec![1.0, 2.0]))],
        ))
        .unwrap();
        let mut raw_file = d.to_bytes("w.root", &Options::default()).unwrap();
        // Locate TTree record and patch fWeight (right after TNamed, TAttLine, TAttFill, TAttMarker,
        // fEntries, fTotBytes, fZipBytes, fSavedBytes, fFlushedBytes) from 1.0 to 3.75!
        let rf_orig = RootFile::open(MemorySource(raw_file.clone())).unwrap();
        let wk = rf_orig.key("W").unwrap().clone();
        let (mut rec, orig) = rf_orig.read_object(&wk).unwrap();
        let weight_off = {
            let mut c = Cursor::new(&rec, orig);
            let _ = c.version().unwrap();
            let _ = c.tnamed().unwrap();
            c.skip_versioned("TAttLine").unwrap();
            c.skip_versioned("TAttFill").unwrap();
            c.skip_versioned("TAttMarker").unwrap();
            for _ in 0..5 {
                let _ = c.i64().unwrap();
            }
            c.pos()
        };
        assert_eq!(
            f64::from_be_bytes(rec[weight_off..weight_off + 8].try_into().unwrap()),
            1.0
        );
        rec[weight_off..weight_off + 8].copy_from_slice(&3.75f64.to_be_bytes());
        // Write modified uncompressed TTree record back into raw_file
        let rec_start = wk.seek_key as usize + wk.key_len as usize;
        raw_file[rec_start..rec_start + rec.len()].copy_from_slice(&rec);

        let wf1 = RootFile::open(MemorySource(raw_file.clone())).unwrap();
        let wf2 = RootFile::open(MemorySource(raw_file)).unwrap();
        let wk1 = wf1.key("W").unwrap().clone();
        let wk2 = wf2.key("W").unwrap().clone();
        let wt1 = wf1.tree("W").unwrap();
        let wt2 = wf2.tree("W").unwrap();
        let wfiles = [wf1, wf2];
        let mut wsink = TestRawFileSink::new("w_merged.root", Compression::None);
        merge_input_streamer_infos(wfiles.as_slice(), &mut wsink).unwrap();
        assert!(try_schema_agnostic_tree_merge(
            wfiles.as_slice(),
            "",
            "W",
            "W",
            &[(0, wk1), (1, wk2)],
            &[wt1, wt2],
            &MergeOptions::default(),
            Compression::None,
            &mut wsink,
        )
        .unwrap()
        .is_some());
        let wout = RootFile::open(MemorySource(wsink.finish())).unwrap();
        let owk = wout.key("W").unwrap().clone();
        let (orec, oorig) = wout.read_object(&owk).unwrap();
        let mut c = Cursor::new(&orec, oorig);
        let _ = c.version().unwrap();
        let _ = c.tnamed().unwrap();
        c.skip_versioned("TAttLine").unwrap();
        c.skip_versioned("TAttFill").unwrap();
        c.skip_versioned("TAttMarker").unwrap();
        assert_eq!(c.i64().unwrap(), 4); // fEntries
        for _ in 0..4 {
            let _ = c.i64().unwrap();
        }
        assert_eq!(
            c.f64().unwrap(),
            3.75,
            "fWeight must be preserved verbatim by F2 patcher"
        );
    }

    #[test]
    #[ignore = "empirical ROOT 6.38 round-trip for synthetic F2 trees + P8 sealed RNTuple"]
    fn f2_and_p8_empirical_root638_verify() {
        let dir = Path::new("/tmp/hep_synth_f2");
        if dir.join("in1.root").exists() && dir.join("in2.root").exists() {
            let f1 = RootFile::open(LocalFile::open(dir.join("in1.root")).unwrap()).unwrap();
            let f2 = RootFile::open(LocalFile::open(dir.join("in2.root")).unwrap()).unwrap();
            let files = [f1, f2];
            let mut sink = TestRawFileSink::new("merged_f2.root", Compression::Zstd(1));
            merge_input_streamer_infos(files.as_slice(), &mut sink).unwrap();
            for tn in ["Complex", "nt", "ntd"] {
                let k1 = files[0].key(tn).unwrap().clone();
                let k2 = files[1].key(tn).unwrap().clone();
                let t1 = files[0].tree(tn).unwrap();
                let t2 = files[1].tree(tn).unwrap();
                assert!(
                    try_schema_agnostic_tree_merge(
                        files.as_slice(),
                        "",
                        tn,
                        tn,
                        &[(0, k1), (1, k2)],
                        &[t1, t2],
                        &MergeOptions::default(),
                        Compression::Zstd(1),
                        &mut sink,
                    )
                    .unwrap()
                    .is_some(),
                    "synthetic tree {tn} must merge via F2"
                );
            }
            std::fs::write(dir.join("merged_f2.root"), sink.finish()).unwrap();
        }

        // Also write a sealed-merged mixed-codec (Zlib(6) + Zstd(5)) RNTuple for ROOT 6.38 verification.
        let build_nt = |base: i64, comp: Compression| -> RootFile<MemorySource> {
            use crate::rntuple::EntryValue;
            let mut schema = RNTupleSchema::new().with_description("sealed root638");
            schema.add_field("id", FieldSpec::I64);
            schema.add_field("flag", FieldSpec::Bool);
            schema.add_field("label", FieldSpec::String);
            schema.add_field("pt", FieldSpec::vector(FieldSpec::F32));
            schema.add_field("rv", FieldSpec::rvec(FieldSpec::I32));
            schema.add_field("arr", FieldSpec::array(3, FieldSpec::I16));
            schema.add_field("opt", FieldSpec::optional(FieldSpec::I32));
            schema.add_field(
                "rec",
                FieldSpec::record(
                    "Hit",
                    vec![("x", FieldSpec::F64), ("tag", FieldSpec::String)],
                ),
            );
            let wopts = Options {
                compression: comp,
                ..Options::default()
            };
            let mut fw =
                FileWriter::new(std::io::Cursor::new(Vec::new()), "nt.root", &wopts).unwrap();
            let nt_opts = RNTupleWriteOptions::default()
                .with_compression(comp)
                .with_page_size(256)
                .with_cluster_entries(25);
            let mut st = fw.create_rntuple("", "Events", schema, nt_opts).unwrap();
            for j in 0..50i64 {
                let k = base + j;
                st.fill(&[
                    EntryValue::I64(k),
                    EntryValue::Bool(k % 2 == 0),
                    EntryValue::String(format!("s_{k:04}_compressible")),
                    EntryValue::List(vec![EntryValue::F32(k as f32 + 0.5)]),
                    EntryValue::List(vec![
                        EntryValue::I32(k as i32),
                        EntryValue::I32((k * 2) as i32),
                    ]),
                    EntryValue::List(vec![
                        EntryValue::I16(k as i16),
                        EntryValue::I16((k + 1) as i16),
                        EntryValue::I16((k + 2) as i16),
                    ]),
                    if k % 3 == 0 {
                        EntryValue::Option(None)
                    } else {
                        EntryValue::Option(Some(Box::new(EntryValue::I32(k as i32 * 10))))
                    },
                    EntryValue::Record(vec![
                        EntryValue::F64(k as f64 * 1.5),
                        EntryValue::String(format!("t_{k}")),
                    ]),
                ])
                .unwrap();
            }
            st.finish().unwrap();
            RootFile::open(MemorySource(fw.finish().unwrap().into_inner())).unwrap()
        };
        let na = build_nt(0, Compression::Zlib(6));
        let nb = build_nt(100, Compression::Zstd(5));
        let (cur, _) = merge_sources(
            &[na, nb],
            std::io::Cursor::new(Vec::new()),
            "merged_rntuple_sealed.root",
            &MergeOptions::default(),
        )
        .unwrap();
        if dir.exists() {
            std::fs::write(dir.join("merged_rntuple_sealed.root"), cur.into_inner()).unwrap();
        }
    }
}
