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
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Seek, Write};
use std::ops::{Deref, Range};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use crate::bulk::Values;
use crate::columns::{vector_element, Kind};
use crate::cursor::{Cursor, BYTE_COUNT_MASK, CLASS_MASK, MAP_OFFSET, NEW_CLASS_TAG};
use crate::efficiency::Efficiency as ReadEfficiency;
use crate::error::{Error, Result};
use crate::file::{latest_cycles, parse_key, tree_record, Key, RootFile};
use crate::histogram::{AnyHistogram, Axis as ReadAxis};
use crate::objects::{classify, ObjectKind};
use crate::profile::ProfileBins;
use crate::rntuple::write::leaf_info;
use crate::rntuple::{
    read_blobs, xxh3, Cluster, ColumnEncoding, ColumnType, FieldSpec, Page, RNTuple, RNTupleSchema,
    RNTupleWriteOptions, SealedColumn, SealedPage, Structure,
};
use crate::source::{ByteSource, LocalFile};
use crate::tree::{
    merge_leaf_ranges, parse_tree_with_extras, Branch, LeafRange, Tree as ReadTree, TreeExtras,
};
use crate::write::buf::Buf;
use crate::write::objects::histogram_from_any;
use crate::write::tree::{counter_value_at, is_counter_kind};
use crate::write::{
    BranchKind, BranchSpec, Column, Compression, Efficiency as WriteEfficiency, FileWriter,
    Graph as WriteGraph, GraphClass, Histogram as WriteHistogram, HistogramClass,
    Named as WriteNamed, ObjString as WriteObjString, Options as WriteOptions,
    Parameter as WriteParameter, ParameterValue as WriteParameterValue, Profile as WriteProfile,
    TreeWriter, WriteError, DEFAULT_BASKET_SIZE, MAX_OBJECT_SIZE,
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
    pub fn with_compression(self, compression: Compression) -> Self {
        self.with_target_compression(TargetCompression::Fixed(compression))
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
// Input files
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

/// Local input files opened on demand, keeping at most [`MAX_OPEN_LOCAL_FILES`] file descriptors open at once.
struct LazyLocalFiles<'a> {
    paths: &'a [PathBuf],
    /// The open files with their input index, least recently used first.
    open: RefCell<Vec<(usize, Rc<RootFile<LocalFile>>)>>,
}

impl InputSet for LazyLocalFiles<'_> {
    type Source = LocalFile;

    fn len(&self) -> usize {
        self.paths.len()
    }

    fn with_file<R>(
        &self,
        idx: usize,
        f: impl FnOnce(&RootFile<LocalFile>) -> Result<R>,
    ) -> Result<R> {
        let mut open = self.open.borrow_mut();
        let file = match open.iter().position(|(open_idx, _)| *open_idx == idx) {
            Some(at) => open.remove(at).1,
            None => {
                // Close the oldest file before opening another, so that the limit holds at every moment.
                if open.len() >= MAX_OPEN_LOCAL_FILES {
                    open.remove(0);
                }
                Rc::new(RootFile::open(LocalFile::open(&self.paths[idx])?)?)
            }
        };
        open.push((idx, Rc::clone(&file)));
        drop(open);
        f(&file)
    }
}

fn check_merge_request(input_count: usize, options: &MergeOptions) -> Result<()> {
    if input_count == 0 {
        return Err(Error::Unsupported(
            "merge requires at least one input ROOT file".into(),
        ));
    }
    crate::write::checked_threshold(&options.write).map_err(map_write_err)?;
    if let TargetCompression::Fixed(c) = options.target_compression {
        c.setting().map_err(map_write_err)?;
    }
    options.write.compression.setting().map_err(map_write_err)?;
    options
        .rntuple
        .compression
        .setting()
        .map_err(map_write_err)?;
    Ok(())
}

/// The codec to write with for a file header's `fCompress`: LZMA and unknown codecs, which are not written, become
/// `Zstd(3)` (their baskets are still copied verbatim).
fn compression_from_header(fcompress: u32) -> Compression {
    let setting = fcompress as i32;
    let level = (setting % 100) as u32;
    match codec_family(setting) {
        CodecFamily::None => Compression::None,
        CodecFamily::Zlib => Compression::Zlib(level.clamp(1, 9)),
        CodecFamily::Lz4 => Compression::Lz4(level.clamp(1, 9)),
        CodecFamily::Zstd => Compression::Zstd(level.clamp(1, 22)),
        CodecFamily::Lzma | CodecFamily::Other(_) => Compression::Zstd(3),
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
    check_merge_request(inputs.len(), options)?;
    #[cfg(feature = "remote")]
    {
        let is_remote = |p: &P| {
            p.as_ref()
                .to_str()
                .is_some_and(crate::source::is_remote_url)
        };
        if inputs.iter().any(is_remote) {
            let locations: Vec<_> = inputs
                .iter()
                .map(|p| p.as_ref().to_string_lossy())
                .collect();
            let remote = crate::remote::RemoteOptions::default();
            return merge_files_with_remote(&locations, output, options, &remote);
        }
    }
    let paths: Vec<PathBuf> = inputs
        .iter()
        .map(|p| {
            let path = p.as_ref();
            let url_path = path.to_str().and_then(crate::source::strip_file_url);
            url_path.map_or_else(|| path.to_path_buf(), PathBuf::from)
        })
        .collect();
    merge_to_path(output.as_ref(), &paths, |writer, file_name| {
        let files = LazyLocalFiles {
            paths: &paths,
            open: RefCell::default(),
        };
        merge_input_set(&files, writer, file_name, options)
    })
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
    check_merge_request(inputs.len(), options)?;
    let local_paths: Vec<PathBuf> = inputs
        .iter()
        .map(AsRef::as_ref)
        .filter(|location| !crate::source::is_remote_url(location))
        .map(|location| {
            crate::source::strip_file_url(location).map_or_else(|| location.into(), PathBuf::from)
        })
        .collect();
    merge_to_path(output.as_ref(), &local_paths, |writer, file_name| {
        let files = crate::remote::AnySource::open_many(inputs, remote)?
            .into_iter()
            .map(RootFile::open)
            .collect::<Result<Vec<_>>>()?;
        merge_input_set(files.as_slice(), writer, file_name, options)
    })
}

/// Replace `output` atomically with what `merge` writes, refusing an `output` that is one of `local_inputs`.
fn merge_to_path(
    output: &Path,
    local_inputs: &[PathBuf],
    merge: impl FnOnce(BufWriter<File>, &str) -> Result<(BufWriter<File>, MergeReport)>,
) -> Result<MergeReport> {
    let file_name = output
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let local_inputs: Vec<&Path> = local_inputs.iter().map(PathBuf::as_path).collect();
    crate::write::write_replacing(
        output,
        &local_inputs,
        |p| Error::Unsupported(format!("output path {} matches an input file", p.display())),
        |file| {
            let (mut writer, report) = merge(BufWriter::new(file), &file_name)?;
            writer
                .flush()
                .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", output.display())))?;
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
    check_merge_request(inputs.len(), options)?;

    let mut write = options.write.clone();
    let mut rntuple = options.rntuple.clone();
    match options.target_compression {
        TargetCompression::Inherit => {
            write.compression =
                inputs.with_file(0, |f| Ok(compression_from_header(f.header().compress)))?;
            rntuple.compression = write.compression;
        }
        TargetCompression::Fixed(compression) => write.compression = compression,
    }

    let mut planner = Planner {
        policy: options.unsupported_policy,
        directories: 0,
        skipped: Vec::new(),
        skipped_classes: HashMap::new(),
    };
    let mut plan = DirPlan::default();
    for file_idx in 0..inputs.len() {
        inputs.with_file(file_idx, |file| {
            let mut open_dirs = HashSet::from([file.header().begin]);
            planner.add_directory(
                file,
                file_idx,
                file.keys(),
                "",
                0,
                &mut open_dirs,
                &mut plan,
            )
        })?;
    }

    let mut merger = Merger {
        inputs,
        options,
        compression: write.compression,
        rntuple,
        fw: FileWriter::new(writer, file_name, &write).map_err(map_write_err)?,
        report: MergeReport {
            files_merged: inputs.len(),
            objects_skipped: planner.skipped,
            ..MergeReport::default()
        },
    };
    schema_agnostic_tree::merge_input_streamer_infos(inputs, &mut merger.fw)?;
    merger.write_directory(&plan, "")?;
    let writer = merger.fw.finish().map_err(map_write_err)?;
    Ok((writer, merger.report))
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

/// Add each value to its running sum.
fn accumulate(sums: &mut [f64], values: &[f64]) {
    for (sum, &value) in sums.iter_mut().zip(values) {
        *sum += value;
    }
}

// ---------------------------------------------------------------------------
// Directory & key union planning
// ---------------------------------------------------------------------------

enum EntryPlan {
    Dir(DirPlan),
    Object(ObjectPlan),
}

/// The union of one directory over all inputs, in order of first appearance.
#[derive(Default)]
struct DirPlan {
    entries: Vec<(String, EntryPlan)>,
    index: HashMap<String, usize>,
}

impl DirPlan {
    fn push(&mut self, name: &str, entry: EntryPlan) -> usize {
        let at = self.entries.len();
        self.index.insert(name.to_string(), at);
        self.entries.push((name.to_string(), entry));
        at
    }
}

struct ObjectPlan {
    kind: ObjectKind,
    first_class: String,
    /// The key of the object in each input file that holds it.
    sources: Vec<(usize, Key)>,
}

/// Builds the [`DirPlan`] of the output from the keys of every input.
struct Planner {
    policy: UnsupportedObjectPolicy,
    directories: usize,
    /// Path and class of each object skipped, in order of first appearance.
    skipped: Vec<(String, String)>,
    skipped_classes: HashMap<String, String>,
}

impl Planner {
    /// Add the keys of one input directory to `plan`; `open_dirs` holds the key offsets of the directories above it.
    #[allow(clippy::too_many_arguments)]
    fn add_directory<S: ByteSource>(
        &mut self,
        file: &RootFile<S>,
        file_idx: usize,
        keys: &[Key],
        dir_path: &str,
        depth: usize,
        open_dirs: &mut HashSet<u64>,
        plan: &mut DirPlan,
    ) -> Result<()> {
        for key in latest_cycles(keys) {
            if key.name.is_empty() || key.name.contains('/') {
                return Err(Error::Unsupported(format!(
                    "key {:?} in directory {:?}: invalid key name for merging",
                    key.name, dir_path
                )));
            }
            let path = join_path(dir_path, &key.name);
            let kind = classify(&key.class_name);
            let class = match kind {
                ObjectKind::Directory => "TDirectory",
                _ => key.class_name.as_str(),
            };
            let conflict = |earlier: &str| {
                Error::Unsupported(format!(
                    "path {path:?}: {class} in input file {file_idx} conflicts with {earlier} in an earlier file"
                ))
            };
            let planned = plan.index.get(&key.name).copied();

            if kind != ObjectKind::Directory {
                if let Err(unsupported) = ensure_supported_kind(&path, class, kind) {
                    if self.policy == UnsupportedObjectPolicy::Error {
                        return Err(unsupported);
                    }
                    match planned.map(|at| &plan.entries[at].1) {
                        Some(EntryPlan::Dir(_)) => return Err(conflict("TDirectory")),
                        Some(EntryPlan::Object(object)) => {
                            return Err(conflict(&object.first_class))
                        }
                        None => {}
                    }
                    if !self.skipped_classes.contains_key(&path) {
                        self.skipped_classes.insert(path.clone(), class.to_string());
                        self.skipped.push((path, class.to_string()));
                    }
                    continue;
                }
            }
            if let Some(earlier) = self.skipped_classes.get(&path) {
                return Err(conflict(earlier));
            }

            if kind == ObjectKind::Directory {
                if depth >= MAX_DIR_DEPTH {
                    return Err(Error::Unsupported(format!(
                        "directory {path:?} exceeds maximum merge nesting depth ({MAX_DIR_DEPTH})"
                    )));
                }
                if !open_dirs.insert(key.seek_key) {
                    return Err(Error::format(
                        key.seek_key,
                        format!("directory cycle detected at {path:?}"),
                    ));
                }
                let at = match planned {
                    Some(at) => at,
                    None => {
                        self.directories += 1;
                        if self.directories > MAX_DIRECTORIES {
                            return Err(Error::Unsupported(format!(
                                "directory count exceeds merge limit ({MAX_DIRECTORIES})"
                            )));
                        }
                        plan.push(&key.name, EntryPlan::Dir(DirPlan::default()))
                    }
                };
                match &mut plan.entries[at].1 {
                    EntryPlan::Object(object) => return Err(conflict(&object.first_class)),
                    EntryPlan::Dir(sub) => {
                        let sub_keys = file.directory_keys(key)?;
                        self.add_directory(
                            file,
                            file_idx,
                            &sub_keys,
                            &path,
                            depth + 1,
                            open_dirs,
                            sub,
                        )?;
                    }
                }
                open_dirs.remove(&key.seek_key);
                continue;
            }

            let source = (file_idx, key.clone());
            match planned.map(|at| &mut plan.entries[at].1) {
                Some(EntryPlan::Dir(_)) => return Err(conflict("TDirectory")),
                Some(EntryPlan::Object(object)) if object.kind != kind => {
                    return Err(Error::Unsupported(format!(
                        "path {path:?}: incompatible object types across files ({} vs {class})",
                        object.first_class
                    )));
                }
                Some(EntryPlan::Object(object)) => object.sources.push(source),
                None => {
                    let object = ObjectPlan {
                        kind,
                        first_class: class.to_string(),
                        sources: vec![source],
                    };
                    plan.push(&key.name, EntryPlan::Object(object));
                }
            }
        }
        Ok(())
    }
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
        ObjectKind::RNTuple if class == "ROOT::RNTuple" => Ok(()),
        ObjectKind::RNTuple => Err(Error::Unsupported(format!(
            "path {path:?}: pre-release RNTuple class {class} cannot be merged (Format 1.0 ROOT::RNTuple required)"
        ))),
        _ => Err(Error::Unsupported(format!(
            "path {path:?}: merging object of class {class} ({kind:?}) is not supported"
        ))),
    }
}

fn should_merge_tree(full_path: &str, key_name: &str, options: &MergeOptions) -> bool {
    // A pattern with a `/` names one path; a bare name matches that key in any directory.
    let listed = |patterns: &[String]| {
        patterns
            .iter()
            .map(|pattern| pattern.trim_matches('/'))
            .any(|pattern| !pattern.is_empty() && (pattern == full_path || pattern == key_name))
    };
    !options.skip_trees
        && (options.include_trees.is_empty() || listed(&options.include_trees))
        && !listed(&options.exclude_trees)
}

/// Writes the planned output file.
struct Merger<'a, I: ?Sized, W> {
    inputs: &'a I,
    options: &'a MergeOptions,
    compression: Compression,
    rntuple: RNTupleWriteOptions,
    fw: FileWriter<W>,
    report: MergeReport,
}

impl<I: InputSet + ?Sized, W: Write + Seek> Merger<'_, I, W> {
    fn write_directory(&mut self, plan: &DirPlan, dir: &str) -> Result<()> {
        for (name, entry) in &plan.entries {
            let path = join_path(dir, name);
            match entry {
                EntryPlan::Dir(sub) => {
                    self.fw.mkdir(&path).map_err(map_write_err)?;
                    self.report.directories_created += 1;
                    self.write_directory(sub, &path)?;
                }
                EntryPlan::Object(object) => self.write_object(object, dir, name, path)?,
            }
        }
        Ok(())
    }

    fn write_object(
        &mut self,
        plan: &ObjectPlan,
        dir: &str,
        name: &str,
        path: String,
    ) -> Result<()> {
        let object = ObjectMerge {
            inputs: self.inputs,
            options: self.options,
            dir,
            path: &path,
            name,
            sources: &plan.sources,
        };
        let (fw, report) = (&mut self.fw, &mut self.report);
        match plan.kind {
            ObjectKind::Tree => {
                if !should_merge_tree(&path, name, self.options) {
                    return Ok(());
                }
                match object.merge_trees(self.compression, fw)? {
                    TreeMergeResult::FastCopied => report.trees_fast_copied += 1,
                    TreeMergeResult::Reencoded => report.trees_reencoded += 1,
                    TreeMergeResult::Skipped => {
                        report
                            .objects_skipped
                            .push((path, plan.first_class.clone()));
                        return Ok(());
                    }
                }
                report.trees_merged += 1;
                return Ok(());
            }
            ObjectKind::RNTuple => {
                if object.merge_rntuples(&self.rntuple, fw)? {
                    report.rntuples_merged += 1;
                } else {
                    report
                        .objects_skipped
                        .push((path, plan.first_class.clone()));
                }
                return Ok(());
            }
            ObjectKind::Histogram { dimension } => {
                fw.add_histogram(dir, &object.merge_histograms(dimension)?)
            }
            ObjectKind::Profile { dimension } => {
                fw.add_profile(dir, &object.merge_profiles(dimension)?)
            }
            ObjectKind::Efficiency => fw.add_efficiency(dir, &object.merge_efficiencies()?),
            ObjectKind::Graph => fw.add_graph(dir, &object.merge_graphs()?),
            ObjectKind::Parameter => fw.add_parameter(dir, &object.merge_parameters()?),
            ObjectKind::ObjString => {
                let first = object.merge_metadata(
                    "TObjString",
                    |file, key| file.obj_string(key),
                    |s| format!("{:?}", s.value),
                )?;
                fw.add_obj_string(dir, name, &WriteObjString::from(&first))
            }
            ObjectKind::Named => {
                let first = object.merge_metadata(
                    "TNamed",
                    |file, key| file.named(key),
                    |n| format!("({:?}, {:?})", n.name, n.title),
                )?;
                fw.add_named_as(dir, name, &WriteNamed::from(&first))
            }
            _ => {
                return Err(Error::Unsupported(format!(
                    "path {path:?}: merging {} is not supported",
                    plan.first_class
                )))
            }
        }
        .map_err(map_write_err)?;
        report.objects_merged += 1;
        Ok(())
    }
}

/// One output object: the inputs that hold it, and where it goes.
struct ObjectMerge<'a, I: ?Sized> {
    inputs: &'a I,
    options: &'a MergeOptions,
    dir: &'a str,
    /// `dir` and `name` joined, as errors name the object.
    path: &'a str,
    name: &'a str,
    /// The input file index and key of each input object; never empty.
    sources: &'a [(usize, Key)],
}

impl<I: InputSet + ?Sized> ObjectMerge<'_, I> {
    fn unsupported(&self, what: impl std::fmt::Display) -> Error {
        Error::Unsupported(format!("path {:?}: {what}", self.path))
    }

    /// Read the object from each input in turn, one at a time.
    fn read_all<'s, T>(
        &'s self,
        read: impl Fn(&RootFile<I::Source>, &Key) -> Result<T> + 's,
    ) -> impl Iterator<Item = Result<T>> + 's {
        self.sources
            .iter()
            .map(move |(file_idx, key)| self.inputs.with_file(*file_idx, |file| read(file, key)))
    }

    /// `None` for a tree or RNTuple that cannot be merged, when the policy is to skip it.
    fn or_skip<T>(&self, result: Result<T>) -> Result<Option<T>> {
        match result {
            Err(Error::Unsupported(_))
                if self.options.unsupported_policy == UnsupportedObjectPolicy::Skip =>
            {
                Ok(None)
            }
            other => other.map(Some),
        }
    }
}

// ---------------------------------------------------------------------------
// Axis compatibility helpers
// ---------------------------------------------------------------------------

fn axes_equal(a: &ReadAxis, b: &ReadAxis) -> bool {
    let sorted = |labels: &[(usize, String)]| {
        let mut labels = labels.to_vec();
        labels.sort_unstable();
        labels
    };
    a.bins == b.bins
        && f64_eq(a.min, b.min)
        && f64_eq(a.max, b.max)
        && a.edges.len() == b.edges.len()
        && a.edges.iter().zip(&b.edges).all(|(&x, &y)| f64_eq(x, y))
        && a.labels.len() == b.labels.len()
        && (a.labels == b.labels || sorted(&a.labels) == sorted(&b.labels))
}

/// Check that the binned axes of an input are those of the first input.
fn check_axes_compat(path: &str, expected: &[ReadAxis], got: [&ReadAxis; 3]) -> Result<()> {
    for ((name, expected), got) in ["x", "y", "z"].iter().zip(expected).zip(got) {
        if !axes_equal(expected, got) {
            return Err(Error::Unsupported(format!(
                "path {path:?}: incompatible {name} axis across input files ({} bins [{}, {}] vs {} bins [{}, {}])",
                expected.bins, expected.min, expected.max, got.bins, got.min, got.max
            )));
        }
    }
    Ok(())
}

fn binned_axes(h: &AnyHistogram) -> Vec<ReadAxis> {
    h.axes()[..h.dimension()]
        .iter()
        .map(|&axis| axis.clone())
        .collect()
}

// ---------------------------------------------------------------------------
// Histograms (TH1 / TH2 / TH3) — streaming running fold
// ---------------------------------------------------------------------------

/// Running sums of squared weights per cell. An input may leave them out, and then counts with the sums ROOT implies
/// for it; the output has them once any input does.
struct SquaredWeights {
    sums: Vec<f64>,
    kept: bool,
}

impl SquaredWeights {
    fn new(cells: usize) -> Self {
        SquaredWeights {
            sums: vec![0.0; cells],
            kept: false,
        }
    }

    fn add(&mut self, stored: &[f64], implied: impl Iterator<Item = f64>) {
        if stored.is_empty() {
            for (sum, value) in self.sums.iter_mut().zip(implied) {
                *sum += value;
            }
        } else {
            self.kept = true;
            accumulate(&mut self.sums, stored);
        }
    }

    fn finish(self) -> Vec<f64> {
        if self.kept {
            self.sums
        } else {
            Vec::new()
        }
    }
}

/// The statistics an input adds: the stored sums, or those of its bins when it has entries but was never filled
/// (`SetBinContent` leaves both `fTsumw` and `fTsumw2` at 0). Signed weights that cancel to `fTsumw == 0` keep
/// `fTsumw2 > 0`, and so their stored sums.
fn stats_to_add(stored: Vec<f64>, entries: f64, from_bins: impl FnOnce() -> Vec<f64>) -> Vec<f64> {
    if stored[0] == 0.0 && stored[1] == 0.0 && entries > 0.0 {
        from_bins()
    } else {
        stored
    }
}

/// Whether ROOT adds these histogram classes: one class, or the float and double classes of one dimension.
fn addable_classes(first: &str, other: &str) -> bool {
    first == other
        || ["TH1", "TH2", "TH3"].iter().any(|family| {
            [first, other]
                .iter()
                .all(|class| matches!(class.strip_prefix(family), Some("F" | "D")))
        })
}

struct HistAccum {
    first_class: String,
    axes: Vec<ReadAxis>,
    /// The first histogram, with the running sums of all as its contents.
    out: WriteHistogram,
    sumw2: SquaredWeights,
    entries: f64,
    stats: Vec<f64>,
}

impl HistAccum {
    fn from_first(full_path: &str, first: &AnyHistogram) -> Result<Self> {
        let class = first.class_name();
        if HistogramClass::from_name(class).map(HistogramClass::dimension)
            != Some(first.dimension())
        {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: unsupported histogram class {class}"
            )));
        }
        let mut out = histogram_from_any(first);
        out.contents.fill(0.0);
        let mut acc = HistAccum {
            first_class: class.to_string(),
            axes: binned_axes(first),
            sumw2: SquaredWeights::new(out.contents.len()),
            out,
            entries: 0.0,
            stats: vec![0.0; first.stored_stats().len()],
        };
        acc.add(full_path, first)?;
        Ok(acc)
    }

    fn add(&mut self, full_path: &str, h: &AnyHistogram) -> Result<()> {
        let unsupported =
            |what: String| Err(Error::Unsupported(format!("path {full_path:?}: {what}")));
        if h.dimension() != self.axes.len() {
            return unsupported(format!(
                "histogram dimension mismatch ({}D vs {}D)",
                self.axes.len(),
                h.dimension()
            ));
        }
        if !addable_classes(&self.first_class, h.class_name()) {
            return unsupported(format!(
                "histogram class mismatch across files ({} vs {})",
                self.first_class,
                h.class_name()
            ));
        }
        check_axes_compat(full_path, &self.axes, h.axes())?;
        let (cells, contents, sumw2) = (self.out.contents.len(), h.contents(), h.sumw2());
        if contents.len() != cells {
            return unsupported(format!(
                "histogram cell count mismatch ({cells} vs {})",
                contents.len()
            ));
        }
        if !sumw2.is_empty() && sumw2.len() != cells {
            return unsupported(format!(
                "histogram sumw2 length {} disagrees with {cells} cells",
                sumw2.len()
            ));
        }
        accumulate(&mut self.out.contents, contents);
        self.sumw2.add(sumw2, contents.iter().map(|c| c.abs()));
        self.entries += h.entries();
        let stats = stats_to_add(h.stored_stats(), h.entries(), || {
            let mut unfilled = histogram_from_any(h);
            unfilled.stats = None;
            unfilled.statistics().1
        });
        accumulate(&mut self.stats, &stats);
        Ok(())
    }

    fn finish(self) -> WriteHistogram {
        let mut out = self.out;
        out.sumw2 = self.sumw2.finish();
        out.entries = Some(self.entries);
        out.stats = Some(self.stats);
        out
    }
}

impl<I: InputSet + ?Sized> ObjectMerge<'_, I> {
    fn merge_histograms(&self, dimension: usize) -> Result<WriteHistogram> {
        let mut acc: Option<HistAccum> = None;
        for h in self.read_all(|file, key| file.any_histogram(key)) {
            let h = h?;
            if h.dimension() != dimension {
                return Err(self.unsupported(format_args!(
                    "histogram dimension mismatch ({dimension} vs {})",
                    h.dimension()
                )));
            }
            match &mut acc {
                None => acc = Some(HistAccum::from_first(self.path, &h)?),
                Some(acc) => acc.add(self.path, &h)?,
            }
        }
        let mut merged = acc.expect("sources is non-empty").finish();
        merged.name = self.name.to_string();
        Ok(merged)
    }
}

// ---------------------------------------------------------------------------
// Profiles (TProfile / TProfile2D / TProfile3D) — streaming running fold
// ---------------------------------------------------------------------------

/// A profile of any dimension, taken apart.
struct AnyProfile {
    base: AnyHistogram,
    bins: ProfileBins,
    /// `fTsumwy` and `fTsumwy2`, or those of z (`TProfile2D`) or t (`TProfile3D`).
    value_sums: [f64; 2],
    /// The range of the profiled value.
    range: (f64, f64),
}

impl AnyProfile {
    fn read<S: ByteSource>(file: &RootFile<S>, key: &Key, dimension: usize) -> Result<Self> {
        Ok(match dimension {
            1 => {
                let p = file.profile(key)?;
                AnyProfile {
                    base: AnyHistogram::One(p.histogram),
                    bins: p.bins,
                    value_sums: [p.tsumwy, p.tsumwy2],
                    range: (p.y_min, p.y_max),
                }
            }
            2 => {
                let p = file.profile2d(key)?;
                AnyProfile {
                    base: AnyHistogram::Two(p.histogram),
                    bins: p.bins,
                    value_sums: [p.tsumwz, p.tsumwz2],
                    range: (p.z_min, p.z_max),
                }
            }
            _ => {
                let p = file.profile3d(key)?;
                AnyProfile {
                    base: AnyHistogram::Three(p.histogram),
                    bins: p.bins,
                    value_sums: [p.tsumwt, p.tsumwt2],
                    range: (p.t_min, p.t_max),
                }
            }
        })
    }

    fn to_writable(&self) -> WriteProfile {
        let base = histogram_from_any(&self.base);
        WriteProfile::from_parts(base, &self.bins, self.value_sums, self.range)
    }

    fn stats_to_add(&self) -> Vec<f64> {
        let mut stored = self.base.stored_stats();
        stored.extend(self.value_sums);
        stats_to_add(stored, self.base.entries(), || {
            let mut unfilled = self.to_writable();
            unfilled.histogram.stats = None;
            unfilled.statistics().1
        })
    }
}

struct ProfileAccum {
    axes: Vec<ReadAxis>,
    /// The first profile, with the running sums of all in its cells.
    out: WriteProfile,
    bin_sumw2: SquaredWeights,
    entries: f64,
    stats: Vec<f64>,
}

impl ProfileAccum {
    fn from_first(full_path: &str, first: &AnyProfile) -> Result<Self> {
        let cells = first.bins.sum_wy.len();
        let mut out = first.to_writable();
        out.histogram.contents.fill(0.0);
        out.histogram.sumw2 = vec![0.0; cells];
        out.bin_entries = vec![0.0; cells];
        let mut acc = ProfileAccum {
            axes: binned_axes(&first.base),
            out,
            bin_sumw2: SquaredWeights::new(cells),
            entries: -0.0, // leaves the sign of a single input's zero alone
            stats: vec![0.0; first.base.stored_stats().len() + 2],
        };
        acc.add(full_path, first)?;
        Ok(acc)
    }

    fn add(&mut self, full_path: &str, p: &AnyProfile) -> Result<()> {
        let unsupported =
            |what: String| Err(Error::Unsupported(format!("path {full_path:?}: {what}")));
        check_axes_compat(full_path, &self.axes, p.base.axes())?;
        let (out, bins) = (&mut self.out, &p.bins);
        if !f64_eq(out.min, p.range.0) || !f64_eq(out.max, p.range.1) {
            return unsupported(format!(
                "{} {} range mismatch ([{}, {}] vs [{}, {}])",
                out.class_name(),
                ["y", "z", "t"][self.axes.len() - 1],
                out.min,
                out.max,
                p.range.0,
                p.range.1
            ));
        }
        if bins.error_mode != out.error_mode {
            return unsupported(format!(
                "profile error mode mismatch ({:?} vs {:?})",
                out.error_mode, bins.error_mode
            ));
        }
        let cells = out.bin_entries.len();
        if [&bins.sum_wy, &bins.sum_wy2, &bins.bin_entries]
            .iter()
            .any(|sums| sums.len() != cells)
        {
            return unsupported("profile cell count mismatch across files".into());
        }
        if !bins.bin_sumw2.is_empty() && bins.bin_sumw2.len() != cells {
            return unsupported(format!(
                "profile bin_sumw2 length {} disagrees with {cells} cells",
                bins.bin_sumw2.len()
            ));
        }
        accumulate(&mut out.histogram.contents, &bins.sum_wy);
        accumulate(&mut out.histogram.sumw2, &bins.sum_wy2);
        accumulate(&mut out.bin_entries, &bins.bin_entries);
        self.bin_sumw2
            .add(&bins.bin_sumw2, bins.bin_entries.iter().copied());
        self.entries += p.base.entries();
        accumulate(&mut self.stats, &p.stats_to_add());
        Ok(())
    }

    fn finish(self) -> WriteProfile {
        let mut out = self.out;
        out.histogram.entries = Some(self.entries);
        out.histogram.stats = Some(self.stats);
        out.bin_sumw2 = self.bin_sumw2.finish();
        out
    }
}

impl<I: InputSet + ?Sized> ObjectMerge<'_, I> {
    fn merge_profiles(&self, dimension: usize) -> Result<WriteProfile> {
        let mut acc: Option<ProfileAccum> = None;
        for profile in self.read_all(|file, key| AnyProfile::read(file, key, dimension)) {
            match &mut acc {
                None => acc = Some(ProfileAccum::from_first(self.path, &profile?)?),
                Some(acc) => acc.add(self.path, &profile?)?,
            }
        }
        let mut merged = acc.expect("sources is non-empty").finish();
        merged.histogram.name = self.name.to_string();
        Ok(merged)
    }
}

// ---------------------------------------------------------------------------
// TEfficiency (1D / 2D / 3D) — streaming running fold
// ---------------------------------------------------------------------------

/// Whether two efficiencies differ at most in their histograms, name and title.
fn same_efficiency_settings(a: &ReadEfficiency, b: &ReadEfficiency) -> bool {
    a.statistic == b.statistic
        && f64_eq(a.confidence_level, b.confidence_level)
        && f64_eq(a.beta_alpha, b.beta_alpha)
        && f64_eq(a.beta_beta, b.beta_beta)
        && a.beta_bin_parameters.len() == b.beta_bin_parameters.len()
        && a.beta_bin_parameters
            .iter()
            .zip(&b.beta_bin_parameters)
            .all(|(a, b)| f64_eq(a.0, b.0) && f64_eq(a.1, b.1))
        && f64_eq(a.weight, b.weight)
        && a.uses_weights == b.uses_weights
        && a.is_bayesian == b.is_bayesian
        && a.posterior_mode == b.posterior_mode
        && a.shortest_interval == b.shortest_interval
        && a.uses_bin_prior == b.uses_bin_prior
}

impl<I: InputSet + ?Sized> ObjectMerge<'_, I> {
    fn merge_efficiencies(&self) -> Result<WriteEfficiency> {
        let mut inputs = self.read_all(|file, key| file.efficiency(key));
        let first = inputs.next().expect("sources is non-empty")?;
        let passed_label = format!("{} (passed)", self.path);
        let total_label = format!("{} (total)", self.path);
        let mut passed = HistAccum::from_first(&passed_label, &first.passed)?;
        let mut total = HistAccum::from_first(&total_label, &first.total)?;
        for efficiency in inputs {
            let efficiency = efficiency?;
            if !same_efficiency_settings(&efficiency, &first) {
                return Err(
                    self.unsupported("incompatible TEfficiency settings across input files")
                );
            }
            passed.add(&passed_label, &efficiency.passed)?;
            total.add(&total_label, &efficiency.total)?;
        }

        let mut out = WriteEfficiency::from(&first);
        out.name = self.name.to_string();
        out.passed = passed.finish();
        out.total = total.finish();
        Ok(out)
    }

    /// Append the points of every input graph, as `TGraph::Merge` does.
    fn merge_graphs(&self) -> Result<WriteGraph> {
        let mut inputs = self.read_all(|file, key| file.graph(key));
        let first = inputs.next().expect("sources is non-empty")?;
        let bytes_per_point = match first.class_name.as_str() {
            "TGraph" => 2 * 8,
            "TGraphErrors" => 4 * 8,
            "TGraphAsymmErrors" => 6 * 8,
            other => {
                return Err(self.unsupported(format_args!("unsupported graph class {other}")));
            }
        };
        let check_size = |points: usize| {
            if points > i32::MAX as usize {
                return Err(self.unsupported("merged graph point count overflows"));
            }
            let bytes = points as u64 * bytes_per_point + 1024;
            if bytes > MAX_OBJECT_SIZE as u64 {
                return Err(self.unsupported(format_args!(
                    "merged graph would take ~{bytes} bytes, exceeding single-object limit {MAX_OBJECT_SIZE}"
                )));
            }
            Ok(())
        };
        check_size(first.x.len())?;
        let mut out = WriteGraph::from(&first);
        out.name = self.name.to_string();
        for graph in inputs {
            let graph = graph?;
            if graph.class_name != first.class_name {
                return Err(self.unsupported(format_args!(
                    "graph class mismatch across files ({} vs {})",
                    first.class_name, graph.class_name
                )));
            }
            check_size(out.x.len().saturating_add(graph.x.len()))?;
            out.x.extend(graph.x);
            out.y.extend(graph.y);
            if out.class != GraphClass::TGraph {
                out.ex_low.extend(graph.ex_low);
                out.ex_high.extend(graph.ex_high);
                out.ey_low.extend(graph.ey_low);
                out.ey_high.extend(graph.ey_high);
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Metadata keys: TParameter<T> (hadd-compatible merge), TObjString, TNamed
// ---------------------------------------------------------------------------

fn same_parameter_value(a: WriteParameterValue, b: WriteParameterValue) -> bool {
    use WriteParameterValue::{F32, F64};
    a == b
        || matches!((a, b), (F32(x), F32(y)) if x.is_nan() && y.is_nan())
        || matches!((a, b), (F64(x), F64(y)) if x.is_nan() && y.is_nan())
}

/// ROOT's `TParameter<T>::Merge` for a number: `mode` holds the parameter's `EStatusBits`, and the sum is the default.
/// `None` if the product or sum asked for overflowed.
fn merge_numbers<T: PartialOrd>(
    mode: u32,
    a: T,
    b: T,
    product: Option<T>,
    sum: Option<T>,
) -> Option<T> {
    let has = |bit| mode & bit != 0;
    if has(PARAM_K_MULTIPLY) {
        product
    } else if has(PARAM_K_MAX) {
        Some(if b > a { b } else { a })
    } else if has(PARAM_K_MIN) {
        Some(if b < a { b } else { a })
    } else if has(PARAM_K_LAST) {
        Some(b)
    } else if has(PARAM_K_FIRST) {
        Some(a)
    } else {
        sum
    }
}

/// ROOT's `TParameter<Bool_t>::Merge`: the product and the minimum are "and", the sum and the maximum "or".
fn merge_flags(mode: u32, a: bool, b: bool) -> bool {
    let has = |bit| mode & bit != 0;
    if has(PARAM_K_MULTIPLY) || has(PARAM_K_MIN) {
        a && b
    } else if has(PARAM_K_LAST) {
        b
    } else if has(PARAM_K_FIRST) && !has(PARAM_K_MAX) {
        a
    } else {
        a || b
    }
}

fn merge_param_values(
    full_path: &str,
    acc: WriteParameterValue,
    next: WriteParameterValue,
    mode: u32,
) -> Result<WriteParameterValue> {
    use WriteParameterValue::{Bool, F32, F64, I32, I64};
    let class = acc.class_name();
    let overflow = |a: i64, b: i64| {
        let (operation, sign) = match mode & PARAM_K_MULTIPLY {
            0 => ("addition", '+'),
            _ => ("multiplication", '*'),
        };
        Error::Unsupported(format!(
            "path {full_path:?}: {class} {operation} overflow ({a} {sign} {b})"
        ))
    };
    match (acc, next) {
        (Bool(a), Bool(b)) => Ok(Bool(merge_flags(mode, a, b))),
        (I32(a), I32(b)) => merge_numbers(mode, a, b, a.checked_mul(b), a.checked_add(b))
            .map(I32)
            .ok_or_else(|| overflow(a.into(), b.into())),
        (I64(a), I64(b)) => merge_numbers(mode, a, b, a.checked_mul(b), a.checked_add(b))
            .map(I64)
            .ok_or_else(|| overflow(a, b)),
        (F32(a), F32(b)) => {
            Ok(F32(merge_numbers(mode, a, b, Some(a * b), Some(a + b))
                .expect("floats do not overflow")))
        }
        (F64(a), F64(b)) => {
            Ok(F64(merge_numbers(mode, a, b, Some(a * b), Some(a + b))
                .expect("floats do not overflow")))
        }
        _ => Err(Error::Unsupported(format!(
            "path {full_path:?}: TParameter type mismatch across input files ({class} vs {})",
            next.class_name()
        ))),
    }
}

impl<I: InputSet + ?Sized> ObjectMerge<'_, I> {
    fn merge_parameters(&self) -> Result<WriteParameter> {
        let mut inputs = self.read_all(|file, key| {
            WriteParameter::try_from(&file.parameter(key)?).map_err(map_write_err)
        });
        let first = inputs.next().expect("sources is non-empty")?;
        let (mut value, mut bits) = (first.value, first.bits);
        for parameter in inputs {
            let next = parameter?.value;
            value = merge_param_values(self.path, value, next, first.bits)?;
            if !same_parameter_value(first.value, next) {
                bits &= !PARAM_K_IS_CONST;
            }
        }
        Ok(WriteParameter::new(self.name, value).with_bits(bits))
    }

    /// The first input's value of a metadata key; one that differs in a later input is an error if the policy says so.
    fn merge_metadata<T: PartialEq>(
        &self,
        class: &str,
        read: impl Fn(&RootFile<I::Source>, &Key) -> Result<T>,
        show: impl Fn(&T) -> String,
    ) -> Result<T> {
        let mut inputs = self.read_all(read);
        let first = inputs.next().expect("sources is non-empty")?;
        for item in inputs {
            let item = item?;
            if item != first
                && self.options.metadata_conflict == MetadataConflictPolicy::ErrorOnMismatch
            {
                return Err(self.unsupported(format_args!(
                    "metadata conflict on {class} ({} vs {})",
                    show(&first),
                    show(&item)
                )));
            }
        }
        Ok(first)
    }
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
    match (setting / 100, setting % 100) {
        _ if setting <= 0 => CodecFamily::None,
        (0, _) => CodecFamily::Zlib,
        (_, 0) => CodecFamily::None,
        (1 | 3, _) => CodecFamily::Zlib,
        (2, _) => CodecFamily::Lzma,
        (4, _) => CodecFamily::Lz4,
        (5, _) => CodecFamily::Zstd,
        (other, _) => CodecFamily::Other(other),
    }
}

/// The one codec whose baskets may be copied, or `None` if any may.
fn required_codec(options: &MergeOptions) -> Result<Option<CodecFamily>> {
    match options.target_compression {
        TargetCompression::Inherit => Ok(None),
        TargetCompression::Fixed(c) => {
            let setting = c.setting().map_err(map_write_err)?;
            Ok(Some(codec_family(setting)))
        }
    }
}

/// Whether the settings of a branch give the required codec. ROOT `TBranch::fCompress`: `< 0` (`-1`) inherits the
/// enclosing file's `fCompress`, while `>= 0` is an explicit per-branch setting (`0` = explicitly uncompressed).
fn branch_has_codec(required: Option<CodecFamily>, file_compress: u32, branch: &Branch) -> bool {
    let setting = if branch.compress >= 0 {
        branch.compress
    } else {
        file_compress as i32
    };
    required.is_none_or(|codec| codec_family(setting) == codec)
}

/// A C++ type name without surrounding blanks and `std::`.
fn bare_type(name: &str) -> &str {
    let name = name.trim();
    name.strip_prefix("std::").unwrap_or(name)
}

fn basic_cpp_kind(name: &str) -> Option<Kind> {
    Some(match bare_type(name) {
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

fn branch_to_spec(full_path: &str, branch: &Branch) -> Result<BranchSpec> {
    let name = &branch.name;
    let unsupported = |what: String| Error::Unsupported(format!("tree {full_path:?}: {what}"));
    if !branch.branches.is_empty() {
        return Err(unsupported(format!(
            "split branch {name:?} with {} sub-branches cannot be merged",
            branch.branches.len()
        )));
    }
    let [leaf] = branch.leaves.as_slice() else {
        return Err(unsupported(format!(
            "branch {name:?} has {} leaves (expected 1)",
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
            return Err(unsupported(format!(
                "branch {name:?} (TBranchElement {}, fType={}, fStreamerType={}) is not supported for merging",
                branch.class_name, branch.element_type, branch.streamer_type
            )));
        }
        let class = branch.class_name.trim();
        let kind = match bare_type(class) {
            "string" => Some(BranchKind::StdString),
            "TString" => Some(BranchKind::TString),
            _ => vector_element(class).and_then(|element| match basic_cpp_kind(element) {
                Some(kind) => Some(BranchKind::Vector(kind)),
                None => (bare_type(element) == "string").then_some(BranchKind::VectorString),
            }),
        };
        return match kind {
            Some(kind) => Ok(BranchSpec::new(name.clone(), kind)),
            None => Err(unsupported(format!(
                "branch {name:?} ({class}) is not supported for merging"
            ))),
        };
    }

    if branch.kind != "TBranch" {
        return Err(unsupported(format!(
            "branch {name:?} has unsupported kind {}",
            branch.kind
        )));
    }
    let kind = match (leaf.class.as_str(), leaf.unsigned) {
        ("TLeafO", _) => Kind::Bool,
        ("TLeafB", false) => Kind::I8,
        ("TLeafB", true) => Kind::U8,
        ("TLeafS", false) => Kind::I16,
        ("TLeafS", true) => Kind::U16,
        ("TLeafI", false) => Kind::I32,
        ("TLeafI", true) => Kind::U32,
        ("TLeafG" | "TLeafL", false) => Kind::I64,
        ("TLeafG" | "TLeafL", true) => Kind::U64,
        ("TLeafF", _) => Kind::F32,
        ("TLeafD", _) => Kind::F64,
        (other, _) => {
            return Err(unsupported(format!(
                "branch {name:?} has unsupported leaf class {other} for merging"
            )));
        }
    };
    let kind = match (&leaf.count, leaf.len) {
        (Some(counter), 1) => BranchKind::CountedArray {
            kind,
            counter: counter.clone(),
        },
        (Some(_), len) => {
            return Err(unsupported(format!(
                "counted branch {name:?} with fixed inner dimension {len} is not supported"
            )));
        }
        (None, 1) => BranchKind::Scalar(kind),
        (None, len @ 2..) => BranchKind::FixedArray {
            kind,
            len: len as usize,
        },
        (None, len) => {
            return Err(unsupported(format!(
                "branch {name:?} has invalid leaf length {len}"
            )));
        }
    };
    Ok(BranchSpec::new(name.clone(), kind))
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
    let mut seen: HashSet<&str> = HashSet::with_capacity(tree.branches.len());
    tree.branches
        .iter()
        .map(|b| {
            if !seen.insert(b.name.as_str()) {
                return Err(Error::Unsupported(format!(
                    "tree {full_path:?}: duplicate branch name {:?} cannot be merged",
                    b.name
                )));
            }
            branch_to_spec(full_path, b)
        })
        .collect()
}

/// The branches of input tree `idx` in the order of `specs`, the first input's schema, which they must match.
fn align_branches<'a>(
    full_path: &str,
    specs: &[BranchSpec],
    idx: usize,
    tree: &'a ReadTree,
    tree_specs: &[BranchSpec],
) -> Result<Vec<&'a Branch>> {
    let unsupported = |what: String| Error::Unsupported(format!("tree {full_path:?}: {what}"));
    if tree_specs.len() != specs.len() {
        return Err(unsupported(format!(
            "branch count mismatch in input file {idx} ({} vs {})",
            tree_specs.len(),
            specs.len()
        )));
    }
    let by_name: HashMap<&str, usize> = tree_specs
        .iter()
        .enumerate()
        .map(|(i, s)| (s.name.as_str(), i))
        .collect();
    specs
        .iter()
        .map(|spec| {
            let name = spec.name.as_str();
            let &at = by_name.get(name).ok_or_else(|| {
                unsupported(format!("branch {name:?} missing in input file {idx}"))
            })?;
            if tree_specs[at] != *spec {
                return Err(unsupported(format!(
                    "branch {name:?} schema mismatch in input file {idx}"
                )));
            }
            Ok(&tree.branches[at])
        })
        .collect()
}

/// Check that every counted array comes after its integer counter, as a `TreeWriter` needs.
fn check_counters_precede(full_path: &str, specs: &[BranchSpec]) -> Result<()> {
    let mut counters: HashSet<&str> = HashSet::new();
    for spec in specs {
        match &spec.kind {
            BranchKind::Scalar(kind) if is_counter_kind(*kind) => {
                counters.insert(&spec.name);
            }
            BranchKind::CountedArray { counter, .. } if !counters.contains(counter.as_str()) => {
                return Err(Error::Unsupported(format!(
                    "tree {full_path:?}: counted branch {:?} references counter {counter:?}, which must appear as an earlier integer scalar branch",
                    spec.name
                )));
            }
            _ => {}
        }
    }
    Ok(())
}

// --- Copying baskets as they are ---

/// A basket in an input file, as its branch lists it.
struct ListedBasket<'a> {
    file_idx: usize,
    branch_idx: usize,
    branch: &'a Branch,
    /// The bytes of one entry, where the schema fixes them.
    entry_width: Option<usize>,
    seek: u64,
    nbytes: usize,
    /// Its first entry in the merged tree.
    first_entry: u64,
    entries: i64,
}

/// A basket to write under a new key, its payload unchanged.
struct PlannedBasket<'a> {
    branch_idx: usize,
    branch: &'a str,
    title: String,
    first_entry: u64,
    entries: usize,
    buffer_size: usize,
    nev_buf_size: i32,
    obj_len: usize,
    last: usize,
    payload: BasketPayload,
}

enum BasketPayload {
    InFile(FileBasket),
    Packed(Vec<u8>),
}

#[derive(Clone, Copy)]
struct FileBasket {
    file_idx: usize,
    seek: u64,
    nbytes: usize,
    key_len: usize,
}

/// The compressed and uncompressed length of the block whose 9-byte header starts `block`; `None` unless its codec is
/// the required one, or any known one when none is required.
fn block_lengths(block: &[u8], required: Option<CodecFamily>) -> Option<(usize, usize)> {
    let header: &[u8; 9] = block.first_chunk()?;
    let codec = match &header[..2] {
        b"ZL" => CodecFamily::Zlib,
        b"L4" => CodecFamily::Lz4,
        b"ZS" => CodecFamily::Zstd,
        b"XZ" => CodecFamily::Lzma,
        _ => return None,
    };
    let u24 =
        |at: usize| u32::from_le_bytes([header[at], header[at + 1], header[at + 2], 0]) as usize;
    required
        .is_none_or(|required| required == codec)
        .then(|| (u24(3), u24(6)))
}

fn verify_compressed_blocks(
    payload: &[u8],
    expected_obj_len: usize,
    required: Option<CodecFamily>,
) -> bool {
    let (mut rest, mut total) = (payload, 0usize);
    while !rest.is_empty() {
        let Some((compressed, uncompressed)) = block_lengths(rest, required) else {
            return false;
        };
        let Some(next) = rest.get(9 + compressed..) else {
            return false;
        };
        total = total.saturating_add(uncompressed);
        rest = next;
    }
    total == expected_obj_len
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
            let from = (offset - ranges[at].0) as usize;
            if from + len > raws[at].len() {
                return Err(Error::SourceChanged(format!(
                    "source returned {} bytes for range of {} bytes at byte {}",
                    raws[at].len(),
                    ranges[at].1,
                    ranges[at].0
                )));
            }
            Ok(SpanSlice {
                buf: Arc::clone(&raws[at]),
                range: from..from + len,
            })
        })
        .collect()
}

/// List the baskets a branch has in its file, for a tree whose entries start at `offset` in the merged tree. Returns
/// the entry after the last of them, or `None` if the branch's basket arrays do not make sense.
fn list_baskets<'a>(
    listed: &mut Vec<ListedBasket<'a>>,
    file_idx: usize,
    (branch_idx, branch): (usize, &'a Branch),
    entry_width: Option<usize>,
    offset: u64,
) -> Option<i64> {
    let count = usize::try_from(branch.write_basket).ok()?;
    if count == 0 {
        return Some(0);
    }
    let seeks = branch.basket_seek.get(..count)?;
    let sizes = branch.basket_bytes.get(..count)?;
    let entries = branch.basket_entry.get(..=count)?;
    if entries[0] != 0 {
        return None;
    }
    for ((&seek, &nbytes), bounds) in seeks.iter().zip(sizes).zip(entries.windows(2)) {
        let (first, next) = (bounds[0], bounds[1]);
        if seek <= 0 || nbytes <= 0 || next <= first {
            return None;
        }
        listed.push(ListedBasket {
            file_idx,
            branch_idx,
            branch,
            entry_width,
            seek: seek as u64,
            nbytes: nbytes as usize,
            first_entry: offset + first as u64,
            entries: next - first,
        });
    }
    Some(entries[count])
}

/// Check the key and header of every listed basket, without loading whole payloads, and plan to copy them. `None` if
/// one of them cannot be copied as it is. The new keys have `title`, or that of the old key.
fn plan_baskets<'a, I: InputSet + ?Sized>(
    inputs: &I,
    listed: &[ListedBasket<'a>],
    codec: Option<CodecFamily>,
    title: Option<&str>,
) -> Result<Option<Vec<PlannedBasket<'a>>>> {
    let mut plan = Vec::with_capacity(listed.len());
    for in_file in listed.chunk_by(|a, b| a.file_idx == b.file_idx) {
        let copyable = inputs.with_file(in_file[0].file_idx, |file| {
            for chunk in in_file.chunks(PREFLIGHT_BASKET_BATCH) {
                let spans: Vec<(u64, u64)> = chunk
                    .iter()
                    .map(|b| (b.seek, b.nbytes.min(BASKET_HEADER_PROBE) as u64))
                    .collect();
                for (basket, probe) in chunk.iter().zip(read_spans_zero_gap(file, &spans)?) {
                    match plan_basket(file, basket, &probe, codec, title)? {
                        Some(planned) => plan.push(planned),
                        None => return Ok(false),
                    }
                }
            }
            Ok(true)
        })?;
        if !copyable {
            return Ok(None);
        }
    }
    Ok(Some(plan))
}

/// Plan to copy one basket whose first bytes are `probe`, as [`plan_baskets`] says.
fn plan_basket<'a, S: ByteSource>(
    file: &RootFile<S>,
    basket: &ListedBasket<'a>,
    probe: &[u8],
    codec: Option<CodecFamily>,
    title: Option<&str>,
) -> Result<Option<PlannedBasket<'a>>> {
    let (seek, nbytes) = (basket.seek, basket.nbytes);
    // The probe holds the key and the header of the first compressed block, unless the names in the key are long.
    let mut longer;
    let mut head = probe;
    if parse_key(&mut Cursor::new(head, seek)).is_err() {
        longer = file.read(seek, nbytes.min(i16::MAX as usize + 32))?;
        head = &longer;
    }
    let Ok(key) = parse_key(&mut Cursor::new(head, seek)) else {
        return Ok(None);
    };
    let key_len = key.key_len as usize;
    let need = key_len.saturating_add(9).min(nbytes);
    if head.len() < need {
        longer = file.read(seek, need)?;
        head = &longer;
    }

    let mut c = Cursor::new(head, seek);
    let Ok(key) = parse_key(&mut c) else {
        return Ok(None);
    };
    let (Ok(version), Ok(buffer_size), Ok(nev_buf_size), Ok(nev_buf), Ok(last), Ok(flag)) =
        (c.u16(), c.i32(), c.i32(), c.i32(), c.i32(), c.u8())
    else {
        return Ok(None);
    };
    if key.seek_key != seek
        || key.nbytes as usize != nbytes
        || key.class_name != "TBasket"
        || key.name != basket.branch.name
        || !(2..=3).contains(&version)
        || nev_buf_size < 0
        || nev_buf <= 0
        || i64::from(nev_buf) != basket.entries
        || flag != 0
        || c.pos() > key_len
        || key_len > nbytes
    {
        return Ok(None);
    }
    let entries = nev_buf as usize;
    let obj_len = key.obj_len as usize;
    let payload_len = nbytes - key_len;
    if obj_len > MAX_OBJECT_SIZE || payload_len > obj_len {
        return Ok(None);
    }
    // The bytes of the entries, before the table of entry offsets that a variable-size branch ends with.
    let data_len = match usize::try_from(last)
        .ok()
        .and_then(|l| l.checked_sub(key_len))
    {
        Some(len) if len <= obj_len => len,
        _ => return Ok(None),
    };

    // Entry offsets count from the start of the key, so a payload with a table of them is only valid under a key of
    // the same length; one without can go under any key.
    let new_title = title.unwrap_or(&key.title);
    let new_key_len = dst_basket_key_len(&key.name, new_title);
    let same_layout = if basket.branch.entry_offset_len > 0 {
        key_len == new_key_len && key.title == new_title
    } else {
        data_len == obj_len
            && match basket.entry_width {
                Some(width) => entries.checked_mul(width) == Some(data_len),
                None => data_len % entries == 0,
            }
    };
    if !same_layout || new_key_len > i16::MAX as usize {
        return Ok(None);
    }

    if payload_len < obj_len {
        let first_block = head.get(key_len..).unwrap_or_default();
        let Some((compressed, uncompressed)) = block_lengths(first_block, codec) else {
            return Ok(None);
        };
        let blocks_fit = match (9 + compressed).cmp(&payload_len) {
            Ordering::Equal => uncompressed == obj_len,
            // A basket of more than 16 MiB, in several blocks: follow them all.
            Ordering::Less => {
                let payload = file.read(seek + key_len as u64, payload_len)?;
                verify_compressed_blocks(&payload, obj_len, codec)
            }
            Ordering::Greater => false,
        };
        if !blocks_fit {
            return Ok(None);
        }
    }

    Ok(Some(PlannedBasket {
        branch_idx: basket.branch_idx,
        branch: &basket.branch.name,
        title: new_title.to_string(),
        first_entry: basket.first_entry,
        entries,
        buffer_size: positive_or(buffer_size, DEFAULT_BASKET_SIZE),
        nev_buf_size,
        obj_len,
        last: new_key_len + data_len,
        payload: BasketPayload::InFile(FileBasket {
            file_idx: basket.file_idx,
            seek,
            nbytes,
            key_len,
        }),
    }))
}

fn positive_or(size: i32, default: usize) -> usize {
    usize::try_from(size)
        .ok()
        .filter(|&size| size > 0)
        .unwrap_or(default)
}

/// Hand each planned basket and its payload to `write`, in order, reading the payloads in bounded batches.
fn copy_baskets<I: InputSet + ?Sized>(
    inputs: &I,
    plan: &[PlannedBasket],
    mut write: impl FnMut(&PlannedBasket, &[u8]) -> Result<()>,
) -> Result<()> {
    let mut rest = plan;
    while let Some(first) = rest.first() {
        let file_idx = match &first.payload {
            BasketPayload::InFile(basket) => basket.file_idx,
            BasketPayload::Packed(payload) => {
                write(first, payload)?;
                rest = &rest[1..];
                continue;
            }
        };
        let mut budget = 0usize;
        let batch: Vec<FileBasket> = rest
            .iter()
            .map_while(|planned| match planned.payload {
                BasketPayload::InFile(basket) if basket.file_idx == file_idx => Some(basket),
                _ => None,
            })
            .take_while(|basket| {
                let first = budget == 0;
                budget = budget.saturating_add(basket.nbytes);
                first || budget <= FAST_COPY_READ_BUDGET
            })
            .collect();
        let spans: Vec<(u64, u64)> = batch.iter().map(|b| (b.seek, b.nbytes as u64)).collect();
        let (planned, later) = rest.split_at(batch.len());
        inputs.with_file(file_idx, |file| {
            let raws = file.read_span_slices(&spans)?;
            for ((planned, basket), raw) in planned.iter().zip(&batch).zip(raws) {
                let payload = raw.as_slice().get(basket.key_len..).ok_or_else(|| {
                    Error::format(
                        basket.seek,
                        "raw basket shorter than its key header during fast copy",
                    )
                })?;
                write(planned, payload)?;
            }
            Ok(())
        })?;
        rest = later;
    }
    Ok(())
}

/// The `fMaximum` of integer counter branches (`TLeafB`/`TLeafS`/`TLeafI`/`TLeafL`/`TLeafG`) as a tree's record gives
/// it, without reading baskets. A counter whose leaf does not have `fIsRange` set is left out (the caller then scans
/// its column).
fn extract_counter_maxima_from_tree_record<S: ByteSource>(
    file: &RootFile<S>,
    key: &Key,
    counter_names: &HashSet<&str>,
) -> Result<HashMap<String, i32>> {
    let (object, origin) = file.read_object(key)?;
    let (record, origin) = tree_record(&key.class_name, &object, origin)?;
    let (tree, extras) = parse_tree_with_extras(record, origin)?;
    let branches = schema_agnostic_tree::flatten_branches(&tree).unwrap_or_default();
    Ok(branches
        .iter()
        .zip(&extras.branches)
        .filter(|((path, _), _)| counter_names.contains(path.as_str()))
        .filter_map(|((path, _), extra)| {
            let maxima = extra.leaf_ranges.values().map(|range| range.max);
            let max = maxima.filter(|&max| max >= 0).max()?;
            Some((path.clone(), max.min(i32::MAX.into()) as i32))
        })
        .collect())
}

/// The largest value of an integer counter branch, at most `i32::MAX`, from its baskets.
fn scan_counter_branch_max<S: ByteSource>(
    file: &RootFile<S>,
    tree: &ReadTree,
    branch: &Branch,
    kind: Kind,
    batch_entries: usize,
) -> Result<i32> {
    let step = i64::try_from(batch_entries).unwrap_or(i64::MAX).max(1);
    let mut largest = 0u64;
    for batch in file.iter_branches(tree, &[branch], step)? {
        let values = batch?.pop().expect("single branch batch");
        let column = values_to_scalar_column(values, kind)?;
        for row in 0..column.len() {
            let count = counter_value_at(&column, row).expect("an integer column");
            largest = largest.max(count.map_err(|negative| {
                Error::format(
                    0,
                    format!(
                        "counter branch {:?} has negative count {negative}",
                        branch.name
                    ),
                )
            })?);
        }
    }
    Ok(largest.min(i32::MAX as u64) as i32)
}

impl<I: InputSet + ?Sized> ObjectMerge<'_, I> {
    /// Merge a `TTree`/`TNtuple`/`TNtupleD`.
    fn merge_trees<W: Write + Seek>(
        &self,
        compression: Compression,
        fw: &mut FileWriter<W>,
    ) -> Result<TreeMergeResult> {
        let full_path = self.path;
        let trees = self
            .read_all(|file, _| file.tree_at(full_path))
            .collect::<Result<Vec<_>>>();
        let Some(trees) = self.or_skip(trees)? else {
            return Ok(TreeMergeResult::Skipped);
        };

        if self.options.fast_tree_copy
            && schema_agnostic_tree::try_schema_agnostic_tree_merge(
                self.inputs,
                self.dir,
                full_path,
                self.name,
                self.sources,
                &trees,
                self.options,
                compression,
                fw,
            )?
            .is_some()
        {
            return Ok(TreeMergeResult::FastCopied);
        }

        // Every input tree's branches in the order of the first one's, matched by name.
        let Some(specs) = self.or_skip(tree_to_specs(full_path, &trees[0]))? else {
            return Ok(TreeMergeResult::Skipped);
        };
        let mut aligned: Vec<Vec<&Branch>> = vec![trees[0].branches.iter().collect()];
        for (idx, tree) in trees.iter().enumerate().skip(1) {
            let Some(tree_specs) = self.or_skip(tree_to_specs(full_path, tree))? else {
                return Ok(TreeMergeResult::Skipped);
            };
            aligned.push(align_branches(full_path, &specs, idx, tree, &tree_specs)?);
        }
        // Before a TreeWriter is made: nothing may be written of a tree that is skipped.
        if self
            .or_skip(check_counters_precede(full_path, &specs))?
            .is_none()
        {
            return Ok(TreeMergeResult::Skipped);
        }

        let mut total_entries = 0u64;
        for t in &trees {
            let entries = u64::try_from(t.entries).map_err(|_| {
                Error::format(
                    0,
                    format!("tree {full_path:?} has negative entry count {}", t.entries),
                )
            })?;
            total_entries = total_entries
                .checked_add(entries)
                .filter(|&sum| sum <= i64::MAX as u64)
                .ok_or_else(|| {
                    Error::Unsupported(format!(
                        "tree {full_path:?}: merged entry count overflows i64"
                    ))
                })?;
        }

        // Preserve input fBasketSize unless caller explicitly requested a custom basket size.
        let asked = self.options.write.basket_size;
        let basket_size =
            if self.options.explicit_basket_size || (asked != DEFAULT_BASKET_SIZE && asked != 0) {
                asked
            } else {
                let sizes = trees[0]
                    .branches
                    .iter()
                    .map(|b| positive_or(b.basket_size, 0));
                match sizes.max() {
                    None | Some(0) => DEFAULT_BASKET_SIZE,
                    Some(size) => size.min(MAX_INHERITED_BASKET_SIZE),
                }
            };
        let title = trees[0].title.clone();

        if self.options.fast_tree_copy {
            if let Some(plan) = self.plan_fast_copy(&trees, &aligned, &specs)? {
                let counter_maxima = self.counter_maxima(&trees, &aligned, &specs)?;
                let mut tw = fw
                    .create_tree(self.dir, self.name, &title, specs)
                    .map_err(map_write_err)?;
                tw.basket_size = basket_size;
                copy_baskets(self.inputs, &plan, |basket, payload| {
                    tw.append_raw_basket(
                        basket.branch_idx,
                        basket.buffer_size,
                        basket.nev_buf_size,
                        basket.entries,
                        basket.first_entry,
                        basket.obj_len,
                        basket.last,
                        payload,
                    )
                    .map_err(map_write_err)
                })?;
                for (branch_idx, max) in counter_maxima {
                    tw.raise_counter_max(branch_idx, max);
                }
                tw.set_total_entries(total_entries).map_err(map_write_err)?;
                tw.finish().map_err(map_write_err)?;
                return Ok(TreeMergeResult::FastCopied);
            }
        }

        let mut tw = fw
            .create_tree(self.dir, self.name, &title, specs.clone())
            .map_err(map_write_err)?;
        tw.basket_size = basket_size;
        for (((file_idx, _), tree), branches) in self.sources.iter().zip(&trees).zip(&aligned) {
            if tree.entries > 0 {
                self.inputs.with_file(*file_idx, |file| {
                    self.reencode_tree(file, tree, branches, &specs, &mut tw)
                })?;
            }
        }
        tw.finish().map_err(map_write_err)?;
        Ok(TreeMergeResult::Reencoded)
    }

    /// Preflight all baskets of all input trees to decide whether fast raw-basket copying can succeed cleanly.
    /// Returns `Ok(Some(plan))` when every basket passes every invariant, `Ok(None)` when we must fall back
    /// to bounded-batch decode/re-encode, or `Err` on I/O/corruption errors.
    fn plan_fast_copy<'t>(
        &self,
        trees: &[ReadTree],
        aligned: &[Vec<&'t Branch>],
        specs: &[BranchSpec],
    ) -> Result<Option<Vec<PlannedBasket<'t>>>> {
        let codec = required_codec(self.options)?;
        let mut listed = Vec::new();
        let mut offset = 0u64;
        for ((&(file_idx, _), tree), branches) in self.sources.iter().zip(trees).zip(aligned) {
            let file_compress = match codec {
                Some(_) => self
                    .inputs
                    .with_file(file_idx, |f| Ok(f.header().compress))?,
                None => 0,
            };
            for (branch_idx, (&branch, spec)) in branches.iter().zip(specs).enumerate() {
                let baskets = &mut listed;
                let width = spec.kind.fixed_entry_width();
                if !branch.embedded_baskets.is_empty()
                    || branch.kept_unread.is_some()
                    || spec.kind.is_variable() != (branch.entry_offset_len > 0)
                    || !branch_has_codec(codec, file_compress, branch)
                    || list_baskets(baskets, file_idx, (branch_idx, branch), width, offset)
                        != Some(tree.entries)
                {
                    return Ok(None);
                }
            }
            offset += tree.entries as u64;
        }
        plan_baskets(self.inputs, &listed, codec, Some(self.name))
    }

    /// The largest value of each counter of a counted array over all inputs, by branch index: from
    /// `TLeaf*::fMaximum` where the tree's record has it, else from the counter's baskets.
    fn counter_maxima(
        &self,
        trees: &[ReadTree],
        aligned: &[Vec<&Branch>],
        specs: &[BranchSpec],
    ) -> Result<Vec<(usize, i32)>> {
        let names: HashSet<&str> = specs
            .iter()
            .filter_map(|spec| match &spec.kind {
                BranchKind::CountedArray { counter, .. } => Some(counter.as_str()),
                _ => None,
            })
            .collect();
        let mut maxima: Vec<(usize, i32)> = (0..specs.len())
            .filter(|&at| names.contains(specs[at].name.as_str()))
            .map(|at| (at, 0))
            .collect();
        if maxima.is_empty() {
            return Ok(maxima);
        }
        for (((file_idx, key), tree), branches) in self.sources.iter().zip(trees).zip(aligned) {
            self.inputs.with_file(*file_idx, |file| {
                let stored = extract_counter_maxima_from_tree_record(file, key, &names)?;
                for (at, max) in &mut maxima {
                    let BranchKind::Scalar(kind) = specs[*at].kind else {
                        unreachable!("counters are checked to be scalars");
                    };
                    let batch = self.options.tree_batch_entries;
                    let of_file = match stored.get(&specs[*at].name) {
                        Some(&max) => max,
                        None => scan_counter_branch_max(file, tree, branches[*at], kind, batch)?,
                    };
                    *max = of_file.max(*max);
                }
                Ok(())
            })?;
        }
        Ok(maxima)
    }

    /// Decode one input tree in bounded batches and write its entries, reading its numeric branches together.
    fn reencode_tree<W: Write + Seek>(
        &self,
        file: &RootFile<I::Source>,
        tree: &ReadTree,
        branches: &[&Branch],
        specs: &[BranchSpec],
        tw: &mut TreeWriter<'_, W>,
    ) -> Result<()> {
        let mut write_batch = |range: Range<i64>, numeric: Vec<Values>| {
            let mut numeric = numeric.into_iter();
            let columns = branches
                .iter()
                .zip(specs)
                .map(|(branch, spec)| match &spec.kind {
                    BranchKind::StdString => file
                        .read_strings(branch, range.start, range.end)
                        .map(Column::StdString),
                    BranchKind::TString => file
                        .read_strings(branch, range.start, range.end)
                        .map(Column::TString),
                    BranchKind::VectorString => file
                        .read_string_vectors(branch, range.start, range.end)
                        .map(Column::VectorString),
                    _ => {
                        let values = numeric.next().expect("values of every numeric branch");
                        values_to_branch_column(branch, spec, values)
                    }
                })
                .collect::<Result<Vec<Column>>>()?;
            tw.fill_batch(&columns).map_err(map_write_err)
        };
        let batch = i64::try_from(self.options.tree_batch_entries)
            .unwrap_or(i64::MAX)
            .max(1);
        let numeric: Vec<&Branch> = branches
            .iter()
            .zip(specs)
            .filter(|(_, spec)| {
                !matches!(
                    spec.kind,
                    BranchKind::StdString | BranchKind::TString | BranchKind::VectorString
                )
            })
            .map(|(&branch, _)| branch)
            .collect();
        if numeric.is_empty() {
            for range in tree.cluster_ranges(batch) {
                write_batch(range, Vec::new())?;
            }
            return Ok(());
        }
        let mut batches = file.iter_branches(tree, &numeric, batch)?;
        while let Some(batch) = batches.next_with_range() {
            let (range, values) = batch?;
            write_batch(range, values)?;
        }
        Ok(())
    }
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
    let missing_counts = |what: &str| {
        Error::format(
            0,
            format!("{what} branch {:?} read without entry counts", branch.name),
        )
    };
    match &spec.kind {
        BranchKind::Scalar(kind) => values_to_scalar_column(vals, *kind),
        BranchKind::FixedArray { kind, len } => Ok(Column::FixedArray {
            kind: *kind,
            len: *len,
            values: vals.bytes,
        }),
        BranchKind::CountedArray { kind, counter } => Ok(Column::Counted {
            counter: counter.clone(),
            kind: *kind,
            counts: vals.counts.ok_or_else(|| missing_counts("counted"))?,
            values: vals.bytes,
        }),
        BranchKind::Vector(kind) => Ok(Column::Vector {
            kind: *kind,
            counts: vals.counts.ok_or_else(|| missing_counts("vector"))?,
            values: vals.bytes,
        }),
        _ => unreachable!("values_to_branch_column only called for numeric branch kinds"),
    }
}

// ---------------------------------------------------------------------------
// Format 1.0 ROOT::RNTuple merging
// ---------------------------------------------------------------------------

/// The writer's description of the field `id` of `nt` with its default column encodings, or an error naming the
/// RNTuple at `path` when the writer has no such field.
fn field_spec(nt: &RNTuple, id: usize, path: &str) -> Result<FieldSpec> {
    let field = &nt.fields[id];
    let refuse = |why: String| Err(Error::Unsupported(format!("RNTuple {path:?}: {why}")));
    let (name, type_name) = (|| nt.path(id), field.type_name.as_str());
    if field.projected_from.is_some() {
        return refuse(format!("projected field {:?} cannot be merged", name()));
    }
    let subfields = field.children.len();
    let item = || field_spec(nt, field.children[0], path);
    match field.structure {
        Structure::Plain if field.repetitions > 0 => {
            if subfields != 1 {
                return refuse(format!(
                    "repetitive field {:?} ({type_name}) with {subfields} subfields is not supported for merging",
                    name()
                ));
            }
            let Ok(size) = usize::try_from(field.repetitions) else {
                return refuse(format!(
                    "array field {:?} repetition count {} overflows usize",
                    name(),
                    field.repetitions
                ));
            };
            Ok(FieldSpec::array(size, item()?))
        }
        Structure::Plain if type_name == "std::string" => Ok(FieldSpec::String),
        Structure::Plain if subfields != 0 => refuse(format!(
            "plain wrapper field {:?} ({type_name}) is not supported for merging",
            name()
        )),
        Structure::Plain => Ok(match type_name {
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
            _ => {
                return refuse(format!(
                    "field {:?} has unsupported type {type_name:?} for merging",
                    name()
                ))
            }
        }),
        Structure::Collection if subfields != 1 => refuse(format!(
            "collection field {:?} ({type_name}) has {subfields} subfields (expected 1)",
            name()
        )),
        Structure::Collection => {
            let item = item()?;
            if type_name.starts_with("std::optional<") {
                Ok(FieldSpec::optional(item))
            } else if type_name.starts_with("ROOT::VecOps::RVec<") {
                Ok(FieldSpec::rvec(item))
            } else if type_name.starts_with("std::vector<") || type_name.is_empty() {
                Ok(FieldSpec::vector(item))
            } else {
                refuse(format!(
                    "collection field {:?} of type {type_name:?} is not supported for merging",
                    name()
                ))
            }
        }
        Structure::Record => {
            let members = field
                .children
                .iter()
                .map(|&child| Ok((nt.fields[child].name.clone(), field_spec(nt, child, path)?)));
            Ok(FieldSpec::record(
                type_name,
                members.collect::<Result<_>>()?,
            ))
        }
        other => refuse(format!(
            "field {:?} has unsupported structure {other:?} for merging",
            name()
        )),
    }
}

/// The top-level fields of `nt` in order, as the writer describes them.
fn top_field_specs(nt: &RNTuple, path: &str) -> Result<Vec<(String, FieldSpec)>> {
    let mut seen = HashSet::new();
    let mut specs = Vec::new();
    for field in nt.top_fields() {
        if !seen.insert(&field.name) {
            return Err(Error::Unsupported(format!(
                "RNTuple {path:?}: duplicate top-level field {:?} cannot be merged",
                field.name
            )));
        }
        specs.push((field.name.clone(), field_spec(nt, field.id, path)?));
    }
    Ok(specs)
}

/// `spec` with the column type its field has in every input, where they agree on one the writer can produce.
/// `fields` is that field in each input.
fn with_agreed_encoding(fields: &[(&RNTuple, usize)], spec: FieldSpec) -> FieldSpec {
    let child = |nth: usize, spec: FieldSpec| {
        let children: Vec<_> = fields
            .iter()
            .map(|&(nt, id)| (nt, nt.fields[id].children[nth]))
            .collect();
        with_agreed_encoding(&children, spec)
    };
    let spec = match spec {
        FieldSpec::Array { size, item } => return FieldSpec::array(size, child(0, *item)),
        FieldSpec::Record { type_name, fields } => {
            let members = fields.into_iter().enumerate();
            let fields = members
                .map(|(nth, (name, spec))| (name, child(nth, spec)))
                .collect();
            return FieldSpec::Record { type_name, fields };
        }
        FieldSpec::Vector(item) => FieldSpec::vector(child(0, *item)),
        FieldSpec::RVec(item) => FieldSpec::rvec(child(0, *item)),
        FieldSpec::Optional(item) => FieldSpec::optional(child(0, *item)),
        leaf => leaf,
    };
    let primary_column = |&(nt, id): &(&RNTuple, usize)| {
        let columns = nt.fields[id]
            .columns
            .iter()
            .map(|&column| &nt.columns[column]);
        let mut primary = columns.filter(|c| c.representation == 0 && c.index == 0);
        primary.next().map(|c| c.column_type)
    };
    let Some(column) = primary_column(&fields[0]) else {
        return spec;
    };
    let writable = match leaf_info(&spec) {
        Some((.., split, plain)) => {
            column == split
                || column == plain
                || (spec == FieldSpec::Char && column == ColumnType::Int8)
        }
        None => column.is_index(),
    };
    if writable && fields.iter().all(|f| primary_column(f) == Some(column)) {
        spec.with_encoding(ColumnEncoding::Explicit(column))
    } else {
        spec
    }
}

/// Whether two fields have the same name, type and subfields.
fn same_field((a, a_id): (&RNTuple, usize), (b, b_id): (&RNTuple, usize)) -> bool {
    let (fa, fb) = (&a.fields[a_id], &b.fields[b_id]);
    fa.name == fb.name
        && fa.structure == fb.structure
        && fa.type_name == fb.type_name
        && fa.repetitions == fb.repetitions
        && fa.children.len() == fb.children.len()
        && (fa.children.iter().zip(&fb.children)).all(|(&ca, &cb)| same_field((a, ca), (b, cb)))
}

/// The columns of `nt` in the order of the writer's `columns`, when both list the same top-level fields in the same
/// order and every column is stored just as the writer stores it (one representation, not deferred, same type).
fn matching_columns(nt: &RNTuple, names: &[&str], columns: &[ColumnType]) -> Option<Vec<usize>> {
    /// Append the columns of a field and its subfields, each with the index it must have in its field.
    fn collect(nt: &RNTuple, id: usize, out: &mut Vec<(usize, u16)>) -> Option<()> {
        let field = &nt.fields[id];
        let own_columns = match field.structure {
            Structure::Record => 0,
            Structure::Plain if field.repetitions > 0 => 0,
            Structure::Plain if field.type_name == "std::string" => {
                field.children.is_empty().then_some(2)?
            }
            _ => 1,
        };
        if field.columns.len() != own_columns {
            return None;
        }
        out.extend(field.columns.iter().copied().zip(0..));
        field
            .children
            .iter()
            .try_for_each(|&child| collect(nt, child, out))
    }

    let top = nt.top_fields();
    if !top
        .iter()
        .map(|f| f.name.as_str())
        .eq(names.iter().copied())
    {
        return None;
    }
    let mut found = Vec::with_capacity(columns.len());
    for field in top {
        collect(nt, field.id, &mut found)?;
    }
    let same = found.len() == columns.len()
        && nt.columns.len() == columns.len()
        && found.iter().zip(columns).all(|(&(id, index), &expected)| {
            let column = &nt.columns[id];
            column.representation == 0
                && column.index == index
                && column.column_type == expected
                && Some(column.bits) == expected.fixed_bits()
                && column.first_element == 0
                && !column.suppressed_until_first
                && column.value_range.is_none()
        });
    same.then(|| found.into_iter().map(|(id, _)| id).collect())
}

/// Bytes of the checksum that follows a page on disk.
fn page_checksum_len(page: &Page) -> usize {
    if page.checksum {
        8
    } else {
        0
    }
}

/// Bytes a page takes uncompressed, without its checksum, or `None` when it cannot be copied as it is.
fn sealed_page_len(page: &Page, bits: u16, compression: u32) -> Option<usize> {
    let packed = (u64::from(page.elements) * u64::from(bits)).div_ceil(8);
    let size_fits = if compression == 0 {
        page.locator.size == packed
    } else {
        page.locator.size <= packed
    };
    let packed = usize::try_from(packed).ok()?;
    let in_limits = (1..=i32::MAX as u32).contains(&page.elements)
        && packed.checked_add(page_checksum_len(page))? <= MAX_OBJECT_SIZE;
    (size_fits && in_limits).then_some(packed)
}

/// How to copy the pages of every input as they are, without decompressing them.
struct SealedCopy {
    /// For each input, its columns in the writer's order.
    columns: Vec<Vec<usize>>,
    /// The one codec the pages may have, or `None` if any may.
    codec: Option<CodecFamily>,
    /// The compression setting to record for a column without pages, instead of the input's.
    empty_compression: Option<u32>,
}

/// The plan to copy all pages of the inputs unchanged into a writer of the columns `columns`, if they can be.
fn plan_sealed_copy(
    ntuples: &[RNTuple],
    names: &[&str],
    columns: &[ColumnType],
    target: TargetCompression,
    options: &RNTupleWriteOptions,
) -> Option<SealedCopy> {
    if options.cluster_entries != 0 || names.is_empty() {
        return None;
    }
    let (codec, empty_compression) = match target {
        TargetCompression::Inherit => (None, None),
        TargetCompression::Fixed(_) => {
            let codec = codec_family(options.compression.setting().ok()?);
            if matches!(codec, CodecFamily::Lzma | CodecFamily::Other(_)) {
                return None;
            }
            let setting = options.compression.effective_setting().ok()?;
            (Some(codec), Some(setting as u32))
        }
    };
    let columns = ntuples
        .iter()
        .map(|nt| {
            matching_columns(nt, names, columns).filter(|ids| {
                let copyable = |cluster: &Cluster, id: usize| {
                    let range = &cluster.columns[id];
                    let found = codec_family(range.compression as i32);
                    let codec_fits = match codec {
                        Some(codec) => range.pages.is_empty() || found == codec,
                        None => !matches!(found, CodecFamily::Other(_)),
                    };
                    let bits = nt.columns[id].bits;
                    codec_fits
                        && !(range.suppressed || range.unknown_zeros || range.zeros != 0)
                        && (range.pages.iter())
                            .all(|page| sealed_page_len(page, bits, range.compression).is_some())
                };
                nt.clusters.iter().filter(|c| c.entries != 0).all(|c| {
                    c.entries < 1 << 56
                        && c.columns.len() == nt.columns.len()
                        && ids.iter().all(|&id| copyable(c, id))
                })
            })
        })
        .collect::<Option<_>>()?;
    Some(SealedCopy {
        columns,
        codec,
        empty_compression,
    })
}

/// Read the pages of one cluster, checking each one's checksum and block headers, for the writer to append.
fn read_sealed_cluster<S: ByteSource>(
    file: &RootFile<S>,
    nt: &RNTuple,
    cluster_index: usize,
    columns: &[usize],
    plan: &SealedCopy,
    path: &str,
) -> Result<Vec<SealedColumn>> {
    let ranges = &nt.clusters[cluster_index].columns;
    let spans: Vec<(u64, u64)> = columns
        .iter()
        .flat_map(|&id| &ranges[id].pages)
        .map(|page| {
            let size = page.locator.size + page_checksum_len(page) as u64;
            (page.locator.offset, size)
        })
        .collect();
    let what = format!("RNTuple {path:?} sealed cluster {cluster_index}");
    let mut blobs = read_blobs(file.source(), &spans, nt.anchor.max_key_size, &what)?.into_iter();
    let mut sealed = Vec::with_capacity(columns.len());
    for &id in columns {
        let range = &ranges[id];
        let codec = plan
            .codec
            .or_else(|| (range.compression != 0).then(|| codec_family(range.compression as i32)));
        let mut pages = Vec::with_capacity(range.pages.len());
        for (page_index, page) in range.pages.iter().enumerate() {
            let fail = |message: String| {
                let at = format!("cluster {cluster_index} col {id} page {page_index}");
                Error::format(
                    page.locator.offset,
                    format!("RNTuple {path:?} {at}: {message}"),
                )
            };
            let blob = blobs.next().expect("one blob per requested page span");
            let stored = page.locator.size as usize;
            let expected = stored + page_checksum_len(page);
            if blob.len() != expected {
                let read = blob.len();
                return Err(fail(format!("read {read} bytes, expected {expected}")));
            }
            let (body, tail) = blob.split_at(stored);
            if page.checksum {
                let checksum = u64::from_le_bytes(tail.try_into().expect("8 bytes"));
                let actual = xxh3(body);
                if actual != checksum {
                    return Err(fail(format!(
                        "checksum {checksum:016x} does not match page ({actual:016x})"
                    )));
                }
            }
            let uncompressed_len = sealed_page_len(page, nt.columns[id].bits, range.compression)
                .expect("checked when the copy was planned");
            if stored < uncompressed_len && !verify_compressed_blocks(body, uncompressed_len, codec)
            {
                return Err(fail("invalid compressed block header".into()));
            }
            pages.push(SealedPage {
                elements: page.elements,
                uncompressed_len,
                checksum: page.checksum,
                payload: blob.to_vec(),
            });
        }
        let compression = match plan.empty_compression {
            Some(setting) if pages.is_empty() => setting,
            _ => range.compression,
        };
        sealed.push(SealedColumn { compression, pages });
    }
    Ok(sealed)
}

impl<I: InputSet + ?Sized> ObjectMerge<'_, I> {
    /// Merge Format 1.0 `ROOT::RNTuple`s; `false` when they are skipped under [`UnsupportedObjectPolicy::Skip`].
    fn merge_rntuples<W: Write + Seek>(
        &self,
        options: &RNTupleWriteOptions,
        fw: &mut FileWriter<W>,
    ) -> Result<bool> {
        let path = self.path;
        let read = self.read_all(|file, key| file.rntuple(key));
        let Some(ntuples) = self.or_skip(read.collect::<Result<Vec<RNTuple>>>())? else {
            return Ok(false);
        };
        let Some(specs) = self.or_skip(top_field_specs(&ntuples[0], path))? else {
            return Ok(false);
        };
        // The fields of the inputs are matched by name, whatever their order.
        let fields_by_name: Vec<HashMap<&str, usize>> = ntuples
            .iter()
            .map(|nt| {
                let top = nt.top_fields().into_iter();
                top.map(|f| (f.name.as_str(), f.id)).collect()
            })
            .collect();
        for (idx, (nt, by_name)) in ntuples.iter().zip(&fields_by_name).enumerate().skip(1) {
            if self.or_skip(top_field_specs(nt, path))?.is_none() {
                return Ok(false);
            }
            let same = by_name.len() == specs.len()
                && fields_by_name[0].iter().all(|(name, &id)| {
                    let other = by_name.get(name);
                    other.is_some_and(|&other| same_field((&ntuples[0], id), (nt, other)))
                });
            if !same {
                return Err(Error::Unsupported(format!(
                    "RNTuple {path:?}: schema mismatch in input file {idx}"
                )));
            }
        }

        let mut schema = RNTupleSchema::new().with_description(&ntuples[0].description);
        for (name, spec) in specs {
            let fields: Vec<_> = ntuples
                .iter()
                .zip(&fields_by_name)
                .map(|(nt, by_name)| (nt, by_name[name.as_str()]))
                .collect();
            schema.add_field(name, with_agreed_encoding(&fields, spec));
        }
        let names: Vec<&str> = ntuples[0]
            .top_fields()
            .iter()
            .map(|f| f.name.as_str())
            .collect();
        let mut stream = fw
            .create_rntuple(self.dir, self.name, schema, options.clone())
            .map_err(map_write_err)?;
        let columns = stream.writer.column_types();
        let target = self.options.target_compression;
        let sealed = plan_sealed_copy(&ntuples, &names, &columns, target, options);

        let batch = self.options.tree_batch_entries.max(1) as u64;
        for (input, ((file_idx, _), nt)) in self.sources.iter().zip(&ntuples).enumerate() {
            self.inputs.with_file(*file_idx, |file| {
                for (index, cluster) in nt.clusters.iter().enumerate() {
                    if cluster.entries == 0 {
                        continue;
                    }
                    if let Some(plan) = &sealed {
                        let columns = &plan.columns[input];
                        let columns = read_sealed_cluster(file, nt, index, columns, plan, path)?;
                        (stream.writer)
                            .append_sealed_cluster(cluster.entries, &columns)
                            .map_err(map_write_err)?;
                        continue;
                    }
                    if names.is_empty() {
                        // No batches to read: a claimed entry count costs nothing to pass on.
                        stream.fill_empty(cluster.entries).map_err(map_write_err)?;
                    } else {
                        let end = cluster.first_entry.checked_add(cluster.entries);
                        let end = end.ok_or_else(|| {
                            Error::format(
                                nt.anchor.seek_footer,
                                format!("RNTuple {path:?}: cluster entry range overflow"),
                            )
                        })?;
                        let mut start = cluster.first_entry;
                        while start < end {
                            let stop = start.saturating_add(batch).min(end);
                            let columns = file.read_fields(nt, &names, start, stop)?;
                            stream.fill_batch(&columns).map_err(map_write_err)?;
                            start = stop;
                        }
                    }
                    if options.cluster_entries == 0 {
                        stream.commit_cluster().map_err(map_write_err)?;
                    }
                }
                Ok(())
            })?;
        }
        stream.finish().map_err(map_write_err)?;
        Ok(true)
    }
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
        let short = |what: &str| Error::format(hdr.seek_info, what);
        let raw = file.read(hdr.seek_info, hdr.nbytes_info as usize)?;
        let key = parse_key(&mut Cursor::new(&raw, hdr.seek_info))?;
        let (key_len, obj_len) = (key.key_len as usize, key.obj_len as usize);
        let body = raw
            .get(key_len..)
            .ok_or_else(|| short("StreamerInfo key shorter than key_len"))?;
        let list = if key.compressed() {
            crate::decompress::decompress(body, obj_len)?
        } else {
            body.get(..obj_len)
                .ok_or_else(|| short("uncompressed StreamerInfo shorter than obj_len"))?
                .to_vec()
        };
        Ok(Some((list, key_len)))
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

    /// Every branch of a tree with its path (names joined by NUL), a parent before its sub-branches. `None` for a tree
    /// this merger does not take: without branches or with unread ones, too large, or with two branches of one path.
    pub(super) fn flatten_branches(tree: &ReadTree) -> Option<Vec<(String, &Branch)>> {
        fn visit<'a>(
            branches: &'a [Branch],
            prefix: &str,
            depth: usize,
            seen: &mut HashSet<String>,
            out: &mut Vec<(String, &'a Branch)>,
        ) -> Option<()> {
            if depth > MAX_TREE_SCAN_DEPTH {
                return None;
            }
            for branch in branches {
                let path = format!("{prefix}{}", branch.name);
                if out.len() >= MAX_PATCH_BRANCHES || !seen.insert(path.clone()) {
                    return None;
                }
                let sub_prefix = format!("{path}\0");
                out.push((path, branch));
                visit(&branch.branches, &sub_prefix, depth + 1, seen, out)?;
            }
            Some(())
        }
        if tree.branches.is_empty() || !tree.unread_branches.is_empty() {
            return None;
        }
        let mut out = Vec::new();
        visit(&tree.branches, "", 0, &mut HashSet::new(), &mut out)?;
        Some(out)
    }

    /// Strict schema compatibility between two branches matched by full path across input trees.
    fn branches_schema_compatible(a: &Branch, b: &Branch) -> bool {
        a.name == b.name
            && a.kind == b.kind
            && a.branches.len() == b.branches.len()
            && (a.entry_offset_len > 0) == (b.entry_offset_len > 0)
            && [a, b]
                .iter()
                .all(|branch| branch.kept_unread.is_none() && branch.first_entry == 0)
            // The members of a TBranchElement; every TBranch has the same ones.
            && a.class_name == b.class_name
            && a.class_version == b.class_version
            && a.checksum == b.checksum
            && a.element_type == b.element_type
            && a.streamer_type == b.streamer_type
            && a.element_id == b.element_id
            && a.leaves.len() == b.leaves.len()
            && a.leaves.iter().zip(&b.leaves).all(|(a, b)| {
                a.name == b.name
                    && a.class == b.class
                    && a.len == b.len
                    && a.offset == b.offset
                    && a.unsigned == b.unsigned
                    && a.element_type == b.element_type
                    && a.count == b.count
            })
    }

    /// Plan to write a basket that ROOT kept in its branch's record, as a basket of the output file. `None` if its
    /// bytes cannot go under a new key.
    fn plan_embedded_basket<'a>(
        (branch_idx, branch): (usize, &'a Branch),
        basket: &crate::tree::Basket,
        key_name: &str,
        first_entry: u64,
        compression: Compression,
    ) -> Option<PlannedBasket<'a>> {
        let title = match basket.key.title.as_str() {
            "" => key_name,
            title => title,
        };
        let new_key_len = dst_basket_key_len(&branch.name, title);
        if new_key_len > i16::MAX as usize || basket.data.len() > MAX_OBJECT_SIZE {
            return None;
        }
        let key_len = basket.key.key_len as usize;
        let entries = usize::try_from(basket.nev_buf).ok()?;
        let data_len = usize::try_from(basket.last).ok()?.checked_sub(key_len)?;
        let table = basket.data.get(data_len..)?;
        let mut data = basket.data.clone();
        let mut nev_buf_size = 0;
        if branch.entry_offset_len <= 0 {
            if !table.is_empty() || data_len % entries != 0 {
                return None;
            }
        } else {
            // After the entries: how many offsets there are, then the offsets, counted from the start of the key.
            nev_buf_size = branch.entry_offset_len;
            let (count, offsets) = table.split_first_chunk::<4>()?;
            let count = usize::try_from(i32::from_be_bytes(*count)).ok()?;
            if count < entries || offsets.len() != count.checked_mul(4)? {
                return None;
            }
            if new_key_len != key_len {
                // Entries of a TBranchElement may hold positions counted from the start of the key themselves.
                if branch.kind != "TBranch" {
                    return None;
                }
                let first_offset = data_len + 4;
                for offset in data[first_offset..first_offset + 4 * entries].chunks_exact_mut(4) {
                    let old = i32::from_be_bytes((&*offset).try_into().ok()?);
                    if old < key_len as i32 || old > basket.last {
                        return None;
                    }
                    let new = i64::from(old) + new_key_len as i64 - key_len as i64;
                    offset.copy_from_slice(&i32::try_from(new).ok()?.to_be_bytes());
                }
            }
        }
        use crate::write::compress::{pack, COMPRESS_ABOVE};
        Some(PlannedBasket {
            branch_idx,
            branch: &branch.name,
            title: title.to_string(),
            first_entry,
            entries,
            buffer_size: positive_or(branch.basket_size, DEFAULT_BASKET_SIZE),
            nev_buf_size,
            obj_len: data.len(),
            last: new_key_len + data_len,
            payload: BasketPayload::Packed(pack(&data, compression, COMPRESS_ABOVE).into_owned()),
        })
    }

    /// Combine `fClusterRangeEnd` / `fClusterSize` arrays across input trees (matching ROOT `TTree::CopyClusterRange`).
    pub(super) fn combine_cluster_ranges(trees: &[ReadTree]) -> Option<(Vec<i64>, Vec<i64>)> {
        let (mut ends, mut sizes) = (Vec::new(), Vec::new());
        if trees.iter().all(|t| t.cluster_range_end.is_empty()) {
            return Some((ends, sizes));
        }
        let mut offset = 0i64;
        for t in trees.iter().filter(|t| t.entries > 0) {
            if t.cluster_range_end.len() != t.cluster_size.len() {
                return None;
            }
            let mut last_covered = -1i64;
            for (&end, &size) in t.cluster_range_end.iter().zip(&t.cluster_size) {
                if end < 0 || end >= t.entries || end < last_covered || size <= 0 {
                    return None;
                }
                ends.push(offset.checked_add(end)?);
                sizes.push(size);
                last_covered = end;
            }
            // The entries after the last range are in clusters of fAutoFlush entries, or in one.
            if last_covered < t.entries - 1 {
                ends.push(offset.checked_add(t.entries - 1)?);
                sizes.push(if t.auto_flush > 0 {
                    t.auto_flush
                } else {
                    t.entries
                });
            }
            if ends.len() > MAX_PATCH_CLUSTER_RANGES {
                return None;
            }
            offset = offset.checked_add(t.entries)?;
        }
        Some((ends, sizes))
    }

    #[derive(Default)]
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
        /// The record holds something the patcher does not rewrite, or does not parse.
        Bail,
        TooLarge(usize),
    }

    impl From<Error> for PatchErr {
        fn from(_: Error) -> Self {
            PatchErr::Bail
        }
    }

    type PatchResult<T = ()> = std::result::Result<T, PatchErr>;

    fn check(condition: bool) -> PatchResult {
        condition.then_some(()).ok_or(PatchErr::Bail)
    }

    /// A pointer to an object, as `TBufferFile::WriteObjectAny` writes it.
    enum ObjectAny {
        Null,
        /// The place of an object written before.
        Ref(u64),
        Object {
            class: String,
            end: usize,
            id: u64,
        },
    }

    /// Copies a tree's record member by member, replacing what merging changes. Class tags and object references hold
    /// positions in the record, so both are written anew.
    struct Patcher<'a> {
        c: Cursor<'a>,
        out: Buf,
        /// The length of the output key, from whose start positions count.
        origin: usize,
        src_classes: HashMap<u64, String>,
        dst_class_tags: HashMap<String, u32>,
        /// The new place of each object, by its place in the source.
        moved: HashMap<u64, u32>,
        stats: &'a PatchedTreeStats,
        branches: std::slice::Iter<'a, PatchedBranchData>,
    }

    impl<'a> Patcher<'a> {
        /// The number that stands for the current end of the output in class tags and object references.
        fn place(&self) -> PatchResult<u32> {
            let place = self.origin + self.out.len() + MAP_OFFSET as usize;
            if place > MAX_OBJECT_SIZE {
                return Err(PatchErr::TooLarge(place));
            }
            Ok(place as u32)
        }

        fn copy(&mut self, n: usize) -> PatchResult {
            self.out.bytes(self.c.bytes(n)?);
            Ok(())
        }

        fn copy_to(&mut self, end: usize) -> PatchResult {
            let left = end.checked_sub(self.c.pos()).ok_or(PatchErr::Bail)?;
            self.copy(left)
        }

        /// Copy what `read` reads, and return it.
        fn copy_read<T>(
            &mut self,
            read: impl FnOnce(&mut Cursor<'a>) -> Result<T>,
        ) -> PatchResult<T> {
            let start = self.c.pos();
            let value = read(&mut self.c)?;
            let end = self.c.pos();
            self.c.seek(start)?;
            self.copy_to(end)?;
            Ok(value)
        }

        fn copy_versioned(&mut self) -> PatchResult {
            self.copy_read(|c| c.skip_versioned("a base class"))
                .map(drop)
        }

        /// Copy a versioned record whose members `body` copies, given the version and the end. The members must end
        /// where the source's byte count says.
        fn versioned<T>(
            &mut self,
            body: impl FnOnce(&mut Self, u16, usize) -> PatchResult<T>,
        ) -> PatchResult<T> {
            let header = self.c.version()?;
            let end = header.end.ok_or(PatchErr::Bail)?;
            let count_at = self.out.len();
            self.out.u32(0).u16(header.version);
            let value = body(self, header.version, end)?;
            check(self.c.pos() == end)?;
            self.out.close_count(count_at);
            Ok(value)
        }

        fn read_object_any(&mut self) -> PatchResult<ObjectAny> {
            let beginning = self.c.displacement();
            let first = self.c.u32()?;
            let counted = first & BYTE_COUNT_MASK != 0 && first != NEW_CLASS_TAG;
            let end = self
                .c
                .pos()
                .saturating_add((first & !BYTE_COUNT_MASK) as usize);
            check(!counted || end <= self.c.pos() + self.c.remaining())?;
            let tag_at = self.c.displacement();
            let tag = if counted { self.c.u32()? } else { first };
            if tag == 0 {
                return Ok(ObjectAny::Null);
            }
            if tag & CLASS_MASK == 0 {
                return Ok(ObjectAny::Ref(u64::from(tag)));
            }
            check(counted)?;
            let class = if tag == NEW_CLASS_TAG {
                let name = self.c.cstring()?;
                self.src_classes.insert(tag_at + MAP_OFFSET, name.clone());
                name
            } else {
                let place = u64::from(tag & !CLASS_MASK);
                self.src_classes
                    .get(&place)
                    .cloned()
                    .ok_or(PatchErr::Bail)?
            };
            let id = beginning + MAP_OFFSET;
            self.src_classes.insert(id, class.clone());
            check(self.c.pos() <= end)?;
            Ok(ObjectAny::Object { class, end, id })
        }

        /// Copy a pointer to an object, whose record `body` copies up to its end, given its class and that end.
        fn object(
            &mut self,
            body: impl FnOnce(&mut Self, &str, usize) -> PatchResult,
        ) -> PatchResult {
            match self.read_object_any()? {
                ObjectAny::Null => {
                    self.out.u32(0);
                }
                ObjectAny::Ref(id) => {
                    let place = *self.moved.get(&id).ok_or(PatchErr::Bail)?;
                    self.out.u32(place);
                }
                ObjectAny::Object { class, end, id } => {
                    let count_at = self.out.len();
                    self.moved.insert(id, self.place()?);
                    self.out.u32(0);
                    match self.dst_class_tags.get(&class) {
                        Some(tag) => {
                            self.out.u32(CLASS_MASK | tag);
                        }
                        None => {
                            self.dst_class_tags.insert(class.clone(), self.place()?);
                            self.out.u32(NEW_CLASS_TAG).bytes(class.as_bytes()).u8(0);
                        }
                    }
                    body(self, &class, end)?;
                    check(self.c.pos() == end)?;
                    self.out.close_count(count_at);
                }
            }
            Ok(())
        }

        /// Copy the start of a `TObjArray` of this version, and read its size and lower bound.
        fn array_start(&mut self, version: u16) -> PatchResult<(i32, i32)> {
            check(version == 3)?;
            self.copy(10)?; // TObject
            self.copy_read(Cursor::string)?; // fName
            let (size, lower_bound) = (self.c.i32()?, self.c.i32()?);
            check(size >= 0)?;
            Ok((size, lower_bound))
        }

        /// Copy a `TObjArray` whose items `item` copies, given their place in it.
        fn array(&mut self, mut item: impl FnMut(&mut Self, usize) -> PatchResult) -> PatchResult {
            self.versioned(|p, version, _| {
                let (size, lower_bound) = p.array_start(version)?;
                p.out.i32(size).i32(lower_bound);
                (0..size as usize).try_for_each(|at| item(p, at))
            })
        }

        /// Copy the members of `TLeaf`; returns its name, and `fIsRange` and `fIsUnsigned`.
        fn leaf_base(&mut self, depth: usize) -> PatchResult<(String, bool, bool)> {
            let (name, _) = self.copy_read(Cursor::tnamed)?;
            self.copy(12)?; // fLen, fLenType, fOffset
            let (has_range, unsigned) = self.copy_read(|c| Ok((c.u8()? != 0, c.u8()? != 0)))?;
            self.leaf(None, depth + 1)?; // fLeafCount
            Ok((name, has_range, unsigned))
        }

        /// Copy a leaf, widening its range by `range`, or else by that of all leaves of its name.
        fn leaf(&mut self, range: Option<LeafRange>, depth: usize) -> PatchResult {
            check(depth <= MAX_TREE_SCAN_DEPTH)?;
            self.object(|p, class, end| {
                check(is_known_pointer_free_leaf(class))?;
                p.versioned(|p, version, leaf_end| {
                    let (name, has_range, unsigned) = if class == "TLeaf" {
                        let base = p.leaf_base(depth)?;
                        check(p.c.pos() == leaf_end)?;
                        base
                    } else {
                        p.versioned(|p, _, base_end| {
                            let base = p.leaf_base(depth)?;
                            p.copy_to(base_end)?;
                            Ok(base)
                        })?
                    };
                    if has_range && version == 1 {
                        if let Some(stored) = LeafRange::read(&mut p.c, class, unsigned)? {
                            let merged = range
                                .or_else(|| p.stats.leaf_ranges_by_name.get(&name).copied())
                                .and_then(|range| stored.union(range));
                            write_leaf_range(&mut p.out, class, merged.unwrap_or(stored));
                        }
                    }
                    p.copy_to(leaf_end)
                })?;
                p.copy_to(end)
            })
        }

        fn branch_array(&mut self, depth: usize) -> PatchResult {
            check(depth <= MAX_TREE_SCAN_DEPTH)?;
            self.array(|p, _| {
                p.object(|p, class, _| {
                    let patch = p.branches.next().ok_or(PatchErr::Bail)?;
                    match class {
                        "TBranch" => p.branch(patch, depth),
                        "TBranchElement" => p.versioned(|p, version, end| {
                            p.branch_element(patch, version, end, depth)
                        }),
                        _ => Err(PatchErr::Bail),
                    }
                })
            })
        }

        fn branch_element(
            &mut self,
            patch: &'a PatchedBranchData,
            version: u16,
            end: usize,
            depth: usize,
        ) -> PatchResult {
            check((8..=10).contains(&version))?;
            self.branch(patch, depth)?;
            for _ in 0..3 {
                self.copy_read(Cursor::string)?; // fClassName, fParentName, fClonesName
            }
            // fCheckSum, fClassVersion (2 bytes from version 10 on), fID, fType, fStreamerType
            self.copy(if version >= 10 {
                4 + 2 + 12
            } else {
                4 + 4 + 12
            })?;
            if self.c.pos() < end {
                let max = self.c.i32()?;
                self.out
                    .i32(patch.element_max.map_or(max, |merged| merged.max(max)));
            }
            for _ in 0..2 {
                // fBranchCount, fBranchCount2: branches written before
                if self.c.pos() < end {
                    self.object(|_, _, _| Err(PatchErr::Bail))?;
                }
            }
            Ok(())
        }

        /// Copy the members of `TBranch`, with the entries and baskets of `patch`.
        fn branch(&mut self, patch: &'a PatchedBranchData, depth: usize) -> PatchResult {
            self.versioned(|p, version, _| {
                check((11..=13).contains(&version))?;
                let written = patch.baskets.len();
                p.copy_versioned()?; // TNamed
                p.copy_versioned()?; // TAttFill
                p.copy(12)?; // fCompress, fBasketSize, fEntryOffsetLen
                p.c.skip(4 + 8)?;
                p.out.i32(written as i32).i64(patch.entry_number); // fWriteBasket, fEntryNumber
                if version >= 13 {
                    p.copy_versioned()?; // fIOFeatures
                }
                p.copy(4)?; // fOffset
                let src_slots = usize::try_from(p.c.i32()?).map_err(|_| PatchErr::Bail)?;
                let slots = if written == 0 { src_slots } else { written + 1 }.max(10);
                p.out.i32(slots as i32); // fMaxBaskets
                p.copy(4)?; // fSplitLevel
                p.c.skip(8)?;
                p.out.i64(patch.entries);
                p.copy(8)?; // fFirstEntry
                p.c.skip(16)?;
                p.out.i64(patch.tot_bytes).i64(patch.zip_bytes);

                p.branch_array(depth + 1)?;
                p.array(|p, at| p.leaf(patch.leaf_ranges.get(&at).copied(), 0))?;

                // fBaskets: all in the file now, so only null pointers. The source's are read for their class tags.
                p.versioned(|p, version, _| {
                    let (size, lower_bound) = p.array_start(version)?;
                    for _ in 0..size {
                        if let ObjectAny::Object { end, .. } = p.read_object_any()? {
                            p.c.seek(end)?;
                        }
                    }
                    let kept = if written == 0 { 0 } else { written + 1 };
                    p.out.i32(kept as i32).i32(lower_bound);
                    p.out.0.resize(p.out.len() + 4 * kept, 0);
                    Ok(())
                })?;

                let has_sizes = p.c.u8()? != 0;
                p.c.skip(if has_sizes { 4 * src_slots } else { 0 })?;
                let has_entries = p.c.u8()? != 0;
                p.c.skip(if has_entries { 8 * src_slots } else { 0 })?;
                let has_seeks = p.c.u8()?;
                check(has_seeks <= 2)?;
                p.c.skip(if has_seeks != 0 { 8 * src_slots } else { 0 })?;
                if written == 0 && !has_sizes && !has_entries && has_seeks == 0 {
                    p.out.bytes(&[0, 0, 0]);
                } else {
                    let end = p.out.u8(1).len() + 4 * slots;
                    for basket in &patch.baskets {
                        p.out.i32(basket.nbytes as i32); // fBasketBytes
                    }
                    p.out.0.resize(end, 0);
                    let end = p.out.u8(1).len() + 8 * slots;
                    for basket in &patch.baskets {
                        p.out.i64(basket.first_entry as i64); // fBasketEntry
                    }
                    if written > 0 {
                        p.out.i64(patch.entries);
                    }
                    p.out.0.resize(end, 0);
                    let end = p.out.u8(1).len() + 8 * slots;
                    for basket in &patch.baskets {
                        p.out.i64(basket.seek as i64); // fBasketSeek
                    }
                    p.out.0.resize(end, 0);
                }
                let file_name = p.copy_read(Cursor::string)?;
                check(file_name.is_empty())
            })
        }

        /// Copy a pointer to a `TList` of plain metadata.
        fn list(&mut self) -> PatchResult {
            self.object(|p, class, _| {
                check(is_list(class))?;
                p.list_body(0)
            })
        }

        fn list_body(&mut self, depth: usize) -> PatchResult {
            check(depth <= MAX_TLIST_DEPTH)?;
            self.versioned(|p, version, _| {
                check(version == 4 || version == 5)?;
                p.copy(10)?; // TObject
                p.copy_read(Cursor::string)?; // fName
                let size = p.copy_read(Cursor::i32)?;
                check((0..=MAX_TLIST_ITEMS as i32).contains(&size))?;
                for _ in 0..size {
                    p.object(|p, class, end| {
                        if is_list(class) {
                            return p.list_body(depth + 1);
                        }
                        check(is_pointer_free_metadata_class(class))?;
                        p.copy_to(end)
                    })?;
                    // The item's option: a TString from version 5 on, before that one length byte and the text.
                    let short = p.copy_read(Cursor::u8)?;
                    let len = if version >= 5 && short == 255 {
                        usize::try_from(p.copy_read(Cursor::i32)?).map_err(|_| PatchErr::Bail)?
                    } else {
                        short.into()
                    };
                    p.copy(len)?;
                }
                Ok(())
            })
        }

        fn tree(&mut self) -> PatchResult {
            self.versioned(|p, version, _| {
                check((16..=20).contains(&version))?;
                let stats = p.stats;
                for _ in 0..4 {
                    p.copy_versioned()?; // TNamed, TAttLine, TAttFill, TAttMarker
                }
                p.c.skip(4 * 8)?;
                p.out.i64(stats.entries).i64(stats.tot_bytes);
                p.out.i64(stats.zip_bytes).i64(stats.saved_bytes);
                if version >= 18 {
                    p.c.skip(8)?;
                    p.out.i64(stats.flushed_bytes);
                }
                // fWeight, fTimerInterval, fScanField, fUpdate, from version 17 on fDefaultEntryOffsetLen
                p.copy(if version >= 17 { 24 } else { 20 })?;
                let mut src_ranges = 0;
                if version >= 19 {
                    src_ranges = usize::try_from(p.c.i32()?).map_err(|_| PatchErr::Bail)?;
                    p.out.i32(stats.cluster_range_end.len() as i32);
                }
                // fMaxEntries, fMaxEntryLoop, fMaxVirtualSize, fAutoSave, from version 18 on fAutoFlush, fEstimate
                p.copy(if version >= 18 { 48 } else { 40 })?;
                if version >= 19 {
                    check(stats.cluster_range_end.len() == stats.cluster_size.len())?;
                    for merged in [&stats.cluster_range_end, &stats.cluster_size] {
                        let has_ranges = p.c.u8()? != 0;
                        p.c.skip(if has_ranges { 8 * src_ranges } else { 0 })?;
                        p.out.u8(u8::from(!merged.is_empty()));
                        for &value in merged {
                            p.out.i64(value);
                        }
                    }
                }
                if version >= 20 {
                    p.copy_versioned()?; // fIOFeatures
                }
                p.branch_array(0)?;
                check(p.branches.len() == 0)?;
                p.array(|p, _| p.leaf(None, 0))?; // fLeaves: the leaves of the branches
                p.list()?; // fAliases
                p.index()?;
                p.list()?; // fFriends
                p.list()?; // fUserInfo
                           // fBranchRef holds places of baskets in the input file.
                check(matches!(p.read_object_any()?, ObjectAny::Null))?;
                p.out.u32(0);
                Ok(())
            })
        }

        /// Copy the tree's index (`fIndexValues`, `fIndex`, `fTreeIndex`), which only holds for a single input: the
        /// merged tree of several has none.
        fn index(&mut self) -> PatchResult {
            for width in [8, 4] {
                let size = self.c.i32()?;
                let len = usize::try_from(size)
                    .ok()
                    .and_then(|n| n.checked_mul(width));
                let values = self.c.bytes(len.ok_or(PatchErr::Bail)?)?;
                if self.stats.multi_input {
                    self.out.i32(0);
                } else {
                    self.out.i32(size).bytes(values);
                }
            }
            match self.read_object_any()? {
                ObjectAny::Null => {}
                _ if !self.stats.multi_input => return Err(PatchErr::Bail),
                ObjectAny::Ref(_) => {}
                ObjectAny::Object { end, .. } => self.c.seek(end)?,
            }
            self.out.u32(0);
            Ok(())
        }
    }

    fn is_known_pointer_free_leaf(class: &str) -> bool {
        matches!(
            class,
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

    fn is_list(class: &str) -> bool {
        matches!(class, "TList" | "THashList")
    }

    fn is_pointer_free_metadata_class(class: &str) -> bool {
        matches!(class, "TNamed" | "TObjString" | "TString" | "TObject")
            || class.starts_with("TParameter<")
    }

    /// Write `fMinimum` and `fMaximum` as a leaf of this class stores them, clamped to what it can.
    fn write_leaf_range(out: &mut Buf, class: &str, range: LeafRange) {
        let width = LeafRange::width(class).expect("a leaf whose range was read");
        let bits = 8 * width as u32;
        let (low, high) = if range.unsigned {
            (0, (1i128 << bits) - 1)
        } else {
            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
        };
        for value in [range.min, range.max] {
            out.bytes(&value.clamp(low, high).to_be_bytes()[16 - width..]);
        }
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
        let mut patcher = Patcher {
            c: Cursor::new(template, src_origin),
            out: Buf(Vec::with_capacity(template.len() + 256)),
            origin: dst_origin,
            src_classes: HashMap::new(),
            dst_class_tags: HashMap::new(),
            moved: HashMap::new(),
            stats,
            branches: branch_patches.iter(),
        };
        let patched = match class_name {
            "TTree" => patcher.tree(),
            "TNtuple" | "TNtupleD" => patcher.versioned(|p, _, end| {
                p.tree()?;
                p.copy_to(end) // fNvar
            }),
            _ => Err(PatchErr::Bail),
        };
        let size = match patched {
            Ok(()) if !patcher.c.at_end() => return Ok(None),
            Ok(()) => patcher.out.len(),
            Err(PatchErr::Bail) => return Ok(None),
            Err(PatchErr::TooLarge(size)) => size,
        };
        if size > MAX_OBJECT_SIZE {
            return Err(WriteError::Invalid(format!(
                "patched TTree record ({size} bytes) exceeds ROOT limit ({MAX_OBJECT_SIZE})"
            )));
        }
        Ok(Some(patcher.out.0))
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
        let class_name = sources[0].1.class_name.as_str();
        if !crate::file::is_tree(class_name)
            || sources.iter().any(|(_, k)| k.class_name != class_name)
        {
            return Ok(None);
        }
        let codec = required_codec(options)?;
        let overflow =
            |what: &str| Error::Unsupported(format!("tree {full_path:?}: {what} overflows i64"));

        // 1. The branches of every input in the order of the first one's, each with its place in its own tree.
        let Some(base) = flatten_branches(&trees[0]) else {
            return Ok(None);
        };
        let mut aligned: Vec<Vec<(usize, &Branch)>> =
            vec![base.iter().map(|&(_, branch)| branch).enumerate().collect()];
        for tree in &trees[1..] {
            let Some(branches) = flatten_branches(tree) else {
                return Ok(None);
            };
            if branches.len() != base.len() {
                return Ok(None);
            }
            let by_path: HashMap<&str, (usize, &Branch)> = branches
                .iter()
                .enumerate()
                .map(|(at, (path, branch))| (path.as_str(), (at, *branch)))
                .collect();
            let row: Option<Vec<(usize, &Branch)>> = base
                .iter()
                .map(|(path, expected)| {
                    let found = by_path.get(path.as_str()).copied();
                    found.filter(|(_, branch)| branches_schema_compatible(expected, branch))
                })
                .collect();
            let Some(row) = row else {
                return Ok(None);
            };
            aligned.push(row);
        }

        // 2. Sum up what the records of all inputs say; the first is the template of the merged one.
        let (template, template_origin) =
            inputs.with_file(sources[0].0, |f| f.read_object(&sources[0].1))?;
        let mut patches: Vec<PatchedBranchData> = Vec::new();
        patches.resize_with(base.len(), PatchedBranchData::default);
        let mut stats = PatchedTreeStats {
            entries: 0,
            tot_bytes: 0,
            zip_bytes: 0,
            saved_bytes: 0,
            flushed_bytes: 0,
            cluster_range_end: Vec::new(),
            cluster_size: Vec::new(),
            multi_input: sources.len() > 1,
            leaf_ranges_by_name: HashMap::new(),
        };
        for (input, (((file_idx, key), tree), row)) in
            sources.iter().zip(trees).zip(&aligned).enumerate()
        {
            if tree.entries < 0 {
                return Err(Error::format(
                    key.seek_key,
                    format!(
                        "tree {full_path:?} has negative entry count {}",
                        tree.entries
                    ),
                ));
            }
            stats.entries = stats
                .entries
                .checked_add(tree.entries)
                .ok_or_else(|| overflow("merged entry count"))?;

            let extras_of = |object: &[u8], origin: u64| -> Result<TreeExtras> {
                let (record, origin) = tree_record(class_name, object, origin)?;
                Ok(parse_tree_with_extras(record, origin)?.1)
            };
            let extras = if input == 0 {
                extras_of(&template, template_origin)?
            } else {
                let (object, origin) = inputs.with_file(*file_idx, |f| f.read_object(key))?;
                extras_of(&object, origin)?
            };
            if extras.has_external_file || extras.branches.len() != row.len() {
                return Ok(None);
            }
            stats.saved_bytes = stats.saved_bytes.saturating_add(extras.saved_bytes);
            stats.flushed_bytes = stats.flushed_bytes.saturating_add(extras.flushed_bytes);
            merge_leaf_ranges(&mut stats.leaf_ranges_by_name, extras.leaf_ranges_by_name);
            for (patch, (at, branch)) in patches.iter_mut().zip(row) {
                let extra = &extras.branches[*at];
                patch.element_max = patch.element_max.max(extra.element_max);
                let ranges = extra
                    .leaf_ranges
                    .iter()
                    .map(|(&slot, &range)| (slot, range));
                let ranges = ranges.filter(|(slot, _)| *slot < branch.leaves.len());
                merge_leaf_ranges(&mut patch.leaf_ranges, ranges);
            }
        }
        let Some((ends, sizes)) = combine_cluster_ranges(trees) else {
            return Ok(None);
        };
        (stats.cluster_range_end, stats.cluster_size) = (ends, sizes);

        // 3. Plan the baskets of all inputs: those in the files, and those kept in the branch records.
        let mut has_baskets = vec![None; base.len()];
        let mut listed = Vec::new();
        // `None` stands for the next of `listed`.
        let mut plan: Vec<Option<PlannedBasket>> = Vec::new();
        let mut offset = 0u64;
        for ((&(file_idx, _), tree), row) in sources.iter().zip(trees).zip(&aligned) {
            let file_compress = match codec {
                Some(_) => inputs.with_file(file_idx, |f| Ok(f.header().compress))?,
                None => 0,
            };
            for (branch_idx, &(_, branch)) in row.iter().enumerate() {
                if branch.write_basket < 0 || branch.entries < 0 || branch.entry_number < 0 {
                    return Ok(None);
                }
                let patch = &mut patches[branch_idx];
                patch.entries = patch
                    .entries
                    .checked_add(branch.entries)
                    .ok_or_else(|| overflow("branch entry count"))?;
                patch.entry_number = patch
                    .entry_number
                    .checked_add(branch.entry_number)
                    .ok_or_else(|| overflow("branch entry number"))?;

                let filled = branch.write_basket > 0 || !branch.embedded_baskets.is_empty();
                if tree.entries == 0 {
                    if filled {
                        return Ok(None);
                    }
                    continue;
                }
                // The parent of split branches may have no baskets of its own, but then in every input.
                if *has_baskets[branch_idx].get_or_insert(filled) != filled {
                    return Ok(None);
                }
                if !filled {
                    let has_bytes = branch.tot_bytes != 0 || branch.zip_bytes != 0;
                    if branch.branches.is_empty() && has_bytes {
                        return Ok(None);
                    }
                    continue;
                }
                if branch.entries != tree.entries
                    || (branch.write_basket > 0 && !branch_has_codec(codec, file_compress, branch))
                {
                    return Ok(None);
                }
                let in_file = listed.len();
                let Some(mut next) =
                    list_baskets(&mut listed, file_idx, (branch_idx, branch), None, offset)
                else {
                    return Ok(None);
                };
                plan.resize_with(plan.len() + listed.len() - in_file, || None);
                for basket in &branch.embedded_baskets {
                    if basket.first_entry != next || basket.nev_buf <= 0 {
                        return Ok(None);
                    }
                    let planned = plan_embedded_basket(
                        (branch_idx, branch),
                        basket,
                        key_name,
                        offset + next as u64,
                        eff_compression,
                    );
                    if planned.is_none() {
                        return Ok(None);
                    }
                    plan.push(planned);
                    next = next.saturating_add(i64::from(basket.nev_buf));
                }
                if next != tree.entries {
                    return Ok(None);
                }
            }
            offset += tree.entries as u64;
        }
        let Some(in_files) = plan_baskets(inputs, &listed, codec, None)? else {
            return Ok(None);
        };
        let mut in_files = in_files.into_iter();
        let plan: Vec<PlannedBasket> = plan
            .into_iter()
            .filter_map(|planned| planned.or_else(|| in_files.next()))
            .collect();

        // 4. Try to patch the record BEFORE writing any baskets to `sink`, so any unsupported
        //    trailing field (`fBranchRef`, complex `fUserInfo`, etc.) bails cleanly with zero side effects!
        for basket in &plan {
            patches[basket.branch_idx].baskets.push(PlacedRawBasket {
                seek: 100,
                nbytes: 100,
                tot_bytes: basket.obj_len,
                first_entry: basket.first_entry,
            });
        }
        let patch = |stats: &PatchedTreeStats, patches: &[PatchedBranchData], dst_origin: usize| {
            patch_tree_record(
                class_name,
                &template,
                template_origin,
                dst_origin,
                stats,
                patches,
            )
        };
        if patch(&stats, &patches, template_origin as usize)
            .map_err(map_write_err)?
            .is_none()
        {
            return Ok(None);
        }

        // 5. Copy the baskets, then write the record that lists them.
        for patch in &mut patches {
            patch.baskets.clear();
        }
        let pdir = sink.dir_seek(dir_path)?;
        copy_baskets(inputs, &plan, |basket, payload| {
            let patch = &mut patches[basket.branch_idx];
            let placed = sink.write_raw_basket_payload(
                basket.branch,
                &basket.title,
                pdir,
                patch.baskets.len().min(i16::MAX as usize) as i16,
                basket.buffer_size,
                basket.nev_buf_size,
                basket.entries,
                basket.first_entry,
                basket.obj_len,
                basket.last,
                payload,
            )?;
            patch.tot_bytes = patch.tot_bytes.saturating_add(placed.tot_bytes as i64);
            patch.zip_bytes = patch.zip_bytes.saturating_add(placed.nbytes as i64);
            stats.tot_bytes = stats.tot_bytes.saturating_add(placed.tot_bytes as i64);
            stats.zip_bytes = stats.zip_bytes.saturating_add(placed.nbytes as i64);
            patch.baskets.push(placed);
            Ok(())
        })?;
        sink.add_raw_object(
            dir_path,
            class_name,
            key_name,
            &trees[0].title,
            |dst_origin| {
                patch(&stats, &patches, dst_origin)?.ok_or_else(|| {
                    WriteError::Invalid(format!(
                        "tree {full_path:?}: failed to patch template record"
                    ))
                })
            },
        )?;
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
