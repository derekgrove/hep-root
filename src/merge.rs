//! Pure-Rust `hadd`-style ROOT file merger (`merge_files`, `merge_sources`).
//!
//! Merges multiple input ROOT files (local or arbitrary [`ByteSource`]s) into one output `TFile`
//! without C/C++ dependencies or `unsafe` code:
//! - Preserves full nested `TDirectory` hierarchies across all inputs in deterministic order,
//!   automatically upgrading to 64-bit `TFile` layout past [`crate::write::Options::large_file_threshold`].
//! - Sums 1D/2D/3D histograms (`TH1C`..`TH3D`, promoting missing `fSumw2` with `|content|` when any
//!   input keeps `fSumw2`, matching ROOT `TH1::Add`), profiles (`TProfile`, `TProfile2D`, `TProfile3D`,
//!   promoting missing `fBinSumw2` with `fBinEntries`), and `TEfficiency` (1D/2D/3D).
//! - Concatenates compatible graphs (`TGraph`, `TGraphErrors`, `TGraphAsymmErrors`, matching `TGraph::Merge`).
//! - Merges `TTree` (`TNtuple`/`TNtupleD`) using **fast raw compressed-basket copying** when schemas,
//!   codecs, and basket key-length invariants allow, cleanly falling back to bounded-batch decode/re-encode
//!   when codecs differ, embedded baskets exist, variable-size basket key lengths differ, or fast copy is disabled.
//! - Appends Format 1.0 `ROOT::RNTuple`s cluster-by-cluster across all inputs after validating identical schemas.
//! - Deduplicates metadata keys (`TParameter<T>`, `TObjString`, `TNamed`) under [`MetadataConflictPolicy`].
//! - Refuses incompatible schemas, axes, classes, or unsupported objects with [`Error::Unsupported`].

use std::collections::{HashMap, HashSet};
use std::io::{BufWriter, Seek, Write};
use std::path::Path;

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
use crate::profile::{Profile as ReadProfile, Profile2D as ReadProfile2D, Profile3D as ReadProfile3D};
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
/// Default number of entries processed per batch when re-encoding `TTree`s or chunking huge RNTuple clusters.
pub const DEFAULT_TREE_BATCH_ENTRIES: usize = 65_536;

/// How conflicting values for metadata keys (`TParameter<T>`, `TObjString`, `TNamed`) across input files are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MetadataConflictPolicy {
    /// Keep the value from the first input file that defines the key (default).
    #[default]
    KeepFirst,
    /// Return [`Error::Unsupported`] if two input files disagree on the metadata key's value.
    ErrorOnMismatch,
}

/// Policy when encountering a ROOT object whose class cannot be merged by [`merge_files`] or [`merge_sources`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnsupportedObjectPolicy {
    /// Fail the merge with [`Error::Unsupported`] naming the object path and class (default).
    #[default]
    Error,
    /// Skip unsupported object classes (for example `TProcessID`, `TList`, `TCanvas`, `THnSparse`,
    /// `RooWorkspace`) and record each skipped `(path, class_name)` in [`MergeReport::objects_skipped`].
    Skip,
}

/// Configuration for [`merge_files`] and [`merge_sources`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MergeOptions {
    /// Output `TFile` writer options (compression, basket size, large-file threshold, timestamp, UUID).
    pub write: WriteOptions,
    /// Output Format 1.0 `ROOT::RNTuple` writer options (compression, page size, cluster size, checksums).
    pub rntuple: RNTupleWriteOptions,
    /// Policy when two input files carry different values for the same metadata key (`TParameter<T>`,
    /// `TObjString`, `TNamed`).
    pub metadata_conflict: MetadataConflictPolicy,
    /// Policy when an input file contains an object whose class cannot be merged (default:
    /// [`UnsupportedObjectPolicy::Error`]).
    pub unsupported_policy: UnsupportedObjectPolicy,
    /// Whether to copy raw compressed `TBasket` payloads verbatim without decompressing/recompressing when
    /// schemas, compression codecs, and basket key-length invariants allow (default: `true`).
    pub fast_tree_copy: bool,
    /// Entry batch size used when re-encoding `TTree`s or chunking large RNTuple clusters (default: `65_536`).
    pub tree_batch_entries: usize,
}

impl Default for MergeOptions {
    fn default() -> Self {
        MergeOptions {
            write: WriteOptions::default(),
            rntuple: RNTupleWriteOptions::default(),
            metadata_conflict: MetadataConflictPolicy::KeepFirst,
            unsupported_policy: UnsupportedObjectPolicy::Error,
            fast_tree_copy: true,
            tree_batch_entries: DEFAULT_TREE_BATCH_ENTRIES,
        }
    }
}

impl MergeOptions {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the output compression codec for both `TFile` objects/trees and `ROOT::RNTuple`s.
    pub fn with_compression(mut self, compression: Compression) -> Self {
        self.write.compression = compression;
        self.rntuple.compression = compression;
        self
    }

    /// Set the conflict policy for metadata keys (`TParameter<T>`, `TObjString`, `TNamed`).
    pub fn with_metadata_conflict(mut self, policy: MetadataConflictPolicy) -> Self {
        self.metadata_conflict = policy;
        self
    }

    /// Set how unsupported object classes encountered in input files are handled.
    pub fn with_unsupported_policy(mut self, policy: UnsupportedObjectPolicy) -> Self {
        self.unsupported_policy = policy;
        self
    }

    /// Enable or disable fast raw compressed-basket copying for `TTree`s.
    pub fn with_fast_tree_copy(mut self, fast_tree_copy: bool) -> Self {
        self.fast_tree_copy = fast_tree_copy;
        self
    }

    /// Set the byte offset at which the output file automatically upgrades to 64-bit `TFile` layout.
    pub fn with_large_file_threshold(mut self, threshold: u64) -> Self {
        self.write.large_file_threshold = threshold;
        self
    }

    /// Set the target uncompressed basket size for re-encoded `TTree`s.
    pub fn with_basket_size(mut self, basket_size: usize) -> Self {
        self.write.basket_size = basket_size;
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
    /// Unsupported objects skipped under [`UnsupportedObjectPolicy::Skip`], as `(path, class_name)`.
    pub objects_skipped: Vec<(String, String)>,
}

/// Merge ROOT files `inputs` into `output` (created or replaced).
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
    let mut opened = Vec::with_capacity(inputs.len());
    for path in inputs {
        opened.push(RootFile::open(LocalFile::open(path.as_ref())?)?);
    }
    let out_path = output.as_ref();
    let file_name = out_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let file = std::fs::File::create(out_path)
        .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", out_path.display())))?;
    let (mut writer, report) = merge_sources(&opened, BufWriter::new(file), &file_name, options)?;
    writer
        .flush()
        .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", out_path.display())))?;
    Ok(report)
}

/// Merge local paths and/or remote URLs (`root://`, `davs://`, `https://`, `http://`) into local
/// `output`, sharing one [`crate::remote::RemoteClient`] configured by `remote`.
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
    let sources = crate::remote::AnySource::open_many(inputs, remote)?;
    let opened = sources
        .into_iter()
        .map(RootFile::open)
        .collect::<Result<Vec<_>>>()?;
    let out_path = output.as_ref();
    let file_name = out_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let file = std::fs::File::create(out_path)
        .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", out_path.display())))?;
    let (mut writer, report) = merge_sources(&opened, BufWriter::new(file), &file_name, options)?;
    writer
        .flush()
        .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", out_path.display())))?;
    Ok(report)
}

/// Merge opened [`RootFile`] sources into any `Write + Seek` sink, recording `file_name` in the top `TFile` key.
pub fn merge_sources<S: ByteSource, W: Write + Seek>(
    inputs: &[RootFile<S>],
    writer: W,
    file_name: &str,
    options: &MergeOptions,
) -> Result<(W, MergeReport)> {
    if inputs.is_empty() {
        return Err(Error::Unsupported("merge requires at least one input ROOT file".into()));
    }
    // Validate compression setting upfront before touching output.
    let _ = options.write.compression.setting().map_err(map_write_err)?;
    let _ = options.rntuple.compression.setting().map_err(map_write_err)?;

    let (plan, objects_skipped) = build_merge_plan(inputs, options.unsupported_policy)?;
    let mut fw = FileWriter::new(writer, file_name, &options.write).map_err(map_write_err)?;
    let mut report = MergeReport { files_merged: inputs.len(), objects_skipped, ..MergeReport::default() };

    execute_dir_plan(inputs, &plan, "", &mut fw, options, &mut report)?;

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

fn build_merge_plan<S: ByteSource>(
    inputs: &[RootFile<S>],
    unsupported_policy: UnsupportedObjectPolicy,
) -> Result<(DirPlan, Vec<(String, String)>)> {
    let mut root = DirPlan::new(String::new());
    let mut total_dirs = 0usize;
    let mut skipped = Vec::new();
    let mut skipped_paths: HashMap<String, String> = HashMap::new();
    for (file_idx, file) in inputs.iter().enumerate() {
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
        )?;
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

fn execute_dir_plan<S: ByteSource, W: Write + Seek>(
    inputs: &[RootFile<S>],
    plan: &DirPlan,
    dir_path: &str,
    fw: &mut FileWriter<W>,
    options: &MergeOptions,
    report: &mut MergeReport,
) -> Result<()> {
    for entry in &plan.entries {
        match entry {
            DirEntryPlan::Dir(sub) => {
                let sub_path = join_path(dir_path, &sub.name);
                fw.mkdir(&sub_path).map_err(map_write_err)?;
                report.directories_created += 1;
                execute_dir_plan(inputs, sub, &sub_path, fw, options, report)?;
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
                        merge_parameters(inputs, dir_path, &full_path, &obj.name, &obj.sources, options, fw)?;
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
                        let fast = merge_trees(inputs, dir_path, &full_path, &obj.name, &obj.sources, options, fw)?;
                        report.trees_merged += 1;
                        if fast {
                            report.trees_fast_copied += 1;
                        } else {
                            report.trees_reencoded += 1;
                        }
                    }
                    ObjectKind::RNTuple => {
                        merge_rntuples(inputs, dir_path, &full_path, &obj.name, &obj.sources, options, fw)?;
                        report.rntuples_merged += 1;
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
// Histograms (TH1 / TH2 / TH3)
// ---------------------------------------------------------------------------

fn merge_histograms<S: ByteSource, W: Write + Seek>(
    inputs: &[RootFile<S>],
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    dimension: usize,
    sources: &[(usize, Key)],
    fw: &mut FileWriter<W>,
) -> Result<()> {
    let mut hists = Vec::with_capacity(sources.len());
    for (file_idx, key) in sources {
        let h = inputs[*file_idx].any_histogram(key)?;
        if h.dimension() != dimension {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: histogram dimension mismatch ({dimension} vs {})",
                h.dimension()
            )));
        }
        hists.push(h);
    }
    let mut merged = merge_any_histograms(full_path, &hists)?;
    merged.name = key_name.to_string();
    fw.add_histogram(dir_path, &merged).map_err(map_write_err)
}

fn merge_any_histograms(full_path: &str, hists: &[AnyHistogram]) -> Result<WriteHistogram> {
    match &hists[0] {
        AnyHistogram::One(first) => {
            let mut list = Vec::with_capacity(hists.len());
            for h in hists {
                match h {
                    AnyHistogram::One(h1) => list.push(h1),
                    other => {
                        return Err(Error::Unsupported(format!(
                            "path {full_path:?}: histogram dimension mismatch (1D vs {}D)",
                            other.dimension()
                        )));
                    }
                }
            }
            merge_h1_slice(full_path, first, &list)
        }
        AnyHistogram::Two(first) => {
            let mut list = Vec::with_capacity(hists.len());
            for h in hists {
                match h {
                    AnyHistogram::Two(h2) => list.push(h2),
                    other => {
                        return Err(Error::Unsupported(format!(
                            "path {full_path:?}: histogram dimension mismatch (2D vs {}D)",
                            other.dimension()
                        )));
                    }
                }
            }
            merge_h2_slice(full_path, first, &list)
        }
        AnyHistogram::Three(first) => {
            let mut list = Vec::with_capacity(hists.len());
            for h in hists {
                match h {
                    AnyHistogram::Three(h3) => list.push(h3),
                    other => {
                        return Err(Error::Unsupported(format!(
                            "path {full_path:?}: histogram dimension mismatch (3D vs {}D)",
                            other.dimension()
                        )));
                    }
                }
            }
            merge_h3_slice(full_path, first, &list)
        }
    }
}

fn merge_hist_cells_and_sumw2(
    full_path: &str,
    cells: usize,
    all_contents: &[&[f64]],
    all_sumw2: &[&[f64]],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut contents = vec![0.0; cells];
    let any_sumw2 = all_sumw2.iter().any(|s| !s.is_empty());
    let mut sumw2 = if any_sumw2 { vec![0.0; cells] } else { Vec::new() };
    for (&c, &s) in all_contents.iter().zip(all_sumw2) {
        if c.len() != cells {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: histogram cell count mismatch ({cells} vs {})",
                c.len()
            )));
        }
        if !s.is_empty() && s.len() != cells {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: histogram sumw2 length {} disagrees with {cells} cells",
                s.len()
            )));
        }
        for i in 0..cells {
            contents[i] += c[i];
        }
        if any_sumw2 {
            if s.is_empty() {
                for i in 0..cells {
                    sumw2[i] += c[i].abs();
                }
            } else {
                for i in 0..cells {
                    sumw2[i] += s[i];
                }
            }
        }
    }
    Ok((contents, sumw2))
}

fn merge_h1_slice(full_path: &str, first: &Histogram1D, list: &[&Histogram1D]) -> Result<WriteHistogram> {
    let class = HistogramClass::from_name(&first.class_name)
        .filter(|c| c.dimension() == 1)
        .ok_or_else(|| Error::Unsupported(format!("path {full_path:?}: unsupported histogram class {}", first.class_name)))?;
    for h in &list[1..] {
        if h.class_name != first.class_name {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: histogram class mismatch across files ({} vs {})",
                first.class_name, h.class_name
            )));
        }
        check_axis_compat(full_path, "x", &first.x_axis, &h.x_axis)?;
    }
    let contents_refs: Vec<&[f64]> = list.iter().map(|h| h.contents.as_slice()).collect();
    let sumw2_refs: Vec<&[f64]> = list.iter().map(|h| h.sumw2.as_slice()).collect();
    let (contents, sumw2) = merge_hist_cells_and_sumw2(full_path, first.contents.len(), &contents_refs, &sumw2_refs)?;
    let mut stats = [0.0f64; 4];
    let mut entries = 0.0f64;
    for h in list {
        entries += h.entries;
        let hs = if h.tsumw == 0.0 && h.entries > 0.0 {
            let mut wh = WriteHistogram::from(*h);
            wh.stats = None;
            wh.statistics().1
        } else {
            vec![h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2]
        };
        for (dst, val) in stats.iter_mut().zip(hs) {
            *dst += val;
        }
    }
    let mut out = WriteHistogram::from(first);
    out.class = class;
    out.contents = contents;
    out.sumw2 = sumw2;
    out.entries = Some(entries);
    out.stats = Some(stats.to_vec());
    Ok(out)
}

fn merge_h2_slice(full_path: &str, first: &Histogram2D, list: &[&Histogram2D]) -> Result<WriteHistogram> {
    let class = HistogramClass::from_name(&first.class_name)
        .filter(|c| c.dimension() == 2)
        .ok_or_else(|| Error::Unsupported(format!("path {full_path:?}: unsupported histogram class {}", first.class_name)))?;
    for h in &list[1..] {
        if h.class_name != first.class_name {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: histogram class mismatch across files ({} vs {})",
                first.class_name, h.class_name
            )));
        }
        check_axis_compat(full_path, "x", &first.x_axis, &h.x_axis)?;
        check_axis_compat(full_path, "y", &first.y_axis, &h.y_axis)?;
    }
    let contents_refs: Vec<&[f64]> = list.iter().map(|h| h.contents.as_slice()).collect();
    let sumw2_refs: Vec<&[f64]> = list.iter().map(|h| h.sumw2.as_slice()).collect();
    let (contents, sumw2) = merge_hist_cells_and_sumw2(full_path, first.contents.len(), &contents_refs, &sumw2_refs)?;
    let mut stats = [0.0f64; 7];
    let mut entries = 0.0f64;
    for h in list {
        entries += h.entries;
        let hs = if h.tsumw == 0.0 && h.entries > 0.0 {
            let mut wh = WriteHistogram::from(*h);
            wh.stats = None;
            wh.statistics().1
        } else {
            vec![h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy]
        };
        for (dst, val) in stats.iter_mut().zip(hs) {
            *dst += val;
        }
    }
    let mut out = WriteHistogram::from(first);
    out.class = class;
    out.contents = contents;
    out.sumw2 = sumw2;
    out.entries = Some(entries);
    out.stats = Some(stats.to_vec());
    Ok(out)
}

fn merge_h3_slice(full_path: &str, first: &Histogram3D, list: &[&Histogram3D]) -> Result<WriteHistogram> {
    let class = HistogramClass::from_name(&first.class_name)
        .filter(|c| c.dimension() == 3)
        .ok_or_else(|| Error::Unsupported(format!("path {full_path:?}: unsupported histogram class {}", first.class_name)))?;
    for h in &list[1..] {
        if h.class_name != first.class_name {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: histogram class mismatch across files ({} vs {})",
                first.class_name, h.class_name
            )));
        }
        check_axis_compat(full_path, "x", &first.x_axis, &h.x_axis)?;
        check_axis_compat(full_path, "y", &first.y_axis, &h.y_axis)?;
        check_axis_compat(full_path, "z", &first.z_axis, &h.z_axis)?;
    }
    let contents_refs: Vec<&[f64]> = list.iter().map(|h| h.contents.as_slice()).collect();
    let sumw2_refs: Vec<&[f64]> = list.iter().map(|h| h.sumw2.as_slice()).collect();
    let (contents, sumw2) = merge_hist_cells_and_sumw2(full_path, first.contents.len(), &contents_refs, &sumw2_refs)?;
    let mut stats = [0.0f64; 11];
    let mut entries = 0.0f64;
    for h in list {
        entries += h.entries;
        let hs = if h.tsumw == 0.0 && h.entries > 0.0 {
            let mut wh = WriteHistogram::from(*h);
            wh.stats = None;
            wh.statistics().1
        } else {
            vec![
                h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy, h.tsumwz, h.tsumwz2,
                h.tsumwxz, h.tsumwyz,
            ]
        };
        for (dst, val) in stats.iter_mut().zip(hs) {
            *dst += val;
        }
    }
    let mut out = WriteHistogram::from(first);
    out.class = class;
    out.contents = contents;
    out.sumw2 = sumw2;
    out.entries = Some(entries);
    out.stats = Some(stats.to_vec());
    Ok(out)
}

// ---------------------------------------------------------------------------
// Profiles (TProfile / TProfile2D / TProfile3D)
// ---------------------------------------------------------------------------

struct MergedProfileBins {
    sum_wy: Vec<f64>,
    sum_wy2: Vec<f64>,
    bin_entries: Vec<f64>,
    bin_sumw2: Vec<f64>,
}

fn merge_profile_bins(
    full_path: &str,
    cells: usize,
    bins: &[&crate::profile::ProfileBins],
) -> Result<MergedProfileBins> {
    let first_mode = bins[0].error_mode;
    let any_bin_sumw2 = bins.iter().any(|b| !b.bin_sumw2.is_empty());
    let mut sum_wy = vec![0.0; cells];
    let mut sum_wy2 = vec![0.0; cells];
    let mut bin_entries = vec![0.0; cells];
    let mut bin_sumw2 = if any_bin_sumw2 { vec![0.0; cells] } else { Vec::new() };
    for b in bins {
        if b.error_mode != first_mode {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: profile error mode mismatch ({:?} vs {:?})",
                first_mode, b.error_mode
            )));
        }
        if b.sum_wy.len() != cells || b.sum_wy2.len() != cells || b.bin_entries.len() != cells {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: profile cell count mismatch across files"
            )));
        }
        if !b.bin_sumw2.is_empty() && b.bin_sumw2.len() != cells {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: profile bin_sumw2 length {} disagrees with {cells} cells",
                b.bin_sumw2.len()
            )));
        }
        for i in 0..cells {
            sum_wy[i] += b.sum_wy[i];
            sum_wy2[i] += b.sum_wy2[i];
            bin_entries[i] += b.bin_entries[i];
        }
        if any_bin_sumw2 {
            let src = if b.bin_sumw2.is_empty() { &b.bin_entries } else { &b.bin_sumw2 };
            for (dst, &val) in bin_sumw2.iter_mut().zip(src) {
                *dst += val;
            }
        }
    }
    Ok(MergedProfileBins { sum_wy, sum_wy2, bin_entries, bin_sumw2 })
}

fn merge_profiles<S: ByteSource, W: Write + Seek>(
    inputs: &[RootFile<S>],
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    dimension: usize,
    sources: &[(usize, Key)],
    fw: &mut FileWriter<W>,
) -> Result<()> {
    let mut merged = match dimension {
        1 => {
            let mut list: Vec<ReadProfile> = Vec::with_capacity(sources.len());
            for (fi, key) in sources {
                list.push(inputs[*fi].profile(key)?);
            }
            let first = &list[0];
            for p in &list[1..] {
                check_axis_compat(full_path, "x", &first.histogram.x_axis, &p.histogram.x_axis)?;
                if !f64_eq(first.y_min, p.y_min) || !f64_eq(first.y_max, p.y_max) {
                    return Err(Error::Unsupported(format!(
                        "path {full_path:?}: TProfile y range mismatch ([{}, {}] vs [{}, {}])",
                        first.y_min, first.y_max, p.y_min, p.y_max
                    )));
                }
            }
            let bins_refs: Vec<_> = list.iter().map(|p| &p.bins).collect();
            let mb = merge_profile_bins(full_path, first.bins.sum_wy.len(), &bins_refs)?;
            let mut stats = [0.0f64; 6];
            let mut entries = 0.0f64;
            for p in &list {
                let h = &p.histogram;
                entries += h.entries;
                let ps = if h.tsumw == 0.0 && h.entries > 0.0 {
                    let mut wp = WriteProfile::from(p);
                    wp.histogram.stats = None;
                    wp.statistics().1
                } else {
                    vec![h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, p.tsumwy, p.tsumwy2]
                };
                for (dst, val) in stats.iter_mut().zip(ps) {
                    *dst += val;
                }
            }
            let mut out = WriteProfile::from(first);
            out.histogram.contents = mb.sum_wy;
            out.histogram.sumw2 = mb.sum_wy2;
            out.histogram.entries = Some(entries);
            out.histogram.stats = Some(stats.to_vec());
            out.bin_entries = mb.bin_entries;
            out.bin_sumw2 = mb.bin_sumw2;
            out
        }
        2 => {
            let mut list: Vec<ReadProfile2D> = Vec::with_capacity(sources.len());
            for (fi, key) in sources {
                list.push(inputs[*fi].profile2d(key)?);
            }
            let first = &list[0];
            for p in &list[1..] {
                check_axis_compat(full_path, "x", &first.histogram.x_axis, &p.histogram.x_axis)?;
                check_axis_compat(full_path, "y", &first.histogram.y_axis, &p.histogram.y_axis)?;
                if !f64_eq(first.z_min, p.z_min) || !f64_eq(first.z_max, p.z_max) {
                    return Err(Error::Unsupported(format!(
                        "path {full_path:?}: TProfile2D z range mismatch ([{}, {}] vs [{}, {}])",
                        first.z_min, first.z_max, p.z_min, p.z_max
                    )));
                }
            }
            let bins_refs: Vec<_> = list.iter().map(|p| &p.bins).collect();
            let mb = merge_profile_bins(full_path, first.bins.sum_wy.len(), &bins_refs)?;
            let mut stats = [0.0f64; 9];
            let mut entries = 0.0f64;
            for p in &list {
                let h = &p.histogram;
                entries += h.entries;
                let ps = if h.tsumw == 0.0 && h.entries > 0.0 {
                    let mut wp = WriteProfile::from(p);
                    wp.histogram.stats = None;
                    wp.statistics().1
                } else {
                    vec![h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy, p.tsumwz, p.tsumwz2]
                };
                for (dst, val) in stats.iter_mut().zip(ps) {
                    *dst += val;
                }
            }
            let mut out = WriteProfile::from(first);
            out.histogram.contents = mb.sum_wy;
            out.histogram.sumw2 = mb.sum_wy2;
            out.histogram.entries = Some(entries);
            out.histogram.stats = Some(stats.to_vec());
            out.bin_entries = mb.bin_entries;
            out.bin_sumw2 = mb.bin_sumw2;
            out
        }
        3 => {
            let mut list: Vec<ReadProfile3D> = Vec::with_capacity(sources.len());
            for (fi, key) in sources {
                list.push(inputs[*fi].profile3d(key)?);
            }
            let first = &list[0];
            for p in &list[1..] {
                check_axis_compat(full_path, "x", &first.histogram.x_axis, &p.histogram.x_axis)?;
                check_axis_compat(full_path, "y", &first.histogram.y_axis, &p.histogram.y_axis)?;
                check_axis_compat(full_path, "z", &first.histogram.z_axis, &p.histogram.z_axis)?;
                if !f64_eq(first.t_min, p.t_min) || !f64_eq(first.t_max, p.t_max) {
                    return Err(Error::Unsupported(format!(
                        "path {full_path:?}: TProfile3D t range mismatch ([{}, {}] vs [{}, {}])",
                        first.t_min, first.t_max, p.t_min, p.t_max
                    )));
                }
            }
            let bins_refs: Vec<_> = list.iter().map(|p| &p.bins).collect();
            let mb = merge_profile_bins(full_path, first.bins.sum_wy.len(), &bins_refs)?;
            let mut stats = [0.0f64; 13];
            let mut entries = 0.0f64;
            for p in &list {
                let h = &p.histogram;
                entries += h.entries;
                let ps = if h.tsumw == 0.0 && h.entries > 0.0 {
                    let mut wp = WriteProfile::from(p);
                    wp.histogram.stats = None;
                    wp.statistics().1
                } else {
                    vec![
                        h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy, h.tsumwz,
                        h.tsumwz2, h.tsumwxz, h.tsumwyz, p.tsumwt, p.tsumwt2,
                    ]
                };
                for (dst, val) in stats.iter_mut().zip(ps) {
                    *dst += val;
                }
            }
            let mut out = WriteProfile::from(first);
            out.histogram.contents = mb.sum_wy;
            out.histogram.sumw2 = mb.sum_wy2;
            out.histogram.entries = Some(entries);
            out.histogram.stats = Some(stats.to_vec());
            out.bin_entries = mb.bin_entries;
            out.bin_sumw2 = mb.bin_sumw2;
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
// TEfficiency (1D / 2D / 3D)
// ---------------------------------------------------------------------------

fn beta_params_eq(a: &[(f64, f64)], b: &[(f64, f64)]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&(a1, b1), &(a2, b2))| f64_eq(a1, a2) && f64_eq(b1, b2))
}

fn merge_efficiencies<S: ByteSource, W: Write + Seek>(
    inputs: &[RootFile<S>],
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    sources: &[(usize, Key)],
    fw: &mut FileWriter<W>,
) -> Result<()> {
    let mut effs: Vec<ReadEfficiency> = Vec::with_capacity(sources.len());
    for (fi, key) in sources {
        effs.push(inputs[*fi].efficiency(key)?);
    }
    let first = &effs[0];
    for e in &effs[1..] {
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
    }
    let passed_list: Vec<AnyHistogram> = effs.iter().map(|e| e.passed.clone()).collect();
    let total_list: Vec<AnyHistogram> = effs.iter().map(|e| e.total.clone()).collect();
    let passed = merge_any_histograms(&format!("{full_path} (passed)"), &passed_list)?;
    let total = merge_any_histograms(&format!("{full_path} (total)"), &total_list)?;

    let mut out = WriteEfficiency::from(first);
    out.name = key_name.to_string();
    out.passed = passed;
    out.total = total;
    fw.add_efficiency(dir_path, &out).map_err(map_write_err)
}

// ---------------------------------------------------------------------------
// Graphs (TGraph / TGraphErrors / TGraphAsymmErrors)
// ---------------------------------------------------------------------------

fn merge_graphs<S: ByteSource, W: Write + Seek>(
    inputs: &[RootFile<S>],
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    sources: &[(usize, Key)],
    fw: &mut FileWriter<W>,
) -> Result<()> {
    let mut graphs: Vec<ReadGraph> = Vec::with_capacity(sources.len());
    for (fi, key) in sources {
        graphs.push(inputs[*fi].graph(key)?);
    }
    let first = &graphs[0];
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
    let mut total_pts = 0usize;
    for g in &graphs {
        if g.class_name != first.class_name {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: graph class mismatch across files ({} vs {})",
                first.class_name, g.class_name
            )));
        }
        total_pts = total_pts
            .checked_add(g.x.len())
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(|| Error::Unsupported(format!("path {full_path:?}: merged graph point count overflows")))?;
    }
    let arrays_per_pt = match class {
        GraphClass::TGraph => 2u64,
        GraphClass::TGraphErrors => 4u64,
        GraphClass::TGraphAsymmErrors => 6u64,
    };
    let est_bytes = (total_pts as u64)
        .checked_mul(8 * arrays_per_pt)
        .and_then(|b| b.checked_add(1024))
        .ok_or_else(|| Error::Unsupported(format!("path {full_path:?}: merged graph size overflows")))?;
    if est_bytes > MAX_OBJECT_SIZE as u64 {
        return Err(Error::Unsupported(format!(
            "path {full_path:?}: merged graph would take ~{est_bytes} bytes, exceeding single-object limit {MAX_OBJECT_SIZE}"
        )));
    }

    let mut x = Vec::with_capacity(total_pts);
    let mut y = Vec::with_capacity(total_pts);
    let err_cap = if class == GraphClass::TGraph { 0 } else { total_pts };
    let mut ex_low = Vec::with_capacity(err_cap);
    let mut ex_high = Vec::with_capacity(err_cap);
    let mut ey_low = Vec::with_capacity(err_cap);
    let mut ey_high = Vec::with_capacity(err_cap);

    for g in &graphs {
        x.extend_from_slice(&g.x);
        y.extend_from_slice(&g.y);
        if class != GraphClass::TGraph {
            ex_low.extend_from_slice(&g.ex_low);
            ex_high.extend_from_slice(&g.ex_high);
            ey_low.extend_from_slice(&g.ey_low);
            ey_high.extend_from_slice(&g.ey_high);
        }
    }

    let mut out = match class {
        GraphClass::TGraph => WriteGraph::new(key_name, &first.title, x, y),
        GraphClass::TGraphErrors => WriteGraph::with_errors(key_name, &first.title, x, y, ex_low, ey_low),
        GraphClass::TGraphAsymmErrors => {
            WriteGraph::with_asymmetric_errors(key_name, &first.title, x, y, ex_low, ex_high, ey_low, ey_high)
        }
    };
    out.minimum = first.minimum;
    out.maximum = first.maximum;
    fw.add_graph(dir_path, &out).map_err(map_write_err)
}

// ---------------------------------------------------------------------------
// Metadata keys: TParameter<T>, TObjString, TNamed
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

fn merge_parameters<S: ByteSource, W: Write + Seek>(
    inputs: &[RootFile<S>],
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    sources: &[(usize, Key)],
    options: &MergeOptions,
    fw: &mut FileWriter<W>,
) -> Result<()> {
    let mut params: Vec<WriteParameter> = Vec::with_capacity(sources.len());
    for (fi, key) in sources {
        let p: ReadParameter = inputs[*fi].parameter(key)?;
        let wp = WriteParameter::try_from(&p).map_err(map_write_err)?;
        params.push(wp);
    }
    let first = &params[0];
    for p in &params[1..] {
        if !write_param_value_same_type(first.value, p.value) {
            return Err(Error::Unsupported(format!(
                "path {full_path:?}: TParameter type mismatch across input files ({} vs {})",
                first.class_name(),
                p.class_name()
            )));
        }
        if p.name != first.name || !write_param_value_eq(first.value, p.value) {
            match options.metadata_conflict {
                MetadataConflictPolicy::KeepFirst => {}
                MetadataConflictPolicy::ErrorOnMismatch => {
                    return Err(Error::Unsupported(format!(
                        "path {full_path:?}: metadata conflict on {} ({:?} vs {:?})",
                        first.class_name(),
                        first.value,
                        p.value
                    )));
                }
            }
        }
    }
    let mut out = first.clone();
    out.name = key_name.to_string();
    fw.add_parameter(dir_path, &out).map_err(map_write_err)
}

fn merge_obj_strings<S: ByteSource, W: Write + Seek>(
    inputs: &[RootFile<S>],
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    sources: &[(usize, Key)],
    options: &MergeOptions,
    fw: &mut FileWriter<W>,
) -> Result<()> {
    let mut list: Vec<ReadObjString> = Vec::with_capacity(sources.len());
    for (fi, key) in sources {
        list.push(inputs[*fi].obj_string(key)?);
    }
    let first = &list[0];
    for item in &list[1..] {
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
    let out = WriteObjString::from(first);
    fw.add_obj_string(dir_path, key_name, &out).map_err(map_write_err)
}

fn merge_nameds<S: ByteSource, W: Write + Seek>(
    inputs: &[RootFile<S>],
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    sources: &[(usize, Key)],
    options: &MergeOptions,
    fw: &mut FileWriter<W>,
) -> Result<()> {
    let mut list: Vec<ReadNamed> = Vec::with_capacity(sources.len());
    for (fi, key) in sources {
        list.push(inputs[*fi].named(key)?);
    }
    let first = &list[0];
    for item in &list[1..] {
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
    let out = WriteNamed::from(first);
    fw.add_named_as(dir_path, key_name, &out).map_err(map_write_err)
}

// ---------------------------------------------------------------------------
// TTree merging: schema validation, fast raw-basket copy, and bounded fallback
// ---------------------------------------------------------------------------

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

fn effective_branch_codec(file_compress: u32, branch_compress: i32) -> CodecFamily {
    let setting = if branch_compress > 0 { branch_compress } else { file_compress as i32 };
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
        if !matches!(branch.element_type, -1 | 0) || branch.streamer_type != -1 || leaf.class != "TLeafElement" || leaf.len != 1 || leaf.count.is_some() {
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
        "TLeafL" => {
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
            Error::Unsupported(format!("tree {full_path:?}: branch {:?} has invalid fixed length {}", branch.name, leaf.len))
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
    if tree.branches.is_empty() {
        return Err(Error::Unsupported(format!("tree {full_path:?}: tree has no branches")));
    }
    let mut specs = Vec::with_capacity(tree.branches.len());
    for b in &tree.branches {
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

fn magic_matches_codec(magic: &[u8], target: CodecFamily) -> bool {
    if magic.len() < 2 {
        return false;
    }
    match target {
        CodecFamily::Zlib => &magic[..2] == b"ZL",
        CodecFamily::Lz4 => &magic[..2] == b"L4",
        CodecFamily::Zstd => &magic[..2] == b"ZS",
        _ => false,
    }
}

fn verify_compressed_blocks(payload: &[u8], expected_obj_len: usize, target: CodecFamily) -> bool {
    let mut pos = 0usize;
    let mut total_uncomp = 0usize;
    while pos < payload.len() {
        let Some(hdr) = payload.get(pos..pos + 9) else {
            return false;
        };
        if !magic_matches_codec(hdr, target) {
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

/// Preflight all baskets of all input trees to decide whether fast raw-basket copying can succeed cleanly.
/// Returns `Ok(Some(plan))` when every basket passes every invariant, `Ok(None)` when we must fall back
/// to bounded-batch decode/re-encode, or `Err` on I/O/corruption errors.
fn preflight_fast_copy<S: ByteSource>(
    inputs: &[RootFile<S>],
    sources: &[(usize, Key)],
    trees: &[ReadTree],
    key_name: &str,
    specs: &[BranchSpec],
    target_compression: Compression,
) -> Result<Option<Vec<VerifiedRawBasket>>> {
    let target_setting = target_compression.setting().map_err(map_write_err)?;
    let target_codec = codec_family(target_setting);
    if matches!(target_codec, CodecFamily::Lzma | CodecFamily::Other(_)) {
        return Ok(None);
    }

    // 1. Metadata eligibility checks across every input tree and branch.
    let mut pending: Vec<(usize, usize, usize, u64, usize, u64, i64)> = Vec::new();
    let mut global_offset = 0u64;
    for ((&(file_idx, _), tree), _) in sources.iter().zip(trees).zip(0..trees.len()) {
        let file = &inputs[file_idx];
        let tree_entries = u64::try_from(tree.entries).map_err(|_| {
            Error::format(0, format!("tree {key_name:?} has negative entries {}", tree.entries))
        })?;
        for (b_idx, (branch, spec)) in tree.branches.iter().zip(specs).enumerate() {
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
            if effective_branch_codec(file.header().compress, branch.compress) != target_codec {
                return Ok(None);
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

    // 2. Coalesced header preflight per file in bounded chunks (does not load full basket payloads).
    let dst_key_lens: Vec<usize> = specs.iter().map(|s| dst_basket_key_len(&s.name, key_name)).collect();
    let mut verified = Vec::with_capacity(pending.len());

    // Group indices by file_idx while preserving per-branch chronological order in `verified`.
    let mut per_file: HashMap<usize, Vec<usize>> = HashMap::new();
    for (pos, &(file_idx, _, _, _, _, _, _)) in pending.iter().enumerate() {
        per_file.entry(file_idx).or_default().push(pos);
    }
    let mut results: Vec<Option<VerifiedRawBasket>> = vec![None; pending.len()];

    for (&file_idx, positions) in &per_file {
        let file = &inputs[file_idx];
        for chunk in positions.chunks(PREFLIGHT_BASKET_BATCH) {
            let spans: Vec<(u64, u64)> = chunk
                .iter()
                .map(|&p| {
                    let (_, _, _, seek, nbytes, _, _) = pending[p];
                    (seek, (nbytes.min(BASKET_HEADER_PROBE)) as u64)
                })
                .collect();
            let probes = file.read_spans(&spans)?;
            for (&p, probe) in chunk.iter().zip(probes) {
                let (_, b_idx, _, seek, nbytes, global_first, expected_nev) = pending[p];
                let spec = &specs[b_idx];
                let dst_kl = dst_key_lens[b_idx];

                // Parse TKey + 19-byte TBasket header; if the header + first 9 payload bytes exceeded our initial
                // 256-byte probe (e.g. very long branch/tree names), re-read just enough bytes.
                let mut hdr_buf = probe;
                let parsed_key = match parse_key(&mut Cursor::new(&hdr_buf, seek)) {
                    Ok(k) => k,
                    Err(_) => {
                        let extra = nbytes.min(i16::MAX as usize + 32);
                        hdr_buf = file.read(seek, extra)?;
                        match parse_key(&mut Cursor::new(&hdr_buf, seek)) {
                            Ok(k) => k,
                            Err(_) => return Ok(None),
                        }
                    }
                };
                let src_kl = parsed_key.key_len as usize;
                let need = src_kl.saturating_add(9).min(nbytes);
                if hdr_buf.len() < need {
                    hdr_buf = file.read(seek, need)?;
                }

                let mut c = Cursor::new(&hdr_buf, seek);
                let Ok(src_key) = parse_key(&mut c) else {
                    return Ok(None);
                };
                if src_key.seek_key != seek
                    || src_key.nbytes as usize != nbytes
                    || src_key.class_name != "TBasket"
                    || src_key.name != spec.name
                {
                    return Ok(None);
                }
                let (Ok(tb_ver), Ok(buf_size), Ok(nev_buf_size), Ok(nev_buf), Ok(src_last), Ok(flag)) =
                    (c.u16(), c.i32(), c.i32(), c.i32(), c.i32(), c.u8())
                else {
                    return Ok(None);
                };
                if !(2..=3).contains(&tb_ver)
                    || nev_buf_size < 0
                    || nev_buf <= 0
                    || i64::from(nev_buf) != expected_nev
                    || flag != 0
                    || c.pos() > src_kl
                    || src_kl > nbytes
                {
                    return Ok(None);
                }
                let obj_len = src_key.obj_len as usize;
                let payload_len = nbytes - src_kl;
                if obj_len > MAX_OBJECT_SIZE || payload_len > obj_len {
                    return Ok(None);
                }
                let Some(src_data_len) = usize::try_from(src_last).ok().and_then(|l| l.checked_sub(src_kl)) else {
                    return Ok(None);
                };
                if src_data_len > obj_len {
                    return Ok(None);
                }

                // CRITICAL ROOT FORMAT RULE:
                // - Fixed-size branches (entry_offset_len <= 0): payload has NO key-length-relative offsets,
                //   so raw bytes copy verbatim even across 32-bit <-> 64-bit key-length changes; update fLast!
                // - Variable-size branches (entry_offset_len > 0): entry-offset table inside payload is shifted
                //   by key_len, so raw bytes can ONLY copy verbatim when src_key_len == dst_key_len and identical
                //   branch name / tree title; otherwise fall back to re-encode!
                let dst_last = if spec.kind.is_variable() {
                    if src_kl != dst_kl || src_key.title != key_name {
                        return Ok(None);
                    }
                    src_last as usize
                } else {
                    let Some(width) = spec.kind.fixed_entry_width() else {
                        return Ok(None);
                    };
                    let Some(expected_bytes) = (nev_buf as usize).checked_mul(width) else {
                        return Ok(None);
                    };
                    if src_data_len != obj_len || src_data_len != expected_bytes {
                        return Ok(None);
                    }
                    let Some(l) = dst_kl.checked_add(src_data_len) else {
                        return Ok(None);
                    };
                    l
                };

                // Compression compatibility check on actual basket payload header(s).
                let is_compressed = payload_len < obj_len;
                match target_codec {
                    CodecFamily::None => {
                        if is_compressed {
                            return Ok(None);
                        }
                    }
                    CodecFamily::Zlib | CodecFamily::Lz4 | CodecFamily::Zstd => {
                        if is_compressed {
                            let Some(first_hdr) = hdr_buf.get(src_kl..src_kl + 9) else {
                                return Ok(None);
                            };
                            if !magic_matches_codec(first_hdr, target_codec) {
                                return Ok(None);
                            }
                            let comp0 = first_hdr[3] as usize
                                | ((first_hdr[4] as usize) << 8)
                                | ((first_hdr[5] as usize) << 16);
                            let uncomp0 = first_hdr[6] as usize
                                | ((first_hdr[7] as usize) << 8)
                                | ((first_hdr[8] as usize) << 16);
                            let Some(end0) = 9usize.checked_add(comp0) else {
                                return Ok(None);
                            };
                            if end0 == payload_len {
                                if uncomp0 != obj_len {
                                    return Ok(None);
                                }
                            } else if end0 < payload_len {
                                // Multi-block (>16 MiB) compressed basket: verify full block chain.
                                let full_payload = file.read(seek + src_kl as u64, payload_len)?;
                                if !verify_compressed_blocks(&full_payload, obj_len, target_codec) {
                                    return Ok(None);
                                }
                            } else {
                                return Ok(None);
                            }
                        }
                    }
                    _ => return Ok(None),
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
    }

    for item in results {
        let Some(v) = item else {
            return Ok(None);
        };
        verified.push(v);
    }
    Ok(Some(verified))
}

/// Extract `TLeafI::fMaximum` for counter branches directly from a `TTree`/`TNtuple` record without reading baskets.
/// Returns `None` for any counter whose `TLeafI` does not have `fIsRange` set (caller then scans the counter column).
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
                            if want && lcls == "TLeafI" {
                                let lv = c.version()?;
                                if lv.version == 1 {
                                    let base = c.version()?;
                                    let _ = c.tnamed()?;
                                    let _ = (c.i32()?, c.i32()?, c.i32()?);
                                    let is_range = c.u8()?;
                                    let _unsigned = c.u8()?;
                                    if let Some(base_end) = base.end {
                                        c.seek(base_end)?;
                                    }
                                    let _min = c.i32()?;
                                    let max = c.i32()?;
                                    if is_range != 0 && max >= 0 {
                                        let entry = maxima.entry(bname.clone()).or_insert(0);
                                        if max > *entry {
                                            *entry = max;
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

/// Merge a `TTree`/`TNtuple`/`TNtupleD`. Returns `Ok(true)` when fast raw-basket copying was used,
/// `Ok(false)` when bounded-batch decode/re-encode fallback was used.
fn merge_trees<S: ByteSource, W: Write + Seek>(
    inputs: &[RootFile<S>],
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    sources: &[(usize, Key)],
    options: &MergeOptions,
    fw: &mut FileWriter<W>,
) -> Result<bool> {
    let mut trees = Vec::with_capacity(sources.len());
    for (fi, _) in sources {
        trees.push(inputs[*fi].tree_at(full_path)?);
    }
    let specs = tree_to_specs(full_path, &trees[0])?;
    for (idx, t) in trees.iter().enumerate().skip(1) {
        let other_specs = tree_to_specs(full_path, t)?;
        if other_specs != specs {
            return Err(Error::Unsupported(format!(
                "tree {full_path:?}: branch schema mismatch in input file {idx}"
            )));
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

    // Identify counter branches (referenced by any CountedArray branch).
    let counter_branch_indices: HashMap<&str, usize> = specs
        .iter()
        .enumerate()
        .filter_map(|(i, s)| match s.kind {
            BranchKind::Scalar(Kind::I32) => Some((s.name.as_str(), i)),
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
        if let Some(plan) = preflight_fast_copy(inputs, sources, &trees, key_name, &specs, options.write.compression)? {
            // Compute counter leaf maxima across all input trees (from TLeafI::fMaximum, zero basket reads
            // when available; falling back to scanning only the counter column if fIsRange was unset).
            let mut counter_max: HashMap<usize, i32> = HashMap::new();
            if !used_counters.is_empty() {
                for ((fi, key), tree) in sources.iter().zip(&trees) {
                    let parsed = extract_counter_maxima_from_tree_record(&inputs[*fi], key, &used_counters)?;
                    for &cname in &used_counters {
                        let Some(&b_idx) = counter_branch_indices.get(cname) else {
                            continue;
                        };
                        let m = if let Some(&v) = parsed.get(cname) {
                            v
                        } else {
                            scan_counter_branch_max(&inputs[*fi], &tree.branches[b_idx], tree.entries, options.tree_batch_entries)?
                        };
                        let slot = counter_max.entry(b_idx).or_insert(0);
                        if m > *slot {
                            *slot = m;
                        }
                    }
                }
            }

            let mut tw = fw
                .create_tree(dir_path, key_name, &tree_title, specs)
                .map_err(map_write_err)?;

            // Stream baskets in bounded read chunks per file (no decompression, no recompression).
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
                let raws = inputs[file_idx].read_spans(&spans)?;
                for (bk, raw) in plan[cursor..batch_end].iter().zip(raws) {
                    let payload = raw.get(bk.src_key_len..).ok_or_else(|| {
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
                cursor = batch_end;
            }
            for (b_idx, max_val) in counter_max {
                tw.raise_counter_max(b_idx, max_val);
            }
            tw.set_total_entries(total_entries).map_err(map_write_err)?;
            tw.finish().map_err(map_write_err)?;
            return Ok(true);
        }
    }

    // Fallback path: bounded-batch decode and re-encode.
    let mut tw = fw
        .create_tree(dir_path, key_name, &tree_title, specs.clone())
        .map_err(map_write_err)?;
    let batch_size = i64::try_from(options.tree_batch_entries).unwrap_or(i64::MAX).max(1);
    for ((fi, _), tree) in sources.iter().zip(&trees) {
        let file = &inputs[*fi];
        let mut start = 0i64;
        while start < tree.entries {
            let stop = start.saturating_add(batch_size).min(tree.entries);
            let mut cols = Vec::with_capacity(specs.len());
            for (branch, spec) in tree.branches.iter().zip(&specs) {
                cols.push(read_branch_column(file, branch, spec, start, stop)?);
            }
            tw.fill_batch(&cols).map_err(map_write_err)?;
            start = stop;
        }
    }
    tw.finish().map_err(map_write_err)?;
    Ok(false)
}

fn scan_counter_branch_max<S: ByteSource>(
    file: &RootFile<S>,
    branch: &Branch,
    entries: i64,
    batch_entries: usize,
) -> Result<i32> {
    let step = i64::try_from(batch_entries).unwrap_or(i64::MAX).max(1);
    let mut start = 0i64;
    let mut max_val = 0i32;
    while start < entries {
        let stop = start.saturating_add(step).min(entries);
        let vals = file.read_range(branch, start, stop)?;
        for v in vals.to_i32_vec()? {
            if v < 0 {
                return Err(Error::format(0, format!("counter branch {:?} has negative count {v}", branch.name)));
            }
            if v > max_val {
                max_val = v;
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

fn read_branch_column<S: ByteSource>(
    file: &RootFile<S>,
    branch: &Branch,
    spec: &BranchSpec,
    start: i64,
    stop: i64,
) -> Result<Column> {
    match &spec.kind {
        BranchKind::Scalar(kind) => {
            let vals = file.read_range(branch, start, stop)?;
            values_to_scalar_column(vals, *kind)
        }
        BranchKind::FixedArray { kind, len } => {
            let vals = file.read_range(branch, start, stop)?;
            Ok(Column::FixedArray { kind: *kind, len: *len, values: vals.bytes })
        }
        BranchKind::CountedArray { kind, counter } => {
            let vals = file.read_range(branch, start, stop)?;
            let counts = vals
                .counts
                .ok_or_else(|| Error::format(0, format!("counted branch {:?} read without entry counts", branch.name)))?;
            Ok(Column::Counted { counter: counter.clone(), kind: *kind, counts, values: vals.bytes })
        }
        BranchKind::Vector(kind) => {
            let vals = file.read_range(branch, start, stop)?;
            let counts = vals
                .counts
                .ok_or_else(|| Error::format(0, format!("vector branch {:?} read without entry counts", branch.name)))?;
            Ok(Column::Vector { kind: *kind, counts, values: vals.bytes })
        }
        BranchKind::StdString => Ok(Column::StdString(file.read_strings(branch, start, stop)?)),
        BranchKind::TString => Ok(Column::TString(file.read_strings(branch, start, stop)?)),
        BranchKind::VectorString => Ok(Column::VectorString(file.read_string_vectors(branch, start, stop)?)),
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
    for top in nt.top_fields() {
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

fn rntuple_schemas_equal(a: &RNTuple, b: &RNTuple) -> bool {
    let ta = a.top_fields();
    let tb = b.top_fields();
    if ta.len() != tb.len() {
        return false;
    }
    ta.iter()
        .zip(&tb)
        .all(|(fa, fb)| rntuple_field_trees_equal(a, fa.id, b, fb.id, 1))
}

fn merge_rntuples<S: ByteSource, W: Write + Seek>(
    inputs: &[RootFile<S>],
    dir_path: &str,
    full_path: &str,
    key_name: &str,
    sources: &[(usize, Key)],
    options: &MergeOptions,
    fw: &mut FileWriter<W>,
) -> Result<()> {
    let mut ntuples: Vec<RNTuple> = Vec::with_capacity(sources.len());
    for (fi, key) in sources {
        ntuples.push(inputs[*fi].rntuple(key)?);
    }
    let base_schema = reconstruct_rntuple_schema(&ntuples[0], full_path)?;
    for (idx, nt) in ntuples.iter().enumerate().skip(1) {
        if !rntuple_schemas_equal(&ntuples[0], nt) {
            return Err(Error::Unsupported(format!(
                "RNTuple {full_path:?}: schema mismatch in input file {idx}"
            )));
        }
        // Also validate reconstructibility (e.g. rejects projected fields if any differ).
        let _ = reconstruct_rntuple_schema(nt, full_path)?;
    }

    // Preserve agreed writable column encodings when all inputs use the same column types.
    let mut final_schema = RNTupleSchema::new().with_description(&base_schema.description);
    for (top_idx, (fname, fspec)) in base_schema.fields.into_iter().enumerate() {
        let top_ids: Vec<usize> = ntuples.iter().map(|nt| nt.top_fields()[top_idx].id).collect();
        let encoded_spec = apply_agreed_encoding(&ntuples, &top_ids, fspec, 1);
        final_schema.add_field(fname, encoded_spec);
    }

    let top_names: Vec<String> = final_schema.fields.iter().map(|(n, _)| n.clone()).collect();
    let top_refs: Vec<&str> = top_names.iter().map(String::as_str).collect();
    let mut stream = fw
        .create_rntuple(dir_path, key_name, final_schema, options.rntuple.clone())
        .map_err(map_write_err)?;

    let chunk_entries = options.tree_batch_entries.max(1) as u64;
    let preserve_input_clusters = options.rntuple.cluster_entries == 0;

    for ((fi, _), nt) in sources.iter().zip(&ntuples) {
        let file = &inputs[*fi];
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
                    Error::format(nt.anchor.seek_footer, format!("RNTuple {full_path:?}: cluster entry range overflow"))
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
    }

    stream.finish().map_err(map_write_err)
}
