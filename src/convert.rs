//! Streaming pure-Rust `TTree` (and [`TreeChain`]) → Format 1.0 `ROOT::RNTuple` converter.
//!
//! Reads `TTree` branches in bounded entry batches (`batch_entries`) and streams columnar
//! [`FieldData`] directly into [`FileWriter::create_rntuple`] without per-row [`crate::rntuple::EntryValue`]
//! boxing and without loading entire large trees into RAM.
//!
//! ## Supported `TTree` branch types
//! - All 11 numeric/boolean scalar types (`bool`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`, `u64`,
//!   `f32`, `f64`), including ROOT compressed floats (`Float16_t` → `f32`, `Double32_t` → `f64`) and
//!   split-collection element-count branches (`i32`).
//! - Fixed-size numeric/boolean arrays (`x[N]/T`) → `std::array<T, N>`.
//! - Counted jagged numeric/boolean arrays (`Jet_pt[nJet]/F`, split-collection members) and unsplit
//!   `std::vector<T>` → `std::vector<T>` or `ROOT::VecOps::RVec<T>` (selected via [`JaggedContainer`]).
//! - Counted jagged arrays of fixed-size arrays (`xy[n][M]/F`, split-collection fixed-array members) →
//!   `std::vector<std::array<T, M>>` or `ROOT::VecOps::RVec<std::array<T, M>>`.
//! - Nested numeric vectors (`std::vector<std::vector<T>>` and deeper, up to [`crate::columns::MAX_VECTOR_DEPTH`])
//!   → recursively nested `std::vector<...>`.
//! - Strings (`std::string`, `TString`, `TLeafC`) → `std::string`.
//! - String vectors (`std::vector<std::string>`, `std::vector<TString>`) → `std::vector<std::string>`.
//! - Split structs / split collections: container-only parent branches are traversed to their leaves,
//!   and field names containing characters disallowed by RNTuple (`.`, `/`, `\`, whitespace) are sanitized
//!   with strict collision detection.
//! - Empty trees (0 entries) produce valid 0-entry Format 1.0 `ROOT::RNTuple`s.

use std::collections::{HashMap, HashSet};
use std::io::{BufWriter, Seek, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};

use crate::bulk::{for_each_entry_in_range, NestedValues, Values};
use crate::chain::TreeChain;
use crate::columns::{self, Kind, Shape, MAX_VECTOR_DEPTH};
use crate::error::{Error, Result};
use crate::file::RootFile;
#[cfg(feature = "remote")]
use crate::remote::{RemoteFile, RemoteOptions};
use crate::rntuple::{FieldData, FieldSpec, RNTupleSchema, RNTupleWriteOptions, DEFAULT_PAGE_SIZE};
#[cfg(feature = "remote")]
use crate::source::is_remote_url;
use crate::source::{strip_file_url, ByteSource, LocalFile};
use crate::tree::{Branch, Tree};
use crate::write::{write_replacing, Compression, FileWriter, Options, RNTupleStream, WriteError};

/// Policy when encountering a `TTree` leaf branch whose type or layout cannot be converted to RNTuple.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnsupportedBranchPolicy {
    /// Fail conversion with [`Error::Unsupported`] naming the branch and reason (default).
    #[default]
    Error,
    /// Skip the unsupported branch and record `(branch_path, reason)` in [`ConvertReport::branches_skipped`].
    Skip,
}

/// RNTuple container type used for 1D jagged arrays (`x[n]/T`), split-collection members, and unsplit `std::vector<T>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum JaggedContainer {
    /// Emit `std::vector<T>` (default).
    #[default]
    StdVector,
    /// Emit `ROOT::VecOps::RVec<T>`.
    RVec,
}

/// Options controlling streaming `TTree` → Format 1.0 `ROOT::RNTuple` conversion.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ConvertOptions {
    /// Compression codec for RNTuple envelopes and pages (default: `Compression::Zstd(3)`).
    pub compression: Compression,
    /// Target entries per RNTuple cluster (`0` = single cluster; default: `65_536`).
    pub cluster_entries: u64,
    /// Target uncompressed page size per physical column (default: [`DEFAULT_PAGE_SIZE`] = 64 KiB).
    pub page_size: usize,
    /// Maximum number of entries read and buffered per streaming batch (default: `65_536`).
    pub batch_entries: usize,
    /// Whether to write per-page XXH3-64 checksums (default: `true`).
    pub checksums: bool,
    /// Optional ordered subset of source branch names/paths (`None` = convert all leaf branches).
    pub branches: Option<Vec<String>>,
    /// RNTuple container type for jagged arrays and unsplit `std::vector<T>` (default: [`JaggedContainer::StdVector`]).
    pub jagged_container: JaggedContainer,
    /// How to handle unsupported leaf branch types/layouts (default: [`UnsupportedBranchPolicy::Error`]).
    pub unsupported_policy: UnsupportedBranchPolicy,
    /// Optional RNTuple description (`None` = use the source `TTree` title).
    pub description: Option<String>,
    /// File-level writer options used by `*_file` helpers (including `large_file_threshold`, `time`, `uuid`).
    pub write_options: Options,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        ConvertOptions {
            compression: Compression::Zstd(3),
            cluster_entries: 65_536,
            page_size: DEFAULT_PAGE_SIZE,
            batch_entries: 65_536,
            checksums: true,
            branches: None,
            jagged_container: JaggedContainer::StdVector,
            unsupported_policy: UnsupportedBranchPolicy::Error,
            description: None,
            write_options: Options {
                compression: Compression::Zstd(3),
                ..Options::default()
            },
        }
    }
}

impl ConvertOptions {
    pub fn with_compression(mut self, compression: Compression) -> Self {
        self.compression = compression;
        self.write_options.compression = compression;
        self
    }

    pub fn with_cluster_entries(mut self, cluster_entries: u64) -> Self {
        self.cluster_entries = cluster_entries;
        self
    }

    pub fn with_page_size(mut self, page_size: usize) -> Self {
        self.page_size = page_size;
        self
    }

    pub fn with_batch_entries(mut self, batch_entries: usize) -> Self {
        self.batch_entries = batch_entries;
        self
    }

    pub fn with_checksums(mut self, checksums: bool) -> Self {
        self.checksums = checksums;
        self
    }

    pub fn with_branches<I, S>(mut self, branches: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.branches = Some(
            branches
                .into_iter()
                .map(|s| s.as_ref().to_string())
                .collect(),
        );
        self
    }

    pub fn with_jagged_container(mut self, jagged_container: JaggedContainer) -> Self {
        self.jagged_container = jagged_container;
        self
    }

    pub fn with_unsupported_policy(mut self, unsupported_policy: UnsupportedBranchPolicy) -> Self {
        self.unsupported_policy = unsupported_policy;
        self
    }

    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    pub fn with_write_options(mut self, write_options: Options) -> Self {
        self.write_options = write_options;
        self
    }
}

/// Summary returned after converting a `TTree` or [`TreeChain`] to a Format 1.0 `ROOT::RNTuple`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConvertReport {
    /// Total entries written to the RNTuple.
    pub entries: u64,
    /// RNTuple field names written, in schema order.
    pub fields_converted: Vec<String>,
    /// Source leaf branches skipped under [`UnsupportedBranchPolicy::Skip`], as `(branch_path, reason)`.
    pub branches_skipped: Vec<(String, String)>,
    /// Number of RNTuple clusters written.
    pub clusters: usize,
}

// ---------------------------------------------------------------------------
// Which branches become which fields
// ---------------------------------------------------------------------------

/// Read strategy for a converted TTree branch.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Column {
    /// Numeric scalar, fixed-size array (`array: Some(n)`), jagged vector (`jagged: true`), or jagged array.
    Numbers {
        array: Option<usize>,
        jagged: bool,
    },
    NestedVector,
    String,
    StringVector,
}

/// Planned output RNTuple field paired with its source tree branch.
#[derive(Debug, Clone)]
struct PlannedField {
    source_path: String,
    field_name: String,
    column: Column,
    spec: FieldSpec,
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::Unsupported(message.into())
}

fn write_error(err: WriteError) -> Error {
    match err {
        WriteError::Io(io) => Error::Io(io),
        other => unsupported(other.to_string()),
    }
}

fn validate_options(options: &ConvertOptions) -> Result<()> {
    const MAX_PAGE_SIZE: usize = 1 << 28;
    if options.batch_entries == 0 {
        return Err(unsupported(
            "ConvertOptions::batch_entries must be at least 1",
        ));
    }
    if options.page_size == 0 || options.page_size > MAX_PAGE_SIZE {
        return Err(unsupported(format!(
            "ConvertOptions::page_size {} is out of range (1..={MAX_PAGE_SIZE})",
            options.page_size
        )));
    }
    options.compression.setting().map_err(write_error)?;
    crate::write::checked_threshold(&options.write_options).map_err(write_error)?;
    Ok(())
}

/// Sanitize a branch path into a valid RNTuple field name by replacing forbidden characters (`.`, `/`, `\`, NUL, whitespace) with `_`.
fn sanitize_field_name(path: &str) -> Result<String> {
    if path.is_empty() {
        return Err(unsupported("cannot convert branch with an empty name"));
    }
    let forbidden = |c: char| matches!(c, '.' | '/' | '\\' | '\0') || c.is_whitespace();
    Ok(path.replace(forbidden, "_"))
}

fn number(kind: Kind) -> FieldSpec {
    match kind {
        Kind::Bool => FieldSpec::Bool,
        Kind::I8 => FieldSpec::I8,
        Kind::U8 => FieldSpec::U8,
        Kind::I16 => FieldSpec::I16,
        Kind::U16 => FieldSpec::U16,
        Kind::I32 => FieldSpec::I32,
        Kind::U32 => FieldSpec::U32,
        Kind::I64 => FieldSpec::I64,
        Kind::U64 => FieldSpec::U64,
        Kind::F32 => FieldSpec::F32,
        Kind::F64 => FieldSpec::F64,
    }
}

/// Determine the read strategy and RNTuple [`FieldSpec`] for `branch`, or `Error::Unsupported` if inconvertible.
fn column<S: ByteSource>(
    file: &RootFile<S>,
    branch: &Branch,
    shape: &Shape,
    container: JaggedContainer,
) -> Result<(Column, FieldSpec)> {
    let name = &branch.name;
    let (array, jagged) = match shape {
        Shape::Scalar => (None, false),
        Shape::Fixed(0) => {
            return Err(unsupported(format!(
                "branch {name}: fixed-size array has length 0"
            )))
        }
        Shape::Fixed(len) => (Some(*len), false),
        Shape::Jagged { .. } | Shape::Vector(_) => (None, true),
        Shape::JaggedFixed { len: 0, .. } => {
            return Err(unsupported(format!(
                "branch {name}: jagged fixed-size array has inner length 0"
            )))
        }
        Shape::JaggedFixed { len, .. } => (Some(*len), true),
        Shape::NestedVector { kind, depth } => {
            if !(2..=MAX_VECTOR_DEPTH).contains(depth) {
                return Err(unsupported(format!(
                    "branch {name}: nested vector depth {depth} outside 2..={MAX_VECTOR_DEPTH}"
                )));
            }
            let spec = (0..*depth).fold(number(*kind), |item, _| FieldSpec::vector(item));
            return Ok((Column::NestedVector, spec));
        }
        Shape::String => return Ok((Column::String, FieldSpec::String)),
        Shape::VectorString => {
            return Ok((Column::StringVector, FieldSpec::vector(FieldSpec::String)))
        }
        Shape::Object { class } => {
            return Err(unsupported(format!(
                "unsplit object branch of class {class} is not supported"
            )))
        }
        Shape::VectorObject { class } => {
            return Err(unsupported(format!(
                "unsplit std::vector<{class}> object branch is not supported"
            )))
        }
        Shape::Unreadable { reason } => return Err(unsupported(reason)),
    };
    let mut spec = number(Kind::of(branch)?);
    columns::resolve_float_pack(file, branch)?;
    if let Some(len) = array {
        spec = FieldSpec::array(len, spec);
    }
    if jagged {
        spec = match container {
            JaggedContainer::StdVector => FieldSpec::vector(spec),
            JaggedContainer::RVec => FieldSpec::rvec(spec),
        };
    }
    Ok((Column::Numbers { array, jagged }, spec))
}

/// Whether a branch with sub-branches has entries of its own (the `Int_t` element count of a split `TClonesArray` or
/// STL collection), rather than only holding its sub-branches.
fn parent_has_own_data(tree: &Tree, branch: &Branch) -> bool {
    tree.entries <= 0
        || branch.entries >= tree.entries
            && (branch.write_basket > 0 || !branch.embedded_baskets.is_empty())
}

/// Planned output fields derived from a `TTree`, together with skipped branches and skip reasons.
#[derive(Default)]
struct Plan {
    fields: Vec<PlannedField>,
    skipped: Vec<(String, String)>,
}

impl Plan {
    /// Build a conversion plan from `options.branches` if specified, otherwise from `tree.aliases` or all branches.
    fn new<S: ByteSource>(
        file: &RootFile<S>,
        tree: &Tree,
        options: &ConvertOptions,
    ) -> Result<Plan> {
        if tree.entries < 0 {
            return Err(Error::format(
                0,
                format!("tree {}: negative entry count {}", tree.name, tree.entries),
            ));
        }
        let walk = tree.walk();
        let inventory = columns::inventory(tree);
        let mut plan = Plan::default();
        let mut paths = HashMap::new();
        let mut add = |path: &str, i: usize, by_name: bool| {
            let (branch, shape) = (walk[i].1, &inventory[i].shape);
            let holds = branch.branches.len();
            let reason = match column(file, branch, shape, options.jagged_container) {
                Ok(_) if holds > 0 && !parent_has_own_data(tree, branch) => format!(
                    "container branch has {holds} sub-branches and no readable data of its own; select its leaf sub-branches"
                ),
                Ok((column, spec)) => return plan.add(&mut paths, path, column, spec),
                Err(Error::Unsupported(reason)) if holds > 0 => format!(
                    "split container branch ({reason}) has {holds} sub-branches; select its leaf sub-branches"
                ),
                Err(Error::Unsupported(reason)) => reason,
                Err(e) => return Err(e),
            };
            // Container-only parent branches are expanded into their sub-branches.
            if holds > 0 && !by_name {
                return Ok(());
            }
            match options.unsupported_policy {
                UnsupportedBranchPolicy::Error => {
                    Err(unsupported(format!("branch {path}: {reason}")))
                }
                UnsupportedBranchPolicy::Skip => {
                    plan.skipped.push((path.to_owned(), reason));
                    Ok(())
                }
            }
        };
        let place = |name: &String| {
            let branch = tree.branch(name);
            branch
                .and_then(|branch| walk.iter().position(|(_, b)| std::ptr::eq(*b, branch)))
                .ok_or_else(|| Error::BranchNotFound(name.clone()))
        };
        if let Some(names) = &options.branches {
            for name in names {
                add(name, place(name)?, true)?;
            }
        } else if let Some(aliases) = &tree.aliases {
            for alias in aliases.keys() {
                add(alias, place(alias)?, false)?;
            }
        } else {
            for (i, info) in inventory.iter().enumerate() {
                add(&info.path, i, false)?;
            }
        }
        Ok(plan)
    }

    /// Plan and register the field for the branch at `path`, tracking existing field names in `paths` for collision checks.
    fn add(
        &mut self,
        paths: &mut HashMap<String, String>,
        path: &str,
        column: Column,
        spec: FieldSpec,
    ) -> Result<()> {
        let field_name = sanitize_field_name(path)?;
        if let Some(other) = paths.insert(field_name.clone(), path.to_owned()) {
            return Err(unsupported(format!(
                "RNTuple field name collision: branches {other:?} and {path:?} both map to field name {field_name:?}"
            )));
        }
        self.fields.push(PlannedField {
            source_path: path.to_owned(),
            field_name,
            column,
            spec,
        });
        Ok(())
    }

    fn schema(&self, tree: &Tree, options: &ConvertOptions) -> RNTupleSchema {
        let description = options.description.as_ref().unwrap_or(&tree.title);
        let mut schema = RNTupleSchema::new().with_description(description);
        for field in &self.fields {
            schema.add_field(field.field_name.clone(), field.spec.clone());
        }
        schema
    }
}

// ---------------------------------------------------------------------------
// Reading batches and writing them
// ---------------------------------------------------------------------------

/// Convert decoded numeric [`Values`] into RNTuple [`FieldData`] matching `Column::Numbers`.
fn numbers(
    values: Values,
    array: Option<usize>,
    jagged: bool,
    source_path: &str,
) -> Result<FieldData> {
    let refuse = |why: String| Err(Error::format(0, format!("branch {source_path}: {why}")));
    let counts = values.counts.unwrap_or_default();
    let mut data = FieldData::Values(Values {
        counts: None,
        ..values
    });
    let len = array.unwrap_or(1);
    if array.is_some() {
        data = FieldData::Array {
            size: len,
            items: Box::new(data),
        };
    }
    if !jagged {
        return match counts.iter().find(|&&count| count != len) {
            Some(count) => refuse(format!("an entry holds {count} values instead of {len}")),
            None => Ok(data),
        };
    }
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    let mut end = 0;
    offsets.push(end);
    for count in counts {
        if !count.is_multiple_of(len) {
            return refuse(format!(
                "jagged fixed-array entry has {count} scalars, not divisible by {len}"
            ));
        }
        end += (count / len) as u64;
        offsets.push(end);
    }
    Ok(FieldData::Collection {
        offsets,
        items: Box::new(data),
    })
}

fn nested_vectors(values: NestedValues) -> FieldData {
    let numbers = FieldData::Values(Values {
        kind: values.kind,
        bytes: values.bytes,
        counts: None,
    });
    let levels = values.offsets.into_iter().rev();
    levels.fold(numbers, |items, offsets| FieldData::Collection {
        offsets: offsets.into_iter().map(|offset| offset as u64).collect(),
        items: Box::new(items),
    })
}

/// Flat buffer of concatenated strings with cumulative byte offsets.
struct Strings {
    offsets: Vec<u64>,
    bytes: Vec<u8>,
}

impl Strings {
    fn new() -> Self {
        Strings {
            offsets: vec![0],
            bytes: Vec::new(),
        }
    }

    fn push(&mut self, s: &str) {
        self.bytes.extend_from_slice(s.as_bytes());
        self.offsets.push(self.bytes.len() as u64);
    }

    fn into_data(self) -> FieldData {
        FieldData::Strings {
            offsets: self.offsets,
            bytes: self.bytes,
        }
    }
}

/// Read `range` from a string branch (`Column::String`).
fn strings<S: ByteSource>(
    file: &RootFile<S>,
    branch: &Branch,
    range: &Range<i64>,
) -> Result<FieldData> {
    let mut read = Strings::new();
    for_each_entry_in_range(file, branch, range.start, range.end, |entry, _| {
        read.push(&crate::strings::value(branch, entry)?);
        Ok(())
    })?;
    Ok(read.into_data())
}

/// Read `range` from a string-vector branch (`Column::StringVector`).
fn string_vectors<S: ByteSource>(
    file: &RootFile<S>,
    branch: &Branch,
    range: &Range<i64>,
) -> Result<FieldData> {
    let mut read = Strings::new();
    let mut offsets = vec![0];
    for_each_entry_in_range(file, branch, range.start, range.end, |entry, _| {
        for s in crate::strings::vector_values(branch, entry)? {
            read.push(&s);
        }
        offsets.push(read.offsets.len() as u64 - 1);
        Ok(())
    })?;
    Ok(FieldData::Collection {
        offsets,
        items: Box::new(read.into_data()),
    })
}

/// One source `TTree` paired with its resolved branch handles for conversion.
struct Input<'a, S: ByteSource> {
    file: &'a RootFile<S>,
    tree: &'a Tree,
    fields: Vec<PlannedField>,
}

impl<S: ByteSource> Input<'_, S> {
    /// Stream all entries from this tree into `writer` in batches of roughly `batch_entries`.
    fn stream<W: Write + Seek>(
        &self,
        batch_entries: usize,
        out: &mut RNTupleStream<'_, W>,
    ) -> Result<()> {
        let (file, tree) = (self.file, self.tree);
        let mut columns = Vec::with_capacity(self.fields.len());
        let mut numeric = Vec::new();
        for field in &self.fields {
            let path = &field.source_path;
            let branch = tree.branch(path);
            let branch = branch.ok_or_else(|| Error::BranchNotFound(path.clone()))?;
            columns.push((branch, field));
            if matches!(field.column, Column::Numbers { .. }) {
                numeric.push(branch);
            }
        }
        if tree.entries == 0 {
            return Ok(());
        }
        if columns.is_empty() {
            return out.fill_empty(tree.entries as u64).map_err(write_error);
        }
        let batch_entries = i64::try_from(batch_entries).unwrap_or(i64::MAX);
        let mut batches = file.iter_branches(tree, &numeric, batch_entries)?;
        while let Some(batch) = batches.next_with_range() {
            let (range, values) = batch?;
            let mut values = values.into_iter();
            let mut data = Vec::with_capacity(columns.len());
            for (branch, field) in &columns {
                data.push(match field.column {
                    Column::Numbers { array, jagged } => {
                        let values = values.next().expect("values of every numeric branch");
                        numbers(values, array, jagged, &field.source_path)?
                    }
                    Column::NestedVector => {
                        nested_vectors(file.read_nested_range(branch, range.start, range.end)?)
                    }
                    Column::String => strings(file, branch, &range)?,
                    Column::StringVector => string_vectors(file, branch, &range)?,
                });
            }
            out.fill_batch(&data).map_err(write_error)?;
        }
        Ok(())
    }
}

/// Conversion plan spanning one or more input trees written sequentially into a single RNTuple.
struct Conversion<'a, S: ByteSource> {
    inputs: Vec<Input<'a, S>>,
    schema: RNTupleSchema,
    name: &'a str,
    skipped: Vec<(String, String)>,
    options: &'a ConvertOptions,
}

impl<'a, S: ByteSource> Conversion<'a, S> {
    /// Build a conversion job for a single tree at `tree_path` (defaulting the RNTuple name to the tree's name).
    fn new(
        file: &'a RootFile<S>,
        tree: &'a Tree,
        tree_path: &'a str,
        name: Option<&'a str>,
        options: &'a ConvertOptions,
    ) -> Result<Self> {
        let plan = Plan::new(file, tree, options)?;
        let own_name = Some(tree.name.as_str()).filter(|n| !n.is_empty() && !n.contains('/'));
        let last_name = || tree_path.rsplit('/').next().unwrap_or(tree_path);
        Ok(Conversion {
            schema: plan.schema(tree, options),
            name: name.or(own_name).unwrap_or_else(last_name),
            skipped: plan.skipped,
            inputs: vec![Input {
                file,
                tree,
                fields: plan.fields,
            }],
            options,
        })
    }

    /// Build a conversion job for a tree chain, verifying that every file matches file 0's planned fields.
    fn of_chain(
        chain: &'a TreeChain<S>,
        name: Option<&'a str>,
        options: &'a ConvertOptions,
    ) -> Result<Self> {
        let [first, others @ ..] = chain.files() else {
            return Err(unsupported(
                "cannot convert an empty TreeChain with no input files",
            ));
        };
        let mut all = Conversion::new(first, chain.tree(0)?, chain.tree_path(), name, options)?;
        let mut skipped: HashSet<String> =
            all.skipped.iter().map(|(path, _)| path.clone()).collect();
        for (i, file) in others.iter().enumerate() {
            let tree = chain.tree(i + 1)?;
            let plan = Plan::new(file, tree, options)?;
            let source = file.source().describe();
            let differs =
                |why: String| unsupported(format!("TreeChain file {} ({source}){why}", i + 1));
            let expected = &all.inputs[0].fields;
            if plan.fields.len() != expected.len() {
                return Err(differs(format!(
                    " has {} convertible fields, expected {} (matching file 0)",
                    plan.fields.len(),
                    expected.len()
                )));
            }
            let fields = plan.fields.into_iter();
            let mut found: HashMap<String, PlannedField> = fields
                .map(|field| (field.field_name.clone(), field))
                .collect();
            let fields = expected.iter().map(|expected| {
                let name = &expected.field_name;
                let field = found.remove(name).ok_or_else(|| {
                    let path = &expected.source_path;
                    differs(format!(": missing field {name:?} (source branch {path:?})"))
                })?;
                if field.spec != expected.spec {
                    return Err(differs(format!(
                        ": field {name:?} schema mismatch ({:?} vs {:?})",
                        field.spec, expected.spec
                    )));
                }
                Ok(field)
            });
            let fields = fields.collect::<Result<_>>()?;
            all.inputs.push(Input { file, tree, fields });
            let new = plan
                .skipped
                .into_iter()
                .filter(|(path, _)| skipped.insert(path.clone()));
            all.skipped.extend(new);
        }
        Ok(all)
    }

    /// Write the planned RNTuple into directory `dir` of `writer`.
    fn write<W: Write + Seek>(
        self,
        writer: &mut FileWriter<W>,
        dir: &str,
    ) -> Result<ConvertReport> {
        let options = self.options;
        let rntuple_options = RNTupleWriteOptions::default()
            .with_compression(options.compression)
            .with_page_size(options.page_size)
            .with_cluster_entries(options.cluster_entries)
            .with_checksums(options.checksums);
        let fields = &self.inputs[0].fields;
        let fields_converted = fields.iter().map(|f| f.field_name.clone()).collect();
        let mut out = writer
            .create_rntuple(dir, self.name, self.schema, rntuple_options)
            .map_err(write_error)?;
        for input in &self.inputs {
            input.stream(options.batch_entries, &mut out)?;
        }
        let entries = out.entries();
        out.finish().map_err(write_error)?;
        let clusters = match options.cluster_entries {
            0 => entries.min(1),
            size => entries.div_ceil(size),
        };
        Ok(ConvertReport {
            entries,
            fields_converted,
            branches_skipped: self.skipped,
            clusters: usize::try_from(clusters).unwrap_or(usize::MAX),
        })
    }

    /// Write a standalone RNTuple file atomically to `output`, rejecting outputs that alias any file in `local_inputs`.
    fn write_file(self, output: &Path, local_inputs: &[PathBuf]) -> Result<ConvertReport> {
        let local_inputs: Vec<&Path> = local_inputs.iter().map(PathBuf::as_path).collect();
        let same =
            |p: &Path| unsupported(format!("output path {} matches an input file", p.display()));
        write_replacing(output, &local_inputs, same, |file| {
            let name = output.file_name().unwrap_or_default().to_string_lossy();
            let options = &self.options.write_options;
            let mut writer =
                FileWriter::new(BufWriter::new(file), &name, options).map_err(write_error)?;
            let report = self.write(&mut writer, "")?;
            let mut file = writer.finish().map_err(write_error)?;
            file.flush()
                .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", output.display())))?;
            Ok(report)
        })
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Inspect `tree` and infer the Format 1.0 [`RNTupleSchema`] that [`tree_to_rntuple`] will write.
///
/// Returns `(schema, fields_converted, branches_skipped)`:
/// - `schema`: the inferred [`RNTupleSchema`] (description defaults to `tree.title` unless overridden in `options`).
/// - `fields_converted`: converted RNTuple field names in schema order.
/// - `branches_skipped`: `(branch_path, reason)` for leaf branches skipped under [`UnsupportedBranchPolicy::Skip`].
#[allow(clippy::type_complexity)]
pub fn infer_rntuple_schema<S: ByteSource>(
    file: &RootFile<S>,
    tree: &Tree,
    options: &ConvertOptions,
) -> Result<(RNTupleSchema, Vec<String>, Vec<(String, String)>)> {
    validate_options(options)?;
    let plan = Plan::new(file, tree, options)?;
    let schema = plan.schema(tree, options);
    let fields_converted = plan.fields.into_iter().map(|f| f.field_name).collect();
    Ok((schema, fields_converted, plan.skipped))
}

/// Convert the `TTree` at `tree_path` inside `file` into a Format 1.0 `ROOT::RNTuple` written into
/// directory `dir` of `writer` under `ntuple_name` (defaults to the `TTree`'s name).
///
/// Streams in bounded batches of `options.batch_entries` entries directly into columnar [`FieldData`].
pub fn tree_to_rntuple<S: ByteSource, W: Write + Seek>(
    file: &RootFile<S>,
    tree_path: &str,
    writer: &mut FileWriter<W>,
    dir: &str,
    ntuple_name: Option<&str>,
    options: &ConvertOptions,
) -> Result<ConvertReport> {
    validate_options(options)?;
    let tree = file.tree_at(tree_path)?;
    Conversion::new(file, &tree, tree_path, ntuple_name, options)?.write(writer, dir)
}

/// Resolve a local filesystem path from either a plain path or a `file://` URL.
fn local_path(input: &Path) -> PathBuf {
    let from_url = input.to_str().and_then(strip_file_url);
    from_url.map_or_else(|| input.to_path_buf(), PathBuf::from)
}

fn tree_to_file<S: ByteSource>(
    file: &RootFile<S>,
    local_inputs: &[PathBuf],
    tree_path: &str,
    output: &Path,
    ntuple_name: Option<&str>,
    options: &ConvertOptions,
) -> Result<ConvertReport> {
    let tree = file.tree_at(tree_path)?;
    Conversion::new(file, &tree, tree_path, ntuple_name, options)?.write_file(output, local_inputs)
}

/// Open `input`, convert the `TTree` at `tree_path` into a Format 1.0 `ROOT::RNTuple`, and write
/// a standalone ROOT file to `output` (atomically replacing any existing file; refuses if `output`
/// matches `input`).
///
/// When the `remote` Cargo feature is enabled, `input` may be a local path or a remote URL
/// (`root://`, `davs://`, `https://`, `http://`).
pub fn tree_to_rntuple_file(
    input: impl AsRef<Path>,
    tree_path: &str,
    output: impl AsRef<Path>,
    ntuple_name: Option<&str>,
    options: &ConvertOptions,
) -> Result<ConvertReport> {
    validate_options(options)?;
    let input = input.as_ref();
    let output = output.as_ref();
    #[cfg(feature = "remote")]
    if let Some(url) = input.to_str().filter(|s| is_remote_url(s)) {
        let remote = RemoteOptions::default();
        return tree_to_rntuple_file_with_remote(
            url,
            tree_path,
            output,
            ntuple_name,
            options,
            &remote,
        );
    }
    let input = local_path(input);
    let file = RootFile::open(LocalFile::open(&input)?)?;
    tree_to_file(&file, &[input], tree_path, output, ntuple_name, options)
}

/// Open local path or remote URL `input` with `remote`, convert the `TTree` at `tree_path` into a
/// Format 1.0 `ROOT::RNTuple`, and write a standalone ROOT file to `output` (atomically replacing
/// any existing file; refuses if `output` matches a local `input`).
#[cfg(feature = "remote")]
pub fn tree_to_rntuple_file_with_remote(
    input: &str,
    tree_path: &str,
    output: impl AsRef<Path>,
    ntuple_name: Option<&str>,
    options: &ConvertOptions,
    remote: &RemoteOptions,
) -> Result<ConvertReport> {
    validate_options(options)?;
    let (output, local) = (output.as_ref(), local_path(Path::new(input)));
    if is_remote_url(input) {
        let file = RootFile::open(RemoteFile::open_with(input, remote.clone())?)?;
        return tree_to_file(&file, &[], tree_path, output, ntuple_name, options);
    }
    let file = RootFile::open(LocalFile::open(&local)?)?;
    tree_to_file(&file, &[local], tree_path, output, ntuple_name, options)
}

/// Convert a multi-file [`TreeChain`] into a single Format 1.0 `ROOT::RNTuple` written into
/// directory `dir` of `writer` under `ntuple_name` (defaults to the first file's `TTree` name).
///
/// Validates schema compatibility across all files in the chain before writing, then streams
/// file-by-file in bounded batches of `options.batch_entries` entries.
pub fn chain_to_rntuple<S: ByteSource, W: Write + Seek>(
    chain: &TreeChain<S>,
    writer: &mut FileWriter<W>,
    dir: &str,
    ntuple_name: Option<&str>,
    options: &ConvertOptions,
) -> Result<ConvertReport> {
    validate_options(options)?;
    Conversion::of_chain(chain, ntuple_name, options)?.write(writer, dir)
}

/// Open all `inputs` as a [`TreeChain`] at `tree_path`, convert them into a single Format 1.0
/// `ROOT::RNTuple`, and write a standalone ROOT file to `output` (atomically replacing any
/// existing file; refuses if `output` matches any local input).
///
/// When the `remote` Cargo feature is enabled, elements of `inputs` may be local paths or remote
/// URLs (`root://`, `davs://`, `https://`, `http://`), sharing one `remote::RemoteClient`.
pub fn chain_to_rntuple_file<P: AsRef<Path>>(
    inputs: &[P],
    tree_path: &str,
    output: impl AsRef<Path>,
    ntuple_name: Option<&str>,
    options: &ConvertOptions,
) -> Result<ConvertReport> {
    validate_options(options)?;
    let output = output.as_ref();
    #[cfg(feature = "remote")]
    if inputs
        .iter()
        .any(|input| input.as_ref().to_str().is_some_and(is_remote_url))
    {
        let inputs = inputs.iter().map(|input| input.as_ref().to_string_lossy());
        return chain_to_rntuple_file_with_remote(
            &inputs.collect::<Vec<_>>(),
            tree_path,
            output,
            ntuple_name,
            options,
            &RemoteOptions::default(),
        );
    }
    let inputs: Vec<PathBuf> = inputs
        .iter()
        .map(|input| local_path(input.as_ref()))
        .collect();
    let files = inputs
        .iter()
        .map(LocalFile::open)
        .collect::<Result<Vec<_>>>()?;
    let chain = TreeChain::open(files, tree_path)?;
    Conversion::of_chain(&chain, ntuple_name, options)?.write_file(output, &inputs)
}

/// Open local paths and/or remote URLs `inputs` as a [`TreeChain`] at `tree_path` using `remote`,
/// convert them into a single Format 1.0 `ROOT::RNTuple`, and write a standalone ROOT file to
/// `output` (atomically replacing any existing file; refuses if `output` matches any local input).
#[cfg(feature = "remote")]
pub fn chain_to_rntuple_file_with_remote<S: AsRef<str>>(
    inputs: &[S],
    tree_path: &str,
    output: impl AsRef<Path>,
    ntuple_name: Option<&str>,
    options: &ConvertOptions,
    remote: &RemoteOptions,
) -> Result<ConvertReport> {
    validate_options(options)?;
    let local = inputs
        .iter()
        .map(AsRef::as_ref)
        .filter(|input| !is_remote_url(input));
    let local: Vec<PathBuf> = local.map(|input| local_path(Path::new(input))).collect();
    let chain = TreeChain::open_any(inputs, tree_path, remote)?;
    Conversion::of_chain(&chain, ntuple_name, options)?.write_file(output.as_ref(), &local)
}
