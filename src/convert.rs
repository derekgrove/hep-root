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
use std::path::{Path, PathBuf};

use crate::bulk::{NestedValues, Values};
use crate::chain::TreeChain;
use crate::columns::{self, Kind, Shape, MAX_VECTOR_DEPTH};
use crate::error::{Error, Result};
use crate::file::RootFile;
use crate::rntuple::{FieldData, FieldSpec, RNTupleSchema, RNTupleWriteOptions, DEFAULT_PAGE_SIZE};
use crate::source::{ByteSource, LocalFile};
use crate::tree::{Branch, Tree};
use crate::write::{Compression, FileWriter, Options, WriteError};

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
// Internal conversion plan
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum BranchPlanKind {
    Scalar(Kind),
    FixedArray { kind: Kind, size: usize },
    JaggedOrVector(Kind),
    JaggedFixed { kind: Kind, len: usize },
    NestedVector { kind: Kind, depth: usize },
    String,
    StringVector,
}

impl BranchPlanKind {
    fn is_numeric_values(&self) -> bool {
        matches!(
            self,
            BranchPlanKind::Scalar(_)
                | BranchPlanKind::FixedArray { .. }
                | BranchPlanKind::JaggedOrVector(_)
                | BranchPlanKind::JaggedFixed { .. }
        )
    }
}

#[derive(Debug, Clone)]
struct PlannedField {
    source_path: String,
    field_name: String,
    plan_kind: BranchPlanKind,
    spec: FieldSpec,
}

#[derive(Debug, Clone)]
struct ConvertPlan {
    schema: RNTupleSchema,
    fields: Vec<PlannedField>,
    skipped: Vec<(String, String)>,
}

fn map_write_error(err: WriteError) -> Error {
    match err {
        WriteError::Io(io) => Error::Io(io),
        other => Error::Unsupported(other.to_string()),
    }
}

fn validate_options(options: &ConvertOptions) -> Result<()> {
    const MAX_PAGE_SIZE: usize = 1 << 28;
    if options.batch_entries == 0 {
        return Err(Error::Unsupported(
            "ConvertOptions::batch_entries must be at least 1".into(),
        ));
    }
    if options.page_size == 0 || options.page_size > MAX_PAGE_SIZE {
        return Err(Error::Unsupported(format!(
            "ConvertOptions::page_size {} is out of range (1..={MAX_PAGE_SIZE})",
            options.page_size
        )));
    }
    options.compression.setting().map_err(map_write_error)?;
    crate::write::checked_threshold(&options.write_options).map_err(map_write_error)?;
    Ok(())
}

fn kind_to_spec(kind: Kind) -> FieldSpec {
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

fn wrap_jagged(container: JaggedContainer, item: FieldSpec) -> FieldSpec {
    match container {
        JaggedContainer::StdVector => FieldSpec::vector(item),
        JaggedContainer::RVec => FieldSpec::rvec(item),
    }
}

/// Sanitize a `TTree` branch path into a valid Format 1.0 `ROOT::RNTuple` field name.
///
/// ROOT forbids `.`, `/`, `\`, NUL, and whitespace characters in RNTuple field names; those characters
/// are replaced with `_`. Duplicate collisions are caught separately by the planner.
fn sanitize_field_name(raw: &str) -> Result<String> {
    if raw.is_empty() {
        return Err(Error::Unsupported(
            "cannot convert branch with an empty name".into(),
        ));
    }
    let sanitized: String = raw
        .chars()
        .map(|c| match c {
            '.' | '/' | '\\' | '\0' => '_',
            c if c.is_whitespace() => '_',
            c => c,
        })
        .collect();
    if sanitized.is_empty() {
        return Err(Error::Unsupported(format!(
            "branch {raw:?} produced an empty RNTuple field name"
        )));
    }
    Ok(sanitized)
}

enum Classified {
    Supported(BranchPlanKind, FieldSpec),
    Unsupported(String),
}

fn classify_branch<S: ByteSource>(
    file: &RootFile<S>,
    branch: &Branch,
    shape: &Shape,
    options: &ConvertOptions,
) -> Result<Classified> {
    let check_float_pack = |branch: &Branch| -> Result<Option<String>> {
        match columns::resolve_float_pack(file, branch) {
            Ok(_) => Ok(None),
            Err(Error::Unsupported(why)) => Ok(Some(why)),
            Err(other) => Err(other),
        }
    };

    match shape {
        Shape::Scalar => {
            let kind = match Kind::of(branch) {
                Ok(k) => k,
                Err(Error::Unsupported(why)) => return Ok(Classified::Unsupported(why)),
                Err(e) => return Err(e),
            };
            if let Some(why) = check_float_pack(branch)? {
                return Ok(Classified::Unsupported(why));
            }
            Ok(Classified::Supported(
                BranchPlanKind::Scalar(kind),
                kind_to_spec(kind),
            ))
        }
        Shape::Fixed(size) => {
            if *size == 0 {
                return Ok(Classified::Unsupported(format!(
                    "branch {}: fixed-size array has length 0",
                    branch.name
                )));
            }
            let kind = match Kind::of(branch) {
                Ok(k) => k,
                Err(Error::Unsupported(why)) => return Ok(Classified::Unsupported(why)),
                Err(e) => return Err(e),
            };
            if let Some(why) = check_float_pack(branch)? {
                return Ok(Classified::Unsupported(why));
            }
            Ok(Classified::Supported(
                BranchPlanKind::FixedArray { kind, size: *size },
                FieldSpec::array(*size, kind_to_spec(kind)),
            ))
        }
        Shape::Jagged { .. } | Shape::Vector(_) => {
            let kind = match Kind::of(branch) {
                Ok(k) => k,
                Err(Error::Unsupported(why)) => return Ok(Classified::Unsupported(why)),
                Err(e) => return Err(e),
            };
            if let Some(why) = check_float_pack(branch)? {
                return Ok(Classified::Unsupported(why));
            }
            Ok(Classified::Supported(
                BranchPlanKind::JaggedOrVector(kind),
                wrap_jagged(options.jagged_container, kind_to_spec(kind)),
            ))
        }
        Shape::JaggedFixed { len, .. } => {
            if *len == 0 {
                return Ok(Classified::Unsupported(format!(
                    "branch {}: jagged fixed-size array has inner length 0",
                    branch.name
                )));
            }
            let kind = match Kind::of(branch) {
                Ok(k) => k,
                Err(Error::Unsupported(why)) => return Ok(Classified::Unsupported(why)),
                Err(e) => return Err(e),
            };
            if let Some(why) = check_float_pack(branch)? {
                return Ok(Classified::Unsupported(why));
            }
            Ok(Classified::Supported(
                BranchPlanKind::JaggedFixed { kind, len: *len },
                wrap_jagged(
                    options.jagged_container,
                    FieldSpec::array(*len, kind_to_spec(kind)),
                ),
            ))
        }
        Shape::NestedVector { kind, depth } => {
            if !(2..=MAX_VECTOR_DEPTH).contains(depth) {
                return Ok(Classified::Unsupported(format!(
                    "branch {}: nested vector depth {depth} outside 2..={MAX_VECTOR_DEPTH}",
                    branch.name
                )));
            }
            let mut spec = kind_to_spec(*kind);
            for _ in 0..*depth {
                spec = FieldSpec::vector(spec);
            }
            Ok(Classified::Supported(
                BranchPlanKind::NestedVector {
                    kind: *kind,
                    depth: *depth,
                },
                spec,
            ))
        }
        Shape::String => Ok(Classified::Supported(
            BranchPlanKind::String,
            FieldSpec::String,
        )),
        Shape::VectorString => Ok(Classified::Supported(
            BranchPlanKind::StringVector,
            FieldSpec::vector(FieldSpec::String),
        )),
        Shape::Object { class } => Ok(Classified::Unsupported(format!(
            "unsplit object branch of class {class} is not supported"
        ))),
        Shape::VectorObject { class } => Ok(Classified::Unsupported(format!(
            "unsplit std::vector<{class}> object branch is not supported"
        ))),
        Shape::Unreadable { reason } => Ok(Classified::Unsupported(reason.clone())),
    }
}

/// Whether a parent branch (`!branch.branches.is_empty()`) carries its own readable column data
/// (e.g., the `Int_t` element count of a split `TClonesArray` or STL collection) as opposed to
/// existing purely as a structural container for its child branches.
fn parent_has_own_data(tree: &Tree, branch: &Branch) -> bool {
    if tree.entries <= 0 {
        return true;
    }
    branch.entries >= tree.entries
        && (branch.write_basket > 0 || !branch.embedded_baskets.is_empty())
}

fn build_plan<S: ByteSource>(
    file: &RootFile<S>,
    tree: &Tree,
    options: &ConvertOptions,
) -> Result<ConvertPlan> {
    if tree.entries < 0 {
        return Err(Error::format(
            0,
            format!("tree {}: negative entry count {}", tree.name, tree.entries),
        ));
    }

    let walk = tree.walk();
    let inv = columns::inventory(tree);
    debug_assert_eq!(walk.len(), inv.len());

    let description = options
        .description
        .clone()
        .unwrap_or_else(|| tree.title.clone());
    let mut schema = RNTupleSchema::new().with_description(description);
    let mut fields = Vec::new();
    let mut skipped = Vec::new();
    let mut seen_names: HashMap<String, String> = HashMap::new();

    let mut record_supported = |source_path: String,
                                plan_kind: BranchPlanKind,
                                spec: FieldSpec|
     -> Result<()> {
        let field_name = sanitize_field_name(&source_path)?;
        if let Some(prev_path) = seen_names.get(&field_name) {
            return Err(Error::Unsupported(format!(
                "RNTuple field name collision: branches {prev_path:?} and {source_path:?} both map to field name {field_name:?}"
            )));
        }
        seen_names.insert(field_name.clone(), source_path.clone());
        schema.add_field(field_name.clone(), spec.clone());
        fields.push(PlannedField {
            source_path,
            field_name,
            plan_kind,
            spec,
        });
        Ok(())
    };

    let mut handle_unsupported = |source_path: String, reason: String| -> Result<()> {
        match options.unsupported_policy {
            UnsupportedBranchPolicy::Error => Err(Error::Unsupported(format!(
                "branch {source_path}: {reason}"
            ))),
            UnsupportedBranchPolicy::Skip => {
                skipped.push((source_path, reason));
                Ok(())
            }
        }
    };

    if let Some(requested) = &options.branches {
        for req in requested {
            let Some(branch) = tree.branch(req) else {
                return Err(Error::BranchNotFound(req.clone()));
            };
            let idx = walk
                .iter()
                .position(|(_, b)| std::ptr::eq(*b, branch))
                .ok_or_else(|| Error::BranchNotFound(req.clone()))?;
            let shape = &inv[idx].shape;
            match classify_branch(file, branch, shape, options)? {
                Classified::Supported(plan_kind, spec) => {
                    if !branch.branches.is_empty() && !parent_has_own_data(tree, branch) {
                        handle_unsupported(
                            req.clone(),
                            format!(
                                "container branch has {} sub-branches and no readable data of its own; select its leaf sub-branches",
                                branch.branches.len()
                            ),
                        )?;
                    } else {
                        record_supported(req.clone(), plan_kind, spec)?;
                    }
                }
                Classified::Unsupported(reason) => {
                    let msg = if !branch.branches.is_empty() {
                        format!(
                            "split container branch ({reason}) has {} sub-branches; select its leaf sub-branches",
                            branch.branches.len()
                        )
                    } else {
                        reason
                    };
                    handle_unsupported(req.clone(), msg)?;
                }
            }
        }
    } else if let Some(aliases) = &tree.aliases {
        for alias in aliases.keys() {
            let Some(branch) = tree.branch(alias) else {
                return Err(Error::BranchNotFound(alias.clone()));
            };
            let idx = walk
                .iter()
                .position(|(_, b)| std::ptr::eq(*b, branch))
                .ok_or_else(|| Error::BranchNotFound(alias.clone()))?;
            let shape = &inv[idx].shape;
            match classify_branch(file, branch, shape, options)? {
                Classified::Supported(plan_kind, spec) => {
                    if !branch.branches.is_empty() && !parent_has_own_data(tree, branch) {
                        continue;
                    }
                    record_supported(alias.clone(), plan_kind, spec)?;
                }
                Classified::Unsupported(reason) => {
                    if !branch.branches.is_empty() {
                        continue;
                    }
                    handle_unsupported(alias.clone(), reason)?;
                }
            }
        }
    } else {
        for ((_, branch), info) in walk.iter().zip(&inv) {
            match classify_branch(file, branch, &info.shape, options)? {
                Classified::Supported(plan_kind, spec) => {
                    if !branch.branches.is_empty() && !parent_has_own_data(tree, branch) {
                        // Structural container branch with no own baskets: traverse children.
                        continue;
                    }
                    record_supported(info.path.clone(), plan_kind, spec)?;
                }
                Classified::Unsupported(reason) => {
                    if !branch.branches.is_empty() {
                        // Container/parent branch holding sub-branches: traverse to its leaves without failing.
                        continue;
                    }
                    handle_unsupported(info.path.clone(), reason)?;
                }
            }
        }
    }

    Ok(ConvertPlan {
        schema,
        fields,
        skipped,
    })
}

// ---------------------------------------------------------------------------
// Direct columnar batch reading into FieldData (zero per-row EntryValue boxing)
// ---------------------------------------------------------------------------

fn values_to_field_data(
    values: Values,
    source_path: &str,
    plan_kind: &BranchPlanKind,
    expected_entries: usize,
) -> Result<FieldData> {
    match plan_kind {
        BranchPlanKind::Scalar(kind) => {
            if values.kind != *kind {
                return Err(Error::Unsupported(format!(
                    "branch {source_path}: expected {:?}, found {:?}",
                    kind, values.kind
                )));
            }
            if let Some(counts) = values.counts {
                if counts.len() != expected_entries || counts.iter().any(|&c| c != 1) {
                    return Err(Error::format(
                        0,
                        format!(
                            "branch {source_path}: scalar branch returned non-unit entry counts"
                        ),
                    ));
                }
            }
            let expected_bytes = expected_entries.checked_mul(kind.size()).ok_or_else(|| {
                Error::format(0, format!("branch {source_path}: batch byte size overflow"))
            })?;
            if values.bytes.len() != expected_bytes {
                return Err(Error::format(
                    0,
                    format!(
                        "branch {source_path}: expected {expected_bytes} bytes for {expected_entries} scalar entries, got {}",
                        values.bytes.len()
                    ),
                ));
            }
            Ok(FieldData::Values(Values {
                kind: values.kind,
                bytes: values.bytes,
                counts: None,
            }))
        }
        BranchPlanKind::FixedArray { kind, size } => {
            if values.kind != *kind {
                return Err(Error::Unsupported(format!(
                    "branch {source_path}: expected {:?}, found {:?}",
                    kind, values.kind
                )));
            }
            if let Some(counts) = values.counts {
                if counts.len() != expected_entries || counts.iter().any(|&c| c != *size) {
                    return Err(Error::format(
                        0,
                        format!("branch {source_path}: fixed-array branch returned entry count != {size}"),
                    ));
                }
            } else {
                return Err(Error::format(
                    0,
                    format!("branch {source_path}: fixed-array branch missing per-entry counts"),
                ));
            }
            let expected_bytes = expected_entries
                .checked_mul(*size)
                .and_then(|n| n.checked_mul(kind.size()))
                .ok_or_else(|| {
                    Error::format(
                        0,
                        format!("branch {source_path}: fixed-array byte size overflow"),
                    )
                })?;
            if values.bytes.len() != expected_bytes {
                return Err(Error::format(
                    0,
                    format!(
                        "branch {source_path}: expected {expected_bytes} bytes for {expected_entries} x {size} array entries, got {}",
                        values.bytes.len()
                    ),
                ));
            }
            Ok(FieldData::Array {
                size: *size,
                items: Box::new(FieldData::Values(Values {
                    kind: values.kind,
                    bytes: values.bytes,
                    counts: None,
                })),
            })
        }
        BranchPlanKind::JaggedOrVector(kind) => {
            if values.kind != *kind {
                return Err(Error::Unsupported(format!(
                    "branch {source_path}: expected {:?}, found {:?}",
                    kind, values.kind
                )));
            }
            let Some(counts) = values.counts else {
                return Err(Error::format(
                    0,
                    format!("branch {source_path}: jagged/vector branch missing per-entry counts"),
                ));
            };
            if counts.len() != expected_entries {
                return Err(Error::format(
                    0,
                    format!(
                        "branch {source_path}: expected {expected_entries} entry counts, got {}",
                        counts.len()
                    ),
                ));
            }
            let mut offsets = Vec::with_capacity(expected_entries.saturating_add(1));
            let mut acc = 0u64;
            offsets.push(0);
            for c in counts {
                let c_u64 = u64::try_from(c).map_err(|_| {
                    Error::format(0, format!("branch {source_path}: count overflows u64"))
                })?;
                acc = acc.checked_add(c_u64).ok_or_else(|| {
                    Error::format(0, format!("branch {source_path}: jagged offset overflow"))
                })?;
                offsets.push(acc);
            }
            let expected_bytes = acc.checked_mul(kind.size() as u64).ok_or_else(|| {
                Error::format(
                    0,
                    format!("branch {source_path}: jagged byte length overflow"),
                )
            })?;
            if values.bytes.len() as u64 != expected_bytes {
                return Err(Error::format(
                    0,
                    format!(
                        "branch {source_path}: counts sum to {acc} items ({expected_bytes} bytes), buffer holds {} bytes",
                        values.bytes.len()
                    ),
                ));
            }
            Ok(FieldData::Collection {
                offsets,
                items: Box::new(FieldData::Values(Values {
                    kind: values.kind,
                    bytes: values.bytes,
                    counts: None,
                })),
            })
        }
        BranchPlanKind::JaggedFixed { kind, len } => {
            if values.kind != *kind {
                return Err(Error::Unsupported(format!(
                    "branch {source_path}: expected {:?}, found {:?}",
                    kind, values.kind
                )));
            }
            let Some(counts) = values.counts else {
                return Err(Error::format(
                    0,
                    format!(
                        "branch {source_path}: jagged fixed-array branch missing per-entry counts"
                    ),
                ));
            };
            if counts.len() != expected_entries {
                return Err(Error::format(
                    0,
                    format!(
                        "branch {source_path}: expected {expected_entries} entry counts, got {}",
                        counts.len()
                    ),
                ));
            }
            let mut offsets = Vec::with_capacity(expected_entries.saturating_add(1));
            let mut acc_items = 0u64;
            offsets.push(0);
            for c in counts {
                if !c.is_multiple_of(*len) {
                    return Err(Error::format(
                        0,
                        format!(
                            "branch {source_path}: jagged fixed-array entry has {c} scalars, not divisible by {len}"
                        ),
                    ));
                }
                let items = u64::try_from(c / *len).map_err(|_| {
                    Error::format(0, format!("branch {source_path}: item count overflows u64"))
                })?;
                acc_items = acc_items.checked_add(items).ok_or_else(|| {
                    Error::format(
                        0,
                        format!("branch {source_path}: jagged fixed-array offset overflow"),
                    )
                })?;
                offsets.push(acc_items);
            }
            let expected_bytes = acc_items
                .checked_mul(*len as u64)
                .and_then(|n| n.checked_mul(kind.size() as u64))
                .ok_or_else(|| {
                    Error::format(
                        0,
                        format!("branch {source_path}: jagged fixed-array byte size overflow"),
                    )
                })?;
            if values.bytes.len() as u64 != expected_bytes {
                return Err(Error::format(
                    0,
                    format!(
                        "branch {source_path}: jagged fixed-array expects {expected_bytes} bytes, buffer holds {} bytes",
                        values.bytes.len()
                    ),
                ));
            }
            Ok(FieldData::Collection {
                offsets,
                items: Box::new(FieldData::Array {
                    size: *len,
                    items: Box::new(FieldData::Values(Values {
                        kind: values.kind,
                        bytes: values.bytes,
                        counts: None,
                    })),
                }),
            })
        }
        _ => unreachable!("values_to_field_data called on non-numeric branch kind"),
    }
}

fn read_other_branch_batch<S: ByteSource>(
    file: &RootFile<S>,
    branch: &Branch,
    source_path: &str,
    plan_kind: &BranchPlanKind,
    first: i64,
    last: i64,
) -> Result<FieldData> {
    let expected_entries = usize::try_from(last - first).map_err(|_| {
        Error::format(
            0,
            format!("branch {source_path}: invalid batch range {first}..{last}"),
        )
    })?;
    match plan_kind {
        BranchPlanKind::NestedVector { kind, depth } => {
            let nv = file.read_nested_range(branch, first, last)?;
            if nv.kind != *kind {
                return Err(Error::Unsupported(format!(
                    "branch {source_path}: expected nested {:?}, found {:?}",
                    kind, nv.kind
                )));
            }
            nested_values_to_field_data(nv, *depth, expected_entries, source_path)
        }
        BranchPlanKind::String => {
            let mut offsets = Vec::with_capacity(expected_entries.min(65_536).saturating_add(1));
            let mut bytes = Vec::new();
            offsets.push(0u64);
            crate::bulk::for_each_entry_in_range(file, branch, first, last, |raw, _| {
                let s = crate::strings::value(branch, raw)?;
                bytes.extend_from_slice(s.as_bytes());
                let next = u64::try_from(bytes.len()).map_err(|_| {
                    Error::format(
                        0,
                        format!("branch {source_path}: string byte offset overflow"),
                    )
                })?;
                offsets.push(next);
                Ok(())
            })?;
            Ok(FieldData::Strings { offsets, bytes })
        }
        BranchPlanKind::StringVector => {
            let mut vec_offsets =
                Vec::with_capacity(expected_entries.min(65_536).saturating_add(1));
            let mut str_offsets = Vec::new();
            let mut bytes = Vec::new();
            vec_offsets.push(0u64);
            str_offsets.push(0u64);
            let mut total_strings = 0u64;
            crate::bulk::for_each_entry_in_range(file, branch, first, last, |raw, _| {
                let strs = crate::strings::vector_values(branch, raw)?;
                let count = u64::try_from(strs.len()).map_err(|_| {
                    Error::format(
                        0,
                        format!("branch {source_path}: string vector length overflow"),
                    )
                })?;
                total_strings = total_strings.checked_add(count).ok_or_else(|| {
                    Error::format(
                        0,
                        format!("branch {source_path}: string vector offset overflow"),
                    )
                })?;
                vec_offsets.push(total_strings);
                for s in strs {
                    bytes.extend_from_slice(s.as_bytes());
                    let next = u64::try_from(bytes.len()).map_err(|_| {
                        Error::format(
                            0,
                            format!("branch {source_path}: string byte offset overflow"),
                        )
                    })?;
                    str_offsets.push(next);
                }
                Ok(())
            })?;
            Ok(FieldData::Collection {
                offsets: vec_offsets,
                items: Box::new(FieldData::Strings {
                    offsets: str_offsets,
                    bytes,
                }),
            })
        }
        _ => unreachable!("read_other_branch_batch called on numeric branch kind"),
    }
}

fn nested_values_to_field_data(
    nv: NestedValues,
    expected_depth: usize,
    expected_entries: usize,
    source_path: &str,
) -> Result<FieldData> {
    if nv.offsets.len() != expected_depth {
        return Err(Error::format(
            0,
            format!(
                "branch {source_path}: expected nested vector depth {expected_depth}, got {}",
                nv.offsets.len()
            ),
        ));
    }
    if nv.entries() != expected_entries {
        return Err(Error::format(
            0,
            format!(
                "branch {source_path}: expected {expected_entries} nested vector entries, got {}",
                nv.entries()
            ),
        ));
    }
    let width = nv.kind.size();
    if !nv.bytes.len().is_multiple_of(width) {
        return Err(Error::format(
            0,
            format!(
                "branch {source_path}: nested vector byte length {} is not a multiple of {width}",
                nv.bytes.len()
            ),
        ));
    }
    let leaf_count = nv.bytes.len() / width;
    let mut data = FieldData::Values(Values {
        kind: nv.kind,
        bytes: nv.bytes,
        counts: None,
    });
    for level in (0..expected_depth).rev() {
        let raw_offsets = &nv.offsets[level];
        if raw_offsets.is_empty() {
            return Err(Error::format(
                0,
                format!("branch {source_path}: nested vector level {level} has empty offsets"),
            ));
        }
        let mut offsets = Vec::with_capacity(raw_offsets.len());
        let mut prev = 0u64;
        for (i, &o) in raw_offsets.iter().enumerate() {
            let o_u64 = u64::try_from(o).map_err(|_| {
                Error::format(
                    0,
                    format!("branch {source_path}: nested vector offset overflow"),
                )
            })?;
            if i == 0 && o_u64 != 0 {
                return Err(Error::format(
                    0,
                    format!("branch {source_path}: nested vector level {level} offsets start at {o_u64}, expected 0"),
                ));
            }
            if o_u64 < prev {
                return Err(Error::format(
                    0,
                    format!("branch {source_path}: nested vector level {level} offsets decrease ({prev} -> {o_u64})"),
                ));
            }
            prev = o_u64;
            offsets.push(o_u64);
        }
        let expected_end = if level + 1 == expected_depth {
            leaf_count as u64
        } else {
            data.len() as u64
        };
        if prev != expected_end {
            return Err(Error::format(
                0,
                format!(
                    "branch {source_path}: nested vector level {level} final offset {prev} disagrees with child count {expected_end}"
                ),
            ));
        }
        data = FieldData::Collection {
            offsets,
            items: Box::new(data),
        };
    }
    Ok(data)
}

fn make_rntuple_options(options: &ConvertOptions) -> RNTupleWriteOptions {
    RNTupleWriteOptions::default()
        .with_compression(options.compression)
        .with_page_size(options.page_size)
        .with_cluster_entries(options.cluster_entries)
        .with_checksums(options.checksums)
}

fn resolve_ntuple_name<'a>(
    tree: &'a Tree,
    tree_path: &'a str,
    ntuple_name: Option<&'a str>,
) -> &'a str {
    if let Some(name) = ntuple_name {
        return name;
    }
    if !tree.name.is_empty() && !tree.name.contains('/') {
        return &tree.name;
    }
    tree_path.rsplit('/').next().unwrap_or(tree_path)
}

fn clusters_written(total_entries: u64, cluster_entries: u64) -> Result<usize> {
    if total_entries == 0 {
        return Ok(0);
    }
    if cluster_entries == 0 {
        return Ok(1);
    }
    usize::try_from(total_entries.div_ceil(cluster_entries))
        .map_err(|_| Error::Unsupported("RNTuple cluster count overflows usize".into()))
}

fn stream_tree_into<S: ByteSource, W: Write + Seek>(
    file: &RootFile<S>,
    tree: &Tree,
    fields: &[PlannedField],
    batch_entries: usize,
    stream: &mut crate::write::RNTupleStream<'_, W>,
) -> Result<()> {
    let total = tree.entries;
    if total <= 0 {
        return Ok(());
    }
    let resolved: Vec<(&Branch, &PlannedField)> = fields
        .iter()
        .map(|pf| {
            let b = tree
                .branch(&pf.source_path)
                .ok_or_else(|| Error::BranchNotFound(pf.source_path.clone()))?;
            Ok((b, pf))
        })
        .collect::<Result<Vec<_>>>()?;

    if resolved.is_empty() {
        let total_u64 = u64::try_from(total).map_err(|_| {
            Error::format(
                0,
                format!("tree {}: negative entry count {total}", tree.name),
            )
        })?;
        stream.fill_empty(total_u64).map_err(map_write_error)?;
        return Ok(());
    }

    let mut numeric_indices: Vec<usize> = Vec::new();
    let mut numeric_branches: Vec<&Branch> = Vec::new();
    let mut other_indices: Vec<usize> = Vec::new();
    for (idx, &(branch, pf)) in resolved.iter().enumerate() {
        if pf.plan_kind.is_numeric_values() {
            numeric_indices.push(idx);
            numeric_branches.push(branch);
        } else {
            other_indices.push(idx);
        }
    }

    let min_entries = i64::try_from(batch_entries).unwrap_or(i64::MAX).max(1);
    let mut batches = file.iter_branches(tree, &numeric_branches, min_entries)?;
    while let Some(res) = batches.next_with_range() {
        let (range, numeric_vals) = res?;
        let (first, last) = (range.start, range.end);
        let expected_entries = usize::try_from(last - first).map_err(|_| {
            Error::format(
                0,
                format!("tree {}: invalid batch range {first}..{last}", tree.name),
            )
        })?;
        let mut col_slots: Vec<Option<FieldData>> = vec![None; resolved.len()];
        for (&idx, values) in numeric_indices.iter().zip(numeric_vals) {
            let (_, pf) = resolved[idx];
            col_slots[idx] = Some(values_to_field_data(
                values,
                &pf.source_path,
                &pf.plan_kind,
                expected_entries,
            )?);
        }
        for &idx in &other_indices {
            let (branch, pf) = resolved[idx];
            col_slots[idx] = Some(read_other_branch_batch(
                file,
                branch,
                &pf.source_path,
                &pf.plan_kind,
                first,
                last,
            )?);
        }
        let batch_cols: Vec<FieldData> = col_slots
            .into_iter()
            .map(|c| c.expect("every field populated"))
            .collect();
        stream.fill_batch(&batch_cols).map_err(map_write_error)?;
    }
    Ok(())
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
    let plan = build_plan(file, tree, options)?;
    let fields_converted = plan.fields.into_iter().map(|f| f.field_name).collect();
    Ok((plan.schema, fields_converted, plan.skipped))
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
    let plan = build_plan(file, &tree, options)?;
    let name = resolve_ntuple_name(&tree, tree_path, ntuple_name);
    let rntuple_opts = make_rntuple_options(options);

    let mut stream = writer
        .create_rntuple(dir, name, plan.schema, rntuple_opts)
        .map_err(map_write_error)?;
    stream_tree_into(
        file,
        &tree,
        &plan.fields,
        options.batch_entries,
        &mut stream,
    )?;
    let entries = stream.entries();
    stream.finish().map_err(map_write_error)?;

    let clusters = clusters_written(entries, options.cluster_entries)?;
    let fields_converted = plan.fields.into_iter().map(|f| f.field_name).collect();
    Ok(ConvertReport {
        entries,
        fields_converted,
        branches_skipped: plan.skipped,
        clusters,
    })
}

fn normalize_local_path(p: &Path) -> PathBuf {
    if let Some(stripped) = p.to_str().and_then(crate::source::strip_file_url) {
        PathBuf::from(stripped)
    } else {
        p.to_path_buf()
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

fn tree_to_rntuple_source<S: ByteSource>(
    file: RootFile<S>,
    local_inputs: &[&Path],
    tree_path: &str,
    output: impl AsRef<Path>,
    ntuple_name: Option<&str>,
    options: &ConvertOptions,
) -> Result<ConvertReport> {
    let out_path = output.as_ref();
    let file_name = out_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    // Validate tree and schema before creating any temporary output file.
    let tree = file.tree_at(tree_path)?;
    let plan = build_plan(&file, &tree, options)?;
    let name = resolve_ntuple_name(&tree, tree_path, ntuple_name).to_string();
    let rntuple_opts = make_rntuple_options(options);

    crate::write::write_replacing(
        out_path,
        local_inputs,
        |p| Error::Unsupported(format!("output path {} matches an input file", p.display())),
        move |f| {
            let mut writer = FileWriter::new(BufWriter::new(f), &file_name, &options.write_options)
                .map_err(map_write_error)?;
            let mut stream = writer
                .create_rntuple("", &name, plan.schema, rntuple_opts)
                .map_err(map_write_error)?;
            stream_tree_into(
                &file,
                &tree,
                &plan.fields,
                options.batch_entries,
                &mut stream,
            )?;
            let entries = stream.entries();
            stream.finish().map_err(map_write_error)?;
            let mut bw = writer.finish().map_err(map_write_error)?;
            bw.flush().map_err(|e| {
                std::io::Error::new(e.kind(), format!("{}: {e}", out_path.display()))
            })?;
            drop(bw);
            drop(file);

            let clusters = clusters_written(entries, options.cluster_entries)?;
            let fields_converted = plan.fields.into_iter().map(|f| f.field_name).collect();
            Ok(ConvertReport {
                entries,
                fields_converted,
                branches_skipped: plan.skipped,
                clusters,
            })
        },
    )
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
    let input_path = input.as_ref();
    #[cfg(feature = "remote")]
    {
        if let Some(s) = input_path
            .to_str()
            .filter(|s| crate::source::is_remote_url(s))
        {
            return tree_to_rntuple_file_with_remote(
                s,
                tree_path,
                output,
                ntuple_name,
                options,
                &crate::remote::RemoteOptions::default(),
            );
        }
    }
    let local_path = normalize_local_path(input_path);
    let file = RootFile::open(LocalFile::open(&local_path)?)?;
    tree_to_rntuple_source(
        file,
        &[local_path.as_path()],
        tree_path,
        output,
        ntuple_name,
        options,
    )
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
    remote: &crate::remote::RemoteOptions,
) -> Result<ConvertReport> {
    validate_options(options)?;
    let local = local_input_path(input);
    let local_refs: Vec<&Path> = local.iter().map(PathBuf::as_path).collect();
    let source = if crate::source::is_remote_url(input) {
        crate::remote::AnySource::Remote(crate::remote::RemoteFile::open_with(
            input,
            remote.clone(),
        )?)
    } else {
        crate::remote::AnySource::open(input)?
    };
    let file = RootFile::open(source)?;
    tree_to_rntuple_source(file, &local_refs, tree_path, output, ntuple_name, options)
}

/// Validate that every file in `chain` has a compatible schema with file 0 and return per-file aligned field plans.
fn build_chain_plans<S: ByteSource>(
    chain: &TreeChain<S>,
    options: &ConvertOptions,
) -> Result<(ConvertPlan, Vec<Vec<PlannedField>>)> {
    let files = chain.files();
    if files.is_empty() {
        return Err(Error::Unsupported(
            "cannot convert an empty TreeChain with no input files".into(),
        ));
    }
    let tree0 = chain.tree(0)?;
    let mut plan = build_plan(&files[0], tree0, options)?;
    let mut per_file_fields = Vec::with_capacity(files.len());
    per_file_fields.push(plan.fields.clone());
    let mut seen_skipped: HashSet<String> = plan.skipped.iter().map(|(p, _)| p.clone()).collect();

    for (idx, file) in files.iter().enumerate().skip(1) {
        let tree_k = chain.tree(idx)?;
        let plan_k = build_plan(file, tree_k, options)?;
        if plan_k.fields.len() != plan.fields.len() {
            return Err(Error::Unsupported(format!(
                "TreeChain file {idx} ({}) has {} convertible fields, expected {} (matching file 0)",
                file.source().describe(),
                plan_k.fields.len(),
                plan.fields.len()
            )));
        }
        let mut by_name: HashMap<&str, &PlannedField> = HashMap::with_capacity(plan_k.fields.len());
        for pf in &plan_k.fields {
            by_name.insert(pf.field_name.as_str(), pf);
        }
        let mut aligned = Vec::with_capacity(plan.fields.len());
        for expected in &plan.fields {
            let Some(&actual) = by_name.get(expected.field_name.as_str()) else {
                return Err(Error::Unsupported(format!(
                    "TreeChain file {idx} ({}): missing field {:?} (source branch {:?})",
                    file.source().describe(),
                    expected.field_name,
                    expected.source_path
                )));
            };
            if actual.plan_kind != expected.plan_kind || actual.spec != expected.spec {
                return Err(Error::Unsupported(format!(
                    "TreeChain file {idx} ({}): field {:?} schema mismatch ({:?} vs {:?})",
                    file.source().describe(),
                    expected.field_name,
                    actual.spec,
                    expected.spec
                )));
            }
            aligned.push(actual.clone());
        }
        per_file_fields.push(aligned);
        for (p, r) in plan_k.skipped {
            if seen_skipped.insert(p.clone()) {
                plan.skipped.push((p, r));
            }
        }
    }

    Ok((plan, per_file_fields))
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
    let (plan, per_file_fields) = build_chain_plans(chain, options)?;
    let tree0 = chain.tree(0)?;
    let name = resolve_ntuple_name(tree0, chain.tree_path(), ntuple_name);
    let rntuple_opts = make_rntuple_options(options);

    let mut stream = writer
        .create_rntuple(dir, name, plan.schema, rntuple_opts)
        .map_err(map_write_error)?;
    for (idx, file) in chain.files().iter().enumerate() {
        let tree = chain.tree(idx)?;
        stream_tree_into(
            file,
            tree,
            &per_file_fields[idx],
            options.batch_entries,
            &mut stream,
        )?;
    }
    let entries = stream.entries();
    stream.finish().map_err(map_write_error)?;

    let clusters = clusters_written(entries, options.cluster_entries)?;
    let fields_converted = plan.fields.into_iter().map(|f| f.field_name).collect();
    Ok(ConvertReport {
        entries,
        fields_converted,
        branches_skipped: plan.skipped,
        clusters,
    })
}

fn chain_to_rntuple_source<S: ByteSource>(
    chain: TreeChain<S>,
    local_inputs: &[&Path],
    tree_path: &str,
    output: impl AsRef<Path>,
    ntuple_name: Option<&str>,
    options: &ConvertOptions,
) -> Result<ConvertReport> {
    let out_path = output.as_ref();
    let file_name = out_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    // Validate schemas across all files before creating any temporary output file.
    let (plan, per_file_fields) = build_chain_plans(&chain, options)?;
    let tree0 = chain.tree(0)?;
    let name = resolve_ntuple_name(tree0, tree_path, ntuple_name).to_string();
    let rntuple_opts = make_rntuple_options(options);

    crate::write::write_replacing(
        out_path,
        local_inputs,
        |p| Error::Unsupported(format!("output path {} matches an input file", p.display())),
        move |f| {
            let mut writer = FileWriter::new(BufWriter::new(f), &file_name, &options.write_options)
                .map_err(map_write_error)?;
            let mut stream = writer
                .create_rntuple("", &name, plan.schema, rntuple_opts)
                .map_err(map_write_error)?;
            for (idx, file) in chain.files().iter().enumerate() {
                let tree = chain.tree(idx)?;
                stream_tree_into(
                    file,
                    tree,
                    &per_file_fields[idx],
                    options.batch_entries,
                    &mut stream,
                )?;
            }
            let entries = stream.entries();
            stream.finish().map_err(map_write_error)?;
            let mut bw = writer.finish().map_err(map_write_error)?;
            bw.flush().map_err(|e| {
                std::io::Error::new(e.kind(), format!("{}: {e}", out_path.display()))
            })?;
            drop(bw);
            drop(chain);

            let clusters = clusters_written(entries, options.cluster_entries)?;
            let fields_converted = plan.fields.into_iter().map(|f| f.field_name).collect();
            Ok(ConvertReport {
                entries,
                fields_converted,
                branches_skipped: plan.skipped,
                clusters,
            })
        },
    )
}

/// Open all `inputs` as a [`TreeChain`] at `tree_path`, convert them into a single Format 1.0
/// `ROOT::RNTuple`, and write a standalone ROOT file to `output` (atomically replacing any
/// existing file; refuses if `output` matches any local input).
///
/// When the `remote` Cargo feature is enabled, elements of `inputs` may be local paths or remote
/// URLs (`root://`, `davs://`, `https://`, `http://`), sharing one [`crate::remote::RemoteClient`].
pub fn chain_to_rntuple_file<P: AsRef<Path>>(
    inputs: &[P],
    tree_path: &str,
    output: impl AsRef<Path>,
    ntuple_name: Option<&str>,
    options: &ConvertOptions,
) -> Result<ConvertReport> {
    validate_options(options)?;
    if inputs.is_empty() {
        return Err(Error::Unsupported(
            "cannot convert an empty list of input files".into(),
        ));
    }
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
            return chain_to_rntuple_file_with_remote(
                &locs,
                tree_path,
                output,
                ntuple_name,
                options,
                &crate::remote::RemoteOptions::default(),
            );
        }
    }
    let local_paths: Vec<PathBuf> = inputs
        .iter()
        .map(|p| normalize_local_path(p.as_ref()))
        .collect();
    let local_refs: Vec<&Path> = local_paths.iter().map(PathBuf::as_path).collect();
    let mut sources = Vec::with_capacity(local_paths.len());
    for p in &local_paths {
        sources.push(LocalFile::open(p)?);
    }
    let chain = TreeChain::open(sources, tree_path)?;
    chain_to_rntuple_source(chain, &local_refs, tree_path, output, ntuple_name, options)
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
    remote: &crate::remote::RemoteOptions,
) -> Result<ConvertReport> {
    validate_options(options)?;
    if inputs.is_empty() {
        return Err(Error::Unsupported(
            "cannot convert an empty list of input files".into(),
        ));
    }
    let local_paths: Vec<PathBuf> = inputs
        .iter()
        .filter_map(|s| local_input_path(s.as_ref()))
        .collect();
    let local_refs: Vec<&Path> = local_paths.iter().map(PathBuf::as_path).collect();
    let chain = TreeChain::open_any(inputs, tree_path, remote)?;
    chain_to_rntuple_source(chain, &local_refs, tree_path, output, ntuple_name, options)
}
