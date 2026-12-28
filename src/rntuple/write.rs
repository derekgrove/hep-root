//! Pure-Rust RNTuple Format 1.0 writer (`ROOT::RNTuple`, format version `1.0.0.0`).
//!
//! Writes RNTuple files readable by ROOT 6.34–6.38 (`ROOT::RNTupleReader`), `uproot`, and `hep-root`:
//! - All fundamental scalar types (`bool`, `char`, `std::byte`, signed/unsigned 8–64-bit integers, `float`, `double`),
//!   `std::string`, `std::vector<T>`, `ROOT::VecOps::RVec<T>`, `std::array<T, N>`, `std::optional<T>`, and arbitrary
//!   nested `Record`s (structs, `std::pair`, `std::tuple`, untyped records).
//! - Default ROOT 6.38 split/zigzag/delta encodings, plain little-endian encodings, or explicit per-field
//!   [`ColumnType`] selection (`Index32`, `Index64`, `SplitIndex32`, `SplitIndex64`, `SplitInt*`, `Int*`, etc.).
//! - Pure-Rust compression via [`Compression`] (`None`, `Zlib`, `Lz4`, `Zstd`), configurable page sizes, manual or
//!   automatic cluster commits, multiple cluster groups, and per-page XXH3-64 checksums.
//! - Both row-by-row ([`RNTupleFileWriter::fill`]) and columnar batch ([`RNTupleFileWriter::fill_batch`]) writing,
//!   streaming pages directly to any `Write + Seek` target (supporting both 32-bit and 64-bit `TFile` layouts).

use std::collections::HashSet;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use super::column::{compatible, encode_native, is_writable, packed_len, ColumnType};
use super::format::{xxh3, Locator, Page, FOOTER, HEADER, PAGE_LIST};
use super::read::FieldData;
use super::MAX_FIELD_DEPTH;
use crate::columns::Kind;
use crate::cursor::BYTE_COUNT_MASK;
use crate::write::compress::{pack, Compression, RBlobSink, COMPRESS_ABOVE};
use crate::write::WriteError;

/// Maximum uncompressed/compressed payload placed in a single `RBlob` key (1 GiB, matching ROOT 6.38's default
/// `fMaxKeySize`).
const MAX_KEY_SIZE: u64 = 1 << 30;
/// Maximum page size accepted in [`RNTupleWriteOptions`] so a 1-bit column's page capacity stays within `i32::MAX`.
const MAX_PAGE_SIZE: usize = 1 << 28;
/// Default target uncompressed page size per column (64 KiB, matching ROOT 6.38).
pub const DEFAULT_PAGE_SIZE: usize = 64 * 1024;
/// Default target uncompressed cluster size across all columns (64 MiB).
pub const DEFAULT_CLUSTER_BYTES: usize = 64 * 1024 * 1024;
/// Maximum number of independent pages compressed per parallel wave to bound transient memory.
const MAX_PARALLEL_PAGES_PER_WAVE: usize = 64;

/// ROOT file format version written in 32-bit headers (6.38/04); 64-bit headers add `1_000_000`.
const FILE_VERSION: i32 = 63804;
const BIG_FILE_OFFSET: i32 = 1_000_000;
/// Threshold where ROOT switches from 32-bit to 64-bit `TFile` headers (`kStartBigFile`).
const START_BIG_FILE: u64 = 2_000_000_000;
const BEGIN: usize = 100;
const DIR_RECORD_LEN: usize = 60;
/// 64-bit `TKey` header length for an `RBlob` (`class = "RBlob"`, `name = ""`, `title = ""`):
/// `34 + (1 + 5) + 1 + 1 = 42`.
const RBLOB_KEY_LEN: usize = 42;

/// Column encoding policy for a field's primary physical column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ColumnEncoding {
    /// ROOT 6.38 defaults: `Bit` for `bool`, `Char` for `char`, `Byte` for `std::byte`, `Int8`/`UInt8` for 8-bit
    /// integers, split encodings (`SplitInt*`, `SplitUInt*`, `SplitReal*`) for 16/32/64-bit numbers, and
    /// `SplitIndex64` for strings, collections, and optionals.
    #[default]
    Default,
    /// Unsplit little-endian encodings (`Bit`, `Char`, `Byte`, `Int8`..`UInt64`, `Real32`, `Real64`, `Index64`).
    Plain,
    /// An explicit [`ColumnType`] for the field's primary column (validated against the field type; for strings,
    /// collections, and optionals this selects the index column type such as `Index32`, `Index64`, `SplitIndex32`,
    /// or `SplitIndex64`).
    Explicit(ColumnType),
}

/// The schema specification of one RNTuple field (recursively composable).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum FieldSpec {
    Bool,
    Char,
    Byte,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
    String,
    /// `std::vector<T>`.
    Vector(Box<FieldSpec>),
    /// `ROOT::VecOps::RVec<T>`.
    RVec(Box<FieldSpec>),
    /// `std::array<T, size>` (`size` must be at least 1).
    Array {
        size: usize,
        item: Box<FieldSpec>,
    },
    /// `std::optional<T>`.
    Optional(Box<FieldSpec>),
    /// A record: struct/class, `std::pair`, `std::tuple`, or untyped record (`type_name` empty).
    Record {
        type_name: String,
        fields: Vec<(String, FieldSpec)>,
    },
    /// Any field specification paired with an explicit [`ColumnEncoding`] for its own primary column.
    Encoded {
        spec: Box<FieldSpec>,
        encoding: ColumnEncoding,
    },
    /// Any field specification annotated with an optional `description` and/or `type_alias` recorded
    /// in the RNTuple header schema.
    Annotated {
        spec: Box<FieldSpec>,
        description: String,
        type_alias: String,
    },
}

impl FieldSpec {
    /// Override the [`ColumnEncoding`] of this field's primary column.
    pub fn with_encoding(self, encoding: ColumnEncoding) -> FieldSpec {
        match self {
            FieldSpec::Encoded { spec, .. } => FieldSpec::Encoded { spec, encoding },
            FieldSpec::Annotated {
                spec,
                description,
                type_alias,
            } => FieldSpec::Annotated {
                spec: Box::new(spec.with_encoding(encoding)),
                description,
                type_alias,
            },
            other => FieldSpec::Encoded {
                spec: Box::new(other),
                encoding,
            },
        }
    }

    /// Attach a human-readable description string to this field in the RNTuple header.
    pub fn with_description(self, description: impl Into<String>) -> FieldSpec {
        let description = description.into();
        match self {
            FieldSpec::Annotated {
                spec, type_alias, ..
            } => FieldSpec::Annotated {
                spec,
                description,
                type_alias,
            },
            other => FieldSpec::Annotated {
                spec: Box::new(other),
                description,
                type_alias: String::new(),
            },
        }
    }

    /// Attach a C++ `type_alias` (for example `"Double32_t"` or `"std::size_t"`) to this field in
    /// the RNTuple header.
    pub fn with_type_alias(self, type_alias: impl Into<String>) -> FieldSpec {
        let type_alias = type_alias.into();
        match self {
            FieldSpec::Annotated {
                spec, description, ..
            } => FieldSpec::Annotated {
                spec,
                description,
                type_alias,
            },
            other => FieldSpec::Annotated {
                spec: Box::new(other),
                description: String::new(),
                type_alias,
            },
        }
    }

    /// `std::vector<item>`.
    pub fn vector(item: FieldSpec) -> FieldSpec {
        FieldSpec::Vector(Box::new(item))
    }

    /// `ROOT::VecOps::RVec<item>`.
    pub fn rvec(item: FieldSpec) -> FieldSpec {
        FieldSpec::RVec(Box::new(item))
    }

    /// `std::array<item, size>`.
    pub fn array(size: usize, item: FieldSpec) -> FieldSpec {
        FieldSpec::Array {
            size,
            item: Box::new(item),
        }
    }

    /// `std::optional<item>`.
    pub fn optional(item: FieldSpec) -> FieldSpec {
        FieldSpec::Optional(Box::new(item))
    }

    /// A named or untyped record (`type_name` may be empty for an untyped ROOT `RRecordField`).
    pub fn record(
        type_name: impl Into<String>,
        fields: Vec<(impl Into<String>, FieldSpec)>,
    ) -> FieldSpec {
        FieldSpec::Record {
            type_name: type_name.into(),
            fields: fields.into_iter().map(|(n, s)| (n.into(), s)).collect(),
        }
    }

    /// An untyped record (`type_name == ""`), read natively by ROOT without a C++ dictionary.
    pub fn untyped_record(fields: Vec<(impl Into<String>, FieldSpec)>) -> FieldSpec {
        Self::record("", fields)
    }

    /// `std::pair<first, second>` (members `_0` and `_1`).
    pub fn pair(first: FieldSpec, second: FieldSpec) -> FieldSpec {
        let type_name = format!(
            "std::pair<{},{}>",
            first.cpp_type_name(),
            second.cpp_type_name()
        );
        FieldSpec::Record {
            type_name,
            fields: vec![("_0".into(), first), ("_1".into(), second)],
        }
    }

    /// `std::tuple<items...>` (members `_0`, `_1`, ...).
    pub fn tuple(items: Vec<FieldSpec>) -> FieldSpec {
        let inner: Vec<String> = items.iter().map(FieldSpec::cpp_type_name).collect();
        let type_name = format!("std::tuple<{}>", inner.join(","));
        let fields = items
            .into_iter()
            .enumerate()
            .map(|(i, s)| (format!("_{i}"), s))
            .collect();
        FieldSpec::Record { type_name, fields }
    }

    /// Normalized ROOT 6.38 C++ type name for this field specification.
    pub fn cpp_type_name(&self) -> String {
        match self {
            FieldSpec::Bool => "bool".into(),
            FieldSpec::Char => "char".into(),
            FieldSpec::Byte => "std::byte".into(),
            FieldSpec::I8 => "std::int8_t".into(),
            FieldSpec::U8 => "std::uint8_t".into(),
            FieldSpec::I16 => "std::int16_t".into(),
            FieldSpec::U16 => "std::uint16_t".into(),
            FieldSpec::I32 => "std::int32_t".into(),
            FieldSpec::U32 => "std::uint32_t".into(),
            FieldSpec::I64 => "std::int64_t".into(),
            FieldSpec::U64 => "std::uint64_t".into(),
            FieldSpec::F32 => "float".into(),
            FieldSpec::F64 => "double".into(),
            FieldSpec::String => "std::string".into(),
            FieldSpec::Vector(item) => {
                let inner = item.cpp_type_name();
                if inner.is_empty() {
                    String::new()
                } else {
                    format!("std::vector<{inner}>")
                }
            }
            FieldSpec::RVec(item) => {
                let inner = item.cpp_type_name();
                if inner.is_empty() {
                    String::new()
                } else {
                    format!("ROOT::VecOps::RVec<{inner}>")
                }
            }
            FieldSpec::Array { size, item } => {
                let inner = item.cpp_type_name();
                if inner.is_empty() {
                    String::new()
                } else {
                    format!("std::array<{inner},{size}>")
                }
            }
            FieldSpec::Optional(item) => {
                let inner = item.cpp_type_name();
                if inner.is_empty() {
                    String::new()
                } else {
                    format!("std::optional<{inner}>")
                }
            }
            FieldSpec::Record { type_name, .. } => type_name.clone(),
            FieldSpec::Encoded { spec, .. } | FieldSpec::Annotated { spec, .. } => {
                spec.cpp_type_name()
            }
        }
    }
}

/// Top-level schema of an RNTuple to write.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RNTupleSchema {
    pub description: String,
    pub fields: Vec<(String, FieldSpec)>,
}

impl RNTupleSchema {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    pub fn field(mut self, name: impl Into<String>, spec: FieldSpec) -> Self {
        self.fields.push((name.into(), spec));
        self
    }

    pub fn add_field(&mut self, name: impl Into<String>, spec: FieldSpec) -> &mut Self {
        self.fields.push((name.into(), spec));
        self
    }
}

/// Options controlling compression, page/cluster sizing, checksums, and file metadata for RNTuple writing.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RNTupleWriteOptions {
    /// Compression codec applied to envelopes and pages (default: [`Compression::None`]).
    pub compression: Compression,
    /// Target uncompressed page size in bytes per physical column (default: [`DEFAULT_PAGE_SIZE`] = 64 KiB).
    pub page_size: usize,
    /// Automatically commit a cluster after this many entries (`0` = no entry-count limit; default: `0`).
    pub cluster_entries: u64,
    /// Automatically commit a cluster once accumulated uncompressed bytes across all columns reach
    /// or exceed this threshold (`0` = no byte-size limit; default: [`DEFAULT_CLUSTER_BYTES`] = 64 MiB).
    pub cluster_bytes: usize,
    /// Worker thread count for parallel page encoding and compression:
    /// `0` = automatic (`available_parallelism().min(8)`), `1` = single-threaded, `N > 1` = up to `N`
    /// threads (capped at 32). Output is deterministic and byte-identical for every thread count.
    pub compression_threads: usize,
    /// Append an XXH3-64 checksum to every page (default: `true`).
    pub checksums: bool,
    /// Writer identifier recorded in the header envelope (default: `hep-root <version>`).
    pub writer_id: String,
    /// Fixed UTC Unix timestamp (seconds since 1970, years 1995..=2058) for `TDatime` fields in
    /// [`RNTupleFileWriter`]; `None` for the current time.
    pub time: Option<u64>,
    /// Fixed file UUID for [`RNTupleFileWriter`]; `None` for a random v4 UUID.
    pub uuid: Option<[u8; 16]>,
}

impl Default for RNTupleWriteOptions {
    fn default() -> Self {
        RNTupleWriteOptions {
            compression: Compression::None,
            page_size: DEFAULT_PAGE_SIZE,
            cluster_entries: 0,
            cluster_bytes: DEFAULT_CLUSTER_BYTES,
            compression_threads: 0,
            checksums: true,
            writer_id: format!("hep-root {}", env!("CARGO_PKG_VERSION")),
            time: None,
            uuid: None,
        }
    }
}

impl RNTupleWriteOptions {
    pub fn with_compression(mut self, compression: Compression) -> Self {
        self.compression = compression;
        self
    }

    pub fn with_page_size(mut self, page_size: usize) -> Self {
        self.page_size = page_size;
        self
    }

    pub fn with_cluster_entries(mut self, cluster_entries: u64) -> Self {
        self.cluster_entries = cluster_entries;
        self
    }

    pub fn with_cluster_bytes(mut self, cluster_bytes: usize) -> Self {
        self.cluster_bytes = cluster_bytes;
        self
    }

    pub fn with_compression_threads(mut self, compression_threads: usize) -> Self {
        self.compression_threads = compression_threads;
        self
    }

    pub fn with_checksums(mut self, checksums: bool) -> Self {
        self.checksums = checksums;
        self
    }

    pub fn with_writer_id(mut self, writer_id: impl Into<String>) -> Self {
        self.writer_id = writer_id.into();
        self
    }

    pub fn with_time(mut self, time: u64) -> Self {
        self.time = Some(time);
        self
    }

    pub fn with_uuid(mut self, uuid: [u8; 16]) -> Self {
        self.uuid = Some(uuid);
        self
    }
}

/// One pre-encoded, pre-compressed page payload ready for zero-recompress cluster appending via
/// [`RNTupleFileWriter::append_sealed_cluster`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedPage {
    /// Number of column elements stored in this page (`1..=i32::MAX`).
    pub elements: u32,
    /// Whether `payload` ends with an 8-byte trailing XXH3-64 checksum of the page body.
    pub checksum: bool,
    /// Raw on-disk page bytes (compressed or uncompressed page body, plus trailing 8-byte XXH3-64
    /// checksum when `checksum` is `true`).
    pub payload: Vec<u8>,
    /// Uncompressed byte length of the page body (excluding the trailing 8-byte checksum).
    pub uncompressed_len: usize,
}

/// All pre-sealed pages of one physical column within a single cluster for zero-recompress
/// cluster appending via [`RNTupleFileWriter::append_sealed_cluster`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedColumn {
    /// ROOT compression setting integer for this column's pages in the cluster (`0`, `101`, `404`, `505`, ...).
    pub compression: u32,
    /// Pages of this column in element order (may be empty for zero-item clusters).
    pub pages: Vec<SealedPage>,
}

/// One field's value in a single entry for row-by-row writing ([`RNTupleFileWriter::fill`]).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum EntryValue {
    Bool(bool),
    Char(i8),
    Byte(u8),
    I8(i8),
    U8(u8),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
    String(String),
    /// Elements of a `Vector`, `RVec`, or fixed-size `Array`.
    List(Vec<EntryValue>),
    /// Value of an `Optional` (`Some` or `None`).
    Option(Option<Box<EntryValue>>),
    /// Member values of a `Record`, in the order declared in [`FieldSpec::Record`].
    Record(Vec<EntryValue>),
}

impl From<bool> for EntryValue {
    fn from(v: bool) -> Self {
        EntryValue::Bool(v)
    }
}
impl From<i8> for EntryValue {
    fn from(v: i8) -> Self {
        EntryValue::I8(v)
    }
}
impl From<u8> for EntryValue {
    fn from(v: u8) -> Self {
        EntryValue::U8(v)
    }
}
impl From<i16> for EntryValue {
    fn from(v: i16) -> Self {
        EntryValue::I16(v)
    }
}
impl From<u16> for EntryValue {
    fn from(v: u16) -> Self {
        EntryValue::U16(v)
    }
}
impl From<i32> for EntryValue {
    fn from(v: i32) -> Self {
        EntryValue::I32(v)
    }
}
impl From<u32> for EntryValue {
    fn from(v: u32) -> Self {
        EntryValue::U32(v)
    }
}
impl From<i64> for EntryValue {
    fn from(v: i64) -> Self {
        EntryValue::I64(v)
    }
}
impl From<u64> for EntryValue {
    fn from(v: u64) -> Self {
        EntryValue::U64(v)
    }
}
impl From<f32> for EntryValue {
    fn from(v: f32) -> Self {
        EntryValue::F32(v)
    }
}
impl From<f64> for EntryValue {
    fn from(v: f64) -> Self {
        EntryValue::F64(v)
    }
}
impl From<String> for EntryValue {
    fn from(v: String) -> Self {
        EntryValue::String(v)
    }
}
impl From<&str> for EntryValue {
    fn from(v: &str) -> Self {
        EntryValue::String(v.to_string())
    }
}
impl<T: Into<EntryValue>> From<Vec<T>> for EntryValue {
    fn from(v: Vec<T>) -> Self {
        EntryValue::List(v.into_iter().map(Into::into).collect())
    }
}
impl<T: Into<EntryValue>> From<Option<T>> for EntryValue {
    fn from(v: Option<T>) -> Self {
        EntryValue::Option(v.map(|x| Box::new(x.into())))
    }
}

// ---------------------------------------------------------------------------
// Internal compiled schema
// ---------------------------------------------------------------------------

const STRUCT_PLAIN: u16 = 0;
const STRUCT_COLLECTION: u16 = 1;
const STRUCT_RECORD: u16 = 2;
const FIELD_REPETITIVE: u16 = 0x01;

#[derive(Debug, Clone)]
enum NodeKind {
    Leaf {
        col: usize,
        kind: Kind,
        is_byte: bool,
        is_char: bool,
    },
    String {
        idx_col: usize,
        char_col: usize,
    },
    Collection {
        idx_col: usize,
        item: usize,
    },
    Optional {
        idx_col: usize,
        item: usize,
    },
    Array {
        size: usize,
        item: usize,
    },
    Record {
        children: Vec<usize>,
    },
}

#[derive(Debug, Clone)]
struct CompiledField {
    parent: u32,
    structure: u16,
    name: String,
    type_name: String,
    type_alias: String,
    description: String,
    repetitions: u64,
    node: NodeKind,
}

#[derive(Debug, Clone)]
struct CompiledColumn {
    column_type: ColumnType,
    bits: u16,
    field: u32,
}

#[derive(Debug, Clone)]
struct CompiledSchema {
    description: String,
    fields: Vec<CompiledField>,
    columns: Vec<CompiledColumn>,
    top_fields: Vec<usize>,
    has_optional: bool,
}

/// For a field with one column of numbers: its kind, whether it is a `std::byte` or a `char`, and its split (default)
/// and plain column types.
pub(crate) fn leaf_info(spec: &FieldSpec) -> Option<(Kind, bool, bool, ColumnType, ColumnType)> {
    use ColumnType::*;
    Some(match spec {
        FieldSpec::Bool => (Kind::Bool, false, false, Bit, Bit),
        FieldSpec::Char => (Kind::I8, false, true, Char, Char),
        FieldSpec::Byte => (Kind::U8, true, false, Byte, Byte),
        FieldSpec::I8 => (Kind::I8, false, false, Int8, Int8),
        FieldSpec::U8 => (Kind::U8, false, false, UInt8, UInt8),
        FieldSpec::I16 => (Kind::I16, false, false, SplitInt16, Int16),
        FieldSpec::U16 => (Kind::U16, false, false, SplitUInt16, UInt16),
        FieldSpec::I32 => (Kind::I32, false, false, SplitInt32, Int32),
        FieldSpec::U32 => (Kind::U32, false, false, SplitUInt32, UInt32),
        FieldSpec::I64 => (Kind::I64, false, false, SplitInt64, Int64),
        FieldSpec::U64 => (Kind::U64, false, false, SplitUInt64, UInt64),
        FieldSpec::F32 => (Kind::F32, false, false, SplitReal32, Real32),
        FieldSpec::F64 => (Kind::F64, false, false, SplitReal64, Real64),
        _ => return None,
    })
}

fn resolve_index_column(
    encoding: ColumnEncoding,
    field_name: &str,
) -> Result<ColumnType, WriteError> {
    let ct = match encoding {
        ColumnEncoding::Default => ColumnType::SplitIndex64,
        ColumnEncoding::Plain => ColumnType::Index64,
        ColumnEncoding::Explicit(ct) => ct,
    };
    if !ct.is_index() {
        return Err(WriteError::Invalid(format!(
            "field {field_name:?}: column type {ct:?} is not an index column (expected Index32, Index64, SplitIndex32, or SplitIndex64)"
        )));
    }
    Ok(ct)
}

fn check_rntuple_identifier(kind: &str, name: &str) -> Result<(), WriteError> {
    if name.is_empty() {
        return Err(WriteError::Invalid(format!("{kind} with an empty name")));
    }
    if let Some(bad) = name
        .chars()
        .find(|&c| matches!(c, '.' | '/' | '\\' | ' ') || c.is_ascii_control())
    {
        return Err(WriteError::Invalid(format!(
            "{kind} {name:?}: names cannot contain {bad:?}"
        )));
    }
    Ok(())
}

fn check_field_name(name: &str) -> Result<(), WriteError> {
    check_rntuple_identifier("RNTuple field", name)
}

impl CompiledSchema {
    fn compile(schema: &RNTupleSchema) -> Result<Self, WriteError> {
        let mut out = CompiledSchema {
            description: schema.description.clone(),
            fields: Vec::new(),
            columns: Vec::new(),
            top_fields: Vec::with_capacity(schema.fields.len()),
            has_optional: false,
        };
        let mut seen = HashSet::new();
        for (name, spec) in &schema.fields {
            check_field_name(name)?;
            if !seen.insert(name.as_str()) {
                return Err(WriteError::Invalid(format!(
                    "duplicate top-level RNTuple field {name:?}"
                )));
            }
            let id = out.compile_field(name, spec, None, 1)?;
            out.top_fields.push(id);
        }
        Ok(out)
    }

    fn push_column(&mut self, field: u32, column_type: ColumnType) -> Result<usize, WriteError> {
        let bits = column_type.fixed_bits().ok_or_else(|| {
            WriteError::Invalid(format!(
                "column type {column_type:?} does not have a fixed bit width"
            ))
        })?;
        let id = self.columns.len();
        self.columns.push(CompiledColumn {
            column_type,
            bits,
            field,
        });
        Ok(id)
    }

    fn compile_field(
        &mut self,
        name: &str,
        mut spec: &FieldSpec,
        parent: Option<u32>,
        depth: usize,
    ) -> Result<usize, WriteError> {
        if depth > MAX_FIELD_DEPTH {
            return Err(WriteError::Invalid(format!("RNTuple field {name:?} is nested {depth} deep, exceeding MAX_FIELD_DEPTH ({MAX_FIELD_DEPTH})")));
        }
        let mut encoding: Option<ColumnEncoding> = None;
        let mut description = String::new();
        let mut type_alias = String::new();
        loop {
            match spec {
                FieldSpec::Encoded {
                    spec: inner,
                    encoding: enc,
                } => {
                    if encoding.is_some() {
                        return Err(WriteError::Invalid(format!(
                            "RNTuple field {name:?}: nested FieldSpec::Encoded is not supported"
                        )));
                    }
                    encoding = Some(*enc);
                    spec = inner.as_ref();
                }
                FieldSpec::Annotated {
                    spec: inner,
                    description: desc,
                    type_alias: alias,
                } => {
                    if description.is_empty() && !desc.is_empty() {
                        description = desc.clone();
                    }
                    if type_alias.is_empty() && !alias.is_empty() {
                        type_alias = alias.clone();
                    }
                    spec = inner.as_ref();
                }
                _ => break,
            }
        }
        let encoding = encoding.unwrap_or(ColumnEncoding::Default);

        let id = u32::try_from(self.fields.len())
            .map_err(|_| WriteError::Invalid("too many RNTuple fields".into()))?;
        let parent_id = parent.unwrap_or(id);
        let type_name = spec.cpp_type_name();

        if let Some((kind, is_byte, is_char, default_ct, plain_ct)) = leaf_info(spec) {
            let ct = match encoding {
                ColumnEncoding::Default => default_ct,
                ColumnEncoding::Plain => plain_ct,
                ColumnEncoding::Explicit(ct) => {
                    if !is_writable(ct) || !compatible(kind, is_byte, ct) {
                        return Err(WriteError::Invalid(format!(
                            "field {name:?} ({type_name}): column type {ct:?} is not compatible or writable"
                        )));
                    }
                    ct
                }
            };
            let col = self.push_column(id, ct)?;
            self.fields.push(CompiledField {
                parent: parent_id,
                structure: STRUCT_PLAIN,
                name: name.to_string(),
                type_name,
                type_alias,
                description,
                repetitions: 0,
                node: NodeKind::Leaf {
                    col,
                    kind,
                    is_byte,
                    is_char,
                },
            });
            return Ok(id as usize);
        }

        match spec {
            FieldSpec::String => {
                let idx_ct = resolve_index_column(encoding, name)?;
                let idx_col = self.push_column(id, idx_ct)?;
                let char_col = self.push_column(id, ColumnType::Char)?;
                self.fields.push(CompiledField {
                    parent: parent_id,
                    structure: STRUCT_PLAIN,
                    name: name.to_string(),
                    type_name,
                    type_alias,
                    description,
                    repetitions: 0,
                    node: NodeKind::String { idx_col, char_col },
                });
                Ok(id as usize)
            }
            FieldSpec::Vector(item) | FieldSpec::RVec(item) => {
                let idx_ct = resolve_index_column(encoding, name)?;
                let idx_col = self.push_column(id, idx_ct)?;
                self.fields.push(CompiledField {
                    parent: parent_id,
                    structure: STRUCT_COLLECTION,
                    name: name.to_string(),
                    type_name,
                    type_alias,
                    description,
                    repetitions: 0,
                    node: NodeKind::Collection { idx_col, item: 0 },
                });
                let child = self.compile_field("_0", item, Some(id), depth + 1)?;
                self.fields[id as usize].node = NodeKind::Collection {
                    idx_col,
                    item: child,
                };
                Ok(id as usize)
            }
            FieldSpec::Optional(item) => {
                if item.cpp_type_name().is_empty() {
                    return Err(WriteError::Invalid(format!(
                        "field {name:?}: Optional requires a typed item (non-empty C++ type_name)"
                    )));
                }
                let idx_ct = resolve_index_column(encoding, name)?;
                let idx_col = self.push_column(id, idx_ct)?;
                self.has_optional = true;
                self.fields.push(CompiledField {
                    parent: parent_id,
                    structure: STRUCT_COLLECTION,
                    name: name.to_string(),
                    type_name,
                    type_alias,
                    description,
                    repetitions: 0,
                    node: NodeKind::Optional { idx_col, item: 0 },
                });
                let child = self.compile_field("_0", item, Some(id), depth + 1)?;
                self.fields[id as usize].node = NodeKind::Optional {
                    idx_col,
                    item: child,
                };
                Ok(id as usize)
            }
            FieldSpec::Array { size, item } => {
                if !matches!(encoding, ColumnEncoding::Default) {
                    return Err(WriteError::Invalid(format!("field {name:?}: Array has no column of its own; apply ColumnEncoding to its item FieldSpec")));
                }
                if *size == 0 {
                    return Err(WriteError::Invalid(format!(
                        "field {name:?}: Array size must be at least 1"
                    )));
                }
                self.fields.push(CompiledField {
                    parent: parent_id,
                    structure: STRUCT_PLAIN,
                    name: name.to_string(),
                    type_name,
                    type_alias,
                    description,
                    repetitions: *size as u64,
                    node: NodeKind::Array {
                        size: *size,
                        item: 0,
                    },
                });
                let child = self.compile_field("_0", item, Some(id), depth + 1)?;
                self.fields[id as usize].node = NodeKind::Array {
                    size: *size,
                    item: child,
                };
                Ok(id as usize)
            }
            FieldSpec::Record { fields, .. } => {
                if !matches!(encoding, ColumnEncoding::Default) {
                    return Err(WriteError::Invalid(format!("field {name:?}: Record has no column of its own; apply ColumnEncoding to its member FieldSpecs")));
                }
                self.fields.push(CompiledField {
                    parent: parent_id,
                    structure: STRUCT_RECORD,
                    name: name.to_string(),
                    type_name,
                    type_alias,
                    description,
                    repetitions: 0,
                    node: NodeKind::Record {
                        children: Vec::new(),
                    },
                });
                let mut seen = HashSet::new();
                let mut children = Vec::with_capacity(fields.len());
                for (member_name, member_spec) in fields {
                    check_field_name(member_name)?;
                    if !seen.insert(member_name.as_str()) {
                        return Err(WriteError::Invalid(format!(
                            "field {name:?}: duplicate record member {member_name:?}"
                        )));
                    }
                    children.push(self.compile_field(
                        member_name,
                        member_spec,
                        Some(id),
                        depth + 1,
                    )?);
                }
                self.fields[id as usize].node = NodeKind::Record { children };
                Ok(id as usize)
            }
            _ => unreachable!("all leaf, encoded, and annotated variants handled above"),
        }
    }
}

// ---------------------------------------------------------------------------
// Little-endian envelope writer & big-endian ROOT TFile buffer helpers
// ---------------------------------------------------------------------------

#[derive(Default)]
struct LeBuf(Vec<u8>);

impl LeBuf {
    fn u16(&mut self, v: u16) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn u32(&mut self, v: u32) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn i32(&mut self, v: i32) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn u64(&mut self, v: u64) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn i64(&mut self, v: i64) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn bytes(&mut self, b: &[u8]) -> &mut Self {
        self.0.extend_from_slice(b);
        self
    }
    fn string(&mut self, s: &str) -> &mut Self {
        self.u32(s.len() as u32).bytes(s.as_bytes())
    }
    fn record(&mut self, body: impl FnOnce(&mut LeBuf)) -> &mut Self {
        let mut inner = LeBuf::default();
        body(&mut inner);
        self.u64(8 + inner.0.len() as u64).bytes(&inner.0)
    }
    fn list(&mut self, n: u32, body: impl FnOnce(&mut LeBuf)) -> &mut Self {
        let mut inner = LeBuf::default();
        body(&mut inner);
        let size = (-(12 + inner.0.len() as i64)) as u64;
        self.u64(size).u32(n).bytes(&inner.0)
    }
    fn locator(&mut self, loc: Locator) -> &mut Self {
        if loc.size <= i32::MAX as u64 {
            self.i32(loc.size as i32).u64(loc.offset)
        } else {
            let head = -((4i32 + 16) | (0x01 << 24));
            self.i32(head).u64(loc.size).u64(loc.offset)
        }
    }
    /// Wrap the accumulated body in an envelope of `kind`, returning `(envelope_bytes, checksum)`.
    fn finish_envelope(&self, kind: u16) -> Result<(Vec<u8>, u64), WriteError> {
        let total = (self.0.len() as u64)
            .checked_add(16)
            .filter(|&t| t < (1u64 << 48))
            .ok_or_else(|| {
                WriteError::Invalid("RNTuple envelope exceeds 48-bit length limit".into())
            })?;
        let mut out = Vec::with_capacity(total as usize);
        out.extend_from_slice(&((total << 16) | kind as u64).to_le_bytes());
        out.extend_from_slice(&self.0);
        let checksum = xxh3(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        Ok((out, checksum))
    }
}

/// Big-endian buffer for `ROOT::RNTuple` anchor, `TFile` headers, `TKey` headers, and `TStreamerInfo`.
#[derive(Default)]
struct BeBuf(Vec<u8>);

impl BeBuf {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn u8(&mut self, v: u8) -> &mut Self {
        self.0.push(v);
        self
    }
    fn i16(&mut self, v: i16) -> &mut Self {
        self.0.extend_from_slice(&v.to_be_bytes());
        self
    }
    fn u16(&mut self, v: u16) -> &mut Self {
        self.0.extend_from_slice(&v.to_be_bytes());
        self
    }
    fn i32(&mut self, v: i32) -> &mut Self {
        self.0.extend_from_slice(&v.to_be_bytes());
        self
    }
    fn u32(&mut self, v: u32) -> &mut Self {
        self.0.extend_from_slice(&v.to_be_bytes());
        self
    }
    fn i64(&mut self, v: i64) -> &mut Self {
        self.0.extend_from_slice(&v.to_be_bytes());
        self
    }
    fn u64(&mut self, v: u64) -> &mut Self {
        self.0.extend_from_slice(&v.to_be_bytes());
        self
    }
    fn bytes(&mut self, b: &[u8]) -> &mut Self {
        self.0.extend_from_slice(b);
        self
    }
    fn tstring(&mut self, s: &str) -> &mut Self {
        let b = s.as_bytes();
        if b.len() < 255 {
            self.u8(b.len() as u8);
        } else {
            self.u8(255).i32(b.len() as i32);
        }
        self.bytes(b)
    }
    fn close_count(&mut self, at: usize) {
        let n = (self.0.len() - at - 4) as u32;
        self.0[at..at + 4].copy_from_slice(&(n | BYTE_COUNT_MASK).to_be_bytes());
    }
    fn versioned(&mut self, version: u16, body: impl FnOnce(&mut BeBuf)) -> &mut Self {
        let at = self.0.len();
        self.u32(0).u16(version);
        body(self);
        self.close_count(at);
        self
    }
    fn tobject(&mut self, bits: u32) -> &mut Self {
        self.u16(1).u32(0).u32(bits)
    }
    fn tnamed(&mut self, name: &str, title: &str, bits: u32) -> &mut Self {
        self.versioned(1, |b| {
            b.tobject(bits).tstring(name).tstring(title);
        })
    }
}

fn tstring_len(s: &str) -> usize {
    s.len() + if s.len() < 255 { 1 } else { 5 }
}

/// Length of a 64-bit `TKey` header (version 1004): 34 bytes of fixed fields plus the three `TString`s.
fn key_len_64(class: &str, name: &str, title: &str) -> usize {
    34 + tstring_len(class) + tstring_len(name) + tstring_len(title)
}

#[allow(clippy::too_many_arguments)]
fn key_header_64(
    nbytes: i32,
    objlen: i32,
    seek: u64,
    pdir: u64,
    class: &str,
    name: &str,
    title: &str,
    dt: u32,
) -> Vec<u8> {
    let kl = key_len_64(class, name, title) as i16;
    let mut b = BeBuf::default();
    b.i32(nbytes)
        .i16(1004)
        .i32(objlen)
        .u32(dt)
        .i16(kl)
        .i16(1)
        .i64(seek as i64)
        .i64(pdir as i64);
    b.tstring(class).tstring(name).tstring(title);
    b.0
}

/// Serialize the `TList` containing ROOT 6.38's `TStreamerInfo` for `ROOT::RNTuple` (class version 2, checksum
/// `0x4ba21bf5`), with class back-references anchored to `origin` (the `StreamerInfo` `TKey`'s `key_len`: 72 for
/// a 64-bit key, 64 for a 32-bit key). Matches `tests/vectors/rntuple_empty.root` byte for byte.
pub(crate) fn rntuple_streamer_info(origin: usize) -> Vec<u8> {
    const CLASS_MASK: u32 = 0x8000_0000;
    const NEW_CLASS: u32 = 0xFFFF_FFFF;
    const MEMBERS: &[(&str, i32, i32, &str)] = &[
        ("fVersionEpoch", 12, 2, "unsigned short"),
        ("fVersionMajor", 12, 2, "unsigned short"),
        ("fVersionMinor", 12, 2, "unsigned short"),
        ("fVersionPatch", 12, 2, "unsigned short"),
        ("fSeekHeader", 17, 8, "ULong64_t"),
        ("fNBytesHeader", 17, 8, "ULong64_t"),
        ("fLenHeader", 17, 8, "ULong64_t"),
        ("fSeekFooter", 17, 8, "ULong64_t"),
        ("fNBytesFooter", 17, 8, "ULong64_t"),
        ("fLenFooter", 17, 8, "ULong64_t"),
        ("fMaxKeySize", 17, 8, "ULong64_t"),
    ];
    let mut b = BeBuf::default();
    let mut basic_tag: Option<u32> = None;
    // TList v5
    b.versioned(5, |b| {
        b.tobject(0).tstring("").i32(1);
        // Item 0: TStreamerInfo*
        let si_obj = b.len();
        b.u32(0).u32(NEW_CLASS).bytes(b"TStreamerInfo\0");
        b.versioned(10, |b| {
            // TNamed (bits = kIsCompiled / 0x00010000 as ROOT 6.38 writes)
            b.tnamed("ROOT::RNTuple", "", 0x0001_0000);
            b.u32(0x4ba2_1bf5).i32(2);
            // TObjArray* fElements
            let arr_obj = b.len();
            b.u32(0).u32(NEW_CLASS).bytes(b"TObjArray\0");
            b.versioned(3, |b| {
                b.tobject(0).tstring("").i32(MEMBERS.len() as i32).i32(0);
                for &(mname, ftype, fsize, tname) in MEMBERS {
                    let el_obj = b.len();
                    b.u32(0);
                    match basic_tag {
                        Some(tag) => {
                            b.u32(CLASS_MASK | tag);
                        }
                        None => {
                            basic_tag = Some((origin + b.len() + 2) as u32);
                            b.u32(NEW_CLASS).bytes(b"TStreamerBasicType\0");
                        }
                    }
                    // TStreamerBasicType v2 wrapping TStreamerElement v4
                    b.versioned(2, |b| {
                        b.versioned(4, |b| {
                            b.tnamed(mname, "", 0);
                            b.i32(ftype).i32(fsize).i32(0).i32(0);
                            for _ in 0..5 {
                                b.i32(0);
                            }
                            b.tstring(tname);
                        });
                    });
                    b.close_count(el_obj);
                }
            });
            b.close_count(arr_obj);
        });
        b.close_count(si_obj);
        // Option string for TList item 0: empty
        b.u8(0);
    });
    b.0
}

// ---------------------------------------------------------------------------
// Per-column page buffer & cluster / cluster-group state
// ---------------------------------------------------------------------------

struct PendingPage {
    col_idx: usize,
    n_el: usize,
    column_type: ColumnType,
    native: Vec<u8>,
}

struct CompressedPage {
    col_idx: usize,
    n_el: usize,
    raw_len: usize,
    body_size: u64,
    uncompressed_len: usize,
    blob: Vec<u8>,
}

struct ColumnBuffer {
    spec: CompiledColumn,
    is_bit: bool,
    elem_size: usize,
    page_cap: usize,
    bytes: Vec<u8>,
    cluster_offset: u64,
    cluster_first_element: u64,
    cluster_flushed_bytes: u64,
    total_elements: u64,
    pages: Vec<Page>,
}

impl ColumnBuffer {
    fn new(spec: CompiledColumn, page_size: usize) -> Self {
        let is_bit = spec.bits == 1;
        let (elem_size, page_cap) = if is_bit {
            (1, page_size.saturating_mul(8).clamp(1, i32::MAX as usize))
        } else {
            let elem_bytes = (spec.bits as usize / 8).max(1);
            (
                elem_bytes,
                (page_size / elem_bytes).clamp(1, i32::MAX as usize),
            )
        };
        ColumnBuffer {
            spec,
            is_bit,
            elem_size,
            page_cap,
            bytes: Vec::new(),
            cluster_offset: 0,
            cluster_first_element: 0,
            cluster_flushed_bytes: 0,
            total_elements: 0,
            pages: Vec::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.bytes.len() / self.elem_size
    }

    #[inline]
    fn buffered_uncompressed_bytes(&self) -> u64 {
        if self.is_bit {
            (self.bytes.len() as u64).div_ceil(8)
        } else {
            self.bytes.len() as u64
        }
    }

    #[inline]
    fn cluster_uncompressed_bytes(&self) -> u64 {
        self.cluster_flushed_bytes
            .saturating_add(self.buffered_uncompressed_bytes())
    }

    #[inline]
    fn push_i64_le(&mut self, v: i64) {
        if self.is_bit {
            self.bytes.push((v != 0) as u8);
        } else {
            self.bytes
                .extend_from_slice(&v.to_le_bytes()[..self.elem_size]);
        }
    }

    #[inline]
    fn push_u64_le(&mut self, v: u64) {
        if self.is_bit {
            self.bytes.push((v != 0) as u8);
        } else {
            self.bytes
                .extend_from_slice(&v.to_le_bytes()[..self.elem_size]);
        }
    }

    #[inline]
    fn push_f32(&mut self, v: f32) {
        if self.elem_size == 4 {
            self.bytes.extend_from_slice(&v.to_le_bytes());
        } else {
            self.bytes.extend_from_slice(&(v as f64).to_le_bytes());
        }
    }

    #[inline]
    fn push_f64(&mut self, v: f64) {
        if self.elem_size == 8 {
            self.bytes.extend_from_slice(&v.to_le_bytes());
        } else {
            self.bytes.extend_from_slice(&(v as f32).to_le_bytes());
        }
    }

    fn drain_full_pages(&mut self, col_idx: usize, out: &mut Vec<PendingPage>) {
        let cap_bytes = self.page_cap * self.elem_size;
        if self.bytes.len() < cap_bytes {
            return;
        }
        let whole = std::mem::take(&mut self.bytes);
        if whole.len() == cap_bytes {
            out.push(PendingPage {
                col_idx,
                n_el: self.page_cap,
                column_type: self.spec.column_type,
                native: whole,
            });
            return;
        }
        let mut pos = 0usize;
        while pos + cap_bytes <= whole.len() {
            out.push(PendingPage {
                col_idx,
                n_el: self.page_cap,
                column_type: self.spec.column_type,
                native: whole[pos..pos + cap_bytes].to_vec(),
            });
            pos += cap_bytes;
        }
        if pos < whole.len() {
            self.bytes = whole[pos..].to_vec();
        }
    }

    fn drain_all_pages(&mut self, col_idx: usize, out: &mut Vec<PendingPage>) {
        self.drain_full_pages(col_idx, out);
        if !self.bytes.is_empty() {
            let n_el = self.len();
            let rest = std::mem::take(&mut self.bytes);
            out.push(PendingPage {
                col_idx,
                n_el,
                column_type: self.spec.column_type,
                native: rest,
            });
        }
    }

    fn take_cluster_column(&mut self, compression: u32) -> WrittenColumn {
        let pages = std::mem::take(&mut self.pages);
        let first_element = self.cluster_first_element;
        self.cluster_first_element = self.total_elements;
        self.cluster_offset = 0;
        self.cluster_flushed_bytes = 0;
        WrittenColumn {
            first_element,
            compression,
            pages,
        }
    }
}

struct WrittenColumn {
    first_element: u64,
    compression: u32,
    pages: Vec<Page>,
}

struct PendingCluster {
    first_entry: u64,
    entries: u64,
    columns: Vec<WrittenColumn>,
}

struct CommittedGroup {
    min_entry: u64,
    entry_span: u64,
    clusters: u32,
    page_list_length: u64,
    page_list: Locator,
}

// ---------------------------------------------------------------------------
// Generic RNTupleWriter<S: RBlobSink>
// ---------------------------------------------------------------------------

/// Format 1.0 RNTuple writer over any [`RBlobSink`].
#[must_use = "call finish_anchor() to finalize and flush the RNTuple"]
pub(crate) struct RNTupleWriter<S: RBlobSink> {
    sink: S,
    name: String,
    schema: CompiledSchema,
    options: RNTupleWriteOptions,
    compression_setting: u32,
    seek_header: u64,
    nbytes_header: u64,
    len_header: u64,
    header_checksum: u64,
    columns: Vec<ColumnBuffer>,
    current_cluster_first_entry: u64,
    cluster_entries_written: u64,
    pending_clusters: Vec<PendingCluster>,
    committed_groups: Vec<CommittedGroup>,
    max_key_size: u64,
    poisoned: bool,
}

impl<S: RBlobSink> RNTupleWriter<S> {
    #[allow(dead_code)]
    pub(crate) fn new(
        sink: S,
        name: impl Into<String>,
        schema: RNTupleSchema,
        options: RNTupleWriteOptions,
    ) -> Result<Self, WriteError> {
        let name = name.into();
        let (compiled, compression_setting) = validate_writer_inputs(&name, &schema, &options)?;
        Self::from_compiled(sink, name, compiled, compression_setting, options)
    }

    fn from_compiled(
        mut sink: S,
        name: String,
        compiled: CompiledSchema,
        compression_setting: u32,
        options: RNTupleWriteOptions,
    ) -> Result<Self, WriteError> {
        let (header_bytes, header_checksum) = encode_header(&name, &compiled, &options)?;
        let len_header = header_bytes.len() as u64;
        let packed_header = pack(&header_bytes, options.compression, 0);
        let nbytes_header = packed_header.len() as u64;
        let seek_header = sink.write_rblob(&packed_header, header_bytes.len())?;

        let columns = compiled
            .columns
            .iter()
            .map(|c| ColumnBuffer::new(c.clone(), options.page_size))
            .collect();
        Ok(RNTupleWriter {
            sink,
            name,
            schema: compiled,
            options,
            compression_setting,
            seek_header,
            nbytes_header,
            len_header,
            header_checksum,
            columns,
            current_cluster_first_entry: 0,
            cluster_entries_written: 0,
            pending_clusters: Vec::new(),
            committed_groups: Vec::new(),
            max_key_size: MAX_KEY_SIZE,
            poisoned: false,
        })
    }

    fn check_not_poisoned(&self) -> Result<(), WriteError> {
        if self.poisoned {
            return Err(WriteError::Invalid(format!(
                "RNTuple {}: writer is poisoned after an earlier write failure",
                self.name
            )));
        }
        Ok(())
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn entries(&self) -> u64 {
        self.current_cluster_first_entry + self.cluster_entries_written
    }

    /// The types of the physical columns, in column ID order.
    pub(crate) fn column_types(&self) -> Vec<ColumnType> {
        self.columns.iter().map(|c| c.spec.column_type).collect()
    }

    fn cluster_uncompressed_bytes(&self) -> u64 {
        self.columns.iter().fold(0u64, |acc, c| {
            acc.saturating_add(c.cluster_uncompressed_bytes())
        })
    }

    fn should_commit_cluster(&self) -> bool {
        let hit_entries = self.options.cluster_entries > 0
            && self.cluster_entries_written >= self.options.cluster_entries;
        let hit_bytes = self.options.cluster_bytes > 0
            && self.cluster_uncompressed_bytes() >= self.options.cluster_bytes as u64;
        hit_entries || hit_bytes
    }

    /// Encode, compress (in parallel across independent pages when enabled), checksum, and write
    /// `pending` pages to `self.sink` in exact deterministic input order.
    fn flush_pending_pages(&mut self, mut pending: Vec<PendingPage>) -> Result<(), WriteError> {
        if pending.is_empty() {
            return Ok(());
        }
        let compression = self.options.compression;
        let checksums = self.options.checksums;
        let threads = self.options.compression_threads;
        while !pending.is_empty() {
            let take = pending.len().min(MAX_PARALLEL_PAGES_PER_WAVE);
            let wave: Vec<PendingPage> = pending.drain(..take).collect();
            let total_bytes: usize = wave
                .iter()
                .map(|p| p.native.len())
                .fold(0usize, usize::saturating_add);
            let compressed: Vec<CompressedPage> = crate::parallel::try_map_indexed(
                threads,
                total_bytes,
                wave,
                |_, page| -> Result<CompressedPage, WriteError> {
                    debug_assert!(page.n_el > 0 && page.n_el <= i32::MAX as usize);
                    let raw = encode_native(page.column_type, &page.native, page.n_el)
                        .map_err(WriteError::Invalid)?;
                    let raw_len = raw.len();
                    let body = pack(&raw, compression, 0);
                    let body_size = body.len() as u64;
                    let (blob, uncompressed_len) = if checksums {
                        let csum = xxh3(&body);
                        let mut blob = Vec::with_capacity(body.len() + 8);
                        blob.extend_from_slice(&body);
                        blob.extend_from_slice(&csum.to_le_bytes());
                        (blob, raw_len + 8)
                    } else {
                        (body.into_owned(), raw_len)
                    };
                    Ok(CompressedPage {
                        col_idx: page.col_idx,
                        n_el: page.n_el,
                        raw_len,
                        body_size,
                        uncompressed_len,
                        blob,
                    })
                },
            )?;
            for cp in compressed {
                let offset = self.sink.write_rblob(&cp.blob, cp.uncompressed_len)?;
                let col = &mut self.columns[cp.col_idx];
                col.pages.push(Page {
                    elements: cp.n_el as u32,
                    checksum: checksums,
                    locator: Locator {
                        offset,
                        size: cp.body_size,
                    },
                });
                col.cluster_flushed_bytes =
                    col.cluster_flushed_bytes.saturating_add(cp.raw_len as u64);
                col.total_elements =
                    col.total_elements
                        .checked_add(cp.n_el as u64)
                        .ok_or_else(|| {
                            WriteError::Invalid("RNTuple column element count overflow".into())
                        })?;
            }
        }
        Ok(())
    }

    fn flush_full_pages_all(&mut self) -> Result<(), WriteError> {
        if !self.columns.iter().any(|c| c.len() >= c.page_cap) {
            return Ok(());
        }
        let mut pending = Vec::new();
        for (col_idx, col) in self.columns.iter_mut().enumerate() {
            col.drain_full_pages(col_idx, &mut pending);
        }
        self.flush_pending_pages(pending)
    }

    fn flush_all_pages(&mut self) -> Result<(), WriteError> {
        let mut pending = Vec::new();
        for (col_idx, col) in self.columns.iter_mut().enumerate() {
            col.drain_all_pages(col_idx, &mut pending);
        }
        self.flush_pending_pages(pending)
    }

    /// Append one entry (one [`EntryValue`] per top-level field, in schema order).
    pub(crate) fn fill(&mut self, values: &[EntryValue]) -> Result<(), WriteError> {
        self.check_not_poisoned()?;
        if values.len() != self.schema.top_fields.len() {
            return Err(WriteError::Invalid(format!(
                "RNTuple {}: got {} field values, schema has {} top-level fields",
                self.name,
                values.len(),
                self.schema.top_fields.len()
            )));
        }
        // Validate the entire entry before mutating any column buffer.
        for (&fid, val) in self.schema.top_fields.iter().zip(values) {
            validate_entry(&self.schema, fid, val)?;
        }
        let res = (|| -> Result<(), WriteError> {
            for (&fid, val) in self.schema.top_fields.iter().zip(values) {
                append_entry(&self.schema, &mut self.columns, fid, val)?;
            }
            self.flush_full_pages_all()?;
            self.cluster_entries_written += 1;
            if self.should_commit_cluster() {
                self.commit_cluster()?;
            }
            Ok(())
        })();
        if res.is_err() {
            self.poisoned = true;
        }
        res
    }

    /// Append a columnar batch (one [`FieldData`] per top-level field, all of equal length).
    pub(crate) fn fill_batch(&mut self, columns: &[FieldData]) -> Result<(), WriteError> {
        self.check_not_poisoned()?;
        if columns.len() != self.schema.top_fields.len() {
            return Err(WriteError::Invalid(format!(
                "RNTuple {}: got {} FieldData columns, schema has {} top-level fields",
                self.name,
                columns.len(),
                self.schema.top_fields.len()
            )));
        }
        if columns.is_empty() {
            return Ok(());
        }
        let n = columns[0].len();
        for (i, col) in columns.iter().enumerate() {
            if col.len() != n {
                return Err(WriteError::Invalid(format!(
                    "RNTuple {}: FieldData column {} has {} entries, column 0 has {n}",
                    self.name,
                    self.schema.fields[self.schema.top_fields[i]].name,
                    col.len()
                )));
            }
            validate_field_data(&self.schema, self.schema.top_fields[i], col)?;
        }
        if n == 0 {
            return Ok(());
        }
        let mut opt_cursors = vec![0usize; self.schema.fields.len()];
        let opt_prefix: Vec<Vec<usize>> =
            if self.options.cluster_bytes > 0 && self.schema.has_optional {
                let mut prefix = vec![Vec::new(); self.schema.fields.len()];
                for (&fid, data) in self.schema.top_fields.iter().zip(columns) {
                    build_optional_prefix(&self.schema, fid, data, &mut prefix);
                }
                prefix
            } else {
                Vec::new()
            };
        let res = (|| -> Result<(), WriteError> {
            let mut pos = 0usize;
            while pos < n {
                let max_take = if self.options.cluster_entries == 0 {
                    n - pos
                } else {
                    let rem = self
                        .options
                        .cluster_entries
                        .saturating_sub(self.cluster_entries_written);
                    let rem_usize = usize::try_from(rem).unwrap_or(usize::MAX).max(1);
                    (n - pos).min(rem_usize)
                };
                let take = if self.options.cluster_bytes == 0 {
                    max_take
                } else {
                    let limit = self.options.cluster_bytes as u64;
                    let cur = self.cluster_uncompressed_bytes();
                    let rem_bytes = limit.saturating_sub(cur);
                    let slice_bytes = |end: usize| -> u64 {
                        self.schema.top_fields.iter().zip(columns).fold(
                            0u64,
                            |acc, (&fid, data)| {
                                acc.saturating_add(range_uncompressed_bytes(
                                    &self.schema,
                                    &opt_prefix,
                                    fid,
                                    data,
                                    pos,
                                    end,
                                ))
                            },
                        )
                    };
                    if rem_bytes == 0 {
                        1
                    } else if slice_bytes(pos + max_take) < rem_bytes {
                        max_take
                    } else {
                        let (mut lo, mut hi) = (1usize, max_take);
                        while lo < hi {
                            let mid = lo + (hi - lo) / 2;
                            if slice_bytes(pos + mid) >= rem_bytes {
                                hi = mid;
                            } else {
                                lo = mid + 1;
                            }
                        }
                        lo
                    }
                };
                for (&fid, data) in self.schema.top_fields.iter().zip(columns) {
                    append_field_data_range(
                        &self.schema,
                        &mut self.columns,
                        &mut opt_cursors,
                        fid,
                        data,
                        pos,
                        pos + take,
                    )?;
                }
                self.flush_full_pages_all()?;
                self.cluster_entries_written += take as u64;
                pos += take;
                if self.should_commit_cluster() {
                    self.commit_cluster()?;
                }
            }
            Ok(())
        })();
        if res.is_err() {
            self.poisoned = true;
        }
        res
    }

    /// Append a pre-sealed cluster (raw already-encoded, already-compressed page payloads) without
    /// decompressing or recompressing any pages.
    ///
    /// Commits any currently open buffered cluster first. `columns` must match the writer's
    /// physical column count in column ID order.
    pub(crate) fn append_sealed_cluster(
        &mut self,
        entries: u64,
        columns: &[SealedColumn],
    ) -> Result<(), WriteError> {
        self.check_not_poisoned()?;
        if columns.len() != self.columns.len() {
            return Err(WriteError::Invalid(format!(
                "RNTuple {}: sealed cluster has {} columns, schema has {} physical columns",
                self.name,
                columns.len(),
                self.columns.len()
            )));
        }
        if entries == 0 {
            if columns.iter().any(|c| !c.pages.is_empty()) {
                return Err(WriteError::Invalid(format!(
                    "RNTuple {}: 0-entry sealed cluster cannot contain pages",
                    self.name
                )));
            }
            return Ok(());
        }
        if entries >= (1u64 << 56) {
            return Err(WriteError::Invalid(
                "cluster entry count exceeds 56-bit Format 1.0 limit".into(),
            ));
        }
        // Validate all sealed pages and element/entry counts before mutating state.
        let pending_first = self
            .current_cluster_first_entry
            .checked_add(self.cluster_entries_written)
            .ok_or_else(|| WriteError::Invalid("total RNTuple entry count overflows u64".into()))?;
        let _ = pending_first
            .checked_add(entries)
            .ok_or_else(|| WriteError::Invalid("total RNTuple entry count overflows u64".into()))?;
        for (col_idx, (col_buf, sc)) in self.columns.iter().zip(columns).enumerate() {
            let mut projected_elems = col_buf.total_elements.saturating_add(col_buf.len() as u64);
            for (p_idx, sp) in sc.pages.iter().enumerate() {
                if sp.elements == 0 || sp.elements > i32::MAX as u32 {
                    return Err(WriteError::Invalid(format!(
                        "RNTuple {}: sealed column {col_idx} page {p_idx} has invalid element count {}",
                        self.name, sp.elements
                    )));
                }
                if sp.checksum && sp.payload.len() < 8 {
                    return Err(WriteError::Invalid(format!(
                        "RNTuple {}: sealed column {col_idx} page {p_idx} claims checksum but payload is {} bytes",
                        self.name,
                        sp.payload.len()
                    )));
                }
                if sp.payload.len() as u64 > MAX_KEY_SIZE {
                    return Err(WriteError::Invalid(format!(
                        "RNTuple {}: sealed column {col_idx} page {p_idx} payload of {} bytes exceeds single-key limit ({MAX_KEY_SIZE})",
                        self.name,
                        sp.payload.len()
                    )));
                }
                projected_elems =
                    projected_elems
                        .checked_add(sp.elements as u64)
                        .ok_or_else(|| {
                            WriteError::Invalid("RNTuple column element count overflow".into())
                        })?;
            }
        }

        // Flush any currently open buffered entries as their own cluster first.
        self.commit_cluster()?;

        let res = (|| -> Result<(), WriteError> {
            let mut written_cols = Vec::with_capacity(self.columns.len());
            for (col_buf, sc) in self.columns.iter_mut().zip(columns) {
                let first_element = col_buf.total_elements;
                let mut written_pages = Vec::with_capacity(sc.pages.len());
                for sp in &sc.pages {
                    let body_size = if sp.checksum {
                        (sp.payload.len() - 8) as u64
                    } else {
                        sp.payload.len() as u64
                    };
                    let obj_len = if sp.checksum {
                        sp.uncompressed_len.saturating_add(8)
                    } else {
                        sp.uncompressed_len
                    };
                    let offset = self.sink.write_rblob(&sp.payload, obj_len)?;
                    written_pages.push(Page {
                        elements: sp.elements,
                        checksum: sp.checksum,
                        locator: Locator {
                            offset,
                            size: body_size,
                        },
                    });
                    col_buf.total_elements = col_buf
                        .total_elements
                        .checked_add(sp.elements as u64)
                        .ok_or_else(|| {
                            WriteError::Invalid("RNTuple column element count overflow".into())
                        })?;
                }
                col_buf.cluster_first_element = col_buf.total_elements;
                col_buf.cluster_offset = 0;
                col_buf.cluster_flushed_bytes = 0;
                written_cols.push(WrittenColumn {
                    first_element,
                    compression: sc.compression,
                    pages: written_pages,
                });
            }
            let first_entry = self.current_cluster_first_entry;
            self.pending_clusters.push(PendingCluster {
                first_entry,
                entries,
                columns: written_cols,
            });
            self.current_cluster_first_entry = self
                .current_cluster_first_entry
                .checked_add(entries)
                .ok_or_else(|| {
                    WriteError::Invalid("total RNTuple entry count overflows u64".into())
                })?;
            Ok(())
        })();
        if res.is_err() {
            self.poisoned = true;
        }
        res
    }

    /// Advance entry/cluster counters for an empty-schema (`0`-field) RNTuple in `O(clusters)` time,
    /// bounding the number of clusters to prevent hang/OOM on hostile entry counts with no backing data.
    pub(crate) fn fill_empty(&mut self, mut count: u64) -> Result<(), WriteError> {
        self.check_not_poisoned()?;
        if !self.schema.top_fields.is_empty() {
            return Err(WriteError::Invalid(format!(
                "RNTuple {}: fill_empty requires an empty schema, found {} top-level fields",
                self.name,
                self.schema.top_fields.len()
            )));
        }
        if count == 0 {
            return Ok(());
        }
        const MAX_EMPTY_CLUSTERS: usize = 16_384;
        if self.options.cluster_entries == 0 {
            let new_written = self
                .cluster_entries_written
                .checked_add(count)
                .filter(|&n| n < (1u64 << 56))
                .ok_or_else(|| {
                    WriteError::Invalid(
                        "cluster entry count exceeds 56-bit Format 1.0 limit".into(),
                    )
                })?;
            self.cluster_entries_written = new_written;
            return Ok(());
        }
        let max_new = count.div_ceil(self.options.cluster_entries);
        if max_new > MAX_EMPTY_CLUSTERS as u64
            || self.pending_clusters.len().saturating_add(max_new as usize) > MAX_EMPTY_CLUSTERS
        {
            return Err(WriteError::Invalid(format!(
                "RNTuple {}: empty-schema cluster count exceeds bound ({MAX_EMPTY_CLUSTERS})",
                self.name
            )));
        }
        let res = (|| -> Result<(), WriteError> {
            while count > 0 {
                let rem = self
                    .options
                    .cluster_entries
                    .saturating_sub(self.cluster_entries_written)
                    .max(1);
                let take = count.min(rem);
                self.cluster_entries_written = self
                    .cluster_entries_written
                    .checked_add(take)
                    .filter(|&n| n < (1u64 << 56))
                    .ok_or_else(|| {
                        WriteError::Invalid(
                            "cluster entry count exceeds 56-bit Format 1.0 limit".into(),
                        )
                    })?;
                count -= take;
                if self.cluster_entries_written >= self.options.cluster_entries {
                    self.commit_cluster()?;
                }
            }
            Ok(())
        })();
        if res.is_err() {
            self.poisoned = true;
        }
        res
    }

    /// Flush all buffered pages and close the current cluster (no-op if no entries were filled since the last commit).
    pub(crate) fn commit_cluster(&mut self) -> Result<(), WriteError> {
        self.check_not_poisoned()?;
        if self.cluster_entries_written == 0 {
            return Ok(());
        }
        if self.cluster_entries_written >= (1u64 << 56) {
            return Err(WriteError::Invalid(
                "cluster entry count exceeds 56-bit Format 1.0 limit".into(),
            ));
        }
        let res = (|| -> Result<(), WriteError> {
            self.flush_all_pages()?;
            let written_cols = self
                .columns
                .iter_mut()
                .map(|c| c.take_cluster_column(self.compression_setting))
                .collect();
            let first_entry = self.current_cluster_first_entry;
            let entries = self.cluster_entries_written;
            self.pending_clusters.push(PendingCluster {
                first_entry,
                entries,
                columns: written_cols,
            });
            self.current_cluster_first_entry = self
                .current_cluster_first_entry
                .checked_add(entries)
                .ok_or_else(|| {
                    WriteError::Invalid("total RNTuple entry count overflows u64".into())
                })?;
            self.cluster_entries_written = 0;
            Ok(())
        })();
        if res.is_err() {
            self.poisoned = true;
        }
        res
    }

    /// Commit any open cluster and write a page list envelope for all pending clusters as one cluster group (no-op if
    /// no uncommitted clusters exist).
    pub(crate) fn commit_cluster_group(&mut self) -> Result<(), WriteError> {
        self.check_not_poisoned()?;
        self.commit_cluster()?;
        if self.pending_clusters.is_empty() {
            return Ok(());
        }
        let res = (|| -> Result<(), WriteError> {
            let clusters = std::mem::take(&mut self.pending_clusters);
            let min_entry = clusters[0].first_entry;
            let entry_span: u64 = clusters.iter().map(|c| c.entries).sum();
            let n_clusters = u32::try_from(clusters.len())
                .map_err(|_| WriteError::Invalid("too many clusters in one group".into()))?;
            let (pl_bytes, _) = encode_page_list(self.header_checksum, &clusters)?;
            let pl_len = pl_bytes.len() as u64;
            let packed = pack(&pl_bytes, self.options.compression, 0);
            let pl_size = packed.len() as u64;
            let pl_offset = self.sink.write_rblob(&packed, pl_bytes.len())?;
            self.committed_groups.push(CommittedGroup {
                min_entry,
                entry_span,
                clusters: n_clusters,
                page_list_length: pl_len,
                page_list: Locator {
                    offset: pl_offset,
                    size: pl_size,
                },
            });
            Ok(())
        })();
        if res.is_err() {
            self.poisoned = true;
        }
        res
    }

    /// Commit any remaining cluster/group, write the footer envelope, and return `(anchor_object_bytes, sink)`.
    pub(crate) fn finish_anchor(mut self) -> Result<(Vec<u8>, S), WriteError> {
        self.check_not_poisoned()?;
        self.commit_cluster_group()?;
        let (footer_bytes, _) = encode_footer(self.header_checksum, &self.committed_groups)?;
        let len_footer = footer_bytes.len() as u64;
        let packed_footer = pack(&footer_bytes, self.options.compression, 0);
        let nbytes_footer = packed_footer.len() as u64;
        let seek_footer = self.sink.write_rblob(&packed_footer, footer_bytes.len())?;

        let anchor = encode_anchor(
            [1, 0, 0, 0],
            self.seek_header,
            self.nbytes_header,
            self.len_header,
            seek_footer,
            nbytes_footer,
            len_footer,
            self.max_key_size,
        );
        Ok((anchor, self.sink))
    }
}

// ---------------------------------------------------------------------------
// Envelope & anchor encoders
// ---------------------------------------------------------------------------

fn encode_header(
    name: &str,
    schema: &CompiledSchema,
    options: &RNTupleWriteOptions,
) -> Result<(Vec<u8>, u64), WriteError> {
    let mut w = LeBuf::default();
    w.u64(0); // feature flags: none (format 1.0)
    w.string(name)
        .string(&schema.description)
        .string(&options.writer_id);
    // 1. Fields list frame
    w.list(schema.fields.len() as u32, |w| {
        for f in &schema.fields {
            let flags = if f.repetitions > 0 {
                FIELD_REPETITIVE
            } else {
                0
            };
            w.record(|w| {
                w.u32(0).u32(0).u32(f.parent).u16(f.structure).u16(flags);
                w.string(&f.name)
                    .string(&f.type_name)
                    .string(&f.type_alias)
                    .string(&f.description);
                if f.repetitions > 0 {
                    w.u64(f.repetitions);
                }
            });
        }
    });
    // 2. Columns list frame
    w.list(schema.columns.len() as u32, |w| {
        for c in &schema.columns {
            w.record(|w| {
                w.u16(c.column_type.code())
                    .u16(c.bits)
                    .u32(c.field)
                    .u16(0)
                    .u16(0);
            });
        }
    });
    // 3. Alias columns list frame (empty)
    w.list(0, |_| {});
    // 4. Extra type info list frame (empty)
    w.list(0, |_| {});
    w.finish_envelope(HEADER)
}

fn encode_page_list(
    header_checksum: u64,
    clusters: &[PendingCluster],
) -> Result<(Vec<u8>, u64), WriteError> {
    let mut w = LeBuf::default();
    w.u64(header_checksum);
    // Cluster summaries
    w.list(clusters.len() as u32, |w| {
        for c in clusters {
            w.record(|w| {
                w.u64(c.first_entry).u64(c.entries);
            });
        }
    });
    // Nested page locations: clusters -> columns -> pages + (first_element, compression)
    w.list(clusters.len() as u32, |w| {
        for c in clusters {
            w.list(c.columns.len() as u32, |w| {
                for col in &c.columns {
                    w.list(col.pages.len() as u32, |w| {
                        for page in &col.pages {
                            let signed_el = if page.checksum {
                                -(page.elements as i32)
                            } else {
                                page.elements as i32
                            };
                            w.i32(signed_el).locator(page.locator);
                        }
                        w.i64(col.first_element as i64).u32(col.compression);
                    });
                }
            });
        }
    });
    w.finish_envelope(PAGE_LIST)
}

fn encode_footer(
    header_checksum: u64,
    groups: &[CommittedGroup],
) -> Result<(Vec<u8>, u64), WriteError> {
    let mut w = LeBuf::default();
    w.u64(0); // feature flags: none
    w.u64(header_checksum);
    // Empty schema extension record frame (4 empty list frames, matching ROOT 6.38)
    w.record(|w| {
        w.list(0, |_| {})
            .list(0, |_| {})
            .list(0, |_| {})
            .list(0, |_| {});
    });
    // Cluster groups list frame
    w.list(groups.len() as u32, |w| {
        for g in groups {
            w.record(|w| {
                w.u64(g.min_entry)
                    .u64(g.entry_span)
                    .u32(g.clusters)
                    .u64(g.page_list_length)
                    .locator(g.page_list);
            });
        }
    });
    w.finish_envelope(FOOTER)
}

#[allow(clippy::too_many_arguments)]
fn encode_anchor(
    version: [u16; 4],
    seek_header: u64,
    nbytes_header: u64,
    len_header: u64,
    seek_footer: u64,
    nbytes_footer: u64,
    len_footer: u64,
    max_key_size: u64,
) -> Vec<u8> {
    let mut b = BeBuf::default();
    b.u32(BYTE_COUNT_MASK | (2 + 8 + 56)).u16(2);
    for v in version {
        b.u16(v);
    }
    b.u64(seek_header)
        .u64(nbytes_header)
        .u64(len_header)
        .u64(seek_footer)
        .u64(nbytes_footer)
        .u64(len_footer)
        .u64(max_key_size);
    let checksum = xxh3(&b.0[6..]);
    b.u64(checksum);
    b.0
}

// ---------------------------------------------------------------------------
// EntryValue validation & appending
// ---------------------------------------------------------------------------

fn check_int_fits_column(ct: ColumnType, v: i128, field_name: &str) -> Result<(), WriteError> {
    use ColumnType::*;
    let (lo, hi): (i128, i128) = match ct {
        Bit => (0, 1),
        Byte | UInt8 => (0, u8::MAX as i128),
        Char | Int8 => (i8::MIN as i128, i8::MAX as i128),
        Int16 | SplitInt16 => (i16::MIN as i128, i16::MAX as i128),
        UInt16 | SplitUInt16 => (0, u16::MAX as i128),
        Int32 | SplitInt32 => (i32::MIN as i128, i32::MAX as i128),
        UInt32 | SplitUInt32 | Index32 | SplitIndex32 => (0, u32::MAX as i128),
        Int64 | SplitInt64 => (i64::MIN as i128, i64::MAX as i128),
        UInt64 | SplitUInt64 | Index64 | SplitIndex64 => (0, u64::MAX as i128),
        other => {
            return Err(WriteError::Invalid(format!(
                "field {field_name:?}: column type {other:?} does not accept integer values"
            )));
        }
    };
    if v < lo || v > hi {
        return Err(WriteError::Invalid(format!(
            "field {field_name:?}: value {v} is out of range for {ct:?} column"
        )));
    }
    Ok(())
}

fn validate_entry(schema: &CompiledSchema, fid: usize, val: &EntryValue) -> Result<(), WriteError> {
    let f = &schema.fields[fid];
    match &f.node {
        NodeKind::Leaf {
            col,
            kind,
            is_byte,
            is_char,
        } => {
            let ct = schema.columns[*col].column_type;
            match (kind, *is_byte, *is_char, val) {
                (Kind::Bool, _, _, EntryValue::Bool(_)) => Ok(()),
                (Kind::U8, true, _, EntryValue::Byte(v) | EntryValue::U8(v)) => {
                    check_int_fits_column(ct, *v as i128, &f.name)
                }
                (Kind::I8, _, true, EntryValue::Char(v) | EntryValue::I8(v)) => {
                    check_int_fits_column(ct, *v as i128, &f.name)
                }
                (Kind::I8, _, false, EntryValue::I8(v)) => {
                    check_int_fits_column(ct, *v as i128, &f.name)
                }
                (Kind::U8, false, _, EntryValue::U8(v)) => {
                    check_int_fits_column(ct, *v as i128, &f.name)
                }
                (Kind::I16, _, _, EntryValue::I16(v)) => {
                    check_int_fits_column(ct, *v as i128, &f.name)
                }
                (Kind::U16, _, _, EntryValue::U16(v)) => {
                    check_int_fits_column(ct, *v as i128, &f.name)
                }
                (Kind::I32, _, _, EntryValue::I32(v)) => {
                    check_int_fits_column(ct, *v as i128, &f.name)
                }
                (Kind::U32, _, _, EntryValue::U32(v)) => {
                    check_int_fits_column(ct, *v as i128, &f.name)
                }
                (Kind::I64, _, _, EntryValue::I64(v)) => {
                    check_int_fits_column(ct, *v as i128, &f.name)
                }
                (Kind::U64, _, _, EntryValue::U64(v)) => {
                    check_int_fits_column(ct, *v as i128, &f.name)
                }
                (Kind::F32, _, _, EntryValue::F32(_)) => Ok(()),
                (Kind::F64, _, _, EntryValue::F64(x)) => {
                    if matches!(ct, ColumnType::Real32 | ColumnType::SplitReal32)
                        && (*x as f32).classify() != x.classify()
                    {
                        return Err(WriteError::Invalid(format!(
                            "field {:?}: double {x:e} cannot be narrowed to {ct:?}",
                            f.name
                        )));
                    }
                    Ok(())
                }
                _ => Err(WriteError::Invalid(format!(
                    "field {:?} ({}): unexpected value {val:?}",
                    f.name, f.type_name
                ))),
            }
        }
        NodeKind::String { .. } => match val {
            EntryValue::String(_) => Ok(()),
            _ => Err(WriteError::Invalid(format!(
                "field {:?} (std::string): expected EntryValue::String",
                f.name
            ))),
        },
        NodeKind::Collection { item, .. } => match val {
            EntryValue::List(items) => {
                for el in items {
                    validate_entry(schema, *item, el)?;
                }
                Ok(())
            }
            _ => Err(WriteError::Invalid(format!(
                "field {:?} ({}): expected EntryValue::List",
                f.name, f.type_name
            ))),
        },
        NodeKind::Optional { item, .. } => match val {
            EntryValue::Option(Some(inner)) => validate_entry(schema, *item, inner),
            EntryValue::Option(None) => Ok(()),
            _ => Err(WriteError::Invalid(format!(
                "field {:?} ({}): expected EntryValue::Option",
                f.name, f.type_name
            ))),
        },
        NodeKind::Array { size, item } => match val {
            EntryValue::List(items) => {
                if items.len() != *size {
                    return Err(WriteError::Invalid(format!(
                        "field {:?} ({}): got {} array elements, expected {size}",
                        f.name,
                        f.type_name,
                        items.len()
                    )));
                }
                for el in items {
                    validate_entry(schema, *item, el)?;
                }
                Ok(())
            }
            _ => Err(WriteError::Invalid(format!(
                "field {:?} ({}): expected EntryValue::List of length {size}",
                f.name, f.type_name
            ))),
        },
        NodeKind::Record { children } => match val {
            EntryValue::Record(members) => {
                if members.len() != children.len() {
                    return Err(WriteError::Invalid(format!(
                        "field {:?} ({}): got {} record members, expected {}",
                        f.name,
                        f.type_name,
                        members.len(),
                        children.len()
                    )));
                }
                for (&cid, member) in children.iter().zip(members) {
                    validate_entry(schema, cid, member)?;
                }
                Ok(())
            }
            _ => Err(WriteError::Invalid(format!(
                "field {:?} ({}): expected EntryValue::Record",
                f.name, f.type_name
            ))),
        },
    }
}

fn push_index_offset(
    col: &mut ColumnBuffer,
    count: u64,
    field_name: &str,
) -> Result<(), WriteError> {
    let new_offset = col.cluster_offset.checked_add(count).ok_or_else(|| {
        WriteError::Invalid(format!("field {field_name:?}: cluster offset overflow"))
    })?;
    if matches!(
        col.spec.column_type,
        ColumnType::Index32 | ColumnType::SplitIndex32
    ) && new_offset > u32::MAX as u64
    {
        return Err(WriteError::Invalid(format!(
            "field {field_name:?}: cluster offset {new_offset} exceeds 32-bit index column limit",
        )));
    }
    col.cluster_offset = new_offset;
    col.push_u64_le(new_offset);
    Ok(())
}

fn append_entry(
    schema: &CompiledSchema,
    cols: &mut [ColumnBuffer],
    fid: usize,
    val: &EntryValue,
) -> Result<(), WriteError> {
    let f = &schema.fields[fid];
    match &f.node {
        NodeKind::Leaf { col, .. } => {
            let dst = &mut cols[*col];
            match val {
                EntryValue::Bool(x) => dst.push_u64_le(*x as u64),
                EntryValue::Char(x) | EntryValue::I8(x) => dst.push_i64_le(*x as i64),
                EntryValue::Byte(x) | EntryValue::U8(x) => dst.push_u64_le(*x as u64),
                EntryValue::I16(x) => dst.push_i64_le(*x as i64),
                EntryValue::U16(x) => dst.push_u64_le(*x as u64),
                EntryValue::I32(x) => dst.push_i64_le(*x as i64),
                EntryValue::U32(x) => dst.push_u64_le(*x as u64),
                EntryValue::I64(x) => dst.push_i64_le(*x),
                EntryValue::U64(x) => dst.push_u64_le(*x),
                EntryValue::F32(x) => dst.push_f32(*x),
                EntryValue::F64(x) => dst.push_f64(*x),
                _ => unreachable!("entry validated before append"),
            }
            Ok(())
        }
        NodeKind::String { idx_col, char_col } => {
            let EntryValue::String(s) = val else {
                unreachable!("validated")
            };
            let bytes = s.as_bytes();
            push_index_offset(&mut cols[*idx_col], bytes.len() as u64, &f.name)?;
            cols[*char_col].bytes.extend_from_slice(bytes);
            Ok(())
        }
        NodeKind::Collection { idx_col, item } => {
            let EntryValue::List(items) = val else {
                unreachable!("validated")
            };
            push_index_offset(&mut cols[*idx_col], items.len() as u64, &f.name)?;
            for el in items {
                append_entry(schema, cols, *item, el)?;
            }
            Ok(())
        }
        NodeKind::Optional { idx_col, item } => {
            let EntryValue::Option(opt) = val else {
                unreachable!("validated")
            };
            match opt {
                Some(inner) => {
                    push_index_offset(&mut cols[*idx_col], 1, &f.name)?;
                    append_entry(schema, cols, *item, inner)?;
                }
                None => {
                    push_index_offset(&mut cols[*idx_col], 0, &f.name)?;
                }
            }
            Ok(())
        }
        NodeKind::Array { item, .. } => {
            let EntryValue::List(items) = val else {
                unreachable!("validated")
            };
            for el in items {
                append_entry(schema, cols, *item, el)?;
            }
            Ok(())
        }
        NodeKind::Record { children } => {
            let EntryValue::Record(members) = val else {
                unreachable!("validated")
            };
            for (&cid, member) in children.iter().zip(members) {
                append_entry(schema, cols, cid, member)?;
            }
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// FieldData batch validation & ranged appending
// ---------------------------------------------------------------------------

fn validate_offsets(
    offsets: &[u64],
    max_items: usize,
    field_name: &str,
    exact_end: bool,
) -> Result<(), WriteError> {
    let Some(&first) = offsets.first() else {
        return Err(WriteError::Invalid(format!(
            "field {field_name:?}: FieldData offsets cannot be empty"
        )));
    };
    if first != 0 {
        return Err(WriteError::Invalid(format!(
            "field {field_name:?}: FieldData offsets must start at 0, got {first}"
        )));
    }
    for w in offsets.windows(2) {
        if w[1] < w[0] {
            return Err(WriteError::Invalid(format!(
                "field {field_name:?}: FieldData offsets decrease ({} then {})",
                w[0], w[1]
            )));
        }
    }
    let last = *offsets.last().unwrap();
    if exact_end {
        if last != max_items as u64 {
            return Err(WriteError::Invalid(format!(
                "field {field_name:?}: FieldData final offset {last} does not match item count {max_items}"
            )));
        }
    } else if last > max_items as u64 {
        return Err(WriteError::Invalid(format!(
            "field {field_name:?}: FieldData final offset {last} exceeds byte buffer length {max_items}"
        )));
    }
    Ok(())
}

/// Whether every possible value of `kind` is guaranteed to fit `ct` without range/class checking.
fn kind_always_fits_column(kind: Kind, ct: ColumnType) -> bool {
    use ColumnType::*;
    match kind {
        Kind::Bool => matches!(
            ct,
            Bit | Byte
                | Char
                | Int8
                | UInt8
                | Int16
                | UInt16
                | Int32
                | UInt32
                | Int64
                | UInt64
                | SplitInt16
                | SplitUInt16
                | SplitInt32
                | SplitUInt32
                | SplitInt64
                | SplitUInt64
        ),
        Kind::I8 => matches!(
            ct,
            Char | Int8 | Int16 | Int32 | Int64 | SplitInt16 | SplitInt32 | SplitInt64
        ),
        Kind::U8 => matches!(
            ct,
            Byte | UInt8
                | Int16
                | UInt16
                | Int32
                | UInt32
                | Int64
                | UInt64
                | SplitInt16
                | SplitUInt16
                | SplitInt32
                | SplitUInt32
                | SplitInt64
                | SplitUInt64
        ),
        Kind::I16 => matches!(
            ct,
            Int16 | Int32 | Int64 | SplitInt16 | SplitInt32 | SplitInt64
        ),
        Kind::U16 => matches!(
            ct,
            UInt16
                | Int32
                | UInt32
                | Int64
                | UInt64
                | SplitUInt16
                | SplitInt32
                | SplitUInt32
                | SplitInt64
                | SplitUInt64
        ),
        Kind::I32 => matches!(ct, Int32 | Int64 | SplitInt32 | SplitInt64),
        Kind::U32 => matches!(
            ct,
            UInt32 | Int64 | UInt64 | SplitUInt32 | SplitInt64 | SplitUInt64
        ),
        Kind::I64 => matches!(ct, Int64 | SplitInt64),
        Kind::U64 => matches!(ct, UInt64 | SplitUInt64),
        Kind::F32 => matches!(ct, Real32 | SplitReal32 | Real64 | SplitReal64),
        Kind::F64 => matches!(ct, Real64 | SplitReal64),
    }
}

/// Whether raw little-endian bytes of `kind` have the exact same width & layout as `ColumnBuffer` for `ct`.
fn kind_matches_column_bytes(kind: Kind, ct: ColumnType) -> bool {
    use ColumnType::*;
    matches!(
        (kind, ct),
        (Kind::Bool, Bit)
            | (Kind::I8, Char | Int8)
            | (Kind::U8, Byte | UInt8)
            | (Kind::I16, Int16 | SplitInt16)
            | (Kind::U16, UInt16 | SplitUInt16)
            | (Kind::I32, Int32 | SplitInt32)
            | (Kind::U32, UInt32 | SplitUInt32)
            | (Kind::I64, Int64 | SplitInt64)
            | (Kind::U64, UInt64 | SplitUInt64)
            | (Kind::F32, Real32 | SplitReal32)
            | (Kind::F64, Real64 | SplitReal64)
    )
}

fn build_optional_prefix(
    schema: &CompiledSchema,
    fid: usize,
    data: &FieldData,
    out: &mut [Vec<usize>],
) {
    let f = &schema.fields[fid];
    match (&f.node, data) {
        (NodeKind::Collection { item, .. }, FieldData::Collection { items, .. }) => {
            build_optional_prefix(schema, *item, items, out);
        }
        (NodeKind::Optional { item, .. }, FieldData::Optional { valid, items }) => {
            let mut prefix = Vec::with_capacity(valid.len() + 1);
            let mut acc = 0usize;
            prefix.push(0);
            for &v in valid {
                acc += v as usize;
                prefix.push(acc);
            }
            out[fid] = prefix;
            build_optional_prefix(schema, *item, items, out);
        }
        (NodeKind::Array { item, .. }, FieldData::Array { items, .. }) => {
            build_optional_prefix(schema, *item, items, out);
        }
        (NodeKind::Record { children }, FieldData::Record { fields, .. }) => {
            for (&cid, (_, mdata)) in children.iter().zip(fields) {
                build_optional_prefix(schema, cid, mdata, out);
            }
        }
        _ => {}
    }
}

fn range_uncompressed_bytes(
    schema: &CompiledSchema,
    opt_prefix: &[Vec<usize>],
    fid: usize,
    data: &FieldData,
    from: usize,
    to: usize,
) -> u64 {
    if from == to {
        return 0;
    }
    let f = &schema.fields[fid];
    match (&f.node, data) {
        (NodeKind::Leaf { col, .. }, FieldData::Values(_)) => {
            packed_len((to - from) as u64, schema.columns[*col].bits).unwrap_or(u64::MAX)
        }
        (NodeKind::String { idx_col, .. }, FieldData::Strings { offsets, .. }) => {
            let idx_bytes =
                ((to - from) as u64).saturating_mul(schema.columns[*idx_col].bits as u64 / 8);
            let char_bytes = offsets[to].saturating_sub(offsets[from]);
            idx_bytes.saturating_add(char_bytes)
        }
        (NodeKind::Collection { idx_col, item }, FieldData::Collection { offsets, items }) => {
            let idx_bytes =
                ((to - from) as u64).saturating_mul(schema.columns[*idx_col].bits as u64 / 8);
            let item_bytes = range_uncompressed_bytes(
                schema,
                opt_prefix,
                *item,
                items,
                offsets[from] as usize,
                offsets[to] as usize,
            );
            idx_bytes.saturating_add(item_bytes)
        }
        (NodeKind::Optional { idx_col, item }, FieldData::Optional { items, .. }) => {
            let idx_bytes =
                ((to - from) as u64).saturating_mul(schema.columns[*idx_col].bits as u64 / 8);
            let p = &opt_prefix[fid];
            let item_bytes =
                range_uncompressed_bytes(schema, opt_prefix, *item, items, p[from], p[to]);
            idx_bytes.saturating_add(item_bytes)
        }
        (NodeKind::Array { size, item }, FieldData::Array { items, .. }) => {
            range_uncompressed_bytes(schema, opt_prefix, *item, items, from * *size, to * *size)
        }
        (NodeKind::Record { children }, FieldData::Record { fields, .. }) => children
            .iter()
            .zip(fields)
            .fold(0u64, |acc, (&cid, (_, mdata))| {
                acc.saturating_add(range_uncompressed_bytes(
                    schema, opt_prefix, cid, mdata, from, to,
                ))
            }),
        _ => 0,
    }
}

fn validate_field_data(
    schema: &CompiledSchema,
    fid: usize,
    data: &FieldData,
) -> Result<(), WriteError> {
    let f = &schema.fields[fid];
    match (&f.node, data) {
        (NodeKind::Leaf { col, kind, .. }, FieldData::Values(v)) => {
            if v.kind != *kind {
                return Err(WriteError::Invalid(format!(
                    "field {:?} ({}): FieldData::Values has kind {:?}, expected {kind:?}",
                    f.name, f.type_name, v.kind
                )));
            }
            if v.counts.is_some() {
                return Err(WriteError::Invalid(format!(
                    "field {:?}: FieldData::Values for a scalar field must have counts == None",
                    f.name
                )));
            }
            if v.bytes.len() % v.kind.size() != 0 {
                return Err(WriteError::Invalid(format!(
                    "field {:?}: FieldData::Values byte length {} is not a multiple of {}",
                    f.name,
                    v.bytes.len(),
                    v.kind.size()
                )));
            }
            let ct = schema.columns[*col].column_type;
            if kind_always_fits_column(*kind, ct) {
                return Ok(());
            }
            match kind {
                Kind::Bool | Kind::F32 => {}
                Kind::I8 => {
                    for &b in &v.bytes {
                        check_int_fits_column(ct, b as i8 as i128, &f.name)?;
                    }
                }
                Kind::U8 => {
                    for &b in &v.bytes {
                        check_int_fits_column(ct, b as i128, &f.name)?;
                    }
                }
                Kind::I16 => {
                    for c in v.bytes.chunks_exact(2) {
                        check_int_fits_column(
                            ct,
                            i16::from_le_bytes(c.try_into().unwrap()) as i128,
                            &f.name,
                        )?;
                    }
                }
                Kind::U16 => {
                    for c in v.bytes.chunks_exact(2) {
                        check_int_fits_column(
                            ct,
                            u16::from_le_bytes(c.try_into().unwrap()) as i128,
                            &f.name,
                        )?;
                    }
                }
                Kind::I32 => {
                    for c in v.bytes.chunks_exact(4) {
                        check_int_fits_column(
                            ct,
                            i32::from_le_bytes(c.try_into().unwrap()) as i128,
                            &f.name,
                        )?;
                    }
                }
                Kind::U32 => {
                    for c in v.bytes.chunks_exact(4) {
                        check_int_fits_column(
                            ct,
                            u32::from_le_bytes(c.try_into().unwrap()) as i128,
                            &f.name,
                        )?;
                    }
                }
                Kind::I64 => {
                    for c in v.bytes.chunks_exact(8) {
                        check_int_fits_column(
                            ct,
                            i64::from_le_bytes(c.try_into().unwrap()) as i128,
                            &f.name,
                        )?;
                    }
                }
                Kind::U64 => {
                    for c in v.bytes.chunks_exact(8) {
                        check_int_fits_column(
                            ct,
                            u64::from_le_bytes(c.try_into().unwrap()) as i128,
                            &f.name,
                        )?;
                    }
                }
                Kind::F64 => {
                    if matches!(ct, ColumnType::Real32 | ColumnType::SplitReal32) {
                        for c in v.bytes.chunks_exact(8) {
                            let x = f64::from_le_bytes(c.try_into().unwrap());
                            if (x as f32).classify() != x.classify() {
                                return Err(WriteError::Invalid(format!(
                                    "field {:?}: double {x:e} cannot be narrowed to {ct:?}",
                                    f.name
                                )));
                            }
                        }
                    }
                }
            }
            Ok(())
        }
        (NodeKind::String { .. }, FieldData::Strings { offsets, bytes }) => {
            validate_offsets(offsets, bytes.len(), &f.name, false)
        }
        (NodeKind::Collection { item, .. }, FieldData::Collection { offsets, items }) => {
            validate_offsets(offsets, items.len(), &f.name, true)?;
            validate_field_data(schema, *item, items)
        }
        (NodeKind::Optional { item, .. }, FieldData::Optional { valid, items }) => {
            let count = valid.iter().filter(|&&b| b).count();
            if count != items.len() {
                return Err(WriteError::Invalid(format!(
                    "field {:?}: FieldData::Optional has {count} valid entries but {} items",
                    f.name,
                    items.len()
                )));
            }
            validate_field_data(schema, *item, items)
        }
        (
            NodeKind::Array { size, item },
            FieldData::Array {
                size: got_size,
                items,
            },
        ) => {
            if got_size != size {
                return Err(WriteError::Invalid(format!(
                    "field {:?}: FieldData::Array has size {got_size}, schema expects {size}",
                    f.name
                )));
            }
            if items.len() % *size != 0 {
                return Err(WriteError::Invalid(format!(
                    "field {:?}: FieldData::Array item count {} is not a multiple of {size}",
                    f.name,
                    items.len()
                )));
            }
            validate_field_data(schema, *item, items)
        }
        (NodeKind::Record { children }, FieldData::Record { len, fields }) => {
            if fields.len() != children.len() {
                return Err(WriteError::Invalid(format!(
                    "field {:?}: FieldData::Record has {} members, schema expects {}",
                    f.name,
                    fields.len(),
                    children.len()
                )));
            }
            for (&cid, (mname, mdata)) in children.iter().zip(fields) {
                let expected_name = &schema.fields[cid].name;
                if mname != expected_name {
                    return Err(WriteError::Invalid(format!(
                        "field {:?}: FieldData::Record member {mname:?}, expected {expected_name:?}",
                        f.name
                    )));
                }
                if mdata.len() != *len {
                    return Err(WriteError::Invalid(format!(
                        "field {:?}.{mname}: FieldData length {} differs from record length {len}",
                        f.name,
                        mdata.len()
                    )));
                }
                validate_field_data(schema, cid, mdata)?;
            }
            Ok(())
        }
        _ => Err(WriteError::Invalid(format!(
            "field {:?} ({}): incompatible FieldData variant",
            f.name, f.type_name
        ))),
    }
}

fn append_field_data_range(
    schema: &CompiledSchema,
    cols: &mut [ColumnBuffer],
    opt_cursors: &mut [usize],
    fid: usize,
    data: &FieldData,
    from: usize,
    to: usize,
) -> Result<(), WriteError> {
    if from == to {
        return Ok(());
    }
    let f = &schema.fields[fid];
    match (&f.node, data) {
        (NodeKind::Leaf { col, kind, .. }, FieldData::Values(v)) => {
            let sz = kind.size();
            let slice = &v.bytes[from * sz..to * sz];
            let dst = &mut cols[*col];
            let ct = dst.spec.column_type;
            if kind_matches_column_bytes(*kind, ct) {
                // Fast path: raw little-endian bytes already match column storage width & layout!
                dst.bytes.extend_from_slice(slice);
                return Ok(());
            }
            dst.bytes.reserve((to - from) * dst.elem_size);
            match kind {
                Kind::Bool => {
                    for &b in slice {
                        dst.push_u64_le((b != 0) as u64);
                    }
                }
                Kind::I8 => {
                    for &b in slice {
                        dst.push_i64_le(b as i8 as i64);
                    }
                }
                Kind::U8 => {
                    for &b in slice {
                        dst.push_u64_le(b as u64);
                    }
                }
                Kind::I16 => {
                    for c in slice.chunks_exact(2) {
                        dst.push_i64_le(i16::from_le_bytes([c[0], c[1]]) as i64);
                    }
                }
                Kind::U16 => {
                    for c in slice.chunks_exact(2) {
                        dst.push_u64_le(u16::from_le_bytes([c[0], c[1]]) as u64);
                    }
                }
                Kind::I32 => {
                    for c in slice.chunks_exact(4) {
                        dst.push_i64_le(i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64);
                    }
                }
                Kind::U32 => {
                    for c in slice.chunks_exact(4) {
                        dst.push_u64_le(u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64);
                    }
                }
                Kind::I64 => {
                    for c in slice.chunks_exact(8) {
                        dst.push_i64_le(i64::from_le_bytes(c.try_into().unwrap()));
                    }
                }
                Kind::U64 => {
                    for c in slice.chunks_exact(8) {
                        dst.push_u64_le(u64::from_le_bytes(c.try_into().unwrap()));
                    }
                }
                Kind::F32 => {
                    for c in slice.chunks_exact(4) {
                        dst.push_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
                Kind::F64 => {
                    for c in slice.chunks_exact(8) {
                        dst.push_f64(f64::from_le_bytes(c.try_into().unwrap()));
                    }
                }
            }
            Ok(())
        }
        (NodeKind::String { idx_col, char_col }, FieldData::Strings { offsets, bytes }) => {
            for w in offsets[from..=to].windows(2) {
                push_index_offset(&mut cols[*idx_col], w[1] - w[0], &f.name)?;
            }
            let byte_start = offsets[from] as usize;
            let byte_end = offsets[to] as usize;
            cols[*char_col]
                .bytes
                .extend_from_slice(&bytes[byte_start..byte_end]);
            Ok(())
        }
        (NodeKind::Collection { idx_col, item }, FieldData::Collection { offsets, items }) => {
            for w in offsets[from..=to].windows(2) {
                push_index_offset(&mut cols[*idx_col], w[1] - w[0], &f.name)?;
            }
            let item_from = offsets[from] as usize;
            let item_to = offsets[to] as usize;
            append_field_data_range(schema, cols, opt_cursors, *item, items, item_from, item_to)
        }
        (NodeKind::Optional { idx_col, item }, FieldData::Optional { valid, items }) => {
            let item_from = opt_cursors[fid];
            let mut present = 0usize;
            for &v in &valid[from..to] {
                push_index_offset(&mut cols[*idx_col], v as u64, &f.name)?;
                present += v as usize;
            }
            opt_cursors[fid] = item_from + present;
            append_field_data_range(
                schema,
                cols,
                opt_cursors,
                *item,
                items,
                item_from,
                item_from + present,
            )
        }
        (NodeKind::Array { size, item }, FieldData::Array { items, .. }) => {
            append_field_data_range(
                schema,
                cols,
                opt_cursors,
                *item,
                items,
                from * *size,
                to * *size,
            )
        }
        (NodeKind::Record { children }, FieldData::Record { fields, .. }) => {
            for (&cid, (_, mdata)) in children.iter().zip(fields) {
                append_field_data_range(schema, cols, opt_cursors, cid, mdata, from, to)?;
            }
            Ok(())
        }
        _ => unreachable!("FieldData validated before append"),
    }
}

// ---------------------------------------------------------------------------
// Standalone TFile streaming wrapper: RNTupleFileWriter<W: Write + Seek>
// ---------------------------------------------------------------------------

struct FileBlobSink<W: Write + Seek> {
    writer: W,
    pos: u64,
    dt: u32,
}

impl<W: Write + Seek> FileBlobSink<W> {
    fn write_all_advance(&mut self, bytes: &[u8]) -> Result<(), WriteError> {
        self.writer.write_all(bytes)?;
        self.pos += bytes.len() as u64;
        Ok(())
    }

    fn write_key_64(
        &mut self,
        class: &str,
        name: &str,
        title: &str,
        payload: &[u8],
        uncompressed_len: usize,
    ) -> Result<(u64, Vec<u8>), WriteError> {
        let kl = key_len_64(class, name, title);
        let nbytes = i32::try_from(kl + payload.len()).map_err(|_| {
            WriteError::Invalid(format!(
                "{class} {name:?}: key record exceeds 32-bit TKey size"
            ))
        })?;
        let objlen = i32::try_from(uncompressed_len).map_err(|_| {
            WriteError::Invalid(format!(
                "{class} {name:?}: object length {uncompressed_len} exceeds i32::MAX"
            ))
        })?;
        let seek = self.pos;
        let hdr = key_header_64(
            nbytes,
            objlen,
            seek,
            BEGIN as u64,
            class,
            name,
            title,
            self.dt,
        );
        self.write_all_advance(&hdr)?;
        self.write_all_advance(payload)?;
        Ok((seek, hdr))
    }
}

impl<W: Write + Seek> RBlobSink for FileBlobSink<W> {
    fn write_rblob(&mut self, payload: &[u8], uncompressed_len: usize) -> Result<u64, WriteError> {
        if payload.len() as u64 > MAX_KEY_SIZE {
            return Err(WriteError::Invalid(format!(
                "RBlob payload of {} bytes exceeds single-key limit ({MAX_KEY_SIZE})",
                payload.len()
            )));
        }
        let nbytes = (RBLOB_KEY_LEN + payload.len()) as i32;
        let objlen = uncompressed_len.min(i32::MAX as usize) as i32;
        let seek = self.pos;
        let hdr = key_header_64(nbytes, objlen, seek, BEGIN as u64, "RBlob", "", "", self.dt);
        debug_assert_eq!(hdr.len(), RBLOB_KEY_LEN);
        self.write_all_advance(&hdr)?;
        self.write_all_advance(payload)?;
        Ok(seek + RBLOB_KEY_LEN as u64)
    }
}

/// Standalone streaming writer for a ROOT `TFile` containing one Format 1.0 `ROOT::RNTuple`.
///
/// Pages, envelopes, and `RBlob` keys are streamed sequentially to `W`, and on [`finish`](Self::finish) the
/// `ROOT::RNTuple` anchor, `KeysList`, `StreamerInfo`, `FreeSegments`, top `TDirectory`, and 100-byte `TFile` header
/// are finalized (automatically selecting 32-bit or 64-bit `TFile` headers based on final file size).
#[must_use = "call finish() to finalize and flush the ROOT file"]
pub struct RNTupleFileWriter<W: Write + Seek> {
    inner: RNTupleWriter<FileBlobSink<W>>,
    file_name: String,
    uuid: [u8; 16],
    dt: u32,
    top_kl: usize,
    top_rec: usize,
    nbytes_name: usize,
    compression: Compression,
    compress_setting: i32,
}

struct ValidatedFileWriterInputs {
    compiled: CompiledSchema,
    compression_setting: u32,
    dt: u32,
}

fn validate_file_writer_inputs(
    file_name: &str,
    name: &str,
    schema: &RNTupleSchema,
    options: &RNTupleWriteOptions,
) -> Result<ValidatedFileWriterInputs, WriteError> {
    check_key_64("TFile", file_name, "")?;
    check_key_64("ROOT::RNTuple", name, "")?;
    let (compiled, compression_setting) = validate_writer_inputs(name, schema, options)?;
    let dt = datime(options.time.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
    }))?;
    Ok(ValidatedFileWriterInputs {
        compiled,
        compression_setting,
        dt,
    })
}

impl RNTupleFileWriter<BufWriter<std::fs::File>> {
    /// Create or truncate the ROOT file at `path` and initialize an RNTuple named `name`.
    ///
    /// All metadata, schema, option, and timestamp validations run before `File::create(path)` so
    /// invalid inputs never truncate or clobber an existing file on disk.
    pub fn create(
        path: impl AsRef<Path>,
        name: impl Into<String>,
        schema: RNTupleSchema,
        options: RNTupleWriteOptions,
    ) -> Result<Self, WriteError> {
        let path = path.as_ref();
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let name = name.into();
        let validated = validate_file_writer_inputs(&file_name, &name, &schema, &options)?;
        let file = std::fs::File::create(path)
            .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        Self::from_validated(BufWriter::new(file), file_name, name, validated, options)
    }
}

fn validate_writer_inputs(
    name: &str,
    schema: &RNTupleSchema,
    options: &RNTupleWriteOptions,
) -> Result<(CompiledSchema, u32), WriteError> {
    check_rntuple_identifier("RNTuple", name)?;
    let compression_setting = options.compression.setting()? as u32;
    if options.page_size == 0 || options.page_size > MAX_PAGE_SIZE {
        return Err(WriteError::Invalid(format!(
            "RNTuple page_size {} is out of range (1..={MAX_PAGE_SIZE})",
            options.page_size
        )));
    }
    let compiled = CompiledSchema::compile(schema)?;
    Ok((compiled, compression_setting))
}

impl<W: Write + Seek> RNTupleFileWriter<W> {
    /// Initialize a standalone ROOT `TFile` on `writer` (starting at byte 0) holding an RNTuple named `name`.
    pub fn new(
        writer: W,
        file_name: impl Into<String>,
        name: impl Into<String>,
        schema: RNTupleSchema,
        options: RNTupleWriteOptions,
    ) -> Result<Self, WriteError> {
        let file_name = file_name.into();
        let name = name.into();
        let validated = validate_file_writer_inputs(&file_name, &name, &schema, &options)?;
        Self::from_validated(writer, file_name, name, validated, options)
    }

    fn from_validated(
        mut writer: W,
        file_name: String,
        name: String,
        validated: ValidatedFileWriterInputs,
        options: RNTupleWriteOptions,
    ) -> Result<Self, WriteError> {
        let ValidatedFileWriterInputs {
            compiled,
            compression_setting,
            dt,
        } = validated;
        let compress_setting = compression_setting as i32;
        let uuid = options.uuid.unwrap_or_else(random_uuid);

        let top_kl = key_len_64("TFile", &file_name, "");
        let names_len = tstring_len(&file_name) + tstring_len("");
        let nbytes_name = top_kl + names_len;
        let top_rec = names_len + DIR_RECORD_LEN;
        let header_and_top = BEGIN + top_kl + top_rec;
        writer.write_all(&vec![0u8; header_and_top])?;

        let compression = options.compression;
        let sink = FileBlobSink {
            writer,
            pos: header_and_top as u64,
            dt,
        };
        let inner =
            RNTupleWriter::from_compiled(sink, name, compiled, compression_setting, options)?;
        Ok(RNTupleFileWriter {
            inner,
            file_name,
            uuid,
            dt,
            top_kl,
            top_rec,
            nbytes_name,
            compression,
            compress_setting,
        })
    }

    /// Number of entries written so far (committed and buffered).
    pub fn entries(&self) -> u64 {
        self.inner.entries()
    }

    /// Append one entry (one [`EntryValue`] per top-level field, in schema order).
    pub fn fill(&mut self, values: &[EntryValue]) -> Result<(), WriteError> {
        self.inner.fill(values)
    }

    /// Append a columnar batch (one [`FieldData`] per top-level field, all of equal length).
    pub fn fill_batch(&mut self, columns: &[FieldData]) -> Result<(), WriteError> {
        self.inner.fill_batch(columns)
    }

    /// Append a pre-sealed cluster (already-encoded, already-compressed page payloads) without
    /// re-encoding or recompressing any pages.
    ///
    /// Commits any currently open buffered cluster first. `columns` must match the schema's
    /// physical columns in column ID order.
    pub fn append_sealed_cluster(
        &mut self,
        entries: u64,
        columns: &[SealedColumn],
    ) -> Result<(), WriteError> {
        self.inner.append_sealed_cluster(entries, columns)
    }

    /// Flush buffered pages and close the current cluster (no-op if no entries are buffered).
    pub fn commit_cluster(&mut self) -> Result<(), WriteError> {
        self.inner.commit_cluster()
    }

    /// Commit any open cluster and emit a page list envelope for all pending clusters as one cluster group.
    pub fn commit_cluster_group(&mut self) -> Result<(), WriteError> {
        self.inner.commit_cluster_group()
    }

    /// Finalize the RNTuple (footer + anchor) and `TFile` trailer (`KeysList`, `StreamerInfo`, `FreeSegments`, top
    /// directory, and 100-byte header), flush `W`, and return it.
    pub fn finish(self) -> Result<W, WriteError> {
        let RNTupleFileWriter {
            inner,
            file_name,
            uuid,
            dt,
            top_kl,
            top_rec,
            nbytes_name,
            compression,
            compress_setting,
        } = self;
        let ntuple_name = inner.name().to_string();
        let (anchor, mut sink) = inner.finish_anchor()?;

        // 1. ROOT::RNTuple anchor key (uncompressed, 78 bytes)
        let (_, anchor_key_hdr) =
            sink.write_key_64("ROOT::RNTuple", &ntuple_name, "", &anchor, anchor.len())?;

        // 2. Top directory KeysList (1 key: the RNTuple anchor)
        let mut keys_body = BeBuf::default();
        keys_body.i32(1).bytes(&anchor_key_hdr);
        let (seek_keys, _) =
            sink.write_key_64("TFile", &file_name, "", &keys_body.0, keys_body.len())?;
        let nbytes_keys = (sink.pos - seek_keys) as u32;

        // 3. StreamerInfo (TList containing ROOT::RNTuple v2)
        let si_kl = key_len_64("TList", "StreamerInfo", "Doubly linked list");
        debug_assert_eq!(si_kl, 72);
        let si_raw = rntuple_streamer_info(si_kl);
        let si_packed = pack(&si_raw, compression, COMPRESS_ABOVE);
        let (seek_info, _) = sink.write_key_64(
            "TList",
            "StreamerInfo",
            "Doubly linked list",
            &si_packed,
            si_raw.len(),
        )?;
        let nbytes_info = (sink.pos - seek_info) as u32;

        // 4. FreeSegments (choose 32-bit vs 64-bit TFile layout based on final file size)
        let seek_free = sink.pos;
        let free_kl = key_len_64("TFile", &file_name, "");
        let large = seek_free + free_kl as u64 + 10 >= START_BIG_FILE;
        let mut free_body = BeBuf::default();
        if large {
            let end = seek_free + free_kl as u64 + 18;
            free_body
                .i16(1001)
                .i64(end as i64)
                .i64((end + START_BIG_FILE) as i64);
        } else {
            let end = seek_free + free_kl as u64 + 10;
            free_body.i16(1).i32(end as i32).i32(START_BIG_FILE as i32);
        }
        sink.write_key_64("TFile", &file_name, "", &free_body.0, free_body.len())?;
        let end = sink.pos;
        let nbytes_free = (end - seek_free) as u32;

        // 5. Rewrite top TFile key + TDirectory record at offset BEGIN (100)
        sink.writer.seek(SeekFrom::Start(BEGIN as u64))?;
        let top_key = key_header_64(
            (top_kl + top_rec) as i32,
            top_rec as i32,
            BEGIN as u64,
            0,
            "TFile",
            &file_name,
            "",
            dt,
        );
        let mut top_body = BeBuf::default();
        top_body.tstring(&file_name).tstring("");
        if large {
            top_body
                .i16(1005)
                .u32(dt)
                .u32(dt)
                .i32(nbytes_keys as i32)
                .i32(nbytes_name as i32)
                .i64(BEGIN as i64)
                .i64(0)
                .i64(seek_keys as i64)
                .u16(1)
                .bytes(&uuid);
        } else {
            top_body
                .i16(5)
                .u32(dt)
                .u32(dt)
                .i32(nbytes_keys as i32)
                .i32(nbytes_name as i32)
                .i32(BEGIN as i32)
                .i32(0)
                .i32(seek_keys as i32)
                .u16(1)
                .bytes(&uuid)
                .i32(0)
                .i32(0)
                .i32(0);
        }
        debug_assert_eq!(top_body.len(), top_rec);
        sink.writer.write_all(&top_key)?;
        sink.writer.write_all(&top_body.0)?;

        // 6. Rewrite 100-byte TFile header at offset 0
        sink.writer.seek(SeekFrom::Start(0))?;
        let mut hdr = BeBuf::default();
        if large {
            hdr.bytes(b"root")
                .i32(FILE_VERSION + BIG_FILE_OFFSET)
                .i32(BEGIN as i32)
                .i64(end as i64)
                .i64(seek_free as i64)
                .i32(nbytes_free as i32)
                .i32(1)
                .i32(nbytes_name as i32)
                .u8(8)
                .i32(compress_setting)
                .i64(seek_info as i64)
                .i32(nbytes_info as i32)
                .u16(1)
                .bytes(&uuid);
        } else {
            hdr.bytes(b"root")
                .i32(FILE_VERSION)
                .i32(BEGIN as i32)
                .i32(end as i32)
                .i32(seek_free as i32)
                .i32(nbytes_free as i32)
                .i32(1)
                .i32(nbytes_name as i32)
                .u8(4)
                .i32(compress_setting)
                .i32(seek_info as i32)
                .i32(nbytes_info as i32)
                .u16(1)
                .bytes(&uuid);
        }
        let mut padded = [0u8; BEGIN];
        padded[..hdr.len()].copy_from_slice(&hdr.0);
        sink.writer.write_all(&padded)?;
        sink.writer.flush()?;
        Ok(sink.writer)
    }
}

fn check_key_64(class: &str, name: &str, title: &str) -> Result<(), WriteError> {
    if key_len_64(class, name, title) > i16::MAX as usize {
        return Err(WriteError::Invalid(format!(
            "{class} {name:?}: key header exceeds 16-bit fKeylen limit"
        )));
    }
    Ok(())
}

/// `TDatime` of a UTC Unix timestamp (years 1995..=2058).
fn datime(secs: u64) -> Result<u32, WriteError> {
    let secs = secs as i64;
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    if !(1995..=2058).contains(&year) {
        return Err(WriteError::Invalid(format!(
            "time {secs} falls in {year}; a TDatime holds the years 1995 to 2058"
        )));
    }
    Ok((((year - 1995) << 26)
        | (month << 22)
        | (day << 17)
        | ((rem / 3600) << 12)
        | ((rem % 3600 / 60) << 6)
        | (rem % 60)) as u32)
}

/// A random version-4 UUID from the standard library's randomly keyed hasher.
fn random_uuid() -> [u8; 16] {
    use std::hash::{BuildHasher, Hasher};
    let mut uuid = [0u8; 16];
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    for (i, half) in uuid.chunks_mut(8).enumerate() {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u128(nanos);
        h.write_usize(i);
        half.copy_from_slice(&h.finish().to_be_bytes());
    }
    uuid[6] = (uuid[6] & 0x0f) | 0x40;
    uuid[8] = (uuid[8] & 0x3f) | 0x80;
    uuid
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_index_offset_is_atomic_on_u32_limit_and_overflow() {
        let mut col = ColumnBuffer::new(
            CompiledColumn {
                column_type: ColumnType::Index32,
                bits: 32,
                field: 0,
            },
            64,
        );
        col.cluster_offset = u32::MAX as u64 - 2;
        assert!(matches!(
            push_index_offset(&mut col, 5, "v"),
            Err(WriteError::Invalid(_))
        ));
        assert_eq!(
            col.cluster_offset,
            u32::MAX as u64 - 2,
            "cluster_offset must remain unchanged on error"
        );
        assert_eq!(col.len(), 0);

        // Exact boundary u32::MAX succeeds, then +1 fails without mutating cluster_offset.
        push_index_offset(&mut col, 2, "v").unwrap();
        assert_eq!(col.cluster_offset, u32::MAX as u64);
        assert!(matches!(
            push_index_offset(&mut col, 1, "v"),
            Err(WriteError::Invalid(_))
        ));
        assert_eq!(col.cluster_offset, u32::MAX as u64);
        assert_eq!(col.len(), 1);
    }
}
