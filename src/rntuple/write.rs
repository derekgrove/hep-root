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
use std::io::{BufWriter, Seek, Write};
use std::path::Path;
use std::sync::Arc;

use super::column::{
    compatible, encode_native, integer_range, is_writable, native_kind, packed_len,
    try_each_integer, ColumnType,
};
use super::format::{
    xxh3, Anchor, ClusterRecord, ColumnPages, GroupRecord, Locator, Page, FOOTER, HEADER, PAGE_LIST,
};
use super::read::FieldData;
use super::MAX_FIELD_DEPTH;
use crate::columns::Kind;
use crate::write::buf::Buf;
use crate::write::compress::{pack, Compression, RBlobSink};
use crate::write::record::{key_len_for, RecordWriter};
use crate::write::streaming::{FileWriter, RNTupleAnchor};
use crate::write::{Options, WriteError};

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

/// The entry count of a cluster takes 56 bits in Format 1.0.
const MAX_CLUSTER_ENTRIES: u64 = (1 << 56) - 1;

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

    /// Annotate this field, keeping what it is annotated with unless `set` changes it.
    fn annotated(self, set: impl FnOnce(&mut String, &mut String)) -> FieldSpec {
        let (spec, mut description, mut type_alias) = match self {
            FieldSpec::Annotated {
                spec,
                description,
                type_alias,
            } => (spec, description, type_alias),
            other => (Box::new(other), String::new(), String::new()),
        };
        set(&mut description, &mut type_alias);
        FieldSpec::Annotated {
            spec,
            description,
            type_alias,
        }
    }

    /// Attach a human-readable description string to this field in the RNTuple header.
    pub fn with_description(self, description: impl Into<String>) -> FieldSpec {
        self.annotated(|own, _| *own = description.into())
    }

    /// Attach a C++ `type_alias` (for example `"Double32_t"` or `"std::size_t"`) to this field in
    /// the RNTuple header.
    pub fn with_type_alias(self, type_alias: impl Into<String>) -> FieldSpec {
        self.annotated(|_, own| *own = type_alias.into())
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
        Self::numbered_record("std::pair", vec![first, second])
    }

    /// `std::tuple<items...>` (members `_0`, `_1`, ...).
    pub fn tuple(items: Vec<FieldSpec>) -> FieldSpec {
        Self::numbered_record("std::tuple", items)
    }

    fn numbered_record(template: &str, items: Vec<FieldSpec>) -> FieldSpec {
        let types: Vec<String> = items.iter().map(FieldSpec::cpp_type_name).collect();
        let fields = items.into_iter().enumerate();
        FieldSpec::Record {
            type_name: format!("{template}<{}>", types.join(",")),
            fields: fields.map(|(i, s)| (format!("_{i}"), s)).collect(),
        }
    }

    /// Normalized ROOT 6.38 C++ type name for this field specification.
    pub fn cpp_type_name(&self) -> String {
        // A container of untyped records has no type name either.
        let container = |before: &str, item: &FieldSpec, after: &str| {
            let item = item.cpp_type_name();
            if item.is_empty() {
                item
            } else {
                format!("{before}<{item}{after}>")
            }
        };
        let name = match self {
            FieldSpec::Bool => "bool",
            FieldSpec::Char => "char",
            FieldSpec::Byte => "std::byte",
            FieldSpec::I8 => "std::int8_t",
            FieldSpec::U8 => "std::uint8_t",
            FieldSpec::I16 => "std::int16_t",
            FieldSpec::U16 => "std::uint16_t",
            FieldSpec::I32 => "std::int32_t",
            FieldSpec::U32 => "std::uint32_t",
            FieldSpec::I64 => "std::int64_t",
            FieldSpec::U64 => "std::uint64_t",
            FieldSpec::F32 => "float",
            FieldSpec::F64 => "double",
            FieldSpec::String => "std::string",
            FieldSpec::Vector(item) => return container("std::vector", item, ""),
            FieldSpec::RVec(item) => return container("ROOT::VecOps::RVec", item, ""),
            FieldSpec::Array { size, item } => {
                return container("std::array", item, &format!(",{size}"))
            }
            FieldSpec::Optional(item) => return container("std::optional", item, ""),
            FieldSpec::Record { type_name, .. } => type_name,
            FieldSpec::Encoded { spec, .. } | FieldSpec::Annotated { spec, .. } => {
                return spec.cpp_type_name()
            }
        };
        name.to_string()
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

macro_rules! entry_value_from_number {
    ($($number:ty => $variant:ident),*) => { $(
        impl From<$number> for EntryValue {
            fn from(v: $number) -> Self {
                EntryValue::$variant(v)
            }
        }
    )* };
}
entry_value_from_number!(
    bool => Bool, i8 => I8, u8 => U8, i16 => I16, u16 => U16, i32 => I32, u32 => U32, i64 => I64,
    u64 => U64, f32 => F32, f64 => F64
);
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

impl EntryValue {
    /// An integer or boolean, and the kind of field it belongs to.
    fn integer(&self) -> Option<(Kind, i128)> {
        Some(match *self {
            EntryValue::Bool(v) => (Kind::Bool, v.into()),
            EntryValue::Char(v) | EntryValue::I8(v) => (Kind::I8, v.into()),
            EntryValue::Byte(v) | EntryValue::U8(v) => (Kind::U8, v.into()),
            EntryValue::I16(v) => (Kind::I16, v.into()),
            EntryValue::U16(v) => (Kind::U16, v.into()),
            EntryValue::I32(v) => (Kind::I32, v.into()),
            EntryValue::U32(v) => (Kind::U32, v.into()),
            EntryValue::I64(v) => (Kind::I64, v.into()),
            EntryValue::U64(v) => (Kind::U64, v.into()),
            _ => return None,
        })
    }
}

// ---------------------------------------------------------------------------
// Internal compiled schema
// ---------------------------------------------------------------------------

/// What a field holds: the columns of its own values (`column`, or `index` for the ends of variable-length ones), and
/// its subfields.
#[derive(Debug)]
enum Node {
    Leaf {
        column: usize,
        kind: Kind,
        is_byte: bool,
        is_char: bool,
    },
    String {
        index: usize,
        chars: usize,
    },
    Collection {
        index: usize,
        item: usize,
    },
    Optional {
        index: usize,
        item: usize,
    },
    Array {
        size: usize,
        item: usize,
    },
    Record {
        members: Vec<usize>,
    },
}

#[derive(Debug)]
struct CompiledField {
    /// The field itself for a top-level field.
    parent: u32,
    name: String,
    type_name: String,
    type_alias: String,
    description: String,
    node: Node,
}

#[derive(Debug, Clone)]
struct CompiledColumn {
    column_type: ColumnType,
    bits: u16,
    field: u32,
}

#[derive(Debug)]
struct CompiledSchema {
    description: String,
    fields: Vec<CompiledField>,
    columns: Vec<CompiledColumn>,
    top_fields: Vec<usize>,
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

impl CompiledSchema {
    fn compile(schema: &RNTupleSchema) -> Result<Self, WriteError> {
        let mut out = CompiledSchema {
            description: schema.description.clone(),
            fields: Vec::new(),
            columns: Vec::new(),
            top_fields: Vec::new(),
        };
        out.top_fields = out.compile_fields(&schema.fields, None, 1, |name| {
            format!("duplicate top-level RNTuple field {name:?}")
        })?;
        Ok(out)
    }

    /// Compile the top-level fields or the members of a record, whose names must differ.
    fn compile_fields(
        &mut self,
        fields: &[(String, FieldSpec)],
        parent: Option<u32>,
        depth: usize,
        duplicate: impl Fn(&str) -> String,
    ) -> Result<Vec<usize>, WriteError> {
        let mut seen = HashSet::new();
        let mut ids = Vec::with_capacity(fields.len());
        for (name, spec) in fields {
            check_rntuple_identifier("RNTuple field", name)?;
            if !seen.insert(name.as_str()) {
                return Err(WriteError::Invalid(duplicate(name)));
            }
            ids.push(self.compile_field(name, spec, parent, depth)?);
        }
        Ok(ids)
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
        let mut encoding = None;
        let (mut description, mut type_alias) = ("", "");
        loop {
            match spec {
                FieldSpec::Encoded {
                    spec: inner,
                    encoding: own,
                } => {
                    if encoding.replace(*own).is_some() {
                        return Err(WriteError::Invalid(format!(
                            "RNTuple field {name:?}: nested FieldSpec::Encoded is not supported"
                        )));
                    }
                    spec = inner;
                }
                // The outermost annotation counts.
                FieldSpec::Annotated {
                    spec: inner,
                    description: own_description,
                    type_alias: own_alias,
                } => {
                    if description.is_empty() {
                        description = own_description;
                    }
                    if type_alias.is_empty() {
                        type_alias = own_alias;
                    }
                    spec = inner;
                }
                _ => break,
            }
        }
        let id = self.fields.len();
        let field =
            u32::try_from(id).map_err(|_| WriteError::Invalid("too many RNTuple fields".into()))?;
        // The subfields and columns, compiled next, are numbered after it.
        self.fields.push(CompiledField {
            parent: parent.unwrap_or(field),
            name: name.to_string(),
            type_name: spec.cpp_type_name(),
            type_alias: type_alias.to_string(),
            description: description.to_string(),
            node: Node::Record {
                members: Vec::new(),
            },
        });
        self.fields[id].node =
            self.compile_node(name, spec, encoding.unwrap_or_default(), field, depth)?;
        Ok(id)
    }

    fn compile_node(
        &mut self,
        name: &str,
        spec: &FieldSpec,
        encoding: ColumnEncoding,
        field: u32,
        depth: usize,
    ) -> Result<Node, WriteError> {
        let refuse = |why: String| Err(WriteError::Invalid(format!("field {name:?}{why}")));
        let without_column = encoding == ColumnEncoding::Default;
        Ok(match spec {
            FieldSpec::String => Node::String {
                index: self.push_index_column(name, field, encoding)?,
                chars: self.push_column(field, ColumnType::Char)?,
            },
            FieldSpec::Vector(item) | FieldSpec::RVec(item) => Node::Collection {
                index: self.push_index_column(name, field, encoding)?,
                item: self.compile_field("_0", item, Some(field), depth + 1)?,
            },
            FieldSpec::Optional(item) => {
                if item.cpp_type_name().is_empty() {
                    return refuse(
                        ": Optional requires a typed item (non-empty C++ type_name)".into(),
                    );
                }
                Node::Optional {
                    index: self.push_index_column(name, field, encoding)?,
                    item: self.compile_field("_0", item, Some(field), depth + 1)?,
                }
            }
            FieldSpec::Array { .. } if !without_column => {
                return refuse(
                    ": Array has no column of its own; apply ColumnEncoding to its item FieldSpec"
                        .into(),
                )
            }
            FieldSpec::Array { size: 0, .. } => {
                return refuse(": Array size must be at least 1".into())
            }
            FieldSpec::Array { size, item } => Node::Array {
                size: *size,
                item: self.compile_field("_0", item, Some(field), depth + 1)?,
            },
            FieldSpec::Record { .. } if !without_column => return refuse(
                ": Record has no column of its own; apply ColumnEncoding to its member FieldSpecs"
                    .into(),
            ),
            FieldSpec::Record { fields, .. } => Node::Record {
                members: self.compile_fields(fields, Some(field), depth + 1, |member| {
                    format!("field {name:?}: duplicate record member {member:?}")
                })?,
            },
            number => {
                let (kind, is_byte, is_char, split, plain) =
                    leaf_info(number).expect("only numbers are left");
                let column_type = match encoding {
                    ColumnEncoding::Default => split,
                    ColumnEncoding::Plain => plain,
                    ColumnEncoding::Explicit(own) => {
                        if !is_writable(own) || !compatible(kind, is_byte, own) {
                            return refuse(format!(
                                " ({}): column type {own:?} is not compatible or writable",
                                number.cpp_type_name()
                            ));
                        }
                        own
                    }
                };
                Node::Leaf {
                    column: self.push_column(field, column_type)?,
                    kind,
                    is_byte,
                    is_char,
                }
            }
        })
    }

    fn push_index_column(
        &mut self,
        name: &str,
        field: u32,
        encoding: ColumnEncoding,
    ) -> Result<usize, WriteError> {
        let column_type = match encoding {
            ColumnEncoding::Default => ColumnType::SplitIndex64,
            ColumnEncoding::Plain => ColumnType::Index64,
            ColumnEncoding::Explicit(own) => own,
        };
        if !column_type.is_index() {
            return Err(WriteError::Invalid(format!(
                "field {name:?}: column type {column_type:?} is not an index column (expected Index32, Index64, SplitIndex32, or SplitIndex64)"
            )));
        }
        self.push_column(field, column_type)
    }

    fn push_column(&mut self, field: u32, column_type: ColumnType) -> Result<usize, WriteError> {
        let bits = column_type.fixed_bits().ok_or_else(|| {
            WriteError::Invalid(format!(
                "column type {column_type:?} does not have a fixed bit width"
            ))
        })?;
        self.columns.push(CompiledColumn {
            column_type,
            bits,
            field,
        });
        Ok(self.columns.len() - 1)
    }
}

// ---------------------------------------------------------------------------
// Envelopes and the anchor
// ---------------------------------------------------------------------------

/// A little-endian output buffer with the frames of the RNTuple format.
#[derive(Default)]
struct LeBuf(Vec<u8>);

impl LeBuf {
    fn u16(&mut self, v: u16) -> &mut Self {
        self.bytes(&v.to_le_bytes())
    }
    fn u32(&mut self, v: u32) -> &mut Self {
        self.bytes(&v.to_le_bytes())
    }
    fn i32(&mut self, v: i32) -> &mut Self {
        self.bytes(&v.to_le_bytes())
    }
    fn u64(&mut self, v: u64) -> &mut Self {
        self.bytes(&v.to_le_bytes())
    }
    fn i64(&mut self, v: i64) -> &mut Self {
        self.bytes(&v.to_le_bytes())
    }
    fn bytes(&mut self, b: &[u8]) -> &mut Self {
        self.0.extend_from_slice(b);
        self
    }
    fn string(&mut self, s: &str) -> &mut Self {
        self.u32(s.len() as u32).bytes(s.as_bytes())
    }
    /// A frame: its size, which `sign` makes negative for a list, then what `body` writes.
    fn frame(&mut self, sign: i64, body: impl FnOnce(&mut LeBuf)) -> &mut Self {
        let start = self.0.len();
        self.i64(0);
        body(self);
        let size = sign * (self.0.len() - start) as i64;
        self.0[start..start + 8].copy_from_slice(&size.to_le_bytes());
        self
    }
    fn record(&mut self, body: impl FnOnce(&mut LeBuf)) -> &mut Self {
        self.frame(1, body)
    }
    fn list<T>(&mut self, items: &[T], mut item: impl FnMut(&mut LeBuf, &T)) -> &mut Self {
        self.list_and(items, &mut item, |_| {})
    }
    /// A list with something behind its items.
    fn list_and<T>(
        &mut self,
        items: &[T],
        mut item: impl FnMut(&mut LeBuf, &T),
        after: impl FnOnce(&mut LeBuf),
    ) -> &mut Self {
        self.frame(-1, |w| {
            w.u32(items.len() as u32);
            items.iter().for_each(|it| item(w, it));
            after(w);
        })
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

const NOTHING: &[()] = &[];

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
    w.list(&schema.fields, |w, f| {
        let (structure, repetitions) = match f.node {
            Node::Leaf { .. } | Node::String { .. } => (0, 0),
            Node::Array { size, .. } => (0, size as u64),
            Node::Collection { .. } | Node::Optional { .. } => (1, 0),
            Node::Record { .. } => (2, 0),
        };
        w.record(|w| {
            w.u32(0).u32(0).u32(f.parent).u16(structure);
            w.u16(u16::from(repetitions > 0)); // flag 0x01: a repetitive field
            w.string(&f.name)
                .string(&f.type_name)
                .string(&f.type_alias)
                .string(&f.description);
            if repetitions > 0 {
                w.u64(repetitions);
            }
        });
    });
    w.list(&schema.columns, |w, c| {
        w.record(|w| {
            let code = c.column_type.code();
            w.u16(code).u16(c.bits).u32(c.field).u16(0).u16(0);
        });
    });
    w.list(NOTHING, |_, _| {}); // alias columns
    w.list(NOTHING, |_, _| {}); // extra type information
    w.finish_envelope(HEADER)
}

fn encode_page_list(
    header_checksum: u64,
    clusters: &[ClusterRecord],
) -> Result<Vec<u8>, WriteError> {
    let mut w = LeBuf::default();
    w.u64(header_checksum);
    w.list(clusters, |w, c| {
        w.record(|w| {
            w.u64(c.first_entry).u64(c.entries);
        });
    });
    w.list(clusters, |w, cluster| {
        w.list(&cluster.columns, |w, column| {
            let page = |w: &mut LeBuf, page: &Page| {
                let elements = page.elements as i32;
                w.i32(if page.checksum { -elements } else { elements })
                    .locator(page.locator);
            };
            w.list_and(&column.pages, page, |w| {
                w.u64(column.first_element.expect("no column is suppressed"))
                    .u32(column.compression);
            });
        });
    });
    Ok(w.finish_envelope(PAGE_LIST)?.0)
}

fn encode_footer(header_checksum: u64, groups: &[GroupRecord]) -> Result<Vec<u8>, WriteError> {
    let mut w = LeBuf::default();
    w.u64(0); // feature flags: none
    w.u64(header_checksum);
    // An empty schema extension: four empty lists, matching ROOT 6.38.
    w.record(|w| {
        for _ in 0..4 {
            w.list(NOTHING, |_, _| {});
        }
    });
    w.list(groups, |w, g| {
        w.record(|w| {
            w.u64(g.min_entry)
                .u64(g.entry_span)
                .u32(g.clusters)
                .u64(g.page_list_length)
                .locator(g.page_list);
        });
    });
    Ok(w.finish_envelope(FOOTER)?.0)
}

fn encode_anchor(anchor: &Anchor) -> Vec<u8> {
    let mut b = Buf::default();
    b.versioned(2, |b| {
        for version in anchor.version {
            b.u16(version);
        }
        for word in [
            anchor.seek_header,
            anchor.nbytes_header,
            anchor.len_header,
            anchor.seek_footer,
            anchor.nbytes_footer,
            anchor.len_footer,
            anchor.max_key_size,
        ] {
            b.i64(word as i64);
        }
    });
    let checksum = xxh3(&b.0[6..]);
    b.i64(checksum as i64);
    b.0
}

// ---------------------------------------------------------------------------
// Per-column page buffer
// ---------------------------------------------------------------------------

struct PendingPage {
    column: usize,
    elements: usize,
    column_type: ColumnType,
    native: Vec<u8>,
}

struct ColumnBuffer {
    spec: CompiledColumn,
    /// Bytes an element takes in `bytes`: a bit takes one.
    elem_size: usize,
    page_cap: usize,
    /// The elements not yet in a page.
    bytes: Vec<u8>,
    /// For an index column, the end of the last value in the open cluster.
    cluster_offset: u64,
    cluster_first_element: u64,
    cluster_flushed_bytes: u64,
    /// Elements in the pages written.
    total_elements: u64,
    /// The pages written of the open cluster.
    pages: Vec<Page>,
}

impl ColumnBuffer {
    fn new(spec: CompiledColumn, page_size: usize) -> Self {
        let page_cap = page_size.saturating_mul(8) / spec.bits as usize;
        ColumnBuffer {
            elem_size: spec.bits.div_ceil(8) as usize,
            page_cap: page_cap.clamp(1, i32::MAX as usize),
            spec,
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
    fn cluster_uncompressed_bytes(&self) -> u64 {
        // Only bits take less room in a page than here.
        let buffered = match self.spec.bits {
            1 => self.bytes.len().div_ceil(8),
            _ => self.bytes.len(),
        };
        self.cluster_flushed_bytes.saturating_add(buffered as u64)
    }

    #[inline]
    fn push_integer(&mut self, value: i128) {
        match self.elem_size {
            1 => self.bytes.push(value as u8),
            2 => self.bytes.extend_from_slice(&(value as u16).to_le_bytes()),
            4 => self.bytes.extend_from_slice(&(value as u32).to_le_bytes()),
            _ => self.bytes.extend_from_slice(&(value as u64).to_le_bytes()),
        }
    }

    #[inline]
    fn push_f32(&mut self, value: f32) {
        if self.elem_size == 4 {
            self.bytes.extend_from_slice(&value.to_le_bytes());
        } else {
            self.bytes.extend_from_slice(&(value as f64).to_le_bytes());
        }
    }

    #[inline]
    fn push_f64(&mut self, value: f64) {
        if self.elem_size == 8 {
            self.bytes.extend_from_slice(&value.to_le_bytes());
        } else {
            self.bytes.extend_from_slice(&(value as f32).to_le_bytes());
        }
    }

    /// Move the elements that fill pages, or `all` of them, to `out`.
    fn drain_pages(&mut self, column: usize, all: bool, out: &mut Vec<PendingPage>) {
        let page_bytes = self.page_cap * self.elem_size;
        if self.bytes.is_empty() || !all && self.bytes.len() < page_bytes {
            return;
        }
        let (elem_size, column_type) = (self.elem_size, self.spec.column_type);
        let mut push = |native: Vec<u8>| {
            out.push(PendingPage {
                column,
                elements: native.len() / elem_size,
                column_type,
                native,
            });
        };
        let bytes = std::mem::take(&mut self.bytes);
        if bytes.len() == page_bytes || bytes.len() < page_bytes {
            return push(bytes);
        }
        let whole = bytes.len() / page_bytes * page_bytes;
        let (whole, rest) = bytes.split_at(if all { bytes.len() } else { whole });
        whole
            .chunks(page_bytes)
            .for_each(|page| push(page.to_vec()));
        self.bytes = rest.to_vec();
    }

    /// The pages of the open cluster, which ends here.
    fn take_cluster_column(&mut self, compression: u32) -> ColumnPages {
        let first_element = self.cluster_first_element;
        self.cluster_first_element = self.total_elements;
        self.cluster_offset = 0;
        self.cluster_flushed_bytes = 0;
        ColumnPages {
            first_element: Some(first_element),
            compression,
            pages: std::mem::take(&mut self.pages),
        }
    }
}

// ---------------------------------------------------------------------------
// Generic RNTupleWriter<S: RBlobSink>
// ---------------------------------------------------------------------------

/// Validate the name, the options and the schema; returns the compiled schema and the compression setting.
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
    Ok((CompiledSchema::compile(schema)?, compression_setting))
}

/// Write an envelope, compressed, and return where it is.
fn write_envelope(
    sink: &mut impl RBlobSink,
    envelope: &[u8],
    compression: Compression,
) -> Result<Locator, WriteError> {
    let packed = pack(envelope, compression, 0);
    Ok(Locator {
        offset: sink.write_rblob(&packed, envelope.len())?,
        size: packed.len() as u64,
    })
}

/// Bytes of the checksum that follows a page.
fn checksum_len(checksum: bool) -> usize {
    if checksum {
        8
    } else {
        0
    }
}

fn check_cluster_entries(entries: Option<u64>) -> Result<u64, WriteError> {
    entries
        .filter(|&entries| entries <= MAX_CLUSTER_ENTRIES)
        .ok_or_else(|| {
            WriteError::Invalid("cluster entry count exceeds 56-bit Format 1.0 limit".into())
        })
}

fn checked_total_entries(entries: u64, more: u64) -> Result<u64, WriteError> {
    entries
        .checked_add(more)
        .ok_or_else(|| WriteError::Invalid("total RNTuple entry count overflows u64".into()))
}

fn checked_total_elements(elements: u64, more: u32) -> Result<u64, WriteError> {
    elements
        .checked_add(more.into())
        .ok_or_else(|| WriteError::Invalid("RNTuple column element count overflow".into()))
}

/// Format 1.0 RNTuple writer over any [`RBlobSink`].
#[must_use = "call finish_anchor() to finalize and flush the RNTuple"]
pub(crate) struct RNTupleWriter<S: RBlobSink> {
    sink: S,
    name: String,
    schema: Arc<CompiledSchema>,
    options: RNTupleWriteOptions,
    compression_setting: u32,
    /// The anchor, without the footer.
    anchor: Anchor,
    header_checksum: u64,
    columns: Vec<ColumnBuffer>,
    current_cluster_first_entry: u64,
    cluster_entries_written: u64,
    pending_clusters: Vec<ClusterRecord>,
    committed_groups: Vec<GroupRecord>,
    poisoned: bool,
}

impl<S: RBlobSink> RNTupleWriter<S> {
    pub(crate) fn new(
        mut sink: S,
        name: impl Into<String>,
        schema: RNTupleSchema,
        options: RNTupleWriteOptions,
    ) -> Result<Self, WriteError> {
        let name = name.into();
        let (schema, compression_setting) = validate_writer_inputs(&name, &schema, &options)?;
        let (header, header_checksum) = encode_header(&name, &schema, &options)?;
        let at = write_envelope(&mut sink, &header, options.compression)?;
        let columns = schema.columns.iter().cloned();
        Ok(RNTupleWriter {
            sink,
            name,
            columns: columns
                .map(|column| ColumnBuffer::new(column, options.page_size))
                .collect(),
            schema: Arc::new(schema),
            options,
            compression_setting,
            anchor: Anchor {
                version: [1, 0, 0, 0],
                seek_header: at.offset,
                nbytes_header: at.size,
                len_header: header.len() as u64,
                seek_footer: 0,
                nbytes_footer: 0,
                len_footer: 0,
                max_key_size: MAX_KEY_SIZE,
            },
            header_checksum,
            current_cluster_first_entry: 0,
            cluster_entries_written: 0,
            pending_clusters: Vec::new(),
            committed_groups: Vec::new(),
            poisoned: false,
        })
    }

    fn invalid<T>(&self, why: impl std::fmt::Display) -> Result<T, WriteError> {
        Err(WriteError::Invalid(format!("RNTuple {}: {why}", self.name)))
    }

    fn check_not_poisoned(&self) -> Result<(), WriteError> {
        if self.poisoned {
            return self.invalid("writer is poisoned after an earlier write failure");
        }
        Ok(())
    }

    /// Change the state of the writer with `write`; an error in the middle of that makes the writer unusable.
    fn poisoning(
        &mut self,
        write: impl FnOnce(&mut Self) -> Result<(), WriteError>,
    ) -> Result<(), WriteError> {
        let result = write(self);
        self.poisoned |= result.is_err();
        result
    }

    pub(crate) fn entries(&self) -> u64 {
        self.current_cluster_first_entry + self.cluster_entries_written
    }

    /// The types of the physical columns, in column ID order.
    pub(crate) fn column_types(&self) -> Vec<ColumnType> {
        self.columns.iter().map(|c| c.spec.column_type).collect()
    }

    fn cluster_uncompressed_bytes(&self) -> u64 {
        let bytes = self.columns.iter().map(|c| c.cluster_uncompressed_bytes());
        bytes.fold(0, u64::saturating_add)
    }

    /// Count `entries` just added to the open cluster, and commit it once it is full.
    fn advance(&mut self, entries: u64) -> Result<(), WriteError> {
        self.cluster_entries_written += entries;
        let RNTupleWriteOptions {
            cluster_entries,
            cluster_bytes,
            ..
        } = self.options;
        if cluster_entries > 0 && self.cluster_entries_written >= cluster_entries
            || cluster_bytes > 0 && self.cluster_uncompressed_bytes() >= cluster_bytes as u64
        {
            self.commit_cluster()?;
        }
        Ok(())
    }

    /// Write the pages that are full, or `all` buffered elements, in an order that does not depend on the threads
    /// that encode, compress and checksum them.
    fn flush_pages(&mut self, all: bool) -> Result<(), WriteError> {
        let mut pending = Vec::new();
        for (column, buffer) in self.columns.iter_mut().enumerate() {
            buffer.drain_pages(column, all, &mut pending);
        }
        let RNTupleWriteOptions {
            compression,
            checksums,
            compression_threads,
            ..
        } = self.options;
        while !pending.is_empty() {
            let wave = pending.len().min(MAX_PARALLEL_PAGES_PER_WAVE);
            let wave: Vec<PendingPage> = pending.drain(..wave).collect();
            let lens = wave.iter().map(|page| page.native.len());
            let total_bytes = lens.fold(0, usize::saturating_add);
            let seal = |_, page: PendingPage| -> Result<(usize, SealedPage), WriteError> {
                let raw = encode_native(page.column_type, &page.native, page.elements)
                    .map_err(WriteError::Invalid)?;
                let body = pack(&raw, compression, 0);
                let mut payload = Vec::with_capacity(body.len() + checksum_len(checksums));
                payload.extend_from_slice(&body);
                if checksums {
                    payload.extend_from_slice(&xxh3(&body).to_le_bytes());
                }
                let sealed = SealedPage {
                    elements: page.elements as u32,
                    checksum: checksums,
                    payload,
                    uncompressed_len: raw.len(),
                };
                Ok((page.column, sealed))
            };
            let sealed =
                crate::parallel::try_map_indexed(compression_threads, total_bytes, wave, seal)?;
            for (column, page) in &sealed {
                self.write_page(*column, page)?;
            }
        }
        Ok(())
    }

    /// Write a page of the open cluster.
    fn write_page(&mut self, column: usize, page: &SealedPage) -> Result<(), WriteError> {
        let tail = checksum_len(page.checksum);
        let obj_len = page.uncompressed_len.saturating_add(tail);
        let offset = self.sink.write_rblob(&page.payload, obj_len)?;
        let column = &mut self.columns[column];
        column.pages.push(Page {
            elements: page.elements,
            checksum: page.checksum,
            locator: Locator {
                offset,
                size: (page.payload.len() - tail) as u64,
            },
        });
        column.cluster_flushed_bytes = column
            .cluster_flushed_bytes
            .saturating_add(page.uncompressed_len as u64);
        column.total_elements = checked_total_elements(column.total_elements, page.elements)?;
        Ok(())
    }

    /// Append one entry (one [`EntryValue`] per top-level field, in schema order).
    pub(crate) fn fill(&mut self, values: &[EntryValue]) -> Result<(), WriteError> {
        self.check_not_poisoned()?;
        let top_fields = self.schema.top_fields.len();
        if values.len() != top_fields {
            let got = values.len();
            return self.invalid(format!(
                "got {got} field values, schema has {top_fields} top-level fields"
            ));
        }
        // Validate the entire entry before mutating any column buffer.
        for (&field, value) in self.schema.top_fields.iter().zip(values) {
            validate_entry(&self.schema, field, value)?;
        }
        self.poisoning(|writer| {
            for (&field, value) in writer.schema.top_fields.iter().zip(values) {
                append_entry(&writer.schema, &mut writer.columns, field, value)?;
            }
            writer.flush_pages(false)?;
            writer.advance(1)
        })
    }

    /// Append a columnar batch (one [`FieldData`] per top-level field, all of equal length).
    pub(crate) fn fill_batch(&mut self, columns: &[FieldData]) -> Result<(), WriteError> {
        self.check_not_poisoned()?;
        let schema = Arc::clone(&self.schema);
        let top_fields = &schema.top_fields;
        if columns.len() != top_fields.len() {
            return self.invalid(format!(
                "got {} FieldData columns, schema has {} top-level fields",
                columns.len(),
                top_fields.len()
            ));
        }
        let n = columns.first().map_or(0, FieldData::len);
        let mut batch = Vec::with_capacity(columns.len());
        for (&field, data) in top_fields.iter().zip(columns) {
            if data.len() != n {
                return self.invalid(format!(
                    "FieldData column {} has {} entries, column 0 has {n}",
                    schema.fields[field].name,
                    data.len()
                ));
            }
            batch.push(FieldBatch::new(&schema, field, data)?);
        }
        self.poisoning(|writer| {
            let mut from = 0;
            while from < n {
                let to = from + writer.entries_to_take(&batch, from, n);
                for field in &batch {
                    field.append(&mut writer.columns, from, to)?;
                }
                writer.flush_pages(false)?;
                writer.advance((to - from) as u64)?;
                from = to;
            }
            Ok(())
        })
    }

    /// How many entries of `batch`, from entry `from` of its `n` on, the open cluster takes: up to the one that brings
    /// it to `cluster_entries` entries or `cluster_bytes` bytes.
    fn entries_to_take(&self, batch: &[FieldBatch<'_>], from: usize, n: usize) -> usize {
        let mut most = n - from;
        if self.options.cluster_entries > 0 {
            let written = self.cluster_entries_written;
            let left = self.options.cluster_entries.saturating_sub(written);
            most = most.min(usize::try_from(left).unwrap_or(usize::MAX).max(1));
        }
        if self.options.cluster_bytes == 0 {
            return most;
        }
        let limit = self.options.cluster_bytes as u64;
        let left = limit.saturating_sub(self.cluster_uncompressed_bytes());
        let fill = |entries: usize| {
            let sizes = batch
                .iter()
                .map(|field| field.size(&self.columns, from, from + entries));
            sizes.fold(0, u64::saturating_add) >= left
        };
        if !fill(most) {
            return most;
        }
        let (mut low, mut high) = (1, most);
        while low < high {
            let middle = low + (high - low) / 2;
            if fill(middle) {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        low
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
            return self.invalid(format!(
                "sealed cluster has {} columns, schema has {} physical columns",
                columns.len(),
                self.columns.len()
            ));
        }
        if entries == 0 {
            if columns.iter().any(|c| !c.pages.is_empty()) {
                return self.invalid("0-entry sealed cluster cannot contain pages");
            }
            return Ok(());
        }
        check_cluster_entries(Some(entries))?;
        // Validate all sealed pages and element/entry counts before mutating state.
        let buffered = self.cluster_entries_written;
        let first_entry = checked_total_entries(self.current_cluster_first_entry, buffered)?;
        checked_total_entries(first_entry, entries)?;
        for (c, (buffer, column)) in self.columns.iter().zip(columns).enumerate() {
            let mut elements = buffer.total_elements.saturating_add(buffer.len() as u64);
            for (p, page) in column.pages.iter().enumerate() {
                let len = page.payload.len();
                let why = if page.elements == 0 || page.elements > i32::MAX as u32 {
                    format!("has invalid element count {}", page.elements)
                } else if len < checksum_len(page.checksum) {
                    format!("claims checksum but payload is {len} bytes")
                } else if len as u64 > MAX_KEY_SIZE {
                    format!("payload of {len} bytes exceeds single-key limit ({MAX_KEY_SIZE})")
                } else {
                    elements = checked_total_elements(elements, page.elements)?;
                    continue;
                };
                return self.invalid(format!("sealed column {c} page {p} {why}"));
            }
        }

        // Flush any currently open buffered entries as their own cluster first.
        self.commit_cluster()?;
        self.poisoning(|writer| {
            for (column, sealed) in columns.iter().enumerate() {
                for page in &sealed.pages {
                    writer.write_page(column, page)?;
                }
            }
            writer.close_cluster(entries, columns.iter().map(|column| column.compression))
        })
    }

    /// Advance entry/cluster counters for an empty-schema (`0`-field) RNTuple in `O(clusters)` time,
    /// bounding the number of clusters to prevent hang/OOM on hostile entry counts with no backing data.
    pub(crate) fn fill_empty(&mut self, mut count: u64) -> Result<(), WriteError> {
        const MAX_EMPTY_CLUSTERS: usize = 16_384;
        self.check_not_poisoned()?;
        let top_fields = self.schema.top_fields.len();
        if top_fields > 0 {
            return self.invalid(format!(
                "fill_empty requires an empty schema, found {top_fields} top-level fields"
            ));
        }
        let cluster_entries = match self.options.cluster_entries {
            0 => u64::MAX,
            entries => entries,
        };
        let clusters = usize::try_from(count.div_ceil(cluster_entries)).unwrap_or(usize::MAX);
        if self.pending_clusters.len().saturating_add(clusters) > MAX_EMPTY_CLUSTERS {
            return self.invalid(format!(
                "empty-schema cluster count exceeds bound ({MAX_EMPTY_CLUSTERS})"
            ));
        }
        self.poisoning(|writer| {
            while count > 0 {
                let written = writer.cluster_entries_written;
                let take = count.min(cluster_entries.saturating_sub(written).max(1));
                check_cluster_entries(written.checked_add(take))?;
                writer.advance(take)?;
                count -= take;
            }
            Ok(())
        })
    }

    /// Flush all buffered pages and close the current cluster (no-op if no entries were filled since the last commit).
    pub(crate) fn commit_cluster(&mut self) -> Result<(), WriteError> {
        self.check_not_poisoned()?;
        if self.cluster_entries_written == 0 {
            return Ok(());
        }
        let entries = check_cluster_entries(Some(self.cluster_entries_written))?;
        self.poisoning(|writer| {
            writer.flush_pages(true)?;
            writer.close_cluster(entries, std::iter::repeat(writer.compression_setting))?;
            writer.cluster_entries_written = 0;
            Ok(())
        })
    }

    /// End the open cluster of `entries`, whose pages are written, given each column's compression setting.
    fn close_cluster(
        &mut self,
        entries: u64,
        compression: impl Iterator<Item = u32>,
    ) -> Result<(), WriteError> {
        let columns = self.columns.iter_mut().zip(compression);
        let first_entry = self.current_cluster_first_entry;
        self.pending_clusters.push(ClusterRecord {
            first_entry,
            entries,
            columns: columns
                .map(|(column, compression)| column.take_cluster_column(compression))
                .collect(),
        });
        self.current_cluster_first_entry = checked_total_entries(first_entry, entries)?;
        Ok(())
    }

    /// Commit any open cluster and write a page list envelope for all pending clusters as one cluster group (no-op if
    /// no uncommitted clusters exist).
    pub(crate) fn commit_cluster_group(&mut self) -> Result<(), WriteError> {
        self.commit_cluster()?;
        if self.pending_clusters.is_empty() {
            return Ok(());
        }
        self.poisoning(|writer| {
            let clusters = std::mem::take(&mut writer.pending_clusters);
            let page_list = encode_page_list(writer.header_checksum, &clusters)?;
            writer.committed_groups.push(GroupRecord {
                min_entry: clusters[0].first_entry,
                entry_span: clusters.iter().map(|c| c.entries).sum(),
                clusters: u32::try_from(clusters.len())
                    .map_err(|_| WriteError::Invalid("too many clusters in one group".into()))?,
                page_list_length: page_list.len() as u64,
                page_list: write_envelope(
                    &mut writer.sink,
                    &page_list,
                    writer.options.compression,
                )?,
            });
            Ok(())
        })
    }

    /// Commit any remaining cluster/group, write the footer envelope, and return `(anchor_object_bytes, sink)`.
    pub(crate) fn finish_anchor(mut self) -> Result<(Vec<u8>, S), WriteError> {
        self.commit_cluster_group()?;
        let footer = encode_footer(self.header_checksum, &self.committed_groups)?;
        let at = write_envelope(&mut self.sink, &footer, self.options.compression)?;
        let anchor = encode_anchor(&Anchor {
            seek_footer: at.offset,
            nbytes_footer: at.size,
            len_footer: footer.len() as u64,
            ..self.anchor
        });
        Ok((anchor, self.sink))
    }
}

// ---------------------------------------------------------------------------
// Values into columns
// ---------------------------------------------------------------------------

fn check_integer(column: ColumnType, value: i128, field: &str) -> Result<(), WriteError> {
    let why = match native_kind(column).and_then(integer_range) {
        Some((min, max)) if (min..=max).contains(&value) => return Ok(()),
        Some(_) => format!("value {value} is out of range for {column:?} column"),
        None => format!("column type {column:?} does not accept integer values"),
    };
    Err(WriteError::Invalid(format!("field {field:?}: {why}")))
}

/// Refuse a double that a column of floats would not hold as the same class of number.
fn check_double(column: ColumnType, value: f64, field: &str) -> Result<(), WriteError> {
    if native_kind(column) == Some(Kind::F32) && (value as f32).classify() != value.classify() {
        return Err(WriteError::Invalid(format!(
            "field {field:?}: double {value:e} cannot be narrowed to {column:?}"
        )));
    }
    Ok(())
}

fn validate_entry(
    schema: &CompiledSchema,
    field: usize,
    value: &EntryValue,
) -> Result<(), WriteError> {
    let f = &schema.fields[field];
    let expected = match (&f.node, value) {
        (
            Node::Leaf {
                column,
                kind,
                is_byte,
                is_char,
            },
            _,
        ) => {
            let column = schema.columns[*column].column_type;
            let accepted = match value {
                EntryValue::F32(_) if *kind == Kind::F32 => return Ok(()),
                EntryValue::F64(double) if *kind == Kind::F64 => {
                    return check_double(column, *double, &f.name)
                }
                EntryValue::Byte(_) => *is_byte,
                EntryValue::Char(_) => *is_char,
                _ => true,
            };
            match value.integer() {
                Some((held, integer)) if held == *kind && accepted => {
                    // Nothing to check for a column of the field's own kind.
                    if native_kind(column) == Some(held) {
                        return Ok(());
                    }
                    return check_integer(column, integer, &f.name);
                }
                _ => format!("unexpected value {value:?}"),
            }
        }
        (Node::String { .. }, EntryValue::String(_))
        | (Node::Optional { .. }, EntryValue::Option(None)) => return Ok(()),
        (Node::Optional { item, .. }, EntryValue::Option(Some(value))) => {
            return validate_entry(schema, *item, value)
        }
        (Node::Array { size, .. }, EntryValue::List(items)) if items.len() != *size => {
            format!("got {} array elements, expected {size}", items.len())
        }
        (Node::Collection { item, .. } | Node::Array { item, .. }, EntryValue::List(items)) => {
            let mut items = items.iter();
            return items.try_for_each(|value| validate_entry(schema, *item, value));
        }
        (Node::Record { members }, EntryValue::Record(values)) => {
            if values.len() == members.len() {
                let mut members = members.iter().zip(values);
                return members.try_for_each(|(&id, value)| validate_entry(schema, id, value));
            }
            let got = values.len();
            format!("got {got} record members, expected {}", members.len())
        }
        (Node::String { .. }, _) => "expected EntryValue::String".into(),
        (Node::Collection { .. }, _) => "expected EntryValue::List".into(),
        (Node::Optional { .. }, _) => "expected EntryValue::Option".into(),
        (Node::Array { size, .. }, _) => format!("expected EntryValue::List of length {size}"),
        (Node::Record { .. }, _) => "expected EntryValue::Record".into(),
    };
    Err(WriteError::Invalid(format!(
        "field {:?} ({}): {expected}",
        f.name, f.type_name
    )))
}

fn push_index_offset(col: &mut ColumnBuffer, count: u64, field: &str) -> Result<(), WriteError> {
    let end = col
        .cluster_offset
        .checked_add(count)
        .ok_or_else(|| WriteError::Invalid(format!("field {field:?}: cluster offset overflow")))?;
    if col.elem_size == 4 && end > u32::MAX as u64 {
        return Err(WriteError::Invalid(format!(
            "field {field:?}: cluster offset {end} exceeds 32-bit index column limit",
        )));
    }
    col.cluster_offset = end;
    col.push_integer(end.into());
    Ok(())
}

/// Append a value that [`validate_entry`] accepts.
fn append_entry(
    schema: &CompiledSchema,
    columns: &mut [ColumnBuffer],
    field: usize,
    value: &EntryValue,
) -> Result<(), WriteError> {
    let f = &schema.fields[field];
    match (&f.node, value) {
        (Node::Leaf { column, .. }, EntryValue::F32(value)) => columns[*column].push_f32(*value),
        (Node::Leaf { column, .. }, EntryValue::F64(value)) => columns[*column].push_f64(*value),
        (Node::Leaf { column, .. }, _) => {
            let (_, integer) = value.integer().expect("a number");
            columns[*column].push_integer(integer);
        }
        (Node::String { index, chars }, EntryValue::String(s)) => {
            push_index_offset(&mut columns[*index], s.len() as u64, &f.name)?;
            columns[*chars].bytes.extend_from_slice(s.as_bytes());
        }
        (Node::Collection { index, item }, EntryValue::List(items)) => {
            push_index_offset(&mut columns[*index], items.len() as u64, &f.name)?;
            for value in items {
                append_entry(schema, columns, *item, value)?;
            }
        }
        (Node::Optional { index, item }, EntryValue::Option(value)) => {
            push_index_offset(&mut columns[*index], value.is_some().into(), &f.name)?;
            if let Some(value) = value {
                append_entry(schema, columns, *item, value)?;
            }
        }
        (Node::Array { item, .. }, EntryValue::List(items)) => {
            for value in items {
                append_entry(schema, columns, *item, value)?;
            }
        }
        (Node::Record { members }, EntryValue::Record(values)) => {
            for (&member, value) in members.iter().zip(values) {
                append_entry(schema, columns, member, value)?;
            }
        }
        _ => unreachable!("the value was checked against the schema"),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Batches into columns
// ---------------------------------------------------------------------------

fn validate_offsets(
    offsets: &[u64],
    max_items: usize,
    exact_end: bool,
    field: &str,
) -> Result<(), WriteError> {
    let refuse = |why: String| {
        Err(WriteError::Invalid(format!(
            "field {field:?}: FieldData {why}"
        )))
    };
    let (Some(&first), Some(&last)) = (offsets.first(), offsets.last()) else {
        return refuse("offsets cannot be empty".into());
    };
    if first != 0 {
        return refuse(format!("offsets must start at 0, got {first}"));
    }
    if let Some(w) = offsets.windows(2).find(|w| w[1] < w[0]) {
        return refuse(format!("offsets decrease ({} then {})", w[0], w[1]));
    }
    if exact_end && last != max_items as u64 {
        return refuse(format!(
            "final offset {last} does not match item count {max_items}"
        ));
    }
    if last > max_items as u64 {
        return refuse(format!(
            "final offset {last} exceeds byte buffer length {max_items}"
        ));
    }
    Ok(())
}

/// The index column of a field.
struct IndexColumn<'a> {
    column: usize,
    field: &'a str,
}

impl IndexColumn<'_> {
    /// Append the ends of values that hold `counts` items.
    fn append(
        &self,
        columns: &mut [ColumnBuffer],
        mut counts: impl Iterator<Item = u64>,
    ) -> Result<(), WriteError> {
        let column = &mut columns[self.column];
        counts.try_for_each(|count| push_index_offset(column, count, self.field))
    }
}

/// The data of one field and its subfields, checked against the schema, and the columns it goes to.
enum FieldBatch<'a> {
    Values {
        column: usize,
        kind: Kind,
        bytes: &'a [u8],
    },
    Strings {
        index: IndexColumn<'a>,
        chars: usize,
        offsets: &'a [u64],
        bytes: &'a [u8],
    },
    Collection {
        index: IndexColumn<'a>,
        offsets: &'a [u64],
        items: Box<FieldBatch<'a>>,
    },
    Optional {
        index: IndexColumn<'a>,
        /// How many of the values before each one, and before the end, are present.
        ranks: Vec<usize>,
        items: Box<FieldBatch<'a>>,
    },
    Array {
        size: usize,
        items: Box<FieldBatch<'a>>,
    },
    Record {
        members: Vec<FieldBatch<'a>>,
    },
}

impl<'a> FieldBatch<'a> {
    fn new(
        schema: &'a CompiledSchema,
        field: usize,
        data: &'a FieldData,
    ) -> Result<Self, WriteError> {
        let f = &schema.fields[field];
        let name = f.name.as_str();
        let refuse = |why: String| Err(WriteError::Invalid(format!("field {name:?}{why}")));
        let index = |&column: &usize| IndexColumn {
            column,
            field: name,
        };
        let items_of = |item: &usize, items| Self::new(schema, *item, items).map(Box::new);
        Ok(match (&f.node, data) {
            (Node::Leaf { column, kind, .. }, FieldData::Values(values)) => {
                let (held, bytes) = (values.kind, &values.bytes);
                if held != *kind {
                    return refuse(format!(
                        " ({}): FieldData::Values has kind {held:?}, expected {kind:?}",
                        f.type_name
                    ));
                }
                if values.counts.is_some() {
                    return refuse(
                        ": FieldData::Values for a scalar field must have counts == None".into(),
                    );
                }
                if bytes.len() % kind.size() != 0 {
                    return refuse(format!(
                        ": FieldData::Values byte length {} is not a multiple of {}",
                        bytes.len(),
                        kind.size()
                    ));
                }
                check_numbers(schema.columns[*column].column_type, *kind, bytes, name)?;
                FieldBatch::Values {
                    column: *column,
                    kind: *kind,
                    bytes,
                }
            }
            (Node::String { index: ends, chars }, FieldData::Strings { offsets, bytes }) => {
                validate_offsets(offsets, bytes.len(), false, name)?;
                FieldBatch::Strings {
                    index: index(ends),
                    chars: *chars,
                    offsets,
                    bytes,
                }
            }
            (Node::Collection { index: ends, item }, FieldData::Collection { offsets, items }) => {
                validate_offsets(offsets, items.len(), true, name)?;
                FieldBatch::Collection {
                    index: index(ends),
                    offsets,
                    items: items_of(item, items)?,
                }
            }
            (Node::Optional { index: ends, item }, FieldData::Optional { valid, items }) => {
                let mut ranks = Vec::with_capacity(valid.len() + 1);
                let mut present = 0;
                ranks.push(present);
                ranks.extend(valid.iter().map(|&valid| {
                    present += usize::from(valid);
                    present
                }));
                if present != items.len() {
                    return refuse(format!(
                        ": FieldData::Optional has {present} valid entries but {} items",
                        items.len()
                    ));
                }
                FieldBatch::Optional {
                    index: index(ends),
                    ranks,
                    items: items_of(item, items)?,
                }
            }
            (Node::Array { size, item }, FieldData::Array { size: held, items }) => {
                if held != size {
                    return refuse(format!(
                        ": FieldData::Array has size {held}, schema expects {size}"
                    ));
                }
                if items.len() % size != 0 {
                    return refuse(format!(
                        ": FieldData::Array item count {} is not a multiple of {size}",
                        items.len()
                    ));
                }
                FieldBatch::Array {
                    size: *size,
                    items: items_of(item, items)?,
                }
            }
            (Node::Record { members }, FieldData::Record { len, fields }) => {
                if fields.len() != members.len() {
                    return refuse(format!(
                        ": FieldData::Record has {} members, schema expects {}",
                        fields.len(),
                        members.len()
                    ));
                }
                let mut batches = Vec::with_capacity(members.len());
                for (&member, (held, data)) in members.iter().zip(fields) {
                    let expected = &schema.fields[member].name;
                    if held != expected {
                        return refuse(format!(
                            ": FieldData::Record member {held:?}, expected {expected:?}"
                        ));
                    }
                    if data.len() != *len {
                        return refuse(format!(
                            ".{held}: FieldData length {} differs from record length {len}",
                            data.len()
                        ));
                    }
                    batches.push(Self::new(schema, member, data)?);
                }
                FieldBatch::Record { members: batches }
            }
            _ => {
                return refuse(format!(
                    " ({}): incompatible FieldData variant",
                    f.type_name
                ))
            }
        })
    }

    /// The bytes that values `from..to` take in the pages of `columns`, uncompressed.
    fn size(&self, columns: &[ColumnBuffer], from: usize, to: usize) -> u64 {
        if from == to {
            return 0;
        }
        let packed = |column: usize| {
            packed_len((to - from) as u64, columns[column].spec.bits).unwrap_or(u64::MAX)
        };
        let (own, items) = match self {
            FieldBatch::Values { column, .. } => (packed(*column), 0),
            FieldBatch::Strings { index, offsets, .. } => {
                (packed(index.column), offsets[to] - offsets[from])
            }
            FieldBatch::Collection {
                index,
                offsets,
                items,
            } => {
                let (first, end) = (offsets[from] as usize, offsets[to] as usize);
                (packed(index.column), items.size(columns, first, end))
            }
            FieldBatch::Optional {
                index,
                ranks,
                items,
            } => (
                packed(index.column),
                items.size(columns, ranks[from], ranks[to]),
            ),
            FieldBatch::Array { size, items } => (0, items.size(columns, from * size, to * size)),
            FieldBatch::Record { members } => {
                let sizes = members.iter().map(|member| member.size(columns, from, to));
                (0, sizes.fold(0, u64::saturating_add))
            }
        };
        own.saturating_add(items)
    }

    /// Append values `from..to` to `columns`.
    fn append(
        &self,
        columns: &mut [ColumnBuffer],
        from: usize,
        to: usize,
    ) -> Result<(), WriteError> {
        if from == to {
            return Ok(());
        }
        let counts = |offsets: &'a [u64]| offsets[from..=to].windows(2).map(|w| w[1] - w[0]);
        match self {
            FieldBatch::Values {
                column,
                kind,
                bytes,
            } => {
                let bytes = &bytes[from * kind.size()..to * kind.size()];
                append_numbers(&mut columns[*column], *kind, bytes);
                Ok(())
            }
            FieldBatch::Strings {
                index,
                chars,
                offsets,
                bytes,
            } => {
                index.append(columns, counts(offsets))?;
                let bytes = &bytes[offsets[from] as usize..offsets[to] as usize];
                columns[*chars].bytes.extend_from_slice(bytes);
                Ok(())
            }
            FieldBatch::Collection {
                index,
                offsets,
                items,
            } => {
                index.append(columns, counts(offsets))?;
                items.append(columns, offsets[from] as usize, offsets[to] as usize)
            }
            FieldBatch::Optional {
                index,
                ranks,
                items,
            } => {
                let present = ranks[from..=to].windows(2).map(|w| (w[1] - w[0]) as u64);
                index.append(columns, present)?;
                items.append(columns, ranks[from], ranks[to])
            }
            FieldBatch::Array { size, items } => items.append(columns, from * size, to * size),
            FieldBatch::Record { members } => members
                .iter()
                .try_for_each(|member| member.append(columns, from, to)),
        }
    }
}

/// Refuse numbers of `kind` that `column` does not hold.
fn check_numbers(
    column: ColumnType,
    kind: Kind,
    bytes: &[u8],
    field: &str,
) -> Result<(), WriteError> {
    let held = native_kind(column);
    match (integer_range(kind), held.and_then(integer_range)) {
        // A boolean is stored as 0 or 1 whatever its byte holds.
        _ if kind == Kind::Bool || kind == Kind::F32 || held == Some(kind) => Ok(()),
        (None, _) => {
            let mut doubles = bytes.chunks_exact(8);
            doubles.try_for_each(|b| {
                let double = f64::from_le_bytes(b.try_into().expect("8 bytes"));
                check_double(column, double, field)
            })
        }
        (Some((min, max)), Some((least, most))) if least <= min && max <= most => Ok(()),
        _ => try_each_integer(kind, bytes, |value| check_integer(column, value, field)),
    }
}

/// Append little-endian numbers of `kind`, which the column holds.
fn append_numbers(column: &mut ColumnBuffer, kind: Kind, bytes: &[u8]) {
    if native_kind(column.spec.column_type) == Some(kind) {
        // The column holds these very bytes.
        column.bytes.extend_from_slice(bytes);
        return;
    }
    column
        .bytes
        .reserve(bytes.len() / kind.size() * column.elem_size);
    match kind {
        Kind::F32 => {
            for b in bytes.chunks_exact(4) {
                column.push_f32(f32::from_le_bytes(b.try_into().expect("4 bytes")));
            }
        }
        Kind::F64 => {
            for b in bytes.chunks_exact(8) {
                column.push_f64(f64::from_le_bytes(b.try_into().expect("8 bytes")));
            }
        }
        Kind::Bool => {
            for &b in bytes {
                column.push_integer(i128::from(b != 0));
            }
        }
        _ => {
            let infallible = try_each_integer(kind, bytes, |value| {
                column.push_integer(value);
                Ok::<_, std::convert::Infallible>(())
            });
            let Ok(()) = infallible;
        }
    }
}

// ---------------------------------------------------------------------------
// A file of one RNTuple
// ---------------------------------------------------------------------------

/// Standalone streaming writer for a ROOT `TFile` containing one Format 1.0 `ROOT::RNTuple`.
///
/// Pages, envelopes, and `RBlob` keys are streamed sequentially to `W`, and on [`finish`](Self::finish) the
/// `ROOT::RNTuple` anchor, `KeysList`, `StreamerInfo`, `FreeSegments`, top `TDirectory`, and 100-byte `TFile` header
/// are finalized (automatically selecting 32-bit or 64-bit `TFile` headers based on final file size).
#[must_use = "call finish() to finalize and flush the ROOT file"]
pub struct RNTupleFileWriter<W: Write + Seek> {
    inner: RNTupleWriter<FileWriter<W>>,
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
        validate_file_inputs(&file_name, &name, &schema, &options)?;
        let file = std::fs::File::create(path)
            .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        Self::new(BufWriter::new(file), file_name, name, schema, options)
    }
}

fn validate_file_inputs(
    file_name: &str,
    name: &str,
    schema: &RNTupleSchema,
    options: &RNTupleWriteOptions,
) -> Result<(), WriteError> {
    for (class, name) in [("TFile", file_name), ("ROOT::RNTuple", name)] {
        if key_len_for(true, class, name, "") > i16::MAX as usize {
            return Err(WriteError::Invalid(format!(
                "{class} {name:?}: key header exceeds 16-bit fKeylen limit"
            )));
        }
    }
    validate_writer_inputs(name, schema, options)?;
    if let Some(time) = options.time {
        crate::write::datime(time)?;
    }
    Ok(())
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
        let (file_name, name) = (file_name.into(), name.into());
        validate_file_inputs(&file_name, &name, &schema, &options)?;
        let file_options = Options {
            compression: options.compression,
            time: options.time,
            uuid: options.uuid,
            ..Options::default()
        };
        let file = FileWriter::for_rntuple(writer, &file_name, &file_options)?;
        let inner = RNTupleWriter::new(file, name, schema, options)?;
        Ok(RNTupleFileWriter { inner })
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
        let name = self.inner.name.clone();
        let (record, mut file) = self.inner.finish_anchor()?;
        let mut anchor = RNTupleAnchor::new(&name, "");
        anchor.record = record;
        file.add_object(0, &anchor)?;
        file.finish()
    }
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
