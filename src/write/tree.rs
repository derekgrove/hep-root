//! `TTree` records and column/branch types: scalar branches (`TBranch` + `TLeaf*`), fixed-size arrays (`x[N]/T`),
//! counted jagged arrays (`x[n]/T`), unsplit numeric `std::vector<T>`, `std::string`, `TString`, and
//! `std::vector<std::string>` (`TBranchElement` v10 + `TLeafElement` v1), across one or many `TBasket`s.

use std::collections::HashMap;

use super::buf::{string_len, Buf, Classes, BYTE_COUNT, MUST_CLEANUP};
use super::record::{Label, StoredObject};
use super::{check_key, check_name, WriteError, MAX_OBJECT_SIZE};
use crate::columns::Kind;

/// `TIOFeatures` written as ROOT does: byte count 7, version 0, its class checksum, no bits set.
const IO_FEATURES_CHECKSUM: u32 = 0x1aa1_2f10;
/// `fMaxBaskets`: the minimum length of the basket arrays ROOT allocates.
const BASKET_ARRAY: usize = 10;
/// The `TNamed` bits ROOT writes on branches (`kDoNotUseBufferMap`).
const BRANCH_BITS: u32 = 0x0040_0000;
/// Default `fEntryOffsetLen` and `TBasket::fNevBufSize` for variable-size branches.
pub(crate) const ENTRY_OFFSET_LEN: i32 = 1000;

/// Schema kind of one `TTree` branch.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum BranchKind {
    /// One scalar numeric or boolean value per entry (`TBranch` + `TLeaf*`).
    Scalar(Kind),
    /// Fixed-length numeric/boolean array per entry, e.g. `x[3]/D` (`TBranch` + `TLeaf*` with `fLen = len`).
    FixedArray { kind: Kind, len: usize },
    /// Variable-length array counted by an earlier integer scalar branch (`I8`, `U8`, `I16`, `U16`, `I32`,
    /// `U32`, `I64`, or `U64`), e.g. `Jet_pt[nJet]/F` (`TBranch` + `TLeaf*` with `fLeafCount` referencing
    /// the counter leaf).
    CountedArray { kind: Kind, counter: String },
    /// Unsplit `std::vector<T>` for any of the 11 numeric/boolean [`Kind`]s (`TBranchElement` + `TLeafElement`).
    Vector(Kind),
    /// Unsplit `std::string` (`TBranchElement` + `TLeafElement`).
    StdString,
    /// Unsplit `TString` (`TBranchElement` + `TLeafElement`).
    TString,
    /// Unsplit `std::vector<std::string>` (`TBranchElement` + `TLeafElement`).
    VectorString,
}

impl BranchKind {
    /// Whether entries vary in byte size and require a `TBasket` entry-offset table.
    pub(crate) fn is_variable(&self) -> bool {
        !matches!(self, BranchKind::Scalar(_) | BranchKind::FixedArray { .. })
    }

    /// Whether this branch is serialized as `TBranchElement` + `TLeafElement` (requiring `streamer_info_ext.bin`).
    pub(crate) fn uses_branch_element(&self) -> bool {
        matches!(
            self,
            BranchKind::Vector(_)
                | BranchKind::StdString
                | BranchKind::TString
                | BranchKind::VectorString
        )
    }

    /// Byte width per entry for fixed-size branch kinds (`Scalar` and `FixedArray`).
    pub(crate) fn fixed_entry_width(&self) -> Option<usize> {
        match *self {
            BranchKind::Scalar(k) => Some(k.size()),
            BranchKind::FixedArray { kind, len } => kind.size().checked_mul(len),
            _ => None,
        }
    }

    /// `TBasket::fNevBufSize` written in basket headers.
    pub(crate) fn basket_nev_buf_size(&self) -> i32 {
        match self.fixed_entry_width() {
            Some(w) => w as i32,
            None => ENTRY_OFFSET_LEN,
        }
    }
}

/// Name and kind of a branch declared for streaming [`super::TreeWriter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchSpec {
    pub name: String,
    pub kind: BranchKind,
}

impl BranchSpec {
    pub fn new(name: impl Into<String>, kind: BranchKind) -> Self {
        BranchSpec {
            name: name.into(),
            kind,
        }
    }
}

/// One column of a tree: scalars, fixed arrays, counted jagged arrays, unsplit `std::vector<T>`, strings, or
/// `std::vector<std::string>`.
///
/// For [`Column::FixedArray`], [`Column::Counted`], and [`Column::Vector`], `values` holds packed little-endian
/// bytes (matching [`crate::Values::bytes`]); use the typed constructors (`fixed_f64`, `counted_f32`, `vec_f32`,
/// etc.) to construct them directly from Rust slices/vectors.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Column {
    /// `Bool_t`, `x/O`.
    Bool(Vec<bool>),
    /// `Char_t`, `x/B`.
    I8(Vec<i8>),
    /// `UChar_t`, `x/b`.
    U8(Vec<u8>),
    /// `Short_t`, `x/S`.
    I16(Vec<i16>),
    /// `UShort_t`, `x/s`.
    U16(Vec<u16>),
    /// `Int_t`, `x/I`.
    I32(Vec<i32>),
    /// `UInt_t`, `x/i`.
    U32(Vec<u32>),
    /// `Long64_t`, `x/L`.
    I64(Vec<i64>),
    /// `ULong64_t`, `x/l`.
    U64(Vec<u64>),
    /// `Float_t`, `x/F`.
    F32(Vec<f32>),
    /// `Double_t`, `x/D`.
    F64(Vec<f64>),
    /// Fixed-size array per entry (`x[len]/T`); `values` holds `entries * len * kind.size()` little-endian bytes.
    FixedArray {
        kind: Kind,
        len: usize,
        values: Vec<u8>,
    },
    /// Variable-size array counted by an earlier integer scalar column (`x[counter]/T`); `values` holds
    /// `counts.iter().sum::<usize>() * kind.size()` little-endian bytes.
    Counted {
        counter: String,
        kind: Kind,
        counts: Vec<usize>,
        values: Vec<u8>,
    },
    /// Unsplit `std::vector<T>`; `values` holds `counts.iter().sum::<usize>() * kind.size()` little-endian bytes.
    Vector {
        kind: Kind,
        counts: Vec<usize>,
        values: Vec<u8>,
    },
    /// Unsplit `std::string`.
    StdString(Vec<String>),
    /// Unsplit `TString`.
    TString(Vec<String>),
    /// Unsplit `std::vector<std::string>`.
    VectorString(Vec<Vec<String>>),
}

/// The length of each row, and all their values packed as little-endian bytes.
fn pack_rows<T: Copy, const N: usize>(
    rows: &[Vec<T>],
    to_le: impl Fn(T) -> [u8; N],
) -> (Vec<usize>, Vec<u8>) {
    let total: usize = rows.iter().map(Vec::len).sum();
    let mut values = Vec::with_capacity(total * N);
    for &x in rows.iter().flatten() {
        values.extend_from_slice(&to_le(x));
    }
    (rows.iter().map(Vec::len).collect(), values)
}

/// The typed constructors of the array columns: one of each shape per element type.
macro_rules! array_constructors {
    ($($kind:ident $t:ty, $to_le:expr => $fixed:ident $counted:ident $vector:ident;)*) => {
        impl Column {
            $(
                pub fn $fixed(len: usize, values: Vec<$t>) -> Self {
                    Column::FixedArray {
                        kind: Kind::$kind,
                        len,
                        values: pack_rows(&[values], $to_le).1,
                    }
                }
            )*
            $(
                pub fn $counted(counter: impl Into<String>, rows: Vec<Vec<$t>>) -> Self {
                    let (counts, values) = pack_rows(&rows, $to_le);
                    Column::Counted {
                        counter: counter.into(),
                        kind: Kind::$kind,
                        counts,
                        values,
                    }
                }
            )*
            $(
                pub fn $vector(rows: Vec<Vec<$t>>) -> Self {
                    let (counts, values) = pack_rows(&rows, $to_le);
                    Column::Vector {
                        kind: Kind::$kind,
                        counts,
                        values,
                    }
                }
            )*
        }
    };
}

array_constructors! {
    Bool bool, |x| [x as u8] => fixed_bool counted_bool vec_bool;
    I8 i8, i8::to_le_bytes => fixed_i8 counted_i8 vec_i8;
    U8 u8, u8::to_le_bytes => fixed_u8 counted_u8 vec_u8;
    I16 i16, i16::to_le_bytes => fixed_i16 counted_i16 vec_i16;
    U16 u16, u16::to_le_bytes => fixed_u16 counted_u16 vec_u16;
    I32 i32, i32::to_le_bytes => fixed_i32 counted_i32 vec_i32;
    U32 u32, u32::to_le_bytes => fixed_u32 counted_u32 vec_u32;
    I64 i64, i64::to_le_bytes => fixed_i64 counted_i64 vec_i64;
    U64 u64, u64::to_le_bytes => fixed_u64 counted_u64 vec_u64;
    F32 f32, f32::to_le_bytes => fixed_f32 counted_f32 vec_f32;
    F64 f64, f64::to_le_bytes => fixed_f64 counted_f64 vec_f64;
}

impl Column {
    /// The number of entries in this column.
    pub fn len(&self) -> usize {
        match self {
            Column::Bool(v) => v.len(),
            Column::I8(v) => v.len(),
            Column::U8(v) => v.len(),
            Column::I16(v) => v.len(),
            Column::U16(v) => v.len(),
            Column::I32(v) => v.len(),
            Column::U32(v) => v.len(),
            Column::I64(v) => v.len(),
            Column::U64(v) => v.len(),
            Column::F32(v) => v.len(),
            Column::F64(v) => v.len(),
            Column::FixedArray { kind, len, values } => {
                let stride = len.saturating_mul(kind.size());
                if stride == 0 {
                    0
                } else {
                    values.len() / stride
                }
            }
            Column::Counted { counts, .. } | Column::Vector { counts, .. } => counts.len(),
            Column::StdString(v) | Column::TString(v) => v.len(),
            Column::VectorString(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The [`BranchKind`] this column writes.
    pub fn branch_kind(&self) -> BranchKind {
        match self {
            Column::Bool(_) => BranchKind::Scalar(Kind::Bool),
            Column::I8(_) => BranchKind::Scalar(Kind::I8),
            Column::U8(_) => BranchKind::Scalar(Kind::U8),
            Column::I16(_) => BranchKind::Scalar(Kind::I16),
            Column::U16(_) => BranchKind::Scalar(Kind::U16),
            Column::I32(_) => BranchKind::Scalar(Kind::I32),
            Column::U32(_) => BranchKind::Scalar(Kind::U32),
            Column::I64(_) => BranchKind::Scalar(Kind::I64),
            Column::U64(_) => BranchKind::Scalar(Kind::U64),
            Column::F32(_) => BranchKind::Scalar(Kind::F32),
            Column::F64(_) => BranchKind::Scalar(Kind::F64),
            Column::FixedArray { kind, len, .. } => BranchKind::FixedArray {
                kind: *kind,
                len: *len,
            },
            Column::Counted { counter, kind, .. } => BranchKind::CountedArray {
                kind: *kind,
                counter: counter.clone(),
            },
            Column::Vector { kind, .. } => BranchKind::Vector(*kind),
            Column::StdString(_) => BranchKind::StdString,
            Column::TString(_) => BranchKind::TString,
            Column::VectorString(_) => BranchKind::VectorString,
        }
    }

    /// Validate internal byte lengths and array dimensions of one column.
    pub(crate) fn check(&self, what: &str, name: &str) -> Result<(), WriteError> {
        match self {
            Column::FixedArray { kind, len, values } => {
                if *len == 0 || *len > i32::MAX as usize {
                    return Err(WriteError::Invalid(format!(
                        "{what}: column {name:?} fixed array length {len} must be in 1..={}",
                        i32::MAX
                    )));
                }
                let Some(stride) = len.checked_mul(kind.size()) else {
                    return Err(WriteError::Invalid(format!(
                        "{what}: column {name:?} fixed array stride overflows"
                    )));
                };
                if stride > MAX_OBJECT_SIZE {
                    return Err(WriteError::Invalid(format!("{what}: column {name:?} fixed entry size {stride} exceeds {MAX_OBJECT_SIZE}")));
                }
                if values.len() % stride != 0 {
                    return Err(WriteError::Invalid(format!(
                        "{what}: column {name:?} has {} bytes, not a multiple of fixed entry size {stride} ({len} x {})",
                        values.len(),
                        kind.size()
                    )));
                }
            }
            Column::Counted {
                kind,
                counts,
                values,
                ..
            }
            | Column::Vector {
                kind,
                counts,
                values,
            } => {
                let total_elems = counts
                    .iter()
                    .try_fold(0usize, |acc, &c| acc.checked_add(c))
                    .ok_or_else(|| {
                        WriteError::Invalid(format!(
                            "{what}: column {name:?} element count overflows"
                        ))
                    })?;
                let expected = total_elems.checked_mul(kind.size()).ok_or_else(|| {
                    WriteError::Invalid(format!("{what}: column {name:?} byte length overflows"))
                })?;
                if values.len() != expected {
                    return Err(WriteError::Invalid(format!(
                        "{what}: column {name:?} has {} value bytes, expected {expected} for {total_elems} {} values",
                        values.len(),
                        kind.name()
                    )));
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Total uncompressed value bytes for a flat scalar column.
    pub(crate) fn scalar_byte_len(&self) -> Option<u64> {
        match self.branch_kind() {
            BranchKind::Scalar(k) => Some(self.len() as u64 * k.size() as u64),
            _ => None,
        }
    }

    /// The bytes entry `row` of a variable-size column takes in its basket.
    pub(crate) fn variable_entry_len(&self, row: usize) -> usize {
        match self {
            Column::Counted { kind, counts, .. } => counts[row] * kind.size(),
            Column::Vector { kind, counts, .. } => 10 + counts[row] * kind.size(),
            Column::StdString(rows) | Column::TString(rows) => string_len(&rows[row]),
            Column::VectorString(rows) => {
                10 + rows[row].iter().map(|s| string_len(s)).sum::<usize>()
            }
            _ => unreachable!("a fixed-size column"),
        }
    }

    /// Append entry `row` of a variable-size column as a basket holds it. `values_at` is where the values of the row
    /// start in those of the column, and moves on past them.
    pub(crate) fn append_variable_entry(&self, row: usize, values_at: &mut usize, out: &mut Buf) {
        let mut put_values = |out: &mut Buf, kind: Kind, count: usize, values: &[u8]| {
            let end = *values_at + count * kind.size();
            push_le_as_be(&mut out.0, &values[*values_at..end], kind.size());
            *values_at = end;
        };
        // A std::vector is streamed with the version of the collection proxy, 10, and its size.
        match self {
            Column::Counted {
                kind,
                counts,
                values,
                ..
            } => put_values(out, *kind, counts[row], values),
            Column::Vector {
                kind,
                counts,
                values,
            } => {
                out.versioned(10, |out| {
                    out.i32(counts[row] as i32);
                    put_values(out, *kind, counts[row], values);
                });
            }
            Column::StdString(rows) | Column::TString(rows) => {
                out.string(&rows[row]);
            }
            Column::VectorString(rows) => {
                out.versioned(10, |out| {
                    out.i32(rows[row].len() as i32);
                    for s in &rows[row] {
                        out.string(s);
                    }
                });
            }
            _ => unreachable!("a fixed-size column"),
        }
    }

    /// Append fixed-size entries `start..end` in big-endian basket order into `out`.
    pub(crate) fn append_fixed_range(&self, start: usize, end: usize, out: &mut Vec<u8>) {
        fn push_be<T: Copy, const N: usize>(
            slice: &[T],
            out: &mut Vec<u8>,
            f: impl Fn(T) -> [u8; N],
        ) {
            out.reserve(slice.len() * N);
            for &x in slice {
                out.extend_from_slice(&f(x));
            }
        }
        match self {
            Column::Bool(v) => out.extend(v[start..end].iter().map(|&x| x as u8)),
            Column::I8(v) => push_be(&v[start..end], out, i8::to_be_bytes),
            Column::U8(v) => out.extend_from_slice(&v[start..end]),
            Column::I16(v) => push_be(&v[start..end], out, i16::to_be_bytes),
            Column::U16(v) => push_be(&v[start..end], out, u16::to_be_bytes),
            Column::I32(v) => push_be(&v[start..end], out, i32::to_be_bytes),
            Column::U32(v) => push_be(&v[start..end], out, u32::to_be_bytes),
            Column::I64(v) => push_be(&v[start..end], out, i64::to_be_bytes),
            Column::U64(v) => push_be(&v[start..end], out, u64::to_be_bytes),
            Column::F32(v) => push_be(&v[start..end], out, f32::to_be_bytes),
            Column::F64(v) => push_be(&v[start..end], out, f64::to_be_bytes),
            Column::FixedArray { kind, len, values } => {
                let width = kind.size();
                let stride = len * width;
                push_le_as_be(out, &values[start * stride..end * stride], width);
            }
            _ => unreachable!("append_fixed_range called on variable-size column"),
        }
    }
}

/// Append little-endian values as big-endian bytes.
fn push_le_as_be(out: &mut Vec<u8>, le: &[u8], width: usize) {
    let at = out.len();
    out.extend_from_slice(le);
    if width > 1 {
        for chunk in out[at..].chunks_exact_mut(width) {
            chunk.reverse();
        }
    }
}

/// (leaf class, type code, bytes per value, unsigned) for a [`Kind`].
pub(crate) fn kind_leaf(kind: Kind) -> (&'static str, char, usize, bool) {
    match kind {
        Kind::Bool => ("TLeafO", 'O', 1, false),
        Kind::I8 => ("TLeafB", 'B', 1, false),
        Kind::U8 => ("TLeafB", 'b', 1, true),
        Kind::I16 => ("TLeafS", 'S', 2, false),
        Kind::U16 => ("TLeafS", 's', 2, true),
        Kind::I32 => ("TLeafI", 'I', 4, false),
        Kind::U32 => ("TLeafI", 'i', 4, true),
        Kind::I64 => ("TLeafL", 'L', 8, false),
        Kind::U64 => ("TLeafL", 'l', 8, true),
        Kind::F32 => ("TLeafF", 'F', 4, false),
        Kind::F64 => ("TLeafD", 'D', 8, false),
    }
}

/// Canonical ROOT 6.38 `(fClassName, fCheckSum, fClassVersion, fType)` for a `TBranchElement` kind.
fn element_branch_meta(kind: &BranchKind) -> (&'static str, u32, i16, i32) {
    match kind {
        BranchKind::Vector(Kind::Bool) => ("vector<bool>", 0xb9bc_1963, 6, 0),
        BranchKind::Vector(Kind::I8) => ("vector<char>", 0x4a49_9d47, 6, 0),
        BranchKind::Vector(Kind::U8) => ("vector<unsigned char>", 0xc33e_f70c, 6, 0),
        BranchKind::Vector(Kind::I16) => ("vector<short>", 0xba03_61b3, 6, 0),
        BranchKind::Vector(Kind::U16) => ("vector<unsigned short>", 0xcef8_0684, 6, 0),
        BranchKind::Vector(Kind::I32) => ("vector<int>", 0x548b_38be, 6, 0),
        BranchKind::Vector(Kind::U32) => ("vector<unsigned int>", 0x5f18_9ed1, 6, 0),
        BranchKind::Vector(Kind::I64) => ("vector<Long64_t>", 0xa8ae_659a, 6, 0),
        BranchKind::Vector(Kind::U64) => ("vector<ULong64_t>", 0x9530_af9f, 6, 0),
        BranchKind::Vector(Kind::F32) => ("vector<float>", 0x856d_88af, 6, 0),
        BranchKind::Vector(Kind::F64) => ("vector<double>", 0xb726_2fe0, 6, 0),
        BranchKind::StdString => ("string", 0xbc58_2154, 2, -1),
        BranchKind::TString => ("TString", 0x0001_7419, 2, -1),
        BranchKind::VectorString => ("vector<string>", 0x56c8_cd98, 6, 0),
        _ => unreachable!("not a TBranchElement kind"),
    }
}

/// A tree to write: named columns of equal length, one entry per row.
///
/// Supports flat scalar columns, fixed-size arrays, counted jagged arrays, unsplit numeric `std::vector<T>`,
/// `std::string`, `TString`, and `std::vector<std::string>`. With [`super::FileWriter::add_tree`] and
/// [`super::FileWriter::create_tree`] columns are automatically split into multi-basket `TBasket` streams sized by
/// [`super::Options::basket_size`].
#[derive(Debug, Clone, PartialEq)]
pub struct Tree {
    /// The key and object name: not empty, without `/`.
    pub name: String,
    pub title: String,
    /// The branches, in order: unique non-empty names without `/`, at least one, all of the same length.
    pub columns: Vec<(String, Column)>,
}

/// Where one basket of a branch went on disk.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PlacedBasket {
    pub seek: u64,
    pub nbytes: usize,
    pub tot_bytes: usize,
    pub first_entry: u64,
}

/// One branch of a [`TreeRecord`].
pub(crate) struct BranchRecord<'a> {
    pub spec: &'a BranchSpec,
    pub baskets: &'a [PlacedBasket],
    pub basket_size: usize,
    pub is_counter: bool,
    pub max_count: i32,
    pub counter_idx: Option<usize>,
}

/// A `TTree` to write whose baskets are all on disk.
pub(crate) struct TreeRecord<'a> {
    pub name: &'a str,
    pub title: &'a str,
    pub entries: u64,
    pub branches: Vec<BranchRecord<'a>>,
    /// `fCompress` of the branches.
    pub compress: i32,
    /// `fAutoFlush`, or 0 for ROOT's default.
    pub auto_flush: i64,
}

/// Validated branch specs (including resolved counter indices and which branches act as counters).
pub(crate) struct ValidatedSpecs {
    pub counter_idx: Vec<Option<usize>>,
    pub is_counter: Vec<bool>,
}

/// Validate a tree's name, title, and branch specs, resolving counted-array counter indices.
pub(crate) fn validate_branch_specs(
    tree_name: &str,
    tree_title: &str,
    specs: &[BranchSpec],
) -> Result<ValidatedSpecs, WriteError> {
    let what = format!("tree {tree_name:?}");
    check_name(tree_name, "tree")?;
    check_key("TTree", tree_name, tree_title)?;
    if specs.is_empty() {
        return Err(WriteError::Invalid(format!("{what} has no columns")));
    }
    let mut seen: HashMap<&str, usize> = HashMap::with_capacity(specs.len());
    let mut counter_idx = vec![None; specs.len()];
    let mut is_counter = vec![false; specs.len()];
    for (i, spec) in specs.iter().enumerate() {
        check_name(&spec.name, &format!("{what}: branch"))?;
        if seen.contains_key(spec.name.as_str()) {
            return Err(WriteError::Invalid(format!(
                "{what}: two columns are named {:?}",
                spec.name
            )));
        }
        if basket_key_len(&spec.name, tree_name) > i16::MAX as usize {
            return Err(WriteError::Invalid(format!(
                "{what}: the branch and tree names of column {:?} are too long for a basket key",
                spec.name
            )));
        }
        match &spec.kind {
            BranchKind::FixedArray { kind, len } => {
                if *len == 0 || *len > i32::MAX as usize {
                    return Err(WriteError::Invalid(format!(
                        "{what}: branch {:?} fixed array length {len} must be in 1..={}",
                        spec.name,
                        i32::MAX
                    )));
                }
                let stride = len.checked_mul(kind.size()).ok_or_else(|| {
                    WriteError::Invalid(format!(
                        "{what}: branch {:?} fixed array stride overflows",
                        spec.name
                    ))
                })?;
                if stride > MAX_OBJECT_SIZE {
                    return Err(WriteError::Invalid(format!(
                        "{what}: branch {:?} fixed entry size {stride} exceeds {MAX_OBJECT_SIZE}",
                        spec.name
                    )));
                }
            }
            BranchKind::CountedArray { counter, .. } => {
                let Some(&ci) = seen.get(counter.as_str()) else {
                    return Err(WriteError::Invalid(format!(
                        "{what}: counted branch {:?} references counter {counter:?}, which must appear as an earlier integer scalar branch",
                        spec.name
                    )));
                };
                if !matches!(specs[ci].kind, BranchKind::Scalar(k) if is_counter_kind(k)) {
                    return Err(WriteError::Invalid(format!(
                        "{what}: counted branch {:?} references counter {counter:?}, which must be an integer scalar branch",
                        spec.name
                    )));
                }
                counter_idx[i] = Some(ci);
                is_counter[ci] = true;
            }
            _ => {}
        }
        seen.insert(spec.name.as_str(), i);
    }
    Ok(ValidatedSpecs {
        counter_idx,
        is_counter,
    })
}

impl Tree {
    /// A tree titled with its name, as Combine's trees are.
    pub fn new(name: impl Into<String>, columns: Vec<(String, Column)>) -> Self {
        let name = name.into();
        Tree {
            title: name.clone(),
            name,
            columns,
        }
    }

    /// The number of entries: the length of the first column (0 without columns).
    pub fn entries(&self) -> usize {
        self.columns.first().map_or(0, |c| c.1.len())
    }

    /// Build [`BranchSpec`]s for this tree's columns.
    pub(crate) fn branch_specs(&self) -> Vec<BranchSpec> {
        self.columns
            .iter()
            .map(|(name, col)| BranchSpec::new(name.clone(), col.branch_kind()))
            .collect()
    }

    /// Validate for [`super::Directory::add_tree`]: preserves v0.4.1's single-basket byte cap on flat scalar trees.
    pub(crate) fn check(&self) -> Result<(), WriteError> {
        self.check_streaming()?;
        let what = format!("tree {:?}", self.name);
        let n = self.entries();
        if n > i32::MAX as usize {
            return Err(WriteError::Invalid(format!(
                "{what}: {n} entries; a basket holds at most {}",
                i32::MAX
            )));
        }
        for (name, column) in &self.columns {
            let bytes = column.scalar_byte_len().unwrap_or(0);
            if bytes > MAX_OBJECT_SIZE as u64 {
                return Err(WriteError::Invalid(format!(
                    "{what}: column {name:?} holds {bytes} bytes of values; a column is written as one basket, which holds at most {MAX_OBJECT_SIZE}"
                )));
            }
        }
        Ok(())
    }

    /// Validate for streaming multi-basket writers ([`super::FileWriter::add_tree`], [`super::FileUpdater::add_tree`]):
    /// lifts the single-basket / 1 GiB cap on columns.
    pub(crate) fn check_streaming(&self) -> Result<(), WriteError> {
        let specs = self.branch_specs();
        let validated = validate_branch_specs(&self.name, &self.title, &specs)?;
        validate_columns(&self.name, &specs, &validated, &self.column_refs())?;
        Ok(())
    }

    pub(crate) fn column_refs(&self) -> Vec<&Column> {
        self.columns.iter().map(|(_, column)| column).collect()
    }
}

/// Whether a scalar [`Kind`] can serve as the counter leaf of a [`BranchKind::CountedArray`].
pub(crate) fn is_counter_kind(kind: Kind) -> bool {
    matches!(
        kind,
        Kind::I8 | Kind::U8 | Kind::I16 | Kind::U16 | Kind::I32 | Kind::U32 | Kind::I64 | Kind::U64
    )
}

pub(crate) fn counter_value_at(col: &Column, row: usize) -> Option<Result<u64, i64>> {
    match col {
        Column::I8(v) => Some(u64::try_from(v[row]).map_err(|_| v[row] as i64)),
        Column::U8(v) => Some(Ok(v[row] as u64)),
        Column::I16(v) => Some(u64::try_from(v[row]).map_err(|_| v[row] as i64)),
        Column::U16(v) => Some(Ok(v[row] as u64)),
        Column::I32(v) => Some(u64::try_from(v[row]).map_err(|_| v[row] as i64)),
        Column::U32(v) => Some(Ok(v[row] as u64)),
        Column::I64(v) => Some(u64::try_from(v[row]).map_err(|_| v[row])),
        Column::U64(v) => Some(Ok(v[row])),
        _ => None,
    }
}

/// Validate a batch of columns, one per branch: their shapes and equal lengths, that each entry fits a basket, and that
/// counted columns hold what their counters say. Returns the number of entries and the largest value of each counter.
pub(crate) fn validate_columns(
    tree_name: &str,
    specs: &[BranchSpec],
    validated: &ValidatedSpecs,
    columns: &[&Column],
) -> Result<(usize, Vec<i32>), WriteError> {
    let invalid = |message: String| {
        Err(WriteError::Invalid(format!(
            "tree {tree_name:?}: {message}"
        )))
    };
    if columns.len() != specs.len() {
        let (expected, got) = (specs.len(), columns.len());
        return invalid(format!("expected {expected} columns, got {got}"));
    }
    let n = columns.first().map_or(0, |c| c.len());
    for (BranchSpec { name, kind }, column) in specs.iter().zip(columns) {
        column.check(&format!("tree {tree_name:?}"), name)?;
        if column.branch_kind() != *kind {
            return invalid(format!(
                "column {name:?} has kind {:?}, expected {kind:?}",
                column.branch_kind()
            ));
        }
        if column.len() != n {
            return invalid(format!(
                "column {name:?} has {} values, column {:?} has {n}",
                column.len(),
                specs[0].name
            ));
        }
        if !kind.is_variable() {
            continue;
        }
        // An entry shares its basket with an offset table of at least 12 bytes.
        for row in 0..n {
            let len = column.variable_entry_len(row);
            if len > MAX_OBJECT_SIZE - 12 {
                return invalid(format!(
                    "branch {name:?} entry at row {row} takes {len} bytes, exceeding single-basket limit {MAX_OBJECT_SIZE}"
                ));
            }
        }
    }

    let count_at = |i: usize, row: usize| {
        counter_value_at(columns[i], row).expect("a counter is an integer column")
    };
    let mut max_counts = vec![0i32; specs.len()];
    for (i, column) in columns.iter().enumerate() {
        let name = &specs[i].name;
        if validated.is_counter[i] {
            for row in 0..n {
                match count_at(i, row) {
                    Ok(count) => {
                        max_counts[i] = max_counts[i].max(count.min(i32::MAX as u64) as i32);
                    }
                    Err(count) => {
                        return invalid(format!(
                            "counter column {name:?} has negative count {count} at row {row}"
                        ));
                    }
                }
            }
        }
        if let (Some(counter), Column::Counted { counts, .. }) = (validated.counter_idx[i], column)
        {
            for (row, &got) in counts.iter().enumerate() {
                let expected = count_at(counter, row);
                if expected != Ok(got as u64) {
                    return invalid(format!(
                        "counted column {name:?} has {got} values at row {row}, but counter {:?} is {}",
                        specs[counter].name,
                        expected.map_or_else(|negative| negative.to_string(), |n| n.to_string())
                    ));
                }
            }
        }
    }
    Ok((n, max_counts))
}

impl StoredObject for TreeRecord<'_> {
    fn what(&self) -> &'static str {
        "tree"
    }

    fn label(&self) -> Label<'_> {
        Label {
            class: "TTree",
            name: self.name,
            title: self.title,
        }
    }

    /// Checked before its first basket was written ([`validate_branch_specs`]).
    fn check(&self) -> Result<(), WriteError> {
        Ok(())
    }

    /// Encode a `TTree` record (version 20) for any mix of `TBranch` and `TBranchElement` branches across any number
    /// of baskets. For baseline small single-basket flat trees (`auto_flush == 0`), the output is byte-for-byte
    /// identical to ROOT 6.38.04.
    fn record(&self, key_len: usize) -> Vec<u8> {
        let entries = self.entries as i64;
        let baskets = || self.branches.iter().flat_map(|br| br.baskets);
        let tot_bytes: i64 = baskets().map(|basket| basket.tot_bytes as i64).sum();
        let zip_bytes: i64 = baskets().map(|basket| basket.nbytes as i64).sum();
        let auto_flush = match self.auto_flush {
            0 => -30_000_000,
            entries => entries,
        };
        let mut classes = Classes::new(key_len);
        // What refers to the leaf of each branch written so far.
        let mut leaf_tags: Vec<u32> = Vec::with_capacity(self.branches.len());
        let mut b = Buf::default();
        b.versioned(20, |b| {
            b.tnamed(self.name, self.title, MUST_CLEANUP);
            b.versioned(2, |b| {
                b.i16(602).i16(1).i16(1); // TAttLine
            });
            b.versioned(2, |b| {
                b.i16(0).i16(1001); // TAttFill
            });
            b.versioned(3, |b| {
                b.i16(1).i16(1).f32(1.0); // TAttMarker
            });
            // fEntries, fTotBytes, fZipBytes, fSavedBytes, fFlushedBytes, fWeight
            b.i64(entries).i64(tot_bytes).i64(zip_bytes);
            b.i64(0).i64(0).f64(1.0);
            // fTimerInterval, fScanField, fUpdate, fDefaultEntryOffsetLen, fNClusterRange
            b.i32(0).i32(25).i32(0).i32(ENTRY_OFFSET_LEN).i32(0);
            // fMaxEntries, fMaxEntryLoop, fMaxVirtualSize, fAutoSave, fAutoFlush, fEstimate
            b.i64(1_000_000_000_000)
                .i64(1_000_000_000_000)
                .i64(0)
                .i64(-300_000_000)
                .i64(auto_flush)
                .i64(1_000_000);
            b.u8(0).u8(0); // fClusterRangeEnd, fClusterSize
            io_features(b);
            // fBranches
            b.versioned(3, |b| {
                b.tobject(1 << 14)
                    .string("")
                    .i32(self.branches.len() as i32)
                    .i32(0);
                for branch in &self.branches {
                    branch.write(b, &mut classes, &mut leaf_tags, entries, self.compress);
                }
            });
            // fLeaves: references to the branches' leaves
            object_array(b, self.branches.len(), |b| {
                for &tag in &leaf_tags {
                    b.u32(tag);
                }
            });
            b.u32(0); // fAliases
            b.i32(0); // fIndexValues
            b.i32(0); // fIndex
            b.u32(0).u32(0).u32(0).u32(0); // fTreeIndex, fFriends, fUserInfo, fBranchRef
        });
        b.0
    }

    fn classes(&self) -> Vec<(&'static str, i32)> {
        let mut classes = vec![
            ("TTree", 20),
            ("TBranch", 13),
            ("ROOT::TIOFeatures", 1),
            ("TLeaf", 2),
            ("TObjArray", 3),
            ("TNamed", 1),
            ("TObject", 1),
        ];
        if self.needs_extended_streamer_info() {
            classes.extend([("TBranchElement", 10), ("TLeafElement", 1)]);
        }
        classes.extend(self.branches.iter().filter_map(|br| match br.spec.kind {
            BranchKind::Scalar(kind)
            | BranchKind::FixedArray { kind, .. }
            | BranchKind::CountedArray { kind, .. } => Some((kind_leaf(kind).0, 1)),
            _ => None,
        }));
        classes
    }

    fn needs_extended_streamer_info(&self) -> bool {
        let mut kinds = self.branches.iter().map(|br| &br.spec.kind);
        kinds.any(BranchKind::uses_branch_element)
    }
}

impl BranchRecord<'_> {
    /// The branch behind its pointer in `fBranches`: a `TBranch`, or a `TBranchElement` around one.
    fn write(
        &self,
        b: &mut Buf,
        classes: &mut Classes,
        leaf_tags: &mut Vec<u32>,
        entries: i64,
        compress: i32,
    ) {
        if !self.spec.kind.uses_branch_element() {
            classes.object(b, "TBranch", |b, classes| {
                self.write_branch(b, classes, leaf_tags, entries, compress);
            });
            return;
        }
        let (class, checksum, class_version, streamer_type) = element_branch_meta(&self.spec.kind);
        classes.object(b, "TBranchElement", |b, classes| {
            b.versioned(10, |b| {
                self.write_branch(b, classes, leaf_tags, entries, compress);
                b.string(class).string("").string("");
                b.u32(checksum)
                    .i16(class_version)
                    .i32(-1)
                    .i32(streamer_type)
                    .i32(-1)
                    .i32(0)
                    .u32(0)
                    .u32(0);
            });
        });
    }

    /// The `TBranch` (version 13) itself.
    fn write_branch(
        &self,
        b: &mut Buf,
        classes: &mut Classes,
        leaf_tags: &mut Vec<u32>,
        entries: i64,
        compress: i32,
    ) {
        let BranchSpec { name, kind } = self.spec;
        // The kind and length of the leaf (none for a `TLeafElement`), and its title.
        let (leaf, leaf_title) = match kind {
            BranchKind::Scalar(kind) => (Some((*kind, 1)), name.clone()),
            BranchKind::FixedArray { kind, len } => {
                (Some((*kind, *len as i32)), format!("{name}[{len}]"))
            }
            BranchKind::CountedArray { kind, counter } => {
                (Some((*kind, 1)), format!("{name}[{counter}]"))
            }
            _ => (None, name.clone()),
        };
        let title = match leaf {
            Some((kind, _)) => format!("{leaf_title}/{}", kind_leaf(kind).1),
            None => name.clone(),
        };
        let written = self.baskets.len();
        let max_baskets = BASKET_ARRAY.max(written + 1);
        let tot_bytes: i64 = self.baskets.iter().map(|bk| bk.tot_bytes as i64).sum();
        let zip_bytes: i64 = self.baskets.iter().map(|bk| bk.nbytes as i64).sum();
        b.versioned(13, |b| {
            b.tnamed(name, &title, BRANCH_BITS);
            b.versioned(2, |b| {
                b.i16(0).i16(1001); // TAttFill
            });
            // fCompress, fBasketSize, fEntryOffsetLen, fWriteBasket, fEntryNumber
            b.i32(compress)
                .i32(self.basket_size.min(i32::MAX as usize) as i32)
                .i32(if kind.is_variable() {
                    ENTRY_OFFSET_LEN
                } else {
                    0
                })
                .i32(written as i32)
                .i64(entries);
            io_features(b);
            // fOffset, fMaxBaskets, fSplitLevel, fEntries, fFirstEntry, fTotBytes, fZipBytes
            b.i32(0).i32(max_baskets as i32).i32(0);
            b.i64(entries).i64(0).i64(tot_bytes).i64(zip_bytes);
            object_array(b, 0, |_| {}); // fBranches
            object_array(b, 1, |b| {
                // fLeaves: one leaf
                leaf_tags.push(classes.tag(b.len()));
                match leaf {
                    Some((kind, len)) => {
                        let counter = self.counter_idx.map_or(0, |i| leaf_tags[i]);
                        classes.object(b, kind_leaf(kind).0, |b, _| {
                            self.write_leaf(b, kind, len, &leaf_title, counter);
                        });
                    }
                    None => classes.object(b, "TLeafElement", |b, _| {
                        b.versioned(1, |b| {
                            b.versioned(2, |b| {
                                b.tnamed(name, name, 0);
                                // fLen, fLenType, fOffset, fIsRange, fIsUnsigned, fLeafCount
                                b.i32(1).i32(0).i32(0).u8(0).u8(0).u32(0);
                            });
                            b.i32(-1).i32(-1); // fID, fType
                        });
                    }),
                }
            });
            // fBaskets: null pointers, the baskets being on disk
            let slots = if written == 0 { 0 } else { written + 1 };
            object_array(b, slots, |b| {
                b.0.resize(b.len() + 4 * slots, 0);
            });
            // fBasketBytes, fBasketEntry, fBasketSeek, each padded to fMaxBaskets
            b.u8(1);
            for basket in self.baskets {
                b.i32(basket.nbytes as i32);
            }
            b.0.resize(b.len() + 4 * (max_baskets - written), 0);
            b.u8(1);
            for basket in self.baskets {
                b.i64(basket.first_entry as i64);
            }
            b.i64(if written == 0 { 0 } else { entries });
            b.0.resize(b.len() + 8 * (max_baskets - written - 1), 0);
            b.u8(1);
            for basket in self.baskets {
                b.i64(basket.seek as i64);
            }
            b.0.resize(b.len() + 8 * (max_baskets - written), 0);
            b.string(""); // fFileName
        });
    }

    /// The `TLeaf` of numbers, with the largest count seen when other branches are counted by it.
    fn write_leaf(&self, b: &mut Buf, kind: Kind, len: i32, title: &str, counter: u32) {
        let (_, _, size, unsigned) = kind_leaf(kind);
        let largest = match kind {
            Kind::I8 => i8::MAX as i32,
            Kind::U8 => u8::MAX as i32,
            Kind::I16 => i16::MAX as i32,
            Kind::U16 => u16::MAX as i32,
            _ => i32::MAX,
        };
        let maximum = if self.is_counter {
            i64::from(self.max_count.clamp(0, largest))
        } else {
            0
        };
        b.versioned(1, |b| {
            b.versioned(2, |b| {
                b.tnamed(&self.spec.name, title, 0);
                // fLen, fLenType, fOffset, fIsRange, fIsUnsigned, fLeafCount
                b.i32(len)
                    .i32(size as i32)
                    .i32(0)
                    .u8(self.is_counter as u8)
                    .u8(unsigned as u8)
                    .u32(counter);
            });
            // fMinimum, fMaximum, in the leaf's own type
            b.bytes(&[0; 8][..size])
                .bytes(&maximum.to_be_bytes()[8 - size..]);
        });
    }
}

fn io_features(b: &mut Buf) {
    b.u32(7 | BYTE_COUNT).u16(0).u32(IO_FEATURES_CHECKSUM).u8(0);
}

/// A `TObjArray` (version 3) of `n` objects that `body` writes.
fn object_array(b: &mut Buf, n: usize, body: impl FnOnce(&mut Buf)) {
    b.versioned(3, |b| {
        b.tobject(0).string("").i32(n as i32).i32(0);
        body(b);
    });
}

/// The length of a basket's key: 32-bit (`is_large == false`, v4) or 64-bit (`is_large == true`, v1004)
/// key fields, `TBasket`, the branch and tree names, and the 19-byte basket header (version, `fBufferSize`,
/// `fNevBufSize`, `fNevBuf`, `fLast`, a flag).
pub(crate) fn basket_key_len_for(is_large: bool, branch: &str, tree: &str) -> usize {
    (if is_large { 34 } else { 26 })
        + string_len("TBasket")
        + string_len(branch)
        + string_len(tree)
        + 19
}

/// The length of a 64-bit (v1004) basket's key.
pub(crate) fn basket_key_len(branch: &str, tree: &str) -> usize {
    basket_key_len_for(true, branch, tree)
}

/// Append a variable-size basket's entry-offset table (`i32(nev_buf + 1)`, `nev_buf` offsets starting at `keylen`,
/// trailing `0` slot) directly onto `buf`.
pub(crate) fn append_entry_offsets(buf: &mut Vec<u8>, entry_offsets: &[usize], keylen: usize) {
    let n = entry_offsets.len();
    buf.reserve(4 * (n + 2));
    buf.extend_from_slice(&((n + 1) as i32).to_be_bytes());
    for &off in entry_offsets {
        buf.extend_from_slice(&((keylen + off) as i32).to_be_bytes());
    }
    buf.extend_from_slice(&0i32.to_be_bytes());
}
