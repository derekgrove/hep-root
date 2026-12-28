//! `TTree` records and column/branch types: scalar branches (`TBranch` + `TLeaf*`), fixed-size arrays (`x[N]/T`),
//! counted jagged arrays (`x[n]/T`), unsplit numeric `std::vector<T>`, `std::string`, `TString`, and
//! `std::vector<std::string>` (`TBranchElement` v10 + `TLeafElement` v1), across one or many `TBasket`s.

use std::collections::{HashMap, HashSet};

use super::buf::{string_len, Buf, BYTE_COUNT, CLASS_MASK, NEW_CLASS};
use super::{check_key, check_name, WriteError, DEFAULT_BASKET_SIZE, MAX_OBJECT_SIZE};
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

fn pack_le<T: Copy, const N: usize>(items: &[T], to_le: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    let mut out = Vec::with_capacity(items.len() * N);
    for &x in items {
        out.extend_from_slice(&to_le(x));
    }
    out
}

fn pack_jagged_le<T: Copy, const N: usize>(
    rows: &[Vec<T>],
    to_le: impl Fn(T) -> [u8; N],
) -> (Vec<usize>, Vec<u8>) {
    let total: usize = rows.iter().map(Vec::len).sum();
    let mut counts = Vec::with_capacity(rows.len());
    let mut values = Vec::with_capacity(total * N);
    for row in rows {
        counts.push(row.len());
        for &x in row {
            values.extend_from_slice(&to_le(x));
        }
    }
    (counts, values)
}

impl Column {
    // --- FixedArray constructors ---

    pub fn fixed_bool(len: usize, values: Vec<bool>) -> Self {
        Column::FixedArray {
            kind: Kind::Bool,
            len,
            values: values.into_iter().map(|b| b as u8).collect(),
        }
    }
    pub fn fixed_i8(len: usize, values: Vec<i8>) -> Self {
        Column::FixedArray {
            kind: Kind::I8,
            len,
            values: pack_le(&values, i8::to_le_bytes),
        }
    }
    pub fn fixed_u8(len: usize, values: Vec<u8>) -> Self {
        Column::FixedArray {
            kind: Kind::U8,
            len,
            values,
        }
    }
    pub fn fixed_i16(len: usize, values: Vec<i16>) -> Self {
        Column::FixedArray {
            kind: Kind::I16,
            len,
            values: pack_le(&values, i16::to_le_bytes),
        }
    }
    pub fn fixed_u16(len: usize, values: Vec<u16>) -> Self {
        Column::FixedArray {
            kind: Kind::U16,
            len,
            values: pack_le(&values, u16::to_le_bytes),
        }
    }
    pub fn fixed_i32(len: usize, values: Vec<i32>) -> Self {
        Column::FixedArray {
            kind: Kind::I32,
            len,
            values: pack_le(&values, i32::to_le_bytes),
        }
    }
    pub fn fixed_u32(len: usize, values: Vec<u32>) -> Self {
        Column::FixedArray {
            kind: Kind::U32,
            len,
            values: pack_le(&values, u32::to_le_bytes),
        }
    }
    pub fn fixed_i64(len: usize, values: Vec<i64>) -> Self {
        Column::FixedArray {
            kind: Kind::I64,
            len,
            values: pack_le(&values, i64::to_le_bytes),
        }
    }
    pub fn fixed_u64(len: usize, values: Vec<u64>) -> Self {
        Column::FixedArray {
            kind: Kind::U64,
            len,
            values: pack_le(&values, u64::to_le_bytes),
        }
    }
    pub fn fixed_f32(len: usize, values: Vec<f32>) -> Self {
        Column::FixedArray {
            kind: Kind::F32,
            len,
            values: pack_le(&values, f32::to_le_bytes),
        }
    }
    pub fn fixed_f64(len: usize, values: Vec<f64>) -> Self {
        Column::FixedArray {
            kind: Kind::F64,
            len,
            values: pack_le(&values, f64::to_le_bytes),
        }
    }

    // --- Counted array constructors ---

    pub fn counted_bool(counter: impl Into<String>, rows: Vec<Vec<bool>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, |b| [b as u8]);
        Column::Counted {
            counter: counter.into(),
            kind: Kind::Bool,
            counts,
            values,
        }
    }
    pub fn counted_i8(counter: impl Into<String>, rows: Vec<Vec<i8>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, i8::to_le_bytes);
        Column::Counted {
            counter: counter.into(),
            kind: Kind::I8,
            counts,
            values,
        }
    }
    pub fn counted_u8(counter: impl Into<String>, rows: Vec<Vec<u8>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, u8::to_le_bytes);
        Column::Counted {
            counter: counter.into(),
            kind: Kind::U8,
            counts,
            values,
        }
    }
    pub fn counted_i16(counter: impl Into<String>, rows: Vec<Vec<i16>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, i16::to_le_bytes);
        Column::Counted {
            counter: counter.into(),
            kind: Kind::I16,
            counts,
            values,
        }
    }
    pub fn counted_u16(counter: impl Into<String>, rows: Vec<Vec<u16>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, u16::to_le_bytes);
        Column::Counted {
            counter: counter.into(),
            kind: Kind::U16,
            counts,
            values,
        }
    }
    pub fn counted_i32(counter: impl Into<String>, rows: Vec<Vec<i32>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, i32::to_le_bytes);
        Column::Counted {
            counter: counter.into(),
            kind: Kind::I32,
            counts,
            values,
        }
    }
    pub fn counted_u32(counter: impl Into<String>, rows: Vec<Vec<u32>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, u32::to_le_bytes);
        Column::Counted {
            counter: counter.into(),
            kind: Kind::U32,
            counts,
            values,
        }
    }
    pub fn counted_i64(counter: impl Into<String>, rows: Vec<Vec<i64>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, i64::to_le_bytes);
        Column::Counted {
            counter: counter.into(),
            kind: Kind::I64,
            counts,
            values,
        }
    }
    pub fn counted_u64(counter: impl Into<String>, rows: Vec<Vec<u64>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, u64::to_le_bytes);
        Column::Counted {
            counter: counter.into(),
            kind: Kind::U64,
            counts,
            values,
        }
    }
    pub fn counted_f32(counter: impl Into<String>, rows: Vec<Vec<f32>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, f32::to_le_bytes);
        Column::Counted {
            counter: counter.into(),
            kind: Kind::F32,
            counts,
            values,
        }
    }
    pub fn counted_f64(counter: impl Into<String>, rows: Vec<Vec<f64>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, f64::to_le_bytes);
        Column::Counted {
            counter: counter.into(),
            kind: Kind::F64,
            counts,
            values,
        }
    }

    // --- Unsplit std::vector<T> constructors ---

    pub fn vec_bool(rows: Vec<Vec<bool>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, |b| [b as u8]);
        Column::Vector {
            kind: Kind::Bool,
            counts,
            values,
        }
    }
    pub fn vec_i8(rows: Vec<Vec<i8>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, i8::to_le_bytes);
        Column::Vector {
            kind: Kind::I8,
            counts,
            values,
        }
    }
    pub fn vec_u8(rows: Vec<Vec<u8>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, u8::to_le_bytes);
        Column::Vector {
            kind: Kind::U8,
            counts,
            values,
        }
    }
    pub fn vec_i16(rows: Vec<Vec<i16>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, i16::to_le_bytes);
        Column::Vector {
            kind: Kind::I16,
            counts,
            values,
        }
    }
    pub fn vec_u16(rows: Vec<Vec<u16>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, u16::to_le_bytes);
        Column::Vector {
            kind: Kind::U16,
            counts,
            values,
        }
    }
    pub fn vec_i32(rows: Vec<Vec<i32>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, i32::to_le_bytes);
        Column::Vector {
            kind: Kind::I32,
            counts,
            values,
        }
    }
    pub fn vec_u32(rows: Vec<Vec<u32>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, u32::to_le_bytes);
        Column::Vector {
            kind: Kind::U32,
            counts,
            values,
        }
    }
    pub fn vec_i64(rows: Vec<Vec<i64>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, i64::to_le_bytes);
        Column::Vector {
            kind: Kind::I64,
            counts,
            values,
        }
    }
    pub fn vec_u64(rows: Vec<Vec<u64>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, u64::to_le_bytes);
        Column::Vector {
            kind: Kind::U64,
            counts,
            values,
        }
    }
    pub fn vec_f32(rows: Vec<Vec<f32>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, f32::to_le_bytes);
        Column::Vector {
            kind: Kind::F32,
            counts,
            values,
        }
    }
    pub fn vec_f64(rows: Vec<Vec<f64>>) -> Self {
        let (counts, values) = pack_jagged_le(&rows, f64::to_le_bytes);
        Column::Vector {
            kind: Kind::F64,
            counts,
            values,
        }
    }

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

    pub(crate) fn is_scalar(&self) -> bool {
        matches!(self.branch_kind(), BranchKind::Scalar(_))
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
pub(crate) fn push_le_as_be(out: &mut Vec<u8>, le: &[u8], width: usize) {
    let at = out.len();
    out.extend_from_slice(le);
    if width > 1 {
        for chunk in out[at..].chunks_exact_mut(width) {
            chunk.reverse();
        }
    }
}

/// Append one `TString` (1-byte length if < 255, else 255 + 4-byte BE length, then bytes).
pub(crate) fn push_tstring(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    if b.len() < 255 {
        out.push(b.len() as u8);
    } else {
        out.push(255);
        out.extend_from_slice(&(b.len() as i32).to_be_bytes());
    }
    out.extend_from_slice(b);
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

/// Validated metadata for one branch when encoding a `TTree` record.
pub(crate) struct BranchRecordMeta<'a> {
    pub name: &'a str,
    pub kind: &'a BranchKind,
    pub baskets: &'a [PlacedBasket],
    pub basket_size: usize,
    pub is_counter: bool,
    pub max_count: i32,
    pub counter_idx: Option<usize>,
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

    /// Whether every column in this tree is a plain scalar numeric/boolean column (v0.4.1 baseline).
    pub(crate) fn is_all_scalar(&self) -> bool {
        self.columns.iter().all(|(_, c)| c.is_scalar())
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
        self.check_inner(true)
    }

    /// Validate for streaming multi-basket writers ([`super::FileWriter::add_tree`], [`super::FileUpdater::add_tree`]):
    /// lifts the single-basket / 1 GiB cap on columns.
    pub(crate) fn check_streaming(
        &self,
    ) -> Result<(Vec<BranchSpec>, ValidatedSpecs, Vec<i32>), WriteError> {
        self.check_inner(false)?;
        let specs = self.branch_specs();
        let validated = validate_branch_specs(&self.name, &self.title, &specs)?;
        let cols: Vec<&Column> = self.columns.iter().map(|(_, c)| c).collect();
        let max_counts = validate_column_refs(&self.name, &specs, &validated, &cols)?;
        Ok((specs, validated, max_counts))
    }

    fn check_inner(&self, enforce_single_basket_scalar_limit: bool) -> Result<(), WriteError> {
        let what = format!("tree {:?}", self.name);
        check_name(&self.name, "tree")?;
        check_key("TTree", &self.name, &self.title)?;
        if self.columns.is_empty() {
            return Err(WriteError::Invalid(format!("{what} has no columns")));
        }
        let n = self.entries();
        if enforce_single_basket_scalar_limit && n > i32::MAX as usize {
            return Err(WriteError::Invalid(format!(
                "{what}: {n} entries; a basket holds at most {}",
                i32::MAX
            )));
        }
        let mut seen = HashSet::new();
        for (name, col) in &self.columns {
            check_name(name, &format!("{what}: branch"))?;
            if !seen.insert(name.as_str()) {
                return Err(WriteError::Invalid(format!(
                    "{what}: two columns are named {name:?}"
                )));
            }
            col.check(&what, name)?;
            if col.len() != n {
                return Err(WriteError::Invalid(format!(
                    "{what}: column {name:?} has {} values, column {:?} has {n}",
                    col.len(),
                    self.columns[0].0
                )));
            }
            if enforce_single_basket_scalar_limit {
                if let Some(bytes) = col.scalar_byte_len() {
                    if bytes > MAX_OBJECT_SIZE as u64 {
                        return Err(WriteError::Invalid(format!(
                            "{what}: column {name:?} holds {bytes} bytes of values; a column is written as one basket, which holds at most {MAX_OBJECT_SIZE}"
                        )));
                    }
                }
            }
            if basket_key_len(name, &self.name) > i16::MAX as usize {
                return Err(WriteError::Invalid(format!("{what}: the branch and tree names of column {name:?} are too long for a basket key")));
            }
        }
        let specs = self.branch_specs();
        let validated = validate_branch_specs(&self.name, &self.title, &specs)?;
        let cols: Vec<&Column> = self.columns.iter().map(|(_, c)| c).collect();
        validate_column_refs(&self.name, &specs, &validated, &cols)?;
        Ok(())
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

pub(crate) fn validate_column_refs(
    tree_name: &str,
    specs: &[BranchSpec],
    validated: &ValidatedSpecs,
    columns: &[&Column],
) -> Result<Vec<i32>, WriteError> {
    let what = format!("tree {tree_name:?}");
    let mut max_counts = vec![0i32; specs.len()];
    for (i, col) in columns.iter().enumerate() {
        if validated.is_counter[i] {
            let len = col.len();
            for row in 0..len {
                match counter_value_at(col, row) {
                    Some(Ok(v)) => {
                        let clamped = v.min(i32::MAX as u64) as i32;
                        if clamped > max_counts[i] {
                            max_counts[i] = clamped;
                        }
                    }
                    Some(Err(neg)) => {
                        return Err(WriteError::Invalid(format!(
                            "{what}: counter column {:?} has negative count {neg} at row {row}",
                            specs[i].name
                        )));
                    }
                    None => {
                        return Err(WriteError::Invalid(format!(
                            "{what}: counter column {:?} must be an integer scalar column",
                            specs[i].name
                        )));
                    }
                }
            }
        }
        if let Some(ci) = validated.counter_idx[i] {
            if let Column::Counted { counts, .. } = col {
                for (row, &got) in counts.iter().enumerate() {
                    let expected = match counter_value_at(columns[ci], row) {
                        Some(Ok(v)) => v,
                        Some(Err(neg)) => {
                            return Err(WriteError::Invalid(format!(
                                "{what}: counted column {:?} has {got} values at row {row}, but counter {:?} is {neg}",
                                specs[i].name, specs[ci].name
                            )));
                        }
                        None => {
                            return Err(WriteError::Invalid(format!(
                                "{what}: counter column {:?} must be an integer scalar column",
                                specs[ci].name
                            )));
                        }
                    };
                    if got as u64 != expected {
                        return Err(WriteError::Invalid(format!(
                            "{what}: counted column {:?} has {got} values at row {row}, but counter {:?} is {expected}",
                            specs[i].name, specs[ci].name
                        )));
                    }
                }
            }
        }
    }
    Ok(max_counts)
}

/// Encode a `TTree` record (version 20) for any mix of `TBranch` and `TBranchElement` branches across any number of
/// baskets. For baseline small single-basket flat trees (`auto_flush == 0`), the output is byte-for-byte identical
/// to ROOT 6.38.04.
pub(crate) fn encode_tree_record(
    name: &str,
    title: &str,
    entries: u64,
    branches: &[BranchRecordMeta<'_>],
    keylen: usize,
    compress: i32,
    auto_flush: i64,
) -> Vec<u8> {
    let entries_i64 = entries as i64;
    let tot: i64 = branches
        .iter()
        .flat_map(|br| br.baskets.iter())
        .map(|b| b.tot_bytes as i64)
        .sum();
    let zip: i64 = branches
        .iter()
        .flat_map(|br| br.baskets.iter())
        .map(|b| b.nbytes as i64)
        .sum();
    let mut b = Buf::default();
    let mut class_at: Vec<(&'static str, usize)> = Vec::new();
    let mut leaf_at: Vec<usize> = Vec::with_capacity(branches.len());
    let tag = |pos: usize| (pos + keylen + 2) as u32;
    let class_tag = |b: &mut Buf,
                     class_at: &mut Vec<(&'static str, usize)>,
                     class: &'static str| match class_at
        .iter()
        .find(|c| c.0 == class)
    {
        Some(c) => {
            b.u32(CLASS_MASK | tag(c.1));
        }
        None => {
            class_at.push((class, b.len()));
            b.u32(NEW_CLASS).bytes(class.as_bytes()).u8(0);
        }
    };

    b.versioned(20, |b| {
        b.tnamed(name, title, super::buf::MUST_CLEANUP);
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
        b.i64(entries_i64).i64(tot).i64(zip).i64(0).i64(0).f64(1.0);
        // fTimerInterval, fScanField, fUpdate, fDefaultEntryOffsetLen, fNClusterRange
        b.i32(0).i32(25).i32(0).i32(ENTRY_OFFSET_LEN).i32(0);
        // fMaxEntries, fMaxEntryLoop, fMaxVirtualSize, fAutoSave, fAutoFlush, fEstimate
        let recorded_auto_flush = if auto_flush > 0 {
            auto_flush
        } else {
            -30_000_000
        };
        b.i64(1_000_000_000_000)
            .i64(1_000_000_000_000)
            .i64(0)
            .i64(-300_000_000)
            .i64(recorded_auto_flush)
            .i64(1_000_000);
        b.u8(0).u8(0); // fClusterRangeEnd, fClusterSize
        io_features(b);
        // fBranches
        b.versioned(3, |b| {
            b.tobject(1 << 14)
                .string("")
                .i32(branches.len() as i32)
                .i32(0);
            for br in branches {
                let obj_at = b.len();
                b.u32(0);
                if br.kind.uses_branch_element() {
                    class_tag(b, &mut class_at, "TBranchElement");
                    let (elem_class, checksum, class_ver, elem_type) = element_branch_meta(br.kind);
                    b.versioned(10, |b| {
                        write_tbranch_v13(
                            b,
                            &mut class_at,
                            &mut leaf_at,
                            tag,
                            br,
                            entries_i64,
                            compress,
                        );
                        b.string(elem_class).string("").string("");
                        b.u32(checksum)
                            .i16(class_ver)
                            .i32(-1)
                            .i32(elem_type)
                            .i32(-1)
                            .i32(0)
                            .u32(0)
                            .u32(0);
                    });
                } else {
                    class_tag(b, &mut class_at, "TBranch");
                    write_tbranch_v13(
                        b,
                        &mut class_at,
                        &mut leaf_at,
                        tag,
                        br,
                        entries_i64,
                        compress,
                    );
                }
                b.close_count(obj_at);
            }
        });
        // fLeaves: references to the branches' leaves
        object_array(b, branches.len() as i32, |b| {
            for &at in &leaf_at {
                b.u32(tag(at));
            }
        });
        b.u32(0); // fAliases
        b.i32(0); // fIndexValues
        b.i32(0); // fIndex
        b.u32(0).u32(0).u32(0).u32(0); // fTreeIndex, fFriends, fUserInfo, fBranchRef
    });
    b.0
}

#[allow(clippy::too_many_arguments)]
fn write_tbranch_v13(
    b: &mut Buf,
    class_at: &mut Vec<(&'static str, usize)>,
    leaf_at: &mut Vec<usize>,
    tag: impl Fn(usize) -> u32,
    br: &BranchRecordMeta<'_>,
    entries: i64,
    compress: i32,
) {
    let class_tag = |b: &mut Buf,
                     class_at: &mut Vec<(&'static str, usize)>,
                     class: &'static str| match class_at
        .iter()
        .find(|c| c.0 == class)
    {
        Some(c) => {
            b.u32(CLASS_MASK | tag(c.1));
        }
        None => {
            class_at.push((class, b.len()));
            b.u32(NEW_CLASS).bytes(class.as_bytes()).u8(0);
        }
    };
    let bname = br.name;
    let branch_title = match br.kind {
        BranchKind::Scalar(k) => format!("{bname}/{}", kind_leaf(*k).1),
        BranchKind::FixedArray { kind, len } => format!("{bname}[{len}]/{}", kind_leaf(*kind).1),
        BranchKind::CountedArray { kind, counter } => {
            format!("{bname}[{counter}]/{}", kind_leaf(*kind).1)
        }
        BranchKind::Vector(_)
        | BranchKind::StdString
        | BranchKind::TString
        | BranchKind::VectorString => bname.to_string(),
    };
    let entry_offset_len = if br.kind.is_variable() {
        ENTRY_OFFSET_LEN
    } else {
        0
    };
    let written = br.baskets.len();
    let max_baskets = BASKET_ARRAY.max(written + 1);
    let tot_bytes: i64 = br.baskets.iter().map(|bk| bk.tot_bytes as i64).sum();
    let zip_bytes: i64 = br.baskets.iter().map(|bk| bk.nbytes as i64).sum();
    let bsize = if br.basket_size == 0 {
        DEFAULT_BASKET_SIZE
    } else {
        br.basket_size
    };
    let bsize_i32 = bsize.min(i32::MAX as usize) as i32;

    b.versioned(13, |b| {
        b.tnamed(bname, &branch_title, BRANCH_BITS);
        b.versioned(2, |b| {
            b.i16(0).i16(1001); // TAttFill
        });
        // fCompress, fBasketSize, fEntryOffsetLen, fWriteBasket, fEntryNumber
        b.i32(compress)
            .i32(bsize_i32)
            .i32(entry_offset_len)
            .i32(written as i32)
            .i64(entries);
        io_features(b);
        // fOffset, fMaxBaskets, fSplitLevel, fEntries, fFirstEntry, fTotBytes, fZipBytes
        b.i32(0)
            .i32(max_baskets as i32)
            .i32(0)
            .i64(entries)
            .i64(0)
            .i64(tot_bytes)
            .i64(zip_bytes);
        object_array(b, 0, |_| {}); // fBranches
        object_array(b, 1, |b| {
            // fLeaves: one leaf
            let at = b.len();
            b.u32(0);
            leaf_at.push(at);
            if br.kind.uses_branch_element() {
                class_tag(b, class_at, "TLeafElement");
                b.versioned(1, |b| {
                    b.versioned(2, |b| {
                        b.tnamed(bname, bname, 0);
                        // fLen, fLenType, fOffset, fIsRange, fIsUnsigned, fLeafCount
                        b.i32(1).i32(0).i32(0).u8(0).u8(0).u32(0);
                    });
                    // TLeafElement: fID = -1, fType = -1
                    b.i32(-1).i32(-1);
                });
            } else {
                let (kind, leaf_title, leaf_len) = match br.kind {
                    BranchKind::Scalar(k) => (*k, bname.to_string(), 1i32),
                    BranchKind::FixedArray { kind, len } => {
                        (*kind, format!("{bname}[{len}]"), *len as i32)
                    }
                    BranchKind::CountedArray { kind, counter } => {
                        (*kind, format!("{bname}[{counter}]"), 1i32)
                    }
                    _ => unreachable!(),
                };
                let (leaf_class, _, size, unsigned) = kind_leaf(kind);
                let leaf_count_ref = br.counter_idx.map_or(0u32, |ci| tag(leaf_at[ci]));
                class_tag(b, class_at, leaf_class);
                b.versioned(1, |b| {
                    b.versioned(2, |b| {
                        b.tnamed(bname, &leaf_title, 0);
                        // fLen, fLenType, fOffset, fIsRange, fIsUnsigned, fLeafCount
                        b.i32(leaf_len)
                            .i32(size as i32)
                            .i32(0)
                            .u8(br.is_counter as u8)
                            .u8(unsigned as u8)
                            .u32(leaf_count_ref);
                    });
                    // fMinimum, fMaximum
                    if br.is_counter {
                        match kind {
                            Kind::I8 => {
                                b.u8(0).u8(br.max_count.clamp(0, i8::MAX as i32) as u8);
                            }
                            Kind::U8 => {
                                b.u8(0).u8(br.max_count.clamp(0, u8::MAX as i32) as u8);
                            }
                            Kind::I16 => {
                                b.i16(0).i16(br.max_count.clamp(0, i16::MAX as i32) as i16);
                            }
                            Kind::U16 => {
                                b.u16(0).u16(br.max_count.clamp(0, u16::MAX as i32) as u16);
                            }
                            Kind::I32 | Kind::U32 => {
                                b.i32(0).i32(br.max_count);
                            }
                            Kind::I64 | Kind::U64 => {
                                b.i64(0).i64(br.max_count as i64);
                            }
                            _ => {
                                b.bytes(&[0; 16][..2 * size]);
                            }
                        }
                    } else {
                        b.bytes(&[0; 16][..2 * size]);
                    }
                });
            }
            b.close_count(at);
        });
        let basket_slots = if written == 0 {
            0
        } else {
            (written + 1) as i32
        };
        object_array(b, basket_slots, |b| {
            for _ in 0..basket_slots {
                b.u32(0);
            }
        });
        // fBasketBytes
        b.u8(1);
        for bk in br.baskets {
            b.i32(bk.nbytes as i32);
        }
        for _ in written..max_baskets {
            b.i32(0);
        }
        // fBasketEntry
        b.u8(1);
        if written == 0 {
            for _ in 0..max_baskets {
                b.i64(0);
            }
        } else {
            for bk in br.baskets {
                b.i64(bk.first_entry as i64);
            }
            b.i64(entries);
            for _ in (written + 1)..max_baskets {
                b.i64(0);
            }
        }
        // fBasketSeek
        b.u8(1);
        for bk in br.baskets {
            b.i64(bk.seek as i64);
        }
        for _ in written..max_baskets {
            b.i64(0);
        }
        b.string(""); // fFileName
    });
}

fn io_features(b: &mut Buf) {
    b.u32(7 | BYTE_COUNT).u16(0).u32(IO_FEATURES_CHECKSUM).u8(0);
}

/// A `TObjArray` (version 3) of `n` objects that `body` writes.
fn object_array(b: &mut Buf, n: i32, body: impl FnOnce(&mut Buf)) {
    b.versioned(3, |b| {
        b.tobject(0).string("").i32(n).i32(0);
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

/// Build a `TBasket` key + basket header (always v1004, cycle 0, 64-bit seeks).
#[allow(clippy::too_many_arguments)]
pub(crate) fn basket_header(
    nbytes: usize,
    objlen: usize,
    dt: u32,
    keylen: usize,
    seek: u64,
    pdir: u64,
    branch: &str,
    tree: &str,
    buffer_size: usize,
    nev_buf_size: i32,
    nev_buf: usize,
    last: usize,
) -> Vec<u8> {
    basket_header_with_cycle(
        nbytes,
        objlen,
        dt,
        keylen,
        0,
        seek,
        pdir,
        branch,
        tree,
        buffer_size,
        nev_buf_size,
        nev_buf,
        last,
    )
}

/// Build a `TBasket` key + basket header (always v1004, 64-bit seeks) with an explicit cycle number.
#[allow(clippy::too_many_arguments)]
pub(crate) fn basket_header_with_cycle(
    nbytes: usize,
    objlen: usize,
    dt: u32,
    keylen: usize,
    cycle: i16,
    seek: u64,
    pdir: u64,
    branch: &str,
    tree: &str,
    buffer_size: usize,
    nev_buf_size: i32,
    nev_buf: usize,
    last: usize,
) -> Vec<u8> {
    let mut key = Buf::default();
    key.i32(nbytes as i32)
        .i16(1004)
        .i32(objlen as i32)
        .u32(dt)
        .i16(keylen as i16)
        .i16(cycle)
        .i64(seek as i64)
        .i64(pdir as i64);
    key.string("TBasket").string(branch).string(tree);
    let bsize = if buffer_size == 0 {
        DEFAULT_BASKET_SIZE
    } else {
        buffer_size
    };
    key.i16(3)
        .i32(bsize.min(i32::MAX as usize) as i32)
        .i32(nev_buf_size)
        .i32(nev_buf as i32)
        .i32(last as i32)
        .u8(0);
    key.0
}

/// Build a `TBasket` key + basket header in either v4 (32-bit seeks when `is_large == false`) or
/// v1004 (64-bit seeks when `is_large == true`), validating that offsets fit the chosen width.
#[allow(clippy::too_many_arguments)]
pub(crate) fn basket_header_with_ver(
    is_large: bool,
    nbytes: usize,
    objlen: usize,
    dt: u32,
    keylen: usize,
    cycle: i16,
    seek: u64,
    pdir: u64,
    branch: &str,
    tree: &str,
    buffer_size: usize,
    nev_buf_size: i32,
    nev_buf: usize,
    last: usize,
) -> Result<Vec<u8>, WriteError> {
    let nbytes_i32 = i32::try_from(nbytes).map_err(|_| {
        WriteError::Invalid(format!("TBasket nbytes ({nbytes}) exceeds {}", i32::MAX))
    })?;
    let objlen_i32 = i32::try_from(objlen).map_err(|_| {
        WriteError::Invalid(format!("TBasket objlen ({objlen}) exceeds {}", i32::MAX))
    })?;
    let kl_i16 = i16::try_from(keylen).map_err(|_| {
        WriteError::Invalid(format!("TBasket keylen ({keylen}) exceeds {}", i16::MAX))
    })?;
    let nev_buf_i32 = i32::try_from(nev_buf).map_err(|_| {
        WriteError::Invalid(format!("TBasket nev_buf ({nev_buf}) exceeds {}", i32::MAX))
    })?;
    let last_i32 = i32::try_from(last)
        .map_err(|_| WriteError::Invalid(format!("TBasket fLast ({last}) exceeds {}", i32::MAX)))?;
    let mut key = Buf::default();
    key.i32(nbytes_i32)
        .i16(if is_large { 1004 } else { 4 })
        .i32(objlen_i32)
        .u32(dt)
        .i16(kl_i16)
        .i16(cycle);
    if is_large {
        let seek_i64 = i64::try_from(seek).map_err(|_| WriteError::TooLarge {
            bytes: seek,
            limit: i64::MAX as u64,
        })?;
        let pdir_i64 = i64::try_from(pdir).map_err(|_| WriteError::TooLarge {
            bytes: pdir,
            limit: i64::MAX as u64,
        })?;
        key.i64(seek_i64).i64(pdir_i64);
    } else {
        let seek_i32 = i32::try_from(seek).map_err(|_| WriteError::TooLarge {
            bytes: seek,
            limit: i32::MAX as u64,
        })?;
        let pdir_i32 = i32::try_from(pdir).map_err(|_| WriteError::TooLarge {
            bytes: pdir,
            limit: i32::MAX as u64,
        })?;
        key.i32(seek_i32).i32(pdir_i32);
    }
    key.string("TBasket").string(branch).string(tree);
    let bsize = if buffer_size == 0 {
        DEFAULT_BASKET_SIZE
    } else {
        buffer_size
    };
    key.i16(3)
        .i32(bsize.min(i32::MAX as usize) as i32)
        .i32(nev_buf_size)
        .i32(nev_buf_i32)
        .i32(last_i32)
        .u8(0);
    Ok(key.0)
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
