//! First-class readers for common ROOT analysis `TKey` objects: `TParameter<T>`, `TObjString`,
//! `TNamed`, `TVectorT<T>`, `TMatrixT<T>`, `TMatrixTSym<T>`, `TList`/`THashList`/`TObjArray`,
//! `TMap`, `THnSparse*`, and `THn*`.
//!
//! Every fixed-layout parser (`TParameter<T>`, `TObjString`, `TNamed`, `TVectorT<T>`, `TMatrixT<T>`,
//! `TMatrixTSym<T>`, `THnSparse*`, `THn*`) reads each record member by member with strict class
//! version and byte-count checks (`exact`), without requiring `TStreamerInfo` records. Collection
//! readers (`TList`, `THashList`, `TObjArray`, `TMap`) delegate to the file's cached
//! [`StreamerTable`] so arbitrary contained objects decode cleanly.

use crate::columns::{basic, Kind};
use crate::cursor::{Cursor, STREAMED_MEMBER_WISE};
use crate::error::{Error, Result};
use crate::file::{Key, RootFile};
use crate::histogram::{axis, Axis, Layout};
use crate::members::{normalise, parse_object_deep, Object, StreamedObject, StreamerTable, Value};
use crate::source::ByteSource;
use crate::streamed::{
    array_f64, count, counted_version, exact, finish, numbers, object_array, pointer, record,
    tnamed, tobject, values, Pointer,
};

// ---------------------------------------------------------------------------
// TParameter<T>

/// The typed scalar stored inside a `TParameter<T>`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ParameterValue {
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
}

impl ParameterValue {
    /// Return the value as `f64` if this is [`ParameterValue::Float`].
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            ParameterValue::Float(v) => Some(*v),
            _ => None,
        }
    }

    /// Return the value as `i64` if this is [`ParameterValue::Int`].
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            ParameterValue::Int(v) => Some(*v),
            _ => None,
        }
    }

    /// Return the value as `u64` if this is [`ParameterValue::UInt`].
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            ParameterValue::UInt(v) => Some(*v),
            _ => None,
        }
    }

    /// Return the value as `bool` if this is [`ParameterValue::Bool`].
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            ParameterValue::Bool(v) => Some(*v),
            _ => None,
        }
    }
}

/// A `TParameter<T>`, as written (versions 1 and 2).
#[derive(Debug, Clone, PartialEq)]
pub struct Parameter {
    pub class_name: String,
    pub name: String,
    pub value: ParameterValue,
    /// `TObject::fBits` (carrying e.g. `TParameter::fMergeMode` in bits 19–22).
    pub bits: u32,
}

/// Map a primitive `TParameter<T>` class name to its value type.
fn parameter_kind(class: &str) -> Option<Kind> {
    let class = normalise(class);
    basic(class.strip_prefix("TParameter<")?.strip_suffix('>')?.trim())
}

/// Whether `class` is a numeric or boolean `TParameter<T>` instantiation read by [`parse_parameter`].
pub fn is_parameter(class: &str) -> bool {
    parameter_kind(class).is_some()
}

/// Parse a `TParameter<T>` (versions 1 and 2) from a key's uncompressed object bytes.
pub fn parse_parameter(class: &str, object: &[u8], origin: u64) -> Result<Parameter> {
    let kind = parameter_kind(class)
        .ok_or_else(|| Error::Unsupported(format!("{class} is not a supported TParameter<T>")))?;
    record(&mut Cursor::new(object, origin), class, 1..=2, |c, _| {
        let (_, bits) = tobject(c)?;
        let name = c.string()?;
        let value = match kind {
            Kind::Bool => ParameterValue::Bool(c.u8()? != 0),
            Kind::I8 => ParameterValue::Int((c.u8()? as i8).into()),
            Kind::I16 => ParameterValue::Int(c.i16()?.into()),
            Kind::I32 => ParameterValue::Int(c.i32()?.into()),
            Kind::I64 => ParameterValue::Int(c.i64()?),
            Kind::U8 => ParameterValue::UInt(c.u8()?.into()),
            Kind::U16 => ParameterValue::UInt(c.u16()?.into()),
            Kind::U32 => ParameterValue::UInt(c.u32()?.into()),
            Kind::U64 => ParameterValue::UInt(c.u64()?),
            Kind::F32 => ParameterValue::Float(c.f32()?.into()),
            Kind::F64 => ParameterValue::Float(c.f64()?),
        };
        Ok(Parameter {
            class_name: class.to_string(),
            name,
            value,
            bits,
        })
    })
}

// ---------------------------------------------------------------------------
// TObjString & TNamed

/// A `TObjString`, as written (version 1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjString {
    pub unique_id: u32,
    pub value: String,
}

/// Parse a `TObjString` (version 1) from a key's uncompressed object bytes.
pub fn parse_obj_string(class: &str, object: &[u8], origin: u64) -> Result<ObjString> {
    let mut c = Cursor::new(object, origin);
    if class != "TObjString" {
        return Err(c.error(format!("{class} is not a TObjString")));
    }
    record(&mut c, class, 1..=1, |c, _| {
        let (unique_id, _) = tobject(c)?;
        let value = c.string()?;
        Ok(ObjString { unique_id, value })
    })
}

/// A `TNamed`, as written (version 1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Named {
    pub name: String,
    pub title: String,
}

/// Parse a `TNamed` (version 1) from a key's uncompressed object bytes.
pub fn parse_named(class: &str, object: &[u8], origin: u64) -> Result<Named> {
    let mut c = Cursor::new(object, origin);
    if class != "TNamed" {
        return Err(c.error(format!("{class} is not a TNamed")));
    }
    record(&mut c, class, 1..=1, |c, _| {
        tobject(c)?;
        let name = c.string()?;
        let title = c.string()?;
        Ok(Named { name, title })
    })
}

// ---------------------------------------------------------------------------
// TVectorT<float/double>

/// A `TVectorT<float>` or `TVectorT<double>` (also `TVectorF` / `TVectorD`), widened to `f64`.
#[derive(Debug, Clone, PartialEq)]
pub struct Vector {
    pub class_name: String,
    pub row_lower_bound: i32,
    pub values: Vec<f64>,
}

/// Return the scalar element kind of a `TVectorT<T>` class name.
fn vector_kind(class: &str) -> Option<Kind> {
    match normalise(class).as_str() {
        "TVectorT<double>" | "TVectorD" => Some(Kind::F64),
        "TVectorT<float>" | "TVectorF" => Some(Kind::F32),
        _ => None,
    }
}

/// Whether `class` is a `TVectorT<float>` / `TVectorT<double>` (or `TVectorF` / `TVectorD`).
pub fn is_vector(class: &str) -> bool {
    vector_kind(class).is_some()
}

/// Read `fElements` of a ROOT vector or matrix: a presence flag byte (0 if empty), followed by `n` elements.
fn elements(c: &mut Cursor, class: &str, kind: Kind, n: usize) -> Result<Vec<f64>> {
    let what = format!("{class}::fElements");
    if c.u8()? != 0 {
        return numbers(c, kind, n, &what);
    }
    if n > 0 {
        return Err(c.error(format!("{what} missing for {n} elements")));
    }
    Ok(Vec::new())
}

/// Parse a `TVectorT<float>` or `TVectorT<double>` (versions 2 to 4) from a key's object bytes.
pub fn parse_vector(class: &str, object: &[u8], origin: u64) -> Result<Vector> {
    let mut c = Cursor::new(object, origin);
    let kind = vector_kind(class).ok_or_else(|| {
        c.error(format!(
            "{class} is not a TVectorT<float> or TVectorT<double>"
        ))
    })?;
    record(&mut c, class, 2..=4, |c, _| {
        tobject(c)?;
        let rows = count(c, &format!("{class}::fNrows"))?;
        Ok(Vector {
            class_name: class.to_string(),
            row_lower_bound: c.i32()?,
            values: elements(c, class, kind, rows)?,
        })
    })
}

// ---------------------------------------------------------------------------
// TMatrixT<float/double> & TMatrixTSym<float/double>

/// A `TMatrixT<float/double>` or `TMatrixTSym<float/double>`, stored row-major (`rows * cols`)
/// with symmetric matrices expanded from their stored upper triangle and values widened to `f64`.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    pub class_name: String,
    pub rows: usize,
    pub cols: usize,
    pub row_lower_bound: i32,
    pub col_lower_bound: i32,
    pub symmetric: bool,
    pub tolerance: f64,
    pub values: Vec<f64>,
}

impl Matrix {
    /// Element `(row, col)` (0-based offsets relative to `row_lower_bound` / `col_lower_bound`).
    pub fn get(&self, row: usize, col: usize) -> Option<f64> {
        if row >= self.rows || col >= self.cols {
            return None;
        }
        let idx = row.checked_mul(self.cols)?.checked_add(col)?;
        self.values.get(idx).copied()
    }
}

/// Return `(element_kind, is_symmetric)` for a `TMatrixT` / `TMatrixTSym` class name.
fn matrix_kind(class: &str) -> Option<(Kind, bool)> {
    match normalise(class).as_str() {
        "TMatrixT<double>" | "TMatrixD" => Some((Kind::F64, false)),
        "TMatrixT<float>" | "TMatrixF" => Some((Kind::F32, false)),
        "TMatrixTSym<double>" | "TMatrixDSym" => Some((Kind::F64, true)),
        "TMatrixTSym<float>" | "TMatrixFSym" => Some((Kind::F32, true)),
        _ => None,
    }
}

/// Whether `class` is a dense or symmetric matrix (`TMatrixT<T>`, `TMatrixTSym<T>`, or `TMatrixD/F/DSym/FSym`).
pub fn is_matrix(class: &str) -> bool {
    matrix_kind(class).is_some()
}

/// Parse the `TMatrixTBase` header (dimensions and layout) without reading element values.
fn matrix_base(c: &mut Cursor, class: &str, kind: Kind, symmetric: bool) -> Result<Matrix> {
    let base = format!("TMatrixTBase<{}>", kind.name());
    let (matrix, stored) = record(c, &base, 3..=5, |c, _| {
        tobject(c)?;
        let rows = count(c, &format!("{base}::fNrows"))?;
        let cols = count(c, &format!("{base}::fNcols"))?;
        let row_lower_bound = c.i32()?;
        let col_lower_bound = c.i32()?;
        let stored = count(c, &format!("{base}::fNelems"))?;
        let _nrow_index = c.i32()?;
        let tolerance = match kind {
            Kind::F32 => c.f32()?.into(),
            _ => c.f64()?,
        };
        let matrix = Matrix {
            class_name: class.to_string(),
            rows,
            cols,
            row_lower_bound,
            col_lower_bound,
            symmetric,
            tolerance,
            values: Vec::new(),
        };
        Ok((matrix, stored))
    })?;
    let Matrix { rows, cols, .. } = matrix;
    if rows.checked_mul(cols) != Some(stored) {
        return Err(c.error(format!(
            "{base} of {rows} x {cols} claims {stored} elements"
        )));
    }
    Ok(matrix)
}

/// Parse a `TMatrixT<float/double>` (versions 3 to 4) or `TMatrixTSym<float/double>` (with
/// `TMatrixTBase` versions 3 to 5) from a key's uncompressed object bytes.
pub fn parse_matrix(class: &str, object: &[u8], origin: u64) -> Result<Matrix> {
    let mut c = Cursor::new(object, origin);
    let (kind, symmetric) = matrix_kind(class)
        .ok_or_else(|| c.error(format!("{class} is not a TMatrixT or TMatrixTSym")))?;
    if !symmetric {
        return record(&mut c, class, 3..=4, |c, _| {
            let mut matrix = matrix_base(c, class, kind, symmetric)?;
            matrix.values = elements(c, class, kind, matrix.rows * matrix.cols)?;
            Ok(matrix)
        });
    }

    // Symmetric matrices have no separate record header: base class followed by upper-triangle values row by row.
    let mut matrix = matrix_base(&mut c, class, kind, symmetric)?;
    let Matrix { rows, cols, .. } = matrix;
    if rows != cols {
        return Err(c.error(format!("{class} of {rows} x {cols} is not square")));
    }
    // This does not overflow: the base counts `rows * rows` elements in an `Int_t`.
    let triangle = rows * (rows + 1) / 2;
    if triangle
        .checked_mul(kind.size())
        .is_none_or(|bytes| bytes > c.remaining())
    {
        return Err(c.error(format!(
            "{class} of {rows} rows needs {triangle} values, {} bytes remain",
            c.remaining()
        )));
    }
    let mut upper = numbers(&mut c, kind, triangle, class)?.into_iter();
    matrix.values = vec![0.0; rows * cols];
    for i in 0..rows {
        for (j, v) in (i..cols).zip(&mut upper) {
            matrix.values[i * cols + j] = v;
            matrix.values[j * cols + i] = v;
        }
    }
    if !c.at_end() {
        return Err(c.error(format!(
            "{class}: {} bytes left after upper triangle",
            c.remaining()
        )));
    }
    Ok(matrix)
}

// ---------------------------------------------------------------------------
// TList / THashList / TObjArray & TMap

/// Resolve an object pointer index in `store`, returning `None` for null pointers.
fn pointee(store: &StreamedObject, index: Option<usize>) -> Option<&Object> {
    store.objects().get(index?)?.as_ref()
}

/// A `TList`, `THashList`, or `TObjArray` together with its streamed pointer table.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectList {
    pub class_name: String,
    pub name: String,
    /// `fLowerBound` for `TObjArray`, `0` for `TList` / `THashList`.
    pub lower_bound: i32,
    /// `(object pointer index in store, option string)` for each slot in order.
    pub items: Vec<(Option<usize>, String)>,
    pub store: StreamedObject,
}

impl ObjectList {
    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// The object and option string at slot `i`.
    pub fn get(&self, i: usize) -> Option<(Option<&Object>, &str)> {
        let (index, option) = self.items.get(i)?;
        Some((pointee(&self.store, *index), option.as_str()))
    }

    /// Iterate over `(Option<&Object>, option_str)` for every slot in order.
    pub fn iter(&self) -> impl Iterator<Item = (Option<&Object>, &str)> {
        (0..self.items.len()).map(|i| self.get(i).expect("slot in bounds"))
    }
}

/// Whether `class` is a sequence collection read by [`parse_collection`] (`TList`, `THashList`, `TObjArray`).
pub fn is_collection(class: &str) -> bool {
    matches!(class, "TList" | "THashList" | "TObjArray")
}

fn pointer_index(v: &Value, what: &str) -> Result<Option<usize>> {
    match v {
        Value::Null => Ok(None),
        Value::Pointer(idx) => Ok(Some(*idx)),
        _ => Err(Error::Unsupported(format!(
            "{what}: expected an object pointer or null"
        ))),
    }
}

/// Parse a `TList`, `THashList`, or `TObjArray` using a pre-built [`StreamerTable`].
pub fn parse_collection(
    table: &StreamerTable,
    class: &str,
    object: &[u8],
    origin: u64,
) -> Result<ObjectList> {
    if !is_collection(class) {
        return Err(Error::format(
            origin,
            format!("{class} is not a TList, THashList or TObjArray"),
        ));
    }
    let store = parse_object_deep(table, class, object, origin)?;
    let root = store.root();
    let name = root.get_str("fName").unwrap_or_default().to_string();
    let lower_bound = root.get_i64("fLowerBound").unwrap_or(0) as i32;
    let objects = root
        .get_array("objects")
        .ok_or_else(|| Error::format(origin, format!("{class}: missing objects array")))?;
    let options = root.get_array("options").unwrap_or(&[]);
    let items = objects
        .iter()
        .enumerate()
        .map(|(i, object)| {
            let option = options.get(i).and_then(Value::as_str).unwrap_or_default();
            Ok((pointer_index(object, class)?, option.to_string()))
        })
        .collect::<Result<_>>()?;
    Ok(ObjectList {
        class_name: class.to_string(),
        name,
        lower_bound,
        items,
        store,
    })
}

/// A `TMap` of `(key, value)` object pairs together with its streamed pointer table.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectMap {
    pub name: String,
    /// `(key pointer index, value pointer index)` in `store`.
    pub entries: Vec<(Option<usize>, Option<usize>)>,
    pub store: StreamedObject,
}

impl ObjectMap {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The `(key, value)` objects of entry `i`.
    pub fn get(&self, i: usize) -> Option<(Option<&Object>, Option<&Object>)> {
        let (key, value) = *self.entries.get(i)?;
        Some((pointee(&self.store, key), pointee(&self.store, value)))
    }

    /// Iterate over `(Option<&Object>, Option<&Object>)` for every entry in order.
    pub fn iter(&self) -> impl Iterator<Item = (Option<&Object>, Option<&Object>)> {
        (0..self.entries.len()).map(|i| self.get(i).expect("entry in bounds"))
    }
}

/// Parse a `TMap` using a pre-built [`StreamerTable`].
pub fn parse_map(
    table: &StreamerTable,
    class: &str,
    object: &[u8],
    origin: u64,
) -> Result<ObjectMap> {
    if class != "TMap" {
        return Err(Error::format(origin, format!("{class} is not a TMap")));
    }
    let store = parse_object_deep(table, class, object, origin)?;
    let root = store.root();
    let name = root.get_str("fName").unwrap_or_default().to_string();
    let keys = root
        .get_array("keys")
        .ok_or_else(|| Error::format(origin, "TMap: missing keys array"))?;
    let vals = root
        .get_array("values")
        .ok_or_else(|| Error::format(origin, "TMap: missing values array"))?;
    if keys.len() != vals.len() {
        return Err(Error::format(
            origin,
            format!("TMap: {} keys for {} values", keys.len(), vals.len()),
        ));
    }
    let entries = keys
        .iter()
        .zip(vals)
        .map(|(k, v)| {
            Ok((
                pointer_index(k, "TMap key")?,
                pointer_index(v, "TMap value")?,
            ))
        })
        .collect::<Result<_>>()?;
    Ok(ObjectMap {
        name,
        entries,
        store,
    })
}

// ---------------------------------------------------------------------------
// THnBase / THnSparse* / THn*

/// One filled bin of a [`SparseHistogram`].
#[derive(Debug, Clone, PartialEq)]
pub struct SparseBin {
    /// Per-axis bin index (`0` = underflow, `1..=axis.bins` = normal bin, `axis.bins + 1` = overflow).
    pub coords: Vec<i32>,
    pub content: f64,
    pub sumw2: Option<f64>,
}

/// A `THnSparseT<TArray*>` (`THnSparseD`, `THnSparseF`, `THnSparseI`, `THnSparseL`, `THnSparseS`, `THnSparseC`).
#[derive(Debug, Clone, PartialEq)]
pub struct SparseHistogram {
    pub class_name: String,
    pub name: String,
    pub title: String,
    pub axes: Vec<Axis>,
    pub entries: f64,
    pub tsumw: f64,
    pub tsumw2: f64,
    pub tsumwx: Vec<f64>,
    pub tsumwx2: Vec<f64>,
    pub bins: Vec<SparseBin>,
}

/// A dense N-dimensional histogram `THnT<T>` (`THnD`, `THnF`, `THnI`, `THnL`, `THnS`, `THnC`).
#[derive(Debug, Clone, PartialEq)]
pub struct NdHistogram {
    pub class_name: String,
    pub name: String,
    pub title: String,
    pub axes: Vec<Axis>,
    pub entries: f64,
    pub tsumw: f64,
    pub tsumw2: f64,
    pub tsumwx: Vec<f64>,
    pub tsumwx2: Vec<f64>,
    /// All cells in `TNDArray` row-major order (last axis varying fastest); empty if `THn` was never filled.
    pub contents: Vec<f64>,
    /// Squared weights per cell; empty when `Sumw2` was not enabled or no fills occurred.
    pub sumw2: Vec<f64>,
}

impl NdHistogram {
    /// Linear index into `contents` and `sumw2` for bin coordinates `coords` (`0..=axis.bins + 1`
    /// along each axis), matching `THn::GetBin` (row-major, last axis fastest).
    pub fn cell(&self, coords: &[usize]) -> Option<usize> {
        if coords.len() != self.axes.len() || self.axes.is_empty() {
            return None;
        }
        let mut idx = 0usize;
        for (&coord, axis) in coords.iter().zip(&self.axes) {
            let stride = axis.bins.checked_add(2)?;
            if coord >= stride {
                return None;
            }
            idx = idx.checked_mul(stride)?.checked_add(coord)?;
        }
        Some(idx)
    }
}

/// Whether `class` is a `THnSparse*` histogram read by [`parse_sparse_histogram`].
pub fn is_sparse_histogram(class: &str) -> bool {
    matches!(
        normalise(class).as_str(),
        "THnSparseT<TArrayD>"
            | "THnSparseT<TArrayF>"
            | "THnSparseT<TArrayI>"
            | "THnSparseT<TArrayL64>"
            | "THnSparseT<TArrayL>"
            | "THnSparseT<TArrayS>"
            | "THnSparseT<TArrayC>"
            | "THnSparseD"
            | "THnSparseF"
            | "THnSparseI"
            | "THnSparseL"
            | "THnSparseS"
            | "THnSparseC"
    )
}

/// Return the scalar content kind of a `THnT<TArray*>` class name.
fn nd_element_kind(class: &str) -> Option<Kind> {
    Some(match normalise(class).as_str() {
        "THnT<double>" | "THnT<Double_t>" | "THnD" => Kind::F64,
        "THnT<float>" | "THnT<Float_t>" | "THnF" => Kind::F32,
        "THnT<int>" | "THnT<Int_t>" | "THnI" => Kind::I32,
        "THnT<Long64_t>" | "THnT<long long>" | "THnT<long>" | "THnT<Long_t>" | "THnL"
        | "THnL64" => Kind::I64,
        "THnT<short>" | "THnT<Short_t>" | "THnS" => Kind::I16,
        "THnT<char>" | "THnT<Char_t>" | "THnC" => Kind::I8,
        _ => return None,
    })
}

/// Whether `class` is a dense `THn*` histogram read by [`parse_nd_histogram`].
pub fn is_nd_histogram(class: &str) -> bool {
    nd_element_kind(class).is_some()
}

/// Maximum uniform bin count accepted on a `THn`/`THnSparse` axis when `fXbins` is empty,
/// preventing hostile empty N-dimensional histograms from causing unbounded allocations in [`Axis::bin_edges`].
pub const MAX_SPARSE_AXIS_BINS: usize = 16_777_216;

struct ThnBase {
    name: String,
    title: String,
    axes: Vec<Axis>,
    entries: f64,
    tsumw: f64,
    tsumw2: f64,
    tsumwx: Vec<f64>,
    tsumwx2: Vec<f64>,
}

fn read_thn_base(c: &mut Cursor) -> Result<ThnBase> {
    record(c, "THnBase", 1..=1, |c, _| {
        let (name, title, _) = tnamed(c)?;
        let ndim = count(c, "THnBase::fNdimensions")?;
        let axes = object_array(c, 1..=3, "THnBase::fAxes", |c, n| {
            if n != ndim {
                return Err(c.error(format!("THnBase: {n} axes for fNdimensions={ndim}")));
            }
            if n > c.remaining() / 4 {
                return Err(c.error(format!(
                    "THnBase: {n} axes in {} remaining bytes",
                    c.remaining()
                )));
            }
            (0..n).map(|_| thn_axis(c)).collect::<Result<_>>()
        })?;
        Ok(ThnBase {
            name,
            title,
            axes,
            entries: c.f64()?,
            tsumw: c.f64()?,
            tsumw2: c.f64()?,
            tsumwx: array_f64(c, "THnBase::fTsumwx")?,
            tsumwx2: array_f64(c, "THnBase::fTsumwx2")?,
        })
    })
}

/// Parse one `TAxis*` element from `THnBase::fAxes`.
fn thn_axis(c: &mut Cursor) -> Result<Axis> {
    let Pointer::Object { class, end } = pointer(c)? else {
        return Err(c.error("THnBase::fAxes contains a null or reference axis"));
    };
    if class != "TAxis" {
        return Err(c.error(format!(
            "THnBase::fAxes element of class {class}, expected TAxis"
        )));
    }
    let axis = axis(c, Layout::Root, Some(MAX_SPARSE_AXIS_BINS))?;
    finish(c, end, "TAxis")?;
    Ok(axis)
}

/// Read a `TArrayC/S/I/L/L64/F/D` body (no version header: `fN`, then `fN` values) widened to `f64`.
fn read_tarray_as_f64(c: &mut Cursor, class: &str) -> Result<Vec<f64>> {
    let n = count(c, class)?;
    let kind = match class {
        "TArrayD" => Kind::F64,
        "TArrayF" => Kind::F32,
        "TArrayC" => Kind::I8,
        "TArrayS" => Kind::I16,
        "TArrayI" => Kind::I32,
        "TArrayL" | "TArrayL64" => Kind::I64,
        _ => {
            return Err(Error::Unsupported(format!(
                "THnSparse chunk content array class {class}"
            )))
        }
    };
    numbers(c, kind, n, class)
}

/// Number of packed bits ROOT's `THnSparseCompactBinCoord` allocates to an axis with `nbins` bins
/// (`0..=nbins+1`, total `nbins + 2` values; ROOT counts bits of `nbins + 2`).
fn sparse_axis_bits(nbins: usize) -> Option<usize> {
    let max_val = (nbins as u64).checked_add(2)?;
    let bits = (64 - max_val.leading_zeros()) as usize;
    (bits <= 32).then_some(bits)
}

/// Unpack one compact coordinate record (LSB-first continuous little-endian bitstream) into per-axis
/// bin indices.
fn unpack_sparse_coords(bytes: &[u8], axis_bits: &[usize]) -> Vec<i32> {
    let mut coords = Vec::with_capacity(axis_bits.len());
    let mut bit_offset = 0usize;
    for &nbits in axis_bits {
        let mut val = 0u64;
        for b in 0..nbits {
            let gbit = bit_offset + b;
            if (bytes[gbit / 8] >> (gbit % 8)) & 1 != 0 {
                val |= 1u64 << b;
            }
        }
        coords.push(val as i32);
        bit_offset += nbits;
    }
    coords
}

/// Parse a `TArray*` pointer inside `THnSparseArrayChunk`, dispatching its body to `read`, or `None` if null.
fn chunk_array(
    c: &mut Cursor,
    member: &str,
    read: impl Fn(&mut Cursor, &str) -> Result<Vec<f64>>,
) -> Result<Option<Vec<f64>>> {
    match pointer(c)? {
        Pointer::Null => Ok(None),
        Pointer::Reference => Err(c.error(format!("{member} is a back-reference"))),
        Pointer::Object { class, end } => {
            let array = read(c, &class)?;
            exact(c, end, &class, 1)?;
            Ok(Some(array))
        }
    }
}

/// Parse all filled bins in a `THnSparseArrayChunk` up to `end`, unpacking coordinates of `axis_bits` bits per axis.
fn sparse_chunk(c: &mut Cursor, end: usize, axis_bits: &[usize]) -> Result<Vec<SparseBin>> {
    const CLASS: &str = "THnSparseArrayChunk";
    let (bin_size, coordinates, content, sumw2) = record(c, CLASS, 1..=1, |c, _| {
        tobject(c)?;
        let bin_size = count(c, "THnSparseArrayChunk::fSingleCoordinateSize")?;
        let size = count(c, "THnSparseArrayChunk::fCoordinatesSize")?;
        let coordinates = if c.u8()? != 0 {
            c.bytes(size)?
        } else if size == 0 {
            &[]
        } else {
            return Err(c.error(format!("{CLASS}::fCoordinates missing for {size} bytes")));
        };
        let content = chunk_array(c, "THnSparseArrayChunk::fContent", read_tarray_as_f64)?;
        let sumw2 = chunk_array(c, "THnSparseArrayChunk::fSumw2", |c, class| {
            if class != "TArrayD" {
                return Err(c.error(format!(
                    "{CLASS}::fSumw2 of class {class}, expected TArrayD"
                )));
            }
            array_f64(c, "THnSparseArrayChunk::fSumw2")
        })?;
        Ok((bin_size, coordinates, content.unwrap_or_default(), sumw2))
    })?;
    finish(c, end, CLASS)?;
    if coordinates.is_empty() {
        return Ok(Vec::new());
    }
    let expected = axis_bits.iter().sum::<usize>().div_ceil(8);
    if bin_size == 0 || bin_size != expected {
        return Err(c.error(format!(
            "{CLASS} fSingleCoordinateSize={bin_size}, expected {expected}"
        )));
    }
    if !coordinates.len().is_multiple_of(bin_size) {
        return Err(c.error(format!(
            "{CLASS} fCoordinatesSize={} is not a multiple of {bin_size}",
            coordinates.len()
        )));
    }
    let n = coordinates.len() / bin_size;
    if n > content.len() {
        return Err(c.error(format!(
            "{CLASS} has {n} coordinates for {} contents",
            content.len()
        )));
    }
    if let Some(sumw2) = sumw2.as_ref().filter(|sumw2| n > sumw2.len()) {
        return Err(c.error(format!(
            "{CLASS} has {n} coordinates for {} sumw2 entries",
            sumw2.len()
        )));
    }
    let bins = coordinates.chunks(bin_size).zip(content).enumerate();
    Ok(bins
        .map(|(i, (packed, content))| SparseBin {
            coords: unpack_sparse_coords(packed, axis_bits),
            content,
            sumw2: sumw2.as_ref().map(|sumw2| sumw2[i]),
        })
        .collect())
}

/// Parse a `THnSparseT<TArray*>` (`THnSparseD`, `THnSparseF`, `THnSparseI`, `THnSparseL`, `THnSparseS`,
/// `THnSparseC`) from a key's uncompressed object bytes.
pub fn parse_sparse_histogram(class: &str, object: &[u8], origin: u64) -> Result<SparseHistogram> {
    let mut c = Cursor::new(object, origin);
    if !is_sparse_histogram(class) {
        return Err(c.error(format!("{class} is not a THnSparse histogram")));
    }
    let (base, filled_bins, bins) = record(&mut c, class, 1..=1, |c, _| {
        record(c, "THnSparse", 3..=3, |c, _| {
            let base = read_thn_base(c)?;
            let _chunk_size = count(c, "THnSparse::fChunkSize")?;
            let filled_bins = c.i64()?;
            let filled_bins = usize::try_from(filled_bins)
                .map_err(|_| c.error(format!("THnSparse::fFilledBins {filled_bins}")))?;
            let axis_bits = base
                .axes
                .iter()
                .map(|a| {
                    sparse_axis_bits(a.bins).ok_or_else(|| {
                        c.error(format!(
                            "axis {} with {} bins overflows coordinate bits",
                            a.name, a.bins
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let bins = object_array(c, 1..=3, "THnSparse::fBinContent", |c, n| {
                if n > c.remaining() / 4 {
                    return Err(c.error(format!(
                        "THnSparse: {n} chunks in {} remaining bytes",
                        c.remaining()
                    )));
                }
                let mut bins = Vec::new();
                for _ in 0..n {
                    match pointer(c)? {
                        Pointer::Null => {}
                        Pointer::Reference => {
                            return Err(c.error("THnSparse::fBinContent contains a back-reference"))
                        }
                        Pointer::Object { class, end } => {
                            if class != "THnSparseArrayChunk" {
                                return Err(c.error(format!(
                                    "THnSparse::fBinContent chunk of class {class}"
                                )));
                            }
                            bins.extend(sparse_chunk(c, end, &axis_bits)?);
                        }
                    }
                }
                Ok(bins)
            })?;
            Ok((base, filled_bins, bins))
        })
    })?;
    if bins.len() != filled_bins {
        return Err(c.error(format!(
            "THnSparse: fFilledBins={filled_bins} but chunks hold {} bins",
            bins.len()
        )));
    }
    Ok(SparseHistogram {
        class_name: class.to_string(),
        name: base.name,
        title: base.title,
        axes: base.axes,
        entries: base.entries,
        tsumw: base.tsumw,
        tsumw2: base.tsumw2,
        tsumwx: base.tsumwx,
        tsumwx2: base.tsumwx2,
        bins,
    })
}

/// Read an object-wise `std::vector` of numbers: version header, element count, and items parsed via `read`.
fn stl_vector<T>(
    c: &mut Cursor,
    what: &str,
    read: impl FnOnce(&mut Cursor, usize) -> Result<Vec<T>>,
) -> Result<Vec<T>> {
    let (version, end) = counted_version(c, what)?;
    if version & STREAMED_MEMBER_WISE != 0 {
        return Err(Error::Unsupported(format!("{what} streamed member-wise")));
    }
    let n = count(c, what)?;
    let items = read(c, n)?;
    exact(c, end, what, version)?;
    Ok(items)
}

/// Parse an embedded `TNDArrayT<T>` (version 2) returning `(fSizes, fData widened to f64)`.
fn read_nd_array(c: &mut Cursor, kind: Kind, class: &str) -> Result<(Vec<i64>, Vec<f64>)> {
    record(c, class, 2..=2, |c, _| {
        let sizes = record(c, "TNDArray", 2..=2, |c, _| {
            tobject(c)?;
            let what = "TNDArray::fSizes";
            stl_vector(c, what, |c, n| values(c, n, 8, what, |c| c.i64()))
        })?;
        let what = format!("{class}::fData");
        let data = stl_vector(c, &what, |c, n| numbers(c, kind, n, &what))?;
        Ok((sizes, data))
    })
}

/// Parse a dense N-dimensional histogram `THnT<T>` (`THnD`, `THnF`, `THnI`, `THnL`, `THnS`, `THnC`)
/// from a key's uncompressed object bytes.
pub fn parse_nd_histogram(class: &str, object: &[u8], origin: u64) -> Result<NdHistogram> {
    let mut c = Cursor::new(object, origin);
    let kind =
        nd_element_kind(class).ok_or_else(|| c.error(format!("{class} is not a THn histogram")))?;
    let (base, (sumw2_sizes, sumw2), (sizes, contents)) = record(&mut c, class, 1..=1, |c, _| {
        let (base, sumw2) = record(c, "THn", 1..=1, |c, _| {
            Ok((
                read_thn_base(c)?,
                read_nd_array(c, Kind::F64, "TNDArrayT<double>")?,
            ))
        })?;
        Ok((base, sumw2, read_nd_array(c, kind, "TNDArrayT")?))
    })?;

    // Verify expected TNDArray sizes against axes.
    let ndim = base.axes.len();
    let mut expected_sizes = vec![1i64; ndim + 1];
    for i in (0..ndim).rev() {
        let stride = i64::try_from(base.axes[i].bins)
            .ok()
            .and_then(|b| b.checked_add(2))
            .ok_or_else(|| c.error("THn axis bin count overflow"))?;
        expected_sizes[i] = expected_sizes[i + 1]
            .checked_mul(stride)
            .ok_or_else(|| c.error("THn total bin count overflow"))?;
    }
    let expected_total =
        usize::try_from(expected_sizes[0]).map_err(|_| c.error("THn total bin count overflow"))?;
    for (member, sizes, cells) in [
        ("fArray", &sizes, &contents),
        ("fSumw2", &sumw2_sizes, &sumw2),
    ] {
        if !sizes.is_empty() && *sizes != expected_sizes {
            return Err(c.error(format!(
                "THn {member} sizes {sizes:?} disagree with axes ({expected_sizes:?})"
            )));
        }
        if !cells.is_empty() && cells.len() != expected_total {
            return Err(c.error(format!(
                "THn {member} has {} cells for {expected_total} expected cells",
                cells.len()
            )));
        }
    }

    Ok(NdHistogram {
        class_name: class.to_string(),
        name: base.name,
        title: base.title,
        axes: base.axes,
        entries: base.entries,
        tsumw: base.tsumw,
        tsumw2: base.tsumw2,
        tsumwx: base.tsumwx,
        tsumwx2: base.tsumwx2,
        contents,
        sumw2,
    })
}

// ---------------------------------------------------------------------------
// RootFile accessors

impl<S: ByteSource> RootFile<S> {
    /// The `TParameter<T>` behind `key`.
    pub fn parameter(&self, key: &Key) -> Result<Parameter> {
        self.parsed(key, parse_parameter)
    }

    /// The `TParameter<T>` at `path`, found as `key_at` finds it.
    pub fn parameter_at(&self, path: &str) -> Result<Parameter> {
        self.parameter(&self.key_at(path)?)
    }

    /// The `TObjString` behind `key`.
    pub fn obj_string(&self, key: &Key) -> Result<ObjString> {
        self.parsed(key, parse_obj_string)
    }

    /// The `TObjString` at `path`, found as `key_at` finds it.
    pub fn obj_string_at(&self, path: &str) -> Result<ObjString> {
        self.obj_string(&self.key_at(path)?)
    }

    /// The `TNamed` behind `key`.
    pub fn named(&self, key: &Key) -> Result<Named> {
        self.parsed(key, parse_named)
    }

    /// The `TNamed` at `path`, found as `key_at` finds it.
    pub fn named_at(&self, path: &str) -> Result<Named> {
        self.named(&self.key_at(path)?)
    }

    /// The `TVectorT<float>` or `TVectorT<double>` behind `key`.
    pub fn vector(&self, key: &Key) -> Result<Vector> {
        self.parsed(key, parse_vector)
    }

    /// The `TVectorT<float>` or `TVectorT<double>` at `path`, found as `key_at` finds it.
    pub fn vector_at(&self, path: &str) -> Result<Vector> {
        self.vector(&self.key_at(path)?)
    }

    /// The `TMatrixT<float/double>` or `TMatrixTSym<float/double>` behind `key`.
    pub fn matrix(&self, key: &Key) -> Result<Matrix> {
        self.parsed(key, parse_matrix)
    }

    /// The `TMatrixT` or `TMatrixTSym` at `path`, found as `key_at` finds it.
    pub fn matrix_at(&self, path: &str) -> Result<Matrix> {
        self.matrix(&self.key_at(path)?)
    }

    /// The `TList`, `THashList`, or `TObjArray` behind `key`, decoded via the file's cached [`StreamerTable`].
    pub fn collection(&self, key: &Key) -> Result<ObjectList> {
        let table = self.streamer_table()?;
        let (object, origin) = self.read_object(key)?;
        parse_collection(&table, &key.class_name, &object, origin).map_err(|e| key.error(e))
    }

    /// The `TList`, `THashList`, or `TObjArray` at `path`, found as `key_at` finds it.
    pub fn collection_at(&self, path: &str) -> Result<ObjectList> {
        self.collection(&self.key_at(path)?)
    }

    /// The `TMap` behind `key`, decoded via the file's cached [`StreamerTable`].
    pub fn map(&self, key: &Key) -> Result<ObjectMap> {
        let table = self.streamer_table()?;
        let (object, origin) = self.read_object(key)?;
        parse_map(&table, &key.class_name, &object, origin).map_err(|e| key.error(e))
    }

    /// The `TMap` at `path`, found as `key_at` finds it.
    pub fn map_at(&self, path: &str) -> Result<ObjectMap> {
        self.map(&self.key_at(path)?)
    }

    /// The `THnSparse*` histogram behind `key`.
    pub fn sparse_histogram(&self, key: &Key) -> Result<SparseHistogram> {
        self.parsed(key, parse_sparse_histogram)
    }

    /// The `THnSparse*` histogram at `path`, found as `key_at` finds it.
    pub fn sparse_histogram_at(&self, path: &str) -> Result<SparseHistogram> {
        self.sparse_histogram(&self.key_at(path)?)
    }

    /// The dense `THn*` histogram behind `key`.
    pub fn nd_histogram(&self, key: &Key) -> Result<NdHistogram> {
        self.parsed(key, parse_nd_histogram)
    }

    /// The dense `THn*` histogram at `path`, found as `key_at` finds it.
    pub fn nd_histogram_at(&self, path: &str) -> Result<NdHistogram> {
        self.nd_histogram(&self.key_at(path)?)
    }
}
