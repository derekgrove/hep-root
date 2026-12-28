//! First-class readers for common ROOT analysis `TKey` objects: `TParameter<T>`, `TObjString`,
//! `TNamed`, `TVectorT<T>`, `TMatrixT<T>`, `TMatrixTSym<T>`, `TList`/`THashList`/`TObjArray`,
//! `TMap`, `THnSparse*`, and `THn*`.
//!
//! Every fixed-layout parser (`TParameter<T>`, `TObjString`, `TNamed`, `TVectorT<T>`, `TMatrixT<T>`,
//! `TMatrixTSym<T>`, `THnSparse*`, `THn*`) reads each record member by member with strict class
//! version and byte-count checks (`exact`), without requiring `TStreamerInfo` records. Collection
//! readers (`TList`, `THashList`, `TObjArray`, `TMap`) delegate to the file's cached
//! [`StreamerTable`] so arbitrary contained objects decode cleanly.

use crate::cursor::{Cursor, STREAMED_MEMBER_WISE};
use crate::error::{Error, Result};
use crate::file::{Key, RootFile};
use crate::histogram::{Axis, AxisAttributes};
use crate::members::{normalise, parse_object_deep, Object, StreamedObject, StreamerTable, Value};
use crate::source::ByteSource;
use crate::streamed::{
    array_f64, count, counted_version, exact, finish, object_strings, pointer, skip_pointer,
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

#[derive(Clone, Copy)]
enum ParamKind {
    Bool,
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
}

fn param_kind(class: &str) -> Option<ParamKind> {
    let norm = normalise(class);
    let inner = norm.strip_prefix("TParameter<")?.strip_suffix('>')?.trim();
    Some(match inner {
        "bool" | "Bool_t" => ParamKind::Bool,
        "char" | "signed char" | "Char_t" | "int8_t" => ParamKind::I8,
        "unsigned char" | "UChar_t" | "uint8_t" => ParamKind::U8,
        "short" | "short int" | "Short_t" | "int16_t" => ParamKind::I16,
        "unsigned short" | "unsigned short int" | "UShort_t" | "uint16_t" => ParamKind::U16,
        "int" | "Int_t" | "int32_t" => ParamKind::I32,
        "unsigned int" | "unsigned" | "UInt_t" | "uint32_t" => ParamKind::U32,
        "long" | "long int" | "long long" | "Long_t" | "Long64_t" | "int64_t" => ParamKind::I64,
        "unsigned long" | "unsigned long int" | "unsigned long long" | "ULong_t" | "ULong64_t"
        | "uint64_t" => ParamKind::U64,
        "float" | "Float_t" => ParamKind::F32,
        "double" | "Double_t" => ParamKind::F64,
        _ => return None,
    })
}

/// Whether `class` is a numeric or boolean `TParameter<T>` instantiation read by [`parse_parameter`].
pub fn is_parameter(class: &str) -> bool {
    param_kind(class).is_some()
}

/// Parse a `TParameter<T>` (versions 1 and 2) from a key's uncompressed object bytes.
pub fn parse_parameter(class: &str, object: &[u8], origin: u64) -> Result<Parameter> {
    let kind = param_kind(class)
        .ok_or_else(|| Error::Unsupported(format!("{class} is not a supported TParameter<T>")))?;
    let mut c = Cursor::new(object, origin);
    let (version, end) = counted_version(&mut c, class)?;
    if !(1..=2).contains(&version) {
        return Err(Error::Unsupported(format!(
            "{class} class version {version}"
        )));
    }
    let (_, bits) = tobject(&mut c)?;
    let name = c.string()?;
    let value = match kind {
        ParamKind::Bool => ParameterValue::Bool(c.u8()? != 0),
        ParamKind::I8 => ParameterValue::Int(c.u8()? as i8 as i64),
        ParamKind::U8 => ParameterValue::UInt(c.u8()? as u64),
        ParamKind::I16 => ParameterValue::Int(c.i16()? as i64),
        ParamKind::U16 => ParameterValue::UInt(c.u16()? as u64),
        ParamKind::I32 => ParameterValue::Int(c.i32()? as i64),
        ParamKind::U32 => ParameterValue::UInt(c.u32()? as u64),
        ParamKind::I64 => ParameterValue::Int(c.i64()?),
        ParamKind::U64 => ParameterValue::UInt(c.u64()?),
        ParamKind::F32 => ParameterValue::Float(c.f32()? as f64),
        ParamKind::F64 => ParameterValue::Float(c.f64()?),
    };
    exact(&mut c, end, class, version)?;
    Ok(Parameter {
        class_name: class.to_string(),
        name,
        value,
        bits,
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
    let (version, end) = counted_version(&mut c, "TObjString")?;
    if version != 1 {
        return Err(Error::Unsupported(format!(
            "TObjString class version {version}"
        )));
    }
    let (unique_id, _) = tobject(&mut c)?;
    let value = c.string()?;
    exact(&mut c, end, "TObjString", version)?;
    Ok(ObjString { unique_id, value })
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
    let (version, end) = counted_version(&mut c, "TNamed")?;
    if version != 1 {
        return Err(Error::Unsupported(format!(
            "TNamed class version {version}"
        )));
    }
    tobject(&mut c)?;
    let name = c.string()?;
    let title = c.string()?;
    exact(&mut c, end, "TNamed", version)?;
    Ok(Named { name, title })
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

/// Whether `class` is a `TVectorT<float>` / `TVectorT<double>` (or `TVectorF` / `TVectorD`).
pub fn is_vector(class: &str) -> bool {
    matches!(
        normalise(class).as_str(),
        "TVectorT<double>" | "TVectorT<float>" | "TVectorD" | "TVectorF"
    )
}

/// Parse a `TVectorT<float>` or `TVectorT<double>` (versions 2 to 4) from a key's object bytes.
pub fn parse_vector(class: &str, object: &[u8], origin: u64) -> Result<Vector> {
    let norm = normalise(class);
    let is_float = match norm.as_str() {
        "TVectorT<double>" | "TVectorD" => false,
        "TVectorT<float>" | "TVectorF" => true,
        _ => {
            return Err(Error::format(
                origin,
                format!("{class} is not a TVectorT<float> or TVectorT<double>"),
            ))
        }
    };
    let mut c = Cursor::new(object, origin);
    let (version, end) = counted_version(&mut c, class)?;
    if !(2..=4).contains(&version) {
        return Err(Error::Unsupported(format!(
            "{class} class version {version}"
        )));
    }
    tobject(&mut c)?;
    let nrows = count(&mut c, &format!("{class}::fNrows"))?;
    let row_lower_bound = c.i32()?;
    let present = c.u8()?;
    let elems = if present == 0 {
        if nrows > 0 {
            return Err(c.error(format!("{class}::fElements missing for {nrows} elements")));
        }
        Vec::new()
    } else if is_float {
        values(&mut c, nrows, 4, &format!("{class}::fElements"), |c| {
            Ok(c.f32()? as f64)
        })?
    } else {
        values(&mut c, nrows, 8, &format!("{class}::fElements"), |c| {
            c.f64()
        })?
    };
    exact(&mut c, end, class, version)?;
    Ok(Vector {
        class_name: class.to_string(),
        row_lower_bound,
        values: elems,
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

/// Whether `class` is a dense or symmetric matrix (`TMatrixT<T>`, `TMatrixTSym<T>`, or `TMatrixD/F/DSym/FSym`).
pub fn is_matrix(class: &str) -> bool {
    matches!(
        normalise(class).as_str(),
        "TMatrixT<double>"
            | "TMatrixT<float>"
            | "TMatrixD"
            | "TMatrixF"
            | "TMatrixTSym<double>"
            | "TMatrixTSym<float>"
            | "TMatrixDSym"
            | "TMatrixFSym"
    )
}

struct MatrixBase {
    rows: usize,
    cols: usize,
    row_lower_bound: i32,
    col_lower_bound: i32,
    nelems: usize,
    tolerance: f64,
}

fn read_matrix_base(c: &mut Cursor, is_float: bool) -> Result<MatrixBase> {
    let base_name = if is_float {
        "TMatrixTBase<float>"
    } else {
        "TMatrixTBase<double>"
    };
    let (version, end) = counted_version(c, base_name)?;
    if !(3..=5).contains(&version) {
        return Err(Error::Unsupported(format!(
            "{base_name} class version {version}"
        )));
    }
    tobject(c)?;
    let rows = count(c, &format!("{base_name}::fNrows"))?;
    let cols = count(c, &format!("{base_name}::fNcols"))?;
    let row_lower_bound = c.i32()?;
    let col_lower_bound = c.i32()?;
    let nelems = count(c, &format!("{base_name}::fNelems"))?;
    let _nrow_index = c.i32()?;
    let tolerance = if is_float { c.f32()? as f64 } else { c.f64()? };
    exact(c, end, base_name, version)?;
    if rows.checked_mul(cols) != Some(nelems) {
        return Err(c.error(format!(
            "{base_name} of {rows} x {cols} claims {nelems} elements"
        )));
    }
    Ok(MatrixBase {
        rows,
        cols,
        row_lower_bound,
        col_lower_bound,
        nelems,
        tolerance,
    })
}

/// Parse a `TMatrixT<float/double>` (versions 3 to 4) or `TMatrixTSym<float/double>` (with
/// `TMatrixTBase` versions 3 to 5) from a key's uncompressed object bytes.
pub fn parse_matrix(class: &str, object: &[u8], origin: u64) -> Result<Matrix> {
    let norm = normalise(class);
    let (is_float, symmetric) = match norm.as_str() {
        "TMatrixT<double>" | "TMatrixD" => (false, false),
        "TMatrixT<float>" | "TMatrixF" => (true, false),
        "TMatrixTSym<double>" | "TMatrixDSym" => (false, true),
        "TMatrixTSym<float>" | "TMatrixFSym" => (true, true),
        _ => {
            return Err(Error::format(
                origin,
                format!("{class} is not a TMatrixT or TMatrixTSym"),
            ))
        }
    };
    let mut c = Cursor::new(object, origin);
    if !symmetric {
        let (version, end) = counted_version(&mut c, class)?;
        if !(3..=4).contains(&version) {
            return Err(Error::Unsupported(format!(
                "{class} class version {version}"
            )));
        }
        let base = read_matrix_base(&mut c, is_float)?;
        let present = c.u8()?;
        let elems = if present == 0 {
            if base.nelems > 0 {
                return Err(c.error(format!(
                    "{class}::fElements missing for {} elements",
                    base.nelems
                )));
            }
            Vec::new()
        } else if is_float {
            values(
                &mut c,
                base.nelems,
                4,
                &format!("{class}::fElements"),
                |c| Ok(c.f32()? as f64),
            )?
        } else {
            values(
                &mut c,
                base.nelems,
                8,
                &format!("{class}::fElements"),
                |c| c.f64(),
            )?
        };
        exact(&mut c, end, class, version)?;
        Ok(Matrix {
            class_name: class.to_string(),
            rows: base.rows,
            cols: base.cols,
            row_lower_bound: base.row_lower_bound,
            col_lower_bound: base.col_lower_bound,
            symmetric: false,
            tolerance: base.tolerance,
            values: elems,
        })
    } else {
        let base = read_matrix_base(&mut c, is_float)?;
        if base.rows != base.cols {
            return Err(c.error(format!(
                "{class} of {} x {} is not square",
                base.rows, base.cols
            )));
        }
        let triangle = base
            .rows
            .checked_add(1)
            .and_then(|r| base.rows.checked_mul(r))
            .map(|p| p / 2)
            .ok_or_else(|| {
                c.error(format!(
                    "{class} of {} rows overflows triangle count",
                    base.rows
                ))
            })?;
        let width = if is_float { 4 } else { 8 };
        if triangle
            .checked_mul(width)
            .is_none_or(|b| b > c.remaining())
        {
            return Err(c.error(format!(
                "{class} of {} rows needs {triangle} values, {} bytes remain",
                base.rows,
                c.remaining()
            )));
        }
        let mut elems = vec![0.0; base.nelems];
        for i in 0..base.rows {
            for j in i..base.cols {
                let v = if is_float { c.f32()? as f64 } else { c.f64()? };
                elems[i * base.cols + j] = v;
                elems[j * base.cols + i] = v;
            }
        }
        if !c.at_end() {
            return Err(c.error(format!(
                "{class}: {} bytes left after upper triangle",
                c.remaining()
            )));
        }
        Ok(Matrix {
            class_name: class.to_string(),
            rows: base.rows,
            cols: base.cols,
            row_lower_bound: base.row_lower_bound,
            col_lower_bound: base.col_lower_bound,
            symmetric: true,
            tolerance: base.tolerance,
            values: elems,
        })
    }
}

// ---------------------------------------------------------------------------
// TList / THashList / TObjArray & TMap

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
        let (ptr, opt) = self.items.get(i)?;
        let obj = match ptr {
            Some(idx) => self.store.objects().get(*idx).and_then(Option::as_ref),
            None => None,
        };
        Some((obj, opt.as_str()))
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
    let mut items = Vec::with_capacity(objects.len());
    for (i, val) in objects.iter().enumerate() {
        let idx = pointer_index(val, class)?;
        let opt = options
            .get(i)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        items.push((idx, opt));
    }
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
        let (k, v) = self.entries.get(i)?;
        let key = k.and_then(|idx| self.store.objects().get(idx).and_then(Option::as_ref));
        let val = v.and_then(|idx| self.store.objects().get(idx).and_then(Option::as_ref));
        Some((key, val))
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
    let mut entries = Vec::with_capacity(keys.len());
    for (k, v) in keys.iter().zip(vals.iter()) {
        entries.push((
            pointer_index(k, "TMap key")?,
            pointer_index(v, "TMap value")?,
        ));
    }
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

#[derive(Clone, Copy)]
enum NdElementKind {
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
}

fn nd_element_kind(class: &str) -> Option<NdElementKind> {
    Some(match normalise(class).as_str() {
        "THnT<double>" | "THnT<Double_t>" | "THnD" => NdElementKind::F64,
        "THnT<float>" | "THnT<Float_t>" | "THnF" => NdElementKind::F32,
        "THnT<int>" | "THnT<Int_t>" | "THnI" => NdElementKind::I32,
        "THnT<Long64_t>" | "THnT<long long>" | "THnT<long>" | "THnT<Long_t>" | "THnL"
        | "THnL64" => NdElementKind::I64,
        "THnT<short>" | "THnT<Short_t>" | "THnS" => NdElementKind::I16,
        "THnT<char>" | "THnT<Char_t>" | "THnC" => NdElementKind::I8,
        _ => return None,
    })
}

/// Whether `class` is a dense `THn*` histogram read by [`parse_nd_histogram`].
pub fn is_nd_histogram(class: &str) -> bool {
    nd_element_kind(class).is_some()
}

/// Parse a `TAttAxis` (version 4) record.
fn parse_att_axis(c: &mut Cursor) -> Result<AxisAttributes> {
    let (version, end) = counted_version(c, "TAttAxis")?;
    if version != 4 {
        return Err(Error::Unsupported(format!("TAttAxis version {version}")));
    }
    let a = AxisAttributes {
        ndivisions: c.i32()?,
        axis_color: c.i16()?,
        label_color: c.i16()?,
        label_font: c.i16()?,
        label_offset: c.f32()?,
        label_size: c.f32()?,
        tick_length: c.f32()?,
        title_offset: c.f32()?,
        title_size: c.f32()?,
        title_color: c.i16()?,
        title_font: c.i16()?,
    };
    exact(c, end, "TAttAxis", version)?;
    Ok(a)
}

/// Maximum uniform bin count accepted on a `THn`/`THnSparse` axis when `fXbins` is empty,
/// preventing hostile empty N-dimensional histograms from causing unbounded allocations in [`Axis::bin_edges`].
pub const MAX_SPARSE_AXIS_BINS: usize = 16_777_216;

/// Parse a `TAxis` (versions 6 to 10; versions 9 and 10 read whole with labels).
fn parse_taxis(c: &mut Cursor) -> Result<Axis> {
    let (version, end) = counted_version(c, "TAxis")?;
    if !(6..=10).contains(&version) {
        return Err(Error::Unsupported(format!("TAxis version {version}")));
    }
    let (name, title, _) = tnamed(c)?;
    let attributes = parse_att_axis(c)?;
    let bins = c.i32()?;
    if bins < 1 {
        return Err(c.error(format!("axis {name} with {bins} bins")));
    }
    let bins = bins as usize;
    let min = c.f64()?;
    let max = c.f64()?;
    let edges = array_f64(c, "TAxis::fXbins")?;
    if edges.is_empty() && bins > MAX_SPARSE_AXIS_BINS {
        return Err(c.error(format!(
            "axis {name} has {bins} uniform bins (maximum {MAX_SPARSE_AXIS_BINS})"
        )));
    }
    if !edges.is_empty() && bins.checked_add(1) != Some(edges.len()) {
        return Err(c.error(format!(
            "axis {name}: {} edges for {bins} bins",
            edges.len()
        )));
    }
    let mut labels = Vec::new();
    if version < 9 {
        finish(c, end, "TAxis")?;
        return Ok(Axis {
            name,
            title,
            bins,
            min,
            max,
            edges,
            labels,
            attributes,
        });
    }
    let _first = c.i32()?;
    let _last = c.i32()?;
    let _bits2 = c.u16()?;
    let _time_display = c.u8()?;
    let _time_format = c.string()?;
    if let Pointer::Object { class, end } = pointer(c)? {
        if class != "THashList" && class != "TList" {
            return Err(c.error(format!("axis {name}: labels in a {class}")));
        }
        for (bin, label) in object_strings(c)? {
            labels.push((bin as usize, label));
        }
        finish(c, end, "TAxis::fLabels")?;
    }
    if version == 10 {
        skip_pointer(c)?;
    }
    exact(c, end, "TAxis", version)?;
    Ok(Axis {
        name,
        title,
        bins,
        min,
        max,
        edges,
        labels,
        attributes,
    })
}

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
    let (version, end) = counted_version(c, "THnBase")?;
    if version != 1 {
        return Err(Error::Unsupported(format!(
            "THnBase class version {version}"
        )));
    }
    let (name, title, _) = tnamed(c)?;
    let ndim = count(c, "THnBase::fNdimensions")?;
    // fAxes: embedded TObjArray of TAxis*
    let (arr_ver, arr_end) = counted_version(c, "TObjArray")?;
    if !(1..=3).contains(&arr_ver) {
        return Err(Error::Unsupported(format!("TObjArray version {arr_ver}")));
    }
    if arr_ver > 2 {
        tobject(c)?;
    }
    if arr_ver > 1 {
        let _arr_name = c.string()?;
    }
    let naxes = count(c, "THnBase::fAxes")?;
    let _lower_bound = c.i32()?;
    if naxes != ndim {
        return Err(c.error(format!("THnBase: {naxes} axes for fNdimensions={ndim}")));
    }
    if naxes > c.remaining() / 4 {
        return Err(c.error(format!(
            "THnBase: {naxes} axes in {} remaining bytes",
            c.remaining()
        )));
    }
    let mut axes = Vec::with_capacity(naxes);
    for _ in 0..naxes {
        match pointer(c)? {
            Pointer::Object {
                class,
                end: ptr_end,
            } => {
                if class != "TAxis" {
                    return Err(c.error(format!(
                        "THnBase::fAxes element of class {class}, expected TAxis"
                    )));
                }
                axes.push(parse_taxis(c)?);
                finish(c, ptr_end, "TAxis")?;
            }
            Pointer::Null | Pointer::Reference => {
                return Err(c.error("THnBase::fAxes contains a null or reference axis"));
            }
        }
    }
    exact(c, arr_end, "TObjArray", arr_ver)?;
    let entries = c.f64()?;
    let tsumw = c.f64()?;
    let tsumw2 = c.f64()?;
    let tsumwx = array_f64(c, "THnBase::fTsumwx")?;
    let tsumwx2 = array_f64(c, "THnBase::fTsumwx2")?;
    exact(c, end, "THnBase", version)?;
    Ok(ThnBase {
        name,
        title,
        axes,
        entries,
        tsumw,
        tsumw2,
        tsumwx,
        tsumwx2,
    })
}

/// Read a `TArrayC/S/I/L/L64/F/D` body (no version header: `fN`, then `fN` values) widened to `f64`.
fn read_tarray_as_f64(c: &mut Cursor, class: &str) -> Result<Vec<f64>> {
    let n = count(c, class)?;
    match class {
        "TArrayD" => values(c, n, 8, class, |c| c.f64()),
        "TArrayF" => values(c, n, 4, class, |c| Ok(c.f32()? as f64)),
        "TArrayC" => values(c, n, 1, class, |c| Ok(c.u8()? as i8 as f64)),
        "TArrayS" => values(c, n, 2, class, |c| Ok(c.i16()? as f64)),
        "TArrayI" => values(c, n, 4, class, |c| Ok(c.i32()? as f64)),
        "TArrayL" | "TArrayL64" => values(c, n, 8, class, |c| Ok(c.i64()? as f64)),
        _ => Err(Error::Unsupported(format!(
            "THnSparse chunk content array class {class}"
        ))),
    }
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

/// Parse a `THnSparseT<TArray*>` (`THnSparseD`, `THnSparseF`, `THnSparseI`, `THnSparseL`, `THnSparseS`,
/// `THnSparseC`) from a key's uncompressed object bytes.
pub fn parse_sparse_histogram(class: &str, object: &[u8], origin: u64) -> Result<SparseHistogram> {
    if !is_sparse_histogram(class) {
        return Err(Error::format(
            origin,
            format!("{class} is not a THnSparse histogram"),
        ));
    }
    let mut c = Cursor::new(object, origin);
    let (outer_ver, outer_end) = counted_version(&mut c, class)?;
    if outer_ver != 1 {
        return Err(Error::Unsupported(format!(
            "{class} class version {outer_ver}"
        )));
    }
    let (sparse_ver, sparse_end) = counted_version(&mut c, "THnSparse")?;
    if sparse_ver != 3 {
        return Err(Error::Unsupported(format!(
            "THnSparse class version {sparse_ver}"
        )));
    }
    let base = read_thn_base(&mut c)?;
    let _chunk_size = count(&mut c, "THnSparse::fChunkSize")?;
    let filled_bins_i64 = c.i64()?;
    let filled_bins = usize::try_from(filled_bins_i64)
        .map_err(|_| c.error(format!("THnSparse::fFilledBins {filled_bins_i64}")))?;

    // Compute per-axis bit widths and expected compact coordinate byte width.
    let mut axis_bits = Vec::with_capacity(base.axes.len());
    let mut total_bits = 0usize;
    for a in &base.axes {
        let bits = sparse_axis_bits(a.bins).ok_or_else(|| {
            c.error(format!(
                "axis {} with {} bins overflows coordinate bits",
                a.name, a.bins
            ))
        })?;
        total_bits = total_bits
            .checked_add(bits)
            .ok_or_else(|| c.error("THnSparse coordinate bit width overflow"))?;
        axis_bits.push(bits);
    }
    let expected_coord_size = total_bits.div_ceil(8);

    // fBinContent: embedded TObjArray of THnSparseArrayChunk*
    let (arr_ver, arr_end) = counted_version(&mut c, "TObjArray")?;
    if !(1..=3).contains(&arr_ver) {
        return Err(Error::Unsupported(format!("TObjArray version {arr_ver}")));
    }
    if arr_ver > 2 {
        tobject(&mut c)?;
    }
    if arr_ver > 1 {
        let _arr_name = c.string()?;
    }
    let nchunks = count(&mut c, "THnSparse::fBinContent")?;
    let _lower_bound = c.i32()?;
    if nchunks > c.remaining() / 4 {
        return Err(c.error(format!(
            "THnSparse: {nchunks} chunks in {} remaining bytes",
            c.remaining()
        )));
    }

    let mut bins = Vec::new();
    for _ in 0..nchunks {
        match pointer(&mut c)? {
            Pointer::Null => continue,
            Pointer::Reference => {
                return Err(c.error("THnSparse::fBinContent contains a back-reference"))
            }
            Pointer::Object {
                class: chunk_class,
                end: ptr_end,
            } => {
                if chunk_class != "THnSparseArrayChunk" {
                    return Err(c.error(format!(
                        "THnSparse::fBinContent chunk of class {chunk_class}"
                    )));
                }
                let (chunk_ver, chunk_end) = counted_version(&mut c, "THnSparseArrayChunk")?;
                if chunk_ver != 1 {
                    return Err(Error::Unsupported(format!(
                        "THnSparseArrayChunk class version {chunk_ver}"
                    )));
                }
                tobject(&mut c)?;
                let single_coord_size =
                    count(&mut c, "THnSparseArrayChunk::fSingleCoordinateSize")?;
                let coords_size = count(&mut c, "THnSparseArrayChunk::fCoordinatesSize")?;
                let present = c.u8()?;
                let coord_bytes = if present == 0 {
                    if coords_size > 0 {
                        return Err(c.error(format!(
                            "THnSparseArrayChunk::fCoordinates missing for {coords_size} bytes"
                        )));
                    }
                    &[][..]
                } else {
                    c.bytes(coords_size)?
                };
                let content = match pointer(&mut c)? {
                    Pointer::Object {
                        class: arr_class,
                        end: content_end,
                    } => {
                        let vals = read_tarray_as_f64(&mut c, &arr_class)?;
                        exact(&mut c, content_end, &arr_class, 1)?;
                        vals
                    }
                    Pointer::Null => Vec::new(),
                    Pointer::Reference => {
                        return Err(c.error("THnSparseArrayChunk::fContent is a back-reference"))
                    }
                };
                let sumw2 = match pointer(&mut c)? {
                    Pointer::Null => None,
                    Pointer::Reference => {
                        return Err(c.error("THnSparseArrayChunk::fSumw2 is a back-reference"))
                    }
                    Pointer::Object {
                        class: err_class,
                        end: err_end,
                    } => {
                        if err_class != "TArrayD" {
                            return Err(c.error(format!("THnSparseArrayChunk::fSumw2 of class {err_class}, expected TArrayD")));
                        }
                        let vals = array_f64(&mut c, "THnSparseArrayChunk::fSumw2")?;
                        exact(&mut c, err_end, "TArrayD", 1)?;
                        Some(vals)
                    }
                };
                exact(&mut c, chunk_end, "THnSparseArrayChunk", chunk_ver)?;
                finish(&mut c, ptr_end, "THnSparseArrayChunk")?;

                if coords_size == 0 {
                    continue;
                }
                if single_coord_size == 0 || single_coord_size != expected_coord_size {
                    return Err(c.error(format!(
                        "THnSparseArrayChunk fSingleCoordinateSize={single_coord_size}, expected {expected_coord_size}"
                    )));
                }
                if !coords_size.is_multiple_of(single_coord_size) {
                    return Err(c.error(format!(
                        "THnSparseArrayChunk fCoordinatesSize={coords_size} is not a multiple of {single_coord_size}"
                    )));
                }
                let entries = coords_size / single_coord_size;
                if entries > content.len() {
                    return Err(c.error(format!(
                        "THnSparseArrayChunk has {entries} coordinates for {} contents",
                        content.len()
                    )));
                }
                if let Some(ref s2) = sumw2 {
                    if entries > s2.len() {
                        return Err(c.error(format!(
                            "THnSparseArrayChunk has {entries} coordinates for {} sumw2 entries",
                            s2.len()
                        )));
                    }
                }
                bins.reserve(entries);
                for e in 0..entries {
                    let raw = &coord_bytes[e * single_coord_size..(e + 1) * single_coord_size];
                    let coords = unpack_sparse_coords(raw, &axis_bits);
                    bins.push(SparseBin {
                        coords,
                        content: content[e],
                        sumw2: sumw2.as_ref().map(|s| s[e]),
                    });
                }
            }
        }
    }
    exact(&mut c, arr_end, "TObjArray", arr_ver)?;
    exact(&mut c, sparse_end, "THnSparse", sparse_ver)?;
    exact(&mut c, outer_end, class, outer_ver)?;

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

/// Read an STL `std::vector<T>` record (object-wise basic type: version header, count, raw elements).
fn read_stl_basic_vec<T>(
    c: &mut Cursor,
    width: usize,
    what: &str,
    read: impl Fn(&mut Cursor) -> Result<T>,
) -> Result<Vec<T>> {
    let (version, end) = counted_version(c, what)?;
    if version & STREAMED_MEMBER_WISE != 0 {
        return Err(Error::Unsupported(format!("{what} streamed member-wise")));
    }
    let n = count(c, what)?;
    let out = values(c, n, width, what, read)?;
    exact(c, end, what, version)?;
    Ok(out)
}

/// Parse an embedded `TNDArrayT<T>` (version 2) returning `(fSizes, fData widened to f64)`.
fn read_nd_array(c: &mut Cursor, kind: NdElementKind, what: &str) -> Result<(Vec<i64>, Vec<f64>)> {
    let (ver, end) = counted_version(c, what)?;
    if ver != 2 {
        return Err(Error::Unsupported(format!("{what} class version {ver}")));
    }
    let (base_ver, base_end) = counted_version(c, "TNDArray")?;
    if base_ver != 2 {
        return Err(Error::Unsupported(format!(
            "TNDArray class version {base_ver}"
        )));
    }
    tobject(c)?;
    let sizes = read_stl_basic_vec(c, 8, "TNDArray::fSizes", |c| c.i64())?;
    exact(c, base_end, "TNDArray", base_ver)?;
    let data = match kind {
        NdElementKind::F64 => read_stl_basic_vec(c, 8, &format!("{what}::fData"), |c| c.f64())?,
        NdElementKind::F32 => {
            read_stl_basic_vec(c, 4, &format!("{what}::fData"), |c| Ok(c.f32()? as f64))?
        }
        NdElementKind::I64 => {
            read_stl_basic_vec(c, 8, &format!("{what}::fData"), |c| Ok(c.i64()? as f64))?
        }
        NdElementKind::I32 => {
            read_stl_basic_vec(c, 4, &format!("{what}::fData"), |c| Ok(c.i32()? as f64))?
        }
        NdElementKind::I16 => {
            read_stl_basic_vec(c, 2, &format!("{what}::fData"), |c| Ok(c.i16()? as f64))?
        }
        NdElementKind::I8 => {
            read_stl_basic_vec(
                c,
                1,
                &format!("{what}::fData"),
                |c| Ok(c.u8()? as i8 as f64),
            )?
        }
    };
    exact(c, end, what, ver)?;
    Ok((sizes, data))
}

/// Parse a dense N-dimensional histogram `THnT<T>` (`THnD`, `THnF`, `THnI`, `THnL`, `THnS`, `THnC`)
/// from a key's uncompressed object bytes.
pub fn parse_nd_histogram(class: &str, object: &[u8], origin: u64) -> Result<NdHistogram> {
    let kind = nd_element_kind(class)
        .ok_or_else(|| Error::format(origin, format!("{class} is not a THn histogram")))?;
    let mut c = Cursor::new(object, origin);
    let (outer_ver, outer_end) = counted_version(&mut c, class)?;
    if outer_ver != 1 {
        return Err(Error::Unsupported(format!(
            "{class} class version {outer_ver}"
        )));
    }
    let (thn_ver, thn_end) = counted_version(&mut c, "THn")?;
    if thn_ver != 1 {
        return Err(Error::Unsupported(format!("THn class version {thn_ver}")));
    }
    let base = read_thn_base(&mut c)?;
    let (sumw2_sizes, sumw2) = read_nd_array(&mut c, NdElementKind::F64, "TNDArrayT<double>")?;
    exact(&mut c, thn_end, "THn", thn_ver)?;
    let (arr_sizes, contents) = read_nd_array(&mut c, kind, "TNDArrayT")?;
    exact(&mut c, outer_end, class, outer_ver)?;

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
    if !arr_sizes.is_empty() && arr_sizes != expected_sizes {
        return Err(c.error(format!(
            "THn fArray sizes {arr_sizes:?} disagree with axes ({expected_sizes:?})"
        )));
    }
    if !contents.is_empty() && contents.len() != expected_total {
        return Err(c.error(format!(
            "THn fArray has {} cells for {expected_total} expected cells",
            contents.len()
        )));
    }
    if !sumw2_sizes.is_empty() && sumw2_sizes != expected_sizes {
        return Err(c.error(format!(
            "THn fSumw2 sizes {sumw2_sizes:?} disagree with axes ({expected_sizes:?})"
        )));
    }
    if !sumw2.is_empty() && sumw2.len() != expected_total {
        return Err(c.error(format!(
            "THn fSumw2 has {} cells for {expected_total} expected cells",
            sumw2.len()
        )));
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

fn with_key_context(key: &Key, err: Error) -> Error {
    match err {
        Error::Format { offset, message } => Error::format(
            offset,
            format!("{} {}: {message}", key.class_name, key.name),
        ),
        Error::Unsupported(message) => {
            Error::Unsupported(format!("{} {}: {message}", key.class_name, key.name))
        }
        other => other,
    }
}

impl<S: ByteSource> RootFile<S> {
    fn parsed_analysis<T>(&self, key: &Key, parse: fn(&str, &[u8], u64) -> Result<T>) -> Result<T> {
        let (object, origin) = self.read_object(key)?;
        parse(&key.class_name, &object, origin).map_err(|e| with_key_context(key, e))
    }

    /// The `TParameter<T>` behind `key`.
    pub fn parameter(&self, key: &Key) -> Result<Parameter> {
        self.parsed_analysis(key, parse_parameter)
    }

    /// The `TParameter<T>` at `path`, found as `key_at` finds it.
    pub fn parameter_at(&self, path: &str) -> Result<Parameter> {
        self.parameter(&self.key_at(path)?)
    }

    /// The `TObjString` behind `key`.
    pub fn obj_string(&self, key: &Key) -> Result<ObjString> {
        self.parsed_analysis(key, parse_obj_string)
    }

    /// The `TObjString` at `path`, found as `key_at` finds it.
    pub fn obj_string_at(&self, path: &str) -> Result<ObjString> {
        self.obj_string(&self.key_at(path)?)
    }

    /// The `TNamed` behind `key`.
    pub fn named(&self, key: &Key) -> Result<Named> {
        self.parsed_analysis(key, parse_named)
    }

    /// The `TNamed` at `path`, found as `key_at` finds it.
    pub fn named_at(&self, path: &str) -> Result<Named> {
        self.named(&self.key_at(path)?)
    }

    /// The `TVectorT<float>` or `TVectorT<double>` behind `key`.
    pub fn vector(&self, key: &Key) -> Result<Vector> {
        self.parsed_analysis(key, parse_vector)
    }

    /// The `TVectorT<float>` or `TVectorT<double>` at `path`, found as `key_at` finds it.
    pub fn vector_at(&self, path: &str) -> Result<Vector> {
        self.vector(&self.key_at(path)?)
    }

    /// The `TMatrixT<float/double>` or `TMatrixTSym<float/double>` behind `key`.
    pub fn matrix(&self, key: &Key) -> Result<Matrix> {
        self.parsed_analysis(key, parse_matrix)
    }

    /// The `TMatrixT` or `TMatrixTSym` at `path`, found as `key_at` finds it.
    pub fn matrix_at(&self, path: &str) -> Result<Matrix> {
        self.matrix(&self.key_at(path)?)
    }

    /// The `TList`, `THashList`, or `TObjArray` behind `key`, decoded via the file's cached [`StreamerTable`].
    pub fn collection(&self, key: &Key) -> Result<ObjectList> {
        let table = self.streamer_table()?;
        let (object, origin) = self.read_object(key)?;
        parse_collection(&table, &key.class_name, &object, origin)
            .map_err(|e| with_key_context(key, e))
    }

    /// The `TList`, `THashList`, or `TObjArray` at `path`, found as `key_at` finds it.
    pub fn collection_at(&self, path: &str) -> Result<ObjectList> {
        self.collection(&self.key_at(path)?)
    }

    /// The `TMap` behind `key`, decoded via the file's cached [`StreamerTable`].
    pub fn map(&self, key: &Key) -> Result<ObjectMap> {
        let table = self.streamer_table()?;
        let (object, origin) = self.read_object(key)?;
        parse_map(&table, &key.class_name, &object, origin).map_err(|e| with_key_context(key, e))
    }

    /// The `TMap` at `path`, found as `key_at` finds it.
    pub fn map_at(&self, path: &str) -> Result<ObjectMap> {
        self.map(&self.key_at(path)?)
    }

    /// The `THnSparse*` histogram behind `key`.
    pub fn sparse_histogram(&self, key: &Key) -> Result<SparseHistogram> {
        self.parsed_analysis(key, parse_sparse_histogram)
    }

    /// The `THnSparse*` histogram at `path`, found as `key_at` finds it.
    pub fn sparse_histogram_at(&self, path: &str) -> Result<SparseHistogram> {
        self.sparse_histogram(&self.key_at(path)?)
    }

    /// The dense `THn*` histogram behind `key`.
    pub fn nd_histogram(&self, key: &Key) -> Result<NdHistogram> {
        self.parsed_analysis(key, parse_nd_histogram)
    }

    /// The dense `THn*` histogram at `path`, found as `key_at` finds it.
    pub fn nd_histogram_at(&self, path: &str) -> Result<NdHistogram> {
        self.nd_histogram(&self.key_at(path)?)
    }
}
