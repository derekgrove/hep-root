//! Conversions between `hep-root` Rust data structures and Python / NumPy objects.

use hep_root::analysis::{
    Matrix, NdHistogram, ObjectList, ObjectMap, Parameter, ParameterValue, SparseHistogram, Vector,
};
use hep_root::bulk::{NestedValues, Values};
use hep_root::columns::Kind;
use hep_root::convert::{ConvertReport, JaggedContainer, UnsupportedBranchPolicy};
use hep_root::efficiency::{Efficiency, EfficiencyStatistic};
use hep_root::graph::{Graph, Graph2D};
use hep_root::histogram::{
    AnyHistogram, Axis, BinErrorOption, Histogram1D, Histogram2D, Histogram3D,
};
use hep_root::members::{Object, StreamedObject, Value};
use hep_root::merge::{MergeReport, MetadataConflictPolicy, UnsupportedObjectPolicy};
use hep_root::objects::ObjectKind;
use hep_root::profile::{Profile, Profile2D, Profile3D, ProfileBins, ProfileErrorMode};
use hep_root::rntuple::{
    ColumnEncoding, ColumnType, EntryValue, FieldData, FieldSpec, RNTupleSchema,
};
use hep_root::roofit::{
    Category, CategoryDiff, DataColumn, DataHist, DataHistAxis, DataSetData, Dataset, DatasetDiff,
    FitResult, FormulaVar, HistPdf, HypoTestInverterPoint, HypoTestInverterResult, HypoTestResult,
    ModelConfig, NamedSet, Node, NodeDiff, SamplingDistribution, SnapshotDiff, Variable,
    VariableDiff, Workspace, WorkspaceDiff,
};
use hep_root::write::{self, BranchKind, BranchSpec, Column, Compression, HistogramClass, Options};
use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyTuple};
use pyo3::IntoPyObjectExt;
use std::collections::HashMap;

pub fn object_kind_label(kind: ObjectKind) -> String {
    match kind {
        ObjectKind::Tree => "Tree".into(),
        ObjectKind::RNTuple => "RNTuple".into(),
        ObjectKind::Directory => "Directory".into(),
        ObjectKind::Histogram { dimension } => format!("Histogram{dimension}D"),
        ObjectKind::Profile { dimension } => format!("Profile{dimension}D"),
        ObjectKind::Efficiency => "Efficiency".into(),
        ObjectKind::Graph => "Graph".into(),
        ObjectKind::Graph2D => "Graph2D".into(),
        ObjectKind::FitResult => "FitResult".into(),
        ObjectKind::Variables => "Variables".into(),
        ObjectKind::Workspace => "Workspace".into(),
        ObjectKind::DataHist => "DataHist".into(),
        ObjectKind::DataSet => "DataSet".into(),
        ObjectKind::HistPdf => "HistPdf".into(),
        ObjectKind::FormulaVar => "FormulaVar".into(),
        ObjectKind::ModelConfig => "ModelConfig".into(),
        ObjectKind::HypoTestResult => "HypoTestResult".into(),
        ObjectKind::HypoTestInverterResult => "HypoTestInverterResult".into(),
        ObjectKind::Parameter => "Parameter".into(),
        ObjectKind::ObjString => "ObjString".into(),
        ObjectKind::Named => "Named".into(),
        ObjectKind::Vector => "Vector".into(),
        ObjectKind::Matrix => "Matrix".into(),
        ObjectKind::Collection => "Collection".into(),
        ObjectKind::Map => "Map".into(),
        ObjectKind::SparseHistogram => "SparseHistogram".into(),
        ObjectKind::NdHistogram => "NdHistogram".into(),
        ObjectKind::NotRead => "NotRead".into(),
        ObjectKind::Unknown => "Unknown".into(),
        _ => "Unknown".into(),
    }
}

/// Pre-decoded flat numeric column ready for zero-copy transfer to NumPy (`Vec<T>::into_pyarray`).
///
/// Built inside `py.detach(...)` so byte-to-scalar conversion runs without holding the Python GIL
/// and raw `Values.bytes` buffers are dropped immediately rather than held across NumPy allocation.
pub enum DecodedFlat {
    Bool(Vec<bool>),
    I8(Vec<i8>),
    U8(Vec<u8>),
    I16(Vec<i16>),
    U16(Vec<u16>),
    I32(Vec<i32>),
    U32(Vec<u32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl DecodedFlat {
    pub fn from_values(values: Values) -> hep_root::Result<Self> {
        let out = match values.kind {
            Kind::Bool => DecodedFlat::Bool(values.to_bool_vec()?),
            Kind::I8 => DecodedFlat::I8(values.to_i8_vec()?),
            Kind::U8 => DecodedFlat::U8(values.to_u8_vec()?),
            Kind::I16 => DecodedFlat::I16(values.to_i16_vec()?),
            Kind::U16 => DecodedFlat::U16(values.to_u16_vec()?),
            Kind::I32 => DecodedFlat::I32(values.to_i32_vec()?),
            Kind::U32 => DecodedFlat::U32(values.to_u32_vec()?),
            Kind::I64 => DecodedFlat::I64(values.to_i64_vec()?),
            Kind::U64 => DecodedFlat::U64(values.to_u64_vec()?),
            Kind::F32 => DecodedFlat::F32(values.to_f32_vec()?),
            Kind::F64 => DecodedFlat::F64(values.to_f64_vec()?),
        };
        drop(values);
        Ok(out)
    }

    pub fn into_pyarray_any<'py>(self, py: Python<'py>) -> Py<PyAny> {
        match self {
            DecodedFlat::Bool(v) => v.into_pyarray(py).into_any().unbind(),
            DecodedFlat::I8(v) => v.into_pyarray(py).into_any().unbind(),
            DecodedFlat::U8(v) => v.into_pyarray(py).into_any().unbind(),
            DecodedFlat::I16(v) => v.into_pyarray(py).into_any().unbind(),
            DecodedFlat::U16(v) => v.into_pyarray(py).into_any().unbind(),
            DecodedFlat::I32(v) => v.into_pyarray(py).into_any().unbind(),
            DecodedFlat::U32(v) => v.into_pyarray(py).into_any().unbind(),
            DecodedFlat::I64(v) => v.into_pyarray(py).into_any().unbind(),
            DecodedFlat::U64(v) => v.into_pyarray(py).into_any().unbind(),
            DecodedFlat::F32(v) => v.into_pyarray(py).into_any().unbind(),
            DecodedFlat::F64(v) => v.into_pyarray(py).into_any().unbind(),
        }
    }
}

/// Pre-decoded `Values` (flat or jagged with `i64` offsets computed off-GIL).
pub enum DecodedValues {
    Flat(DecodedFlat),
    Jagged {
        offsets: Vec<i64>,
        values: DecodedFlat,
    },
}

impl DecodedValues {
    pub fn from_values(mut values: Values) -> hep_root::Result<Self> {
        let counts = values.counts.take();
        let flat = DecodedFlat::from_values(values)?;
        if let Some(counts) = counts {
            let mut offsets = Vec::with_capacity(counts.len() + 1);
            let mut acc: i64 = 0;
            offsets.push(0);
            for c in counts {
                let delta = i64::try_from(c)
                    .map_err(|_| hep_root::Error::format(0, "jagged offset overflow"))?;
                acc = acc
                    .checked_add(delta)
                    .ok_or_else(|| hep_root::Error::format(0, "jagged offset overflow"))?;
                offsets.push(acc);
            }
            Ok(DecodedValues::Jagged {
                offsets,
                values: flat,
            })
        } else {
            Ok(DecodedValues::Flat(flat))
        }
    }
}

/// Pre-decoded `NestedValues` with `i64` offsets computed off-GIL.
pub struct DecodedNested {
    pub offsets: Vec<Vec<i64>>,
    pub values: DecodedFlat,
}

impl DecodedNested {
    pub fn from_nested(nested: NestedValues) -> hep_root::Result<Self> {
        let flat = DecodedFlat::from_values(Values {
            kind: nested.kind,
            bytes: nested.bytes,
            counts: None,
        })?;
        let mut offsets = Vec::with_capacity(nested.offsets.len());
        for level in nested.offsets {
            let v: Vec<i64> = level
                .into_iter()
                .map(|o| {
                    i64::try_from(o)
                        .map_err(|_| hep_root::Error::format(0, "nested offset overflow"))
                })
                .collect::<hep_root::Result<_>>()?;
            offsets.push(v);
        }
        Ok(DecodedNested {
            offsets,
            values: flat,
        })
    }
}

/// Pre-decoded RNTuple `FieldData` ready for zero-copy transfer into Python / NumPy.
pub enum DecodedFieldData {
    Values(DecodedFlat),
    Strings {
        offsets: Vec<i64>,
        bytes: Vec<u8>,
    },
    Collection {
        offsets: Vec<i64>,
        items: Box<DecodedFieldData>,
    },
    Array {
        size: usize,
        items: Box<DecodedFieldData>,
    },
    Optional {
        valid: Vec<bool>,
        items: Box<DecodedFieldData>,
    },
    Record {
        len: usize,
        fields: Vec<(String, DecodedFieldData)>,
    },
    Variant {
        tags: Vec<i64>,
        alternatives: Vec<DecodedFieldData>,
    },
    Streamed(Vec<StreamedObject>),
}

impl DecodedFieldData {
    pub fn from_field_data(data: FieldData) -> hep_root::Result<Self> {
        match data {
            FieldData::Values(v) => Ok(DecodedFieldData::Values(DecodedFlat::from_values(v)?)),
            FieldData::Strings { offsets, bytes } => {
                let offs = offsets
                    .into_iter()
                    .map(|o| {
                        i64::try_from(o)
                            .map_err(|_| hep_root::Error::format(0, "string offset overflow"))
                    })
                    .collect::<hep_root::Result<Vec<_>>>()?;
                Ok(DecodedFieldData::Strings {
                    offsets: offs,
                    bytes,
                })
            }
            FieldData::Collection { offsets, items } => {
                let offs = offsets
                    .into_iter()
                    .map(|o| {
                        i64::try_from(o)
                            .map_err(|_| hep_root::Error::format(0, "collection offset overflow"))
                    })
                    .collect::<hep_root::Result<Vec<_>>>()?;
                let decoded_items = Self::from_field_data(*items)?;
                Ok(DecodedFieldData::Collection {
                    offsets: offs,
                    items: Box::new(decoded_items),
                })
            }
            FieldData::Array { size, items } => Ok(DecodedFieldData::Array {
                size,
                items: Box::new(Self::from_field_data(*items)?),
            }),
            FieldData::Optional { valid, items } => Ok(DecodedFieldData::Optional {
                valid,
                items: Box::new(Self::from_field_data(*items)?),
            }),
            FieldData::Record { fields, len } => {
                let decoded_fields = fields
                    .into_iter()
                    .map(|(n, fd)| Ok((n, Self::from_field_data(fd)?)))
                    .collect::<hep_root::Result<Vec<_>>>()?;
                Ok(DecodedFieldData::Record {
                    len,
                    fields: decoded_fields,
                })
            }
            FieldData::Variant { tags, alternatives } => {
                let tags_i64: Vec<i64> = tags.into_iter().map(|t| t as i64).collect();
                let alts = alternatives
                    .into_iter()
                    .map(Self::from_field_data)
                    .collect::<hep_root::Result<Vec<_>>>()?;
                Ok(DecodedFieldData::Variant {
                    tags: tags_i64,
                    alternatives: alts,
                })
            }
            FieldData::Streamed(objs) => Ok(DecodedFieldData::Streamed(objs)),
            _ => Err(hep_root::Error::Unsupported(
                "unsupported FieldData variant".into(),
            )),
        }
    }
}

/// Convert `DecodedValues` into `("flat", ndarray)` or `("jagged", (offsets_i64_ndarray, values_ndarray))`
/// with zero Rust->NumPy copy.
pub fn decoded_values_to_py<'py>(py: Python<'py>, decoded: DecodedValues) -> PyResult<Py<PyAny>> {
    match decoded {
        DecodedValues::Flat(flat) => {
            let arr = flat.into_pyarray_any(py);
            Ok(
                PyTuple::new(py, &["flat".into_pyobject(py)?.into_any().unbind(), arr])?
                    .into_any()
                    .unbind(),
            )
        }
        DecodedValues::Jagged { offsets, values } => {
            let off_arr = offsets.into_pyarray(py).into_any().unbind();
            let val_arr = values.into_pyarray_any(py);
            let inner = PyTuple::new(py, &[off_arr, val_arr])?.into_any().unbind();
            Ok(PyTuple::new(
                py,
                &["jagged".into_pyobject(py)?.into_any().unbind(), inner],
            )?
            .into_any()
            .unbind())
        }
    }
}

/// Convert `DecodedNested` into `("nested", ([offsets_0, offsets_1, ...], values_ndarray))`
/// with zero Rust->NumPy copy.
pub fn decoded_nested_to_py<'py>(py: Python<'py>, decoded: DecodedNested) -> PyResult<Py<PyAny>> {
    let flat = decoded.values.into_pyarray_any(py);
    let py_offs: Vec<Py<PyAny>> = decoded
        .offsets
        .into_iter()
        .map(|v| v.into_pyarray(py).into_any().unbind())
        .collect();
    let offs_list = PyList::new(py, py_offs)?.into_any().unbind();
    let inner = PyTuple::new(py, &[offs_list, flat])?.into_any().unbind();
    Ok(PyTuple::new(
        py,
        &["nested".into_pyobject(py)?.into_any().unbind(), inner],
    )?
    .into_any()
    .unbind())
}

/// Turns the objects of one streamed record into dicts.
///
/// Every object read through a pointer becomes one dict that all pointers to it share, also when objects point back
/// at each other (a workspace's functions and variables do): copying the target at each pointer instead would grow
/// exponentially with the size of the file.
struct ObjectDicts<'py, 'o> {
    py: Python<'py>,
    objects: &'o [Option<Object>],
    dicts: Vec<Option<Bound<'py, PyDict>>>,
    /// Objects that have a dict which is still empty.
    unfilled: Vec<usize>,
}

impl<'py, 'o> ObjectDicts<'py, 'o> {
    fn new(py: Python<'py>, objects: &'o [Option<Object>]) -> Self {
        ObjectDicts {
            py,
            objects,
            dicts: vec![None; objects.len()],
            unfilled: Vec::new(),
        }
    }

    /// The dict of object `index`, filled in by the next [`Self::fill_all`]; `None` for a null pointer.
    fn pointee(&mut self, index: Option<usize>) -> Option<Bound<'py, PyDict>> {
        let index = index.filter(|&i| matches!(self.objects.get(i), Some(Some(_))))?;
        let dict = self.dicts[index].get_or_insert_with(|| {
            self.unfilled.push(index);
            PyDict::new(self.py)
        });
        Some(dict.clone())
    }

    fn fill_all(&mut self) -> PyResult<()> {
        let objects = self.objects;
        while let Some(index) = self.unfilled.pop() {
            if let (Some(dict), Some(object)) = (self.dicts[index].clone(), &objects[index]) {
                self.fill(&dict, object)?;
            }
        }
        Ok(())
    }

    fn fill(&mut self, dict: &Bound<'py, PyDict>, object: &Object) -> PyResult<()> {
        dict.set_item("_class", object.class.as_str())?;
        if !object.bases.is_empty() {
            let bases = PyList::empty(self.py);
            for base in &object.bases {
                bases.append(self.embedded(base)?)?;
            }
            dict.set_item("_bases", bases)?;
        }
        for (name, value) in &object.members {
            dict.set_item(name.as_str(), self.value(value)?)?;
        }
        Ok(())
    }

    /// An object held by value; the reader bounds how deep these nest.
    fn embedded(&mut self, object: &Object) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(self.py);
        self.fill(&dict, object)?;
        Ok(dict)
    }

    fn value(&mut self, value: &Value) -> PyResult<Bound<'py, PyAny>> {
        let py = self.py;
        match value {
            Value::Bool(b) => b.into_bound_py_any(py),
            Value::Int(i) => i.into_bound_py_any(py),
            Value::UInt(u) => u.into_bound_py_any(py),
            Value::Float(f) => f.into_bound_py_any(py),
            Value::Str(s) => s.into_bound_py_any(py),
            Value::Doubles(v) => Ok(v.clone().into_pyarray(py).into_any()),
            Value::Array(items) => {
                let list = PyList::empty(py);
                for item in items {
                    list.append(self.value(item)?)?;
                }
                Ok(list.into_any())
            }
            Value::Object(object) => Ok(self.embedded(object)?.into_any()),
            Value::Pointer(index) => self.pointee(Some(*index)).into_bound_py_any(py),
            _ => Ok(py.None().into_bound(py)),
        }
    }
}

/// Convert a `StreamedObject` (from `read_streamed`, unsplit tree branches, or RNTuple `Structure::Streamer`)
/// into nested Python dicts/lists/NumPy arrays.
pub fn streamed_to_py(py: Python<'_>, obj: &StreamedObject) -> PyResult<Py<PyAny>> {
    let root = obj
        .objects()
        .iter()
        .position(|o| o.as_ref().is_some_and(|o| std::ptr::eq(o, obj.root())));
    let mut dicts = ObjectDicts::new(py, obj.objects());
    let dict = dicts.pointee(root);
    dicts.fill_all()?;
    dict.into_py_any(py)
}

/// Whether a value made of dicts and lists contains itself.
#[pyfunction]
pub fn contains_itself(value: Bound<'_, PyAny>) -> bool {
    enum State {
        Open,
        Finished,
    }
    let mut states: HashMap<*mut pyo3::ffi::PyObject, State> = HashMap::new();
    let mut stack = vec![(value, false)];
    while let Some((item, leaving)) = stack.pop() {
        let id = item.as_ptr();
        if leaving {
            states.insert(id, State::Finished);
            continue;
        }
        let children = if let Ok(dict) = item.cast::<PyDict>() {
            dict.values()
        } else if let Ok(list) = item.cast::<PyList>() {
            list.clone()
        } else {
            continue;
        };
        match states.get(&id) {
            Some(State::Open) => return true,
            Some(State::Finished) => {}
            None => {
                states.insert(id, State::Open);
                stack.push((item, true));
                stack.extend(children.iter().map(|child| (child, false)));
            }
        }
    }
    false
}

/// Convert pre-decoded RNTuple `DecodedFieldData` into a tagged Python structure with zero-copy NumPy buffers.
pub fn decoded_field_data_to_py<'py>(
    py: Python<'py>,
    data: DecodedFieldData,
) -> PyResult<Py<PyAny>> {
    match data {
        DecodedFieldData::Values(flat) => {
            let arr = flat.into_pyarray_any(py);
            Ok(
                PyTuple::new(py, &["values".into_pyobject(py)?.into_any().unbind(), arr])?
                    .into_any()
                    .unbind(),
            )
        }
        DecodedFieldData::Strings { offsets, bytes } => {
            let off_arr = offsets.into_pyarray(py).into_any().unbind();
            let raw = PyBytes::new(py, &bytes).into_any().unbind();
            let inner = PyTuple::new(py, &[off_arr, raw])?.into_any().unbind();
            Ok(PyTuple::new(
                py,
                &["strings".into_pyobject(py)?.into_any().unbind(), inner],
            )?
            .into_any()
            .unbind())
        }
        DecodedFieldData::Collection { offsets, items } => {
            let off_arr = offsets.into_pyarray(py).into_any().unbind();
            let inner_py = decoded_field_data_to_py(py, *items)?;
            let inner = PyTuple::new(py, &[off_arr, inner_py])?.into_any().unbind();
            Ok(PyTuple::new(
                py,
                &["collection".into_pyobject(py)?.into_any().unbind(), inner],
            )?
            .into_any()
            .unbind())
        }
        DecodedFieldData::Array { size, items } => {
            let inner_py = decoded_field_data_to_py(py, *items)?;
            let inner = PyTuple::new(py, &[size.into_pyobject(py)?.into_any().unbind(), inner_py])?
                .into_any()
                .unbind();
            Ok(
                PyTuple::new(py, &["array".into_pyobject(py)?.into_any().unbind(), inner])?
                    .into_any()
                    .unbind(),
            )
        }
        DecodedFieldData::Optional { valid, items } => {
            let valid_arr = valid.into_pyarray(py).into_any().unbind();
            let inner_py = decoded_field_data_to_py(py, *items)?;
            let inner = PyTuple::new(py, &[valid_arr, inner_py])?
                .into_any()
                .unbind();
            Ok(PyTuple::new(
                py,
                &["optional".into_pyobject(py)?.into_any().unbind(), inner],
            )?
            .into_any()
            .unbind())
        }
        DecodedFieldData::Record { fields, len } => {
            let py_fields: Vec<Py<PyAny>> = fields
                .into_iter()
                .map(|(n, fd)| {
                    let val = decoded_field_data_to_py(py, fd)?;
                    Ok(
                        PyTuple::new(py, &[n.into_pyobject(py)?.into_any().unbind(), val])?
                            .into_any()
                            .unbind(),
                    )
                })
                .collect::<PyResult<_>>()?;
            let inner = PyTuple::new(
                py,
                &[
                    len.into_pyobject(py)?.into_any().unbind(),
                    PyList::new(py, py_fields)?.into_any().unbind(),
                ],
            )?
            .into_any()
            .unbind();
            Ok(PyTuple::new(
                py,
                &["record".into_pyobject(py)?.into_any().unbind(), inner],
            )?
            .into_any()
            .unbind())
        }
        DecodedFieldData::Variant { tags, alternatives } => {
            let tags_arr = tags.into_pyarray(py).into_any().unbind();
            let alts: Vec<Py<PyAny>> = alternatives
                .into_iter()
                .map(|a| decoded_field_data_to_py(py, a))
                .collect::<PyResult<_>>()?;
            let inner = PyTuple::new(py, &[tags_arr, PyList::new(py, alts)?.into_any().unbind()])?
                .into_any()
                .unbind();
            Ok(PyTuple::new(
                py,
                &["variant".into_pyobject(py)?.into_any().unbind(), inner],
            )?
            .into_any()
            .unbind())
        }
        DecodedFieldData::Streamed(objs) => {
            let list: Vec<Py<PyAny>> = objs
                .iter()
                .map(|o| streamed_to_py(py, o))
                .collect::<PyResult<_>>()?;
            Ok(PyTuple::new(
                py,
                &[
                    "streamed".into_pyobject(py)?.into_any().unbind(),
                    PyList::new(py, list)?.into_any().unbind(),
                ],
            )?
            .into_any()
            .unbind())
        }
    }
}

// ---------------------------------------------------------------------------
// Histograms, profiles, efficiencies, graphs, analysis objects, RooFit

pub fn axis_to_dict<'py>(py: Python<'py>, a: &Axis) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", &a.name)?;
    d.set_item("title", &a.title)?;
    d.set_item("bins", a.bins)?;
    d.set_item("min", a.min)?;
    d.set_item("max", a.max)?;
    d.set_item("edges", a.bin_edges().into_pyarray(py))?;
    d.set_item("variable_edges", !a.edges.is_empty())?;
    d.set_item("labels", &a.labels)?;
    Ok(d.into_any().unbind())
}

fn bin_error_option_str(o: BinErrorOption) -> &'static str {
    match o {
        BinErrorOption::Normal => "Normal",
        BinErrorOption::Poisson => "Poisson",
        BinErrorOption::Poisson2 => "Poisson2",
    }
}

fn parse_bin_error_option(s: &str) -> BinErrorOption {
    match s {
        "Poisson" => BinErrorOption::Poisson,
        "Poisson2" => BinErrorOption::Poisson2,
        _ => BinErrorOption::Normal,
    }
}

fn axis_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Axis> {
    let name: String = obj.getattr("name")?.extract()?;
    let title: String = obj.getattr("title")?.extract()?;
    let bins: usize = obj.getattr("bins")?.extract()?;
    let min: f64 = obj.getattr("min")?.extract()?;
    let max: f64 = obj.getattr("max")?.extract()?;
    let variable_edges: bool = obj.getattr("variable_edges")?.extract()?;
    let edges: Vec<f64> = if variable_edges {
        obj.getattr("edges")?.extract()?
    } else {
        Vec::new()
    };
    let labels: Vec<(usize, String)> = obj.getattr("labels")?.extract()?;
    Ok(Axis {
        name,
        title,
        bins,
        min,
        max,
        edges,
        labels,
        attributes: Default::default(),
    })
}

pub fn any_histogram_from_py(obj: &Bound<'_, PyAny>) -> PyResult<AnyHistogram> {
    let class_name: String = obj.getattr("class_name")?.extract()?;
    let name: String = obj.getattr("name")?.extract()?;
    let title: String = obj.getattr("title")?.extract()?;
    let dimension: usize = obj.getattr("dimension")?.extract()?;
    let entries: f64 = obj.getattr("entries")?.extract()?;
    let axes_obj = obj.getattr("axes")?;
    let mut axes: Vec<Axis> = axes_obj
        .try_iter()?
        .map(|a| axis_from_py(&a?))
        .collect::<PyResult<_>>()?;
    while axes.len() < 3 {
        axes.push(Axis {
            name: match axes.len() {
                0 => "xaxis".into(),
                1 => "yaxis".into(),
                _ => "zaxis".into(),
            },
            bins: 1,
            min: 0.0,
            max: 1.0,
            ..Axis::default()
        });
    }
    let contents: Vec<f64> = obj.getattr("contents")?.extract()?;
    let sumw2: Vec<f64> = obj.getattr("sumw2")?.extract()?;
    let stats: Vec<f64> = obj.getattr("stats")?.extract()?;
    let bin_error_option_s: String = obj.getattr("bin_error_option")?.extract()?;
    let bin_error_option = parse_bin_error_option(&bin_error_option_s);
    let stat = |idx: usize| stats.get(idx).copied().unwrap_or(0.0);
    let mut axes_iter = axes.into_iter();
    let x_axis = axes_iter.next().unwrap();
    let y_axis = axes_iter.next().unwrap();
    let z_axis = axes_iter.next().unwrap();

    match dimension {
        1 => Ok(AnyHistogram::One(Histogram1D {
            class_name,
            name,
            title,
            bins: x_axis.bins,
            x_min: x_axis.min,
            x_max: x_axis.max,
            edges: x_axis.edges.clone(),
            entries,
            contents,
            sumw2,
            x_axis,
            y_axis,
            z_axis,
            tsumw: stat(0),
            tsumw2: stat(1),
            tsumwx: stat(2),
            tsumwx2: stat(3),
            bin_error_option,
        })),
        2 => Ok(AnyHistogram::Two(Histogram2D {
            class_name,
            name,
            title,
            x_axis,
            y_axis,
            z_axis,
            entries,
            contents,
            sumw2,
            tsumw: stat(0),
            tsumw2: stat(1),
            tsumwx: stat(2),
            tsumwx2: stat(3),
            tsumwy: stat(4),
            tsumwy2: stat(5),
            tsumwxy: stat(6),
            bin_error_option,
        })),
        3 => Ok(AnyHistogram::Three(Histogram3D {
            class_name,
            name,
            title,
            x_axis,
            y_axis,
            z_axis,
            entries,
            contents,
            sumw2,
            tsumw: stat(0),
            tsumw2: stat(1),
            tsumwx: stat(2),
            tsumwx2: stat(3),
            tsumwy: stat(4),
            tsumwy2: stat(5),
            tsumwxy: stat(6),
            tsumwz: stat(7),
            tsumwz2: stat(8),
            tsumwxz: stat(9),
            tsumwyz: stat(10),
            bin_error_option,
        })),
        d => Err(PyValueError::new_err(format!(
            "unsupported histogram dimension {d}"
        ))),
    }
}

pub fn any_histogram_to_dict<'py>(py: Python<'py>, h: &AnyHistogram) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    let (class_name, name, title, dim, entries, stats, opt, axes, contents, sumw2): (
        &str,
        &str,
        &str,
        usize,
        f64,
        Vec<f64>,
        BinErrorOption,
        Vec<&Axis>,
        &[f64],
        &[f64],
    ) = match h {
        AnyHistogram::One(h) => (
            &h.class_name,
            &h.name,
            &h.title,
            1,
            h.entries,
            vec![h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2],
            h.bin_error_option,
            vec![&h.x_axis, &h.y_axis, &h.z_axis],
            &h.contents,
            &h.sumw2,
        ),
        AnyHistogram::Two(h) => (
            &h.class_name,
            &h.name,
            &h.title,
            2,
            h.entries,
            vec![
                h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy,
            ],
            h.bin_error_option,
            vec![&h.x_axis, &h.y_axis, &h.z_axis],
            &h.contents,
            &h.sumw2,
        ),
        AnyHistogram::Three(h) => (
            &h.class_name,
            &h.name,
            &h.title,
            3,
            h.entries,
            vec![
                h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy, h.tsumwz,
                h.tsumwz2, h.tsumwxz, h.tsumwyz,
            ],
            h.bin_error_option,
            vec![&h.x_axis, &h.y_axis, &h.z_axis],
            &h.contents,
            &h.sumw2,
        ),
    };
    d.set_item("class_name", class_name)?;
    d.set_item("name", name)?;
    d.set_item("title", title)?;
    d.set_item("dimension", dim)?;
    d.set_item("entries", entries)?;
    d.set_item(
        "axes",
        PyList::new(
            py,
            axes.into_iter()
                .map(|a| axis_to_dict(py, a))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item("contents", contents.to_vec().into_pyarray(py))?;
    d.set_item("sumw2", sumw2.to_vec().into_pyarray(py))?;
    d.set_item("stats", stats.into_pyarray(py))?;
    d.set_item("bin_error_option", bin_error_option_str(opt))?;
    Ok(d.into_any().unbind())
}

fn profile_mode_str(m: ProfileErrorMode) -> &'static str {
    match m {
        ProfileErrorMode::Mean => "Mean",
        ProfileErrorMode::Spread => "Spread",
        ProfileErrorMode::SpreadI => "SpreadI",
        ProfileErrorMode::SpreadG => "SpreadG",
    }
}

fn fill_profile_dict<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    bins: &ProfileBins,
    range: [f64; 2],
    tsum: [f64; 2],
) -> PyResult<()> {
    let n = bins.bin_entries.len();
    let values: Vec<f64> = (0..n).map(|c| bins.content(c)).collect();
    let errors: Vec<f64> = (0..n).map(|c| bins.error(c)).collect();
    let neff: Vec<f64> = (0..n).map(|c| bins.effective_entries(c)).collect();
    d.set_item("bin_entries", bins.bin_entries.clone().into_pyarray(py))?;
    d.set_item("bin_sumw2", bins.bin_sumw2.clone().into_pyarray(py))?;
    d.set_item("error_mode", profile_mode_str(bins.error_mode))?;
    d.set_item("values", values.into_pyarray(py))?;
    d.set_item("errors", errors.into_pyarray(py))?;
    d.set_item("effective_entries", neff.into_pyarray(py))?;
    d.set_item("range", (range[0], range[1]))?;
    d.set_item("profile_stats", (tsum[0], tsum[1]))?;
    Ok(())
}

pub fn profile1d_to_dict<'py>(py: Python<'py>, p: Profile) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item(
        "histogram",
        any_histogram_to_dict(py, &AnyHistogram::One(p.histogram))?,
    )?;
    fill_profile_dict(py, &d, &p.bins, [p.y_min, p.y_max], [p.tsumwy, p.tsumwy2])?;
    Ok(d.into_any().unbind())
}

pub fn profile2d_to_dict<'py>(py: Python<'py>, p: Profile2D) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item(
        "histogram",
        any_histogram_to_dict(py, &AnyHistogram::Two(p.histogram))?,
    )?;
    fill_profile_dict(py, &d, &p.bins, [p.z_min, p.z_max], [p.tsumwz, p.tsumwz2])?;
    Ok(d.into_any().unbind())
}

pub fn profile3d_to_dict<'py>(py: Python<'py>, p: Profile3D) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item(
        "histogram",
        any_histogram_to_dict(py, &AnyHistogram::Three(p.histogram))?,
    )?;
    fill_profile_dict(py, &d, &p.bins, [p.t_min, p.t_max], [p.tsumwt, p.tsumwt2])?;
    Ok(d.into_any().unbind())
}

fn eff_stat_str(s: EfficiencyStatistic) -> &'static str {
    match s {
        EfficiencyStatistic::ClopperPearson => "ClopperPearson",
        EfficiencyStatistic::Normal => "Normal",
        EfficiencyStatistic::Wilson => "Wilson",
        EfficiencyStatistic::AgrestiCoull => "AgrestiCoull",
        EfficiencyStatistic::FeldmanCousins => "FeldmanCousins",
        EfficiencyStatistic::BayesianJeffrey => "BayesianJeffrey",
        EfficiencyStatistic::BayesianUniform => "BayesianUniform",
        EfficiencyStatistic::Bayesian => "Bayesian",
        EfficiencyStatistic::MidP => "MidP",
    }
}

pub fn efficiency_to_dict<'py>(py: Python<'py>, e: &Efficiency) -> PyResult<Py<PyAny>> {
    let ncells = e.total.contents().len();
    let mut vals = Vec::with_capacity(ncells);
    let mut lo = Vec::with_capacity(ncells);
    let mut hi = Vec::with_capacity(ncells);
    for b in 0..ncells {
        match e.interval(b) {
            Ok(iv) => {
                vals.push(iv.efficiency);
                lo.push(iv.error_low);
                hi.push(iv.error_up);
            }
            Err(_) => {
                vals.push(f64::NAN);
                lo.push(f64::NAN);
                hi.push(f64::NAN);
            }
        }
    }
    let d = PyDict::new(py);
    d.set_item("class_name", &e.class_name)?;
    d.set_item("name", &e.name)?;
    d.set_item("title", &e.title)?;
    d.set_item("dimension", e.dimension())?;
    d.set_item("passed", any_histogram_to_dict(py, &e.passed)?)?;
    d.set_item("total", any_histogram_to_dict(py, &e.total)?)?;
    d.set_item("statistic", eff_stat_str(e.statistic))?;
    d.set_item("confidence_level", e.confidence_level)?;
    d.set_item("beta_alpha", e.beta_alpha)?;
    d.set_item("beta_beta", e.beta_beta)?;
    d.set_item("beta_bin_parameters", &e.beta_bin_parameters)?;
    d.set_item("weight", e.weight)?;
    d.set_item("uses_weights", e.uses_weights)?;
    d.set_item("is_bayesian", e.is_bayesian)?;
    d.set_item("posterior_mode", e.posterior_mode)?;
    d.set_item("shortest_interval", e.shortest_interval)?;
    d.set_item("uses_bin_prior", e.uses_bin_prior)?;
    d.set_item("values", vals.into_pyarray(py))?;
    d.set_item("errors_low", lo.into_pyarray(py))?;
    d.set_item("errors_high", hi.into_pyarray(py))?;
    Ok(d.into_any().unbind())
}

pub fn graph_to_dict<'py>(py: Python<'py>, g: Graph) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("class_name", g.class_name)?;
    d.set_item("name", g.name)?;
    d.set_item("title", g.title)?;
    d.set_item("x", g.x.into_pyarray(py))?;
    d.set_item("y", g.y.into_pyarray(py))?;
    d.set_item("z", py.None())?;
    d.set_item("ex_low", g.ex_low.into_pyarray(py))?;
    d.set_item("ex_high", g.ex_high.into_pyarray(py))?;
    d.set_item("ey_low", g.ey_low.into_pyarray(py))?;
    d.set_item("ey_high", g.ey_high.into_pyarray(py))?;
    d.set_item("ez_low", py.None())?;
    d.set_item("ez_high", py.None())?;
    d.set_item("minimum", g.minimum)?;
    d.set_item("maximum", g.maximum)?;
    Ok(d.into_any().unbind())
}

pub fn graph2d_to_dict<'py>(py: Python<'py>, g: Graph2D) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("class_name", g.class_name)?;
    d.set_item("name", g.name)?;
    d.set_item("title", g.title)?;
    d.set_item("x", g.x.into_pyarray(py))?;
    d.set_item("y", g.y.into_pyarray(py))?;
    d.set_item("z", g.z.into_pyarray(py))?;
    d.set_item("ex_low", g.ex_low.into_pyarray(py))?;
    d.set_item("ex_high", g.ex_high.into_pyarray(py))?;
    d.set_item("ey_low", g.ey_low.into_pyarray(py))?;
    d.set_item("ey_high", g.ey_high.into_pyarray(py))?;
    d.set_item("ez_low", g.ez_low.into_pyarray(py))?;
    d.set_item("ez_high", g.ez_high.into_pyarray(py))?;
    d.set_item("minimum", g.minimum)?;
    d.set_item("maximum", g.maximum)?;
    Ok(d.into_any().unbind())
}

pub fn variable_to_dict<'py>(py: Python<'py>, v: &Variable) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", &v.name)?;
    d.set_item("title", &v.title)?;
    d.set_item("value", v.value)?;
    d.set_item("error", v.error)?;
    d.set_item("has_error", v.has_error)?;
    d.set_item("error_low", v.error_low)?;
    d.set_item("error_high", v.error_high)?;
    d.set_item("has_asym_error", v.has_asym_error)?;
    d.set_item("min", v.min)?;
    d.set_item("max", v.max)?;
    d.set_item("constant", v.constant)?;
    Ok(d.into_any().unbind())
}

pub fn fit_result_to_dict<'py>(py: Python<'py>, f: FitResult) -> PyResult<Py<PyAny>> {
    let n = f.final_parameters.len();
    let d = PyDict::new(py);
    d.set_item("name", &f.name)?;
    d.set_item("title", &f.title)?;
    d.set_item("status", f.status)?;
    d.set_item("covariance_quality", f.covariance_quality)?;
    d.set_item("min_nll", f.min_nll)?;
    d.set_item("edm", f.edm)?;
    d.set_item("invalid_nll", f.invalid_nll)?;
    d.set_item("status_history", &f.status_history)?;
    d.set_item(
        "constant_parameters",
        PyList::new(
            py,
            f.constant_parameters
                .iter()
                .map(|v| variable_to_dict(py, v))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "initial_parameters",
        PyList::new(
            py,
            f.initial_parameters
                .iter()
                .map(|v| variable_to_dict(py, v))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "final_parameters",
        PyList::new(
            py,
            f.final_parameters
                .iter()
                .map(|v| variable_to_dict(py, v))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    if f.correlation.len() == n * n && n > 0 {
        let corr = f.correlation.into_pyarray(py).reshape([n, n])?;
        d.set_item("correlation", corr)?;
    } else {
        d.set_item("correlation", f.correlation.into_pyarray(py))?;
    }
    if f.covariance.len() == n * n && n > 0 {
        let cov = f.covariance.into_pyarray(py).reshape([n, n])?;
        d.set_item("covariance", cov)?;
    } else {
        d.set_item("covariance", f.covariance.into_pyarray(py))?;
    }
    d.set_item(
        "global_correlations",
        f.global_correlations.into_pyarray(py),
    )?;
    Ok(d.into_any().unbind())
}

fn node_to_dict<'py>(py: Python<'py>, n: &Node) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("class_name", &n.class_name)?;
    d.set_item("name", &n.name)?;
    d.set_item("title", &n.title)?;
    Ok(d.into_any().unbind())
}

fn category_to_dict<'py>(py: Python<'py>, c: &Category) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", &c.name)?;
    d.set_item("title", &c.title)?;
    d.set_item("states", &c.states)?;
    d.set_item("index", c.index)?;
    Ok(d.into_any().unbind())
}

fn dataset_to_dict<'py>(py: Python<'py>, ds: &Dataset) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("class_name", &ds.class_name)?;
    d.set_item("name", &ds.name)?;
    d.set_item("title", &ds.title)?;
    d.set_item("entries", ds.entries)?;
    d.set_item("tree", &ds.tree)?;
    d.set_item("sum_entries", ds.sum_entries)?;
    d.set_item("weight_variable", &ds.weight_variable)?;
    Ok(d.into_any().unbind())
}

fn named_set_to_dict<'py>(py: Python<'py>, ns: &NamedSet) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", &ns.name)?;
    d.set_item("members", &ns.members)?;
    d.set_item(
        "variables",
        PyList::new(
            py,
            ns.variables
                .iter()
                .map(|v| variable_to_dict(py, v))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    Ok(d.into_any().unbind())
}

pub fn data_hist_axis_to_dict<'py>(py: Python<'py>, axis: &DataHistAxis) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    match axis {
        DataHistAxis::Real {
            name,
            title,
            bins,
            min,
            max,
            edges,
            uniform,
        } => {
            d.set_item("kind", "Real")?;
            d.set_item("name", name)?;
            d.set_item("title", title)?;
            d.set_item("bins", *bins)?;
            d.set_item("min", *min)?;
            d.set_item("max", *max)?;
            d.set_item("edges", edges.clone().into_pyarray(py))?;
            d.set_item("uniform", *uniform)?;
            d.set_item("states", Vec::<(String, i32)>::new())?;
        }
        DataHistAxis::Category {
            name,
            title,
            states,
        } => {
            d.set_item("kind", "Category")?;
            d.set_item("name", name)?;
            d.set_item("title", title)?;
            d.set_item("bins", states.len())?;
            d.set_item("min", py.None())?;
            d.set_item("max", py.None())?;
            d.set_item("edges", py.None())?;
            d.set_item("uniform", false)?;
            d.set_item("states", states)?;
        }
    }
    Ok(d.into_any().unbind())
}

pub fn data_hist_to_dict<'py>(py: Python<'py>, dh: DataHist) -> PyResult<Py<PyAny>> {
    let bin_errors = dh.bin_errors();
    let d = PyDict::new(py);
    d.set_item("name", dh.name)?;
    d.set_item("title", dh.title)?;
    d.set_item(
        "axes",
        PyList::new(
            py,
            dh.axes
                .iter()
                .map(|a| data_hist_axis_to_dict(py, a))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item("weights", dh.weights.into_pyarray(py))?;
    d.set_item("sumw2", dh.sumw2.into_pyarray(py))?;
    d.set_item("errors_low", dh.errors_low.into_pyarray(py))?;
    d.set_item("errors_high", dh.errors_high.into_pyarray(py))?;
    d.set_item("bin_volumes", dh.bin_volumes.into_pyarray(py))?;
    d.set_item("bin_errors", bin_errors.into_pyarray(py))?;
    d.set_item("sum_entries", dh.sum_entries)?;
    Ok(d.into_any().unbind())
}

pub fn data_column_to_dict<'py>(py: Python<'py>, col: DataColumn) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    match col {
        DataColumn::Real {
            name,
            title,
            values,
        } => {
            d.set_item("kind", "Real")?;
            d.set_item("name", name)?;
            d.set_item("title", title)?;
            d.set_item("values", values.into_pyarray(py))?;
            d.set_item("states", Vec::<(String, i32)>::new())?;
            d.set_item("indices", py.None())?;
        }
        DataColumn::Category {
            name,
            title,
            states,
            indices,
        } => {
            d.set_item("kind", "Category")?;
            d.set_item("name", name)?;
            d.set_item("title", title)?;
            d.set_item("values", py.None())?;
            d.set_item("states", states)?;
            d.set_item("indices", indices.into_pyarray(py))?;
        }
    }
    Ok(d.into_any().unbind())
}

pub fn data_set_to_dict<'py>(py: Python<'py>, ds: DataSetData) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", ds.name)?;
    d.set_item("title", ds.title)?;
    d.set_item("store_class", ds.store_class)?;
    d.set_item("entries", ds.entries)?;
    d.set_item("sum_entries", ds.sum_entries)?;
    d.set_item("weight_variable", ds.weight_variable)?;
    d.set_item(
        "columns",
        PyList::new(
            py,
            ds.columns
                .into_iter()
                .map(|c| data_column_to_dict(py, c))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    match ds.weights {
        Some(w) => d.set_item("weights", w.into_pyarray(py))?,
        None => d.set_item("weights", py.None())?,
    }
    match ds.weight_errors_low {
        Some(w) => d.set_item("weight_errors_low", w.into_pyarray(py))?,
        None => d.set_item("weight_errors_low", py.None())?,
    }
    match ds.weight_errors_high {
        Some(w) => d.set_item("weight_errors_high", w.into_pyarray(py))?,
        None => d.set_item("weight_errors_high", py.None())?,
    }
    Ok(d.into_any().unbind())
}

pub fn hist_pdf_to_dict<'py>(py: Python<'py>, hp: HistPdf) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", hp.name)?;
    d.set_item("title", hp.title)?;
    d.set_item("data_hist", data_hist_to_dict(py, hp.data_hist)?)?;
    d.set_item("interpolation_order", hp.interpolation_order)?;
    d.set_item("unit_norm", hp.unit_norm)?;
    d.set_item("cdf_boundaries", hp.cdf_boundaries)?;
    d.set_item("pdf_observables", hp.pdf_observables)?;
    d.set_item("hist_observables", hp.hist_observables)?;
    Ok(d.into_any().unbind())
}

pub fn formula_var_to_dict<'py>(py: Python<'py>, fv: FormulaVar) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", fv.name)?;
    d.set_item("title", fv.title)?;
    d.set_item("expression", fv.expression)?;
    d.set_item("dependents", fv.dependents)?;
    d.set_item("servers", fv.servers)?;
    Ok(d.into_any().unbind())
}

pub fn model_config_to_dict<'py>(py: Python<'py>, mc: ModelConfig) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", mc.name)?;
    d.set_item("title", mc.title)?;
    d.set_item("pdf_name", mc.pdf_name)?;
    d.set_item("prior_pdf_name", mc.prior_pdf_name)?;
    d.set_item("data_name", mc.data_name)?;
    d.set_item("proto_data_name", mc.proto_data_name)?;
    d.set_item("snapshot_name", mc.snapshot_name)?;
    d.set_item("poi_set", mc.poi_set)?;
    d.set_item("nuisance_set", mc.nuisance_set)?;
    d.set_item("observables_set", mc.observables_set)?;
    d.set_item("global_observables_set", mc.global_observables_set)?;
    d.set_item(
        "conditional_observables_set",
        mc.conditional_observables_set,
    )?;
    d.set_item("constraint_parameters_set", mc.constraint_parameters_set)?;
    d.set_item("external_constraints_set", mc.external_constraints_set)?;
    d.set_item("poi", mc.poi)?;
    d.set_item("nuisance_parameters", mc.nuisance_parameters)?;
    d.set_item("observables", mc.observables)?;
    d.set_item("global_observables", mc.global_observables)?;
    Ok(d.into_any().unbind())
}

pub fn sampling_distribution_to_dict<'py>(
    py: Python<'py>,
    sd: SamplingDistribution,
) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", sd.name)?;
    d.set_item("title", sd.title)?;
    d.set_item("var_name", sd.var_name)?;
    d.set_item("values", sd.values.into_pyarray(py))?;
    d.set_item("weights", sd.weights.into_pyarray(py))?;
    Ok(d.into_any().unbind())
}

pub fn hypo_test_result_to_dict<'py>(py: Python<'py>, r: HypoTestResult) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", r.name)?;
    d.set_item("title", r.title)?;
    d.set_item("null_pvalue", r.null_pvalue)?;
    d.set_item("alternate_pvalue", r.alternate_pvalue)?;
    d.set_item("null_pvalue_error", r.null_pvalue_error)?;
    d.set_item("alternate_pvalue_error", r.alternate_pvalue_error)?;
    d.set_item("test_statistic_data", r.test_statistic_data)?;
    d.set_item("pvalue_is_right_tail", r.pvalue_is_right_tail)?;
    d.set_item("background_is_alt", r.background_is_alt)?;
    match r.null_distribution {
        Some(sd) => d.set_item("null_distribution", sampling_distribution_to_dict(py, sd)?)?,
        None => d.set_item("null_distribution", py.None())?,
    }
    match r.alt_distribution {
        Some(sd) => d.set_item("alt_distribution", sampling_distribution_to_dict(py, sd)?)?,
        None => d.set_item("alt_distribution", py.None())?,
    }
    Ok(d.into_any().unbind())
}

pub fn hypo_test_inverter_point_to_dict<'py>(
    py: Python<'py>,
    pt: HypoTestInverterPoint,
) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("x", pt.x)?;
    d.set_item("result", hypo_test_result_to_dict(py, pt.result)?)?;
    match pt.expected_pvalues {
        Some(sd) => d.set_item("expected_pvalues", sampling_distribution_to_dict(py, sd)?)?,
        None => d.set_item("expected_pvalues", py.None())?,
    }
    Ok(d.into_any().unbind())
}

pub fn hypo_test_inverter_result_to_dict<'py>(
    py: Python<'py>,
    r: HypoTestInverterResult,
) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", r.name)?;
    d.set_item("title", r.title)?;
    d.set_item("confidence_level", r.confidence_level)?;
    d.set_item("use_cls", r.use_cls)?;
    d.set_item("is_two_sided", r.is_two_sided)?;
    d.set_item("upper_limit", r.upper_limit)?;
    d.set_item("upper_limit_error", r.upper_limit_error)?;
    d.set_item("lower_limit", r.lower_limit)?;
    d.set_item("lower_limit_error", r.lower_limit_error)?;
    d.set_item(
        "points",
        PyList::new(
            py,
            r.points
                .into_iter()
                .map(|pt| hypo_test_inverter_point_to_dict(py, pt))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item("expected_limit", r.expected_limit)?;
    d.set_item("expected_limit_minus_2sigma", r.expected_limit_minus_2sigma)?;
    d.set_item("expected_limit_minus_1sigma", r.expected_limit_minus_1sigma)?;
    d.set_item("expected_limit_plus_1sigma", r.expected_limit_plus_1sigma)?;
    d.set_item("expected_limit_plus_2sigma", r.expected_limit_plus_2sigma)?;
    Ok(d.into_any().unbind())
}

fn variable_diff_to_dict<'py>(py: Python<'py>, vd: &VariableDiff) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", &vd.name)?;
    d.set_item("old", variable_to_dict(py, &vd.old)?)?;
    d.set_item("new", variable_to_dict(py, &vd.new)?)?;
    d.set_item("value_changed", vd.value_changed)?;
    d.set_item("error_changed", vd.error_changed)?;
    d.set_item("range_changed", vd.range_changed)?;
    d.set_item("constant_changed", vd.constant_changed)?;
    Ok(d.into_any().unbind())
}

fn category_diff_to_dict<'py>(py: Python<'py>, cd: &CategoryDiff) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", &cd.name)?;
    d.set_item("old", category_to_dict(py, &cd.old)?)?;
    d.set_item("new", category_to_dict(py, &cd.new)?)?;
    d.set_item("states_changed", cd.states_changed)?;
    d.set_item("index_changed", cd.index_changed)?;
    Ok(d.into_any().unbind())
}

fn node_diff_to_dict<'py>(py: Python<'py>, nd: &NodeDiff) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", &nd.name)?;
    d.set_item("old_class", &nd.old_class)?;
    d.set_item("new_class", &nd.new_class)?;
    Ok(d.into_any().unbind())
}

fn dataset_diff_to_dict<'py>(py: Python<'py>, dd: &DatasetDiff) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", &dd.name)?;
    d.set_item("old", dataset_to_dict(py, &dd.old)?)?;
    d.set_item("new", dataset_to_dict(py, &dd.new)?)?;
    Ok(d.into_any().unbind())
}

fn snapshot_diff_to_dict<'py>(py: Python<'py>, sd: &SnapshotDiff) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", &sd.name)?;
    d.set_item("members_added", &sd.members_added)?;
    d.set_item("members_removed", &sd.members_removed)?;
    d.set_item(
        "variables_changed",
        PyList::new(
            py,
            sd.variables_changed
                .iter()
                .map(|v| variable_diff_to_dict(py, v))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    Ok(d.into_any().unbind())
}

pub fn workspace_diff_to_dict<'py>(py: Python<'py>, diff: WorkspaceDiff) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item(
        "variables_added",
        PyList::new(
            py,
            diff.variables_added
                .iter()
                .map(|v| variable_to_dict(py, v))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "variables_removed",
        PyList::new(
            py,
            diff.variables_removed
                .iter()
                .map(|v| variable_to_dict(py, v))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "variables_changed",
        PyList::new(
            py,
            diff.variables_changed
                .iter()
                .map(|v| variable_diff_to_dict(py, v))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "categories_added",
        PyList::new(
            py,
            diff.categories_added
                .iter()
                .map(|c| category_to_dict(py, c))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "categories_removed",
        PyList::new(
            py,
            diff.categories_removed
                .iter()
                .map(|c| category_to_dict(py, c))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "categories_changed",
        PyList::new(
            py,
            diff.categories_changed
                .iter()
                .map(|c| category_diff_to_dict(py, c))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "nodes_added",
        PyList::new(
            py,
            diff.nodes_added
                .iter()
                .map(|n| node_to_dict(py, n))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "nodes_removed",
        PyList::new(
            py,
            diff.nodes_removed
                .iter()
                .map(|n| node_to_dict(py, n))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "nodes_changed",
        PyList::new(
            py,
            diff.nodes_changed
                .iter()
                .map(|n| node_diff_to_dict(py, n))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "datasets_added",
        PyList::new(
            py,
            diff.datasets_added
                .iter()
                .map(|ds| dataset_to_dict(py, ds))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "datasets_removed",
        PyList::new(
            py,
            diff.datasets_removed
                .iter()
                .map(|ds| dataset_to_dict(py, ds))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "datasets_changed",
        PyList::new(
            py,
            diff.datasets_changed
                .iter()
                .map(|ds| dataset_diff_to_dict(py, ds))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "snapshots_added",
        PyList::new(
            py,
            diff.snapshots_added
                .iter()
                .map(|s| named_set_to_dict(py, s))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "snapshots_removed",
        PyList::new(
            py,
            diff.snapshots_removed
                .iter()
                .map(|s| named_set_to_dict(py, s))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "snapshots_changed",
        PyList::new(
            py,
            diff.snapshots_changed
                .iter()
                .map(|s| snapshot_diff_to_dict(py, s))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    Ok(d.into_any().unbind())
}

pub fn workspace_to_dict<'py>(py: Python<'py>, w: Workspace) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", &w.name)?;
    d.set_item("title", &w.title)?;
    d.set_item(
        "nodes",
        PyList::new(
            py,
            w.nodes
                .iter()
                .map(|x| node_to_dict(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "variables",
        PyList::new(
            py,
            w.variables
                .iter()
                .map(|x| variable_to_dict(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "categories",
        PyList::new(
            py,
            w.categories
                .iter()
                .map(|x| category_to_dict(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "datasets",
        PyList::new(
            py,
            w.datasets
                .iter()
                .map(|x| dataset_to_dict(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "embedded_datasets",
        PyList::new(
            py,
            w.embedded_datasets
                .iter()
                .map(|x| dataset_to_dict(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "snapshots",
        PyList::new(
            py,
            w.snapshots
                .iter()
                .map(|x| named_set_to_dict(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "named_sets",
        PyList::new(
            py,
            w.named_sets
                .iter()
                .map(|x| named_set_to_dict(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "generic_objects",
        PyList::new(
            py,
            w.generic_objects
                .iter()
                .map(|x| node_to_dict(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "data_hists",
        PyList::new(
            py,
            w.data_hists
                .into_iter()
                .map(|x| data_hist_to_dict(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "data_sets",
        PyList::new(
            py,
            w.data_sets
                .into_iter()
                .map(|x| data_set_to_dict(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "hist_pdfs",
        PyList::new(
            py,
            w.hist_pdfs
                .into_iter()
                .map(|x| hist_pdf_to_dict(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "formulas",
        PyList::new(
            py,
            w.formulas
                .into_iter()
                .map(|x| formula_var_to_dict(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "model_configs",
        PyList::new(
            py,
            w.model_configs
                .into_iter()
                .map(|x| model_config_to_dict(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "hypo_test_results",
        PyList::new(
            py,
            w.hypo_test_results
                .into_iter()
                .map(|x| hypo_test_result_to_dict(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item(
        "hypo_test_inverter_results",
        PyList::new(
            py,
            w.hypo_test_inverter_results
                .into_iter()
                .map(|x| hypo_test_inverter_result_to_dict(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    Ok(d.into_any().unbind())
}

pub fn merge_report_to_dict<'py>(py: Python<'py>, r: MergeReport) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("files_merged", r.files_merged)?;
    d.set_item("objects_merged", r.objects_merged)?;
    d.set_item("trees_merged", r.trees_merged)?;
    d.set_item("trees_fast_copied", r.trees_fast_copied)?;
    d.set_item("trees_reencoded", r.trees_reencoded)?;
    d.set_item("rntuples_merged", r.rntuples_merged)?;
    d.set_item("directories_created", r.directories_created)?;
    d.set_item("objects_skipped", r.objects_skipped)?;
    Ok(d.into_any().unbind())
}

pub fn convert_report_to_dict<'py>(py: Python<'py>, r: ConvertReport) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("entries", r.entries)?;
    d.set_item("fields_converted", r.fields_converted)?;
    d.set_item("branches_skipped", r.branches_skipped)?;
    d.set_item("clusters", r.clusters)?;
    Ok(d.into_any().unbind())
}

pub fn parameter_to_dict<'py>(py: Python<'py>, p: Parameter) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("class_name", p.class_name)?;
    d.set_item("name", p.name)?;
    let val: Py<PyAny> = match p.value {
        ParameterValue::Bool(b) => PyBool::new(py, b).to_owned().into_any().unbind(),
        ParameterValue::Int(i) => i.into_pyobject(py)?.into_any().unbind(),
        ParameterValue::UInt(u) => u.into_pyobject(py)?.into_any().unbind(),
        ParameterValue::Float(f) => f.into_pyobject(py)?.into_any().unbind(),
        _ => py.None(),
    };
    d.set_item("value", val)?;
    Ok(d.into_any().unbind())
}

pub fn vector_to_dict<'py>(py: Python<'py>, v: Vector) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("class_name", v.class_name)?;
    d.set_item("row_lower_bound", v.row_lower_bound)?;
    d.set_item("values", v.values.into_pyarray(py))?;
    Ok(d.into_any().unbind())
}

pub fn matrix_to_dict<'py>(py: Python<'py>, m: Matrix) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("class_name", m.class_name)?;
    d.set_item("rows", m.rows)?;
    d.set_item("cols", m.cols)?;
    d.set_item("row_lower_bound", m.row_lower_bound)?;
    d.set_item("col_lower_bound", m.col_lower_bound)?;
    d.set_item("symmetric", m.symmetric)?;
    d.set_item("tolerance", m.tolerance)?;
    let arr = m.values.into_pyarray(py).reshape([m.rows, m.cols])?;
    d.set_item("values", arr)?;
    Ok(d.into_any().unbind())
}

pub fn sparse_to_dict<'py>(py: Python<'py>, s: SparseHistogram) -> PyResult<Py<PyAny>> {
    let ndim = s.axes.len();
    let nbins = s.bins.len();
    let mut coords = Vec::with_capacity(nbins * ndim);
    let mut contents = Vec::with_capacity(nbins);
    let mut sumw2 = Vec::with_capacity(nbins);
    let mut has_sumw2 = false;
    for b in &s.bins {
        coords.extend_from_slice(&b.coords);
        contents.push(b.content);
        if let Some(w2) = b.sumw2 {
            has_sumw2 = true;
            sumw2.push(w2);
        } else {
            sumw2.push(f64::NAN);
        }
    }
    let d = PyDict::new(py);
    d.set_item("class_name", s.class_name)?;
    d.set_item("name", s.name)?;
    d.set_item("title", s.title)?;
    d.set_item(
        "axes",
        PyList::new(
            py,
            s.axes
                .iter()
                .map(|a| axis_to_dict(py, a))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item("entries", s.entries)?;
    d.set_item("tsumw", s.tsumw)?;
    d.set_item("tsumw2", s.tsumw2)?;
    d.set_item("tsumwx", s.tsumwx.into_pyarray(py))?;
    d.set_item("tsumwx2", s.tsumwx2.into_pyarray(py))?;
    let coord_arr = coords.into_pyarray(py).reshape([nbins, ndim])?;
    d.set_item("coordinates", coord_arr)?;
    d.set_item("contents", contents.into_pyarray(py))?;
    if has_sumw2 {
        d.set_item("sumw2", sumw2.into_pyarray(py))?;
    } else {
        d.set_item("sumw2", py.None())?;
    }
    Ok(d.into_any().unbind())
}

pub fn nd_to_dict<'py>(py: Python<'py>, h: NdHistogram) -> PyResult<Py<PyAny>> {
    let shape: Vec<usize> = h.axes.iter().map(|a| a.bins + 2).collect();
    let d = PyDict::new(py);
    d.set_item("class_name", h.class_name)?;
    d.set_item("name", h.name)?;
    d.set_item("title", h.title)?;
    d.set_item(
        "axes",
        PyList::new(
            py,
            h.axes
                .iter()
                .map(|a| axis_to_dict(py, a))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    d.set_item("entries", h.entries)?;
    d.set_item("tsumw", h.tsumw)?;
    d.set_item("tsumw2", h.tsumw2)?;
    d.set_item("tsumwx", h.tsumwx.into_pyarray(py))?;
    d.set_item("tsumwx2", h.tsumwx2.into_pyarray(py))?;
    let total: usize = shape.iter().product();
    if h.contents.len() == total && !shape.is_empty() {
        d.set_item(
            "contents",
            h.contents.into_pyarray(py).reshape(shape.clone())?,
        )?;
    } else {
        d.set_item("contents", h.contents.into_pyarray(py))?;
    }
    if h.sumw2.len() == total && !shape.is_empty() {
        d.set_item("sumw2", h.sumw2.into_pyarray(py).reshape(shape)?)?;
    } else {
        d.set_item("sumw2", h.sumw2.into_pyarray(py))?;
    }
    Ok(d.into_any().unbind())
}

pub fn collection_to_list(py: Python<'_>, list: &ObjectList) -> PyResult<Py<PyAny>> {
    let mut dicts = ObjectDicts::new(py, list.store.objects());
    let items: Vec<_> = list
        .items
        .iter()
        .map(|(object, option)| (dicts.pointee(*object), option))
        .collect();
    dicts.fill_all()?;
    items.into_py_any(py)
}

pub fn map_to_list(py: Python<'_>, map: &ObjectMap) -> PyResult<Py<PyAny>> {
    let mut dicts = ObjectDicts::new(py, map.store.objects());
    let entries: Vec<_> = map
        .entries
        .iter()
        .map(|&(key, value)| (dicts.pointee(key), dicts.pointee(value)))
        .collect();
    dicts.fill_all()?;
    entries.into_py_any(py)
}

// ---------------------------------------------------------------------------
// Writer helpers (Python -> hep_root::write / hep_root::rntuple)

pub fn parse_compression_with_default(
    name: Option<&str>,
    level: Option<u32>,
    default_codec: &str,
) -> PyResult<Compression> {
    let codec = name.unwrap_or(default_codec).to_ascii_lowercase();
    match codec.as_str() {
        "none" | "uncompressed" => {
            if let Some(lvl) = level {
                if lvl != 0 {
                    return Err(PyValueError::new_err(format!(
                        "compression={codec:?} cannot be combined with nonzero level={lvl}"
                    )));
                }
            }
            Ok(Compression::None)
        }
        "zlib" => Ok(Compression::Zlib(level.unwrap_or(6))),
        "lz4" => Ok(Compression::Lz4(level.unwrap_or(4))),
        "zstd" => Ok(Compression::Zstd(level.unwrap_or(1))),
        other => Err(PyValueError::new_err(format!(
            "unsupported compression {other:?} (expected 'none', 'zlib', 'lz4', or 'zstd')"
        ))),
    }
}

pub fn parse_compression(name: Option<&str>, level: Option<u32>) -> PyResult<Compression> {
    parse_compression_with_default(name, level, "none")
}

pub fn build_options(
    compression: Option<&str>,
    level: Option<u32>,
    basket_size: Option<usize>,
    large_file_threshold: Option<u64>,
    time: Option<u64>,
) -> PyResult<Options> {
    let mut opts = Options::default();
    opts.compression = parse_compression(compression, level)?;
    if let Some(bs) = basket_size {
        opts.basket_size = bs;
    }
    if let Some(th) = large_file_threshold {
        opts.large_file_threshold = th;
    }
    opts.time = time;
    Ok(opts)
}

pub fn parse_kind(s: &str) -> PyResult<Kind> {
    match s.to_ascii_lowercase().as_str() {
        "bool" | "?" => Ok(Kind::Bool),
        "i8" | "int8" | "b" => Ok(Kind::I8),
        "u8" | "uint8" => Ok(Kind::U8),
        "i16" | "int16" => Ok(Kind::I16),
        "u16" | "uint16" => Ok(Kind::U16),
        "i32" | "int32" | "int" => Ok(Kind::I32),
        "u32" | "uint32" => Ok(Kind::U32),
        "i64" | "int64" => Ok(Kind::I64),
        "u64" | "uint64" => Ok(Kind::U64),
        "f32" | "float32" | "float" => Ok(Kind::F32),
        "f64" | "float64" | "double" => Ok(Kind::F64),
        other => Err(PyValueError::new_err(format!(
            "unknown numeric kind {other:?}"
        ))),
    }
}

pub fn parse_branch_spec(name: String, spec: &Bound<'_, PyAny>) -> PyResult<BranchSpec> {
    if let Ok(s) = spec.extract::<String>() {
        let kind = match s.as_str() {
            "string" | "std::string" | "str" => BranchKind::StdString,
            "TString" | "tstring" => BranchKind::TString,
            "vector<string>" | "vector<std::string>" | "vec_str" => BranchKind::VectorString,
            other if other.starts_with("vector<") && other.ends_with('>') => {
                let inner = &other[7..other.len() - 1];
                BranchKind::Vector(parse_kind(inner)?)
            }
            other => BranchKind::Scalar(parse_kind(other)?),
        };
        return Ok(BranchSpec::new(name, kind));
    }
    let tup = spec.cast::<PyTuple>().map_err(|_| {
        PyTypeError::new_err("branch spec must be a type string or tuple ('fixed', kind, len) / ('counted', kind, counter) / ('vector', kind)")
    })?;
    let tag: String = tup.get_item(0)?.extract()?;
    let kind = match tag.as_str() {
        "scalar" => BranchKind::Scalar(parse_kind(&tup.get_item(1)?.extract::<String>()?)?),
        "fixed" => BranchKind::FixedArray {
            kind: parse_kind(&tup.get_item(1)?.extract::<String>()?)?,
            len: tup.get_item(2)?.extract()?,
        },
        "counted" => BranchKind::CountedArray {
            kind: parse_kind(&tup.get_item(1)?.extract::<String>()?)?,
            counter: tup.get_item(2)?.extract()?,
        },
        "vector" => BranchKind::Vector(parse_kind(&tup.get_item(1)?.extract::<String>()?)?),
        "string" => BranchKind::StdString,
        "tstring" => BranchKind::TString,
        "vector_string" => BranchKind::VectorString,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown branch spec tag {other:?}"
            )))
        }
    };
    Ok(BranchSpec::new(name, kind))
}

fn numpy_dtype_kind(dt: &str) -> PyResult<Kind> {
    match dt {
        "bool" | "|b1" | "?" => Ok(Kind::Bool),
        "int8" | "|i1" => Ok(Kind::I8),
        "uint8" | "|u1" => Ok(Kind::U8),
        "int16" | "<i2" | "=i2" | ">i2" => Ok(Kind::I16),
        "uint16" | "<u2" | "=u2" | ">u2" => Ok(Kind::U16),
        "int32" | "<i4" | "=i4" | ">i4" => Ok(Kind::I32),
        "uint32" | "<u4" | "=u4" | ">u4" => Ok(Kind::U32),
        "int64" | "<i8" | "=i8" | ">i8" => Ok(Kind::I64),
        "uint64" | "<u8" | "=u8" | ">u8" => Ok(Kind::U64),
        "float32" | "<f4" | "=f4" | ">f4" => Ok(Kind::F32),
        "float64" | "<f8" | "=f8" | ">f8" => Ok(Kind::F64),
        other => Err(PyTypeError::new_err(format!(
            "unsupported NumPy dtype {other:?}"
        ))),
    }
}

fn numpy_1d_to_le_bytes<'py>(arr: &Bound<'py, PyAny>) -> PyResult<(Kind, usize, Vec<u8>)> {
    let untyped = arr
        .cast::<PyUntypedArray>()
        .map_err(|_| PyTypeError::new_err("expected 1D NumPy array"))?;
    let dt = untyped.dtype().str()?.to_string();
    let kind = numpy_dtype_kind(&dt)?;
    macro_rules! pack {
        ($ty:ty, $to_le:expr) => {{
            let ro: PyReadonlyArray1<'py, $ty> = arr.extract()?;
            let slice = ro.as_array();
            let n = slice.len();
            let mut bytes = Vec::with_capacity(n * std::mem::size_of::<$ty>());
            for &x in slice.iter() {
                bytes.extend_from_slice(&($to_le)(x));
            }
            (kind, n, bytes)
        }};
    }
    let res = match kind {
        Kind::Bool => {
            let ro: PyReadonlyArray1<'py, bool> = arr.extract()?;
            let slice = ro.as_array();
            let bytes: Vec<u8> = slice.iter().map(|&b| u8::from(b)).collect();
            (kind, bytes.len(), bytes)
        }
        Kind::I8 => pack!(i8, i8::to_le_bytes),
        Kind::U8 => {
            let ro: PyReadonlyArray1<'py, u8> = arr.extract()?;
            let bytes: Vec<u8> = ro.as_array().iter().copied().collect();
            (kind, bytes.len(), bytes)
        }
        Kind::I16 => pack!(i16, i16::to_le_bytes),
        Kind::U16 => pack!(u16, u16::to_le_bytes),
        Kind::I32 => pack!(i32, i32::to_le_bytes),
        Kind::U32 => pack!(u32, u32::to_le_bytes),
        Kind::I64 => pack!(i64, i64::to_le_bytes),
        Kind::U64 => pack!(u64, u64::to_le_bytes),
        Kind::F32 => pack!(f32, f32::to_le_bytes),
        Kind::F64 => pack!(f64, f64::to_le_bytes),
    };
    Ok(res)
}

/// Convert a tagged Python column descriptor into `hep_root::write::Column`.
/// Accepted tuples from the Python wrapper:
/// - `("scalar", np_1d)`
/// - `("fixed", len, np_1d_flat)`
/// - `("counted", counter_name, counts_i64_np, np_1d_flat)`
/// - `("vector", counts_i64_np, np_1d_flat)`
/// - `("string", list_of_str)`
/// - `("tstring", list_of_str)`
/// - `("vector_string", list_of_list_of_str)`
pub fn py_to_column(obj: &Bound<'_, PyAny>) -> PyResult<Column> {
    let tup = obj
        .cast::<PyTuple>()
        .map_err(|_| PyTypeError::new_err("internal: expected tagged column tuple"))?;
    let tag: String = tup.get_item(0)?.extract()?;
    match tag.as_str() {
        "scalar" => {
            let arr = tup.get_item(1)?;
            let untyped = arr
                .cast::<PyUntypedArray>()
                .map_err(|_| PyTypeError::new_err("expected 1D NumPy array"))?;
            let dt = untyped.dtype().str()?.to_string();
            let col = match numpy_dtype_kind(&dt)? {
                Kind::Bool => Column::Bool(
                    arr.extract::<PyReadonlyArray1<'_, bool>>()?
                        .as_array()
                        .iter()
                        .copied()
                        .collect(),
                ),
                Kind::I8 => Column::I8(
                    arr.extract::<PyReadonlyArray1<'_, i8>>()?
                        .as_array()
                        .iter()
                        .copied()
                        .collect(),
                ),
                Kind::U8 => Column::U8(
                    arr.extract::<PyReadonlyArray1<'_, u8>>()?
                        .as_array()
                        .iter()
                        .copied()
                        .collect(),
                ),
                Kind::I16 => Column::I16(
                    arr.extract::<PyReadonlyArray1<'_, i16>>()?
                        .as_array()
                        .iter()
                        .copied()
                        .collect(),
                ),
                Kind::U16 => Column::U16(
                    arr.extract::<PyReadonlyArray1<'_, u16>>()?
                        .as_array()
                        .iter()
                        .copied()
                        .collect(),
                ),
                Kind::I32 => Column::I32(
                    arr.extract::<PyReadonlyArray1<'_, i32>>()?
                        .as_array()
                        .iter()
                        .copied()
                        .collect(),
                ),
                Kind::U32 => Column::U32(
                    arr.extract::<PyReadonlyArray1<'_, u32>>()?
                        .as_array()
                        .iter()
                        .copied()
                        .collect(),
                ),
                Kind::I64 => Column::I64(
                    arr.extract::<PyReadonlyArray1<'_, i64>>()?
                        .as_array()
                        .iter()
                        .copied()
                        .collect(),
                ),
                Kind::U64 => Column::U64(
                    arr.extract::<PyReadonlyArray1<'_, u64>>()?
                        .as_array()
                        .iter()
                        .copied()
                        .collect(),
                ),
                Kind::F32 => Column::F32(
                    arr.extract::<PyReadonlyArray1<'_, f32>>()?
                        .as_array()
                        .iter()
                        .copied()
                        .collect(),
                ),
                Kind::F64 => Column::F64(
                    arr.extract::<PyReadonlyArray1<'_, f64>>()?
                        .as_array()
                        .iter()
                        .copied()
                        .collect(),
                ),
            };
            Ok(col)
        }
        "fixed" => {
            let len: usize = tup.get_item(1)?.extract()?;
            let (kind, _, values) = numpy_1d_to_le_bytes(&tup.get_item(2)?)?;
            Ok(Column::FixedArray { kind, len, values })
        }
        "counted" => {
            let counter: String = tup.get_item(1)?.extract()?;
            let counts_ro: PyReadonlyArray1<'_, i64> = tup.get_item(2)?.extract()?;
            let counts: Vec<usize> = counts_ro
                .as_array()
                .iter()
                .map(|&c| usize::try_from(c).map_err(|_| PyValueError::new_err("negative count")))
                .collect::<PyResult<_>>()?;
            let (kind, _, values) = numpy_1d_to_le_bytes(&tup.get_item(3)?)?;
            Ok(Column::Counted {
                counter,
                kind,
                counts,
                values,
            })
        }
        "vector" => {
            let counts_ro: PyReadonlyArray1<'_, i64> = tup.get_item(1)?.extract()?;
            let counts: Vec<usize> = counts_ro
                .as_array()
                .iter()
                .map(|&c| usize::try_from(c).map_err(|_| PyValueError::new_err("negative count")))
                .collect::<PyResult<_>>()?;
            let (kind, _, values) = numpy_1d_to_le_bytes(&tup.get_item(2)?)?;
            Ok(Column::Vector {
                kind,
                counts,
                values,
            })
        }
        "string" => Ok(Column::StdString(tup.get_item(1)?.extract()?)),
        "tstring" => Ok(Column::TString(tup.get_item(1)?.extract()?)),
        "vector_string" => Ok(Column::VectorString(tup.get_item(1)?.extract()?)),
        other => Err(PyValueError::new_err(format!(
            "unknown column tag {other:?}"
        ))),
    }
}

pub fn parse_write_axis(obj: &Bound<'_, PyAny>) -> PyResult<write::Axis> {
    if let Ok((bins, min, max)) = obj.extract::<(usize, f64, f64)>() {
        return Ok(write::Axis::Fixed { bins, min, max });
    }
    let edges: Vec<f64> = obj.extract()?;
    Ok(write::Axis::Variable(edges))
}

pub fn parse_histogram_class(s: &str) -> PyResult<HistogramClass> {
    HistogramClass::from_name(s).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown histogram class {s:?} (expected TH1C..TH3D)"
        ))
    })
}

pub fn parse_write_histogram(
    class_name: &str,
    name: &str,
    title: &str,
    axes_py: Vec<Bound<'_, PyAny>>,
    contents: Vec<f64>,
    sumw2: Option<Vec<f64>>,
    entries: Option<f64>,
    with_flows: bool,
    x_title: Option<String>,
    y_title: Option<String>,
    z_title: Option<String>,
    labels: Option<[Vec<(usize, String)>; 3]>,
) -> PyResult<write::Histogram> {
    let cls = parse_histogram_class(class_name)?;
    let axes: Vec<write::Axis> = axes_py
        .iter()
        .map(parse_write_axis)
        .collect::<PyResult<_>>()?;
    let mut h = match (cls.dimension(), axes.len()) {
        (1, 1) => write::Histogram::new(cls, name, title, axes[0].clone()),
        (2, 2) => write::Histogram::new_2d(cls, name, title, axes[0].clone(), axes[1].clone()),
        (3, 3) => write::Histogram::new_3d(
            cls,
            name,
            title,
            axes[0].clone(),
            axes[1].clone(),
            axes[2].clone(),
        ),
        (d, n) => {
            return Err(PyValueError::new_err(format!(
                "class {class_name} expects {d} axes, got {n}"
            )))
        }
    };
    if with_flows {
        h.contents = contents;
        if let Some(s2) = sumw2 {
            h.sumw2 = s2;
        }
    } else {
        h = h.with_values(&contents);
        if let Some(s2) = sumw2 {
            h = h.with_variances(&s2);
        }
    }
    h.entries = entries;
    if let Some(t) = x_title {
        h.x_title = t;
    }
    if let Some(t) = y_title {
        h.y_title = t;
    }
    if let Some(t) = z_title {
        h.z_title = t;
    }
    if let Some(lbls) = labels {
        h.labels = lbls;
    }
    Ok(h)
}

pub fn parse_efficiency_statistic(s: &str) -> PyResult<EfficiencyStatistic> {
    match s {
        "ClopperPearson" => Ok(EfficiencyStatistic::ClopperPearson),
        "Normal" => Ok(EfficiencyStatistic::Normal),
        "Wilson" => Ok(EfficiencyStatistic::Wilson),
        "AgrestiCoull" => Ok(EfficiencyStatistic::AgrestiCoull),
        "FeldmanCousins" => Ok(EfficiencyStatistic::FeldmanCousins),
        "BayesianJeffrey" => Ok(EfficiencyStatistic::BayesianJeffrey),
        "BayesianUniform" => Ok(EfficiencyStatistic::BayesianUniform),
        "Bayesian" => Ok(EfficiencyStatistic::Bayesian),
        "MidP" => Ok(EfficiencyStatistic::MidP),
        other => Err(PyValueError::new_err(format!(
            "unknown EfficiencyStatistic {other:?}"
        ))),
    }
}

pub fn parse_profile_error_mode(s: &str) -> PyResult<ProfileErrorMode> {
    match s {
        "Mean" | "mean" | "" => Ok(ProfileErrorMode::Mean),
        "Spread" | "spread" | "s" | "S" => Ok(ProfileErrorMode::Spread),
        "SpreadI" | "spreadi" | "i" | "I" => Ok(ProfileErrorMode::SpreadI),
        "SpreadG" | "spreadg" | "g" | "G" => Ok(ProfileErrorMode::SpreadG),
        other => Err(PyValueError::new_err(format!(
            "unknown ProfileErrorMode {other:?} (expected 'Mean', 'Spread', 'SpreadI', or 'SpreadG')"
        ))),
    }
}

pub fn parse_write_profile(
    name: &str,
    title: &str,
    axes_py: Vec<Bound<'_, PyAny>>,
    contents: Vec<f64>,
    sumw2: Vec<f64>,
    bin_entries: Vec<f64>,
    bin_sumw2: Option<Vec<f64>>,
    error_mode: Option<&str>,
    min: Option<f64>,
    max: Option<f64>,
    entries: Option<f64>,
    x_title: Option<String>,
    y_title: Option<String>,
    z_title: Option<String>,
    labels: Option<[Vec<(usize, String)>; 3]>,
) -> PyResult<write::Profile> {
    let axes: Vec<write::Axis> = axes_py
        .iter()
        .map(parse_write_axis)
        .collect::<PyResult<_>>()?;
    let mut p = match axes.len() {
        1 => write::Profile::new(name, title, axes[0].clone()),
        2 => write::Profile::new_2d(name, title, axes[0].clone(), axes[1].clone()),
        3 => write::Profile::new_3d(
            name,
            title,
            axes[0].clone(),
            axes[1].clone(),
            axes[2].clone(),
        ),
        n => {
            return Err(PyValueError::new_err(format!(
                "profile expects 1, 2, or 3 axes, got {n}"
            )))
        }
    };
    p.histogram.contents = contents;
    p.histogram.sumw2 = sumw2;
    p.histogram.entries = entries;
    if let Some(t) = x_title {
        p.histogram.x_title = t;
    }
    if let Some(t) = y_title {
        p.histogram.y_title = t;
    }
    if let Some(t) = z_title {
        p.histogram.z_title = t;
    }
    if let Some(lbls) = labels {
        p.histogram.labels = lbls;
    }
    p.bin_entries = bin_entries;
    if let Some(bs2) = bin_sumw2 {
        p.bin_sumw2 = bs2;
    }
    if let Some(mode) = error_mode {
        p.error_mode = parse_profile_error_mode(mode)?;
    }
    if let Some(lo) = min {
        p.min = lo;
    }
    if let Some(hi) = max {
        p.max = hi;
    }
    Ok(p)
}

pub fn parse_metadata_conflict(s: &str) -> PyResult<MetadataConflictPolicy> {
    match s.to_ascii_lowercase().as_str() {
        "keep_first" | "keep-first" | "keepfirst" => Ok(MetadataConflictPolicy::KeepFirst),
        "error" | "error_on_mismatch" | "error-on-mismatch" => {
            Ok(MetadataConflictPolicy::ErrorOnMismatch)
        }
        other => Err(PyValueError::new_err(format!(
            "unknown metadata_conflict policy {other:?} (expected 'keep_first' or 'error')"
        ))),
    }
}

pub fn parse_jagged_container(s: &str) -> PyResult<JaggedContainer> {
    match s.to_ascii_lowercase().as_str() {
        "vector" | "std::vector" | "stdvector" => Ok(JaggedContainer::StdVector),
        "rvec" | "root::vecops::rvec" => Ok(JaggedContainer::RVec),
        other => Err(PyValueError::new_err(format!(
            "unknown jagged_container {other:?} (expected 'vector' or 'rvec')"
        ))),
    }
}

pub fn parse_unsupported_policy(s: &str) -> PyResult<UnsupportedBranchPolicy> {
    match s.to_ascii_lowercase().as_str() {
        "error" => Ok(UnsupportedBranchPolicy::Error),
        "skip" => Ok(UnsupportedBranchPolicy::Skip),
        other => Err(PyValueError::new_err(format!(
            "unknown unsupported_policy {other:?} (expected 'error' or 'skip')"
        ))),
    }
}

pub fn parse_unsupported_object_policy(s: &str) -> PyResult<UnsupportedObjectPolicy> {
    match s.to_ascii_lowercase().as_str() {
        "error" => Ok(UnsupportedObjectPolicy::Error),
        "skip" => Ok(UnsupportedObjectPolicy::Skip),
        other => Err(PyValueError::new_err(format!(
            "unknown unsupported_policy {other:?} (expected 'error' or 'skip')"
        ))),
    }
}

// ---------------------------------------------------------------------------
// RNTuple schema & batch conversion (Python -> hep_root::rntuple)

pub fn parse_field_spec(obj: &Bound<'_, PyAny>) -> PyResult<FieldSpec> {
    if let Ok(s) = obj.extract::<String>() {
        return parse_field_spec_str(&s);
    }
    let tup = obj.cast::<PyTuple>().map_err(|_| {
        PyTypeError::new_err("RNTuple field spec must be a type string or tagged tuple")
    })?;
    let tag: String = tup.get_item(0)?.extract()?;
    match tag.as_str() {
        "vector" => Ok(FieldSpec::vector(parse_field_spec(&tup.get_item(1)?)?)),
        "rvec" => Ok(FieldSpec::rvec(parse_field_spec(&tup.get_item(1)?)?)),
        "array" => Ok(FieldSpec::array(
            tup.get_item(1)?.extract()?,
            parse_field_spec(&tup.get_item(2)?)?,
        )),
        "optional" => Ok(FieldSpec::optional(parse_field_spec(&tup.get_item(1)?)?)),
        "record" => {
            let type_name: String = tup.get_item(1)?.extract()?;
            let fields_list = tup.get_item(2)?;
            let mut fields = Vec::new();
            for item in fields_list.try_iter()? {
                let item = item?;
                let pair = item.cast::<PyTuple>()?;
                let fname: String = pair.get_item(0)?.extract()?;
                let fspec = parse_field_spec(&pair.get_item(1)?)?;
                fields.push((fname, fspec));
            }
            if type_name.is_empty() {
                Ok(FieldSpec::untyped_record(fields))
            } else {
                Ok(FieldSpec::record(type_name, fields))
            }
        }
        "encoded" => {
            let inner = parse_field_spec(&tup.get_item(1)?)?;
            let enc_s: String = tup.get_item(2)?.extract()?;
            let enc = match enc_s.to_ascii_lowercase().as_str() {
                "default" => ColumnEncoding::Default,
                "plain" => ColumnEncoding::Plain,
                "index32" => ColumnEncoding::Explicit(ColumnType::Index32),
                "index64" => ColumnEncoding::Explicit(ColumnType::Index64),
                "splitindex32" => ColumnEncoding::Explicit(ColumnType::SplitIndex32),
                "splitindex64" => ColumnEncoding::Explicit(ColumnType::SplitIndex64),
                "splitint16" => ColumnEncoding::Explicit(ColumnType::SplitInt16),
                "splitint32" => ColumnEncoding::Explicit(ColumnType::SplitInt32),
                "splitint64" => ColumnEncoding::Explicit(ColumnType::SplitInt64),
                "splituint16" => ColumnEncoding::Explicit(ColumnType::SplitUInt16),
                "splituint32" => ColumnEncoding::Explicit(ColumnType::SplitUInt32),
                "splituint64" => ColumnEncoding::Explicit(ColumnType::SplitUInt64),
                "splitreal32" => ColumnEncoding::Explicit(ColumnType::SplitReal32),
                "splitreal64" => ColumnEncoding::Explicit(ColumnType::SplitReal64),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown RNTuple column encoding {other:?}"
                    )))
                }
            };
            Ok(inner.with_encoding(enc))
        }
        other => Err(PyValueError::new_err(format!(
            "unknown RNTuple field spec tag {other:?}"
        ))),
    }
}

fn parse_field_spec_str(s: &str) -> PyResult<FieldSpec> {
    let t = s.trim();
    if let Some(inner) = t.strip_prefix("vector<").and_then(|x| x.strip_suffix('>')) {
        return Ok(FieldSpec::vector(parse_field_spec_str(inner)?));
    }
    if let Some(inner) = t.strip_prefix("rvec<").and_then(|x| x.strip_suffix('>')) {
        return Ok(FieldSpec::rvec(parse_field_spec_str(inner)?));
    }
    if let Some(inner) = t
        .strip_prefix("optional<")
        .and_then(|x| x.strip_suffix('>'))
    {
        return Ok(FieldSpec::optional(parse_field_spec_str(inner)?));
    }
    match t.to_ascii_lowercase().as_str() {
        "bool" => Ok(FieldSpec::Bool),
        "char" => Ok(FieldSpec::Char),
        "byte" => Ok(FieldSpec::Byte),
        "i8" | "int8" => Ok(FieldSpec::I8),
        "u8" | "uint8" => Ok(FieldSpec::U8),
        "i16" | "int16" => Ok(FieldSpec::I16),
        "u16" | "uint16" => Ok(FieldSpec::U16),
        "i32" | "int32" | "int" => Ok(FieldSpec::I32),
        "u32" | "uint32" => Ok(FieldSpec::U32),
        "i64" | "int64" => Ok(FieldSpec::I64),
        "u64" | "uint64" => Ok(FieldSpec::U64),
        "f32" | "float32" | "float" => Ok(FieldSpec::F32),
        "f64" | "float64" | "double" => Ok(FieldSpec::F64),
        "str" | "string" | "std::string" => Ok(FieldSpec::String),
        other => Err(PyValueError::new_err(format!(
            "unknown RNTuple field type {other:?}"
        ))),
    }
}

pub fn build_rntuple_schema(
    fields: Vec<(String, Bound<'_, PyAny>)>,
    description: Option<String>,
) -> PyResult<(RNTupleSchema, Vec<FieldSpec>)> {
    let mut schema = RNTupleSchema::new();
    if let Some(desc) = description {
        schema = schema.with_description(desc);
    }
    let mut specs = Vec::with_capacity(fields.len());
    for (name, obj) in fields {
        let spec = parse_field_spec(&obj)?;
        specs.push(spec.clone());
        schema = schema.field(name, spec);
    }
    Ok((schema, specs))
}

fn unwrap_spec(spec: &FieldSpec) -> &FieldSpec {
    match spec {
        FieldSpec::Encoded { spec, .. } => unwrap_spec(spec),
        other => other,
    }
}

/// Convert a single Python value into an RNTuple `EntryValue` guided by `spec`.
pub fn py_to_entry_value(obj: &Bound<'_, PyAny>, spec: &FieldSpec) -> PyResult<EntryValue> {
    match unwrap_spec(spec) {
        FieldSpec::Bool => Ok(EntryValue::Bool(obj.extract()?)),
        FieldSpec::Char => Ok(EntryValue::Char(obj.extract()?)),
        FieldSpec::Byte => Ok(EntryValue::Byte(obj.extract()?)),
        FieldSpec::I8 => Ok(EntryValue::I8(obj.extract()?)),
        FieldSpec::U8 => Ok(EntryValue::U8(obj.extract()?)),
        FieldSpec::I16 => Ok(EntryValue::I16(obj.extract()?)),
        FieldSpec::U16 => Ok(EntryValue::U16(obj.extract()?)),
        FieldSpec::I32 => Ok(EntryValue::I32(obj.extract()?)),
        FieldSpec::U32 => Ok(EntryValue::U32(obj.extract()?)),
        FieldSpec::I64 => Ok(EntryValue::I64(obj.extract()?)),
        FieldSpec::U64 => Ok(EntryValue::U64(obj.extract()?)),
        FieldSpec::F32 => Ok(EntryValue::F32(obj.extract()?)),
        FieldSpec::F64 => Ok(EntryValue::F64(obj.extract()?)),
        FieldSpec::String => Ok(EntryValue::String(obj.extract()?)),
        FieldSpec::Vector(inner)
        | FieldSpec::RVec(inner)
        | FieldSpec::Array { item: inner, .. } => {
            let mut list = Vec::new();
            for item in obj.try_iter()? {
                list.push(py_to_entry_value(&item?, inner)?);
            }
            Ok(EntryValue::List(list))
        }
        FieldSpec::Optional(inner) => {
            if obj.is_none() {
                Ok(EntryValue::Option(None))
            } else {
                Ok(EntryValue::Option(Some(Box::new(py_to_entry_value(
                    obj, inner,
                )?))))
            }
        }
        FieldSpec::Record { fields, .. } => {
            let mut vals = Vec::with_capacity(fields.len());
            if let Ok(dict) = obj.cast::<PyDict>() {
                for (fname, fspec) in fields {
                    let v = dict.get_item(fname)?.ok_or_else(|| {
                        PyValueError::new_err(format!("missing record field {fname:?}"))
                    })?;
                    vals.push(py_to_entry_value(&v, fspec)?);
                }
            } else {
                let seq: Vec<Bound<'_, PyAny>> = obj.try_iter()?.collect::<PyResult<_>>()?;
                if seq.len() != fields.len() {
                    return Err(PyValueError::new_err(format!(
                        "record expects {} fields, got {}",
                        fields.len(),
                        seq.len()
                    )));
                }
                for (item, (_, fspec)) in seq.iter().zip(fields.iter()) {
                    vals.push(py_to_entry_value(item, fspec)?);
                }
            }
            Ok(EntryValue::Record(vals))
        }
        _ => Err(PyValueError::new_err("unsupported RNTuple FieldSpec")),
    }
}

/// Convert a columnar tagged batch object from Python into `FieldData` for fast `fill_batch`.
/// Tagged format mirrors `field_data_to_py`:
/// - `("values", np_1d)`
/// - `("strings", list_of_str)`
/// - `("collection", offsets_i64_np, inner)`
/// - `("array", size, inner)`
/// - `("optional", valid_bool_np, inner)`
/// - `("record", len, [(name, inner), ...])`
pub fn py_to_field_data(obj: &Bound<'_, PyAny>) -> PyResult<FieldData> {
    let tup = obj
        .cast::<PyTuple>()
        .map_err(|_| PyTypeError::new_err("expected tagged FieldData tuple"))?;
    let tag: String = tup.get_item(0)?.extract()?;
    match tag.as_str() {
        "values" => {
            let (kind, _, bytes) = numpy_1d_to_le_bytes(&tup.get_item(1)?)?;
            Ok(FieldData::Values(Values {
                kind,
                bytes,
                counts: None,
            }))
        }
        "strings" => {
            let list: Vec<String> = tup.get_item(1)?.extract()?;
            let mut offsets = Vec::with_capacity(list.len() + 1);
            let mut bytes = Vec::new();
            offsets.push(0u64);
            for s in list {
                bytes.extend_from_slice(s.as_bytes());
                offsets.push(bytes.len() as u64);
            }
            Ok(FieldData::Strings { offsets, bytes })
        }
        "collection" => {
            let offs_ro: PyReadonlyArray1<'_, i64> = tup.get_item(1)?.extract()?;
            let offsets: Vec<u64> = offs_ro
                .as_array()
                .iter()
                .map(|&o| u64::try_from(o).map_err(|_| PyValueError::new_err("negative offset")))
                .collect::<PyResult<_>>()?;
            let items = Box::new(py_to_field_data(&tup.get_item(2)?)?);
            Ok(FieldData::Collection { offsets, items })
        }
        "array" => {
            let size: usize = tup.get_item(1)?.extract()?;
            let items = Box::new(py_to_field_data(&tup.get_item(2)?)?);
            Ok(FieldData::Array { size, items })
        }
        "optional" => {
            let valid_ro: PyReadonlyArray1<'_, bool> = tup.get_item(1)?.extract()?;
            let valid: Vec<bool> = valid_ro.as_array().iter().copied().collect();
            let items = Box::new(py_to_field_data(&tup.get_item(2)?)?);
            Ok(FieldData::Optional { valid, items })
        }
        "record" => {
            let len: usize = tup.get_item(1)?.extract()?;
            let list = tup.get_item(2)?;
            let mut fields = Vec::new();
            for item in list.try_iter()? {
                let item = item?;
                let pair = item.cast::<PyTuple>()?;
                let name: String = pair.get_item(0)?.extract()?;
                let fd = py_to_field_data(&pair.get_item(1)?)?;
                fields.push((name, fd));
            }
            Ok(FieldData::Record { fields, len })
        }
        other => Err(PyValueError::new_err(format!(
            "unknown FieldData tag {other:?}"
        ))),
    }
}
