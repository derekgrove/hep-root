//! Conversions between `hep-root` Rust data structures and Python / NumPy objects.

use hep_root::analysis::{
    Matrix, NdHistogram, ObjectList, ObjectMap, Parameter, ParameterValue, SparseHistogram, Vector,
};
use hep_root::bulk::{NestedValues, Values};
use hep_root::columns::Kind;
use hep_root::convert::{ConvertReport, JaggedContainer};
use hep_root::efficiency::{Efficiency, EfficiencyStatistic};
use hep_root::graph::{Graph, Graph2D};
use hep_root::histogram::{
    AnyHistogram, Axis, BinErrorOption, Histogram1D, Histogram2D, Histogram3D,
};
use hep_root::members::{Object, StreamedObject, Value};
use hep_root::merge::{MergeReport, MetadataConflictPolicy};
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
use hep_root::write::{self, BranchKind, BranchSpec, Column, Compression, HistogramClass};
use hep_root::Error;
use numpy::{
    Element, IntoPyArray, PyArrayMethods, PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyBytes, PyDict, PyList, PyTuple};
use pyo3::IntoPyObjectExt;
use std::collections::HashMap;

/// Format an [`ObjectKind`] as its Python label (e.g. `"Histogram1D"`, `"Profile2D"`).
pub fn object_kind_label(kind: ObjectKind) -> String {
    match kind {
        ObjectKind::Histogram { dimension } => format!("Histogram{dimension}D"),
        ObjectKind::Profile { dimension } => format!("Profile{dimension}D"),
        _ => format!("{kind:?}"),
    }
}

/// Convert a `hep-root` Rust value into its Python representation: scalars/strings directly,
/// numeric vectors as zero-copy NumPy arrays, other vectors as lists, and structs as dataclasses.
pub trait ToPython: Sized {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>>;

    fn list_to_python(items: Vec<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let items = items.into_iter().map(|item| item.to_python(py));
        items.collect::<PyResult<Vec<_>>>()?.into_py_any(py)
    }
}

impl<T: ToPython> ToPython for Vec<T> {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        T::list_to_python(self, py)
    }
}

impl<T: ToPython> ToPython for Option<T> {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.map_or_else(|| Ok(py.None()), |value| value.to_python(py))
    }
}

macro_rules! plain_values {
    ($($t:ty),*) => { $(
        impl ToPython for $t {
            fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
                self.into_py_any(py)
            }
        }
    )* };
}

plain_values!(
    bool,
    u16,
    u32,
    u64,
    usize,
    String,
    &'static str,
    Py<PyAny>,
    Bound<'_, PyDict>
);
plain_values!((f64, f64), (String, i32), (String, String), (usize, String));

macro_rules! array_elements {
    ($($t:ty),*) => { $(
        impl ToPython for $t {
            fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
                self.into_py_any(py)
            }

            fn list_to_python(items: Vec<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
                Ok(items.into_pyarray(py).into_any().unbind())
            }
        }
    )* };
}

array_elements!(f64, i32, i64);

/// Construct a `PyDict` with the listed keys in order.
macro_rules! dict {
    ($py:expr, { $($key:ident: $value:expr),* $(,)? }) => {{
        let dict = pyo3::types::PyDict::new($py);
        $(dict.set_item(
            pyo3::intern!($py, stringify!($key)),
            $crate::convert::ToPython::to_python($value, $py)?,
        )?;)*
        dict
    }};
}

/// Instantiate the Python dataclass `hep_root.<class>` with the given keyword fields.
macro_rules! record {
    ($py:expr, $class:ident { $($field:tt)* }) => {{
        static CLASS: pyo3::sync::PyOnceLock<Py<pyo3::types::PyType>> = pyo3::sync::PyOnceLock::new();
        let class = CLASS.import($py, "hep_root", stringify!($class))?;
        class.call((), Some(&$crate::convert::dict!($py, { $($field)* }))).map(Bound::unbind)
    }};
}

pub(crate) use {dict, record};

/// Implement [`ToPython`] for Rust structs whose fields map 1-to-1 to a `hep_root` dataclass.
macro_rules! records {
    ($($record:ident { $($field:ident),* $(,)? })*) => { $(
        impl ToPython for $record {
            fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
                record!(py, $record { $($field: self.$field),* })
            }
        }
    )* };
}

records! {
    Variable {
        name, title, value, error, has_error, error_low, error_high, has_asym_error, min, max, constant
    }
    Node { class_name, name, title }
    Category { name, title, states, index }
    Dataset { class_name, name, title, entries, tree, sum_entries, weight_variable }
    NamedSet { name, members, variables }
    DataSetData {
        name, title, store_class, entries, sum_entries, weight_variable, columns, weights, weight_errors_low,
        weight_errors_high
    }
    HistPdf {
        name, title, data_hist, interpolation_order, unit_norm, cdf_boundaries, pdf_observables, hist_observables
    }
    FormulaVar { name, title, expression, dependents, servers }
    ModelConfig {
        name, title, pdf_name, prior_pdf_name, data_name, proto_data_name, snapshot_name, poi_set, nuisance_set,
        observables_set, global_observables_set, conditional_observables_set, constraint_parameters_set,
        external_constraints_set, poi, nuisance_parameters, observables, global_observables
    }
    SamplingDistribution { name, title, var_name, values, weights }
    HypoTestResult {
        name, title, null_pvalue, alternate_pvalue, null_pvalue_error, alternate_pvalue_error, test_statistic_data,
        pvalue_is_right_tail, background_is_alt, null_distribution, alt_distribution
    }
    HypoTestInverterPoint { x, result, expected_pvalues }
    HypoTestInverterResult {
        name, title, confidence_level, use_cls, is_two_sided, upper_limit, upper_limit_error, lower_limit,
        lower_limit_error, points, expected_limit, expected_limit_minus_2sigma, expected_limit_minus_1sigma,
        expected_limit_plus_1sigma, expected_limit_plus_2sigma
    }
    Workspace {
        name, title, nodes, variables, categories, datasets, embedded_datasets, snapshots, named_sets,
        generic_objects, data_hists, data_sets, hist_pdfs, formulas, model_configs, hypo_test_results,
        hypo_test_inverter_results
    }
    VariableDiff { name, old, new, value_changed, error_changed, range_changed, constant_changed }
    CategoryDiff { name, old, new, states_changed, index_changed }
    NodeDiff { name, old_class, new_class }
    DatasetDiff { name, old, new }
    SnapshotDiff { name, members_added, members_removed, variables_changed }
    WorkspaceDiff {
        variables_added, variables_removed, variables_changed, categories_added, categories_removed,
        categories_changed, nodes_added, nodes_removed, nodes_changed, datasets_added, datasets_removed,
        datasets_changed, snapshots_added, snapshots_removed, snapshots_changed
    }
    MergeReport {
        files_merged, objects_merged, trees_merged, trees_fast_copied, trees_reencoded, rntuples_merged,
        directories_created, objects_skipped
    }
    ConvertReport { entries, fields_converted, branches_skipped, clusters }
    Parameter { class_name, name, value }
    Vector { class_name, row_lower_bound, values }
}

// ---------------------------------------------------------------------------
// Tree and RNTuple columns

/// Closure that materializes a GIL-free decoded Rust column into a Python object under the GIL.
pub type Decoded = Box<dyn FnOnce(Python<'_>) -> PyResult<Py<PyAny>> + Send>;

fn decode_flat(values: Values) -> hep_root::Result<Decoded> {
    fn array<T: Element + 'static>(values: Vec<T>) -> Decoded {
        Box::new(move |py| Ok(values.into_pyarray(py).into_any().unbind()))
    }
    Ok(match values.kind {
        Kind::Bool => array(values.to_bool_vec()?),
        Kind::I8 => array(values.to_i8_vec()?),
        Kind::U8 => array(values.to_u8_vec()?),
        Kind::I16 => array(values.to_i16_vec()?),
        Kind::U16 => array(values.to_u16_vec()?),
        Kind::I32 => array(values.to_i32_vec()?),
        Kind::U32 => array(values.to_u32_vec()?),
        Kind::I64 => array(values.to_i64_vec()?),
        Kind::U64 => array(values.to_u64_vec()?),
        Kind::F32 => array(values.to_f32_vec()?),
        Kind::F64 => array(values.to_f64_vec()?),
    })
}

fn signed_offsets<T>(offsets: Vec<T>, what: &str) -> hep_root::Result<Vec<i64>>
where
    i64: TryFrom<T>,
{
    let offsets = offsets.into_iter().map(i64::try_from);
    offsets
        .collect::<Result<_, _>>()
        .map_err(|_| Error::format(0, format!("{what} offset overflow")))
}

/// Pack flat values as `("flat", values)` or jagged values as `("jagged", (offsets, values))`.
pub fn decode_values(mut values: Values) -> hep_root::Result<Decoded> {
    let counts = values.counts.take();
    let values = decode_flat(values)?;
    let Some(counts) = counts else {
        return Ok(Box::new(|py| ("flat", values(py)?).into_py_any(py)));
    };
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    let mut end = 0i64;
    offsets.push(end);
    for count in counts {
        end = i64::try_from(count)
            .ok()
            .and_then(|count| end.checked_add(count))
            .ok_or_else(|| Error::format(0, "jagged offset overflow"))?;
        offsets.push(end);
    }
    Ok(Box::new(move |py| {
        ("jagged", (offsets.into_pyarray(py), values(py)?)).into_py_any(py)
    }))
}

/// `("nested", ([outer offsets, ..., inner offsets], values))`.
pub fn decode_nested(nested: NestedValues) -> hep_root::Result<Decoded> {
    let values = decode_flat(Values {
        kind: nested.kind,
        bytes: nested.bytes,
        counts: None,
    })?;
    let levels = nested.offsets.into_iter();
    let offsets = levels
        .map(|level| signed_offsets(level, "nested"))
        .collect::<hep_root::Result<Vec<_>>>()?;
    Ok(Box::new(move |py| {
        let offsets: Vec<_> = offsets.into_iter().map(|o| o.into_pyarray(py)).collect();
        ("nested", (offsets, values(py)?)).into_py_any(py)
    }))
}

/// Concatenate UTF-8 strings into one contiguous byte buffer plus cumulative offsets.
fn join_strings<'s>(strings: impl Iterator<Item = &'s String>) -> (Vec<i64>, Vec<u8>) {
    let mut offsets = vec![0];
    let mut bytes = Vec::new();
    for s in strings {
        bytes.extend_from_slice(s.as_bytes());
        offsets.push(bytes.len() as i64);
    }
    (offsets, bytes)
}

/// `("strings", list)`, or `("strings_utf8", (offsets, bytes))` when `compact`.
pub fn decode_strings(strings: Vec<String>, compact: bool) -> Decoded {
    if !compact {
        return Box::new(|py| ("strings", strings).into_py_any(py));
    }
    let (offsets, bytes) = join_strings(strings.iter());
    Box::new(move |py| {
        let columns = (offsets.into_pyarray(py), PyBytes::new(py, &bytes));
        ("strings_utf8", columns).into_py_any(py)
    })
}

/// `("string_vectors", lists)`, or `("string_vectors_utf8", (list offsets, string offsets, bytes))` when `compact`.
pub fn decode_string_vectors(lists: Vec<Vec<String>>, compact: bool) -> Decoded {
    if !compact {
        return Box::new(|py| ("string_vectors", lists).into_py_any(py));
    }
    let mut end = 0;
    let ends = lists.iter().map(|list| {
        end += list.len() as i64;
        end
    });
    let list_offsets: Vec<i64> = std::iter::once(0).chain(ends).collect();
    let (offsets, bytes) = join_strings(lists.iter().flatten());
    Box::new(move |py| {
        let bytes = PyBytes::new(py, &bytes);
        let columns = (
            list_offsets.into_pyarray(py),
            offsets.into_pyarray(py),
            bytes,
        );
        ("string_vectors_utf8", columns).into_py_any(py)
    })
}

/// `(tag, dicts)`.
pub fn decode_objects(tag: &'static str, objects: Vec<StreamedObject>) -> Decoded {
    Box::new(move |py| (tag, objects.to_python(py)?).into_py_any(py))
}

/// Encode an RNTuple [`FieldData`] tree as nested `(tag, payload)` Python tuples.
pub fn decode_field(data: FieldData) -> hep_root::Result<Decoded> {
    Ok(match data {
        FieldData::Values(values) => {
            let values = decode_flat(values)?;
            Box::new(|py| ("values", values(py)?).into_py_any(py))
        }
        FieldData::Strings { offsets, bytes } => {
            let offsets = signed_offsets(offsets, "string")?;
            Box::new(move |py| {
                let columns = (offsets.into_pyarray(py), PyBytes::new(py, &bytes));
                ("strings", columns).into_py_any(py)
            })
        }
        FieldData::Collection { offsets, items } => {
            let offsets = signed_offsets(offsets, "collection")?;
            let items = decode_field(*items)?;
            Box::new(|py| ("collection", (offsets.into_pyarray(py), items(py)?)).into_py_any(py))
        }
        FieldData::Array { size, items } => {
            let items = decode_field(*items)?;
            Box::new(move |py| ("array", (size, items(py)?)).into_py_any(py))
        }
        FieldData::Optional { valid, items } => {
            let items = decode_field(*items)?;
            Box::new(|py| ("optional", (valid.into_pyarray(py), items(py)?)).into_py_any(py))
        }
        FieldData::Record { fields, len } => {
            let fields = fields
                .into_iter()
                .map(|(name, field)| Ok((name, decode_field(field)?)))
                .collect::<hep_root::Result<Vec<_>>>()?;
            Box::new(move |py| {
                let fields = fields
                    .into_iter()
                    .map(|(name, field)| Ok((name, field(py)?)))
                    .collect::<PyResult<Vec<_>>>()?;
                ("record", (len, fields)).into_py_any(py)
            })
        }
        FieldData::Variant { tags, alternatives } => {
            let tags: Vec<i64> = tags.into_iter().map(|tag| tag as i64).collect();
            let alternatives = alternatives
                .into_iter()
                .map(decode_field)
                .collect::<hep_root::Result<Vec<_>>>()?;
            Box::new(|py| {
                let alternatives = alternatives
                    .into_iter()
                    .map(|alternative| alternative(py))
                    .collect::<PyResult<Vec<_>>>()?;
                ("variant", (tags.into_pyarray(py), alternatives)).into_py_any(py)
            })
        }
        FieldData::Streamed(objects) => decode_objects("streamed", objects),
        _ => return Err(Error::Unsupported("unsupported FieldData variant".into())),
    })
}

// ---------------------------------------------------------------------------
// Streamed objects

/// Converts streamed ROOT objects into Python dicts while preserving pointer identity.
///
/// Each object referenced by pointer maps to a single shared `PyDict` (including cyclic graphs
/// such as RooFit workspaces), avoiding exponential duplication during serialization.
struct ObjectDicts<'py, 'o> {
    py: Python<'py>,
    objects: &'o [Option<Object>],
    dicts: Vec<Option<Bound<'py, PyDict>>>,
    /// Object indices whose `PyDict` has been allocated but not yet populated.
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

    /// Return the shared `PyDict` for `index` (populated by [`Self::fill_all`]), or `None` for a null pointer.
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

    /// Convert a by-value embedded object into a new `PyDict` (nesting depth is bounded by the Rust reader).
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

impl ToPython for StreamedObject {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let is_root = |object: &Option<Object>| {
            let root = self.root();
            object.as_ref().is_some_and(|o| std::ptr::eq(o, root))
        };
        let mut dicts = ObjectDicts::new(py, self.objects());
        let root = dicts.pointee(self.objects().iter().position(is_root));
        dicts.fill_all()?;
        root.into_py_any(py)
    }
}

impl ToPython for ObjectList {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut dicts = ObjectDicts::new(py, self.store.objects());
        let items = self.items.into_iter();
        let items: Vec<_> = items
            .map(|(o, option)| (dicts.pointee(o), option))
            .collect();
        dicts.fill_all()?;
        items.into_py_any(py)
    }
}

impl ToPython for ObjectMap {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut dicts = ObjectDicts::new(py, self.store.objects());
        let entries = self.entries.into_iter();
        let entries: Vec<_> = entries
            .map(|(key, value)| (dicts.pointee(key), dicts.pointee(value)))
            .collect();
        dicts.fill_all()?;
        entries.into_py_any(py)
    }
}

/// Return `true` if a nested Python structure of dicts and lists contains a reference cycle.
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

// ---------------------------------------------------------------------------
// Histograms, profiles, efficiencies, graphs, analysis objects, RooFit

impl ToPython for Axis {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        record!(
            py,
            Axis {
                edges: self.bin_edges(),
                variable_edges: !self.edges.is_empty(),
                name: self.name,
                title: self.title,
                bins: self.bins,
                min: self.min,
                max: self.max,
                labels: self.labels,
            }
        )
    }
}

impl ToPython for AnyHistogram {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        macro_rules! histogram {
            ($class:ident, $dimension:literal, $h:ident, [$($sum:ident),*]) => {
                record!(py, $class {
                    class_name: $h.class_name,
                    name: $h.name,
                    title: $h.title,
                    dimension: $dimension as usize,
                    entries: $h.entries,
                    axes: vec![$h.x_axis, $h.y_axis, $h.z_axis],
                    contents: $h.contents,
                    sumw2: $h.sumw2,
                    stats: vec![$($h.$sum),*],
                    bin_error_option: format!("{:?}", $h.bin_error_option),
                })
            };
        }
        match self {
            AnyHistogram::One(h) => {
                histogram!(Histogram1D, 1, h, [tsumw, tsumw2, tsumwx, tsumwx2])
            }
            AnyHistogram::Two(h) => {
                histogram!(
                    Histogram2D,
                    2,
                    h,
                    [tsumw, tsumw2, tsumwx, tsumwx2, tsumwy, tsumwy2, tsumwxy]
                )
            }
            AnyHistogram::Three(h) => histogram!(
                Histogram3D,
                3,
                h,
                [
                    tsumw, tsumw2, tsumwx, tsumwx2, tsumwy, tsumwy2, tsumwxy, tsumwz, tsumwz2,
                    tsumwxz, tsumwyz
                ]
            ),
        }
    }
}

/// Extract a typed attribute from a Python object.
fn attribute<'py, T: FromPyObjectOwned<'py>>(
    object: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<T> {
    object.getattr(name)?.extract().map_err(Into::into)
}

fn axis_from_py(object: &Bound<'_, PyAny>) -> PyResult<Axis> {
    let mut axis = Axis {
        name: attribute(object, "name")?,
        title: attribute(object, "title")?,
        bins: attribute(object, "bins")?,
        min: attribute(object, "min")?,
        max: attribute(object, "max")?,
        ..Axis::default()
    };
    if attribute(object, "variable_edges")? {
        axis.edges = attribute(object, "edges")?;
    }
    axis.labels = attribute(object, "labels")?;
    Ok(axis)
}

/// Reconstruct a Rust [`AnyHistogram`] from a Python `hep_root.Histogram` dataclass instance.
pub fn histogram_from_py(object: &Bound<'_, PyAny>) -> PyResult<AnyHistogram> {
    let class_name = attribute(object, "class_name")?;
    let name = attribute(object, "name")?;
    let title = attribute(object, "title")?;
    let dimension: usize = attribute(object, "dimension")?;
    let entries = attribute(object, "entries")?;
    let axes = object.getattr("axes")?.try_iter()?;
    let mut axes = axes
        .map(|axis| axis_from_py(&axis?))
        .collect::<PyResult<Vec<_>>>()?
        .into_iter();
    let mut next_axis = |name: &str| {
        axes.next().unwrap_or_else(|| Axis {
            name: name.into(),
            bins: 1,
            max: 1.0,
            ..Axis::default()
        })
    };
    let (x_axis, y_axis, z_axis) = (next_axis("xaxis"), next_axis("yaxis"), next_axis("zaxis"));
    let contents = attribute(object, "contents")?;
    let sumw2 = attribute(object, "sumw2")?;
    let stats: Vec<f64> = attribute(object, "stats")?;
    let bin_error_option = match attribute::<String>(object, "bin_error_option")?.as_str() {
        "Poisson" => BinErrorOption::Poisson,
        "Poisson2" => BinErrorOption::Poisson2,
        _ => BinErrorOption::Normal,
    };
    let stat = |index: usize| stats.get(index).copied().unwrap_or(0.0);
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

fn profile_to_python(
    py: Python<'_>,
    histogram: AnyHistogram,
    bins: ProfileBins,
    range: (f64, f64),
    stats: (f64, f64),
) -> PyResult<Py<PyAny>> {
    let per_cell = |value: fn(&ProfileBins, usize) -> f64| -> Vec<f64> {
        (0..bins.bin_entries.len())
            .map(|cell| value(&bins, cell))
            .collect()
    };
    record!(
        py,
        Profile {
            histogram: histogram,
            _values: per_cell(ProfileBins::content),
            _errors: per_cell(ProfileBins::error),
            _effective_entries: per_cell(ProfileBins::effective_entries),
            error_mode: format!("{:?}", bins.error_mode),
            bin_entries: bins.bin_entries,
            bin_sumw2: bins.bin_sumw2,
            range: range,
            profile_stats: stats,
        }
    )
}

impl ToPython for Profile {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (range, stats) = ((self.y_min, self.y_max), (self.tsumwy, self.tsumwy2));
        profile_to_python(
            py,
            AnyHistogram::One(self.histogram),
            self.bins,
            range,
            stats,
        )
    }
}

impl ToPython for Profile2D {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (range, stats) = ((self.z_min, self.z_max), (self.tsumwz, self.tsumwz2));
        profile_to_python(
            py,
            AnyHistogram::Two(self.histogram),
            self.bins,
            range,
            stats,
        )
    }
}

impl ToPython for Profile3D {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (range, stats) = ((self.t_min, self.t_max), (self.tsumwt, self.tsumwt2));
        profile_to_python(
            py,
            AnyHistogram::Three(self.histogram),
            self.bins,
            range,
            stats,
        )
    }
}

impl ToPython for Efficiency {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let cells = self.total.contents().len();
        let (mut values, mut low, mut high) = (
            vec![f64::NAN; cells],
            vec![f64::NAN; cells],
            vec![f64::NAN; cells],
        );
        for cell in 0..cells {
            if let Ok(interval) = self.interval(cell) {
                values[cell] = interval.efficiency;
                low[cell] = interval.error_low;
                high[cell] = interval.error_up;
            }
        }
        record!(
            py,
            Efficiency {
                dimension: self.dimension(),
                class_name: self.class_name,
                name: self.name,
                title: self.title,
                passed: self.passed,
                total: self.total,
                statistic: format!("{:?}", self.statistic),
                confidence_level: self.confidence_level,
                beta_alpha: self.beta_alpha,
                beta_beta: self.beta_beta,
                beta_bin_parameters: self.beta_bin_parameters,
                weight: self.weight,
                uses_weights: self.uses_weights,
                is_bayesian: self.is_bayesian,
                posterior_mode: self.posterior_mode,
                shortest_interval: self.shortest_interval,
                uses_bin_prior: self.uses_bin_prior,
                _values: values,
                _errors_low: low,
                _errors_high: high,
            }
        )
    }
}

macro_rules! graph {
    ($py:expr, $g:ident, $z:expr, $ez_low:expr, $ez_high:expr) => {
        record!(
            $py,
            Graph {
                class_name: $g.class_name,
                name: $g.name,
                title: $g.title,
                x: $g.x,
                y: $g.y,
                z: $z,
                ex_low: $g.ex_low,
                ex_high: $g.ex_high,
                ey_low: $g.ey_low,
                ey_high: $g.ey_high,
                ez_low: $ez_low,
                ez_high: $ez_high,
                minimum: $g.minimum,
                maximum: $g.maximum,
            }
        )
    };
}

impl ToPython for Graph {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        graph!(py, self, py.None(), py.None(), py.None())
    }
}

impl ToPython for Graph2D {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        graph!(py, self, self.z, self.ez_low, self.ez_high)
    }
}

/// Convert `values` into a reshaped NumPy array if `values.len()` matches `shape`, otherwise return 1D.
fn shaped(py: Python<'_>, values: Vec<f64>, shape: &[usize]) -> PyResult<Py<PyAny>> {
    let fits = !values.is_empty() && values.len() == shape.iter().product::<usize>();
    let array = values.into_pyarray(py);
    if fits && !shape.is_empty() {
        Ok(array.reshape(shape.to_vec())?.into_any().unbind())
    } else {
        Ok(array.into_any().unbind())
    }
}

impl ToPython for FitResult {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let square = [self.final_parameters.len(); 2];
        record!(
            py,
            FitResult {
                name: self.name,
                title: self.title,
                status: self.status,
                covariance_quality: self.covariance_quality,
                min_nll: self.min_nll,
                edm: self.edm,
                invalid_nll: self.invalid_nll,
                status_history: self.status_history,
                constant_parameters: self.constant_parameters,
                initial_parameters: self.initial_parameters,
                final_parameters: self.final_parameters,
                correlation: shaped(py, self.correlation, &square)?,
                covariance: shaped(py, self.covariance, &square)?,
                global_correlations: self.global_correlations,
            }
        )
    }
}

impl ToPython for DataHistAxis {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self {
            DataHistAxis::Real {
                name,
                title,
                bins,
                min,
                max,
                edges,
                uniform,
            } => record!(
                py,
                DataHistAxis {
                    kind: "Real",
                    name: name,
                    title: title,
                    bins: bins,
                    min: min,
                    max: max,
                    edges: edges,
                    uniform: uniform,
                    states: Vec::<(String, i32)>::new(),
                }
            ),
            DataHistAxis::Category {
                name,
                title,
                states,
            } => record!(
                py,
                DataHistAxis {
                    kind: "Category",
                    name: name,
                    title: title,
                    bins: states.len(),
                    min: py.None(),
                    max: py.None(),
                    edges: py.None(),
                    uniform: false,
                    states: states,
                }
            ),
        }
    }
}

impl ToPython for DataHist {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        record!(
            py,
            DataHist {
                bin_errors: self.bin_errors(),
                name: self.name,
                title: self.title,
                axes: self.axes,
                weights: self.weights,
                sumw2: self.sumw2,
                errors_low: self.errors_low,
                errors_high: self.errors_high,
                bin_volumes: self.bin_volumes,
                sum_entries: self.sum_entries,
            }
        )
    }
}

impl ToPython for DataColumn {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self {
            DataColumn::Real {
                name,
                title,
                values,
            } => record!(
                py,
                DataColumn {
                    kind: "Real",
                    name: name,
                    title: title,
                    values: values,
                    states: Vec::<(String, i32)>::new(),
                    indices: py.None(),
                }
            ),
            DataColumn::Category {
                name,
                title,
                states,
                indices,
            } => record!(
                py,
                DataColumn {
                    kind: "Category",
                    name: name,
                    title: title,
                    values: py.None(),
                    states: states,
                    indices: indices,
                }
            ),
        }
    }
}

impl ToPython for ParameterValue {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self {
            ParameterValue::Bool(b) => b.into_py_any(py),
            ParameterValue::Int(i) => i.into_py_any(py),
            ParameterValue::UInt(u) => u.into_py_any(py),
            ParameterValue::Float(f) => f.into_py_any(py),
            _ => Ok(py.None()),
        }
    }
}

impl ToPython for Matrix {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = self
            .values
            .into_pyarray(py)
            .reshape([self.rows, self.cols])?;
        record!(
            py,
            Matrix {
                class_name: self.class_name,
                rows: self.rows,
                cols: self.cols,
                row_lower_bound: self.row_lower_bound,
                col_lower_bound: self.col_lower_bound,
                symmetric: self.symmetric,
                tolerance: self.tolerance,
                values: values.into_any().unbind(),
            }
        )
    }
}

impl ToPython for SparseHistogram {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let bins = &self.bins;
        let coordinates: Vec<_> = bins.iter().flat_map(|b| b.coords.iter().copied()).collect();
        let coordinates = coordinates
            .into_pyarray(py)
            .reshape([bins.len(), self.axes.len()])?;
        let sumw2 = bins.iter().any(|b| b.sumw2.is_some()).then(|| {
            let sums = bins.iter().map(|b| b.sumw2.unwrap_or(f64::NAN));
            sums.collect::<Vec<_>>()
        });
        record!(
            py,
            SparseHistogram {
                contents: bins.iter().map(|b| b.content).collect::<Vec<f64>>(),
                sumw2: sumw2,
                coordinates: coordinates.into_any().unbind(),
                class_name: self.class_name,
                name: self.name,
                title: self.title,
                axes: self.axes,
                entries: self.entries,
                tsumw: self.tsumw,
                tsumw2: self.tsumw2,
                tsumwx: self.tsumwx,
                tsumwx2: self.tsumwx2,
            }
        )
    }
}

impl ToPython for NdHistogram {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let shape: Vec<usize> = self.axes.iter().map(|a| a.bins + 2).collect();
        record!(
            py,
            NdHistogram {
                class_name: self.class_name,
                name: self.name,
                title: self.title,
                axes: self.axes,
                entries: self.entries,
                tsumw: self.tsumw,
                tsumw2: self.tsumw2,
                tsumwx: self.tsumwx,
                tsumwx2: self.tsumwx2,
                contents: shaped(py, self.contents, &shape)?,
                sumw2: shaped(py, self.sumw2, &shape)?,
            }
        )
    }
}

// ---------------------------------------------------------------------------
// Writer helpers (Python -> hep_root::write / hep_root::rntuple)

pub fn parse_compression(
    name: Option<&str>,
    level: Option<u32>,
    default_codec: &str,
) -> PyResult<Compression> {
    let codec = name.unwrap_or(default_codec).to_ascii_lowercase();
    match (codec.as_str(), level) {
        ("none" | "uncompressed", None | Some(0)) => Ok(Compression::None),
        ("none" | "uncompressed", Some(level)) => Err(PyValueError::new_err(format!(
            "compression={codec:?} cannot be combined with nonzero level={level}"
        ))),
        ("zlib", level) => Ok(Compression::Zlib(level.unwrap_or(6))),
        ("lz4", level) => Ok(Compression::Lz4(level.unwrap_or(4))),
        ("zstd", level) => Ok(Compression::Zstd(level.unwrap_or(1))),
        _ => Err(PyValueError::new_err(format!(
            "unsupported compression {codec:?} (expected 'none', 'zlib', 'lz4', or 'zstd')"
        ))),
    }
}

/// Parse a lowercase NumPy or ROOT scalar type name into a [`Kind`].
fn kind_from_name(name: &str) -> Option<Kind> {
    Some(match name {
        "bool" => Kind::Bool,
        "i8" | "int8" => Kind::I8,
        "u8" | "uint8" => Kind::U8,
        "i16" | "int16" => Kind::I16,
        "u16" | "uint16" => Kind::U16,
        "i32" | "int32" | "int" => Kind::I32,
        "u32" | "uint32" => Kind::U32,
        "i64" | "int64" => Kind::I64,
        "u64" | "uint64" => Kind::U64,
        "f32" | "float32" | "float" => Kind::F32,
        "f64" | "float64" | "double" => Kind::F64,
        _ => return None,
    })
}

fn parse_kind(s: &str) -> PyResult<Kind> {
    let name = s.to_ascii_lowercase();
    match name.as_str() {
        "?" => Ok(Kind::Bool),
        "b" => Ok(Kind::I8),
        name => kind_from_name(name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown numeric kind {name:?}"))),
    }
}

pub fn parse_branch_spec(name: String, spec: &Bound<'_, PyAny>) -> PyResult<BranchSpec> {
    if let Ok(s) = spec.extract::<String>() {
        let kind = match s.as_str() {
            "string" | "std::string" | "str" => BranchKind::StdString,
            "TString" | "tstring" => BranchKind::TString,
            "vector<string>" | "vector<std::string>" | "vec_str" => BranchKind::VectorString,
            other => match template_argument(other, "vector") {
                Some(item) => BranchKind::Vector(parse_kind(item)?),
                None => BranchKind::Scalar(parse_kind(other)?),
            },
        };
        return Ok(BranchSpec::new(name, kind));
    }
    let tuple = spec.cast::<PyTuple>().map_err(|_| {
        PyTypeError::new_err("branch spec must be a type string or tuple ('fixed', kind, len) / ('counted', kind, counter) / ('vector', kind)")
    })?;
    let kind = || parse_kind(&tuple.get_item(1)?.extract::<String>()?);
    let kind = match tuple.get_item(0)?.extract::<String>()?.as_str() {
        "scalar" => BranchKind::Scalar(kind()?),
        "fixed" => BranchKind::FixedArray {
            kind: kind()?,
            len: tuple.get_item(2)?.extract()?,
        },
        "counted" => BranchKind::CountedArray {
            kind: kind()?,
            counter: tuple.get_item(2)?.extract()?,
        },
        "vector" => BranchKind::Vector(kind()?),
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

/// Extract the inner type argument `T` from `"name<T>"`.
fn template_argument<'s>(s: &'s str, name: &str) -> Option<&'s str> {
    s.strip_prefix(name)?.strip_prefix('<')?.strip_suffix('>')
}

/// Validate a NumPy array's scalar [`Kind`] and return a contiguous little-endian copy/view.
fn standard_array<'py>(array: &Bound<'py, PyAny>) -> PyResult<(Kind, Bound<'py, PyAny>)> {
    let dtype = array
        .cast::<PyUntypedArray>()
        .map_err(|_| PyTypeError::new_err("expected 1D NumPy array"))?
        .dtype();
    let name: String = dtype.getattr("name")?.extract()?;
    let kind = kind_from_name(&name).ok_or_else(|| {
        PyTypeError::new_err(format!("unsupported NumPy dtype {:?}", dtype.to_string()))
    })?;
    let options = [
        ("order", "C".into_bound_py_any(array.py())?),
        ("copy", false.into_bound_py_any(array.py())?),
    ];
    let dtype = dtype.call_method1("newbyteorder", ("<",))?;
    let array = array.call_method("astype", (dtype,), Some(&options.into_py_dict(array.py())?))?;
    Ok((kind, array))
}

fn numpy_vec<T: Element + Copy>(array: &Bound<'_, PyAny>) -> PyResult<Vec<T>> {
    let array: PyReadonlyArray1<'_, T> = array.extract()?;
    Ok(array.as_array().to_vec())
}

/// Extract `(Kind, little_endian_bytes)` from a NumPy array.
fn numpy_bytes(array: &Bound<'_, PyAny>) -> PyResult<(Kind, Vec<u8>)> {
    let (kind, array) = standard_array(array)?;
    Ok((kind, numpy_vec(&array.call_method1("view", ("u1",))?)?))
}

/// Extract a 1D NumPy array of non-negative 64-bit counts or offsets as `Vec<usize>`.
fn numpy_unsigned<T: TryFrom<i64>>(array: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<T>> {
    let array: PyReadonlyArray1<'_, i64> = array.extract()?;
    let convert =
        |&n: &i64| T::try_from(n).map_err(|_| PyValueError::new_err(format!("negative {what}")));
    array.as_array().iter().map(convert).collect()
}

/// Unpack a tagged Python tuple `(tag, arg0, ...)` into its tag string and an element-extraction closure.
fn tagged<'a, 'py>(
    object: &'a Bound<'py, PyAny>,
    expected: &'static str,
) -> PyResult<(String, impl Fn(usize) -> PyResult<Bound<'py, PyAny>> + 'a)> {
    let tuple = object
        .cast::<PyTuple>()
        .map_err(|_| PyTypeError::new_err(expected))?;
    Ok((tuple.get_item(0)?.extract()?, |i| tuple.get_item(i)))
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
pub fn py_to_column(object: &Bound<'_, PyAny>) -> PyResult<Column> {
    let (tag, item) = tagged(object, "internal: expected tagged column tuple")?;
    Ok(match tag.as_str() {
        "scalar" => {
            let (kind, array) = standard_array(&item(1)?)?;
            match kind {
                Kind::Bool => Column::Bool(numpy_vec(&array)?),
                Kind::I8 => Column::I8(numpy_vec(&array)?),
                Kind::U8 => Column::U8(numpy_vec(&array)?),
                Kind::I16 => Column::I16(numpy_vec(&array)?),
                Kind::U16 => Column::U16(numpy_vec(&array)?),
                Kind::I32 => Column::I32(numpy_vec(&array)?),
                Kind::U32 => Column::U32(numpy_vec(&array)?),
                Kind::I64 => Column::I64(numpy_vec(&array)?),
                Kind::U64 => Column::U64(numpy_vec(&array)?),
                Kind::F32 => Column::F32(numpy_vec(&array)?),
                Kind::F64 => Column::F64(numpy_vec(&array)?),
            }
        }
        "fixed" => {
            let len = item(1)?.extract()?;
            let (kind, values) = numpy_bytes(&item(2)?)?;
            Column::FixedArray { kind, len, values }
        }
        "counted" => {
            let counter = item(1)?.extract()?;
            let counts = numpy_unsigned(&item(2)?, "count")?;
            let (kind, values) = numpy_bytes(&item(3)?)?;
            Column::Counted {
                counter,
                kind,
                counts,
                values,
            }
        }
        "vector" => {
            let counts = numpy_unsigned(&item(1)?, "count")?;
            let (kind, values) = numpy_bytes(&item(2)?)?;
            Column::Vector {
                kind,
                counts,
                values,
            }
        }
        "string" => Column::StdString(item(1)?.extract()?),
        "tstring" => Column::TString(item(1)?.extract()?),
        "vector_string" => Column::VectorString(item(1)?.extract()?),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown column tag {other:?}"
            )))
        }
    })
}

fn parse_write_axes(axes: &[Bound<'_, PyAny>]) -> PyResult<Vec<write::Axis>> {
    let axis = |axis: &Bound<'_, PyAny>| match axis.extract() {
        Ok((bins, min, max)) => Ok(write::Axis::Fixed { bins, min, max }),
        Err(_) => axis.extract().map(write::Axis::Variable),
    };
    axes.iter().map(axis).collect()
}

/// Extract `(class_name, name, title, axes, contents, sumw2, entries)` for a histogram including flow bins.
pub type HistogramTuple<'py> = (
    String,
    String,
    String,
    Vec<Bound<'py, PyAny>>,
    Vec<f64>,
    Option<Vec<f64>>,
    Option<f64>,
);

pub fn parse_write_histogram(
    class_name: &str,
    name: &str,
    title: &str,
    axes: &[Bound<'_, PyAny>],
    contents: Vec<f64>,
    sumw2: Option<Vec<f64>>,
    entries: Option<f64>,
    with_flows: bool,
) -> PyResult<write::Histogram> {
    let class = HistogramClass::from_name(class_name).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown histogram class {class_name:?} (expected TH1C..TH3D)"
        ))
    })?;
    let axes = parse_write_axes(axes)?;
    let mut h = match (class.dimension(), axes.as_slice()) {
        (1, [x]) => write::Histogram::new(class, name, title, x.clone()),
        (2, [x, y]) => write::Histogram::new_2d(class, name, title, x.clone(), y.clone()),
        (3, [x, y, z]) => {
            write::Histogram::new_3d(class, name, title, x.clone(), y.clone(), z.clone())
        }
        (expected, _) => {
            return Err(PyValueError::new_err(format!(
                "class {class_name} expects {expected} axes, got {}",
                axes.len()
            )))
        }
    };
    if with_flows {
        h.contents = contents;
        h.sumw2 = sumw2.unwrap_or_default();
    } else {
        h = h.with_values(&contents);
        if let Some(variances) = sumw2 {
            h = h.with_variances(&variances);
        }
    }
    h.entries = entries;
    Ok(h)
}

/// Extract optional `(bin, label)` lists for the x, y, and z axes.
pub type AxisLabels = [Vec<(usize, String)>; 3];

pub fn label_axes(
    h: &mut write::Histogram,
    x_title: Option<String>,
    y_title: Option<String>,
    z_title: Option<String>,
    labels: Option<AxisLabels>,
) {
    h.x_title = x_title.unwrap_or_default();
    h.y_title = y_title.unwrap_or_default();
    h.z_title = z_title.unwrap_or_default();
    h.labels = labels.unwrap_or_default();
}

pub fn empty_write_profile(
    name: &str,
    title: &str,
    axes: &[Bound<'_, PyAny>],
) -> PyResult<write::Profile> {
    let axes = parse_write_axes(axes)?;
    match axes.as_slice() {
        [x] => Ok(write::Profile::new(name, title, x.clone())),
        [x, y] => Ok(write::Profile::new_2d(name, title, x.clone(), y.clone())),
        [x, y, z] => Ok(write::Profile::new_3d(
            name,
            title,
            x.clone(),
            y.clone(),
            z.clone(),
        )),
        _ => Err(PyValueError::new_err(format!(
            "profile expects 1, 2, or 3 axes, got {}",
            axes.len()
        ))),
    }
}

pub fn parse_efficiency_statistic(s: &str) -> PyResult<EfficiencyStatistic> {
    use EfficiencyStatistic::*;
    [
        ClopperPearson,
        Normal,
        Wilson,
        AgrestiCoull,
        FeldmanCousins,
        BayesianJeffrey,
        BayesianUniform,
        Bayesian,
        MidP,
    ]
    .into_iter()
    .find(|statistic| format!("{statistic:?}") == s)
    .ok_or_else(|| PyValueError::new_err(format!("unknown EfficiencyStatistic {s:?}")))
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

/// Parse a policy enum name for merge or conversion options.
pub fn parse_unsupported_policy<P>(s: &str, error: P, skip: P) -> PyResult<P> {
    match s.to_ascii_lowercase().as_str() {
        "error" => Ok(error),
        "skip" => Ok(skip),
        other => Err(PyValueError::new_err(format!(
            "unknown unsupported_policy {other:?} (expected 'error' or 'skip')"
        ))),
    }
}

// ---------------------------------------------------------------------------
// RNTuple schema & batch conversion (Python -> hep_root::rntuple)

fn parse_field_spec(object: &Bound<'_, PyAny>) -> PyResult<FieldSpec> {
    if let Ok(s) = object.extract::<String>() {
        return parse_field_spec_str(&s);
    }
    let (tag, item) = tagged(
        object,
        "RNTuple field spec must be a type string or tagged tuple",
    )?;
    match tag.as_str() {
        "vector" => Ok(FieldSpec::vector(parse_field_spec(&item(1)?)?)),
        "rvec" => Ok(FieldSpec::rvec(parse_field_spec(&item(1)?)?)),
        "array" => Ok(FieldSpec::array(
            item(1)?.extract()?,
            parse_field_spec(&item(2)?)?,
        )),
        "optional" => Ok(FieldSpec::optional(parse_field_spec(&item(1)?)?)),
        "record" => {
            let type_name: String = item(1)?.extract()?;
            let fields = named_items(&item(2)?, parse_field_spec)?;
            if type_name.is_empty() {
                Ok(FieldSpec::untyped_record(fields))
            } else {
                Ok(FieldSpec::record(type_name, fields))
            }
        }
        "encoded" => {
            let inner = parse_field_spec(&item(1)?)?;
            Ok(inner.with_encoding(parse_encoding(&item(2)?.extract::<String>()?)?))
        }
        other => Err(PyValueError::new_err(format!(
            "unknown RNTuple field spec tag {other:?}"
        ))),
    }
}

/// Extract `(name, value)` pairs for a record, applying `convert` to each value.
fn named_items<T>(
    items: &Bound<'_, PyAny>,
    convert: fn(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<(String, T)>> {
    let named = |item: PyResult<Bound<'_, PyAny>>| {
        let item = item?;
        let pair = item.cast::<PyTuple>()?;
        Ok((pair.get_item(0)?.extract()?, convert(&pair.get_item(1)?)?))
    };
    items.try_iter()?.map(named).collect()
}

fn parse_encoding(s: &str) -> PyResult<ColumnEncoding> {
    let name = s.to_ascii_lowercase();
    Ok(ColumnEncoding::Explicit(match name.as_str() {
        "default" => return Ok(ColumnEncoding::Default),
        "plain" => return Ok(ColumnEncoding::Plain),
        "index32" => ColumnType::Index32,
        "index64" => ColumnType::Index64,
        "splitindex32" => ColumnType::SplitIndex32,
        "splitindex64" => ColumnType::SplitIndex64,
        "splitint16" => ColumnType::SplitInt16,
        "splitint32" => ColumnType::SplitInt32,
        "splitint64" => ColumnType::SplitInt64,
        "splituint16" => ColumnType::SplitUInt16,
        "splituint32" => ColumnType::SplitUInt32,
        "splituint64" => ColumnType::SplitUInt64,
        "splitreal32" => ColumnType::SplitReal32,
        "splitreal64" => ColumnType::SplitReal64,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown RNTuple column encoding {name:?}"
            )))
        }
    }))
}

fn parse_field_spec_str(s: &str) -> PyResult<FieldSpec> {
    let s = s.trim();
    for (container, field) in [
        ("vector", FieldSpec::vector as fn(FieldSpec) -> FieldSpec),
        ("rvec", FieldSpec::rvec),
        ("optional", FieldSpec::optional),
    ] {
        if let Some(item) = template_argument(s, container) {
            return Ok(field(parse_field_spec_str(item)?));
        }
    }
    let name = s.to_ascii_lowercase();
    Ok(match (name.as_str(), kind_from_name(&name)) {
        ("char", _) => FieldSpec::Char,
        ("byte", _) => FieldSpec::Byte,
        ("str" | "string" | "std::string", _) => FieldSpec::String,
        (_, Some(kind)) => match kind {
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
        },
        (name, None) => {
            return Err(PyValueError::new_err(format!(
                "unknown RNTuple field type {name:?}"
            )))
        }
    })
}

pub fn build_rntuple_schema(
    fields: Vec<(String, Bound<'_, PyAny>)>,
    description: Option<String>,
) -> PyResult<(RNTupleSchema, Vec<FieldSpec>)> {
    let mut schema = RNTupleSchema::new();
    if let Some(description) = description {
        schema = schema.with_description(description);
    }
    let mut specs = Vec::with_capacity(fields.len());
    for (name, object) in fields {
        let spec = parse_field_spec(&object)?;
        specs.push(spec.clone());
        schema = schema.field(name, spec);
    }
    Ok((schema, specs))
}

/// Convert a single Python value into an RNTuple `EntryValue` guided by `spec`.
pub fn py_to_entry_value(object: &Bound<'_, PyAny>, spec: &FieldSpec) -> PyResult<EntryValue> {
    Ok(match spec {
        FieldSpec::Encoded { spec, .. } => return py_to_entry_value(object, spec),
        FieldSpec::Bool => EntryValue::Bool(object.extract()?),
        FieldSpec::Char => EntryValue::Char(object.extract()?),
        FieldSpec::Byte => EntryValue::Byte(object.extract()?),
        FieldSpec::I8 => EntryValue::I8(object.extract()?),
        FieldSpec::U8 => EntryValue::U8(object.extract()?),
        FieldSpec::I16 => EntryValue::I16(object.extract()?),
        FieldSpec::U16 => EntryValue::U16(object.extract()?),
        FieldSpec::I32 => EntryValue::I32(object.extract()?),
        FieldSpec::U32 => EntryValue::U32(object.extract()?),
        FieldSpec::I64 => EntryValue::I64(object.extract()?),
        FieldSpec::U64 => EntryValue::U64(object.extract()?),
        FieldSpec::F32 => EntryValue::F32(object.extract()?),
        FieldSpec::F64 => EntryValue::F64(object.extract()?),
        FieldSpec::String => EntryValue::String(object.extract()?),
        FieldSpec::Vector(inner)
        | FieldSpec::RVec(inner)
        | FieldSpec::Array { item: inner, .. } => EntryValue::List(
            object
                .try_iter()?
                .map(|item| py_to_entry_value(&item?, inner))
                .collect::<PyResult<_>>()?,
        ),
        FieldSpec::Optional(_) if object.is_none() => EntryValue::Option(None),
        FieldSpec::Optional(inner) => {
            EntryValue::Option(Some(Box::new(py_to_entry_value(object, inner)?)))
        }
        FieldSpec::Record { fields, .. } => {
            let mut values = Vec::with_capacity(fields.len());
            if let Ok(dict) = object.cast::<PyDict>() {
                for (name, spec) in fields {
                    let value = dict.get_item(name)?.ok_or_else(|| {
                        PyValueError::new_err(format!("missing record field {name:?}"))
                    })?;
                    values.push(py_to_entry_value(&value, spec)?);
                }
            } else {
                let items = object.try_iter()?.collect::<PyResult<Vec<_>>>()?;
                if items.len() != fields.len() {
                    return Err(PyValueError::new_err(format!(
                        "record expects {} fields, got {}",
                        fields.len(),
                        items.len()
                    )));
                }
                for (item, (_, spec)) in items.iter().zip(fields) {
                    values.push(py_to_entry_value(item, spec)?);
                }
            }
            EntryValue::Record(values)
        }
        _ => return Err(PyValueError::new_err("unsupported RNTuple FieldSpec")),
    })
}

/// Convert a columnar tagged batch object from Python into `FieldData` for fast `fill_batch`.
/// Tagged format mirrors `field_data_to_py`:
/// - `("values", np_1d)`
/// - `("strings", list_of_str)`
/// - `("collection", offsets_i64_np, inner)`
/// - `("array", size, inner)`
/// - `("optional", valid_bool_np, inner)`
/// - `("record", len, [(name, inner), ...])`
pub fn py_to_field_data(object: &Bound<'_, PyAny>) -> PyResult<FieldData> {
    let (tag, item) = tagged(object, "expected tagged FieldData tuple")?;
    let items = || Ok::<_, PyErr>(Box::new(py_to_field_data(&item(2)?)?));
    Ok(match tag.as_str() {
        "values" => {
            let (kind, bytes) = numpy_bytes(&item(1)?)?;
            FieldData::Values(Values {
                kind,
                bytes,
                counts: None,
            })
        }
        "strings" => {
            let mut offsets = vec![0];
            let mut bytes = Vec::new();
            for s in item(1)?.extract::<Vec<String>>()? {
                bytes.extend_from_slice(s.as_bytes());
                offsets.push(bytes.len() as u64);
            }
            FieldData::Strings { offsets, bytes }
        }
        "collection" => FieldData::Collection {
            offsets: numpy_unsigned(&item(1)?, "offset")?,
            items: items()?,
        },
        "array" => FieldData::Array {
            size: item(1)?.extract()?,
            items: items()?,
        },
        "optional" => FieldData::Optional {
            valid: numpy_vec(&item(1)?)?,
            items: items()?,
        },
        "record" => FieldData::Record {
            len: item(1)?.extract()?,
            fields: named_items(&item(2)?, py_to_field_data)?,
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown FieldData tag {other:?}"
            )))
        }
    })
}
