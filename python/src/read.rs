//! PyO3 bindings for reading ROOT files, trees, RNTuples, RooFit/RooStats objects, histograms,
//! profiles, efficiencies, graphs, analysis objects, streamed objects, and multi-file chains.
//!
//! Every file I/O, decompression, and parsing operation releases the Python GIL via `py.detach`.

use std::sync::Arc;

use hep_root::bulk::{NestedValues, Values};
use hep_root::chain::{RNTupleChain, TreeChain};
use hep_root::columns::nested_vector_info;
use hep_root::file::{latest_cycles, Key};
use hep_root::members::StreamedObject;
use hep_root::objects::{classify, ObjectKind};
use hep_root::rntuple::RNTuple;
use hep_root::strings::{is_string, is_string_vector};
use hep_root::tree::{Branch, Tree};
use hep_root::tree_objects::{is_object_branch, is_object_vector_branch};
use hep_root::remote::{self, RemoteScheme};
use hep_root::{AnySource, ByteSource, Error, LocalFile, RemoteFile, RootFile};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::convert;
use crate::map_err;
use crate::source::{extract_bytes_like, parse_remote_options, NamedMemorySource, PyFileLikeSource, PySource};

enum BranchReadResult {
    Numeric(Values),
    Nested(NestedValues),
    Strings(Vec<String>),
    StringVectors(Vec<Vec<String>>),
    Objects(Vec<StreamedObject>),
}

fn is_numeric_branch(branch: &Branch) -> bool {
    !is_string(branch)
        && !is_string_vector(branch)
        && nested_vector_info(branch).is_none()
        && !is_object_branch(branch)
        && !is_object_vector_branch(branch)
}

fn read_branch_any(
    file: &RootFile<PySource>,
    branch: &Branch,
    first: i64,
    last: i64,
) -> hep_root::Result<BranchReadResult> {
    if is_string(branch) {
        Ok(BranchReadResult::Strings(file.read_strings(branch, first, last)?))
    } else if is_string_vector(branch) {
        Ok(BranchReadResult::StringVectors(file.read_string_vectors(branch, first, last)?))
    } else if nested_vector_info(branch).is_some() {
        Ok(BranchReadResult::Nested(file.read_nested_range(branch, first, last)?))
    } else if is_object_branch(branch) || is_object_vector_branch(branch) {
        Ok(BranchReadResult::Objects(file.read_object_range(branch, first, last)?))
    } else {
        Ok(BranchReadResult::Numeric(file.read_range(branch, first, last)?))
    }
}

fn branch_result_to_py<'py>(py: Python<'py>, res: BranchReadResult) -> PyResult<Py<PyAny>> {
    match res {
        BranchReadResult::Numeric(v) => convert::values_to_py(py, v),
        BranchReadResult::Nested(n) => convert::nested_to_py(py, n),
        BranchReadResult::Strings(s) => Ok(PyTuple::new(
            py,
            &["strings".into_pyobject(py)?.into_any().unbind(), s.into_pyobject(py)?.into_any().unbind()],
        )?
        .into_any()
        .unbind()),
        BranchReadResult::StringVectors(sv) => Ok(PyTuple::new(
            py,
            &[
                "string_vectors".into_pyobject(py)?.into_any().unbind(),
                sv.into_pyobject(py)?.into_any().unbind(),
            ],
        )?
        .into_any()
        .unbind()),
        BranchReadResult::Objects(objs) => {
            let py_objs: Vec<Py<PyAny>> = objs
                .iter()
                .map(|o| convert::streamed_to_py(py, o))
                .collect::<PyResult<_>>()?;
            Ok(PyTuple::new(
                py,
                &[
                    "objects".into_pyobject(py)?.into_any().unbind(),
                    PyList::new(py, py_objs)?.into_any().unbind(),
                ],
            )?
            .into_any()
            .unbind())
        }
    }
}

fn key_to_dict<'py>(py: Python<'py>, k: &Key) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", &k.name)?;
    d.set_item("title", &k.title)?;
    d.set_item("class_name", &k.class_name)?;
    d.set_item("cycle", k.cycle)?;
    d.set_item("kind", convert::object_kind_label(classify(&k.class_name)))?;
    d.set_item("seek_key", k.seek_key)?;
    d.set_item("nbytes", k.nbytes)?;
    d.set_item("obj_len", k.obj_len)?;
    Ok(d.into_any().unbind())
}

fn collect_branch_paths(prefix: &str, branches: &[Branch], out: &mut Vec<(String, BranchMeta)>) {
    for b in branches {
        let path = if prefix.is_empty() {
            b.name.clone()
        } else {
            format!("{prefix}/{}", b.name)
        };
        let leaf_type = b.leaves.first().map(|l| l.class.clone()).unwrap_or_default();
        let meta = BranchMeta {
            name: b.name.clone(),
            path: path.clone(),
            class_name: b.class_name.clone(),
            leaf_type,
            entries: b.entries,
            is_string: is_string(b),
            is_string_vector: is_string_vector(b),
            is_nested: nested_vector_info(b).is_some(),
            is_object: is_object_branch(b) || is_object_vector_branch(b),
            has_subbranches: !b.branches.is_empty(),
        };
        out.push((path.clone(), meta));
        if !b.branches.is_empty() {
            collect_branch_paths(&path, &b.branches, out);
        }
    }
}

struct BranchMeta {
    name: String,
    path: String,
    class_name: String,
    leaf_type: String,
    entries: i64,
    is_string: bool,
    is_string_vector: bool,
    is_nested: bool,
    is_object: bool,
    has_subbranches: bool,
}

#[pyclass(name = "_RootFile")]
pub struct PyRootFile {
    path: String,
    inner: Arc<RootFile<PySource>>,
}

#[pymethods]
impl PyRootFile {
    #[new]
    #[pyo3(signature = (path, threads=0))]
    fn open(py: Python<'_>, path: String, threads: usize) -> PyResult<Self> {
        let p = path.clone();
        let rf = py
            .detach(move || LocalFile::open(&p).map(PySource::Local).and_then(RootFile::open))
            .map_err(map_err)?;
        rf.set_decompression_threads(threads);
        Ok(PyRootFile {
            path,
            inner: Arc::new(rf),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (url, threads=0, storage_options=None))]
    fn from_url(
        py: Python<'_>,
        url: String,
        threads: usize,
        storage_options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let opts = parse_remote_options(storage_options)?;
        let rf = py
            .detach(move || {
                RemoteFile::open_with(&url, opts)
                    .map(PySource::Remote)
                    .and_then(RootFile::open)
            })
            .map_err(map_err)?;
        rf.set_decompression_threads(threads);
        let path = rf.source().describe();
        Ok(PyRootFile {
            path,
            inner: Arc::new(rf),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (data, threads=0, name="memory"))]
    fn from_bytes(py: Python<'_>, data: &Bound<'_, PyAny>, threads: usize, name: &str) -> PyResult<Self> {
        let bytes = extract_bytes_like(data)?;
        let path = name.to_string();
        let desc = path.clone();
        let rf = py
            .detach(move || RootFile::open(PySource::Memory(NamedMemorySource::new(bytes, desc))))
            .map_err(map_err)?;
        rf.set_decompression_threads(threads);
        Ok(PyRootFile {
            path,
            inner: Arc::new(rf),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (obj, size, description="file-like", threads=0))]
    fn from_file_like(
        py: Python<'_>,
        obj: Py<PyAny>,
        size: u64,
        description: &str,
        threads: usize,
    ) -> PyResult<Self> {
        let path = description.to_string();
        let src = PyFileLikeSource::new(py, obj, size, path.clone())?;
        let rf = py
            .detach(move || RootFile::open(PySource::PyFile(src)))
            .map_err(map_err)?;
        rf.set_decompression_threads(threads);
        Ok(PyRootFile {
            path,
            inner: Arc::new(rf),
        })
    }

    #[getter]
    fn path(&self) -> &str {
        &self.path
    }

    #[getter]
    fn version(&self) -> u32 {
        self.inner.header().version
    }

    #[getter]
    fn decompression_threads(&self) -> usize {
        self.inner.decompression_threads()
    }

    #[setter]
    fn set_decompression_threads(&self, threads: usize) {
        self.inner.set_decompression_threads(threads);
    }

    fn stats(&self) -> (u64, u64, u64) {
        let s = self.inner.stats();
        (s.requests, s.ranges.len() as u64, s.bytes)
    }

    #[pyo3(signature = (directory="", latest=true))]
    fn keys<'py>(&self, py: Python<'py>, directory: &str, latest: bool) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let dir = directory.to_string();
        let keys = py
            .detach(move || {
                if dir.is_empty() {
                    Ok(file.keys().to_vec())
                } else {
                    file.directory_keys_at(&dir)
                }
            })
            .map_err(map_err)?;
        let selected: Vec<&Key> = if latest {
            latest_cycles(&keys)
        } else {
            keys.iter().collect()
        };
        let items: Vec<Py<PyAny>> = selected
            .into_iter()
            .map(|k| key_to_dict(py, k))
            .collect::<PyResult<_>>()?;
        Ok(PyList::new(py, items)?.into_any().unbind())
    }

    fn list_trees<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let listing = py.detach(move || file.trees_listing()).map_err(map_err)?;
        let trees: Vec<Py<PyAny>> = listing
            .trees
            .into_iter()
            .map(|t| {
                let td = PyDict::new(py);
                td.set_item("path", t.path)?;
                td.set_item("entries", t.entries)?;
                td.set_item("branches", t.branches)?;
                Ok(td.into_any().unbind())
            })
            .collect::<PyResult<_>>()?;
        let d = PyDict::new(py);
        d.set_item("trees", PyList::new(py, trees)?)?;
        d.set_item("rntuples", listing.rntuples)?;
        Ok(d.into_any().unbind())
    }

    fn tree(&self, py: Python<'_>, path: &str) -> PyResult<PyTree> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let t = py.detach(move || file.tree_at(&p)).map_err(map_err)?;
        Ok(PyTree {
            file: Arc::clone(&self.inner),
            tree: Arc::new(t),
        })
    }

    fn rntuple(&self, py: Python<'_>, path: &str) -> PyResult<PyRNTuple> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let nt = py.detach(move || file.rntuple_at(&p)).map_err(map_err)?;
        Ok(PyRNTuple {
            file: Arc::clone(&self.inner),
            ntuple: Arc::new(nt),
        })
    }

    fn fit_result<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let fit = py.detach(move || file.fit_result_at(&p)).map_err(map_err)?;
        convert::fit_result_to_dict(py, fit)
    }

    fn variables<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let vars = py.detach(move || file.variables_at(&p)).map_err(map_err)?;
        let list: Vec<Py<PyAny>> = vars
            .iter()
            .map(|v| convert::variable_to_dict(py, v))
            .collect::<PyResult<_>>()?;
        Ok(PyList::new(py, list)?.into_any().unbind())
    }

    fn workspace<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let ws = py.detach(move || file.workspace_at(&p)).map_err(map_err)?;
        convert::workspace_to_dict(py, ws)
    }

    fn diff_workspace<'py>(
        &self,
        py: Python<'py>,
        path: &str,
        other: &PyRootFile,
        other_path: &str,
    ) -> PyResult<Py<PyAny>> {
        let file_a = Arc::clone(&self.inner);
        let file_b = Arc::clone(&other.inner);
        let pa = path.to_string();
        let pb = other_path.to_string();
        let diff = py
            .detach(move || {
                let wa = file_a.workspace_at(&pa)?;
                let wb = file_b.workspace_at(&pb)?;
                Ok::<_, Error>(wa.diff(&wb))
            })
            .map_err(map_err)?;
        convert::workspace_diff_to_dict(py, diff)
    }

    fn data_hist<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let dh = py.detach(move || file.data_hist_at(&p)).map_err(map_err)?;
        convert::data_hist_to_dict(py, dh)
    }

    fn data_set<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let ds = py.detach(move || file.data_set_at(&p)).map_err(map_err)?;
        convert::data_set_to_dict(py, ds)
    }

    fn hist_pdf<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let hp = py.detach(move || file.hist_pdf_at(&p)).map_err(map_err)?;
        convert::hist_pdf_to_dict(py, hp)
    }

    fn formula_var<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let fv = py.detach(move || file.formula_var_at(&p)).map_err(map_err)?;
        convert::formula_var_to_dict(py, fv)
    }

    fn model_config<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let mc = py.detach(move || file.model_config_at(&p)).map_err(map_err)?;
        convert::model_config_to_dict(py, mc)
    }

    fn hypo_test_result<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let htr = py
            .detach(move || file.hypo_test_result_at(&p))
            .map_err(map_err)?;
        convert::hypo_test_result_to_dict(py, htr)
    }

    fn hypo_test_inverter_result<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let htir = py
            .detach(move || file.hypo_test_inverter_result_at(&p))
            .map_err(map_err)?;
        convert::hypo_test_inverter_result_to_dict(py, htir)
    }

    fn efficiency<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let eff = py.detach(move || file.efficiency_at(&p)).map_err(map_err)?;
        convert::efficiency_to_dict(py, &eff)
    }

    fn histogram<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let h = py.detach(move || file.any_histogram_at(&p)).map_err(map_err)?;
        convert::any_histogram_to_dict(py, &h)
    }

    fn profile<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let key = py.detach(move || file.key_at(&p)).map_err(map_err)?;
        match classify(&key.class_name) {
            ObjectKind::Profile { dimension: 1 } => {
                let file = Arc::clone(&self.inner);
                let prof = py.detach(move || file.profile(&key)).map_err(map_err)?;
                convert::profile1d_to_dict(py, prof)
            }
            ObjectKind::Profile { dimension: 2 } => {
                let file = Arc::clone(&self.inner);
                let prof = py.detach(move || file.profile2d(&key)).map_err(map_err)?;
                convert::profile2d_to_dict(py, prof)
            }
            ObjectKind::Profile { dimension: 3 } => {
                let file = Arc::clone(&self.inner);
                let prof = py.detach(move || file.profile3d(&key)).map_err(map_err)?;
                convert::profile3d_to_dict(py, prof)
            }
            _ => Err(PyValueError::new_err(format!(
                "{} is not a TProfile/TProfile2D/TProfile3D",
                key.class_name
            ))),
        }
    }

    fn graph<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let key = py.detach(move || file.key_at(&p)).map_err(map_err)?;
        match classify(&key.class_name) {
            ObjectKind::Graph => {
                let file = Arc::clone(&self.inner);
                let g = py.detach(move || file.graph(&key)).map_err(map_err)?;
                convert::graph_to_dict(py, g)
            }
            ObjectKind::Graph2D => {
                let file = Arc::clone(&self.inner);
                let g = py.detach(move || file.graph2d(&key)).map_err(map_err)?;
                convert::graph2d_to_dict(py, g)
            }
            _ => Err(PyValueError::new_err(format!(
                "{} is not a TGraph or TGraph2D",
                key.class_name
            ))),
        }
    }

    fn parameter<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let param = py.detach(move || file.parameter_at(&p)).map_err(map_err)?;
        convert::parameter_to_dict(py, param)
    }

    fn obj_string(&self, py: Python<'_>, path: &str) -> PyResult<String> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let s = py.detach(move || file.obj_string_at(&p)).map_err(map_err)?;
        Ok(s.value)
    }

    fn named(&self, py: Python<'_>, path: &str) -> PyResult<(String, String)> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let n = py.detach(move || file.named_at(&p)).map_err(map_err)?;
        Ok((n.name, n.title))
    }

    fn vector<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let v = py.detach(move || file.vector_at(&p)).map_err(map_err)?;
        convert::vector_to_dict(py, v)
    }

    fn matrix<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let m = py.detach(move || file.matrix_at(&p)).map_err(map_err)?;
        convert::matrix_to_dict(py, m)
    }

    fn sparse_histogram<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let h = py.detach(move || file.sparse_histogram_at(&p)).map_err(map_err)?;
        convert::sparse_to_dict(py, h)
    }

    fn nd_histogram<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let h = py.detach(move || file.nd_histogram_at(&p)).map_err(map_err)?;
        convert::nd_to_dict(py, h)
    }

    fn collection<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let c = py.detach(move || file.collection_at(&p)).map_err(map_err)?;
        convert::collection_to_list(py, &c)
    }

    fn map<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let m = py.detach(move || file.map_at(&p)).map_err(map_err)?;
        convert::map_to_list(py, &m)
    }

    fn streamed<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.inner);
        let p = path.to_string();
        let obj = py.detach(move || file.read_streamed_at(&p)).map_err(map_err)?;
        convert::streamed_to_py(py, &obj)
    }
}

#[pyclass(name = "_Tree")]
pub struct PyTree {
    file: Arc<RootFile<PySource>>,
    tree: Arc<Tree>,
}

#[pymethods]
impl PyTree {
    #[getter]
    fn name(&self) -> &str {
        &self.tree.name
    }

    #[getter]
    fn title(&self) -> &str {
        &self.tree.title
    }

    #[getter]
    fn entries(&self) -> i64 {
        self.tree.entries
    }

    fn branches<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let mut flat = Vec::new();
        collect_branch_paths("", &self.tree.branches, &mut flat);
        let mut out = Vec::with_capacity(flat.len());
        for (_, m) in flat {
            let d = PyDict::new(py);
            d.set_item("name", m.name)?;
            d.set_item("path", m.path)?;
            d.set_item("class_name", m.class_name)?;
            d.set_item("leaf_type", m.leaf_type)?;
            d.set_item("entries", m.entries)?;
            d.set_item("is_string", m.is_string)?;
            d.set_item("is_string_vector", m.is_string_vector)?;
            d.set_item("is_nested", m.is_nested)?;
            d.set_item("is_object", m.is_object)?;
            d.set_item("has_subbranches", m.has_subbranches)?;
            out.push(d.into_any().unbind());
        }
        Ok(PyList::new(py, out)?.into_any().unbind())
    }

    #[pyo3(signature = (branch, start=0, stop=None))]
    fn read_branch<'py>(&self, py: Python<'py>, branch: &str, start: i64, stop: Option<i64>) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.file);
        let tree = Arc::clone(&self.tree);
        let bname = branch.to_string();
        let last = stop.unwrap_or(tree.entries);
        let res = py
            .detach(move || {
                let b = tree
                    .branch(&bname)
                    .ok_or_else(|| Error::BranchNotFound(bname.clone()))?;
                read_branch_any(&file, b, start, last)
            })
            .map_err(map_err)?;
        branch_result_to_py(py, res)
    }

    #[pyo3(signature = (branches, start=0, stop=None))]
    fn read_branches<'py>(
        &self,
        py: Python<'py>,
        branches: Vec<String>,
        start: i64,
        stop: Option<i64>,
    ) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.file);
        let tree = Arc::clone(&self.tree);
        let last = stop.unwrap_or(tree.entries);
        let results: Vec<(String, BranchReadResult)> = py
            .detach(move || {
                let mut resolved: Vec<&Branch> = Vec::with_capacity(branches.len());
                for bname in &branches {
                    let b = tree
                        .branch(bname)
                        .ok_or_else(|| Error::BranchNotFound(bname.clone()))?;
                    resolved.push(b);
                }

                // Coalesce all numeric branches into one single-pass I/O + parallel decompression call.
                let mut numeric_indices = Vec::new();
                let mut numeric_refs = Vec::new();
                for (i, &b) in resolved.iter().enumerate() {
                    if is_numeric_branch(b) {
                        numeric_indices.push(i);
                        numeric_refs.push(b);
                    }
                }

                let mut slots: Vec<Option<BranchReadResult>> = (0..branches.len()).map(|_| None).collect();
                if !numeric_refs.is_empty() {
                    let numeric_vals = file.read_branches(&numeric_refs, start, last)?;
                    for (idx, val) in numeric_indices.into_iter().zip(numeric_vals) {
                        slots[idx] = Some(BranchReadResult::Numeric(val));
                    }
                }
                for (i, &b) in resolved.iter().enumerate() {
                    if slots[i].is_none() {
                        slots[i] = Some(read_branch_any(&file, b, start, last)?);
                    }
                }

                let out = branches
                    .into_iter()
                    .zip(slots)
                    .map(|(name, slot)| (name, slot.expect("every requested branch filled")))
                    .collect();
                Ok::<_, Error>(out)
            })
            .map_err(map_err)?;
        let d = PyDict::new(py);
        for (name, res) in results {
            d.set_item(name, branch_result_to_py(py, res)?)?;
        }
        Ok(d.into_any().unbind())
    }
}

#[pyclass(name = "_RNTuple")]
pub struct PyRNTuple {
    file: Arc<RootFile<PySource>>,
    ntuple: Arc<RNTuple>,
}

#[pymethods]
impl PyRNTuple {
    #[getter]
    fn name(&self) -> &str {
        &self.ntuple.name
    }

    #[getter]
    fn description(&self) -> &str {
        &self.ntuple.description
    }

    #[getter]
    fn entries(&self) -> u64 {
        self.ntuple.entries
    }

    #[getter]
    fn clusters(&self) -> usize {
        self.ntuple.clusters.len()
    }

    fn fields<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let items: Vec<Py<PyAny>> = self
            .ntuple
            .walk()
            .into_iter()
            .map(|(path, f)| {
                let d = PyDict::new(py);
                d.set_item("path", path)?;
                d.set_item("name", &f.name)?;
                d.set_item("type_name", &f.type_name)?;
                d.set_item("structure", format!("{:?}", f.structure))?;
                d.set_item("columns", f.columns.len())?;
                Ok(d.into_any().unbind())
            })
            .collect::<PyResult<_>>()?;
        Ok(PyList::new(py, items)?.into_any().unbind())
    }

    fn top_fields(&self) -> Vec<String> {
        self.ntuple.top_fields().into_iter().map(|f| f.name.clone()).collect()
    }

    #[pyo3(signature = (field, start=0, stop=None))]
    fn read_field<'py>(&self, py: Python<'py>, field: &str, start: u64, stop: Option<u64>) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.file);
        let nt = Arc::clone(&self.ntuple);
        let fname = field.to_string();
        let last = stop.unwrap_or(nt.entries);
        let data = py
            .detach(move || file.read_field(&nt, &fname, start, last))
            .map_err(map_err)?;
        convert::field_data_to_py(py, data)
    }

    #[pyo3(signature = (fields, start=0, stop=None))]
    fn read_fields<'py>(
        &self,
        py: Python<'py>,
        fields: Vec<String>,
        start: u64,
        stop: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        let file = Arc::clone(&self.file);
        let nt = Arc::clone(&self.ntuple);
        let last = stop.unwrap_or(nt.entries);
        let results = py
            .detach(move || {
                let refs: Vec<&str> = fields.iter().map(String::as_str).collect();
                let datas = file.read_fields(&nt, &refs, start, last)?;
                Ok::<_, Error>(fields.into_iter().zip(datas).collect::<Vec<_>>())
            })
            .map_err(map_err)?;
        let d = PyDict::new(py);
        for (name, data) in results {
            d.set_item(name, convert::field_data_to_py(py, data)?)?;
        }
        Ok(d.into_any().unbind())
    }
}

#[pyclass(name = "_TreeChain")]
pub struct PyTreeChain {
    inner: Arc<TreeChain<AnySource>>,
}

#[pymethods]
impl PyTreeChain {
    #[new]
    #[pyo3(signature = (paths, tree_path, threads=0, storage_options=None))]
    fn open(
        py: Python<'_>,
        paths: Vec<String>,
        tree_path: String,
        threads: usize,
        storage_options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let opts = parse_remote_options(storage_options)?;
        let chain = py
            .detach(move || TreeChain::open_any(&paths, tree_path, &opts))
            .map_err(map_err)?;
        chain.set_decompression_threads(threads);
        Ok(PyTreeChain { inner: Arc::new(chain) })
    }

    #[getter]
    fn entries(&self) -> i64 {
        self.inner.entries()
    }

    #[getter]
    fn file_entries(&self) -> Vec<i64> {
        self.inner.file_entries().to_vec()
    }

    #[getter]
    fn decompression_threads(&self) -> usize {
        self.inner.decompression_threads()
    }

    #[setter]
    fn set_decompression_threads(&self, threads: usize) {
        self.inner.set_decompression_threads(threads);
    }

    fn stats(&self) -> (u64, u64, u64) {
        let s = self.inner.stats();
        (s.requests, s.ranges.len() as u64, s.bytes)
    }

    #[pyo3(signature = (branch, start=0, stop=None))]
    fn read_branch<'py>(&self, py: Python<'py>, branch: &str, start: i64, stop: Option<i64>) -> PyResult<Py<PyAny>> {
        let chain = Arc::clone(&self.inner);
        let bname = branch.to_string();
        let last = stop.unwrap_or(chain.entries());
        let res = py
            .detach(move || {
                if chain.files().is_empty() {
                    return Err(Error::BranchNotFound(bname));
                }
                let tree = chain.tree(0)?;
                let b = tree
                    .branch(&bname)
                    .ok_or_else(|| Error::BranchNotFound(bname.clone()))?;
                if is_string(b) {
                    Ok(BranchReadResult::Strings(chain.read_strings(&bname, start, last)?))
                } else if is_string_vector(b) {
                    Ok(BranchReadResult::StringVectors(
                        chain.read_string_vectors(&bname, start, last)?,
                    ))
                } else if nested_vector_info(b).is_some() {
                    Ok(BranchReadResult::Nested(chain.read_nested_range(&bname, start, last)?))
                } else if is_object_branch(b) || is_object_vector_branch(b) {
                    Ok(BranchReadResult::Objects(chain.read_object_range(&bname, start, last)?))
                } else {
                    Ok(BranchReadResult::Numeric(chain.read_range(&bname, start, last)?))
                }
            })
            .map_err(map_err)?;
        branch_result_to_py(py, res)
    }

    #[pyo3(signature = (branches, start=0, stop=None))]
    fn read_branches<'py>(
        &self,
        py: Python<'py>,
        branches: Vec<String>,
        start: i64,
        stop: Option<i64>,
    ) -> PyResult<Py<PyAny>> {
        let chain = Arc::clone(&self.inner);
        let last = stop.unwrap_or(chain.entries());
        let results = py
            .detach(move || {
                if branches.is_empty() {
                    let _ = chain.read_branches(&[], start, last)?;
                    return Ok::<_, Error>(Vec::new());
                }
                if chain.files().is_empty() {
                    return Err(Error::BranchNotFound(branches[0].clone()));
                }
                let tree = chain.tree(0)?;
                let mut resolved = Vec::with_capacity(branches.len());
                for name in &branches {
                    let b = tree
                        .branch(name)
                        .ok_or_else(|| Error::BranchNotFound(name.clone()))?;
                    resolved.push(b);
                }

                let mut numeric_indices = Vec::new();
                let mut numeric_names = Vec::new();
                for (i, &b) in resolved.iter().enumerate() {
                    if is_numeric_branch(b) {
                        numeric_indices.push(i);
                        numeric_names.push(branches[i].as_str());
                    }
                }

                let mut slots: Vec<Option<BranchReadResult>> = (0..branches.len()).map(|_| None).collect();
                if !numeric_names.is_empty() {
                    let numeric_vals = chain.read_branches(&numeric_names, start, last)?;
                    for (idx, val) in numeric_indices.into_iter().zip(numeric_vals) {
                        slots[idx] = Some(BranchReadResult::Numeric(val));
                    }
                }
                for (i, &b) in resolved.iter().enumerate() {
                    if slots[i].is_none() {
                        let name = &branches[i];
                        let val = if is_string(b) {
                            BranchReadResult::Strings(chain.read_strings(name, start, last)?)
                        } else if is_string_vector(b) {
                            BranchReadResult::StringVectors(chain.read_string_vectors(name, start, last)?)
                        } else if nested_vector_info(b).is_some() {
                            BranchReadResult::Nested(chain.read_nested_range(name, start, last)?)
                        } else if is_object_branch(b) || is_object_vector_branch(b) {
                            BranchReadResult::Objects(chain.read_object_range(name, start, last)?)
                        } else {
                            BranchReadResult::Numeric(chain.read_range(name, start, last)?)
                        };
                        slots[i] = Some(val);
                    }
                }

                let out = branches
                    .into_iter()
                    .zip(slots)
                    .map(|(name, slot)| (name, slot.expect("every requested branch filled")))
                    .collect();
                Ok::<_, Error>(out)
            })
            .map_err(map_err)?;
        let d = PyDict::new(py);
        for (name, res) in results {
            d.set_item(name, branch_result_to_py(py, res)?)?;
        }
        Ok(d.into_any().unbind())
    }
}

#[pyclass(name = "_RNTupleChain")]
pub struct PyRNTupleChain {
    inner: Arc<RNTupleChain<AnySource>>,
}

#[pymethods]
impl PyRNTupleChain {
    #[new]
    #[pyo3(signature = (paths, ntuple_path, threads=0, storage_options=None))]
    fn open(
        py: Python<'_>,
        paths: Vec<String>,
        ntuple_path: String,
        threads: usize,
        storage_options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let opts = parse_remote_options(storage_options)?;
        let chain = py
            .detach(move || RNTupleChain::open_any(&paths, ntuple_path, &opts))
            .map_err(map_err)?;
        chain.set_decompression_threads(threads);
        Ok(PyRNTupleChain { inner: Arc::new(chain) })
    }

    #[getter]
    fn entries(&self) -> u64 {
        self.inner.entries()
    }

    #[getter]
    fn file_entries(&self) -> Vec<u64> {
        self.inner.file_entries().to_vec()
    }

    #[getter]
    fn decompression_threads(&self) -> usize {
        self.inner.decompression_threads()
    }

    #[setter]
    fn set_decompression_threads(&self, threads: usize) {
        self.inner.set_decompression_threads(threads);
    }

    fn stats(&self) -> (u64, u64, u64) {
        let s = self.inner.stats();
        (s.requests, s.ranges.len() as u64, s.bytes)
    }

    #[pyo3(signature = (field, start=0, stop=None))]
    fn read_field<'py>(&self, py: Python<'py>, field: &str, start: u64, stop: Option<u64>) -> PyResult<Py<PyAny>> {
        let chain = Arc::clone(&self.inner);
        let fname = field.to_string();
        let last = stop.unwrap_or(chain.entries());
        let data = py
            .detach(move || chain.read_field(&fname, start, last))
            .map_err(map_err)?;
        convert::field_data_to_py(py, data)
    }

    #[pyo3(signature = (fields, start=0, stop=None))]
    fn read_fields<'py>(
        &self,
        py: Python<'py>,
        fields: Vec<String>,
        start: u64,
        stop: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        let chain = Arc::clone(&self.inner);
        let last = stop.unwrap_or(chain.entries());
        let results = py
            .detach(move || {
                let refs: Vec<&str> = fields.iter().map(String::as_str).collect();
                let datas = chain.read_fields(&refs, start, last)?;
                Ok::<_, Error>(fields.into_iter().zip(datas).collect::<Vec<_>>())
            })
            .map_err(map_err)?;
        let d = PyDict::new(py);
        for (name, data) in results {
            d.set_item(name, convert::field_data_to_py(py, data)?)?;
        }
        Ok(d.into_any().unbind())
    }
}

#[pyfunction]
#[pyo3(signature = (proxy=None))]
fn proxy_status<'py>(py: Python<'py>, proxy: Option<&str>) -> PyResult<Py<PyAny>> {
    let st = remote::inspect_proxy(proxy);
    let d = PyDict::new(py);
    d.set_item("state", st.state)?;
    d.set_item("usable", st.usable())?;
    d.set_item("path", st.path)?;
    d.set_item("rule", st.rule)?;
    d.set_item("tried", st.tried)?;
    d.set_item("identity", st.identity)?;
    d.set_item("expires", st.expires)?;
    d.set_item("seconds_left", st.seconds_left)?;
    d.set_item("organisation", st.organisation)?;
    d.set_item("attributes_expire", st.attributes_expire)?;
    d.set_item("attributes_left", st.attributes_left)?;
    d.set_item("warning", st.warning)?;
    d.set_item("message", st.message)?;
    d.set_item("renew", st.renew)?;
    Ok(d.into_any().unbind())
}

#[pyfunction]
#[pyo3(signature = (url, door=None))]
fn resolve_url<'py>(py: Python<'py>, url: &str, door: Option<&str>) -> PyResult<Py<PyAny>> {
    let res = remote::resolve_url(url, door).map_err(map_err)?;
    let scheme = match res.scheme {
        RemoteScheme::Root => "root",
        RemoteScheme::Davs => "davs",
        RemoteScheme::Https => "https",
        RemoteScheme::Http => "http",
    };
    let d = PyDict::new(py);
    d.set_item("original", res.original)?;
    d.set_item("url", res.url)?;
    d.set_item("scheme", scheme)?;
    d.set_item("host", res.host)?;
    d.set_item("port", res.port)?;
    d.set_item("site", res.site)?;
    d.set_item("is_wlcg_door", res.is_wlcg_door)?;
    Ok(d.into_any().unbind())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = PyKeyError::new_err(""); // ensure PyKeyError import stays clean
    m.add_class::<PyRootFile>()?;
    m.add_class::<PyTree>()?;
    m.add_class::<PyRNTuple>()?;
    m.add_class::<PyTreeChain>()?;
    m.add_class::<PyRNTupleChain>()?;
    m.add_function(wrap_pyfunction!(proxy_status, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_url, m)?)?;
    Ok(())
}
