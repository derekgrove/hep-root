//! PyO3 bindings for reading ROOT files, trees, RNTuples, RooFit/RooStats objects, histograms,
//! profiles, efficiencies, graphs, analysis objects, streamed objects, and multi-file chains.
//!
//! Every file I/O, decompression, and parsing operation releases the Python GIL via `py.detach`.

use std::sync::mpsc;
use std::sync::{Arc, Mutex, RwLock};
use std::thread;

use hep_root::chain::{LazyTreeChain, RNTupleChain, TreeChain};
use hep_root::columns::nested_vector_info;
use hep_root::file::{latest_cycles, Key};
use hep_root::histogram::AnyHistogram;
use hep_root::members::StreamedObject;
use hep_root::objects::{classify, ObjectKind};
use hep_root::remote::{self, RemoteClient, RemoteScheme};
use hep_root::rntuple::RNTuple;
use hep_root::strings::{is_string, is_string_vector};
use hep_root::tree::{Branch, Tree};
use hep_root::tree_objects::{is_object_branch, is_object_vector_branch};
use hep_root::{AnySource, ByteSource, Error, LocalFile, RemoteFile, RootFile};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use crate::convert::{self, DecodedFieldData, DecodedNested, DecodedValues};
use crate::source::{
    extract_bytes_like, parse_remote_options, NamedMemorySource, PyFileLikeSource, PySource,
};
use crate::{map_err, map_err_with_path};

type SharedRootFile = Arc<RwLock<Option<Arc<RootFile<PySource>>>>>;
type SharedTreeChain = Arc<RwLock<Option<Arc<TreeChain<AnySource>>>>>;
type SharedRNTupleChain = Arc<RwLock<Option<Arc<RNTupleChain<AnySource>>>>>;
type SharedLazyTreeChain = Arc<RwLock<Option<Arc<LazyTreeChain<AnySource>>>>>;

fn borrow_file(slot: &SharedRootFile) -> PyResult<Arc<RootFile<PySource>>> {
    let guard = slot.read().unwrap_or_else(|e| e.into_inner());
    guard
        .as_ref()
        .map(Arc::clone)
        .ok_or_else(|| PyValueError::new_err("I/O operation on closed ROOT file"))
}

fn borrow_tree_chain(slot: &SharedTreeChain) -> PyResult<Arc<TreeChain<AnySource>>> {
    let guard = slot.read().unwrap_or_else(|e| e.into_inner());
    guard
        .as_ref()
        .map(Arc::clone)
        .ok_or_else(|| PyValueError::new_err("I/O operation on closed TreeChain"))
}

fn borrow_rntuple_chain(slot: &SharedRNTupleChain) -> PyResult<Arc<RNTupleChain<AnySource>>> {
    let guard = slot.read().unwrap_or_else(|e| e.into_inner());
    guard
        .as_ref()
        .map(Arc::clone)
        .ok_or_else(|| PyValueError::new_err("I/O operation on closed RNTupleChain"))
}

fn borrow_lazy_chain(slot: &SharedLazyTreeChain) -> PyResult<Arc<LazyTreeChain<AnySource>>> {
    let guard = slot.read().unwrap_or_else(|e| e.into_inner());
    guard
        .as_ref()
        .map(Arc::clone)
        .ok_or_else(|| PyValueError::new_err("I/O operation on closed LazyTreeChain"))
}

fn is_remote_location(loc: &str) -> bool {
    let lower = loc.to_ascii_lowercase();
    lower.starts_with("root://")
        || lower.starts_with("davs://")
        || lower.starts_with("https://")
        || lower.starts_with("http://")
}

enum BranchReadResult {
    Numeric(DecodedValues),
    Nested(DecodedNested),
    Strings(Vec<String>),
    CompactStrings {
        offsets: Vec<i64>,
        bytes: Vec<u8>,
    },
    StringVectors(Vec<Vec<String>>),
    CompactStringVectors {
        list_offsets: Vec<i64>,
        str_offsets: Vec<i64>,
        bytes: Vec<u8>,
    },
    Objects(Vec<StreamedObject>),
}

fn pack_strings_compact(strings: Vec<String>) -> hep_root::Result<BranchReadResult> {
    let total_bytes: usize = strings.iter().map(String::len).sum();
    let mut offsets = Vec::with_capacity(strings.len() + 1);
    let mut bytes = Vec::with_capacity(total_bytes);
    offsets.push(0i64);
    for s in strings {
        bytes.extend_from_slice(s.as_bytes());
        let off = i64::try_from(bytes.len())
            .map_err(|_| Error::format(0, "string byte offset overflow"))?;
        offsets.push(off);
    }
    Ok(BranchReadResult::CompactStrings { offsets, bytes })
}

fn pack_string_vectors_compact(vecs: Vec<Vec<String>>) -> hep_root::Result<BranchReadResult> {
    let total_strs: usize = vecs.iter().map(Vec::len).sum();
    let total_bytes: usize = vecs.iter().flat_map(|v| v.iter()).map(String::len).sum();
    let mut list_offsets = Vec::with_capacity(vecs.len() + 1);
    let mut str_offsets = Vec::with_capacity(total_strs + 1);
    let mut bytes = Vec::with_capacity(total_bytes);
    list_offsets.push(0i64);
    str_offsets.push(0i64);
    let mut str_count: i64 = 0;
    for row in vecs {
        for s in row {
            bytes.extend_from_slice(s.as_bytes());
            let off = i64::try_from(bytes.len())
                .map_err(|_| Error::format(0, "string byte offset overflow"))?;
            str_offsets.push(off);
            str_count = str_count
                .checked_add(1)
                .ok_or_else(|| Error::format(0, "string list offset overflow"))?;
        }
        list_offsets.push(str_count);
    }
    Ok(BranchReadResult::CompactStringVectors {
        list_offsets,
        str_offsets,
        bytes,
    })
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
    compact_strings: bool,
) -> hep_root::Result<BranchReadResult> {
    if is_string(branch) {
        let s = file.read_strings(branch, first, last)?;
        if compact_strings {
            pack_strings_compact(s)
        } else {
            Ok(BranchReadResult::Strings(s))
        }
    } else if is_string_vector(branch) {
        let sv = file.read_string_vectors(branch, first, last)?;
        if compact_strings {
            pack_string_vectors_compact(sv)
        } else {
            Ok(BranchReadResult::StringVectors(sv))
        }
    } else if nested_vector_info(branch).is_some() {
        let nested = file.read_nested_range(branch, first, last)?;
        Ok(BranchReadResult::Nested(DecodedNested::from_nested(
            nested,
        )?))
    } else if is_object_branch(branch) || is_object_vector_branch(branch) {
        Ok(BranchReadResult::Objects(
            file.read_object_range(branch, first, last)?,
        ))
    } else {
        let values = file.read_range(branch, first, last)?;
        Ok(BranchReadResult::Numeric(DecodedValues::from_values(
            values,
        )?))
    }
}

fn branch_result_to_py<'py>(py: Python<'py>, res: BranchReadResult) -> PyResult<Py<PyAny>> {
    match res {
        BranchReadResult::Numeric(v) => convert::decoded_values_to_py(py, v),
        BranchReadResult::Nested(n) => convert::decoded_nested_to_py(py, n),
        BranchReadResult::Strings(s) => Ok(PyTuple::new(
            py,
            &[
                "strings".into_pyobject(py)?.into_any().unbind(),
                s.into_pyobject(py)?.into_any().unbind(),
            ],
        )?
        .into_any()
        .unbind()),
        BranchReadResult::CompactStrings { offsets, bytes } => {
            let off_arr = offsets.into_pyarray(py).into_any().unbind();
            let raw = PyBytes::new(py, &bytes).into_any().unbind();
            let inner = PyTuple::new(py, &[off_arr, raw])?.into_any().unbind();
            Ok(PyTuple::new(
                py,
                &["strings_utf8".into_pyobject(py)?.into_any().unbind(), inner],
            )?
            .into_any()
            .unbind())
        }
        BranchReadResult::StringVectors(sv) => Ok(PyTuple::new(
            py,
            &[
                "string_vectors".into_pyobject(py)?.into_any().unbind(),
                sv.into_pyobject(py)?.into_any().unbind(),
            ],
        )?
        .into_any()
        .unbind()),
        BranchReadResult::CompactStringVectors {
            list_offsets,
            str_offsets,
            bytes,
        } => {
            let list_arr = list_offsets.into_pyarray(py).into_any().unbind();
            let str_arr = str_offsets.into_pyarray(py).into_any().unbind();
            let raw = PyBytes::new(py, &bytes).into_any().unbind();
            let inner = PyTuple::new(py, &[list_arr, str_arr, raw])?
                .into_any()
                .unbind();
            Ok(PyTuple::new(
                py,
                &[
                    "string_vectors_utf8".into_pyobject(py)?.into_any().unbind(),
                    inner,
                ],
            )?
            .into_any()
            .unbind())
        }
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
        let leaf_type = b
            .leaves
            .first()
            .map(|l| l.class.clone())
            .unwrap_or_default();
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
    inner: SharedRootFile,
}

#[pymethods]
impl PyRootFile {
    #[new]
    #[pyo3(signature = (path, threads=0))]
    fn open(py: Python<'_>, path: String, threads: usize) -> PyResult<Self> {
        let p = path.clone();
        let rf = py
            .detach(move || {
                LocalFile::open(&p)
                    .map(PySource::Local)
                    .and_then(RootFile::open)
            })
            .map_err(|e| map_err_with_path(e, Some(&path)))?;
        rf.set_decompression_threads(threads);
        Ok(PyRootFile {
            path,
            inner: Arc::new(RwLock::new(Some(Arc::new(rf)))),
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
            inner: Arc::new(RwLock::new(Some(Arc::new(rf)))),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (data, threads=0, name="memory"))]
    fn from_bytes(
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        threads: usize,
        name: &str,
    ) -> PyResult<Self> {
        let bytes = extract_bytes_like(data)?;
        let path = name.to_string();
        let desc = path.clone();
        let rf = py
            .detach(move || RootFile::open(PySource::Memory(NamedMemorySource::new(bytes, desc))))
            .map_err(map_err)?;
        rf.set_decompression_threads(threads);
        Ok(PyRootFile {
            path,
            inner: Arc::new(RwLock::new(Some(Arc::new(rf)))),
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
            inner: Arc::new(RwLock::new(Some(Arc::new(rf)))),
        })
    }

    fn close(&self, py: Python<'_>) {
        let dropped = {
            let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        if let Some(rf) = dropped {
            py.detach(move || drop(rf));
        }
    }

    #[getter]
    fn closed(&self) -> bool {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        guard.is_none()
    }

    #[getter]
    fn path(&self) -> &str {
        &self.path
    }

    #[getter]
    fn version(&self) -> PyResult<u32> {
        let file = borrow_file(&self.inner)?;
        Ok(file.header().version)
    }

    #[getter]
    fn decompression_threads(&self) -> PyResult<usize> {
        let file = borrow_file(&self.inner)?;
        Ok(file.decompression_threads())
    }

    #[setter]
    fn set_decompression_threads(&self, threads: usize) -> PyResult<()> {
        let file = borrow_file(&self.inner)?;
        file.set_decompression_threads(threads);
        Ok(())
    }

    fn trace_ranges(&self, enabled: bool) -> PyResult<()> {
        let file = borrow_file(&self.inner)?;
        file.trace_ranges(enabled);
        Ok(())
    }

    fn traced_ranges(&self) -> PyResult<Vec<(u64, u64)>> {
        let file = borrow_file(&self.inner)?;
        Ok(file
            .stats()
            .ranges
            .into_iter()
            .map(|r| (r.offset, r.length))
            .collect())
    }

    fn stats(&self) -> PyResult<(u64, u64, u64)> {
        let file = borrow_file(&self.inner)?;
        let s = file.stats();
        Ok((s.requests, s.range_count, s.bytes))
    }

    #[pyo3(signature = (directory="", latest=true))]
    fn keys<'py>(&self, py: Python<'py>, directory: &str, latest: bool) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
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

    fn key_at<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let key = py.detach(move || file.key_at(&p)).map_err(map_err)?;
        key_to_dict(py, &key)
    }

    fn list_trees<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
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
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let t = py.detach(move || file.tree_at(&p)).map_err(map_err)?;
        Ok(PyTree {
            file: Arc::clone(&self.inner),
            tree: Arc::new(t),
        })
    }

    fn rntuple(&self, py: Python<'_>, path: &str) -> PyResult<PyRNTuple> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let nt = py.detach(move || file.rntuple_at(&p)).map_err(map_err)?;
        Ok(PyRNTuple {
            file: Arc::clone(&self.inner),
            ntuple: Arc::new(nt),
        })
    }

    fn fit_result<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let fit = py.detach(move || file.fit_result_at(&p)).map_err(map_err)?;
        convert::fit_result_to_dict(py, fit)
    }

    fn variables<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let vars = py.detach(move || file.variables_at(&p)).map_err(map_err)?;
        let list: Vec<Py<PyAny>> = vars
            .iter()
            .map(|v| convert::variable_to_dict(py, v))
            .collect::<PyResult<_>>()?;
        Ok(PyList::new(py, list)?.into_any().unbind())
    }

    fn workspace<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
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
        let file_a = borrow_file(&self.inner)?;
        let file_b = borrow_file(&other.inner)?;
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
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let dh = py.detach(move || file.data_hist_at(&p)).map_err(map_err)?;
        convert::data_hist_to_dict(py, dh)
    }

    fn data_set<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let ds = py.detach(move || file.data_set_at(&p)).map_err(map_err)?;
        convert::data_set_to_dict(py, ds)
    }

    fn hist_pdf<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let hp = py.detach(move || file.hist_pdf_at(&p)).map_err(map_err)?;
        convert::hist_pdf_to_dict(py, hp)
    }

    fn formula_var<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let fv = py
            .detach(move || file.formula_var_at(&p))
            .map_err(map_err)?;
        convert::formula_var_to_dict(py, fv)
    }

    fn model_config<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let mc = py
            .detach(move || file.model_config_at(&p))
            .map_err(map_err)?;
        convert::model_config_to_dict(py, mc)
    }

    fn hypo_test_result<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let htr = py
            .detach(move || file.hypo_test_result_at(&p))
            .map_err(map_err)?;
        convert::hypo_test_result_to_dict(py, htr)
    }

    fn hypo_test_inverter_result<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let htir = py
            .detach(move || file.hypo_test_inverter_result_at(&p))
            .map_err(map_err)?;
        convert::hypo_test_inverter_result_to_dict(py, htir)
    }

    fn efficiency<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let eff = py.detach(move || file.efficiency_at(&p)).map_err(map_err)?;
        convert::efficiency_to_dict(py, &eff)
    }

    fn histogram<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let h = py
            .detach(move || file.any_histogram_at(&p))
            .map_err(map_err)?;
        convert::any_histogram_to_dict(py, &h)
    }

    fn profile<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let key = py.detach(move || file.key_at(&p)).map_err(map_err)?;
        match classify(&key.class_name) {
            ObjectKind::Profile { dimension: 1 } => {
                let file = borrow_file(&self.inner)?;
                let prof = py.detach(move || file.profile(&key)).map_err(map_err)?;
                convert::profile1d_to_dict(py, prof)
            }
            ObjectKind::Profile { dimension: 2 } => {
                let file = borrow_file(&self.inner)?;
                let prof = py.detach(move || file.profile2d(&key)).map_err(map_err)?;
                convert::profile2d_to_dict(py, prof)
            }
            ObjectKind::Profile { dimension: 3 } => {
                let file = borrow_file(&self.inner)?;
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
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let key = py.detach(move || file.key_at(&p)).map_err(map_err)?;
        match classify(&key.class_name) {
            ObjectKind::Graph => {
                let file = borrow_file(&self.inner)?;
                let g = py.detach(move || file.graph(&key)).map_err(map_err)?;
                convert::graph_to_dict(py, g)
            }
            ObjectKind::Graph2D => {
                let file = borrow_file(&self.inner)?;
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
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let param = py.detach(move || file.parameter_at(&p)).map_err(map_err)?;
        convert::parameter_to_dict(py, param)
    }

    fn obj_string(&self, py: Python<'_>, path: &str) -> PyResult<String> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let s = py.detach(move || file.obj_string_at(&p)).map_err(map_err)?;
        Ok(s.value)
    }

    fn named(&self, py: Python<'_>, path: &str) -> PyResult<(String, String)> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let n = py.detach(move || file.named_at(&p)).map_err(map_err)?;
        Ok((n.name, n.title))
    }

    fn vector<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let v = py.detach(move || file.vector_at(&p)).map_err(map_err)?;
        convert::vector_to_dict(py, v)
    }

    fn matrix<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let m = py.detach(move || file.matrix_at(&p)).map_err(map_err)?;
        convert::matrix_to_dict(py, m)
    }

    fn sparse_histogram<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let h = py
            .detach(move || file.sparse_histogram_at(&p))
            .map_err(map_err)?;
        convert::sparse_to_dict(py, h)
    }

    fn nd_histogram<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let h = py
            .detach(move || file.nd_histogram_at(&p))
            .map_err(map_err)?;
        convert::nd_to_dict(py, h)
    }

    fn collection<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let c = py.detach(move || file.collection_at(&p)).map_err(map_err)?;
        convert::collection_to_list(py, &c)
    }

    fn map<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let m = py.detach(move || file.map_at(&p)).map_err(map_err)?;
        convert::map_to_list(py, &m)
    }

    fn streamed<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.inner)?;
        let p = path.to_string();
        let obj = py
            .detach(move || file.read_streamed_at(&p))
            .map_err(map_err)?;
        convert::streamed_to_py(py, &obj)
    }
}

/// Demand-driven, GIL-detached batch iterator backed by `BranchBatches` or `LazyTreeChain::iter_branches`.
///
/// The producer thread waits on `req_rx` before pulling each batch so breaking out of iteration
/// early performs zero speculative I/O and dropping/closing releases all file handles immediately.
struct BatchIterState {
    req_tx: mpsc::SyncSender<()>,
    resp_rx: mpsc::Receiver<Option<hep_root::Result<Vec<(String, DecodedValues)>>>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl BatchIterState {
    fn shutdown(self) {
        let BatchIterState {
            req_tx,
            resp_rx,
            handle,
        } = self;
        drop(req_tx);
        drop(resp_rx);
        if let Some(h) = handle {
            let _ = h.join();
        }
    }
}

#[pyclass(name = "_BranchBatchIter")]
pub struct PyBranchBatchIter {
    state: Mutex<Option<BatchIterState>>,
    closed_check: Option<SharedRootFile>,
    lazy_closed_check: Option<SharedLazyTreeChain>,
}

impl PyBranchBatchIter {
    fn close_inner(&self, py: Python<'_>) {
        let taken = self.state.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(st) = taken {
            py.detach(move || st.shutdown());
        }
    }
}

#[pymethods]
impl PyBranchBatchIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn close(&self, py: Python<'_>) {
        self.close_inner(py);
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Py<PyAny>>> {
        if let Some(ref rf) = self.closed_check {
            let _ = borrow_file(rf)?;
        }
        if let Some(ref lc) = self.lazy_closed_check {
            let _ = borrow_lazy_chain(lc)?;
        }
        let taken = self.state.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(st) = taken else {
            return Ok(None);
        };
        let (st_opt, batch_opt) = py.detach(move || {
            if st.req_tx.send(()).is_err() {
                st.shutdown();
                return (None, None);
            }
            match st.resp_rx.recv() {
                Ok(Some(res)) => (Some(st), Some(res)),
                _ => {
                    st.shutdown();
                    (None, None)
                }
            }
        });
        if let Some(st_back) = st_opt {
            *self.state.lock().unwrap_or_else(|e| e.into_inner()) = Some(st_back);
        }
        let Some(batch_res) = batch_opt else {
            return Ok(None);
        };
        let cols = batch_res.map_err(map_err)?;
        let d = PyDict::new(py);
        for (name, decoded) in cols {
            d.set_item(name, convert::decoded_values_to_py(py, decoded)?)?;
        }
        Ok(Some(d.into_any().unbind()))
    }
}

#[pyclass(name = "_Tree")]
pub struct PyTree {
    file: SharedRootFile,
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

    #[pyo3(signature = (branch, start=0, stop=None, compact_strings=false))]
    fn read_branch<'py>(
        &self,
        py: Python<'py>,
        branch: &str,
        start: i64,
        stop: Option<i64>,
        compact_strings: bool,
    ) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.file)?;
        let tree = Arc::clone(&self.tree);
        let bname = branch.to_string();
        let last = stop.unwrap_or(tree.entries);
        let res = py
            .detach(move || {
                let b = tree
                    .branch(&bname)
                    .ok_or_else(|| Error::BranchNotFound(bname.clone()))?;
                read_branch_any(&file, b, start, last, compact_strings)
            })
            .map_err(map_err)?;
        branch_result_to_py(py, res)
    }

    #[pyo3(signature = (branches, start=0, stop=None, compact_strings=false))]
    fn read_branches<'py>(
        &self,
        py: Python<'py>,
        branches: Vec<String>,
        start: i64,
        stop: Option<i64>,
        compact_strings: bool,
    ) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.file)?;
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

                let mut slots: Vec<Option<BranchReadResult>> =
                    (0..branches.len()).map(|_| None).collect();
                if !numeric_refs.is_empty() {
                    let numeric_vals = file.read_branches(&numeric_refs, start, last)?;
                    for (idx, val) in numeric_indices.into_iter().zip(numeric_vals) {
                        slots[idx] =
                            Some(BranchReadResult::Numeric(DecodedValues::from_values(val)?));
                    }
                }
                for (i, &b) in resolved.iter().enumerate() {
                    if slots[i].is_none() {
                        slots[i] = Some(read_branch_any(&file, b, start, last, compact_strings)?);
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

    #[pyo3(signature = (branches, start=0, stop=None, step_size=100_000, fixed=true))]
    fn iter_numeric_batches(
        &self,
        branches: Vec<String>,
        start: i64,
        stop: Option<i64>,
        step_size: i64,
        fixed: bool,
    ) -> PyResult<PyBranchBatchIter> {
        let file = borrow_file(&self.file)?;
        let tree = Arc::clone(&self.tree);
        let last = stop.unwrap_or(tree.entries);
        // Validate branch existence upfront before spawning producer.
        for bname in &branches {
            let b = tree
                .branch(bname)
                .ok_or_else(|| map_err(Error::BranchNotFound(bname.clone())))?;
            if !is_numeric_branch(b) {
                return Err(PyValueError::new_err(format!(
                    "branch {bname:?} is not numeric"
                )));
            }
        }
        let step = step_size.max(1);
        let (req_tx, req_rx) = mpsc::sync_channel::<()>(0);
        let (resp_tx, resp_rx) = mpsc::sync_channel(0);
        let handle = thread::spawn(move || {
            let resolved: Vec<&Branch> = branches
                .iter()
                .filter_map(|name| tree.branch(name))
                .collect();
            let iter_res = if fixed && start == 0 && last == tree.entries {
                file.iter_branches_fixed(&tree, &resolved, step)
            } else {
                file.iter_branches_in_range(&tree, &resolved, start..last, step)
            };
            let mut batches = match iter_res {
                Ok(b) => b,
                Err(e) => {
                    if req_rx.recv().is_ok() {
                        let _ = resp_tx.send(Some(Err(e)));
                    }
                    return;
                }
            };
            while req_rx.recv().is_ok() {
                match batches.next() {
                    Some(Ok(cols)) => {
                        let decoded: hep_root::Result<Vec<(String, DecodedValues)>> = branches
                            .iter()
                            .cloned()
                            .zip(cols)
                            .map(|(n, v)| Ok((n, DecodedValues::from_values(v)?)))
                            .collect();
                        if resp_tx.send(Some(decoded)).is_err() {
                            break;
                        }
                    }
                    Some(Err(e)) => {
                        let _ = resp_tx.send(Some(Err(e)));
                        break;
                    }
                    None => {
                        let _ = resp_tx.send(None);
                        break;
                    }
                }
            }
        });
        Ok(PyBranchBatchIter {
            state: Mutex::new(Some(BatchIterState {
                req_tx,
                resp_rx,
                handle: Some(handle),
            })),
            closed_check: Some(Arc::clone(&self.file)),
            lazy_closed_check: None,
        })
    }
}

#[pyclass(name = "_RNTuple")]
pub struct PyRNTuple {
    file: SharedRootFile,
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
                d.set_item("id", f.id)?;
                d.set_item("parent", f.parent)?;
                d.set_item("children", &f.children)?;
                d.set_item("repetitions", f.repetitions)?;
                Ok(d.into_any().unbind())
            })
            .collect::<PyResult<_>>()?;
        Ok(PyList::new(py, items)?.into_any().unbind())
    }

    fn top_fields(&self) -> Vec<String> {
        self.ntuple
            .top_fields()
            .into_iter()
            .map(|f| f.name.clone())
            .collect()
    }

    #[pyo3(signature = (field, start=0, stop=None))]
    fn read_field<'py>(
        &self,
        py: Python<'py>,
        field: &str,
        start: u64,
        stop: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.file)?;
        let nt = Arc::clone(&self.ntuple);
        let fname = field.to_string();
        let last = stop.unwrap_or(nt.entries);
        let decoded = py
            .detach(move || {
                let data = file.read_field(&nt, &fname, start, last)?;
                DecodedFieldData::from_field_data(data)
            })
            .map_err(map_err)?;
        convert::decoded_field_data_to_py(py, decoded)
    }

    #[pyo3(signature = (fields, start=0, stop=None))]
    fn read_fields<'py>(
        &self,
        py: Python<'py>,
        fields: Vec<String>,
        start: u64,
        stop: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        let file = borrow_file(&self.file)?;
        let nt = Arc::clone(&self.ntuple);
        let last = stop.unwrap_or(nt.entries);
        let results = py
            .detach(move || {
                let refs: Vec<&str> = fields.iter().map(String::as_str).collect();
                let datas = file.read_fields(&nt, &refs, start, last)?;
                fields
                    .into_iter()
                    .zip(datas)
                    .map(|(n, d)| Ok((n, DecodedFieldData::from_field_data(d)?)))
                    .collect::<hep_root::Result<Vec<_>>>()
            })
            .map_err(map_err)?;
        let d = PyDict::new(py);
        for (name, data) in results {
            d.set_item(name, convert::decoded_field_data_to_py(py, data)?)?;
        }
        Ok(d.into_any().unbind())
    }
}

#[pyclass(name = "_TreeChain")]
pub struct PyTreeChain {
    inner: SharedTreeChain,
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
        Ok(PyTreeChain {
            inner: Arc::new(RwLock::new(Some(Arc::new(chain)))),
        })
    }

    fn close(&self, py: Python<'_>) {
        let dropped = {
            let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        if let Some(chain) = dropped {
            py.detach(move || drop(chain));
        }
    }

    #[getter]
    fn closed(&self) -> bool {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        guard.is_none()
    }

    #[getter]
    fn entries(&self) -> PyResult<i64> {
        Ok(borrow_tree_chain(&self.inner)?.entries())
    }

    #[getter]
    fn file_entries(&self) -> PyResult<Vec<i64>> {
        Ok(borrow_tree_chain(&self.inner)?.file_entries().to_vec())
    }

    #[getter]
    fn decompression_threads(&self) -> PyResult<usize> {
        Ok(borrow_tree_chain(&self.inner)?.decompression_threads())
    }

    #[setter]
    fn set_decompression_threads(&self, threads: usize) -> PyResult<()> {
        borrow_tree_chain(&self.inner)?.set_decompression_threads(threads);
        Ok(())
    }

    fn stats(&self) -> PyResult<(u64, u64, u64)> {
        let s = borrow_tree_chain(&self.inner)?.stats();
        Ok((s.requests, s.range_count, s.bytes))
    }

    #[pyo3(signature = (branch, start=0, stop=None, compact_strings=false))]
    fn read_branch<'py>(
        &self,
        py: Python<'py>,
        branch: &str,
        start: i64,
        stop: Option<i64>,
        compact_strings: bool,
    ) -> PyResult<Py<PyAny>> {
        let chain = borrow_tree_chain(&self.inner)?;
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
                    let s = chain.read_strings(&bname, start, last)?;
                    if compact_strings {
                        pack_strings_compact(s)
                    } else {
                        Ok(BranchReadResult::Strings(s))
                    }
                } else if is_string_vector(b) {
                    let sv = chain.read_string_vectors(&bname, start, last)?;
                    if compact_strings {
                        pack_string_vectors_compact(sv)
                    } else {
                        Ok(BranchReadResult::StringVectors(sv))
                    }
                } else if nested_vector_info(b).is_some() {
                    Ok(BranchReadResult::Nested(DecodedNested::from_nested(
                        chain.read_nested_range(&bname, start, last)?,
                    )?))
                } else if is_object_branch(b) || is_object_vector_branch(b) {
                    Ok(BranchReadResult::Objects(
                        chain.read_object_range(&bname, start, last)?,
                    ))
                } else {
                    Ok(BranchReadResult::Numeric(DecodedValues::from_values(
                        chain.read_range(&bname, start, last)?,
                    )?))
                }
            })
            .map_err(map_err)?;
        branch_result_to_py(py, res)
    }

    #[pyo3(signature = (branches, start=0, stop=None, compact_strings=false))]
    fn read_branches<'py>(
        &self,
        py: Python<'py>,
        branches: Vec<String>,
        start: i64,
        stop: Option<i64>,
        compact_strings: bool,
    ) -> PyResult<Py<PyAny>> {
        let chain = borrow_tree_chain(&self.inner)?;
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

                let mut slots: Vec<Option<BranchReadResult>> =
                    (0..branches.len()).map(|_| None).collect();
                if !numeric_names.is_empty() {
                    let numeric_vals = chain.read_branches(&numeric_names, start, last)?;
                    for (idx, val) in numeric_indices.into_iter().zip(numeric_vals) {
                        slots[idx] =
                            Some(BranchReadResult::Numeric(DecodedValues::from_values(val)?));
                    }
                }
                for (i, &b) in resolved.iter().enumerate() {
                    if slots[i].is_none() {
                        let name = &branches[i];
                        let val = if is_string(b) {
                            let s = chain.read_strings(name, start, last)?;
                            if compact_strings {
                                pack_strings_compact(s)?
                            } else {
                                BranchReadResult::Strings(s)
                            }
                        } else if is_string_vector(b) {
                            let sv = chain.read_string_vectors(name, start, last)?;
                            if compact_strings {
                                pack_string_vectors_compact(sv)?
                            } else {
                                BranchReadResult::StringVectors(sv)
                            }
                        } else if nested_vector_info(b).is_some() {
                            BranchReadResult::Nested(DecodedNested::from_nested(
                                chain.read_nested_range(name, start, last)?,
                            )?)
                        } else if is_object_branch(b) || is_object_vector_branch(b) {
                            BranchReadResult::Objects(chain.read_object_range(name, start, last)?)
                        } else {
                            BranchReadResult::Numeric(DecodedValues::from_values(
                                chain.read_range(name, start, last)?,
                            )?)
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

#[pyclass(name = "_LazyTreeChain")]
pub struct PyLazyTreeChain {
    inner: SharedLazyTreeChain,
}

#[pymethods]
impl PyLazyTreeChain {
    #[new]
    #[pyo3(signature = (paths, tree_path, max_open=16, threads=0, storage_options=None))]
    fn open(
        py: Python<'_>,
        paths: Vec<String>,
        tree_path: String,
        max_open: usize,
        threads: usize,
        storage_options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let opts = parse_remote_options(storage_options)?;
        let has_remote = paths.iter().any(|p| is_remote_location(p));
        let chain = py
            .detach(move || {
                let client = if has_remote {
                    Some(Arc::new(RemoteClient::new(opts)?))
                } else {
                    None
                };
                let openers: Vec<Box<dyn Fn() -> hep_root::Result<AnySource> + Send + Sync>> =
                    paths
                        .into_iter()
                        .map(|p| {
                            let client = client.clone();
                            Box::new(move || match &client {
                                Some(c) => AnySource::open_with(&p, c),
                                None => AnySource::open(&p),
                            })
                                as Box<dyn Fn() -> hep_root::Result<AnySource> + Send + Sync>
                        })
                        .collect();
                let chain = LazyTreeChain::from_openers(openers, tree_path, max_open);
                chain.set_decompression_threads(threads);
                Ok::<_, Error>(chain)
            })
            .map_err(map_err)?;
        Ok(PyLazyTreeChain {
            inner: Arc::new(RwLock::new(Some(Arc::new(chain)))),
        })
    }

    fn close(&self, py: Python<'_>) {
        let dropped = {
            let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        if let Some(chain) = dropped {
            py.detach(move || drop(chain));
        }
    }

    #[getter]
    fn closed(&self) -> bool {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        guard.is_none()
    }

    #[getter]
    fn max_open(&self) -> PyResult<usize> {
        Ok(borrow_lazy_chain(&self.inner)?.max_open())
    }

    #[getter]
    fn open_count(&self) -> PyResult<usize> {
        Ok(borrow_lazy_chain(&self.inner)?.open_count())
    }

    #[getter]
    fn decompression_threads(&self) -> PyResult<usize> {
        Ok(borrow_lazy_chain(&self.inner)?.decompression_threads())
    }

    #[setter]
    fn set_decompression_threads(&self, threads: usize) -> PyResult<()> {
        borrow_lazy_chain(&self.inner)?.set_decompression_threads(threads);
        Ok(())
    }

    fn entries(&self, py: Python<'_>) -> PyResult<i64> {
        let chain = borrow_lazy_chain(&self.inner)?;
        py.detach(move || chain.entries()).map_err(map_err)
    }

    fn stats(&self) -> PyResult<(u64, u64, u64)> {
        let s = borrow_lazy_chain(&self.inner)?.stats();
        Ok((s.requests, s.range_count, s.bytes))
    }

    #[pyo3(signature = (branches, start=0, stop=None))]
    fn read_branches<'py>(
        &self,
        py: Python<'py>,
        branches: Vec<String>,
        start: i64,
        stop: Option<i64>,
    ) -> PyResult<Py<PyAny>> {
        let chain = borrow_lazy_chain(&self.inner)?;
        let results = py
            .detach(move || {
                let last = match stop {
                    Some(s) => s,
                    None => chain.entries()?,
                };
                let refs: Vec<&str> = branches.iter().map(String::as_str).collect();
                let vals = chain.read_branches(&refs, start, last)?;
                branches
                    .into_iter()
                    .zip(vals)
                    .map(|(n, v)| Ok((n, DecodedValues::from_values(v)?)))
                    .collect::<hep_root::Result<Vec<_>>>()
            })
            .map_err(map_err)?;
        let d = PyDict::new(py);
        for (name, decoded) in results {
            d.set_item(name, convert::decoded_values_to_py(py, decoded)?)?;
        }
        Ok(d.into_any().unbind())
    }

    #[pyo3(signature = (branches, step_size=100_000))]
    fn iter_branches(&self, branches: Vec<String>, step_size: i64) -> PyResult<PyBranchBatchIter> {
        let chain = borrow_lazy_chain(&self.inner)?;
        let step = step_size.max(1);
        let (req_tx, req_rx) = mpsc::sync_channel::<()>(0);
        let (resp_tx, resp_rx) = mpsc::sync_channel(0);
        let handle = thread::spawn(move || {
            let refs: Vec<&str> = branches.iter().map(String::as_str).collect();
            let mut iter = chain.iter_branches(&refs, step);
            while req_rx.recv().is_ok() {
                match iter.next() {
                    Some(Ok(cols)) => {
                        let decoded: hep_root::Result<Vec<(String, DecodedValues)>> = branches
                            .iter()
                            .cloned()
                            .zip(cols)
                            .map(|(n, v)| Ok((n, DecodedValues::from_values(v)?)))
                            .collect();
                        if resp_tx.send(Some(decoded)).is_err() {
                            break;
                        }
                    }
                    Some(Err(e)) => {
                        let _ = resp_tx.send(Some(Err(e)));
                        break;
                    }
                    None => {
                        let _ = resp_tx.send(None);
                        break;
                    }
                }
            }
        });
        Ok(PyBranchBatchIter {
            state: Mutex::new(Some(BatchIterState {
                req_tx,
                resp_rx,
                handle: Some(handle),
            })),
            closed_check: None,
            lazy_closed_check: Some(Arc::clone(&self.inner)),
        })
    }
}

#[pyclass(name = "_RNTupleChain")]
pub struct PyRNTupleChain {
    inner: SharedRNTupleChain,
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
        Ok(PyRNTupleChain {
            inner: Arc::new(RwLock::new(Some(Arc::new(chain)))),
        })
    }

    fn close(&self, py: Python<'_>) {
        let dropped = {
            let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        if let Some(chain) = dropped {
            py.detach(move || drop(chain));
        }
    }

    #[getter]
    fn closed(&self) -> bool {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        guard.is_none()
    }

    #[getter]
    fn entries(&self) -> PyResult<u64> {
        Ok(borrow_rntuple_chain(&self.inner)?.entries())
    }

    #[getter]
    fn file_entries(&self) -> PyResult<Vec<u64>> {
        Ok(borrow_rntuple_chain(&self.inner)?.file_entries().to_vec())
    }

    #[getter]
    fn decompression_threads(&self) -> PyResult<usize> {
        Ok(borrow_rntuple_chain(&self.inner)?.decompression_threads())
    }

    #[setter]
    fn set_decompression_threads(&self, threads: usize) -> PyResult<()> {
        borrow_rntuple_chain(&self.inner)?.set_decompression_threads(threads);
        Ok(())
    }

    fn stats(&self) -> PyResult<(u64, u64, u64)> {
        let s = borrow_rntuple_chain(&self.inner)?.stats();
        Ok((s.requests, s.range_count, s.bytes))
    }

    #[pyo3(signature = (field, start=0, stop=None))]
    fn read_field<'py>(
        &self,
        py: Python<'py>,
        field: &str,
        start: u64,
        stop: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        let chain = borrow_rntuple_chain(&self.inner)?;
        let fname = field.to_string();
        let last = stop.unwrap_or(chain.entries());
        let decoded = py
            .detach(move || {
                let data = chain.read_field(&fname, start, last)?;
                DecodedFieldData::from_field_data(data)
            })
            .map_err(map_err)?;
        convert::decoded_field_data_to_py(py, decoded)
    }

    #[pyo3(signature = (fields, start=0, stop=None))]
    fn read_fields<'py>(
        &self,
        py: Python<'py>,
        fields: Vec<String>,
        start: u64,
        stop: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        let chain = borrow_rntuple_chain(&self.inner)?;
        let last = stop.unwrap_or(chain.entries());
        let results = py
            .detach(move || {
                let refs: Vec<&str> = fields.iter().map(String::as_str).collect();
                let datas = chain.read_fields(&refs, start, last)?;
                fields
                    .into_iter()
                    .zip(datas)
                    .map(|(n, d)| Ok((n, DecodedFieldData::from_field_data(d)?)))
                    .collect::<hep_root::Result<Vec<_>>>()
            })
            .map_err(map_err)?;
        let d = PyDict::new(py);
        for (name, data) in results {
            d.set_item(name, convert::decoded_field_data_to_py(py, data)?)?;
        }
        Ok(d.into_any().unbind())
    }
}

// ---------------------------------------------------------------------------
// Wave 3A Histogram analysis helpers (delegating directly to hep-root Rust methods)

#[pyfunction]
#[pyo3(signature = (hist, x, y=None, z=None))]
fn hist_find_bin<'py>(
    py: Python<'py>,
    hist: &Bound<'py, PyAny>,
    x: f64,
    y: Option<f64>,
    z: Option<f64>,
) -> PyResult<Py<PyAny>> {
    match convert::any_histogram_from_py(hist)? {
        AnyHistogram::One(h) => {
            if y.is_some() || z.is_some() {
                return Err(PyValueError::new_err("1D histogram find_bin takes only x"));
            }
            Ok(h.find_bin(x).into_pyobject(py)?.into_any().unbind())
        }
        AnyHistogram::Two(h) => {
            let yv =
                y.ok_or_else(|| PyValueError::new_err("2D histogram find_bin requires (x, y)"))?;
            if z.is_some() {
                return Err(PyValueError::new_err(
                    "2D histogram find_bin takes only (x, y)",
                ));
            }
            Ok(h.find_bin(x, yv).into_pyobject(py)?.into_any().unbind())
        }
        AnyHistogram::Three(h) => {
            let yv =
                y.ok_or_else(|| PyValueError::new_err("3D histogram find_bin requires (x, y, z)"))?;
            let zv =
                z.ok_or_else(|| PyValueError::new_err("3D histogram find_bin requires (x, y, z)"))?;
            Ok(h.find_bin(x, yv, zv).into_pyobject(py)?.into_any().unbind())
        }
    }
}

#[pyfunction]
#[pyo3(signature = (hist, x_bins, y_bins=None, z_bins=None))]
fn hist_integral_and_error(
    hist: &Bound<'_, PyAny>,
    x_bins: (usize, usize),
    y_bins: Option<(usize, usize)>,
    z_bins: Option<(usize, usize)>,
) -> PyResult<(f64, f64)> {
    match convert::any_histogram_from_py(hist)? {
        AnyHistogram::One(h) => Ok(h.integral_and_error(x_bins.0..=x_bins.1)),
        AnyHistogram::Two(h) => {
            let yb = y_bins.unwrap_or((1, h.y_axis.bins));
            Ok(h.integral_and_error(x_bins.0..=x_bins.1, yb.0..=yb.1))
        }
        AnyHistogram::Three(h) => {
            let yb = y_bins.unwrap_or((1, h.y_axis.bins));
            let zb = z_bins.unwrap_or((1, h.z_axis.bins));
            Ok(h.integral_and_error(x_bins.0..=x_bins.1, yb.0..=yb.1, zb.0..=zb.1))
        }
    }
}

#[pyfunction]
fn hist_mean_std(hist: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    match convert::any_histogram_from_py(hist)? {
        AnyHistogram::One(h) => Ok((h.mean(), h.std_dev())),
        _ => Err(PyValueError::new_err(
            "mean() and std_dev() are supported on 1D histograms",
        )),
    }
}

#[pyfunction]
fn hist_rebin<'py>(py: Python<'py>, hist: &Bound<'py, PyAny>, group: usize) -> PyResult<Py<PyAny>> {
    match convert::any_histogram_from_py(hist)? {
        AnyHistogram::One(h) => {
            let rebinned = h.rebin(group).map_err(map_err)?;
            convert::any_histogram_to_dict(py, &AnyHistogram::One(rebinned))
        }
        _ => Err(PyValueError::new_err(
            "rebin() is supported on 1D histograms",
        )),
    }
}

#[pyfunction]
fn hist_errors_poisson<'py>(
    py: Python<'py>,
    hist: &Bound<'py, PyAny>,
    level: f64,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    match convert::any_histogram_from_py(hist)? {
        AnyHistogram::One(h) => {
            let pairs = h.errors_poisson(level);
            let mut lo = Vec::with_capacity(pairs.len());
            let mut hi = Vec::with_capacity(pairs.len());
            for (l, u) in pairs {
                lo.push(l);
                hi.push(u);
            }
            Ok((
                lo.into_pyarray(py).into_any().unbind(),
                hi.into_pyarray(py).into_any().unbind(),
            ))
        }
        _ => Err(PyValueError::new_err(
            "errors_poisson() is supported on 1D histograms",
        )),
    }
}

#[pyfunction]
#[pyo3(signature = (hist, y_bins, z_bins=None))]
fn hist_projection_x<'py>(
    py: Python<'py>,
    hist: &Bound<'py, PyAny>,
    y_bins: (usize, usize),
    z_bins: Option<(usize, usize)>,
) -> PyResult<Py<PyAny>> {
    match convert::any_histogram_from_py(hist)? {
        AnyHistogram::Two(h) => {
            let proj = h.projection_x(y_bins.0..=y_bins.1);
            convert::any_histogram_to_dict(py, &AnyHistogram::One(proj))
        }
        AnyHistogram::Three(h) => {
            let zb = z_bins.unwrap_or((1, h.z_axis.bins));
            let proj = h.projection_x(y_bins.0..=y_bins.1, zb.0..=zb.1);
            convert::any_histogram_to_dict(py, &AnyHistogram::One(proj))
        }
        AnyHistogram::One(_) => Err(PyValueError::new_err(
            "projection_x() requires a 2D or 3D histogram",
        )),
    }
}

#[pyfunction]
#[pyo3(signature = (hist, x_bins, z_bins=None))]
fn hist_projection_y<'py>(
    py: Python<'py>,
    hist: &Bound<'py, PyAny>,
    x_bins: (usize, usize),
    z_bins: Option<(usize, usize)>,
) -> PyResult<Py<PyAny>> {
    match convert::any_histogram_from_py(hist)? {
        AnyHistogram::Two(h) => {
            let proj = h.projection_y(x_bins.0..=x_bins.1);
            convert::any_histogram_to_dict(py, &AnyHistogram::One(proj))
        }
        AnyHistogram::Three(h) => {
            let zb = z_bins.unwrap_or((1, h.z_axis.bins));
            let proj = h.projection_y(x_bins.0..=x_bins.1, zb.0..=zb.1);
            convert::any_histogram_to_dict(py, &AnyHistogram::One(proj))
        }
        AnyHistogram::One(_) => Err(PyValueError::new_err(
            "projection_y() requires a 2D or 3D histogram",
        )),
    }
}

#[pyfunction]
fn hist_projection_z<'py>(
    py: Python<'py>,
    hist: &Bound<'py, PyAny>,
    x_bins: (usize, usize),
    y_bins: (usize, usize),
) -> PyResult<Py<PyAny>> {
    match convert::any_histogram_from_py(hist)? {
        AnyHistogram::Three(h) => {
            let proj = h.projection_z(x_bins.0..=x_bins.1, y_bins.0..=y_bins.1);
            convert::any_histogram_to_dict(py, &AnyHistogram::One(proj))
        }
        _ => Err(PyValueError::new_err(
            "projection_z() requires a 3D histogram",
        )),
    }
}

#[pyfunction]
fn hist_project_xy<'py>(
    py: Python<'py>,
    hist: &Bound<'py, PyAny>,
    z_bins: (usize, usize),
) -> PyResult<Py<PyAny>> {
    match convert::any_histogram_from_py(hist)? {
        AnyHistogram::Three(h) => {
            let proj = h.project_xy(z_bins.0..=z_bins.1);
            convert::any_histogram_to_dict(py, &AnyHistogram::Two(proj))
        }
        _ => Err(PyValueError::new_err(
            "project_xy() requires a 3D histogram",
        )),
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
    let _ = PyKeyError::new_err("");
    m.add_class::<PyRootFile>()?;
    m.add_class::<PyTree>()?;
    m.add_class::<PyBranchBatchIter>()?;
    m.add_class::<PyRNTuple>()?;
    m.add_class::<PyTreeChain>()?;
    m.add_class::<PyLazyTreeChain>()?;
    m.add_class::<PyRNTupleChain>()?;
    m.add_function(wrap_pyfunction!(hist_find_bin, m)?)?;
    m.add_function(wrap_pyfunction!(hist_integral_and_error, m)?)?;
    m.add_function(wrap_pyfunction!(hist_mean_std, m)?)?;
    m.add_function(wrap_pyfunction!(hist_rebin, m)?)?;
    m.add_function(wrap_pyfunction!(hist_errors_poisson, m)?)?;
    m.add_function(wrap_pyfunction!(hist_projection_x, m)?)?;
    m.add_function(wrap_pyfunction!(hist_projection_y, m)?)?;
    m.add_function(wrap_pyfunction!(hist_projection_z, m)?)?;
    m.add_function(wrap_pyfunction!(hist_project_xy, m)?)?;
    m.add_function(wrap_pyfunction!(proxy_status, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_url, m)?)?;
    Ok(())
}
