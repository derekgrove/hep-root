//! PyO3 bindings for reading ROOT files, trees, RNTuples, and multi-file chains.
//!
//! Every file I/O, decompression, and parsing operation releases the Python GIL via `py.detach`.

use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::thread::{self, JoinHandle};

use hep_root::chain::{LazyTreeChain, RNTupleChain, TreeChain};
use hep_root::columns::nested_vector_info;
use hep_root::file::{latest_cycles, Key};
use hep_root::histogram::{AnyHistogram, Histogram1D};
use hep_root::objects::{classify, ObjectKind};
use hep_root::remote::{self, RemoteClient, RemoteScheme};
use hep_root::rntuple::RNTuple;
use hep_root::source::is_remote_url;
use hep_root::strings::{is_string, is_string_vector};
use hep_root::tree::{Branch, Tree};
use hep_root::tree_objects::{is_object_branch, is_object_vector_branch};
use hep_root::{
    AnySource, ByteSource, Error, FieldData, LocalFile, ReadStats, RemoteFile, RootFile, Values,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3::IntoPyObjectExt;

use crate::convert::{
    decode_field, decode_nested, decode_objects, decode_string_vectors, decode_strings,
    decode_values, dict, histogram_from_py, object_kind_label, record, Decoded, ToPython,
};
use crate::source::{
    extract_bytes_like, parse_remote_options, NamedMemorySource, PyFileLikeSource, PySource,
};
use crate::{map_err, map_err_with_path};

/// Thread-safe handle to an open file or chain, cleared when closed from Python.
struct Handle<T> {
    what: &'static str,
    slot: RwLock<Option<Arc<T>>>,
}

impl<T: Send + Sync> Handle<T> {
    fn new(what: &'static str, value: T) -> Self {
        Handle {
            what,
            slot: RwLock::new(Some(Arc::new(value))),
        }
    }

    fn get(&self) -> PyResult<Arc<T>> {
        let slot = self.slot.read().unwrap_or_else(PoisonError::into_inner);
        slot.clone()
            .ok_or_else(|| PyValueError::new_err(format!("I/O operation on closed {}", self.what)))
    }

    fn closed(&self) -> bool {
        self.get().is_err()
    }

    fn close(&self, py: Python<'_>) {
        let mut slot = self.slot.write().unwrap_or_else(PoisonError::into_inner);
        let value = slot.take();
        drop(slot);
        py.detach(|| drop(value));
    }

    /// Execute `work` against the open handle with the GIL released.
    fn run<R: Send>(
        &self,
        py: Python<'_>,
        work: impl FnOnce(&T) -> hep_root::Result<R> + Send,
    ) -> PyResult<R> {
        let value = self.get()?;
        py.detach(|| work(&value)).map_err(map_err)
    }

    /// Execute `work` with the GIL released and convert the result into a Python object.
    fn read<R: ToPython + Send>(
        &self,
        py: Python<'_>,
        work: impl FnOnce(&T) -> hep_root::Result<R> + Send,
    ) -> PyResult<Py<PyAny>> {
        self.run(py, work)?.to_python(py)
    }

    /// Read a single column with the GIL released and materialize it into a Python object.
    fn read_column(
        &self,
        py: Python<'_>,
        work: impl FnOnce(&T) -> hep_root::Result<Decoded> + Send,
    ) -> PyResult<Py<PyAny>> {
        self.run(py, work)?(py)
    }

    /// Read multiple columns with the GIL released and return them as a `{name: column}` dict.
    fn read_columns<'py>(
        &self,
        py: Python<'py>,
        names: Vec<String>,
        work: impl FnOnce(&T, &[&str]) -> hep_root::Result<Vec<Decoded>> + Send,
    ) -> PyResult<Bound<'py, PyDict>> {
        let paths: Vec<&str> = names.iter().map(String::as_str).collect();
        let columns = self.run(py, |value| work(value, &paths))?;
        columns_by_name(py, &names, columns)
    }
}

fn columns_by_name<'py>(
    py: Python<'py>,
    names: &[String],
    columns: Vec<Decoded>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (name, column) in names.iter().zip(columns) {
        dict.set_item(name, column(py)?)?;
    }
    Ok(dict)
}

fn stats_tuple(stats: ReadStats) -> (u64, u64, u64) {
    (stats.requests, stats.range_count, stats.bytes)
}

impl ToPython for Key {
    fn to_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        record!(
            py,
            KeyInfo {
                kind: object_kind_label(classify(&self.class_name)),
                name: self.name,
                title: self.title,
                class_name: self.class_name,
                cycle: self.cycle,
                seek_key: self.seek_key,
                nbytes: self.nbytes,
                obj_len: self.obj_len,
            }
        )
    }
}

#[pyclass(name = "_RootFile")]
pub struct PyRootFile {
    path: String,
    file: Arc<Handle<RootFile<PySource>>>,
}

impl PyRootFile {
    /// Open a `RootFile`, attaching `local_path` to any resulting `OSError`.
    fn open(
        py: Python<'_>,
        threads: usize,
        local_path: Option<&str>,
        source: impl FnOnce() -> hep_root::Result<PySource> + Send,
    ) -> PyResult<Self> {
        let file = py
            .detach(|| RootFile::open(source()?))
            .map_err(|e| map_err_with_path(e, local_path))?;
        file.set_decompression_threads(threads);
        Ok(PyRootFile {
            path: file.source().describe(),
            file: Arc::new(Handle::new("ROOT file", file)),
        })
    }
}

#[pymethods]
impl PyRootFile {
    #[new]
    #[pyo3(signature = (path, threads=0))]
    fn from_path(py: Python<'_>, path: &str, threads: usize) -> PyResult<Self> {
        Self::open(py, threads, Some(path), || {
            Ok(Box::new(LocalFile::open(path)?))
        })
    }

    #[staticmethod]
    #[pyo3(signature = (url, threads=0, storage_options=None))]
    fn from_url(
        py: Python<'_>,
        url: &str,
        threads: usize,
        storage_options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let options = parse_remote_options(storage_options)?;
        Self::open(py, threads, None, || {
            Ok(Box::new(RemoteFile::open_with(url, options)?))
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
        let source = NamedMemorySource::new(extract_bytes_like(data)?, name);
        Self::open(py, threads, None, || Ok(Box::new(source)))
    }

    #[staticmethod]
    #[pyo3(signature = (obj, size, description="file-like", threads=0))]
    fn from_file_like(
        obj: &Bound<'_, PyAny>,
        size: u64,
        description: &str,
        threads: usize,
    ) -> PyResult<Self> {
        let source = PyFileLikeSource::new(obj, size, description)?;
        Self::open(obj.py(), threads, None, || Ok(Box::new(source)))
    }

    fn close(&self, py: Python<'_>) {
        self.file.close(py);
    }

    #[getter]
    fn closed(&self) -> bool {
        self.file.closed()
    }

    #[getter]
    fn path(&self) -> &str {
        &self.path
    }

    #[getter]
    fn version(&self) -> PyResult<u32> {
        Ok(self.file.get()?.header().version)
    }

    #[getter]
    fn decompression_threads(&self) -> PyResult<usize> {
        Ok(self.file.get()?.decompression_threads())
    }

    #[setter]
    fn set_decompression_threads(&self, threads: usize) -> PyResult<()> {
        self.file.get()?.set_decompression_threads(threads);
        Ok(())
    }

    fn trace_ranges(&self, enabled: bool) -> PyResult<()> {
        self.file.get()?.trace_ranges(enabled);
        Ok(())
    }

    fn traced_ranges(&self) -> PyResult<Vec<(u64, u64)>> {
        let ranges = self.file.get()?.stats().ranges.into_iter();
        Ok(ranges.map(|range| (range.offset, range.length)).collect())
    }

    fn stats(&self) -> PyResult<(u64, u64, u64)> {
        Ok(stats_tuple(self.file.get()?.stats()))
    }

    #[pyo3(signature = (directory="", latest=true))]
    fn keys(&self, py: Python<'_>, directory: &str, latest: bool) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| {
            let keys = if directory.is_empty() {
                file.keys().to_vec()
            } else {
                file.directory_keys_at(directory)?
            };
            Ok(if latest {
                latest_cycles(&keys).into_iter().cloned().collect()
            } else {
                keys
            })
        })
    }

    fn key_at(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.key_at(path))
    }

    fn list_trees<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let listing = self.file.run(py, |file| file.trees_listing())?;
        let trees = listing.trees.into_iter().map(|tree| {
            Ok(dict!(py, { path: tree.path, entries: tree.entries, branches: tree.branches }))
        });
        let trees = trees.collect::<PyResult<Vec<_>>>()?;
        Ok(dict!(py, { trees: trees, rntuples: listing.rntuples }))
    }

    fn tree(&self, py: Python<'_>, path: &str) -> PyResult<PyTree> {
        Ok(PyTree {
            tree: Arc::new(self.file.run(py, |file| file.tree_at(path))?),
            file: Arc::clone(&self.file),
        })
    }

    fn rntuple(&self, py: Python<'_>, path: &str) -> PyResult<PyRNTuple> {
        Ok(PyRNTuple {
            ntuple: self.file.run(py, |file| file.rntuple_at(path))?,
            file: Arc::clone(&self.file),
        })
    }

    fn fit_result(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.fit_result_at(path))
    }

    fn variables(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.variables_at(path))
    }

    fn workspace(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.workspace_at(path))
    }

    fn diff_workspace(
        &self,
        py: Python<'_>,
        path: &str,
        other: &PyRootFile,
        other_path: &str,
    ) -> PyResult<Py<PyAny>> {
        let other = other.file.get()?;
        self.file.read(py, |file| {
            let old = file.workspace_at(path)?;
            Ok(old.diff(&other.workspace_at(other_path)?))
        })
    }

    fn data_hist(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.data_hist_at(path))
    }

    fn data_set(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.data_set_at(path))
    }

    fn hist_pdf(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.hist_pdf_at(path))
    }

    fn formula_var(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.formula_var_at(path))
    }

    fn model_config(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.model_config_at(path))
    }

    fn hypo_test_result(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.hypo_test_result_at(path))
    }

    fn hypo_test_inverter_result(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file
            .read(py, |file| file.hypo_test_inverter_result_at(path))
    }

    fn efficiency(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.efficiency_at(path))
    }

    fn histogram(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.any_histogram_at(path))
    }

    fn profile(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        let key = self.file.run(py, |file| file.key_at(path))?;
        match classify(&key.class_name) {
            ObjectKind::Profile { dimension: 1 } => self.file.read(py, |file| file.profile(&key)),
            ObjectKind::Profile { dimension: 2 } => self.file.read(py, |file| file.profile2d(&key)),
            ObjectKind::Profile { dimension: 3 } => self.file.read(py, |file| file.profile3d(&key)),
            _ => Err(PyValueError::new_err(format!(
                "{} is not a TProfile/TProfile2D/TProfile3D",
                key.class_name
            ))),
        }
    }

    fn graph(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        let key = self.file.run(py, |file| file.key_at(path))?;
        match classify(&key.class_name) {
            ObjectKind::Graph => self.file.read(py, |file| file.graph(&key)),
            ObjectKind::Graph2D => self.file.read(py, |file| file.graph2d(&key)),
            _ => Err(PyValueError::new_err(format!(
                "{} is not a TGraph or TGraph2D",
                key.class_name
            ))),
        }
    }

    fn parameter(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.parameter_at(path))
    }

    fn obj_string(&self, py: Python<'_>, path: &str) -> PyResult<String> {
        Ok(self.file.run(py, |file| file.obj_string_at(path))?.value)
    }

    fn named(&self, py: Python<'_>, path: &str) -> PyResult<(String, String)> {
        let named = self.file.run(py, |file| file.named_at(path))?;
        Ok((named.name, named.title))
    }

    fn vector(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.vector_at(path))
    }

    fn matrix(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.matrix_at(path))
    }

    fn sparse_histogram(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.sparse_histogram_at(path))
    }

    fn nd_histogram(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.nd_histogram_at(path))
    }

    fn collection(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.collection_at(path))
    }

    fn map(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.map_at(path))
    }

    fn streamed(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        self.file.read(py, |file| file.read_streamed_at(path))
    }
}

// ---------------------------------------------------------------------------
// Trees

fn holds_objects(branch: &Branch) -> bool {
    is_object_branch(branch) || is_object_vector_branch(branch)
}

/// Classified payload kind of a tree branch, determining its read path.
#[derive(Clone, Copy, PartialEq)]
enum Content {
    Strings,
    StringVectors,
    NestedVectors,
    Objects,
    Numbers,
}

impl Content {
    fn of(branch: &Branch) -> Self {
        if is_string(branch) {
            Content::Strings
        } else if is_string_vector(branch) {
            Content::StringVectors
        } else if nested_vector_info(branch).is_some() {
            Content::NestedVectors
        } else if holds_objects(branch) {
            Content::Objects
        } else {
            Content::Numbers
        }
    }
}

fn find_branch<'t>(tree: &'t Tree, path: &str) -> hep_root::Result<&'t Branch> {
    tree.branch(path)
        .ok_or_else(|| Error::BranchNotFound(path.into()))
}

/// Entry slice and string-encoding mode for a branch read.
#[derive(Clone, Copy)]
struct Selection {
    first: i64,
    last: i64,
    compact_strings: bool,
}

/// Abstraction over reading branches from a single file (`&Branch`) or a chain (`&str`).
trait BranchReader<B: Copy> {
    fn read_numbers(&self, branches: &[B], selection: Selection) -> hep_root::Result<Vec<Values>>;

    fn read_one(
        &self,
        branch: B,
        content: Content,
        selection: Selection,
    ) -> hep_root::Result<Decoded>;

    /// Read all requested branches, coalescing numeric branches into one multi-branch pass.
    fn read_all(
        &self,
        branches: &[(B, Content)],
        selection: Selection,
    ) -> hep_root::Result<Vec<Decoded>> {
        let numeric = branches.iter().filter(|(_, c)| *c == Content::Numbers);
        let numeric: Vec<B> = numeric.map(|&(branch, _)| branch).collect();
        let mut numbers = if numeric.is_empty() {
            Vec::new()
        } else {
            self.read_numbers(&numeric, selection)?
        }
        .into_iter();
        let columns = branches.iter().map(|&(branch, content)| {
            if content == Content::Numbers {
                decode_values(numbers.next().expect("one column per numeric branch"))
            } else {
                self.read_one(branch, content, selection)
            }
        });
        columns.collect()
    }
}

macro_rules! branch_reader {
    ($source:ty, $branch:ty) => {
        impl BranchReader<$branch> for $source {
            fn read_numbers(
                &self,
                branches: &[$branch],
                Selection { first, last, .. }: Selection,
            ) -> hep_root::Result<Vec<Values>> {
                self.read_branches(branches, first, last)
            }

            fn read_one(
                &self,
                branch: $branch,
                content: Content,
                selection: Selection,
            ) -> hep_root::Result<Decoded> {
                let Selection {
                    first,
                    last,
                    compact_strings,
                } = selection;
                match content {
                    Content::Strings => {
                        let strings = self.read_strings(branch, first, last)?;
                        Ok(decode_strings(strings, compact_strings))
                    }
                    Content::StringVectors => {
                        let lists = self.read_string_vectors(branch, first, last)?;
                        Ok(decode_string_vectors(lists, compact_strings))
                    }
                    Content::NestedVectors => {
                        decode_nested(self.read_nested_range(branch, first, last)?)
                    }
                    Content::Objects => {
                        let objects = self.read_object_range(branch, first, last)?;
                        Ok(decode_objects("objects", objects))
                    }
                    Content::Numbers => decode_values(self.read_range(branch, first, last)?),
                }
            }
        }
    };
}

branch_reader!(RootFile<PySource>, &Branch);
branch_reader!(TreeChain<AnySource>, &str);

/// Pull-driven background thread that reads one batch only when requested, so early loop exits
/// avoid read-ahead waste and closing releases file handles immediately.
struct BatchThread {
    requests: SyncSender<()>,
    batches: Receiver<hep_root::Result<Vec<Decoded>>>,
    thread: JoinHandle<()>,
}

impl BatchThread {
    fn start(
        serve: impl FnOnce(Receiver<()>, SyncSender<hep_root::Result<Vec<Decoded>>>) + Send + 'static,
    ) -> Self {
        let (requests, incoming) = sync_channel(0);
        let (outgoing, batches) = sync_channel(0);
        BatchThread {
            requests,
            batches,
            thread: thread::spawn(move || serve(incoming, outgoing)),
        }
    }

    fn next(&self) -> Option<hep_root::Result<Vec<Decoded>>> {
        self.requests.send(()).ok()?;
        self.batches.recv().ok()
    }

    fn stop(self) {
        drop((self.requests, self.batches));
        // A panic in the reader has already been reported, and there is nothing left to clean up.
        let _ = self.thread.join();
    }
}

/// Serve batches synchronously over `requests`/`replies` until exhausted or on the first error.
fn serve_batches(
    batches: hep_root::Result<impl Iterator<Item = hep_root::Result<Vec<Values>>>>,
    requests: Receiver<()>,
    replies: SyncSender<hep_root::Result<Vec<Decoded>>>,
) {
    let mut batches = match batches {
        Ok(batches) => batches,
        Err(e) => {
            if requests.recv().is_ok() {
                let _ = replies.send(Err(e));
            }
            return;
        }
    };
    for () in requests {
        let Some(batch) = batches.next() else { return };
        let batch = batch.and_then(|columns| columns.into_iter().map(decode_values).collect());
        let failed = batch.is_err();
        if replies.send(batch).is_err() || failed {
            return;
        }
    }
}

#[pyclass(name = "_BranchBatchIter")]
pub struct PyBranchBatchIter {
    names: Vec<String>,
    /// Background reader thread (`None` after exhaustion or close).
    reader: Mutex<Option<BatchThread>>,
    /// Guard verifying the underlying file or chain is still open.
    check_open: Box<dyn Fn() -> PyResult<()> + Send + Sync>,
}

impl PyBranchBatchIter {
    fn new<T: Send + Sync + 'static>(
        source: &Arc<Handle<T>>,
        names: Vec<String>,
        reader: BatchThread,
    ) -> Self {
        let source = Arc::clone(source);
        PyBranchBatchIter {
            names,
            reader: Mutex::new(Some(reader)),
            check_open: Box::new(move || source.get().map(drop)),
        }
    }

    fn take_reader(&self) -> Option<BatchThread> {
        let mut reader = self.reader.lock().unwrap_or_else(PoisonError::into_inner);
        reader.take()
    }
}

#[pymethods]
impl PyBranchBatchIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn close(&self, py: Python<'_>) {
        if let Some(reader) = self.take_reader() {
            py.detach(|| reader.stop());
        }
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        (self.check_open)()?;
        let Some(reader) = self.take_reader() else {
            return Ok(None);
        };
        let (reader, batch) = py.detach(|| match reader.next() {
            Some(batch) => (Some(reader), Some(batch)),
            None => {
                reader.stop();
                (None, None)
            }
        });
        *self.reader.lock().unwrap_or_else(PoisonError::into_inner) = reader;
        let Some(batch) = batch else { return Ok(None) };
        columns_by_name(py, &self.names, batch.map_err(map_err)?).map(Some)
    }
}

#[pyclass(name = "_Tree")]
pub struct PyTree {
    file: Arc<Handle<RootFile<PySource>>>,
    tree: Arc<Tree>,
}

fn add_branch_infos(
    py: Python<'_>,
    parent: &str,
    branches: &[Branch],
    infos: &mut Vec<Py<PyAny>>,
) -> PyResult<()> {
    for branch in branches {
        let path = format!("{parent}{}", branch.name);
        let leaf = branch.leaves.first();
        infos.push(record!(
            py,
            BranchInfo {
                name: branch.name.clone(),
                path: path.clone(),
                class_name: branch.class_name.clone(),
                leaf_type: leaf.map(|leaf| leaf.class.clone()).unwrap_or_default(),
                entries: branch.entries,
                is_string: is_string(branch),
                is_string_vector: is_string_vector(branch),
                is_nested: nested_vector_info(branch).is_some(),
                is_object: holds_objects(branch),
                has_subbranches: !branch.branches.is_empty(),
            }
        )?);
        add_branch_infos(py, &(path + "/"), &branch.branches, infos)?;
    }
    Ok(())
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

    fn branches(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        let mut infos = Vec::new();
        add_branch_infos(py, "", &self.tree.branches, &mut infos)?;
        Ok(infos)
    }

    #[pyo3(signature = (branch, start=0, stop=None, compact_strings=false))]
    fn read_branch(
        &self,
        py: Python<'_>,
        branch: &str,
        start: i64,
        stop: Option<i64>,
        compact_strings: bool,
    ) -> PyResult<Py<PyAny>> {
        let selection = Selection {
            first: start,
            last: stop.unwrap_or(self.tree.entries),
            compact_strings,
        };
        self.file.read_column(py, |file| {
            let branch = find_branch(&self.tree, branch)?;
            file.read_one(branch, Content::of(branch), selection)
        })
    }

    #[pyo3(signature = (branches, start=0, stop=None, compact_strings=false))]
    fn read_branches<'py>(
        &self,
        py: Python<'py>,
        branches: Vec<String>,
        start: i64,
        stop: Option<i64>,
        compact_strings: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let selection = Selection {
            first: start,
            last: stop.unwrap_or(self.tree.entries),
            compact_strings,
        };
        self.file.read_columns(py, branches, |file, paths| {
            let branches = paths.iter().map(|path| {
                let branch = find_branch(&self.tree, path)?;
                Ok((branch, Content::of(branch)))
            });
            file.read_all(&branches.collect::<hep_root::Result<Vec<_>>>()?, selection)
        })
    }

    /// Iterate numeric branches in fixed `step_size` batches across the full tree, or cluster-aligned batches on slices.
    #[pyo3(signature = (branches, start=0, stop=None, step_size=100_000))]
    fn iter_numeric_batches(
        &self,
        branches: Vec<String>,
        start: i64,
        stop: Option<i64>,
        step_size: i64,
    ) -> PyResult<PyBranchBatchIter> {
        let file = self.file.get()?;
        for name in &branches {
            let branch = find_branch(&self.tree, name).map_err(map_err)?;
            if Content::of(branch) != Content::Numbers {
                return Err(PyValueError::new_err(format!(
                    "branch {name:?} is not numeric"
                )));
            }
        }
        let tree = Arc::clone(&self.tree);
        let stop = stop.unwrap_or(tree.entries);
        let step_size = step_size.max(1);
        let names = branches.clone();
        let reader = BatchThread::start(move |requests, replies| {
            let branches: Vec<&Branch> =
                names.iter().filter_map(|name| tree.branch(name)).collect();
            let batches = if start == 0 && stop == tree.entries {
                file.iter_branches_fixed(&tree, &branches, step_size)
            } else {
                file.iter_branches_in_range(&tree, &branches, start..stop, step_size)
            };
            serve_batches(batches, requests, replies);
        });
        Ok(PyBranchBatchIter::new(&self.file, branches, reader))
    }
}

#[pyclass(name = "_TreeChain")]
pub struct PyTreeChain(Handle<TreeChain<AnySource>>);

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
        let options = parse_remote_options(storage_options)?;
        let chain = py
            .detach(|| TreeChain::open_any(&paths, tree_path, &options))
            .map_err(map_err)?;
        chain.set_decompression_threads(threads);
        Ok(PyTreeChain(Handle::new("TreeChain", chain)))
    }

    fn close(&self, py: Python<'_>) {
        self.0.close(py);
    }

    #[getter]
    fn closed(&self) -> bool {
        self.0.closed()
    }

    #[getter]
    fn entries(&self) -> PyResult<i64> {
        Ok(self.0.get()?.entries())
    }

    #[getter]
    fn file_entries(&self) -> PyResult<Vec<i64>> {
        Ok(self.0.get()?.file_entries().to_vec())
    }

    #[getter]
    fn decompression_threads(&self) -> PyResult<usize> {
        Ok(self.0.get()?.decompression_threads())
    }

    #[setter]
    fn set_decompression_threads(&self, threads: usize) -> PyResult<()> {
        self.0.get()?.set_decompression_threads(threads);
        Ok(())
    }

    fn stats(&self) -> PyResult<(u64, u64, u64)> {
        Ok(stats_tuple(self.0.get()?.stats()))
    }

    #[pyo3(signature = (branch, start=0, stop=None, compact_strings=false))]
    fn read_branch(
        &self,
        py: Python<'_>,
        branch: &str,
        start: i64,
        stop: Option<i64>,
        compact_strings: bool,
    ) -> PyResult<Py<PyAny>> {
        self.0.read_column(py, |chain| {
            let content = chain_content(chain, branch)?;
            let selection = Selection {
                first: start,
                last: stop.unwrap_or(chain.entries()),
                compact_strings,
            };
            chain.read_one(branch, content, selection)
        })
    }

    #[pyo3(signature = (branches, start=0, stop=None, compact_strings=false))]
    fn read_branches<'py>(
        &self,
        py: Python<'py>,
        branches: Vec<String>,
        start: i64,
        stop: Option<i64>,
        compact_strings: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.0.read_columns(py, branches, |chain, paths| {
            let selection = Selection {
                first: start,
                last: stop.unwrap_or(chain.entries()),
                compact_strings,
            };
            if paths.is_empty() {
                // Still checks the range.
                chain.read_numbers(&[], selection)?;
            }
            let branches = paths
                .iter()
                .map(|&path| Ok((path, chain_content(chain, path)?)))
                .collect::<hep_root::Result<Vec<_>>>()?;
            chain.read_all(&branches, selection)
        })
    }
}

/// Determine a branch's content kind across a chain from file 0's schema.
fn chain_content(chain: &TreeChain<AnySource>, path: &str) -> hep_root::Result<Content> {
    if chain.files().is_empty() {
        return Err(Error::BranchNotFound(path.into()));
    }
    Ok(Content::of(find_branch(chain.tree(0)?, path)?))
}

#[pyclass(name = "_LazyTreeChain")]
pub struct PyLazyTreeChain(Arc<Handle<LazyTreeChain<AnySource>>>);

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
        let options = parse_remote_options(storage_options)?;
        let client = if paths.iter().any(|path| is_remote_url(path)) {
            let client = py.detach(|| RemoteClient::new(options)).map_err(map_err)?;
            Some(Arc::new(client))
        } else {
            None
        };
        type Opener = Box<dyn Fn() -> hep_root::Result<AnySource> + Send + Sync>;
        let openers = paths.into_iter().map(|path| -> Opener {
            let client = client.clone();
            Box::new(move || match &client {
                Some(client) => AnySource::open_with(&path, client),
                None => AnySource::open(&path),
            })
        });
        let chain = LazyTreeChain::from_openers(openers.collect(), tree_path, max_open);
        chain.set_decompression_threads(threads);
        Ok(PyLazyTreeChain(Arc::new(Handle::new(
            "LazyTreeChain",
            chain,
        ))))
    }

    fn close(&self, py: Python<'_>) {
        self.0.close(py);
    }

    #[getter]
    fn closed(&self) -> bool {
        self.0.closed()
    }

    #[getter]
    fn max_open(&self) -> PyResult<usize> {
        Ok(self.0.get()?.max_open())
    }

    #[getter]
    fn open_count(&self) -> PyResult<usize> {
        Ok(self.0.get()?.open_count())
    }

    #[getter]
    fn decompression_threads(&self) -> PyResult<usize> {
        Ok(self.0.get()?.decompression_threads())
    }

    #[setter]
    fn set_decompression_threads(&self, threads: usize) -> PyResult<()> {
        self.0.get()?.set_decompression_threads(threads);
        Ok(())
    }

    #[getter]
    fn entries(&self, py: Python<'_>) -> PyResult<i64> {
        self.0.run(py, |chain| chain.entries())
    }

    fn stats(&self) -> PyResult<(u64, u64, u64)> {
        Ok(stats_tuple(self.0.get()?.stats()))
    }

    /// Numeric branches only (`compact_strings` is accepted for API symmetry and ignored).
    #[pyo3(signature = (branch, start=0, stop=None, compact_strings=false))]
    fn read_branch(
        &self,
        py: Python<'_>,
        branch: &str,
        start: i64,
        stop: Option<i64>,
        #[allow(unused_variables)] compact_strings: bool,
    ) -> PyResult<Py<PyAny>> {
        self.0.read_column(py, |chain| {
            let stop = stop.map_or_else(|| chain.entries(), Ok)?;
            decode_values(chain.read_range(branch, start, stop)?)
        })
    }

    /// Numeric branches only (`compact_strings` is accepted for API symmetry and ignored).
    #[pyo3(signature = (branches, start=0, stop=None, compact_strings=false))]
    fn read_branches<'py>(
        &self,
        py: Python<'py>,
        branches: Vec<String>,
        start: i64,
        stop: Option<i64>,
        #[allow(unused_variables)] compact_strings: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.0.read_columns(py, branches, |chain, paths| {
            let stop = stop.map_or_else(|| chain.entries(), Ok)?;
            let columns = chain.read_branches(paths, start, stop)?;
            columns.into_iter().map(decode_values).collect()
        })
    }

    #[pyo3(signature = (branches, step_size=100_000))]
    fn iter_branches(&self, branches: Vec<String>, step_size: i64) -> PyResult<PyBranchBatchIter> {
        let chain = self.0.get()?;
        let names = branches.clone();
        let reader = BatchThread::start(move |requests, replies| {
            let paths: Vec<&str> = names.iter().map(String::as_str).collect();
            let batches = chain.iter_branches(&paths, step_size.max(1));
            serve_batches(Ok(batches), requests, replies);
        });
        Ok(PyBranchBatchIter::new(&self.0, branches, reader))
    }
}

// ---------------------------------------------------------------------------
// RNTuples

fn decode_fields(fields: Vec<FieldData>) -> hep_root::Result<Vec<Decoded>> {
    fields.into_iter().map(decode_field).collect()
}

#[pyclass(name = "_RNTuple")]
pub struct PyRNTuple {
    file: Arc<Handle<RootFile<PySource>>>,
    ntuple: RNTuple,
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

    fn fields<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let fields = self.ntuple.walk().into_iter().map(|(path, field)| {
            Ok(dict!(py, {
                path: path,
                name: field.name.clone(),
                type_name: field.type_name.clone(),
                structure: format!("{:?}", field.structure),
                columns: field.columns.len(),
                id: field.id,
                parent: field.parent,
                children: field.children.clone(),
                repetitions: field.repetitions,
            }))
        });
        fields.collect()
    }

    fn top_fields(&self) -> Vec<&str> {
        let fields = self.ntuple.top_fields().into_iter();
        fields.map(|field| field.name.as_str()).collect()
    }

    #[pyo3(signature = (field, start=0, stop=None))]
    fn read_field(
        &self,
        py: Python<'_>,
        field: &str,
        start: u64,
        stop: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        let stop = stop.unwrap_or(self.ntuple.entries);
        self.file.read_column(py, |file| {
            decode_field(file.read_field(&self.ntuple, field, start, stop)?)
        })
    }

    #[pyo3(signature = (fields, start=0, stop=None))]
    fn read_fields<'py>(
        &self,
        py: Python<'py>,
        fields: Vec<String>,
        start: u64,
        stop: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let stop = stop.unwrap_or(self.ntuple.entries);
        self.file.read_columns(py, fields, |file, paths| {
            decode_fields(file.read_fields(&self.ntuple, paths, start, stop)?)
        })
    }
}

#[pyclass(name = "_RNTupleChain")]
pub struct PyRNTupleChain(Handle<RNTupleChain<AnySource>>);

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
        let options = parse_remote_options(storage_options)?;
        let chain = py
            .detach(|| RNTupleChain::open_any(&paths, ntuple_path, &options))
            .map_err(map_err)?;
        chain.set_decompression_threads(threads);
        Ok(PyRNTupleChain(Handle::new("RNTupleChain", chain)))
    }

    fn close(&self, py: Python<'_>) {
        self.0.close(py);
    }

    #[getter]
    fn closed(&self) -> bool {
        self.0.closed()
    }

    #[getter]
    fn entries(&self) -> PyResult<u64> {
        Ok(self.0.get()?.entries())
    }

    #[getter]
    fn file_entries(&self) -> PyResult<Vec<u64>> {
        Ok(self.0.get()?.file_entries().to_vec())
    }

    #[getter]
    fn decompression_threads(&self) -> PyResult<usize> {
        Ok(self.0.get()?.decompression_threads())
    }

    #[setter]
    fn set_decompression_threads(&self, threads: usize) -> PyResult<()> {
        self.0.get()?.set_decompression_threads(threads);
        Ok(())
    }

    fn stats(&self) -> PyResult<(u64, u64, u64)> {
        Ok(stats_tuple(self.0.get()?.stats()))
    }

    #[pyo3(signature = (field, start=0, stop=None))]
    fn read_field(
        &self,
        py: Python<'_>,
        field: &str,
        start: u64,
        stop: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        self.0.read_column(py, |chain| {
            let stop = stop.unwrap_or(chain.entries());
            decode_field(chain.read_field(field, start, stop)?)
        })
    }

    #[pyo3(signature = (fields, start=0, stop=None))]
    fn read_fields<'py>(
        &self,
        py: Python<'py>,
        fields: Vec<String>,
        start: u64,
        stop: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.0.read_columns(py, fields, |chain, paths| {
            let stop = stop.unwrap_or(chain.entries());
            decode_fields(chain.read_fields(paths, start, stop)?)
        })
    }
}

// ---------------------------------------------------------------------------
// Histogram analysis, done by the core crate

type Bins = (usize, usize);

#[pyfunction]
#[pyo3(signature = (hist, x, y=None, z=None))]
pub fn hist_find_bin(
    hist: &Bound<'_, PyAny>,
    x: f64,
    y: Option<f64>,
    z: Option<f64>,
) -> PyResult<Py<PyAny>> {
    let py = hist.py();
    let message = match (histogram_from_py(hist)?, y, z) {
        (AnyHistogram::One(h), None, None) => return h.find_bin(x).into_py_any(py),
        (AnyHistogram::Two(h), Some(y), None) => return h.find_bin(x, y).into_py_any(py),
        (AnyHistogram::Three(h), Some(y), Some(z)) => return h.find_bin(x, y, z).into_py_any(py),
        (AnyHistogram::One(_), ..) => "1D histogram find_bin takes only x",
        (AnyHistogram::Two(_), None, _) => "2D histogram find_bin requires (x, y)",
        (AnyHistogram::Two(_), ..) => "2D histogram find_bin takes only (x, y)",
        (AnyHistogram::Three(_), ..) => "3D histogram find_bin requires (x, y, z)",
    };
    Err(PyValueError::new_err(message))
}

#[pyfunction]
#[pyo3(signature = (hist, x_bins, y_bins=None, z_bins=None))]
pub fn hist_integral_and_error(
    hist: &Bound<'_, PyAny>,
    x_bins: Bins,
    y_bins: Option<Bins>,
    z_bins: Option<Bins>,
) -> PyResult<(f64, f64)> {
    let x = x_bins.0..=x_bins.1;
    let range = |bins: Option<Bins>, all: usize| bins.map_or(1..=all, |(low, high)| low..=high);
    Ok(match histogram_from_py(hist)? {
        AnyHistogram::One(h) => h.integral_and_error(x),
        AnyHistogram::Two(h) => h.integral_and_error(x, range(y_bins, h.y_axis.bins)),
        AnyHistogram::Three(h) => h.integral_and_error(
            x,
            range(y_bins, h.y_axis.bins),
            range(z_bins, h.z_axis.bins),
        ),
    })
}

/// Extract a 1D histogram from `hist`, returning an error naming `methods` for higher dimensions.
fn histogram_1d(hist: &Bound<'_, PyAny>, methods: &str) -> PyResult<Histogram1D> {
    match histogram_from_py(hist)? {
        AnyHistogram::One(h) => Ok(h),
        _ => Err(PyValueError::new_err(format!(
            "{methods} supported on 1D histograms"
        ))),
    }
}

#[pyfunction]
pub fn hist_mean_std(hist: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let h = histogram_1d(hist, "mean() and std_dev() are")?;
    Ok((h.mean(), h.std_dev()))
}

#[pyfunction]
pub fn hist_rebin(hist: &Bound<'_, PyAny>, group: usize) -> PyResult<Py<PyAny>> {
    let h = histogram_1d(hist, "rebin() is")?;
    AnyHistogram::One(h.rebin(group).map_err(map_err)?).to_python(hist.py())
}

#[pyfunction]
pub fn hist_errors_poisson(
    hist: &Bound<'_, PyAny>,
    level: f64,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let h = histogram_1d(hist, "errors_poisson() is")?;
    let (low, high): (Vec<f64>, Vec<f64>) = h.errors_poisson(level).into_iter().unzip();
    Ok((low.to_python(hist.py())?, high.to_python(hist.py())?))
}

/// Project a 2D or 3D histogram onto axis `onto` over optional inclusive bin ranges for the remaining axes.
#[pyfunction]
#[pyo3(signature = (hist, onto, first, second=None))]
pub fn hist_project(
    hist: &Bound<'_, PyAny>,
    onto: &str,
    first: Bins,
    second: Option<Bins>,
) -> PyResult<Py<PyAny>> {
    use AnyHistogram::{One, Three, Two};
    let first = first.0..=first.1;
    let second = second.map(|(low, high)| low..=high);
    let projection = match (histogram_from_py(hist)?, onto, second) {
        (Two(h), "x", None) => One(h.projection_x(first)),
        (Two(h), "y", None) => One(h.projection_y(first)),
        (Three(h), "x", Some(second)) => One(h.projection_x(first, second)),
        (Three(h), "y", Some(second)) => One(h.projection_y(first, second)),
        (Three(h), "z", Some(second)) => One(h.projection_z(first, second)),
        (Three(h), "xy", None) => Two(h.project_xy(first)),
        _ => {
            return Err(PyValueError::new_err(format!(
                "this histogram has no projection onto {onto}"
            )))
        }
    };
    projection.to_python(hist.py())
}

// ---------------------------------------------------------------------------
// Grid proxies and URLs

#[pyfunction]
#[pyo3(signature = (proxy=None))]
pub fn proxy_status(py: Python<'_>, proxy: Option<&str>) -> PyResult<Py<PyAny>> {
    let status = remote::inspect_proxy(proxy);
    record!(
        py,
        ProxyStatus {
            usable: status.usable(),
            state: status.state,
            path: status.path,
            rule: status.rule,
            tried: status.tried,
            identity: status.identity,
            expires: status.expires,
            seconds_left: status.seconds_left,
            organisation: status.organisation,
            attributes_expire: status.attributes_expire,
            attributes_left: status.attributes_left,
            warning: status.warning,
            message: status.message,
            renew: status.renew,
        }
    )
}

#[pyfunction]
#[pyo3(signature = (url, door=None))]
pub fn resolve_url<'py>(
    py: Python<'py>,
    url: &str,
    door: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let resolved = remote::resolve_url(url, door).map_err(map_err)?;
    let scheme = match resolved.scheme {
        RemoteScheme::Root => "root",
        RemoteScheme::Davs => "davs",
        RemoteScheme::Https => "https",
        RemoteScheme::Http => "http",
    };
    Ok(dict!(py, {
        original: resolved.original,
        url: resolved.url,
        scheme: scheme,
        host: resolved.host,
        port: resolved.port,
        site: resolved.site,
        is_wlcg_door: resolved.is_wlcg_door,
    }))
}
