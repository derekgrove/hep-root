//! PyO3 bindings for writing ROOT files (`FileWriter`), updating existing ROOT files in place
//! (`FileUpdater`), writing Format 1.0 `ROOT::RNTuple`s (`RNTupleWriter`), merging ROOT files
//! (`merge_files`), and streaming `TTree` → Format 1.0 `ROOT::RNTuple` conversion.
//!
//! Every compression and I/O operation releases the Python GIL via `py.detach(...)`.

use std::fs::File;
use std::io::BufWriter;

use hep_root::convert::{ConvertOptions, UnsupportedBranchPolicy};
use hep_root::merge::{MergeOptions, UnsupportedObjectPolicy};
use hep_root::rntuple::{FieldSpec, RNTupleFileWriter, RNTupleWriteOptions};
use hep_root::write::{
    Efficiency, FileUpdater, FileWriter, Graph, Named, ObjString, Options, Parameter, Tree,
    WriteError,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyIterator};

use crate::convert::{self, AxisLabels, ToPython};
use crate::source::parse_remote_options;
use crate::{map_err, map_write_err, map_write_err_with_path};

fn parse_parameter(name: &str, value: &Bound<'_, PyAny>) -> PyResult<Parameter> {
    if value.is_instance_of::<PyBool>() {
        Ok(Parameter::bool(name, value.extract()?))
    } else if let Ok(i) = value.extract::<i32>() {
        Ok(Parameter::i32(name, i))
    } else if let Ok(i) = value.extract::<i64>() {
        Ok(Parameter::i64(name, i))
    } else if let Ok(f) = value.extract::<f64>() {
        Ok(Parameter::f64(name, f))
    } else {
        Err(PyTypeError::new_err(
            "TParameter value must be bool, int, or float",
        ))
    }
}

fn build_rntuple_options(
    compression: Option<&str>,
    level: Option<u32>,
    page_size: Option<usize>,
    cluster_entries: Option<u64>,
    checksums: Option<bool>,
) -> PyResult<RNTupleWriteOptions> {
    let mut opts = RNTupleWriteOptions::default();
    opts.compression = convert::parse_compression(compression, level, "zstd")?;
    opts.page_size = page_size.unwrap_or(opts.page_size);
    opts.cluster_entries = cluster_entries.unwrap_or(opts.cluster_entries);
    opts.checksums = checksums.unwrap_or(opts.checksums);
    Ok(opts)
}

/// Pull the next batch from a Python iterator and convert each column using `convert`.
fn next_batch<T>(
    batches: &Py<PyIterator>,
    convert: fn(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Option<Vec<T>>> {
    Python::attach(|py| {
        let Some(batch) = batches.bind(py).clone().next() else {
            return Ok(None);
        };
        let columns = batch?.try_iter()?.map(|column| convert(&column?));
        columns.collect::<PyResult<_>>().map(Some)
    })
}

/// Owned writer slot cleared on `finish()` (or on panic so partial state cannot be committed).
struct Unfinished<W> {
    class: &'static str,
    writer: Option<W>,
}

impl<W: Send> Unfinished<W> {
    /// Run `f` against the writer with the GIL released; if `f` panics, the writer is dropped so partial state cannot be committed.
    fn stream<R: Send>(
        &mut self,
        py: Python<'_>,
        f: impl FnOnce(&mut W) -> PyResult<R> + Send,
    ) -> PyResult<R> {
        let mut writer = self.writer.take().ok_or_else(|| {
            PyValueError::new_err(format!("{} is already finished/closed", self.class))
        })?;
        let (writer, result) = py.detach(move || {
            let result = f(&mut writer);
            (writer, result)
        });
        self.writer = Some(writer);
        result
    }

    fn run<R: Send>(
        &mut self,
        py: Python<'_>,
        f: impl FnOnce(&mut W) -> Result<R, WriteError> + Send,
    ) -> PyResult<R> {
        self.stream(py, |writer| f(writer).map_err(map_write_err))
    }

    /// Finalize the writer once; subsequent calls are no-ops.
    fn finish<R: Send>(
        &mut self,
        py: Python<'_>,
        finish: impl FnOnce(W) -> Result<R, WriteError> + Send,
    ) -> PyResult<()> {
        if let Some(writer) = self.writer.take() {
            py.detach(|| finish(writer)).map_err(map_write_err)?;
        }
        Ok(())
    }
}

/// Underlying file target: either a new [`FileWriter`] or an in-place [`FileUpdater`].
enum FileTarget {
    Writer(FileWriter<BufWriter<File>>),
    Updater(FileUpdater<File>),
}

/// Dispatch `$body` uniformly across `FileTarget::Writer` and `FileTarget::Updater` (binding `$file`).
macro_rules! on_target {
    ($target:expr, $file:ident => $body:expr) => {
        match $target {
            FileTarget::Writer($file) => $body,
            FileTarget::Updater($file) => $body,
        }
    };
}

#[pyclass(name = "_FileWriter")]
pub struct PyFileWriter(Unfinished<FileTarget>);

#[pymethods]
impl PyFileWriter {
    #[new]
    fn open(
        py: Python<'_>,
        path: &str,
        update: bool,
        compression: Option<&str>,
        level: Option<u32>,
        basket_size: Option<usize>,
        large_file_threshold: Option<u64>,
        time: Option<u64>,
    ) -> PyResult<Self> {
        let mut opts = Options::default();
        opts.compression = convert::parse_compression(compression, level, "none")?;
        opts.basket_size = basket_size.unwrap_or(opts.basket_size);
        opts.large_file_threshold = large_file_threshold.unwrap_or(opts.large_file_threshold);
        opts.time = time;
        let target = py.detach(|| {
            if update {
                FileUpdater::open(path, &opts).map(FileTarget::Updater)
            } else {
                FileWriter::create(path, &opts).map(FileTarget::Writer)
            }
        });
        Ok(PyFileWriter(Unfinished {
            class: if update { "FileUpdater" } else { "FileWriter" },
            writer: Some(target.map_err(|e| map_write_err_with_path(e, Some(path)))?),
        }))
    }

    fn mkdir(&mut self, py: Python<'_>, path: &str) -> PyResult<()> {
        self.0.run(py, |t| on_target!(t, file => file.mkdir(path)))
    }

    fn write_histogram(
        &mut self,
        py: Python<'_>,
        dir: &str,
        class_name: &str,
        name: &str,
        title: &str,
        axes: Vec<Bound<'_, PyAny>>,
        contents: Vec<f64>,
        sumw2: Option<Vec<f64>>,
        entries: Option<f64>,
        with_flows: bool,
        x_title: Option<String>,
        y_title: Option<String>,
        z_title: Option<String>,
        labels: Option<AxisLabels>,
    ) -> PyResult<()> {
        let mut h = convert::parse_write_histogram(
            class_name, name, title, &axes, contents, sumw2, entries, with_flows,
        )?;
        convert::label_axes(&mut h, x_title, y_title, z_title, labels);
        self.0
            .run(py, |t| on_target!(t, file => file.add_histogram(dir, &h)))
    }

    fn write_profile(
        &mut self,
        py: Python<'_>,
        dir: &str,
        name: &str,
        title: &str,
        axes: Vec<Bound<'_, PyAny>>,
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
        labels: Option<AxisLabels>,
    ) -> PyResult<()> {
        let mut p = convert::empty_write_profile(name, title, &axes)?;
        p.histogram.contents = contents;
        p.histogram.sumw2 = sumw2;
        p.histogram.entries = entries;
        convert::label_axes(&mut p.histogram, x_title, y_title, z_title, labels);
        p.bin_entries = bin_entries;
        p.bin_sumw2 = bin_sumw2.unwrap_or_default();
        if let Some(mode) = error_mode {
            p.error_mode = convert::parse_profile_error_mode(mode)?;
        }
        p.min = min.unwrap_or(p.min);
        p.max = max.unwrap_or(p.max);
        self.0
            .run(py, |t| on_target!(t, file => file.add_profile(dir, &p)))
    }

    fn write_graph(
        &mut self,
        py: Python<'_>,
        dir: &str,
        name: &str,
        title: &str,
        x: Vec<f64>,
        y: Vec<f64>,
        ex_low: Option<Vec<f64>>,
        ex_high: Option<Vec<f64>>,
        ey_low: Option<Vec<f64>>,
        ey_high: Option<Vec<f64>>,
    ) -> PyResult<()> {
        let graph = match (ex_low, ex_high, ey_low, ey_high) {
            (None, None, None, None) => Graph::new(name, title, x, y),
            (Some(ex), None, Some(ey), None) => Graph::with_errors(name, title, x, y, ex, ey),
            (Some(exl), Some(exh), Some(eyl), Some(eyh)) => {
                Graph::with_asymmetric_errors(name, title, x, y, exl, exh, eyl, eyh)
            }
            _ => {
                return Err(PyValueError::new_err(
                    "provide either no errors, (ex_low, ey_low), or all four error arrays",
                ))
            }
        };
        self.0
            .run(py, |t| on_target!(t, file => file.add_graph(dir, &graph)))
    }

    fn write_efficiency(
        &mut self,
        py: Python<'_>,
        dir: &str,
        name: &str,
        title: &str,
        passed: convert::HistogramTuple<'_>,
        total: convert::HistogramTuple<'_>,
        statistic: &str,
        confidence_level: Option<f64>,
        beta_alpha: Option<f64>,
        beta_beta: Option<f64>,
        beta_bin_parameters: Option<Vec<(f64, f64)>>,
        weight: Option<f64>,
        uses_weights: bool,
        is_bayesian: bool,
        posterior_mode: bool,
        shortest_interval: bool,
        uses_bin_prior: bool,
    ) -> PyResult<()> {
        let histogram =
            |(class, name, title, axes, contents, sumw2, entries): convert::HistogramTuple<'_>| {
                convert::parse_write_histogram(
                    &class, &name, &title, &axes, contents, sumw2, entries, true,
                )
            };
        let mut e = Efficiency::new(name, title, histogram(passed)?, histogram(total)?);
        e.statistic = convert::parse_efficiency_statistic(statistic)?;
        e.confidence_level = confidence_level.unwrap_or(e.confidence_level);
        e.beta_alpha = beta_alpha.unwrap_or(e.beta_alpha);
        e.beta_beta = beta_beta.unwrap_or(e.beta_beta);
        e.beta_bin_parameters = beta_bin_parameters.unwrap_or(e.beta_bin_parameters);
        e.weight = weight.unwrap_or(e.weight);
        e.uses_weights = uses_weights;
        e.is_bayesian = is_bayesian;
        e.posterior_mode = posterior_mode;
        e.shortest_interval = shortest_interval;
        e.uses_bin_prior = uses_bin_prior;
        self.0
            .run(py, |t| on_target!(t, file => file.add_efficiency(dir, &e)))
    }

    fn write_parameter(
        &mut self,
        py: Python<'_>,
        dir: &str,
        name: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let p = parse_parameter(name, value)?;
        self.0
            .run(py, |t| on_target!(t, file => file.add_parameter(dir, &p)))
    }

    fn write_obj_string(
        &mut self,
        py: Python<'_>,
        dir: &str,
        name: &str,
        value: &str,
    ) -> PyResult<()> {
        let s = ObjString::new(value);
        self.0.run(
            py,
            |t| on_target!(t, file => file.add_obj_string(dir, name, &s)),
        )
    }

    fn write_named(&mut self, py: Python<'_>, dir: &str, name: &str, title: &str) -> PyResult<()> {
        let named = Named::new(name, title);
        self.0
            .run(py, |t| on_target!(t, file => file.add_named(dir, &named)))
    }

    fn write_tree(
        &mut self,
        py: Python<'_>,
        dir: &str,
        name: &str,
        columns: Vec<(String, Bound<'_, PyAny>)>,
        title: &str,
    ) -> PyResult<()> {
        let columns = columns
            .into_iter()
            .map(|(name, column)| Ok((name, convert::py_to_column(&column)?)))
            .collect::<PyResult<Vec<_>>>()?;
        let mut tree = Tree::new(name, columns);
        tree.title = title.to_string();
        self.0
            .run(py, |t| on_target!(t, file => file.add_tree(dir, &tree)))
    }

    fn write_tree_stream(
        &mut self,
        py: Python<'_>,
        dir: &str,
        name: &str,
        schema: Vec<(String, Bound<'_, PyAny>)>,
        batches: &Bound<'_, PyAny>,
        title: &str,
    ) -> PyResult<()> {
        let specs = schema
            .into_iter()
            .map(|(name, spec)| convert::parse_branch_spec(name, &spec))
            .collect::<PyResult<Vec<_>>>()?;
        let batches = batches.try_iter()?.unbind();
        self.0.stream(py, |t| {
            on_target!(t, file => {
                let mut tree = file.create_tree(dir, name, title, specs).map_err(map_write_err)?;
                while let Some(columns) = next_batch(&batches, convert::py_to_column)? {
                    tree.fill_batch(&columns).map_err(map_write_err)?;
                }
                tree.finish().map_err(map_write_err)
            })
        })
    }

    fn write_rntuple_stream(
        &mut self,
        py: Python<'_>,
        dir: &str,
        name: &str,
        fields: Vec<(String, Bound<'_, PyAny>)>,
        batches: &Bound<'_, PyAny>,
        description: Option<String>,
        compression: Option<&str>,
        level: Option<u32>,
        page_size: Option<usize>,
        cluster_entries: Option<u64>,
        checksums: Option<bool>,
    ) -> PyResult<()> {
        let (schema, _) = convert::build_rntuple_schema(fields, description)?;
        let opts =
            build_rntuple_options(compression, level, page_size, cluster_entries, checksums)?;
        let batches = batches.try_iter()?.unbind();
        self.0.stream(py, |t| {
            on_target!(t, file => {
                let mut ntuple = file.create_rntuple(dir, name, schema, opts).map_err(map_write_err)?;
                while let Some(columns) = next_batch(&batches, convert::py_to_field_data)? {
                    ntuple.fill_batch(&columns).map_err(map_write_err)?;
                }
                ntuple.finish().map_err(map_write_err)
            })
        })
    }

    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        self.0
            .finish(py, |t| on_target!(t, file => file.finish().map(|_| ())))
    }
}

#[pyclass(name = "_RNTupleWriter")]
pub struct PyRNTupleWriter {
    inner: Unfinished<RNTupleFileWriter<BufWriter<File>>>,
    specs: Vec<FieldSpec>,
}

#[pymethods]
impl PyRNTupleWriter {
    #[new]
    fn create(
        py: Python<'_>,
        path: &str,
        name: &str,
        fields: Vec<(String, Bound<'_, PyAny>)>,
        description: Option<String>,
        compression: Option<&str>,
        level: Option<u32>,
        page_size: Option<usize>,
        cluster_entries: Option<u64>,
        checksums: Option<bool>,
    ) -> PyResult<Self> {
        let (schema, specs) = convert::build_rntuple_schema(fields, description)?;
        let opts =
            build_rntuple_options(compression, level, page_size, cluster_entries, checksums)?;
        let writer = py
            .detach(|| RNTupleFileWriter::create(path, name, schema, opts))
            .map_err(|e| map_write_err_with_path(e, Some(path)))?;
        let inner = Unfinished {
            class: "RNTupleWriter",
            writer: Some(writer),
        };
        Ok(PyRNTupleWriter { inner, specs })
    }

    #[getter]
    fn entries(&self) -> u64 {
        self.inner
            .writer
            .as_ref()
            .map_or(0, RNTupleFileWriter::entries)
    }

    fn fill(&mut self, py: Python<'_>, values: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
        if values.len() != self.specs.len() {
            return Err(PyValueError::new_err(format!(
                "expected {} field values, got {}",
                self.specs.len(),
                values.len()
            )));
        }
        let entry = values
            .iter()
            .zip(&self.specs)
            .map(|(value, spec)| convert::py_to_entry_value(value, spec))
            .collect::<PyResult<Vec<_>>>()?;
        self.inner.run(py, |w| w.fill(&entry))
    }

    fn fill_batch(&mut self, py: Python<'_>, columns: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
        let columns = columns
            .iter()
            .map(convert::py_to_field_data)
            .collect::<PyResult<Vec<_>>>()?;
        self.inner.run(py, |w| w.fill_batch(&columns))
    }

    fn commit_cluster(&mut self, py: Python<'_>) -> PyResult<()> {
        self.inner.run(py, |w| w.commit_cluster())
    }

    fn commit_cluster_group(&mut self, py: Python<'_>) -> PyResult<()> {
        self.inner.run(py, |w| w.commit_cluster_group())
    }

    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        self.inner.finish(py, RNTupleFileWriter::finish)
    }
}

#[pyfunction]
pub fn merge_files(
    py: Python<'_>,
    inputs: Vec<String>,
    output: &str,
    compression: Option<&str>,
    level: Option<u32>,
    metadata_conflict: &str,
    fast_tree_copy: bool,
    basket_size: Option<usize>,
    large_file_threshold: Option<u64>,
    tree_batch_entries: Option<usize>,
    time: Option<u64>,
    unsupported_policy: &str,
    storage_options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mut opts = MergeOptions::new()
        .with_compression(convert::parse_compression(compression, level, "lz4")?)
        .with_metadata_conflict(convert::parse_metadata_conflict(metadata_conflict)?)
        .with_unsupported_policy(convert::parse_unsupported_policy(
            unsupported_policy,
            UnsupportedObjectPolicy::Error,
            UnsupportedObjectPolicy::Skip,
        )?)
        .with_fast_tree_copy(fast_tree_copy);
    if let Some(size) = basket_size {
        opts = opts.with_basket_size(size);
    }
    if let Some(threshold) = large_file_threshold {
        opts = opts.with_large_file_threshold(threshold);
    }
    if let Some(entries) = tree_batch_entries {
        opts = opts.with_tree_batch_entries(entries);
    }
    if let Some(time) = time {
        opts = opts.with_time(time);
    }
    let remote = parse_remote_options(storage_options)?;
    let report = py
        .detach(|| hep_root::merge_files_with_remote(&inputs, output, &opts, &remote))
        .map_err(map_err)?;
    report.to_python(py)
}

/// Convert a single tree (or multi-file chain when `chained` is true) into a Format 1.0 `ROOT::RNTuple`.
#[pyfunction]
pub fn tree_to_rntuple_file(
    py: Python<'_>,
    inputs: Vec<String>,
    chained: bool,
    tree_path: &str,
    output: &str,
    ntuple_name: Option<&str>,
    compression: Option<&str>,
    level: Option<u32>,
    cluster_entries: u64,
    page_size: Option<usize>,
    batch_entries: usize,
    checksums: bool,
    branches: Option<Vec<String>>,
    jagged_container: &str,
    unsupported_policy: &str,
    description: Option<String>,
    storage_options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mut opts = ConvertOptions::default()
        .with_compression(convert::parse_compression(compression, level, "zstd")?)
        .with_cluster_entries(cluster_entries)
        .with_batch_entries(batch_entries)
        .with_checksums(checksums)
        .with_jagged_container(convert::parse_jagged_container(jagged_container)?)
        .with_unsupported_policy(convert::parse_unsupported_policy(
            unsupported_policy,
            UnsupportedBranchPolicy::Error,
            UnsupportedBranchPolicy::Skip,
        )?);
    opts.page_size = page_size.unwrap_or(opts.page_size);
    opts.branches = branches;
    opts.description = description;
    let remote = parse_remote_options(storage_options)?;
    let report = py.detach(|| {
        if chained {
            hep_root::chain_to_rntuple_file_with_remote(
                &inputs,
                tree_path,
                output,
                ntuple_name,
                &opts,
                &remote,
            )
        } else {
            hep_root::tree_to_rntuple_file_with_remote(
                &inputs[0],
                tree_path,
                output,
                ntuple_name,
                &opts,
                &remote,
            )
        }
    });
    report.map_err(map_err)?.to_python(py)
}
