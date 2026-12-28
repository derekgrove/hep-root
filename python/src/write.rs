//! PyO3 bindings for writing ROOT files (`FileWriter`), updating existing ROOT files in place
//! (`FileUpdater`), writing Format 1.0 `ROOT::RNTuple`s (`RNTupleWriter`), merging ROOT files
//! (`merge_files`), and streaming `TTree` → Format 1.0 `ROOT::RNTuple` conversion.
//!
//! Every compression and I/O operation releases the Python GIL via `py.detach(...)`.

use std::fs::File;
use std::io::BufWriter;

use hep_root::convert::ConvertOptions;
use hep_root::merge::MergeOptions;
use hep_root::rntuple::{FieldData, FieldSpec, RNTupleFileWriter, RNTupleWriteOptions};
use hep_root::write::{
    BranchSpec, Column, Efficiency, FileUpdater, FileWriter, Graph, Named, ObjString, Parameter,
    Tree, WriteError,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyIterator, PyTuple};

use crate::convert;
use crate::{map_err, map_write_err, map_write_err_with_path};

fn parse_parameter(name: &str, val: &Bound<'_, PyAny>) -> PyResult<Parameter> {
    if val.is_instance_of::<PyBool>() {
        Ok(Parameter::bool(name, val.extract::<bool>()?))
    } else if let Ok(i) = val.extract::<i64>() {
        if let Ok(i32_val) = i32::try_from(i) {
            Ok(Parameter::i32(name, i32_val))
        } else {
            Ok(Parameter::i64(name, i))
        }
    } else if let Ok(f) = val.extract::<f64>() {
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
    opts.compression = convert::parse_compression_with_default(compression, level, "zstd")?;
    if let Some(ps) = page_size {
        opts.page_size = ps;
    }
    if let Some(ce) = cluster_entries {
        opts.cluster_entries = ce;
    }
    if let Some(cs) = checksums {
        opts.checksums = cs;
    }
    Ok(opts)
}

fn build_graph_from_py(
    name: &str,
    title: &str,
    x: Vec<f64>,
    y: Vec<f64>,
    ex_low: Option<Vec<f64>>,
    ex_high: Option<Vec<f64>>,
    ey_low: Option<Vec<f64>>,
    ey_high: Option<Vec<f64>>,
) -> PyResult<Graph> {
    match (ex_low, ex_high, ey_low, ey_high) {
        (None, None, None, None) => Ok(Graph::new(name, title, x, y)),
        (Some(exl), None, Some(eyl), None) => Ok(Graph::with_errors(name, title, x, y, exl, eyl)),
        (Some(exl), Some(exh), Some(eyl), Some(eyh)) => Ok(Graph::with_asymmetric_errors(
            name, title, x, y, exl, exh, eyl, eyh,
        )),
        _ => Err(PyValueError::new_err(
            "provide either no errors, (ex_low, ey_low), or all four error arrays",
        )),
    }
}

fn build_efficiency_from_py(
    name: &str,
    title: &str,
    passed_args: &Bound<'_, PyTuple>,
    total_args: &Bound<'_, PyTuple>,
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
) -> PyResult<Efficiency> {
    let parse_h = |t: &Bound<'_, PyTuple>| -> PyResult<hep_root::write::Histogram> {
        let cls: String = t.get_item(0)?.extract()?;
        let hname: String = t.get_item(1)?.extract()?;
        let htitle: String = t.get_item(2)?.extract()?;
        let axes: Vec<Bound<'_, PyAny>> = t.get_item(3)?.try_iter()?.collect::<PyResult<_>>()?;
        let contents: Vec<f64> = t.get_item(4)?.extract()?;
        let sumw2: Option<Vec<f64>> = t.get_item(5)?.extract()?;
        let entries: Option<f64> = t.get_item(6)?.extract()?;
        let with_flows: bool = t.get_item(7)?.extract()?;
        convert::parse_write_histogram(
            &cls, &hname, &htitle, axes, contents, sumw2, entries, with_flows, None, None, None,
            None,
        )
    };
    let passed = parse_h(passed_args)?;
    let total = parse_h(total_args)?;
    let mut eff = Efficiency::new(name, title, passed, total);
    eff.statistic = convert::parse_efficiency_statistic(statistic)?;
    if let Some(cl) = confidence_level {
        eff.confidence_level = cl;
    }
    if let Some(a) = beta_alpha {
        eff.beta_alpha = a;
    }
    if let Some(b) = beta_beta {
        eff.beta_beta = b;
    }
    if let Some(bp) = beta_bin_parameters {
        eff.beta_bin_parameters = bp;
    }
    if let Some(w) = weight {
        eff.weight = w;
    }
    eff.uses_weights = uses_weights;
    eff.is_bayesian = is_bayesian;
    eff.posterior_mode = posterior_mode;
    eff.shortest_interval = shortest_interval;
    eff.uses_bin_prior = uses_bin_prior;
    Ok(eff)
}

fn build_convert_options(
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
) -> PyResult<ConvertOptions> {
    let comp = convert::parse_compression_with_default(compression, level, "zstd")?;
    let mut opts = ConvertOptions::default()
        .with_compression(comp)
        .with_cluster_entries(cluster_entries)
        .with_batch_entries(batch_entries)
        .with_checksums(checksums)
        .with_jagged_container(convert::parse_jagged_container(jagged_container)?)
        .with_unsupported_policy(convert::parse_unsupported_policy(unsupported_policy)?);
    if let Some(ps) = page_size {
        opts = opts.with_page_size(ps);
    }
    if let Some(brs) = branches {
        opts = opts.with_branches(brs);
    }
    if let Some(desc) = description {
        opts = opts.with_description(desc);
    }
    Ok(opts)
}

fn next_tree_batch(iter: &Py<PyIterator>) -> PyResult<Option<Vec<Column>>> {
    Python::attach(|py| {
        let mut bound = iter.bind(py).clone();
        match bound.next() {
            None => Ok(None),
            Some(Err(e)) => Err(e),
            Some(Ok(batch_obj)) => {
                let cols: Vec<Column> = batch_obj
                    .try_iter()?
                    .map(|c| convert::py_to_column(&c?))
                    .collect::<PyResult<_>>()?;
                Ok(Some(cols))
            }
        }
    })
}

fn next_rntuple_batch(iter: &Py<PyIterator>) -> PyResult<Option<Vec<FieldData>>> {
    Python::attach(|py| {
        let mut bound = iter.bind(py).clone();
        match bound.next() {
            None => Ok(None),
            Some(Err(e)) => Err(e),
            Some(Ok(batch_obj)) => {
                let cols: Vec<FieldData> = batch_obj
                    .try_iter()?
                    .map(|c| convert::py_to_field_data(&c?))
                    .collect::<PyResult<_>>()?;
                Ok(Some(cols))
            }
        }
    })
}

#[pyclass(name = "_FileWriter")]
pub struct PyFileWriter {
    inner: Option<FileWriter<BufWriter<File>>>,
}

impl PyFileWriter {
    fn with_writer<F, R>(&mut self, py: Python<'_>, f: F) -> PyResult<R>
    where
        F: FnOnce(&mut FileWriter<BufWriter<File>>) -> Result<R, WriteError> + Send,
        R: Send,
    {
        let mut fw = self
            .inner
            .take()
            .ok_or_else(|| PyValueError::new_err("FileWriter is already finished/closed"))?;
        let (fw, res) = py.detach(move || {
            let res = f(&mut fw);
            (fw, res)
        });
        self.inner = Some(fw);
        res.map_err(map_write_err)
    }
}

#[pymethods]
impl PyFileWriter {
    #[new]
    #[pyo3(signature = (path, compression="lz4", level=None, basket_size=None, large_file_threshold=None, time=None))]
    fn create(
        py: Python<'_>,
        path: String,
        compression: Option<&str>,
        level: Option<u32>,
        basket_size: Option<usize>,
        large_file_threshold: Option<u64>,
        time: Option<u64>,
    ) -> PyResult<Self> {
        let opts =
            convert::build_options(compression, level, basket_size, large_file_threshold, time)?;
        let p = path.clone();
        let fw = py
            .detach(move || FileWriter::create(&p, &opts))
            .map_err(|e| map_write_err_with_path(e, Some(&path)))?;
        Ok(PyFileWriter { inner: Some(fw) })
    }

    fn mkdir(&mut self, py: Python<'_>, path: String) -> PyResult<()> {
        self.with_writer(py, move |fw| fw.mkdir(&path))
    }

    #[pyo3(signature = (dir, class_name, name, title, axes, contents, sumw2=None, entries=None, with_flows=false, x_title=None, y_title=None, z_title=None, labels=None))]
    fn write_histogram(
        &mut self,
        py: Python<'_>,
        dir: String,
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
        labels: Option<[Vec<(usize, String)>; 3]>,
    ) -> PyResult<()> {
        let h = convert::parse_write_histogram(
            class_name, name, title, axes, contents, sumw2, entries, with_flows, x_title, y_title,
            z_title, labels,
        )?;
        self.with_writer(py, move |fw| fw.add_histogram(&dir, &h))
    }

    #[pyo3(signature = (dir, name, title, axes, contents, sumw2, bin_entries, bin_sumw2=None, error_mode=None, min=None, max=None, entries=None, x_title=None, y_title=None, z_title=None, labels=None))]
    fn write_profile(
        &mut self,
        py: Python<'_>,
        dir: String,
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
        labels: Option<[Vec<(usize, String)>; 3]>,
    ) -> PyResult<()> {
        let p = convert::parse_write_profile(
            name,
            title,
            axes,
            contents,
            sumw2,
            bin_entries,
            bin_sumw2,
            error_mode,
            min,
            max,
            entries,
            x_title,
            y_title,
            z_title,
            labels,
        )?;
        self.with_writer(py, move |fw| fw.add_profile(&dir, &p))
    }

    #[pyo3(signature = (dir, name, title, x, y, ex_low=None, ex_high=None, ey_low=None, ey_high=None))]
    fn write_graph(
        &mut self,
        py: Python<'_>,
        dir: String,
        name: &str,
        title: &str,
        x: Vec<f64>,
        y: Vec<f64>,
        ex_low: Option<Vec<f64>>,
        ex_high: Option<Vec<f64>>,
        ey_low: Option<Vec<f64>>,
        ey_high: Option<Vec<f64>>,
    ) -> PyResult<()> {
        let g = build_graph_from_py(name, title, x, y, ex_low, ex_high, ey_low, ey_high)?;
        self.with_writer(py, move |fw| fw.add_graph(&dir, &g))
    }

    #[pyo3(signature = (dir, name, title, passed, total, statistic="ClopperPearson", confidence_level=None, beta_alpha=None, beta_beta=None, beta_bin_parameters=None, weight=None, uses_weights=false, is_bayesian=false, posterior_mode=false, shortest_interval=false, uses_bin_prior=false))]
    fn write_efficiency(
        &mut self,
        py: Python<'_>,
        dir: String,
        name: &str,
        title: &str,
        passed: &Bound<'_, PyTuple>,
        total: &Bound<'_, PyTuple>,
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
        let eff = build_efficiency_from_py(
            name,
            title,
            passed,
            total,
            statistic,
            confidence_level,
            beta_alpha,
            beta_beta,
            beta_bin_parameters,
            weight,
            uses_weights,
            is_bayesian,
            posterior_mode,
            shortest_interval,
            uses_bin_prior,
        )?;
        self.with_writer(py, move |fw| fw.add_efficiency(&dir, &eff))
    }

    fn write_parameter(
        &mut self,
        py: Python<'_>,
        dir: String,
        name: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let p = parse_parameter(name, value)?;
        self.with_writer(py, move |fw| fw.add_parameter(&dir, &p))
    }

    fn write_obj_string(
        &mut self,
        py: Python<'_>,
        dir: String,
        name: String,
        value: String,
    ) -> PyResult<()> {
        self.with_writer(py, move |fw| {
            fw.add_obj_string(&dir, &name, &ObjString::new(&value))
        })
    }

    fn write_named(
        &mut self,
        py: Python<'_>,
        dir: String,
        name: String,
        title: String,
    ) -> PyResult<()> {
        self.with_writer(py, move |fw| fw.add_named(&dir, &Named::new(&name, &title)))
    }

    #[pyo3(signature = (dir, name, columns, title=""))]
    fn write_tree(
        &mut self,
        py: Python<'_>,
        dir: String,
        name: &str,
        columns: Vec<(String, Bound<'_, PyAny>)>,
        title: &str,
    ) -> PyResult<()> {
        let cols: Vec<(String, Column)> = columns
            .into_iter()
            .map(|(n, obj)| Ok((n, convert::py_to_column(&obj)?)))
            .collect::<PyResult<_>>()?;
        let mut tree = Tree::new(name, cols);
        tree.title = title.to_string();
        self.with_writer(py, move |fw| fw.add_tree(&dir, &tree))
    }

    #[pyo3(signature = (dir, name, schema, batches, title=""))]
    fn write_tree_stream(
        &mut self,
        py: Python<'_>,
        dir: String,
        name: String,
        schema: Vec<(String, Bound<'_, PyAny>)>,
        batches: &Bound<'_, PyAny>,
        title: &str,
    ) -> PyResult<()> {
        let title = title.to_string();
        let specs: Vec<BranchSpec> = schema
            .into_iter()
            .map(|(n, obj)| convert::parse_branch_spec(n, &obj))
            .collect::<PyResult<_>>()?;
        let iter: Py<PyIterator> = batches.try_iter()?.unbind();
        let mut fw = self
            .inner
            .take()
            .ok_or_else(|| PyValueError::new_err("FileWriter is already finished/closed"))?;
        let (fw, iter, res) = py.detach(move || {
            let res: PyResult<()> = (|| {
                let mut tw = fw
                    .create_tree(&dir, &name, &title, specs)
                    .map_err(map_write_err)?;
                while let Some(cols) = next_tree_batch(&iter)? {
                    tw.fill_batch(&cols).map_err(map_write_err)?;
                }
                tw.finish().map_err(map_write_err)?;
                Ok(())
            })();
            (fw, iter, res)
        });
        drop(iter);
        self.inner = Some(fw);
        res
    }

    #[pyo3(signature = (dir, name, fields, batches, description=None, compression="zstd", level=None, page_size=None, cluster_entries=None, checksums=None))]
    fn write_rntuple_stream(
        &mut self,
        py: Python<'_>,
        dir: String,
        name: String,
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
        let iter: Py<PyIterator> = batches.try_iter()?.unbind();
        let mut fw = self
            .inner
            .take()
            .ok_or_else(|| PyValueError::new_err("FileWriter is already finished/closed"))?;
        let (fw, iter, res) = py.detach(move || {
            let res: PyResult<()> = (|| {
                let mut nt = fw
                    .create_rntuple(&dir, &name, schema, opts)
                    .map_err(map_write_err)?;
                while let Some(cols) = next_rntuple_batch(&iter)? {
                    nt.fill_batch(&cols).map_err(map_write_err)?;
                }
                nt.finish().map_err(map_write_err)?;
                Ok(())
            })();
            (fw, iter, res)
        });
        drop(iter);
        self.inner = Some(fw);
        res
    }

    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(fw) = self.inner.take() {
            py.detach(move || fw.finish()).map_err(map_write_err)?;
        }
        Ok(())
    }
}

#[pyclass(name = "_FileUpdater")]
pub struct PyFileUpdater {
    inner: Option<FileUpdater<File>>,
}

impl PyFileUpdater {
    fn with_updater<F, R>(&mut self, py: Python<'_>, f: F) -> PyResult<R>
    where
        F: FnOnce(&mut FileUpdater<File>) -> Result<R, WriteError> + Send,
        R: Send,
    {
        let mut upd = self
            .inner
            .take()
            .ok_or_else(|| PyValueError::new_err("FileUpdater is already finished/closed"))?;
        let (upd, res) = py.detach(move || {
            let res = f(&mut upd);
            (upd, res)
        });
        self.inner = Some(upd);
        res.map_err(map_write_err)
    }
}

#[pymethods]
impl PyFileUpdater {
    #[new]
    #[pyo3(signature = (path, compression="lz4", level=None, basket_size=None, large_file_threshold=None, time=None))]
    fn open(
        py: Python<'_>,
        path: String,
        compression: Option<&str>,
        level: Option<u32>,
        basket_size: Option<usize>,
        large_file_threshold: Option<u64>,
        time: Option<u64>,
    ) -> PyResult<Self> {
        let opts =
            convert::build_options(compression, level, basket_size, large_file_threshold, time)?;
        let p = path.clone();
        let upd = py
            .detach(move || FileUpdater::open(&p, &opts))
            .map_err(|e| map_write_err_with_path(e, Some(&path)))?;
        Ok(PyFileUpdater { inner: Some(upd) })
    }

    fn mkdir(&mut self, py: Python<'_>, path: String) -> PyResult<()> {
        self.with_updater(py, move |upd| upd.mkdir(&path))
    }

    #[pyo3(signature = (dir, class_name, name, title, axes, contents, sumw2=None, entries=None, with_flows=false, x_title=None, y_title=None, z_title=None, labels=None))]
    fn write_histogram(
        &mut self,
        py: Python<'_>,
        dir: String,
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
        labels: Option<[Vec<(usize, String)>; 3]>,
    ) -> PyResult<()> {
        let h = convert::parse_write_histogram(
            class_name, name, title, axes, contents, sumw2, entries, with_flows, x_title, y_title,
            z_title, labels,
        )?;
        self.with_updater(py, move |upd| upd.add_histogram(&dir, &h))
    }

    #[pyo3(signature = (dir, name, title, axes, contents, sumw2, bin_entries, bin_sumw2=None, error_mode=None, min=None, max=None, entries=None, x_title=None, y_title=None, z_title=None, labels=None))]
    fn write_profile(
        &mut self,
        py: Python<'_>,
        dir: String,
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
        labels: Option<[Vec<(usize, String)>; 3]>,
    ) -> PyResult<()> {
        let p = convert::parse_write_profile(
            name,
            title,
            axes,
            contents,
            sumw2,
            bin_entries,
            bin_sumw2,
            error_mode,
            min,
            max,
            entries,
            x_title,
            y_title,
            z_title,
            labels,
        )?;
        self.with_updater(py, move |upd| upd.add_profile(&dir, &p))
    }

    #[pyo3(signature = (dir, name, title, x, y, ex_low=None, ex_high=None, ey_low=None, ey_high=None))]
    fn write_graph(
        &mut self,
        py: Python<'_>,
        dir: String,
        name: &str,
        title: &str,
        x: Vec<f64>,
        y: Vec<f64>,
        ex_low: Option<Vec<f64>>,
        ex_high: Option<Vec<f64>>,
        ey_low: Option<Vec<f64>>,
        ey_high: Option<Vec<f64>>,
    ) -> PyResult<()> {
        let g = build_graph_from_py(name, title, x, y, ex_low, ex_high, ey_low, ey_high)?;
        self.with_updater(py, move |upd| upd.add_graph(&dir, &g))
    }

    #[pyo3(signature = (dir, name, title, passed, total, statistic="ClopperPearson", confidence_level=None, beta_alpha=None, beta_beta=None, beta_bin_parameters=None, weight=None, uses_weights=false, is_bayesian=false, posterior_mode=false, shortest_interval=false, uses_bin_prior=false))]
    fn write_efficiency(
        &mut self,
        py: Python<'_>,
        dir: String,
        name: &str,
        title: &str,
        passed: &Bound<'_, PyTuple>,
        total: &Bound<'_, PyTuple>,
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
        let eff = build_efficiency_from_py(
            name,
            title,
            passed,
            total,
            statistic,
            confidence_level,
            beta_alpha,
            beta_beta,
            beta_bin_parameters,
            weight,
            uses_weights,
            is_bayesian,
            posterior_mode,
            shortest_interval,
            uses_bin_prior,
        )?;
        self.with_updater(py, move |upd| upd.add_efficiency(&dir, &eff))
    }

    fn write_parameter(
        &mut self,
        py: Python<'_>,
        dir: String,
        name: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let p = parse_parameter(name, value)?;
        self.with_updater(py, move |upd| upd.add_parameter(&dir, &p))
    }

    fn write_obj_string(
        &mut self,
        py: Python<'_>,
        dir: String,
        name: String,
        value: String,
    ) -> PyResult<()> {
        self.with_updater(py, move |upd| {
            upd.add_obj_string(&dir, &name, &ObjString::new(&value))
        })
    }

    fn write_named(
        &mut self,
        py: Python<'_>,
        dir: String,
        name: String,
        title: String,
    ) -> PyResult<()> {
        self.with_updater(py, move |upd| {
            upd.add_named(&dir, &Named::new(&name, &title))
        })
    }

    #[pyo3(signature = (dir, name, columns, title=""))]
    fn write_tree(
        &mut self,
        py: Python<'_>,
        dir: String,
        name: &str,
        columns: Vec<(String, Bound<'_, PyAny>)>,
        title: &str,
    ) -> PyResult<()> {
        let cols: Vec<(String, Column)> = columns
            .into_iter()
            .map(|(n, obj)| Ok((n, convert::py_to_column(&obj)?)))
            .collect::<PyResult<_>>()?;
        let mut tree = Tree::new(name, cols);
        tree.title = title.to_string();
        self.with_updater(py, move |upd| upd.add_tree(&dir, &tree))
    }

    #[pyo3(signature = (dir, name, schema, batches, title=""))]
    fn write_tree_stream(
        &mut self,
        py: Python<'_>,
        dir: String,
        name: String,
        schema: Vec<(String, Bound<'_, PyAny>)>,
        batches: &Bound<'_, PyAny>,
        title: &str,
    ) -> PyResult<()> {
        let title = title.to_string();
        let specs: Vec<BranchSpec> = schema
            .into_iter()
            .map(|(n, obj)| convert::parse_branch_spec(n, &obj))
            .collect::<PyResult<_>>()?;
        let iter: Py<PyIterator> = batches.try_iter()?.unbind();
        let mut upd = self
            .inner
            .take()
            .ok_or_else(|| PyValueError::new_err("FileUpdater is already finished/closed"))?;
        let (upd, iter, res) = py.detach(move || {
            let res: PyResult<()> = (|| {
                let mut tw = upd
                    .create_tree(&dir, &name, &title, specs)
                    .map_err(map_write_err)?;
                while let Some(cols) = next_tree_batch(&iter)? {
                    tw.fill_batch(&cols).map_err(map_write_err)?;
                }
                tw.finish().map_err(map_write_err)?;
                Ok(())
            })();
            (upd, iter, res)
        });
        drop(iter);
        self.inner = Some(upd);
        res
    }

    #[pyo3(signature = (dir, name, fields, batches, description=None, compression="zstd", level=None, page_size=None, cluster_entries=None, checksums=None))]
    fn write_rntuple_stream(
        &mut self,
        py: Python<'_>,
        dir: String,
        name: String,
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
        let iter: Py<PyIterator> = batches.try_iter()?.unbind();
        let mut upd = self
            .inner
            .take()
            .ok_or_else(|| PyValueError::new_err("FileUpdater is already finished/closed"))?;
        let (upd, iter, res) = py.detach(move || {
            let res: PyResult<()> = (|| {
                let mut nt = upd
                    .create_rntuple(&dir, &name, schema, opts)
                    .map_err(map_write_err)?;
                while let Some(cols) = next_rntuple_batch(&iter)? {
                    nt.fill_batch(&cols).map_err(map_write_err)?;
                }
                nt.finish().map_err(map_write_err)?;
                Ok(())
            })();
            (upd, iter, res)
        });
        drop(iter);
        self.inner = Some(upd);
        res
    }

    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(upd) = self.inner.take() {
            py.detach(move || upd.finish()).map_err(map_write_err)?;
        }
        Ok(())
    }
}

#[pyclass(name = "_RNTupleWriter")]
pub struct PyRNTupleWriter {
    inner: Option<RNTupleFileWriter<BufWriter<File>>>,
    specs: Vec<FieldSpec>,
}

impl PyRNTupleWriter {
    fn with_writer<F, R>(&mut self, py: Python<'_>, f: F) -> PyResult<R>
    where
        F: FnOnce(&mut RNTupleFileWriter<BufWriter<File>>) -> Result<R, WriteError> + Send,
        R: Send,
    {
        let mut w = self
            .inner
            .take()
            .ok_or_else(|| PyValueError::new_err("RNTupleWriter is already finished/closed"))?;
        let (w, res) = py.detach(move || {
            let res = f(&mut w);
            (w, res)
        });
        self.inner = Some(w);
        res.map_err(map_write_err)
    }
}

#[pymethods]
impl PyRNTupleWriter {
    #[new]
    #[pyo3(signature = (path, name, fields, description=None, compression="zstd", level=None, page_size=None, cluster_entries=None, checksums=None))]
    fn create(
        py: Python<'_>,
        path: String,
        name: String,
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
        let p = path.clone();
        let writer = py
            .detach(move || RNTupleFileWriter::create(&p, &name, schema, opts))
            .map_err(|e| map_write_err_with_path(e, Some(&path)))?;
        Ok(PyRNTupleWriter {
            inner: Some(writer),
            specs,
        })
    }

    #[getter]
    fn entries(&self) -> u64 {
        self.inner.as_ref().map_or(0, RNTupleFileWriter::entries)
    }

    fn fill(&mut self, py: Python<'_>, values: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
        if values.len() != self.specs.len() {
            return Err(PyValueError::new_err(format!(
                "expected {} field values, got {}",
                self.specs.len(),
                values.len()
            )));
        }
        let converted: Vec<_> = values
            .iter()
            .zip(self.specs.iter())
            .map(|(v, s)| convert::py_to_entry_value(v, s))
            .collect::<PyResult<_>>()?;
        self.with_writer(py, move |w| w.fill(&converted))
    }

    fn fill_batch(&mut self, py: Python<'_>, columns: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
        let cols: Vec<_> = columns
            .iter()
            .map(convert::py_to_field_data)
            .collect::<PyResult<_>>()?;
        self.with_writer(py, move |w| w.fill_batch(&cols))
    }

    fn commit_cluster(&mut self, py: Python<'_>) -> PyResult<()> {
        self.with_writer(py, move |w| w.commit_cluster())
    }

    fn commit_cluster_group(&mut self, py: Python<'_>) -> PyResult<()> {
        self.with_writer(py, move |w| w.commit_cluster_group())
    }

    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(w) = self.inner.take() {
            py.detach(move || w.finish()).map_err(map_write_err)?;
        }
        Ok(())
    }
}

#[pyfunction]
#[pyo3(signature = (inputs, output, compression="lz4", level=None, metadata_conflict="keep_first", fast_tree_copy=true, basket_size=None, large_file_threshold=None, tree_batch_entries=None, time=None, unsupported_policy="error", storage_options=None))]
#[allow(clippy::too_many_arguments)]
fn merge_files<'py>(
    py: Python<'py>,
    inputs: Vec<String>,
    output: String,
    compression: Option<&str>,
    level: Option<u32>,
    metadata_conflict: &str,
    fast_tree_copy: bool,
    basket_size: Option<usize>,
    large_file_threshold: Option<u64>,
    tree_batch_entries: Option<usize>,
    time: Option<u64>,
    unsupported_policy: &str,
    storage_options: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<Py<PyAny>> {
    let comp = convert::parse_compression_with_default(compression, level, "lz4")?;
    let mut opts = MergeOptions::new()
        .with_compression(comp)
        .with_metadata_conflict(convert::parse_metadata_conflict(metadata_conflict)?)
        .with_unsupported_policy(convert::parse_unsupported_object_policy(
            unsupported_policy,
        )?)
        .with_fast_tree_copy(fast_tree_copy);
    if let Some(bs) = basket_size {
        opts = opts.with_basket_size(bs);
    }
    if let Some(th) = large_file_threshold {
        opts = opts.with_large_file_threshold(th);
    }
    if let Some(be) = tree_batch_entries {
        opts = opts.with_tree_batch_entries(be);
    }
    if let Some(t) = time {
        opts = opts.with_time(t);
    }
    let remote = crate::source::parse_remote_options(storage_options)?;
    let report = py
        .detach(move || hep_root::merge_files_with_remote(&inputs, &output, &opts, &remote))
        .map_err(map_err)?;
    convert::merge_report_to_dict(py, report)
}

#[pyfunction]
#[pyo3(signature = (input, tree_path, output, ntuple_name=None, compression="zstd", level=None, cluster_entries=65536, page_size=None, batch_entries=65536, checksums=true, branches=None, jagged_container="vector", unsupported_policy="error", description=None, storage_options=None))]
fn tree_to_rntuple_file<'py>(
    py: Python<'py>,
    input: String,
    tree_path: String,
    output: String,
    ntuple_name: Option<String>,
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
    storage_options: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<Py<PyAny>> {
    let opts = build_convert_options(
        compression,
        level,
        cluster_entries,
        page_size,
        batch_entries,
        checksums,
        branches,
        jagged_container,
        unsupported_policy,
        description,
    )?;
    let remote = crate::source::parse_remote_options(storage_options)?;
    let report = py
        .detach(move || {
            hep_root::tree_to_rntuple_file_with_remote(
                &input,
                &tree_path,
                &output,
                ntuple_name.as_deref(),
                &opts,
                &remote,
            )
        })
        .map_err(map_err)?;
    convert::convert_report_to_dict(py, report)
}

#[pyfunction]
#[pyo3(signature = (inputs, tree_path, output, ntuple_name=None, compression="zstd", level=None, cluster_entries=65536, page_size=None, batch_entries=65536, checksums=true, branches=None, jagged_container="vector", unsupported_policy="error", description=None, storage_options=None))]
fn chain_to_rntuple_file<'py>(
    py: Python<'py>,
    inputs: Vec<String>,
    tree_path: String,
    output: String,
    ntuple_name: Option<String>,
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
    storage_options: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<Py<PyAny>> {
    let opts = build_convert_options(
        compression,
        level,
        cluster_entries,
        page_size,
        batch_entries,
        checksums,
        branches,
        jagged_container,
        unsupported_policy,
        description,
    )?;
    let remote = crate::source::parse_remote_options(storage_options)?;
    let report = py
        .detach(move || {
            hep_root::chain_to_rntuple_file_with_remote(
                &inputs,
                &tree_path,
                &output,
                ntuple_name.as_deref(),
                &opts,
                &remote,
            )
        })
        .map_err(map_err)?;
    convert::convert_report_to_dict(py, report)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFileWriter>()?;
    m.add_class::<PyFileUpdater>()?;
    m.add_class::<PyRNTupleWriter>()?;
    m.add_function(wrap_pyfunction!(merge_files, m)?)?;
    m.add_function(wrap_pyfunction!(tree_to_rntuple_file, m)?)?;
    m.add_function(wrap_pyfunction!(chain_to_rntuple_file, m)?)?;
    Ok(())
}
