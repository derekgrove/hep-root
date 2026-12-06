//! PyO3 bindings for writing ROOT files (`FileWriter`), updating existing ROOT files in place
//! (`FileUpdater`), and writing Format 1.0 `ROOT::RNTuple`s (`RNTupleFileWriter` + streaming
//! `FileWriter`/`FileUpdater` methods).

use std::fs::File;
use std::io::BufWriter;

use hep_root::rntuple::{FieldSpec, RNTupleFileWriter, RNTupleWriteOptions};
use hep_root::write::{
    BranchSpec, Column, Efficiency, FileUpdater, FileWriter, Graph, ObjString, Parameter, Profile, Tree,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyTuple};

use crate::convert;
use crate::map_write_err;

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
        Err(PyTypeError::new_err("TParameter value must be bool, int, or float"))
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
    if compression.is_some() || level.is_some() {
        opts.compression = convert::parse_compression(compression, level)?;
    }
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
        convert::parse_write_histogram(&cls, &hname, &htitle, axes, contents, sumw2, entries, with_flows, None, None, None, None)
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

#[pyclass(name = "_FileWriter")]
pub struct PyFileWriter {
    inner: Option<FileWriter<BufWriter<File>>>,
}

impl PyFileWriter {
    fn writer_mut(&mut self) -> PyResult<&mut FileWriter<BufWriter<File>>> {
        self.inner
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("FileWriter is already finished/closed"))
    }
}

#[pymethods]
impl PyFileWriter {
    #[new]
    #[pyo3(signature = (path, compression="lz4", level=None, basket_size=None, large_file_threshold=None, time=None))]
    fn create(
        path: &str,
        compression: Option<&str>,
        level: Option<u32>,
        basket_size: Option<usize>,
        large_file_threshold: Option<u64>,
        time: Option<u64>,
    ) -> PyResult<Self> {
        let opts = convert::build_options(compression, level, basket_size, large_file_threshold, time)?;
        let fw = FileWriter::create(path, &opts).map_err(map_write_err)?;
        Ok(PyFileWriter { inner: Some(fw) })
    }

    fn mkdir(&mut self, path: &str) -> PyResult<()> {
        self.writer_mut()?.mkdir(path).map_err(map_write_err)
    }

    #[pyo3(signature = (dir, class_name, name, title, axes, contents, sumw2=None, entries=None, with_flows=false, x_title=None, y_title=None, z_title=None, labels=None))]
    fn write_histogram(
        &mut self,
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
        labels: Option<[Vec<(usize, String)>; 3]>,
    ) -> PyResult<()> {
        let h = convert::parse_write_histogram(
            class_name, name, title, axes, contents, sumw2, entries, with_flows, x_title, y_title, z_title, labels,
        )?;
        self.writer_mut()?.add_histogram(dir, &h).map_err(map_write_err)
    }

    #[pyo3(signature = (dir, name, title, axis, contents, sumw2, bin_entries, bin_sumw2=None))]
    fn write_profile(
        &mut self,
        dir: &str,
        name: &str,
        title: &str,
        axis: Bound<'_, PyAny>,
        contents: Vec<f64>,
        sumw2: Vec<f64>,
        bin_entries: Vec<f64>,
        bin_sumw2: Option<Vec<f64>>,
    ) -> PyResult<()> {
        let ax = convert::parse_write_axis(&axis)?;
        let mut p = Profile::new(name, title, ax);
        p.histogram.contents = contents;
        p.histogram.sumw2 = sumw2;
        p.bin_entries = bin_entries;
        if let Some(bs2) = bin_sumw2 {
            p.bin_sumw2 = bs2;
        }
        self.writer_mut()?.add_profile(dir, &p).map_err(map_write_err)
    }

    #[pyo3(signature = (dir, name, title, x, y, ex_low=None, ex_high=None, ey_low=None, ey_high=None))]
    fn write_graph(
        &mut self,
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
        let g = match (ex_low, ex_high, ey_low, ey_high) {
            (None, None, None, None) => Graph::new(name, title, x, y),
            (Some(exl), None, Some(eyl), None) => Graph::with_errors(name, title, x, y, exl, eyl),
            (Some(exl), Some(exh), Some(eyl), Some(eyh)) => Graph::with_asymmetric_errors(name, title, x, y, exl, exh, eyl, eyh),
            _ => return Err(PyValueError::new_err("provide either no errors, (ex_low, ey_low), or all four error arrays")),
        };
        self.writer_mut()?.add_graph(dir, &g).map_err(map_write_err)
    }

    #[pyo3(signature = (dir, name, title, passed, total, statistic="ClopperPearson", confidence_level=None, beta_alpha=None, beta_beta=None, beta_bin_parameters=None, weight=None, uses_weights=false, is_bayesian=false, posterior_mode=false, shortest_interval=false, uses_bin_prior=false))]
    fn write_efficiency(
        &mut self,
        dir: &str,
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
        self.writer_mut()?.add_efficiency(dir, &eff).map_err(map_write_err)
    }

    fn write_parameter(&mut self, dir: &str, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let p = parse_parameter(name, value)?;
        self.writer_mut()?.add_parameter(dir, &p).map_err(map_write_err)
    }

    fn write_obj_string(&mut self, dir: &str, name: &str, value: &str) -> PyResult<()> {
        self.writer_mut()?.add_obj_string(dir, name, &ObjString::new(value)).map_err(map_write_err)
    }

    #[pyo3(signature = (dir, name, columns, title=""))]
    fn write_tree(
        &mut self,
        dir: &str,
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
        self.writer_mut()?.add_tree(dir, &tree).map_err(map_write_err)
    }

    #[pyo3(signature = (dir, name, schema, batches, title=""))]
    fn write_tree_stream(
        &mut self,
        dir: &str,
        name: &str,
        schema: Vec<(String, Bound<'_, PyAny>)>,
        batches: &Bound<'_, PyAny>,
        title: &str,
    ) -> PyResult<()> {
        let specs: Vec<BranchSpec> = schema
            .into_iter()
            .map(|(n, obj)| convert::parse_branch_spec(n, &obj))
            .collect::<PyResult<_>>()?;
        let fw = self.writer_mut()?;
        let mut tw = fw.create_tree(dir, name, title, specs).map_err(map_write_err)?;
        for batch_obj in batches.try_iter()? {
            let batch_obj = batch_obj?;
            let cols: Vec<Column> = batch_obj
                .try_iter()?
                .map(|c| convert::py_to_column(&c?))
                .collect::<PyResult<_>>()?;
            tw.fill_batch(&cols).map_err(map_write_err)?;
        }
        tw.finish().map_err(map_write_err)
    }

    #[pyo3(signature = (dir, name, fields, batches, description=None, compression=None, level=None, page_size=None, cluster_entries=None, checksums=None))]
    fn write_rntuple_stream(
        &mut self,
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
        let opts = build_rntuple_options(compression, level, page_size, cluster_entries, checksums)?;
        let fw = self.writer_mut()?;
        let mut nt = fw.create_rntuple(dir, name, schema, opts).map_err(map_write_err)?;
        for batch_obj in batches.try_iter()? {
            let batch_obj = batch_obj?;
            let cols: Vec<_> = batch_obj
                .try_iter()?
                .map(|c| convert::py_to_field_data(&c?))
                .collect::<PyResult<_>>()?;
            nt.fill_batch(&cols).map_err(map_write_err)?;
        }
        nt.finish().map_err(map_write_err)
    }

    fn finish(&mut self) -> PyResult<()> {
        if let Some(fw) = self.inner.take() {
            fw.finish().map_err(map_write_err)?;
        }
        Ok(())
    }
}

#[pyclass(name = "_FileUpdater")]
pub struct PyFileUpdater {
    inner: Option<FileUpdater<File>>,
}

impl PyFileUpdater {
    fn updater_mut(&mut self) -> PyResult<&mut FileUpdater<File>> {
        self.inner
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("FileUpdater is already finished/closed"))
    }
}

#[pymethods]
impl PyFileUpdater {
    #[new]
    #[pyo3(signature = (path, compression="lz4", level=None, basket_size=None, large_file_threshold=None, time=None))]
    fn open(
        path: &str,
        compression: Option<&str>,
        level: Option<u32>,
        basket_size: Option<usize>,
        large_file_threshold: Option<u64>,
        time: Option<u64>,
    ) -> PyResult<Self> {
        let opts = convert::build_options(compression, level, basket_size, large_file_threshold, time)?;
        let upd = FileUpdater::open(path, &opts).map_err(map_write_err)?;
        Ok(PyFileUpdater { inner: Some(upd) })
    }

    fn mkdir(&mut self, path: &str) -> PyResult<()> {
        self.updater_mut()?.mkdir(path).map_err(map_write_err)
    }

    #[pyo3(signature = (dir, class_name, name, title, axes, contents, sumw2=None, entries=None, with_flows=false, x_title=None, y_title=None, z_title=None, labels=None))]
    fn write_histogram(
        &mut self,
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
        labels: Option<[Vec<(usize, String)>; 3]>,
    ) -> PyResult<()> {
        let h = convert::parse_write_histogram(
            class_name, name, title, axes, contents, sumw2, entries, with_flows, x_title, y_title, z_title, labels,
        )?;
        self.updater_mut()?.add_histogram(dir, &h).map_err(map_write_err)
    }

    #[pyo3(signature = (dir, name, title, passed, total, statistic="ClopperPearson", confidence_level=None, beta_alpha=None, beta_beta=None, beta_bin_parameters=None, weight=None, uses_weights=false, is_bayesian=false, posterior_mode=false, shortest_interval=false, uses_bin_prior=false))]
    fn write_efficiency(
        &mut self,
        dir: &str,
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
        self.updater_mut()?.add_efficiency(dir, &eff).map_err(map_write_err)
    }

    fn write_parameter(&mut self, dir: &str, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let p = parse_parameter(name, value)?;
        self.updater_mut()?.add_parameter(dir, &p).map_err(map_write_err)
    }

    fn write_obj_string(&mut self, dir: &str, name: &str, value: &str) -> PyResult<()> {
        self.updater_mut()?.add_obj_string(dir, name, &ObjString::new(value)).map_err(map_write_err)
    }

    #[pyo3(signature = (dir, name, columns, title=""))]
    fn write_tree(
        &mut self,
        dir: &str,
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
        self.updater_mut()?.add_tree(dir, &tree).map_err(map_write_err)
    }

    #[pyo3(signature = (dir, name, schema, batches, title=""))]
    fn write_tree_stream(
        &mut self,
        dir: &str,
        name: &str,
        schema: Vec<(String, Bound<'_, PyAny>)>,
        batches: &Bound<'_, PyAny>,
        title: &str,
    ) -> PyResult<()> {
        let specs: Vec<BranchSpec> = schema
            .into_iter()
            .map(|(n, obj)| convert::parse_branch_spec(n, &obj))
            .collect::<PyResult<_>>()?;
        let upd = self.updater_mut()?;
        let mut tw = upd.create_tree(dir, name, title, specs).map_err(map_write_err)?;
        for batch_obj in batches.try_iter()? {
            let batch_obj = batch_obj?;
            let cols: Vec<Column> = batch_obj
                .try_iter()?
                .map(|c| convert::py_to_column(&c?))
                .collect::<PyResult<_>>()?;
            tw.fill_batch(&cols).map_err(map_write_err)?;
        }
        tw.finish().map_err(map_write_err)
    }

    #[pyo3(signature = (dir, name, fields, batches, description=None, compression=None, level=None, page_size=None, cluster_entries=None, checksums=None))]
    fn write_rntuple_stream(
        &mut self,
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
        let opts = build_rntuple_options(compression, level, page_size, cluster_entries, checksums)?;
        let upd = self.updater_mut()?;
        let mut nt = upd.create_rntuple(dir, name, schema, opts).map_err(map_write_err)?;
        for batch_obj in batches.try_iter()? {
            let batch_obj = batch_obj?;
            let cols: Vec<_> = batch_obj
                .try_iter()?
                .map(|c| convert::py_to_field_data(&c?))
                .collect::<PyResult<_>>()?;
            nt.fill_batch(&cols).map_err(map_write_err)?;
        }
        nt.finish().map_err(map_write_err)
    }

    fn finish(&mut self) -> PyResult<()> {
        if let Some(upd) = self.inner.take() {
            upd.finish().map_err(map_write_err)?;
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
    fn writer_mut(&mut self) -> PyResult<&mut RNTupleFileWriter<BufWriter<File>>> {
        self.inner
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("RNTupleWriter is already finished/closed"))
    }
}

#[pymethods]
impl PyRNTupleWriter {
    #[new]
    #[pyo3(signature = (path, name, fields, description=None, compression="zstd", level=None, page_size=None, cluster_entries=None, checksums=None))]
    fn create(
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
        let opts = build_rntuple_options(compression, level, page_size, cluster_entries, checksums)?;
        let writer = RNTupleFileWriter::create(path, name, schema, opts).map_err(map_write_err)?;
        Ok(PyRNTupleWriter { inner: Some(writer), specs })
    }

    #[getter]
    fn entries(&self) -> u64 {
        self.inner.as_ref().map_or(0, RNTupleFileWriter::entries)
    }

    fn fill(&mut self, values: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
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
        self.writer_mut()?.fill(&converted).map_err(map_write_err)
    }

    fn fill_batch(&mut self, columns: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
        let cols: Vec<_> = columns.iter().map(convert::py_to_field_data).collect::<PyResult<_>>()?;
        self.writer_mut()?.fill_batch(&cols).map_err(map_write_err)
    }

    fn commit_cluster(&mut self) -> PyResult<()> {
        self.writer_mut()?.commit_cluster().map_err(map_write_err)
    }

    fn commit_cluster_group(&mut self) -> PyResult<()> {
        self.writer_mut()?.commit_cluster_group().map_err(map_write_err)
    }

    fn finish(&mut self) -> PyResult<()> {
        if let Some(w) = self.inner.take() {
            w.finish().map_err(map_write_err)?;
        }
        Ok(())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFileWriter>()?;
    m.add_class::<PyFileUpdater>()?;
    m.add_class::<PyRNTupleWriter>()?;
    Ok(())
}
