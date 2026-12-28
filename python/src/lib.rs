#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::type_complexity)]
//! Native PyO3 extension module `_hep_root` for the Python `hep-root` package.
//!
//! All file I/O, decompression, tree/RNTuple decoding, and RooFit/object parsing release the
//! Python GIL (`py.detach(...)`). Contiguous numeric columns are transferred to NumPy with zero
//! extra copy (`Vec<T>::into_pyarray`), enabling zero-copy handoff into PyArrow, Awkward Array,
//! and Polars.

mod convert;
mod read;
mod source;
mod write;

use hep_root::{write::WriteError, Error};
use pyo3::exceptions::{PyIndexError, PyKeyError, PyNotImplementedError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

#[cfg(unix)]
fn extract_os_error(e: &std::io::Error) -> Option<(i32, String)> {
    let msg = e.to_string();
    if let Some(code) = e.raw_os_error() {
        let suffix = format!(" (os error {code})");
        let strerror = msg.strip_suffix(&suffix).unwrap_or(&msg).to_string();
        return Some((code, strerror));
    }
    // Core write/update/rntuple helpers wrap `io::Error` via
    // `io::Error::new(e.kind(), format!("{path}: {e}"))`, preserving `(os error N)` in Display.
    if let Some(rest) = msg.strip_suffix(')') {
        if let Some(idx) = rest.rfind(" (os error ") {
            if let Ok(code) = rest[idx + " (os error ".len()..].parse::<i32>() {
                return Some((code, rest[..idx].to_string()));
            }
        }
    }
    None
}

#[cfg(not(unix))]
fn extract_os_error(e: &std::io::Error) -> Option<(i32, String)> {
    use std::io::ErrorKind;
    // Standard C runtime errno values matching Python's `errno` module on Windows/non-Unix.
    let code = match e.kind() {
        ErrorKind::NotFound => 2,          // ENOENT
        ErrorKind::PermissionDenied => 13, // EACCES
        ErrorKind::AlreadyExists => 17,    // EEXIST
        ErrorKind::InvalidInput => 22,     // EINVAL
        ErrorKind::BrokenPipe => 32,       // EPIPE
        ErrorKind::Interrupted => 4,       // EINTR
        _ => return None,
    };
    Some((code, e.to_string()))
}

pub(crate) fn map_io_err(e: std::io::Error, filename: Option<&str>) -> PyErr {
    if e.get_ref().is_some_and(|r| r.is::<PyErr>()) {
        if let Some(inner) = e.into_inner() {
            if let Ok(py_err) = inner.downcast::<PyErr>() {
                return *py_err;
            }
        }
        return PyOSError::new_err("Python I/O error");
    }
    if let Some((code, mut strerror)) = extract_os_error(&e) {
        if let Some(path) = filename {
            let prefix = format!("{path}: ");
            if let Some(stripped) = strerror.strip_prefix(&prefix) {
                strerror = stripped.to_string();
            }
            return PyOSError::new_err((code, strerror, path.to_string()));
        }
        return PyOSError::new_err((code, strerror));
    }
    let py_err = PyErr::from(e);
    if let Some(path) = filename {
        Python::attach(|py| {
            let _ = py_err.value(py).setattr("filename", path);
        });
    }
    py_err
}

pub(crate) fn map_err_with_path(err: Error, filename: Option<&str>) -> PyErr {
    match err {
        Error::Io(e) => map_io_err(e, filename),
        Error::Remote(msg) => PyOSError::new_err(msg),
        Error::EntryOutOfRange { entry, entries } => PyIndexError::new_err(format!(
            "entry {entry} is outside the tree ({entries} entries)"
        )),
        Error::KeyNotFound(k) => PyKeyError::new_err(format!("key not found: {k}")),
        Error::BranchNotFound(b) => PyKeyError::new_err(format!("branch not found: {b}")),
        Error::Unsupported(msg) => PyNotImplementedError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    }
}

pub(crate) fn map_err(err: Error) -> PyErr {
    map_err_with_path(err, None)
}

pub(crate) fn map_write_err_with_path(err: WriteError, filename: Option<&str>) -> PyErr {
    match err {
        WriteError::Io(e) => map_io_err(e, filename),
        WriteError::Invalid(msg) => PyValueError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    }
}

pub(crate) fn map_write_err(err: WriteError) -> PyErr {
    map_write_err_with_path(err, None)
}

#[pyfunction]
fn classify(class_name: &str) -> String {
    convert::object_kind_label(hep_root::classify(class_name))
}

#[pyfunction]
fn run_cli<'py>(py: Python<'py>, args: Vec<String>) -> PyResult<(u8, Py<PyBytes>, Py<PyBytes>)> {
    let (code, out, err) = py.detach(move || {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = hep_root::cli::run(&args, &mut out, &mut err);
        (code, out, err)
    });
    Ok((
        code,
        PyBytes::new(py, &out).unbind(),
        PyBytes::new(py, &err).unbind(),
    ))
}

#[pymodule(gil_used = true)]
mod _hep_root {
    #[pymodule_export]
    #[allow(non_upper_case_globals)]
    const __version__: &str = env!("CARGO_PKG_VERSION");

    #[pymodule_export]
    use super::convert::contains_itself;
    #[pymodule_export]
    use super::read::{
        hist_errors_poisson, hist_find_bin, hist_integral_and_error, hist_mean_std, hist_project,
        hist_rebin, proxy_status, resolve_url, PyBranchBatchIter, PyLazyTreeChain, PyRNTuple,
        PyRNTupleChain, PyRootFile, PyTree, PyTreeChain,
    };
    #[pymodule_export]
    use super::write::{merge_files, tree_to_rntuple_file, PyFileWriter, PyRNTupleWriter};
    #[pymodule_export]
    use super::{classify, run_cli};
}
