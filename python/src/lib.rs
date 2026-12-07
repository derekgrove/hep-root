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
use pyo3::exceptions::{PyKeyError, PyNotImplementedError, PyOSError, PyValueError};
use pyo3::prelude::*;

pub(crate) fn map_err(err: Error) -> PyErr {
    match err {
        Error::Io(e) => PyOSError::new_err(e.to_string()),
        Error::Remote(msg) => PyOSError::new_err(msg),
        Error::KeyNotFound(k) => PyKeyError::new_err(format!("key not found: {k}")),
        Error::BranchNotFound(b) => PyKeyError::new_err(format!("branch not found: {b}")),
        Error::Unsupported(msg) => PyNotImplementedError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    }
}

pub(crate) fn map_write_err(err: WriteError) -> PyErr {
    match err {
        WriteError::Io(e) => PyOSError::new_err(e.to_string()),
        WriteError::Invalid(msg) => PyValueError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    }
}

#[pyfunction]
fn classify(class_name: &str) -> String {
    convert::object_kind_label(hep_root::classify(class_name))
}

#[pymodule]
fn _hep_root(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(classify, m)?)?;
    read::register(m)?;
    write::register(m)?;
    Ok(())
}
