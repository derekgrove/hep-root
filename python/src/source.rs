//! [`ByteSource`] implementations backing Python [`RootFile`](hep_root::RootFile) instances:
//! zero-overhead local files, in-memory byte buffers, and arbitrary Python file-like / `fsspec` /
//! HTTP range-readable objects.
//!
//! All heavy decompression and parsing in `hep-root` runs with the Python GIL detached; only the
//! actual Python callback inside [`PyFileLikeSource`] briefly re-attaches via [`Python::attach`].

use std::sync::Mutex;

use hep_root::source::MemorySource;
use hep_root::{ByteSource, Error, LocalFile, Result};
use pyo3::exceptions::{PyBaseException, PyOSError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyList, PyMemoryView, PyTuple};

/// Extract an owned `Vec<u8>` from any Python `bytes`, `bytearray`, or buffer-protocol object
/// (such as `memoryview`) using safe PyO3 APIs (`#![forbid(unsafe_code)]`).
pub(crate) fn extract_bytes_like(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(b) = obj.cast::<PyBytes>() {
        return Ok(b.as_bytes().to_vec());
    }
    if let Ok(ba) = obj.cast::<PyByteArray>() {
        return Ok(ba.to_vec());
    }
    if let Ok(mv) = PyMemoryView::from(obj) {
        let b_obj = mv.call_method0("tobytes")?;
        let b = b_obj.cast::<PyBytes>()?;
        return Ok(b.as_bytes().to_vec());
    }
    Err(PyTypeError::new_err(format!(
        "expected bytes, bytearray, or buffer-protocol object, got {}",
        obj.get_type().name()?
    )))
}

/// In-memory byte source wrapping [`MemorySource`] with a caller-provided description.
pub struct NamedMemorySource {
    inner: MemorySource,
    description: String,
}

impl NamedMemorySource {
    pub fn new(bytes: Vec<u8>, description: String) -> Self {
        NamedMemorySource {
            inner: MemorySource(bytes),
            description,
        }
    }
}

impl ByteSource for NamedMemorySource {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.inner.read_at(offset, buf)
    }

    fn describe(&self) -> String {
        self.description.clone()
    }

    fn read_ranges(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        self.inner.read_ranges(ranges)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RangeMode {
    /// Python object exposes `read_ranges(ranges: list[tuple[int, int]]) -> Sequence[bytes]`.
    ReadRanges,
    /// Python object exposes `cat_ranges(starts: list[int], ends: list[int]) -> Sequence[bytes]`.
    CatRanges,
    /// `fsspec`-style file object with `.fs.cat_ranges(paths, starts, ends)` and `.path`.
    FsspecCatRanges,
    /// Standard Python binary file-like object (`seek(offset)` + `read(len)`).
    SeekRead,
}

fn has_callable_attr(obj: &Bound<'_, PyAny>, name: &str) -> bool {
    obj.getattr(name).is_ok_and(|attr| attr.is_callable())
}

fn map_py_io_err(py: Python<'_>, err: PyErr, context: &str) -> Error {
    let msg = format!("{context}: {err}");
    if err.is_instance_of::<PyOSError>(py) {
        Error::Io(std::io::Error::other(msg))
    } else {
        Error::Remote(msg)
    }
}

/// [`ByteSource`] wrapping any Python file-like, `fsspec`, or range-readable object.
///
/// Lock ordering invariant: `self.lock` is ALWAYS acquired while the Python GIL is detached,
/// before calling [`Python::attach`], preventing deadlocks between `self.lock` and the GIL.
pub struct PyFileLikeSource {
    obj: Py<PyAny>,
    len: u64,
    description: String,
    lock: Mutex<()>,
    range_mode: RangeMode,
    has_seek_read: bool,
}

impl PyFileLikeSource {
    pub fn new(py: Python<'_>, obj: Py<PyAny>, len: u64, description: String) -> PyResult<Self> {
        let bound = obj.bind(py);
        let has_seek_read = has_callable_attr(bound, "seek") && has_callable_attr(bound, "read");
        let range_mode = if has_callable_attr(bound, "read_ranges") {
            RangeMode::ReadRanges
        } else if has_callable_attr(bound, "cat_ranges") {
            RangeMode::CatRanges
        } else if bound
            .getattr("fs")
            .is_ok_and(|fs| has_callable_attr(&fs, "cat_ranges"))
            && bound.getattr("path").is_ok_and(|p| p.extract::<String>().is_ok())
        {
            RangeMode::FsspecCatRanges
        } else {
            RangeMode::SeekRead
        };
        if !has_seek_read && range_mode == RangeMode::SeekRead {
            return Err(PyTypeError::new_err(
                "file-like object must implement seek() and read(), or read_ranges() / cat_ranges()",
            ));
        }
        Ok(PyFileLikeSource {
            obj,
            len,
            description,
            lock: Mutex::new(()),
            range_mode,
            has_seek_read,
        })
    }

    fn read_single_seek(&self, py: Python<'_>, offset: u64, expected_len: usize) -> Result<Vec<u8>> {
        let bound = self.obj.bind(py);
        bound
            .call_method1("seek", (offset,))
            .map_err(|e| map_py_io_err(py, e, &format!("seek({offset}) on {}", self.description)))?;
        let raw = bound
            .call_method1("read", (expected_len,))
            .map_err(|e| map_py_io_err(py, e, &format!("read({expected_len}) at byte {offset} on {}", self.description)))?;
        let data = extract_bytes_like(&raw).map_err(|e| {
            Error::format(
                offset,
                format!("read({expected_len}) on {} returned non-bytes: {e}", self.description),
            )
        })?;
        if data.len() != expected_len {
            return Err(Error::format(
                offset,
                format!(
                    "short read of {} bytes at byte {offset} on {} (expected {expected_len} bytes)",
                    data.len(),
                    self.description
                ),
            ));
        }
        Ok(data)
    }

    fn read_batch_py(&self, py: Python<'_>, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        let bound = self.obj.bind(py);
        let raw_seq = match self.range_mode {
            RangeMode::ReadRanges => {
                let items: Vec<Py<PyAny>> = ranges
                    .iter()
                    .map(|&(off, len)| {
                        Ok(PyTuple::new(
                            py,
                            &[
                                off.into_pyobject(py)?.into_any().unbind(),
                                len.into_pyobject(py)?.into_any().unbind(),
                            ],
                        )?
                        .into_any()
                        .unbind())
                    })
                    .collect::<PyResult<_>>()
                    .map_err(|e| map_py_io_err(py, e, "building read_ranges arguments"))?;
                let py_list = PyList::new(py, items)
                    .map_err(|e| map_py_io_err(py, e, "building read_ranges list"))?;
                bound
                    .call_method1("read_ranges", (py_list,))
                    .map_err(|e| map_py_io_err(py, e, &format!("read_ranges on {}", self.description)))?
            }
            RangeMode::CatRanges => {
                let starts: Vec<u64> = ranges.iter().map(|&(off, _)| off).collect();
                let ends: Vec<u64> = ranges.iter().map(|&(off, len)| off + len as u64).collect();
                bound
                    .call_method1("cat_ranges", (starts, ends))
                    .map_err(|e| map_py_io_err(py, e, &format!("cat_ranges on {}", self.description)))?
            }
            RangeMode::FsspecCatRanges => {
                let fs = bound
                    .getattr("fs")
                    .map_err(|e| map_py_io_err(py, e, &format!("getattr('fs') on {}", self.description)))?;
                let path: String = bound
                    .getattr("path")
                    .and_then(|p| p.extract())
                    .map_err(|e| map_py_io_err(py, e, &format!("getattr('path') on {}", self.description)))?;
                let paths: Vec<&str> = vec![path.as_str(); ranges.len()];
                let starts: Vec<u64> = ranges.iter().map(|&(off, _)| off).collect();
                let ends: Vec<u64> = ranges.iter().map(|&(off, len)| off + len as u64).collect();
                fs.call_method1("cat_ranges", (paths, starts, ends))
                    .map_err(|e| map_py_io_err(py, e, &format!("fs.cat_ranges on {}", self.description)))?
            }
            RangeMode::SeekRead => {
                let mut out = Vec::with_capacity(ranges.len());
                for &(offset, len) in ranges {
                    out.push(self.read_single_seek(py, offset, len)?);
                }
                return Ok(out);
            }
        };

        let iter = raw_seq
            .try_iter()
            .map_err(|e| map_py_io_err(py, e, &format!("iterating batch range result on {}", self.description)))?;
        let mut out = Vec::with_capacity(ranges.len());
        for (idx, item_res) in iter.enumerate() {
            let item = item_res.map_err(|e| map_py_io_err(py, e, "reading batch range element"))?;
            if item.is_instance_of::<PyBaseException>() {
                let msg = item.str().map(|s| s.to_string()).unwrap_or_else(|_| "range read failed".into());
                if item.is_instance_of::<PyOSError>() {
                    return Err(Error::Io(std::io::Error::other(format!(
                        "range {idx} on {}: {msg}",
                        self.description
                    ))));
                }
                return Err(Error::Remote(format!("range {idx} on {}: {msg}", self.description)));
            }
            let Some(&(offset, expected_len)) = ranges.get(idx) else {
                return Err(Error::format(
                    0,
                    format!(
                        "range reader on {} returned more chunks than requested ({})",
                        self.description,
                        ranges.len()
                    ),
                ));
            };
            let bytes = extract_bytes_like(&item).map_err(|e| {
                Error::format(
                    offset,
                    format!("range {idx} on {} returned non-bytes: {e}", self.description),
                )
            })?;
            if bytes.len() != expected_len {
                return Err(Error::format(
                    offset,
                    format!(
                        "short range read at byte {offset} on {}: expected {expected_len} bytes, got {}",
                        self.description,
                        bytes.len()
                    ),
                ));
            }
            out.push(bytes);
        }
        if out.len() != ranges.len() {
            return Err(Error::format(
                0,
                format!(
                    "range reader on {} returned {} chunks, expected {}",
                    self.description,
                    out.len(),
                    ranges.len()
                ),
            ));
        }
        Ok(out)
    }
}

impl ByteSource for PyFileLikeSource {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let end = offset.checked_add(buf.len() as u64).filter(|&e| e <= self.len);
        if end.is_none() {
            return Err(Error::format(
                offset,
                format!(
                    "read of {} bytes at byte {offset} runs past the end of the file ({} bytes)",
                    buf.len(),
                    self.len
                ),
            ));
        }
        if buf.is_empty() {
            return Ok(());
        }
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let data = Python::attach(|py| {
            if self.has_seek_read {
                self.read_single_seek(py, offset, buf.len())
            } else {
                let mut chunks = self.read_batch_py(py, &[(offset, buf.len())])?;
                Ok(chunks.pop().unwrap_or_default())
            }
        })?;
        buf.copy_from_slice(&data);
        Ok(())
    }

    fn describe(&self) -> String {
        self.description.clone()
    }

    fn read_ranges(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        for &(offset, len) in ranges {
            if offset.checked_add(len as u64).is_none_or(|end| end > self.len) {
                return Err(Error::format(
                    offset,
                    format!(
                        "read of {len} bytes at byte {offset} runs past the end of the file ({} bytes)",
                        self.len
                    ),
                ));
            }
        }
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        Python::attach(|py| self.read_batch_py(py, ranges))
    }
}

/// Unified [`ByteSource`] used by Python [`_RootFile`](crate::read::PyRootFile) instances.
pub enum PySource {
    /// Zero-overhead positioned local file fast path.
    Local(LocalFile),
    /// In-memory byte buffer (`bytes` / `bytearray` / `memoryview`).
    Memory(NamedMemorySource),
    /// Arbitrary Python file-like, `fsspec`, or HTTP range-readable object.
    PyFile(PyFileLikeSource),
}

impl ByteSource for PySource {
    fn len(&self) -> u64 {
        match self {
            PySource::Local(f) => f.len(),
            PySource::Memory(m) => m.len(),
            PySource::PyFile(p) => p.len(),
        }
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        match self {
            PySource::Local(f) => f.read_at(offset, buf),
            PySource::Memory(m) => m.read_at(offset, buf),
            PySource::PyFile(p) => p.read_at(offset, buf),
        }
    }

    fn describe(&self) -> String {
        match self {
            PySource::Local(f) => f.describe(),
            PySource::Memory(m) => m.describe(),
            PySource::PyFile(p) => p.describe(),
        }
    }

    fn read_ranges(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        match self {
            PySource::Local(f) => f.read_ranges(ranges),
            PySource::Memory(m) => m.read_ranges(ranges),
            PySource::PyFile(p) => p.read_ranges(ranges),
        }
    }
}

// Compile-time guarantee that `PySource` is safe to share across threads (`Arc<RootFile<PySource>>`).
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PySource>();
};
