//! [`ByteSource`] implementations backing Python [`RootFile`](hep_root::RootFile) instances:
//! zero-overhead local files, in-memory byte buffers, and arbitrary Python file-like / `fsspec` /
//! HTTP range-readable objects.
//!
//! All heavy decompression and parsing in `hep-root` runs with the Python GIL detached; only the
//! actual Python callback inside [`PyFileLikeSource`] briefly re-attaches via [`Python::attach`].

use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use hep_root::source::MemorySource;
use hep_root::{ByteSource, Error, RemoteOptions, Result};
use pyo3::exceptions::{PyBaseException, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyMemoryView};

const KNOWN_REMOTE_OPTION_KEYS: &[&str] = &[
    "proxy",
    "use_proxy",
    "ca_dir",
    "door",
    "door_override",
    "headers",
    "header_origins",
    "timeout",
    "connect_timeout",
    "read_timeout",
    "operation_timeout",
    "retry_delays",
    "retries",
    "max_ranges",
    "max_batch_bytes",
    "concurrency",
    "join_gap",
];

/// Extract an optional typed entry from a Python options dict, returning `Ok(None)` if absent or `None`.
fn option<'py, T: FromPyObjectOwned<'py>>(
    options: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Option<T>> {
    match options.get_item(key)? {
        Some(value) if !value.is_none() => value.extract().map(Some).map_err(Into::into),
        _ => Ok(None),
    }
}

fn seconds(what: &str, seconds: f64) -> PyResult<Duration> {
    Duration::try_from_secs_f64(seconds)
        .map_err(|_| PyValueError::new_err(format!("{what} is too long: {seconds} s")))
}

fn timeout(options: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<Duration>> {
    let Some(value) = option::<f64>(options, key)? else {
        return Ok(None);
    };
    let what = format!("storage_options['{key}']");
    if !value.is_finite() || value <= 0.0 {
        return Err(PyValueError::new_err(format!("{what} must be > 0")));
    }
    seconds(&what, value).map(Some)
}

/// Parse optional Python `storage_options` mapping into [`hep_root::RemoteOptions`].
pub fn parse_remote_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<RemoteOptions> {
    let mut out = RemoteOptions::default();
    let Some(options) = options else {
        return Ok(out);
    };
    for key in options.keys() {
        let key: String = key
            .extract()
            .map_err(|_| PyTypeError::new_err("storage_options keys must be strings"))?;
        if !KNOWN_REMOTE_OPTION_KEYS.contains(&key.as_str()) {
            return Err(PyValueError::new_err(format!(
                "unknown storage_options key {key:?}"
            )));
        }
    }
    if let Some(proxy) = option::<String>(options, "proxy")? {
        out = out.with_proxy(proxy);
    }
    if option(options, "use_proxy")? == Some(false) {
        out = out.without_proxy();
    }
    if let Some(dir) = option::<String>(options, "ca_dir")? {
        out = out.with_ca_dir(dir);
    }
    for key in ["door", "door_override"] {
        if let Some(door) = option::<String>(options, key)? {
            out = out.with_door_override(door);
        }
    }
    if let Some(headers) = option::<Bound<'_, PyDict>>(options, "headers")? {
        let headers = headers.iter();
        let headers = headers.map(|(name, value)| Ok((name.extract()?, value.extract()?)));
        out = out.with_headers(headers.collect::<PyResult<Vec<(String, String)>>>()?);
    }
    if let Some(origins) = option::<Vec<String>>(options, "header_origins")? {
        out = out.with_header_origins(origins);
    }
    let (mut connect, mut read) = (out.connect_timeout, out.read_timeout);
    if let Some(both) = timeout(options, "timeout")? {
        read = both;
        connect = connect.min(both);
    }
    connect = timeout(options, "connect_timeout")?.unwrap_or(connect);
    read = timeout(options, "read_timeout")?.unwrap_or(read);
    out = out.with_timeouts(connect, read);
    if let Some(limit) = timeout(options, "operation_timeout")? {
        out = out.with_operation_timeout(limit);
    }
    if options.contains("retry_delays")? {
        if let Some(delays) = option::<Vec<f64>>(options, "retry_delays")? {
            if delays.iter().any(|s| !s.is_finite() || *s < 0.0) {
                return Err(PyValueError::new_err("retry_delays entries must be >= 0"));
            }
            let delays = delays.into_iter().map(|s| seconds("retry_delays entry", s));
            out = out.with_retry_delays(delays.collect::<PyResult<Vec<_>>>()?);
        }
    } else if let Some(retries) = option::<usize>(options, "retries")? {
        // Bound retry count to avoid unbounded list allocation (1M retries already exceeds practical timeouts).
        let delays = (0..retries.min(1_000_000)).map(|i| Duration::from_secs(1 << i.min(5)));
        out = out.with_retry_delays(delays.collect::<Vec<_>>());
    }
    if let Some(count) = option(options, "max_ranges")? {
        out = out.with_max_ranges_per_request(count);
    }
    if let Some(bytes) = option(options, "max_batch_bytes")? {
        out = out.with_max_batch_bytes(bytes);
    }
    if let Some(requests) = option(options, "concurrency")? {
        out = out.with_max_concurrency(requests);
    }
    if let Some(bytes) = option(options, "join_gap")? {
        out = out.with_join_gap(bytes);
    }
    Ok(out)
}

/// Extract an owned `Vec<u8>` from any Python `bytes`, `bytearray`, or buffer-protocol object
/// (such as `memoryview`) using safe PyO3 APIs (`#![forbid(unsafe_code)]`).
pub fn extract_bytes_like(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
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

/// In-memory byte buffer paired with a caller-supplied display name.
pub struct NamedMemorySource {
    bytes: MemorySource,
    name: String,
}

impl NamedMemorySource {
    pub fn new(bytes: Vec<u8>, name: &str) -> Self {
        NamedMemorySource {
            bytes: MemorySource(bytes),
            name: name.into(),
        }
    }
}

impl ByteSource for NamedMemorySource {
    fn len(&self) -> u64 {
        self.bytes.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.bytes.read_at(offset, buf)
    }

    fn describe(&self) -> String {
        self.name.clone()
    }
}

/// Multi-range dispatch strategy supported by a Python file-like object.
#[derive(Clone, Copy, PartialEq)]
enum RangeMode {
    /// Custom `read_ranges(ranges: list[tuple[int, int]]) -> Sequence[bytes]`.
    ReadRanges,
    /// Custom `cat_ranges(starts: list[int], ends: list[int]) -> Sequence[bytes]`.
    CatRanges,
    /// `fsspec` file exposing `.fs.cat_ranges(paths, starts, ends)` and `.path`.
    FsspecCatRanges,
    /// Fallback to individual `seek(offset)` + `read(len)` calls.
    SeekRead,
}

fn has_method(object: &Bound<'_, PyAny>, name: &str) -> bool {
    object.getattr(name).is_ok_and(|attr| attr.is_callable())
}

fn python_error(err: PyErr) -> Error {
    Error::Io(std::io::Error::other(err))
}

/// [`ByteSource`] wrapping any Python file-like, `fsspec`, or range-readable object.
///
/// Lock ordering invariant: `self.lock` is ALWAYS acquired while the Python GIL is detached,
/// before calling [`Python::attach`], preventing deadlocks between `self.lock` and the GIL.
pub struct PyFileLikeSource {
    object: Py<PyAny>,
    len: u64,
    description: String,
    lock: Mutex<()>,
    range_mode: RangeMode,
    has_seek_read: bool,
}

impl PyFileLikeSource {
    pub fn new(object: &Bound<'_, PyAny>, len: u64, description: &str) -> PyResult<Self> {
        let has_seek_read = has_method(object, "seek") && has_method(object, "read");
        let is_fsspec = || {
            let path = object.getattr("path");
            let fs = object.getattr("fs");
            fs.is_ok_and(|fs| has_method(&fs, "cat_ranges"))
                && path.is_ok_and(|path| path.extract::<String>().is_ok())
        };
        let range_mode = if has_method(object, "read_ranges") {
            RangeMode::ReadRanges
        } else if has_method(object, "cat_ranges") {
            RangeMode::CatRanges
        } else if is_fsspec() {
            RangeMode::FsspecCatRanges
        } else if has_seek_read {
            RangeMode::SeekRead
        } else {
            return Err(PyTypeError::new_err(
                "file-like object must implement seek() and read(), or read_ranges() / cat_ranges()",
            ));
        };
        Ok(PyFileLikeSource {
            object: object.clone().unbind(),
            len,
            description: description.into(),
            lock: Mutex::new(()),
            range_mode,
            has_seek_read,
        })
    }

    fn check_range(&self, offset: u64, len: usize) -> Result<()> {
        match offset.checked_add(len as u64) {
            Some(end) if end <= self.len => Ok(()),
            _ => Err(Error::format(
                offset,
                format!(
                    "read of {len} bytes at byte {offset} runs past the end of the file ({} bytes)",
                    self.len
                ),
            )),
        }
    }

    fn seek_and_read(&self, py: Python<'_>, offset: u64, expected: usize) -> Result<Vec<u8>> {
        let file = self.object.bind(py);
        file.call_method1("seek", (offset,)).map_err(python_error)?;
        let mut out = Vec::with_capacity(expected);
        while out.len() < expected {
            let remaining = expected - out.len();
            let fail = |problem: String| Err(Error::format(offset + out.len() as u64, problem));
            let name = &self.description;
            let chunk = file.call_method1("read", (remaining,));
            let chunk = match extract_bytes_like(&chunk.map_err(python_error)?) {
                Ok(chunk) => chunk,
                Err(e) => {
                    return fail(format!(
                        "read({remaining}) on {name} returned non-bytes: {e}"
                    ))
                }
            };
            if chunk.is_empty() {
                return fail(format!(
                    "short read of {} bytes at byte {offset} on {name} (expected {expected} bytes)",
                    out.len()
                ));
            }
            if chunk.len() > remaining {
                return fail(format!(
                    "over-read of {} bytes at byte {offset} on {name} (expected at most {remaining} bytes)",
                    chunk.len()
                ));
            }
            out.extend_from_slice(&chunk);
        }
        Ok(out)
    }

    /// Invoke the Python object's multi-range method and return the raw sequence of byte buffers.
    fn call_for_ranges<'py>(
        &self,
        py: Python<'py>,
        ranges: &[(u64, usize)],
    ) -> PyResult<Bound<'py, PyAny>> {
        let object = self.object.bind(py);
        if self.range_mode == RangeMode::ReadRanges {
            return object.call_method1("read_ranges", (ranges.to_vec(),));
        }
        let starts: Vec<u64> = ranges.iter().map(|&(offset, _)| offset).collect();
        let ends: Vec<u64> = ranges
            .iter()
            .map(|&(offset, len)| offset + len as u64)
            .collect();
        if self.range_mode == RangeMode::CatRanges {
            return object.call_method1("cat_ranges", (starts, ends));
        }
        let paths = vec![object.getattr("path")?; ranges.len()];
        let fs = object.getattr("fs")?;
        fs.call_method1("cat_ranges", (paths, starts, ends))
    }

    fn read_batch(&self, py: Python<'_>, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        if self.range_mode == RangeMode::SeekRead {
            let ranges = ranges.iter();
            return ranges
                .map(|&(offset, len)| self.seek_and_read(py, offset, len))
                .collect();
        }
        let name = &self.description;
        let chunks = self.call_for_ranges(py, ranges);
        let chunks = chunks.and_then(|chunks| chunks.try_iter());
        let mut out = Vec::with_capacity(ranges.len());
        for (index, chunk) in chunks.map_err(python_error)?.enumerate() {
            let chunk = chunk.map_err(python_error)?;
            if chunk.is_instance_of::<PyBaseException>() {
                return Err(python_error(PyErr::from_value(chunk)));
            }
            let Some(&(offset, expected)) = ranges.get(index) else {
                return Err(Error::format(
                    0,
                    format!(
                        "range reader on {name} returned more chunks than requested ({})",
                        ranges.len()
                    ),
                ));
            };
            let bytes = extract_bytes_like(&chunk).map_err(|e| {
                Error::format(
                    offset,
                    format!("range {index} on {name} returned non-bytes: {e}"),
                )
            })?;
            if bytes.len() != expected {
                return Err(Error::format(
                    offset,
                    format!(
                        "short range read at byte {offset} on {name}: expected {expected} bytes, got {}",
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
                    "range reader on {name} returned {} chunks, expected {}",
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
        self.check_range(offset, buf.len())?;
        if buf.is_empty() {
            return Ok(());
        }
        let _guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        let data = Python::attach(|py| {
            if self.has_seek_read {
                self.seek_and_read(py, offset, buf.len())
            } else {
                Ok(self.read_batch(py, &[(offset, buf.len())])?.concat())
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
            self.check_range(offset, len)?;
        }
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let _guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        Python::attach(|py| self.read_batch(py, ranges))
    }
}

/// Dynamic [`ByteSource`] backing `_RootFile`: GIL-free [`LocalFile`](hep_root::LocalFile) or
/// [`RemoteFile`](hep_root::RemoteFile), or an in-memory/Python file-like adapter.
pub type PySource = Box<dyn ByteSource + Send + Sync>;
