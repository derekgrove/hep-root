//! [`ByteSource`] implementations backing Python [`RootFile`](hep_root::RootFile) instances:
//! zero-overhead local files, in-memory byte buffers, and arbitrary Python file-like / `fsspec` /
//! HTTP range-readable objects.
//!
//! All heavy decompression and parsing in `hep-root` runs with the Python GIL detached; only the
//! actual Python callback inside [`PyFileLikeSource`] briefly re-attaches via [`Python::attach`].

use std::sync::Mutex;
use std::time::Duration;

use hep_root::source::MemorySource;
use hep_root::{ByteSource, Error, LocalFile, RemoteFile, RemoteOptions, Result};
use pyo3::exceptions::{PyBaseException, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList, PyMemoryView, PyTuple};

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

/// Parse optional Python `storage_options` mapping into [`hep_root::RemoteOptions`].
pub(crate) fn parse_remote_options(opts: Option<&Bound<'_, PyDict>>) -> PyResult<RemoteOptions> {
    let mut out = RemoteOptions::default();
    let Some(dict) = opts else {
        return Ok(out);
    };
    for key_obj in dict.keys() {
        let key: String = key_obj
            .extract()
            .map_err(|_| PyTypeError::new_err("storage_options keys must be strings"))?;
        if !KNOWN_REMOTE_OPTION_KEYS.contains(&key.as_str()) {
            return Err(PyValueError::new_err(format!(
                "unknown storage_options key {key:?}"
            )));
        }
    }
    if let Some(v) = dict.get_item("proxy")? {
        if !v.is_none() {
            out = out.with_proxy(v.extract::<String>()?);
        }
    }
    if let Some(v) = dict.get_item("use_proxy")? {
        if !v.is_none() && !v.extract::<bool>()? {
            out = out.without_proxy();
        }
    }
    if let Some(v) = dict.get_item("ca_dir")? {
        if !v.is_none() {
            out = out.with_ca_dir(v.extract::<String>()?);
        }
    }
    for key in ["door", "door_override"] {
        if let Some(v) = dict.get_item(key)? {
            if !v.is_none() {
                out = out.with_door_override(v.extract::<String>()?);
            }
        }
    }
    if let Some(v) = dict.get_item("headers")? {
        if !v.is_none() {
            let hdr_dict = v.cast::<PyDict>()?;
            let mut headers = Vec::with_capacity(hdr_dict.len());
            for (k, val) in hdr_dict.iter() {
                headers.push((k.extract::<String>()?, val.extract::<String>()?));
            }
            out = out.with_headers(headers);
        }
    }
    if let Some(v) = dict.get_item("header_origins")? {
        if !v.is_none() {
            let origins: Vec<String> = v.extract()?;
            out = out.with_header_origins(origins);
        }
    }
    let mut connect_t = out.connect_timeout;
    let mut read_t = out.read_timeout;
    if let Some(v) = dict.get_item("timeout")? {
        if !v.is_none() {
            let secs = v.extract::<f64>()?;
            if !secs.is_finite() || secs <= 0.0 {
                return Err(PyValueError::new_err(
                    "storage_options['timeout'] must be > 0",
                ));
            }
            let dur = Duration::from_secs_f64(secs);
            read_t = dur;
            connect_t = connect_t.min(dur);
        }
    }
    if let Some(v) = dict.get_item("connect_timeout")? {
        if !v.is_none() {
            let secs = v.extract::<f64>()?;
            if !secs.is_finite() || secs <= 0.0 {
                return Err(PyValueError::new_err(
                    "storage_options['connect_timeout'] must be > 0",
                ));
            }
            connect_t = Duration::from_secs_f64(secs);
        }
    }
    if let Some(v) = dict.get_item("read_timeout")? {
        if !v.is_none() {
            let secs = v.extract::<f64>()?;
            if !secs.is_finite() || secs <= 0.0 {
                return Err(PyValueError::new_err(
                    "storage_options['read_timeout'] must be > 0",
                ));
            }
            read_t = Duration::from_secs_f64(secs);
        }
    }
    out = out.with_timeouts(connect_t, read_t);

    if let Some(v) = dict.get_item("operation_timeout")? {
        if !v.is_none() {
            let secs = v.extract::<f64>()?;
            if !secs.is_finite() || secs <= 0.0 {
                return Err(PyValueError::new_err(
                    "storage_options['operation_timeout'] must be > 0",
                ));
            }
            out = out.with_operation_timeout(Duration::from_secs_f64(secs));
        }
    }

    if let Some(v) = dict.get_item("retry_delays")? {
        if !v.is_none() {
            let secs: Vec<f64> = v.extract()?;
            let mut delays = Vec::with_capacity(secs.len());
            for s in secs {
                if !s.is_finite() || s < 0.0 {
                    return Err(PyValueError::new_err("retry_delays entries must be >= 0"));
                }
                delays.push(Duration::from_secs_f64(s));
            }
            out = out.with_retry_delays(delays);
        }
    } else if let Some(v) = dict.get_item("retries")? {
        if !v.is_none() {
            let n = v.extract::<usize>()?;
            let delays: Vec<Duration> = (0..n)
                .map(|i| Duration::from_secs(1u64 << i.min(5)))
                .collect();
            out = out.with_retry_delays(delays);
        }
    }
    if let Some(v) = dict.get_item("max_ranges")? {
        if !v.is_none() {
            out = out.with_max_ranges_per_request(v.extract::<usize>()?);
        }
    }
    if let Some(v) = dict.get_item("max_batch_bytes")? {
        if !v.is_none() {
            out = out.with_max_batch_bytes(v.extract::<u64>()?);
        }
    }
    if let Some(v) = dict.get_item("concurrency")? {
        if !v.is_none() {
            out = out.with_max_concurrency(v.extract::<usize>()?);
        }
    }
    if let Some(v) = dict.get_item("join_gap")? {
        if !v.is_none() {
            out = out.with_join_gap(v.extract::<u64>()?);
        }
    }
    Ok(out)
}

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

fn map_py_io_err(err: PyErr) -> Error {
    Error::Io(std::io::Error::other(err))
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
            && bound
                .getattr("path")
                .is_ok_and(|p| p.extract::<String>().is_ok())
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

    fn read_single_seek(
        &self,
        py: Python<'_>,
        offset: u64,
        expected_len: usize,
    ) -> Result<Vec<u8>> {
        let bound = self.obj.bind(py);
        bound
            .call_method1("seek", (offset,))
            .map_err(map_py_io_err)?;
        let mut out = Vec::with_capacity(expected_len);
        while out.len() < expected_len {
            let remaining = expected_len - out.len();
            let raw = bound
                .call_method1("read", (remaining,))
                .map_err(map_py_io_err)?;
            let chunk = extract_bytes_like(&raw).map_err(|e| {
                Error::format(
                    offset + out.len() as u64,
                    format!(
                        "read({remaining}) on {} returned non-bytes: {e}",
                        self.description
                    ),
                )
            })?;
            if chunk.is_empty() {
                return Err(Error::format(
                    offset + out.len() as u64,
                    format!(
                        "short read of {} bytes at byte {offset} on {} (expected {expected_len} bytes)",
                        out.len(),
                        self.description
                    ),
                ));
            }
            if chunk.len() > remaining {
                return Err(Error::format(
                    offset + out.len() as u64,
                    format!(
                        "over-read of {} bytes at byte {offset} on {} (expected at most {remaining} bytes)",
                        chunk.len(),
                        self.description
                    ),
                ));
            }
            out.extend_from_slice(&chunk);
        }
        Ok(out)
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
                    .map_err(map_py_io_err)?;
                let py_list = PyList::new(py, items).map_err(map_py_io_err)?;
                bound
                    .call_method1("read_ranges", (py_list,))
                    .map_err(map_py_io_err)?
            }
            RangeMode::CatRanges => {
                let starts: Vec<u64> = ranges.iter().map(|&(off, _)| off).collect();
                let ends: Vec<u64> = ranges.iter().map(|&(off, len)| off + len as u64).collect();
                bound
                    .call_method1("cat_ranges", (starts, ends))
                    .map_err(map_py_io_err)?
            }
            RangeMode::FsspecCatRanges => {
                let fs = bound.getattr("fs").map_err(map_py_io_err)?;
                let path: String = bound
                    .getattr("path")
                    .and_then(|p| p.extract())
                    .map_err(map_py_io_err)?;
                let paths: Vec<&str> = vec![path.as_str(); ranges.len()];
                let starts: Vec<u64> = ranges.iter().map(|&(off, _)| off).collect();
                let ends: Vec<u64> = ranges.iter().map(|&(off, len)| off + len as u64).collect();
                fs.call_method1("cat_ranges", (paths, starts, ends))
                    .map_err(map_py_io_err)?
            }
            RangeMode::SeekRead => {
                let mut out = Vec::with_capacity(ranges.len());
                for &(offset, len) in ranges {
                    out.push(self.read_single_seek(py, offset, len)?);
                }
                return Ok(out);
            }
        };

        let iter = raw_seq.try_iter().map_err(map_py_io_err)?;
        let mut out = Vec::with_capacity(ranges.len());
        for (idx, item_res) in iter.enumerate() {
            let item = item_res.map_err(map_py_io_err)?;
            if item.is_instance_of::<PyBaseException>() {
                return Err(map_py_io_err(PyErr::from_value(item)));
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
                    format!(
                        "range {idx} on {} returned non-bytes: {e}",
                        self.description
                    ),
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
        let end = offset
            .checked_add(buf.len() as u64)
            .filter(|&e| e <= self.len);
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
            if offset
                .checked_add(len as u64)
                .is_none_or(|end| end > self.len)
            {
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
    /// Native GIL-free remote HTTPS/WebDAV/WLCG (`root://`, `davs://`, `https://`, `http://`) source.
    Remote(RemoteFile),
    /// In-memory byte buffer (`bytes` / `bytearray` / `memoryview`).
    Memory(NamedMemorySource),
    /// Arbitrary Python file-like, `fsspec`, or HTTP range-readable object.
    PyFile(PyFileLikeSource),
}

impl ByteSource for PySource {
    fn len(&self) -> u64 {
        match self {
            PySource::Local(f) => f.len(),
            PySource::Remote(r) => r.len(),
            PySource::Memory(m) => m.len(),
            PySource::PyFile(p) => p.len(),
        }
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        match self {
            PySource::Local(f) => f.read_at(offset, buf),
            PySource::Remote(r) => r.read_at(offset, buf),
            PySource::Memory(m) => m.read_at(offset, buf),
            PySource::PyFile(p) => p.read_at(offset, buf),
        }
    }

    fn describe(&self) -> String {
        match self {
            PySource::Local(f) => f.describe(),
            PySource::Remote(r) => r.describe(),
            PySource::Memory(m) => m.describe(),
            PySource::PyFile(p) => p.describe(),
        }
    }

    fn read_ranges(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        match self {
            PySource::Local(f) => f.read_ranges(ranges),
            PySource::Remote(r) => r.read_ranges(ranges),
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
