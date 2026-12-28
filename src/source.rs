//! Positioned byte access. Local files and HTTPS replicas implement the same
//! trait; the reader never assumes sequential access so remote reads stay
//! bounded to the ranges it actually needs.

use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use crate::error::{Error, Result};

#[allow(clippy::len_without_is_empty)]
pub trait ByteSource {
    /// Total size in bytes.
    fn len(&self) -> u64;
    /// Fill `buf` completely from `offset`; short reads are errors.
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()>;
    /// Stable description for receipts (path or URL, never credentials).
    fn describe(&self) -> String;
    /// Several `(offset, length)` ranges; a remote source serves them in one round trip where it can. `RootFile`
    /// joins ranges only across gaps of 8 kB or less, so a source that pays per request may join them further.
    fn read_ranges(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        let size = self.len();
        ranges
            .iter()
            .map(|&(offset, len)| {
                let end = offset.checked_add(len as u64).filter(|&end| end <= size);
                if end.is_none() {
                    return Err(Error::format(
                        offset,
                        format!("read of {len} bytes at byte {offset} runs past the end of the file ({size} bytes)"),
                    ));
                }
                let mut buf = vec![0; len];
                self.read_at(offset, &mut buf)?;
                Ok(buf)
            })
            .collect()
    }
}

pub struct LocalFile {
    file: File,
    len: u64,
    path: String,
}

impl LocalFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok(LocalFile {
            file,
            len,
            path: path.display().to_string(),
        })
    }
}

impl ByteSource for LocalFile {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        positioned_read(&self.file, offset, buf).map_err(Error::Io)
    }

    fn describe(&self) -> String {
        self.path.clone()
    }
}

#[cfg(unix)]
fn positioned_read(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(windows)]
fn positioned_read(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0;
    while done < buf.len() {
        let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short read",
            ));
        }
        done += n;
    }
    Ok(())
}

impl<T: ByteSource + ?Sized> ByteSource for Box<T> {
    fn len(&self) -> u64 {
        (**self).len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        (**self).read_at(offset, buf)
    }

    fn describe(&self) -> String {
        (**self).describe()
    }

    fn read_ranges(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        (**self).read_ranges(ranges)
    }
}

/// One completed read, kept for receipts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadRange {
    pub offset: u64,
    pub length: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReadStats {
    pub requests: u64,
    pub bytes: u64,
    /// Total logical byte ranges read (always tracked, even when [`ReadStats::ranges`] tracing is off).
    pub range_count: u64,
    /// Individual completed ranges when tracing is enabled via [`Counting::trace_ranges`] /
    /// [`crate::RootFile::trace_ranges`]; empty by default so long-running jobs never accumulate
    /// unbounded history.
    pub ranges: Vec<ReadRange>,
}

/// Counts every read that reaches the underlying source. Transport-level
/// overhead (TLS, headers, redirects) is deliberately excluded, matching the
/// `transferred_bytes` semantics of the Python range reader's receipts.
pub struct Counting<S> {
    inner: S,
    requests: AtomicU64,
    bytes: AtomicU64,
    range_count: AtomicU64,
    trace_enabled: AtomicBool,
    trace: Mutex<Option<Vec<ReadRange>>>,
}

impl<S: ByteSource> Counting<S> {
    pub fn new(inner: S) -> Self {
        Counting {
            inner,
            requests: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            range_count: AtomicU64::new(0),
            trace_enabled: AtomicBool::new(false),
            trace: Mutex::new(None),
        }
    }

    /// Enable or disable recording individual [`ReadRange`] entries in [`ReadStats::ranges`].
    ///
    /// Tracing is disabled by default so long-running jobs do not accumulate unbounded history.
    /// Turning tracing off drops any previously recorded ranges; aggregate counters (`requests`,
    /// `bytes`, `range_count`) are always maintained.
    pub fn trace_ranges(&self, on: bool) {
        let mut trace = self.trace.lock().expect("trace lock");
        if on {
            if trace.is_none() {
                *trace = Some(Vec::new());
            }
            self.trace_enabled.store(true, Ordering::Release);
        } else {
            self.trace_enabled.store(false, Ordering::Release);
            *trace = None;
        }
    }

    pub fn stats(&self) -> ReadStats {
        let ranges = if self.trace_enabled.load(Ordering::Acquire) {
            self.trace
                .lock()
                .expect("trace lock")
                .clone()
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        ReadStats {
            requests: self.requests.load(Ordering::Relaxed),
            bytes: self.bytes.load(Ordering::Relaxed),
            range_count: self.range_count.load(Ordering::Relaxed),
            ranges,
        }
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }
}

impl<S: ByteSource> ByteSource for Counting<S> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.inner.read_at(offset, buf)?;
        let len = buf.len() as u64;
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(len, Ordering::Relaxed);
        self.range_count.fetch_add(1, Ordering::Relaxed);
        if self.trace_enabled.load(Ordering::Acquire) {
            if let Some(ranges) = self.trace.lock().expect("trace lock").as_mut() {
                ranges.push(ReadRange {
                    offset,
                    length: len,
                });
            }
        }
        Ok(())
    }

    fn describe(&self) -> String {
        self.inner.describe()
    }

    fn read_ranges(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        let out = self.inner.read_ranges(ranges)?;
        let count = ranges.len() as u64;
        let total_bytes: u64 = ranges.iter().map(|&(_, len)| len as u64).sum();
        self.requests.fetch_add(count, Ordering::Relaxed);
        self.bytes.fetch_add(total_bytes, Ordering::Relaxed);
        self.range_count.fetch_add(count, Ordering::Relaxed);
        if self.trace_enabled.load(Ordering::Acquire) {
            if let Some(trace) = self.trace.lock().expect("trace lock").as_mut() {
                trace.extend(ranges.iter().map(|&(offset, len)| ReadRange {
                    offset,
                    length: len as u64,
                }));
            }
        }
        Ok(out)
    }
}

/// The longest range `joined` makes: 32 MiB.
pub const MOST_JOINED: u64 = 32 * 1024 * 1024;

/// Byte ranges `(offset, length)` sorted and joined where they lie within `gap` of each other, each at most `MOST_JOINED`.
pub fn joined(ranges: &[(u64, usize)], gap: u64) -> Vec<(u64, usize)> {
    let mut sorted = ranges.to_vec();
    sorted.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (at, len) in sorted {
        let end = at.saturating_add(len as u64);
        match out.last_mut() {
            Some((first, last))
                if at <= last.saturating_add(gap)
                    && end.max(*last).saturating_sub(*first) <= MOST_JOINED =>
            {
                *last = end.max(*last);
            }
            _ => out.push((at, end)),
        }
    }
    out.into_iter()
        .map(|(first, last)| (first, (last - first) as usize))
        .collect()
}

/// Returns `true` if `location` is a remote storage URL (`root://`, `davs://`, `https://`, or `http://`).
pub fn is_remote_url(location: &str) -> bool {
    let Some((scheme, _)) = location.trim().split_once("://") else {
        return false;
    };
    scheme.eq_ignore_ascii_case("root")
        || scheme.eq_ignore_ascii_case("davs")
        || scheme.eq_ignore_ascii_case("https")
        || scheme.eq_ignore_ascii_case("http")
}

/// If `location` is a `file://` URL, returns its local filesystem path (percent-decoded); otherwise `None`.
pub fn strip_file_url(location: &str) -> Option<String> {
    let (scheme, rest) = location.split_once("://")?;
    if !scheme.eq_ignore_ascii_case("file") {
        return None;
    }
    let path_raw = rest
        .strip_prefix("localhost")
        .filter(|r| r.is_empty() || r.starts_with('/'))
        .unwrap_or(rest);
    let mut bytes = Vec::with_capacity(path_raw.len());
    let mut slice = path_raw.as_bytes();
    while let Some((&b, tail)) = slice.split_first() {
        slice = tail;
        if b == b'%' && slice.len() >= 2 {
            if let Ok(hex) = std::str::from_utf8(&slice[..2]) {
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    bytes.push(val);
                    slice = &slice[2..];
                    continue;
                }
            }
        }
        bytes.push(b);
    }
    String::from_utf8(bytes).ok()
}

/// In-memory source for unit tests.
pub struct MemorySource(pub Vec<u8>);

impl ByteSource for MemorySource {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let start =
            usize::try_from(offset).map_err(|_| Error::format(offset, "offset too large"))?;
        let end = start
            .checked_add(buf.len())
            .filter(|end| *end <= self.0.len());
        match end {
            Some(end) => {
                buf.copy_from_slice(&self.0[start..end]);
                Ok(())
            }
            None => Err(Error::format(
                offset,
                format!(
                    "read of {} bytes past end of {} bytes",
                    buf.len(),
                    self.0.len()
                ),
            )),
        }
    }

    fn describe(&self) -> String {
        "memory".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_joined_within_the_gap_and_never_past_the_most() {
        assert_eq!(
            joined(&[(100, 10), (0, 10), (15, 5)], 10),
            [(0, 20), (100, 10)]
        );
        assert_eq!(joined(&[(0, 10), (5, 10)], 0), [(0, 15)]);
        let half = (MOST_JOINED / 2) as usize;
        assert_eq!(
            joined(&[(0, half), (half as u64, half), (2 * half as u64, 1)], 0).len(),
            2
        );
        assert!(joined(&[], 8).is_empty());
    }

    #[test]
    fn local_file_read_at_returns_io_error_not_format_error() {
        let dir = std::env::temp_dir().join(format!(
            "hep_root_local_io_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("small.bin");
        std::fs::write(&path, b"hello").unwrap();

        let local = LocalFile::open(&path).unwrap();
        let mut buf = [0u8; 4];
        let err = local.read_at(10, &mut buf).unwrap_err();
        assert!(
            matches!(&err, Error::Io(io_err) if io_err.kind() == std::io::ErrorKind::UnexpectedEof),
            "expected Error::Io(UnexpectedEof), got {err:?}"
        );

        #[cfg(unix)]
        {
            // Opening a directory succeeds on Unix, and positioned_read fails with EISDIR (OS I/O error).
            let dir_source = LocalFile::open(&dir).unwrap();
            let os_err = dir_source.read_at(0, &mut buf).unwrap_err();
            assert!(
                matches!(&os_err, Error::Io(io_err) if io_err.raw_os_error().is_some()),
                "expected Error::Io with OS errno, got {os_err:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn counting_traces_ranges_only_when_enabled_and_always_counts() {
        let c = Counting::new(MemorySource(vec![42u8; 64]));
        let mut buf = [0u8; 8];
        c.read_at(0, &mut buf).unwrap();
        let _ = c.read_ranges(&[(8, 4), (16, 10)]).unwrap();
        let s = c.stats();
        assert_eq!(s.requests, 3);
        assert_eq!(s.range_count, 3);
        assert_eq!(s.bytes, 22);
        assert!(s.ranges.is_empty(), "range tracing must be off by default");

        c.trace_ranges(true);
        c.read_at(4, &mut buf[..2]).unwrap();
        let _ = c.read_ranges(&[(20, 6)]).unwrap();
        let s2 = c.stats();
        assert_eq!(s2.requests, 5);
        assert_eq!(s2.range_count, 5);
        assert_eq!(s2.bytes, 30);
        assert_eq!(
            s2.ranges,
            vec![
                ReadRange {
                    offset: 4,
                    length: 2
                },
                ReadRange {
                    offset: 20,
                    length: 6
                }
            ]
        );

        c.trace_ranges(false);
        c.read_at(0, &mut buf[..1]).unwrap();
        let s3 = c.stats();
        assert_eq!(s3.requests, 6);
        assert_eq!(s3.range_count, 6);
        assert_eq!(s3.bytes, 31);
        assert!(
            s3.ranges.is_empty(),
            "disabling tracing must clear recorded ranges"
        );
    }

    #[test]
    fn is_remote_url_trims_whitespace() {
        assert!(is_remote_url("root://eospublic.cern.ch//eos/file.root"));
        assert!(is_remote_url("  root://eospublic.cern.ch//eos/file.root\n"));
        assert!(is_remote_url("\tHTTPS://example.org/a.root  "));
        assert!(is_remote_url(" davs://server/x.root "));
        assert!(is_remote_url(" http://127.0.0.1:8080/a.root"));
        assert!(!is_remote_url("  file:///tmp/a.root "));
        assert!(!is_remote_url("  /tmp/a.root  "));
    }
}
