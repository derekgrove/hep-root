//! Positioned byte access. Local files and HTTPS replicas implement the same
//! trait; the reader never assumes sequential access so remote reads stay
//! bounded to the ranges it actually needs.

use std::fs::File;
use std::path::Path;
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
        Ok(LocalFile { file, len, path: path.display().to_string() })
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
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short read"));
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
    pub ranges: Vec<ReadRange>,
}

/// Counts every read that reaches the underlying source. Transport-level
/// overhead (TLS, headers, redirects) is deliberately excluded, matching the
/// `transferred_bytes` semantics of the Python range reader's receipts.
pub struct Counting<S> {
    inner: S,
    stats: Mutex<ReadStats>,
}

impl<S: ByteSource> Counting<S> {
    pub fn new(inner: S) -> Self {
        Counting { inner, stats: Mutex::new(ReadStats::default()) }
    }

    pub fn stats(&self) -> ReadStats {
        self.stats.lock().expect("stats lock").clone()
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
        let mut stats = self.stats.lock().expect("stats lock");
        stats.requests += 1;
        stats.bytes += buf.len() as u64;
        stats.ranges.push(ReadRange { offset, length: buf.len() as u64 });
        Ok(())
    }

    fn describe(&self) -> String {
        self.inner.describe()
    }

    fn read_ranges(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        let out = self.inner.read_ranges(ranges)?;
        let mut stats = self.stats.lock().expect("stats lock");
        for &(offset, len) in ranges {
            stats.requests += 1;
            stats.bytes += len as u64;
            stats.ranges.push(ReadRange { offset, length: len as u64 });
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
            Some((first, last)) if at <= last.saturating_add(gap) && end.max(*last).saturating_sub(*first) <= MOST_JOINED => {
                *last = end.max(*last);
            }
            _ => out.push((at, end)),
        }
    }
    out.into_iter().map(|(first, last)| (first, (last - first) as usize)).collect()
}

/// Returns `true` if `location` is a remote storage URL (`root://`, `davs://`, `https://`, or `http://`).
pub fn is_remote_url(location: &str) -> bool {
    let Some((scheme, _)) = location.split_once("://") else {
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
        let start = usize::try_from(offset).map_err(|_| Error::format(offset, "offset too large"))?;
        let end = start.checked_add(buf.len()).filter(|end| *end <= self.0.len());
        match end {
            Some(end) => {
                buf.copy_from_slice(&self.0[start..end]);
                Ok(())
            }
            None => Err(Error::format(offset, format!("read of {} bytes past end of {} bytes", buf.len(), self.0.len()))),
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
        assert_eq!(joined(&[(100, 10), (0, 10), (15, 5)], 10), [(0, 20), (100, 10)]);
        assert_eq!(joined(&[(0, 10), (5, 10)], 0), [(0, 15)]);
        let half = (MOST_JOINED / 2) as usize;
        assert_eq!(joined(&[(0, half), (half as u64, half), (2 * half as u64, 1)], 0).len(), 2);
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
}
