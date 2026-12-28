//! Bounded RFC 7233 `multipart/byteranges` and `Content-Range` parsing for HTTP range reads.
//!
//! Hostile-server defenses:
//! - Header lines are capped at [`MAX_LINE_BYTES`] (1 KiB).
//! - At most [`MAX_PARTS`] (8,192) parts are accepted per response.
//! - Total payload bytes across all parts are bounded to `2 * asked + 1 MiB` and the underlying
//!   stream is wrapped in `Read::take` so unbounded whitespace/headers cannot cause OOM or hangs.

use std::io::{BufRead, BufReader, Read};

/// One byte range part decoded from a `multipart/byteranges` response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    /// Starting byte offset within the remote file.
    pub offset: u64,
    /// Total file size reported by the part's `Content-Range` header (`bytes a-b/total`), if known.
    pub total: Option<u64>,
    /// Exact payload bytes starting at `offset`.
    pub bytes: Vec<u8>,
}

/// Reader adapter that records total bytes pulled off the wire and captures the first
/// non-`Interrupted` I/O error for retry classification.
pub struct NotedReader<R> {
    pub inner: R,
    pub failed: Option<std::io::Error>,
    pub bytes_read: u64,
}

impl<R> NotedReader<R> {
    pub fn new(inner: R) -> Self {
        Self {
            inner,
            failed: None,
            bytes_read: 0,
        }
    }
}

impl<R: Read> Read for NotedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self.inner.read(buf) {
            Ok(n) => {
                self.bytes_read = self.bytes_read.saturating_add(n as u64);
                Ok(n)
            }
            Err(err) if err.kind() != std::io::ErrorKind::Interrupted => {
                let kind = err.kind();
                self.failed = Some(err);
                Err(kind.into())
            }
            other => other,
        }
    }
}

/// Maximum length of a single header or boundary line inside a multipart body.
pub const MAX_LINE_BYTES: u64 = 1024;
/// Maximum number of parts accepted in one `multipart/byteranges` response.
pub const MAX_PARTS: usize = 8192;
/// Fixed extra overhead margin allowed above `2 * asked` when a server coalesces adjacent ranges.
pub const MAX_OVERHEAD_BYTES: u64 = 1 << 20;

/// Extract the `boundary` parameter from a `Content-Type: multipart/byteranges; boundary=...` header.
pub fn parse_boundary(content_type: &str) -> Option<String> {
    let media = content_type.split(';').next()?.trim();
    if !media.eq_ignore_ascii_case("multipart/byteranges") {
        return None;
    }
    let raw = content_type.split(';').skip(1).find_map(|piece| {
        let (key, value) = piece.trim().split_once('=')?;
        key.trim().eq_ignore_ascii_case("boundary").then_some(value)
    })?;
    let trimmed = raw.trim();
    let plain = if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    };
    if plain.is_empty() || plain.len() > 200 || plain.bytes().any(|b| b == b'\r' || b == b'\n') {
        return None;
    }
    Some(plain.to_owned())
}

/// Parsed `Content-Range` header: `bytes <start>-<end>/<total_or_star>` or `bytes */<total>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentRange {
    /// `bytes first-last/total` (with `length = last - first + 1`).
    Span {
        offset: u64,
        length: u64,
        total: Option<u64>,
    },
    /// `bytes */total` (typically returned on `416 Range Not Satisfiable`).
    Unsatisfied { total: Option<u64> },
}

/// Parse an HTTP `Content-Range` header value (RFC 9110 §14.1, case-insensitive `bytes` unit).
pub fn parse_content_range(value: &str) -> Option<ContentRange> {
    let trimmed = value.trim();
    if !trimmed.get(..5)?.eq_ignore_ascii_case("bytes") {
        return None;
    }
    let rest = &trimmed[5..];
    if !rest.starts_with(|c: char| c.is_ascii_whitespace()) {
        return None;
    }
    let (span, total) = rest.trim().split_once('/')?;
    let total = match total.trim() {
        "*" => None,
        known => Some(known.parse::<u64>().ok()?),
    };
    let span = span.trim();
    if span == "*" {
        return Some(ContentRange::Unsatisfied { total });
    }
    let (first, last) = span.split_once('-')?;
    let first = first.trim().parse::<u64>().ok()?;
    let last = last.trim().parse::<u64>().ok()?;
    let length = last.checked_sub(first)?.checked_add(1)?;
    if total.is_some_and(|total| last >= total) {
        return None;
    }
    Some(ContentRange::Span {
        offset: first,
        length,
        total,
    })
}

const TRUNCATED: &str = "multipart response truncated before closing boundary";
const NOT_MULTIPART: &str = "response body is not valid multipart/byteranges";

/// Read one LF-terminated line bounded to [`MAX_LINE_BYTES`], returning `None` at EOF.
fn read_bounded_line(reader: &mut impl BufRead) -> Result<Option<String>, String> {
    let mut buf = Vec::new();
    let n = reader
        .take(MAX_LINE_BYTES)
        .read_until(b'\n', &mut buf)
        .map_err(|e| e.to_string())?;
    if n == 0 {
        return Ok(None);
    }
    if !buf.ends_with(b"\n") && buf.len() as u64 == MAX_LINE_BYTES {
        return Err("server sent a multipart header line exceeding 1024 bytes".into());
    }
    Ok(Some(String::from_utf8_lossy(&buf).trim_end().to_owned()))
}

/// Decode all [`Part`]s of a `multipart/byteranges` response for a request totaling `asked_bytes`.
///
/// Refuses responses whose cumulative payload exceeds `2 * asked_bytes + 1 MiB` or [`MAX_PARTS`].
pub fn parse_parts(
    reader: impl Read,
    boundary: &str,
    asked_bytes: u64,
) -> Result<Vec<Part>, String> {
    let max_payload = asked_bytes
        .saturating_mul(2)
        .saturating_add(MAX_OVERHEAD_BYTES);
    let max_wire =
        max_payload.saturating_add((MAX_PARTS as u64).saturating_mul(4 * MAX_LINE_BYTES));
    let mut reader = BufReader::new(reader.take(max_wire));
    let open = format!("--{boundary}");
    let close = format!("--{boundary}--");
    let mut parts = Vec::new();
    let mut payload_total = 0u64;

    loop {
        let marker = loop {
            match read_bounded_line(&mut reader)? {
                Some(line) if line.is_empty() => {}
                line => break line,
            }
        };
        match marker {
            None => return Err(TRUNCATED.into()),
            Some(line) if line == close => {
                // Drain a small trailing epilogue / chunked `0\r\n\r\n` terminator so HTTP/1.1
                // keep-alive connection pools observe EOF and reuse the socket.
                let _ = std::io::copy(&mut reader.take(1024), &mut std::io::sink());
                return Ok(parts);
            }
            Some(line) if line == open => {}
            Some(_) => return Err(NOT_MULTIPART.into()),
        }

        let mut span = None;
        let mut header_lines = 0usize;
        while let Some(header) = read_bounded_line(&mut reader)?.filter(|h| !h.is_empty()) {
            header_lines += 1;
            if header_lines > 64 {
                return Err("multipart part contains too many header lines".into());
            }
            let content_range = header
                .split_once(':')
                .filter(|(name, _)| name.trim().eq_ignore_ascii_case("content-range"))
                .and_then(|(_, value)| parse_content_range(value));
            if let Some(ContentRange::Span {
                offset,
                length,
                total,
            }) = content_range
            {
                span = Some((offset, length, total));
            }
        }

        let (offset, length, total) =
            span.ok_or("multipart part is missing a valid Content-Range header")?;
        payload_total = payload_total.saturating_add(length);
        if payload_total > max_payload || parts.len() >= MAX_PARTS {
            return Err("multipart response exceeds allowed byte or part budget".into());
        }
        let expected =
            usize::try_from(length).map_err(|_| "multipart part length overflows usize")?;
        let mut bytes = Vec::with_capacity(expected.min(1 << 20));
        reader
            .by_ref()
            .take(length)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("multipart part body truncated ({})", e.kind()))?;
        if bytes.len() != expected {
            return Err(format!(
                "multipart part body truncated (expected {expected} bytes, got {})",
                bytes.len()
            ));
        }
        // RFC 9110 / RFC 2046 require CRLF before the next boundary; if absent, the declared
        // Content-Range overflowed into the boundary delimiter rather than matching the payload length.
        let mut line_break = Vec::new();
        reader
            .by_ref()
            .take(2)
            .read_to_end(&mut line_break)
            .map_err(|e| e.to_string())?;
        match line_break[..] {
            [b'\r', b'\n'] => {}
            [_, _] => return Err(NOT_MULTIPART.into()),
            _ => return Err(TRUNCATED.into()),
        }
        parts.push(Part {
            offset,
            total,
            bytes,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_multipart(parts: &[(u64, &[u8])], closing: bool) -> Vec<u8> {
        let mut out = Vec::new();
        for &(offset, data) in parts {
            let last = offset + data.len() as u64 - 1;
            let total = (last + 1).max(10_000);
            let hdr = format!(
                "\r\n--BOUND\r\nContent-Type: application/octet-stream\r\nContent-Range: bytes {offset}-{last}/{total}\r\n\r\n"
            );
            out.extend_from_slice(hdr.as_bytes());
            out.extend_from_slice(data);
        }
        if closing {
            out.extend_from_slice(b"\r\n--BOUND--\r\n");
        }
        out
    }

    #[test]
    fn boundary_and_content_range_parsing() {
        assert_eq!(
            parse_boundary("multipart/byteranges; boundary=EOS").as_deref(),
            Some("EOS")
        );
        assert_eq!(
            parse_boundary("Multipart/Byteranges; charset=utf-8; Boundary=\"a b\"").as_deref(),
            Some("a b")
        );
        assert_eq!(parse_boundary("application/octet-stream; boundary=X"), None);
        assert_eq!(parse_boundary("multipart/byteranges; boundary="), None);

        assert_eq!(
            parse_content_range("bytes 10-19/100"),
            Some(ContentRange::Span {
                offset: 10,
                length: 10,
                total: Some(100)
            })
        );
        assert_eq!(
            parse_content_range("Bytes 10-19/100"),
            Some(ContentRange::Span {
                offset: 10,
                length: 10,
                total: Some(100)
            })
        );
        assert_eq!(
            parse_content_range("BYTES 0-0/*"),
            Some(ContentRange::Span {
                offset: 0,
                length: 1,
                total: None
            })
        );
        assert_eq!(
            parse_content_range("ByTeS */0"),
            Some(ContentRange::Unsatisfied { total: Some(0) })
        );
        assert_eq!(parse_content_range("bytes10-19/100"), None);
        assert_eq!(parse_content_range("ébytes 0-0/1"), None);
        assert_eq!(
            parse_content_range("bytes 0-0/*"),
            Some(ContentRange::Span {
                offset: 0,
                length: 1,
                total: None
            })
        );
        assert_eq!(
            parse_content_range("bytes */0"),
            Some(ContentRange::Unsatisfied { total: Some(0) })
        );
        assert_eq!(parse_content_range("bytes 9-3/10"), None);
        assert_eq!(parse_content_range("bytes 5-15/10"), None);
    }

    #[test]
    fn parses_binary_parts_containing_boundary_sequences() {
        let tricky = b"\r\n--BOUND\r\n\n\n--BOUND--";
        let wire = build_multipart(
            &[(10, b"hello"), (500, tricky), (0, &[0, 255, 10, 13])],
            true,
        );
        let decoded = parse_parts(&wire[..], "BOUND", 64).unwrap();
        assert_eq!(decoded.len(), 3);
        assert_eq!(
            decoded[0],
            Part {
                offset: 10,
                total: Some(10_000),
                bytes: b"hello".to_vec()
            }
        );
        assert_eq!(
            decoded[1],
            Part {
                offset: 500,
                total: Some(10_000),
                bytes: tricky.to_vec()
            }
        );
        assert_eq!(
            decoded[2],
            Part {
                offset: 0,
                total: Some(10_000),
                bytes: vec![0, 255, 10, 13]
            }
        );

        // Case-insensitive `Bytes` unit inside multipart part headers and unknown `*` total.
        let mixed_case = b"--BOUND\r\nContent-Range: Bytes 10-14/100\r\n\r\nhello\r\n--BOUND\r\nContent-Range: bytes 0-1/*\r\n\r\nhi\r\n--BOUND--\r\n";
        let decoded2 = parse_parts(&mixed_case[..], "BOUND", 7).unwrap();
        assert_eq!(
            decoded2,
            vec![
                Part {
                    offset: 10,
                    total: Some(100),
                    bytes: b"hello".to_vec()
                },
                Part {
                    offset: 0,
                    total: None,
                    bytes: b"hi".to_vec()
                }
            ]
        );
    }

    #[test]
    fn every_truncation_of_a_multipart_body_is_an_error() {
        let wire = build_multipart(
            &[(10, b"hello"), (500, b"\r\n--BOUND--\r\n"), (0, b"x")],
            true,
        );
        let complete = wire.len() - "\r\n".len();
        for end in 0..complete {
            let err = parse_parts(&wire[..end], "BOUND", 64).unwrap_err();
            // Truncating mid-boundary produces an unrecognized marker; all other truncations report truncation or missing Content-Range.
            let known = ["truncated", "not valid", "missing a valid Content-Range"];
            assert!(known.iter().any(|k| err.contains(k)), "{end}: {err}");
        }
        for end in complete..=wire.len() {
            assert_eq!(parse_parts(&wire[..end], "BOUND", 64).unwrap().len(), 3);
        }
    }

    #[test]
    fn part_lengths_and_header_counts_are_bounded() {
        let part = |range: &str, headers: usize| {
            let padding = "X-Pad: 1\r\n".repeat(headers);
            let wire =
                format!("--B\r\n{padding}Content-Range: bytes {range}\r\n\r\nabc\r\n--B--\r\n");
            parse_parts(wire.as_bytes(), "B", 3)
        };
        assert_eq!(part("0-2/3", 63).unwrap()[0].bytes, b"abc");
        assert!(part("0-2/3", 64).unwrap_err().contains("too many header"));
        // Reject parts whose declared Content-Range length disagrees with the actual payload bytes.
        assert!(part("0-1/3", 0).unwrap_err().contains("not valid"));
        assert!(part("0-3/4", 0).unwrap_err().contains("not valid"));
        assert!(part("0-4/5", 0).unwrap_err().contains("not valid"));
        assert!(part("0-99/100", 0).unwrap_err().contains("truncated"));
        assert!(part("0-18446744073709551614/*", 0)
            .unwrap_err()
            .contains("budget"));
        for invalid in ["0-18446744073709551615/*", "3-2/9", "0-3/3", "*/3", "0-2"] {
            let err = part(invalid, 0).unwrap_err();
            assert!(err.contains("missing a valid Content-Range"), "{err}");
        }

        let empty_budget = "--B\r\nContent-Range: bytes 0-0/1\r\n\r\nx\r\n".repeat(MAX_PARTS + 1);
        let err = parse_parts(empty_budget.as_bytes(), "B", 1).unwrap_err();
        assert!(err.contains("budget"), "{err}");
    }

    #[test]
    fn rejects_hostile_or_malformed_multipart_bodies() {
        let valid = build_multipart(&[(10, b"abcdef")], true);
        assert!(parse_parts(&valid[..valid.len() - 15], "BOUND", 6)
            .unwrap_err()
            .contains("truncated"));
        assert!(parse_parts(&valid[..], "WRONG", 6)
            .unwrap_err()
            .contains("not valid"));

        // Clean EOF without closing `--BOUND--` boundary must error as truncated (not Ok(partial)).
        let no_close = build_multipart(&[(10, b"abcdef")], false);
        let err = parse_parts(&no_close[..], "BOUND", 6).unwrap_err();
        assert!(err.contains("truncated before closing boundary"), "{err}");

        // Hostile large Content-Range followed by immediate EOF must fail without allocating declared len.
        let bogus_huge = b"--BOUND\r\nContent-Range: bytes 0-99999999/100000000\r\n\r\nabc";
        let err_huge = parse_parts(&bogus_huge[..], "BOUND", 60_000_000).unwrap_err();
        assert!(err_huge.contains("truncated"), "{err_huge}");

        let missing_cr = b"--BOUND\r\nContent-Type: text/plain\r\n\r\nabc\r\n--BOUND--\r\n";
        assert!(parse_parts(&missing_cr[..], "BOUND", 3)
            .unwrap_err()
            .contains("Content-Range"));

        let oversized = vec![0xABu8; (MAX_OVERHEAD_BYTES as usize) * 2 + 128];
        let wire = build_multipart(&[(0, &oversized)], true);
        assert!(parse_parts(&wire[..], "BOUND", 4)
            .unwrap_err()
            .contains("budget"));

        let long_hdr = format!("--BOUND\r\nX-Pad: {}\r\n\r\n", "a".repeat(2048));
        assert!(parse_parts(long_hdr.as_bytes(), "BOUND", 4)
            .unwrap_err()
            .contains("1024"));
    }
}
