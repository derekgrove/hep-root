//! Arbitrary bytes fed into RFC 7233 `multipart/byteranges` and `Content-Range` parsers.
//!
//! Ensures hostile HTTP range responses never panic, loop unboundedly, or allocate beyond caps.
#![no_main]
#![forbid(unsafe_code)]

use std::io::Cursor;

use hep_root::remote::multipart::{parse_boundary, parse_content_range, parse_parts, NotedReader};
use libfuzzer_sys::fuzz_target;

const MAX_INPUT_BYTES: usize = 256 * 1024;

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_INPUT_BYTES {
        return;
    }

    // 1. Fuzz standalone header parsers directly on arbitrary UTF-8 (lossy) slices.
    let split = (data[0] as usize).min(data.len());
    let (hdr_bytes, rest) = data.split_at(split);
    let hdr_str = String::from_utf8_lossy(hdr_bytes);
    let parsed_boundary = parse_boundary(&hdr_str);
    let _ = parse_content_range(&hdr_str);

    for line in hdr_str.split('\n').take(8) {
        let _ = parse_boundary(line);
        let _ = parse_content_range(line);
    }

    // 2. Fuzz `parse_parts` with both a parsed boundary and a short fuzzer-derived boundary.
    let asked_bytes = if rest.len() >= 4 {
        u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]) as u64
    } else {
        rest.len() as u64
    };
    let body = if rest.len() >= 4 { &rest[4..] } else { rest };

    let boundary = parsed_boundary
        .filter(|b| !b.is_empty())
        .unwrap_or_else(|| "B".to_string());

    let mut noted = NotedReader::new(Cursor::new(body));
    let _ = parse_parts(&mut noted, &boundary, asked_bytes.min(1 << 20));
    assert!(noted.bytes_read <= body.len() as u64);

    // 3. Also test tight `asked_bytes = 0` to exercise payload-cap rejection paths.
    let _ = parse_parts(Cursor::new(body), &boundary, 0);
});
