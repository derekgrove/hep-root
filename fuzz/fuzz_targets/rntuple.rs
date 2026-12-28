//! RNTuple envelopes and pages from arbitrary bytes. The first byte selects what is fuzzed:
//!
//! - even: one page. Then the column type (two bytes), bits per element (two), the element count (four), and the
//!   page's bytes on disk; `Real32Quant` columns span [-1, 1].
//! - odd: a whole RNTuple. Then nine little-endian u64: the anchor's header (offset, bytes on disk, bytes
//!   uncompressed), footer (the same) and maximum key size, and the offset and length of one page list; then the bytes
//!   the offsets point into. The checksums of the envelopes that are stored uncompressed are re-computed (and the
//!   header checksum the footer and the page list repeat), so that changed bytes reach the parsers; then every
//!   top-level field is read over its first 64 entries.
#![no_main]

use hep_root::rntuple::{decode_page, open_with_anchor, read_field_from, xxh3, Anchor};
use hep_root::source::MemorySource;
use libfuzzer_sys::fuzz_target;

/// Re-computes the checksum at the end of the envelope at `offset` of `len` bytes, when it lies within `data`.
fn seal(data: &mut [u8], offset: u64, len: u64) -> Option<u64> {
    let (start, len) = (usize::try_from(offset).ok()?, usize::try_from(len).ok()?);
    let end = start
        .checked_add(len)
        .filter(|&e| e <= data.len() && len >= 16)?;
    let sum = xxh3(&data[start..end - 8]);
    data[end - 8..end].copy_from_slice(&sum.to_le_bytes());
    Some(sum)
}

fuzz_target!(|input: &[u8]| {
    let [selector, rest @ ..] = input else { return };
    if selector % 2 == 0 {
        let [a, b, c, d, e, f, g, h, body @ ..] = rest else {
            return;
        };
        let elements = u32::from_le_bytes([*e, *f, *g, *h]) % (1 << 16);
        let _ = decode_page(
            u16::from_le_bytes([*a, *b]),
            u16::from_le_bytes([*c, *d]),
            Some((-1.0, 1.0)),
            body,
            elements,
        );
        return;
    }
    if rest.len() < 72 {
        return;
    }
    let word = |k: usize| u64::from_le_bytes(rest[8 * k..8 * k + 8].try_into().unwrap());
    let anchor = Anchor {
        version: [1, 0, 1, 0],
        seek_header: word(0),
        nbytes_header: word(1),
        len_header: word(2),
        seek_footer: word(3),
        nbytes_footer: word(4),
        len_footer: word(5),
        max_key_size: word(6),
    };
    let mut data = rest[72..].to_vec();
    if anchor.nbytes_header == anchor.len_header {
        if let Some(header) = seal(&mut data, anchor.seek_header, anchor.len_header) {
            // The footer and the page list each repeat the header's checksum after their first 16 and 8 bytes.
            for (offset, len, at) in [
                (anchor.seek_footer, anchor.len_footer, 16),
                (word(7), word(8), 8),
            ] {
                if let Some(start) = usize::try_from(offset).ok().and_then(|o| o.checked_add(at)) {
                    if start.checked_add(8).is_some_and(|end| end <= data.len())
                        && len >= at as u64 + 16
                    {
                        data[start..start + 8].copy_from_slice(&header.to_le_bytes());
                    }
                }
            }
        }
    }
    if anchor.nbytes_footer == anchor.len_footer {
        seal(&mut data, anchor.seek_footer, anchor.len_footer);
    }
    seal(&mut data, word(7), word(8));
    let source = MemorySource(data);
    let Ok(ntuple) = open_with_anchor(&source, anchor, "fuzz") else {
        return;
    };
    let last = ntuple.entries.min(64);
    for field in ntuple.top_fields() {
        // Fields whose values hold many elements each (large arrays) are skipped: reading them is meant to take
        // memory in proportion.
        let mut repetitions = 1u64;
        let mut stack = vec![field.id];
        while let Some(id) = stack.pop() {
            repetitions = repetitions.saturating_mul(ntuple.fields[id].repetitions.max(1));
            stack.extend(&ntuple.fields[id].children);
        }
        if repetitions > 4096 {
            continue;
        }
        if let Ok(values) = read_field_from(&source, &ntuple, &field.name, 0, last) {
            assert_eq!(values.len() as u64, last);
        }
    }
});
