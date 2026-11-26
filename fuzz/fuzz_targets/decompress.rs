//! Arbitrary bytes as a compressed object: the object's length (three bytes, so less than 16 MiB) and its body, a
//! sequence of blocks with ROOT's 9-byte headers (zlib, LZ4, zstd, XZ).
#![no_main]

use hep_root::decompress::{decompress, decompress_prefix};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let [a, b, c, body @ ..] = data else { return };
    let len = u32::from_le_bytes([*a, *b, *c, 0]) as usize;
    if let Ok(object) = decompress(body, len) {
        assert_eq!(object.len(), len);
        // The start of an object read on its own is the start of the object (of an empty one nothing is read, so
        // its body may be anything).
        if let (true, Ok(Some(prefix))) = (len > 0, decompress_prefix(body, 64)) {
            assert!(object.starts_with(&prefix));
        }
    } else {
        let _ = decompress_prefix(body, 64);
    }
});
