//! Arbitrary bytes as the object of a `TProfile` or `TProfile2D` key: a class selector byte, the buffer origin (two
//! bytes) and the object bytes.
#![no_main]

use hep_root::profile::{parse_profile, parse_profile2d};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let [selector, a, b, object @ ..] = data else {
        return;
    };
    let origin = u16::from_be_bytes([*a, *b]) as u64;
    let bins = if selector % 2 == 0 {
        parse_profile("TProfile", object, origin).ok().map(|p| {
            let _ = (p.values(), p.errors());
            p.bins
        })
    } else {
        parse_profile2d("TProfile2D", object, origin)
            .ok()
            .map(|p| p.bins)
    };
    if let Some(bins) = bins {
        for cell in 0..=bins.bin_entries.len() {
            let _ = (
                bins.content(cell),
                bins.error(cell),
                bins.effective_entries(cell),
            );
        }
    }
});
