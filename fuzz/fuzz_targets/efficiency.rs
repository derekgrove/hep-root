//! Arbitrary bytes as the object of a `TEfficiency` key: the buffer origin (two bytes) and the object bytes.
#![no_main]

use hep_root::efficiency::parse_efficiency;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let [a, b, object @ ..] = data else { return };
    if let Ok(e) = parse_efficiency("TEfficiency", object, u16::from_be_bytes([*a, *b]) as u64) {
        assert_eq!(e.passed.contents().len(), e.total.contents().len());
        let _ = (e.dimension(), e.passed.axes(), e.total.sumw2());
    }
});
