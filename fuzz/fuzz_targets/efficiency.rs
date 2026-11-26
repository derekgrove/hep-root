//! Arbitrary bytes as the object of a `TEfficiency` key: the buffer origin (two bytes) and the object bytes. The
//! interval of the first bins of an efficiency read is computed too (Feldman-Cousins only up to 1000 total events,
//! whose time grows with their number).
#![no_main]

use hep_root::efficiency::parse_efficiency;
use hep_root::EfficiencyStatistic;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let [a, b, object @ ..] = data else { return };
    if let Ok(e) = parse_efficiency("TEfficiency", object, u16::from_be_bytes([*a, *b]) as u64) {
        assert_eq!(e.passed.contents().len(), e.total.contents().len());
        let _ = (e.dimension(), e.passed.axes(), e.total.sumw2());
        for (bin, &total) in e.total.contents().iter().enumerate().take(8) {
            if e.statistic != EfficiencyStatistic::FeldmanCousins || total.abs() <= 1000.0 {
                let _ = e.interval(bin);
            }
        }
        assert!(e.interval(e.total.contents().len()).is_err());
    }
});
