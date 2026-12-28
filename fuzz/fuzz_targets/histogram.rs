//! Arbitrary bytes as the object of a key of every histogram class. The input is a class selector byte, the
//! object's buffer origin (two bytes, the key length) and the object bytes.
#![no_main]

use hep_root::histogram::{parse_histogram, parse_histogram1d, AnyHistogram};
use libfuzzer_sys::fuzz_target;

const CLASSES: [&str; 18] = [
    "TH1C", "TH1S", "TH1I", "TH1L", "TH1F", "TH1D", "TH2C", "TH2S", "TH2I", "TH2L", "TH2F", "TH2D",
    "TH3C", "TH3S", "TH3I", "TH3L", "TH3F", "TH3D",
];

fuzz_target!(|data: &[u8]| {
    let [selector, a, b, object @ ..] = data else {
        return;
    };
    let class = CLASSES[*selector as usize % CLASSES.len()];
    let origin = u16::from_be_bytes([*a, *b]) as u64;
    match parse_histogram(class, object, origin) {
        Ok(AnyHistogram::One(h)) => {
            let _ = (
                h.values(),
                h.variances(),
                h.errors(),
                h.x_axis.bin_edges(),
                h.x_axis.label(1),
            );
            // Compared by their Debug text: a NaN content is not equal to itself.
            let again = parse_histogram1d(class, object, origin).ok();
            assert_eq!(format!("{again:?}"), format!("{:?}", Some(h)));
        }
        Ok(AnyHistogram::Two(h)) => {
            let cell = h
                .cell(h.x_axis.bins + 1, h.y_axis.bins + 1)
                .expect("the last cell");
            assert_eq!(cell + 1, h.contents.len());
            let _ = h.variance(cell);
        }
        Ok(AnyHistogram::Three(h)) => {
            let cell = h
                .cell(h.x_axis.bins + 1, h.y_axis.bins + 1, h.z_axis.bins + 1)
                .expect("the last cell");
            assert_eq!(cell + 1, h.contents.len());
            let _ = (h.variance(cell), h.y_axis.bin_edges());
        }
        Err(_) => {}
    }
});
