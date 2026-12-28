//! Arbitrary bytes as the object of a graph key: a class selector byte, the buffer origin (two bytes) and the
//! object bytes.
#![no_main]

use hep_root::graph::parse_graph;
use libfuzzer_sys::fuzz_target;

const CLASSES: [&str; 3] = ["TGraph", "TGraphErrors", "TGraphAsymmErrors"];

fuzz_target!(|data: &[u8]| {
    let [selector, a, b, object @ ..] = data else {
        return;
    };
    let class = CLASSES[*selector as usize % CLASSES.len()];
    if let Ok(g) = parse_graph(class, object, u16::from_be_bytes([*a, *b]) as u64) {
        assert_eq!(g.x.len(), g.y.len());
        for errors in [&g.ex_low, &g.ex_high, &g.ey_low, &g.ey_high] {
            assert!(errors.is_empty() || errors.len() == g.x.len());
        }
    }
});
