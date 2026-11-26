//! Arbitrary bytes as the object of a RooFit key, read by the streamer-driven reader with the streamer infos of
//! `tests/vectors/roofit-6.38.root`, or as a file's list of streamer infos. The input is a selector byte, the
//! object's buffer origin (two bytes, the key length) and the object bytes.
#![no_main]

use std::sync::OnceLock;

use hep_root::streamer_info::parse_streamer_infos;
use hep_root::{roofit, LocalFile, RootFile, StreamerInfo};
use libfuzzer_sys::fuzz_target;

fn infos() -> &'static [StreamerInfo] {
    static INFOS: OnceLock<Vec<StreamerInfo>> = OnceLock::new();
    INFOS.get_or_init(|| {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/vectors/roofit-6.38.root");
        RootFile::open(LocalFile::open(path).unwrap()).unwrap().streamer_infos().unwrap()
    })
}

fuzz_target!(|data: &[u8]| {
    let [selector, a, b, object @ ..] = data else { return };
    let origin = u16::from_be_bytes([*a, *b]) as u64;
    match selector % 5 {
        0 => {
            if let Ok(fit) = roofit::parse_fit_result(infos(), object, origin) {
                let n = fit.final_parameters.len();
                assert!(fit.correlation.is_empty() || fit.correlation.len() == n * n);
                if let Some(first) = fit.final_parameters.first() {
                    let _ = fit.correlation_between(&first.name, &first.name);
                }
            }
        }
        1 => drop(roofit::parse_variables(infos(), "RooArgSet", object, origin)),
        2 => drop(roofit::parse_variables(infos(), "RooArgList", object, origin)),
        3 => {
            if let Ok(w) = roofit::parse_workspace(infos(), object, origin) {
                for n in &w.nodes {
                    assert!(w.class_of(&n.name).is_some());
                }
            }
        }
        _ => drop(parse_streamer_infos(object, origin)),
    }
});
