//! Arbitrary bytes as the object of a RooFit key, read by the streamer-driven reader. The input is a selector byte,
//! the object's buffer origin (two bytes, the key length), then:
//!
//! - selectors 0 to 4 (modulo 10): the object bytes, read with the streamer infos of `tests/vectors/roofit-6.38.root`
//!   as a fit result, a set, a list, a workspace, or (4) as a file's list of streamer infos;
//! - selectors 5 to 9: the record's origin (two bytes), the length of a streamer-info record (four bytes), that
//!   record, then the object bytes, read with the streamer infos parsed from that record, so mutated infos drive the reader
//!   (5 fit result, 6 set, 7 list, 8 workspace, 9 the record alone).
#![no_main]

use std::sync::OnceLock;

use hep_root::streamer_info::parse_streamer_infos;
use hep_root::{roofit, LocalFile, RootFile, StreamerInfo};
use libfuzzer_sys::fuzz_target;

fn infos() -> &'static [StreamerInfo] {
    static INFOS: OnceLock<Vec<StreamerInfo>> = OnceLock::new();
    INFOS.get_or_init(|| {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/vectors/roofit-6.38.root"
        );
        RootFile::open(LocalFile::open(path).unwrap())
            .unwrap()
            .streamer_infos()
            .unwrap()
    })
}

fn read(which: u8, infos: &[StreamerInfo], object: &[u8], origin: u64) {
    match which {
        0 => {
            if let Ok(fit) = roofit::parse_fit_result(infos, object, origin) {
                let n = fit.final_parameters.len();
                assert!(fit.correlation.is_empty() || fit.correlation.len() == n * n);
                if let Some(first) = fit.final_parameters.first() {
                    let _ = fit.correlation_between(&first.name, &first.name);
                }
            }
        }
        1 => drop(roofit::parse_variables(infos, "RooArgSet", object, origin)),
        2 => drop(roofit::parse_variables(infos, "RooArgList", object, origin)),
        _ => {
            if let Ok(w) = roofit::parse_workspace(infos, object, origin) {
                for n in &w.nodes {
                    assert!(w.class_of(&n.name).is_some());
                }
            }
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let [selector, a, b, rest @ ..] = data else {
        return;
    };
    let origin = u16::from_be_bytes([*a, *b]) as u64;
    match selector % 10 {
        4 => drop(parse_streamer_infos(rest, origin)),
        which @ 0..=3 => read(which, infos(), rest, origin),
        which => {
            let [c, d, l0, l1, l2, l3, rest @ ..] = rest else {
                return;
            };
            let record_origin = u16::from_be_bytes([*c, *d]) as u64;
            let len = (u32::from_be_bytes([*l0, *l1, *l2, *l3]) as usize).min(rest.len());
            let (record, object) = rest.split_at(len);
            let Ok(infos) = parse_streamer_infos(record, record_origin) else {
                return;
            };
            if which < 9 {
                read(which - 5, &infos, object, origin);
            }
        }
    }
});
