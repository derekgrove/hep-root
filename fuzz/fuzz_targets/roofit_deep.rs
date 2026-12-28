//! Arbitrary bytes parsed by the v0.6.0 RooFit / RooStats extractors (`parse_data_hist`, `parse_data_set`,
//! `parse_hist_pdf`, `parse_formula_var`, `parse_model_config`, `parse_hypo_test_result`,
//! `parse_hypo_test_inverter_result`, `parse_workspace`, and `Workspace::diff`).
//!
//! Input layout (capped at 256 KiB):
//! - byte 0: selector (`selector % 16`)
//! - bytes 1..3: object buffer origin (`u16` BE, the key length)
//! - selectors 0..=7: parse remaining bytes using the real `tests/vectors/roofit_v06.root` streamer infos
//!   (0 `DataHist`, 1 `DataSet`, 2 `HistPdf`, 3 `FormulaVar`, 4 `ModelConfig`, 5 `HypoTestResult`,
//!   6 `HypoTestInverterResult`, 7 `Workspace` + `Workspace::diff`)
//! - selectors 8..=15: 2-byte `record_origin`, 4-byte `record_len`, `StreamerInfo` record bytes, then object
//!   bytes, so fuzz-mutated streamer infos drive every parser (8..=15 map to 0..=7).
#![no_main]
#![forbid(unsafe_code)]

use std::sync::OnceLock;

use hep_root::streamer_info::parse_streamer_infos;
use hep_root::{roofit, LocalFile, RootFile, StreamerInfo, Workspace};
use libfuzzer_sys::fuzz_target;

const MAX_INPUT_BYTES: usize = 256 * 1024;

fn fixture_infos() -> &'static [StreamerInfo] {
    static INFOS: OnceLock<Vec<StreamerInfo>> = OnceLock::new();
    INFOS.get_or_init(|| {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/vectors/roofit_v06.root"
        );
        RootFile::open(LocalFile::open(path).unwrap())
            .unwrap()
            .streamer_infos()
            .unwrap()
    })
}

fn baseline_workspace() -> &'static Workspace {
    static WS: OnceLock<Workspace> = OnceLock::new();
    WS.get_or_init(|| {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/vectors/roofit_v06.root"
        );
        RootFile::open(LocalFile::open(path).unwrap())
            .unwrap()
            .workspace_at("w")
            .unwrap()
    })
}

fn read(which: u8, infos: &[StreamerInfo], object: &[u8], origin: u64) {
    match which {
        0 => {
            if let Ok(dh) = roofit::parse_data_hist(infos, object, origin) {
                assert_eq!(dh.bin_errors().len(), dh.weights.len());
                assert_eq!(dh.num_bins(), dh.weights.len());
            }
        }
        1 => {
            if let Ok(ds) = roofit::parse_data_set(infos, object, origin) {
                let _ = ds.real_column("mass");
                let _ = ds.category_column("channel");
            }
        }
        2 => {
            if let Ok(hp) = roofit::parse_hist_pdf(infos, object, origin) {
                assert_eq!(hp.data_hist.bin_errors().len(), hp.data_hist.weights.len());
            }
        }
        3 => {
            let _ = roofit::parse_formula_var(infos, object, origin);
        }
        4 => {
            let _ = roofit::parse_model_config(infos, object, origin);
        }
        5 => {
            if let Ok(htr) = roofit::parse_hypo_test_result(infos, object, origin) {
                let _ = (htr.cl_b(), htr.cls_b(), htr.cl_s());
            }
        }
        6 => {
            if let Ok(htir) = roofit::parse_hypo_test_inverter_result(infos, object, origin) {
                for p in &htir.points {
                    let _ = p.result.cl_s();
                }
            }
        }
        _ => {
            if let Ok(w) = roofit::parse_workspace(infos, object, origin) {
                for n in &w.nodes {
                    assert!(w.class_of(&n.name).is_some());
                }
                assert!(w.diff(&w).is_empty());
                let base = baseline_workspace();
                let _ = base.diff(&w);
                let _ = w.diff(base);
            }
        }
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_BYTES {
        return;
    }
    let [selector, a, b, rest @ ..] = data else {
        return;
    };
    let origin = u16::from_be_bytes([*a, *b]) as u64;
    match selector % 16 {
        which @ 0..=7 => read(which, fixture_infos(), rest, origin),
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
            read(which - 8, &infos, object, origin);
        }
    }
});
