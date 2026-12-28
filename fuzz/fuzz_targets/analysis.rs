//! Arbitrary bytes as v0.5.0 analysis objects (`TParameter<T>`, `TObjString`, `TNamed`, `TVectorT`,
//! `TMatrixT`, `TMatrixTSym`, `TProfile3D`, `TGraph2D*`, `THnSparse*`, `THn*`, `TList`, `TMap`) and full-file
//! dispatch via `classify`.
#![no_main]

use hep_root::analysis::{
    parse_matrix, parse_named, parse_nd_histogram, parse_obj_string, parse_parameter,
    parse_sparse_histogram, parse_vector,
};
use hep_root::graph::parse_graph2d;
use hep_root::profile::parse_profile3d;
use hep_root::source::MemorySource;
use hep_root::{classify, ObjectKind, RootFile};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|input: &[u8]| {
    let [selector, data @ ..] = input else { return };
    match selector % 12 {
        0 => {
            let _ = parse_parameter("TParameter<double>", data, 0);
            let _ = parse_parameter("TParameter<Long64_t>", data, 0);
            let _ = parse_parameter("TParameter<bool>", data, 0);
        }
        1 => {
            let _ = parse_obj_string("TObjString", data, 0);
            let _ = parse_named("TNamed", data, 0);
        }
        2 => {
            let _ = parse_vector("TVectorT<double>", data, 0);
            let _ = parse_vector("TVectorT<float>", data, 0);
        }
        3 => {
            let _ = parse_matrix("TMatrixT<double>", data, 0);
            let _ = parse_matrix("TMatrixT<float>", data, 0);
        }
        4 => {
            let _ = parse_matrix("TMatrixTSym<double>", data, 0);
            let _ = parse_matrix("TMatrixTSym<float>", data, 0);
        }
        5 => {
            let _ = parse_profile3d("TProfile3D", data, 0);
        }
        6 => {
            let _ = parse_graph2d("TGraph2D", data, 0);
            let _ = parse_graph2d("TGraph2DErrors", data, 0);
            let _ = parse_graph2d("TGraph2DAsymmErrors", data, 0);
        }
        7 => {
            let _ = parse_sparse_histogram("THnSparseT<TArrayD>", data, 0);
            let _ = parse_sparse_histogram("THnSparseT<TArrayI>", data, 0);
        }
        8 => {
            let _ = parse_nd_histogram("THnT<double>", data, 0);
            let _ = parse_nd_histogram("THnT<float>", data, 0);
        }
        _ => {
            let Ok(file) = RootFile::open(MemorySource(data.to_vec())) else {
                return;
            };
            for key in file.keys().iter().take(16) {
                match classify(&key.class_name) {
                    ObjectKind::Parameter => {
                        let _ = file.parameter(key);
                    }
                    ObjectKind::ObjString => {
                        let _ = file.obj_string(key);
                    }
                    ObjectKind::Named => {
                        let _ = file.named(key);
                    }
                    ObjectKind::Vector => {
                        let _ = file.vector(key);
                    }
                    ObjectKind::Matrix => {
                        let _ = file.matrix(key);
                    }
                    ObjectKind::Collection => {
                        let _ = file.collection(key);
                    }
                    ObjectKind::Map => {
                        let _ = file.map(key);
                    }
                    ObjectKind::SparseHistogram => {
                        let _ = file.sparse_histogram(key);
                    }
                    ObjectKind::NdHistogram => {
                        let _ = file.nd_histogram(key);
                    }
                    ObjectKind::Profile { dimension: 3 } => {
                        let _ = file.profile3d(key);
                    }
                    ObjectKind::Graph2D => {
                        let _ = file.graph2d(key);
                    }
                    _ => {
                        let _ = file.read_streamed(key);
                    }
                }
            }
        }
    }
});
