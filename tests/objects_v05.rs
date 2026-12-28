//! Integration tests for hep-root v0.5.0 Workstream 2:
//! - Public streamer-driven object engine (`StreamerTable`, `read_streamed`, `Object`/`Value` accessors,
//!   base classes in member-wise STL containers, `Double32_t`/`Float16_t` ranges, `TMap`/`TObjString`/`TMatrixTSym<float>`)
//! - First-class readers for `TParameter<T>`, `TObjString`, `TNamed`, `TVectorT<T>`, `TMatrixT<T>`,
//!   `TMatrixTSym<T>`, `TList`/`THashList`/`TObjArray`, `TMap`, `THnSparse*`, `THn*`, `TProfile3D`, `TGraph2D*`
//! - Unsplit `TTree` object branches and `std::vector<Object>` branches (`read_object_entry`, `read_object_range`,
//!   `read_object_range_with_table`)
//!
//! Every numeric and structural value is verified against `tests/vectors/analysis_objects_root_values.txt`,
//! produced by ROOT 6.38.04 reading back `tests/vectors/analysis_objects.root`.

use std::collections::BTreeMap;

use hep_root::analysis::{
    parse_matrix, parse_named, parse_nd_histogram, parse_obj_string, parse_parameter,
    parse_sparse_histogram, parse_vector, ParameterValue,
};
use hep_root::graph::parse_graph2d;
use hep_root::members::{parse_object, StreamerTable};
use hep_root::profile::parse_profile3d;
use hep_root::streamer_info::{stl, types, ElementKind, StreamerElement, StreamerInfo};
use hep_root::tree_objects::{is_object_branch, is_object_vector_branch};
use hep_root::{classify, Error, LocalFile, ObjectKind, ProfileErrorMode, RootFile};

fn open() -> RootFile<LocalFile> {
    RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/analysis_objects.root"
        ))
        .unwrap(),
    )
    .unwrap()
}

fn ref_lines(tag: &str) -> Vec<Vec<&'static str>> {
    let text = include_str!("vectors/analysis_objects_root_values.txt");
    let out: Vec<Vec<&'static str>> = text
        .lines()
        .filter_map(|line| {
            let mut parts = line.split(' ');
            (parts.next() == Some(tag)).then(|| parts.collect())
        })
        .collect();
    assert!(!out.is_empty(), "no {tag} lines in reference file");
    out
}

fn close(ours: f64, root: f64, what: &str) {
    let tol = 1e-12 * ours.abs().max(root.abs()).max(1e-12);
    assert!(
        (ours - root).abs() <= tol || (ours.is_nan() && root.is_nan()),
        "{what}: hep-root={ours:?}, ROOT={root:?}"
    );
}

#[test]
fn parameters_match_root() {
    let file = open();
    for row in ref_lines("param") {
        let (path, name, raw) = (row[0], row[1], row[2]);
        let p = file.parameter_at(path).unwrap();
        assert_eq!(p.name, name, "{path}");
        match p.value {
            ParameterValue::Bool(b) => {
                assert_eq!(p.value.as_bool(), Some(b));
                assert_eq!(b, raw == "1", "{path}");
            }
            ParameterValue::Int(v) => {
                assert_eq!(p.value.as_i64(), Some(v));
                assert_eq!(v, raw.parse::<i64>().unwrap(), "{path}");
            }
            ParameterValue::UInt(v) => {
                assert_eq!(p.value.as_u64(), Some(v));
                assert_eq!(v, raw.parse::<u64>().unwrap(), "{path}");
            }
            ParameterValue::Float(v) => {
                assert_eq!(p.value.as_f64(), Some(v));
                assert_eq!(v, raw.parse::<f64>().unwrap(), "{path}");
            }
            other => panic!("unexpected ParameterValue {other:?}"),
        }
    }
    assert_eq!(
        file.parameter_at("params/p_bool_true")
            .unwrap()
            .value
            .as_bool(),
        Some(true)
    );
    assert_eq!(
        file.parameter_at("params/p_bool_false")
            .unwrap()
            .value
            .as_bool(),
        Some(false)
    );
    assert!(file
        .parameter_at("params/p_int")
        .unwrap()
        .value
        .as_f64()
        .is_none());
}

#[test]
fn obj_string_and_named_match_root() {
    let file = open();
    let os = file.obj_string_at("meta/str").unwrap();
    assert_eq!(os.unique_id, 42);
    assert_eq!(os.value, "hep-root v0.5 analysis fixture");

    let nm = file.named_at("meta/named").unwrap();
    assert_eq!(nm.name, "meta_named");
    assert_eq!(nm.title, "descriptor title");

    // Also readable generically through read_streamed.
    let s_os = file.read_streamed_at("meta/str").unwrap();
    assert_eq!(s_os.root().class, "TObjString");
    assert_eq!(
        s_os.root().get_str("fString"),
        Some("hep-root v0.5 analysis fixture")
    );
    assert_eq!(s_os.root().get_u64("fUniqueID"), Some(42));
}

#[test]
fn vectors_and_matrices_match_root() {
    let file = open();

    for row in ref_lines("vector") {
        let path = row[0];
        let lwb: i32 = row[1].parse().unwrap();
        let nrows: usize = row[2].parse().unwrap();
        let expected: Vec<f64> = row[3..].iter().map(|s| s.parse().unwrap()).collect();
        let v = file.vector_at(path).unwrap();
        assert_eq!((v.row_lower_bound, v.values.len()), (lwb, nrows), "{path}");
        assert_eq!(v.values, expected, "{path}");
    }
    let ve = file.vector_at("linalg/vec_empty").unwrap();
    assert!(ve.values.is_empty());

    for row in ref_lines("matrix") {
        let path = row[0];
        let rows: usize = row[1].parse().unwrap();
        let cols: usize = row[2].parse().unwrap();
        let row_lwb: i32 = row[3].parse().unwrap();
        let col_lwb: i32 = row[4].parse().unwrap();
        let tol: f64 = row[5].parse().unwrap();
        let expected: Vec<f64> = row[6..].iter().map(|s| s.parse().unwrap()).collect();
        let m = file.matrix_at(path).unwrap();
        assert_eq!(
            (m.rows, m.cols, m.row_lower_bound, m.col_lower_bound),
            (rows, cols, row_lwb, col_lwb),
            "{path}"
        );
        assert_eq!(m.symmetric, path.contains("sym"), "{path}");
        close(m.tolerance, tol, &format!("{path} tol"));
        assert_eq!(m.values, expected, "{path}");
        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(
                    m.get(r, c),
                    Some(expected[r * cols + c]),
                    "{path} ({r},{c})"
                );
                if m.symmetric {
                    assert_eq!(m.get(r, c), m.get(c, r), "{path} symmetry ({r},{c})");
                }
            }
        }
        assert_eq!(m.get(rows, 0), None);
        assert_eq!(m.get(0, cols), None);
    }

    let me = file.matrix_at("linalg/mat_empty").unwrap();
    assert_eq!(
        (me.rows, me.cols, me.values.len(), me.symmetric),
        (0, 0, 0, false)
    );
    let se = file.matrix_at("linalg/sym_empty").unwrap();
    assert_eq!(
        (se.rows, se.cols, se.values.len(), se.symmetric),
        (0, 0, 0, true)
    );

    // Also verify TMatrixTSym<float> and TMatrixTSym<double> via generic read_streamed!
    for path in ["linalg/sym_f", "linalg/sym_d"] {
        let expected = file.matrix_at(path).unwrap();
        let streamed = file.read_streamed_at(path).unwrap();
        assert_eq!(
            streamed.root().get_doubles("fElements"),
            Some(expected.values.as_slice()),
            "{path}"
        );
    }
}

#[test]
fn collections_and_maps_match_root() {
    let file = open();

    // TList with options and shared object back-reference
    let list = file.collection_at("colls/list").unwrap();
    assert_eq!(
        (
            list.class_name.as_str(),
            list.name.as_str(),
            list.lower_bound,
            list.len()
        ),
        ("TList", "sample_list", 0, 4)
    );
    assert!(!list.is_empty());
    let items: Vec<(Option<&str>, &str)> = list
        .iter()
        .map(|(o, opt)| (o.map(|o| o.class.as_str()), opt))
        .collect();
    assert_eq!(
        items,
        [
            (Some("TObjString"), "opt_first"),
            (Some("TNamed"), "opt_second"),
            (Some("TParameter<double>"), ""),
            (Some("TObjString"), "opt_shared"),
        ]
    );
    // Slot 0 and slot 3 point to the exact same shared object index!
    assert_eq!(list.items[0].0, list.items[3].0);
    assert_eq!(
        list.get(0).unwrap().0.unwrap().get_str("fString"),
        Some("shared_tag")
    );
    assert_eq!(
        list.get(1).unwrap().0.unwrap().get_str("fTitle"),
        Some("named title")
    );
    assert_eq!(list.get(2).unwrap().0.unwrap().get_f64("fVal"), Some(9.5));

    // THashList
    let hl = file.collection_at("colls/hashlist").unwrap();
    assert_eq!(
        (hl.class_name.as_str(), hl.name.as_str(), hl.len()),
        ("THashList", "sample_hash", 2)
    );
    assert_eq!(
        hl.get(0).unwrap().0.unwrap().get_str("fString"),
        Some("h_one")
    );
    assert_eq!(hl.get(0).unwrap().1, "h1");
    assert_eq!(hl.get(1).unwrap().0.unwrap().get_i64("fVal"), Some(-17));
    assert_eq!(hl.get(1).unwrap().1, "h2");

    // TObjArray with lower_bound = 1 and a null slot
    let oa = file.collection_at("colls/objarray").unwrap();
    assert_eq!(
        (
            oa.class_name.as_str(),
            oa.name.as_str(),
            oa.lower_bound,
            oa.len()
        ),
        ("TObjArray", "sample_array", 1, 4)
    );
    assert_eq!(
        oa.get(0).unwrap().0.unwrap().get_str("fString"),
        Some("slot_1")
    );
    assert!(oa.get(1).unwrap().0.is_none());
    assert_eq!(
        oa.get(2).unwrap().0.unwrap().get_str("fName"),
        Some("slot_3")
    );
    assert_eq!(oa.get(3).unwrap().0.unwrap().get_bool("fVal"), Some(true));

    // TMap with mixed values including a null value
    let map = file.map_at("colls/map").unwrap();
    assert_eq!((map.name.as_str(), map.len()), ("sample_map", 4));
    assert!(!map.is_empty());
    let mut by_key: BTreeMap<String, Option<String>> = BTreeMap::new();
    for (k, v) in map.iter() {
        let key = k.unwrap().get_str("fString").unwrap().to_string();
        let val = v.map(|obj| match obj.class.as_str() {
            "TObjString" => obj.get_str("fString").unwrap().to_string(),
            "TParameter<int>" => obj.get_i64("fVal").unwrap().to_string(),
            "TNamed" => format!(
                "{}:{}",
                obj.get_str("fName").unwrap(),
                obj.get_str("fTitle").unwrap()
            ),
            other => panic!("unexpected map value class {other}"),
        });
        by_key.insert(key, val);
    }
    assert_eq!(by_key.get("alpha").unwrap().as_deref(), Some("val_alpha"));
    assert_eq!(by_key.get("beta").unwrap().as_deref(), Some("314"));
    assert_eq!(
        by_key.get("gamma").unwrap().as_deref(),
        Some("g_name:g_title")
    );
    assert_eq!(by_key.get("null_val").unwrap(), &None);
}

#[test]
fn sparse_histograms_match_root() {
    type SparseBinRef = (usize, f64, f64, Vec<i32>);
    let file = open();
    let mut bins_by_path: BTreeMap<&str, Vec<SparseBinRef>> = BTreeMap::new();
    for row in ref_lines("sparse_bin") {
        let path = row[0];
        let b: usize = row[1].parse().unwrap();
        let val: f64 = row[2].parse().unwrap();
        let err2: f64 = row[3].parse().unwrap();
        let coords: Vec<i32> = row[4..].iter().map(|s| s.parse().unwrap()).collect();
        bins_by_path
            .entry(path)
            .or_default()
            .push((b, val, err2, coords));
    }

    for row in ref_lines("sparse_meta") {
        let path = row[0];
        let ndim: usize = row[1].parse().unwrap();
        let nbins: usize = row[2].parse().unwrap();
        let entries: f64 = row[3].parse().unwrap();
        let sumw: f64 = row[4].parse().unwrap();
        let sumw2: f64 = row[5].parse().unwrap();

        let hs = file.sparse_histogram_at(path).unwrap();
        assert_eq!((hs.axes.len(), hs.bins.len()), (ndim, nbins), "{path}");
        assert_eq!(
            (hs.entries, hs.tsumw, hs.tsumw2),
            (entries, sumw, sumw2),
            "{path}"
        );

        let expected = bins_by_path.get(path).map(Vec::as_slice).unwrap_or(&[]);
        assert_eq!(hs.bins.len(), expected.len(), "{path} bin count");
        for (i, (b, val, err2, coords)) in expected.iter().enumerate() {
            assert_eq!(i, *b, "{path}");
            let got = &hs.bins[i];
            assert_eq!(&got.coords, coords, "{path} bin {i} coords");
            assert_eq!(got.content, *val, "{path} bin {i} content");
            if *err2 < 0.0 {
                assert_eq!(got.sumw2, None, "{path} bin {i} should have no sumw2");
            } else {
                assert_eq!(got.sumw2, Some(*err2), "{path} bin {i} sumw2");
            }
        }
    }

    // Check axis metadata on s2d_f (variable bin edges + bin labels + titles).
    let s2 = file.sparse_histogram_at("sparse/s2d_f").unwrap();
    assert_eq!(s2.axes[0].title, "pt");
    assert_eq!(s2.axes[0].edges, [0.0, 1.0, 3.5, 6.0]);
    assert_eq!(s2.axes[1].title, "cat");
    assert_eq!(s2.axes[1].label(1), Some("low"));
    assert_eq!(s2.axes[1].label(4), Some("high"));

    // Also verify generic read_streamed works on THnSparseT<TArrayD>!
    let streamed = file.read_streamed_at("sparse/s4d_d").unwrap();
    assert_eq!(streamed.root().class, "THnSparseT<TArrayD>");
    assert_eq!(streamed.root().get_i64("fFilledBins"), Some(11));
}

#[test]
fn nd_histograms_match_root() {
    let file = open();
    let mut bins_by_path: BTreeMap<&str, Vec<(usize, f64, f64)>> = BTreeMap::new();
    for row in ref_lines("nd_bin") {
        let path = row[0];
        let b: usize = row[1].parse().unwrap();
        let val: f64 = row[2].parse().unwrap();
        let err2: f64 = row[3].parse().unwrap();
        bins_by_path.entry(path).or_default().push((b, val, err2));
    }

    for row in ref_lines("nd_meta") {
        let path = row[0];
        let ndim: usize = row[1].parse().unwrap();
        let total_cells: usize = row[2].parse().unwrap();
        let entries: f64 = row[3].parse().unwrap();
        let sumw: f64 = row[4].parse().unwrap();
        let sumw2: f64 = row[5].parse().unwrap();

        let hn = file.nd_histogram_at(path).unwrap();
        assert_eq!(hn.axes.len(), ndim, "{path}");
        assert_eq!(
            (hn.entries, hn.tsumw, hn.tsumw2),
            (entries, sumw, sumw2),
            "{path}"
        );

        let expected: BTreeMap<usize, (f64, f64)> = bins_by_path
            .get(path)
            .into_iter()
            .flatten()
            .map(|&(b, v, e2)| (b, (v, e2)))
            .collect();
        if expected.is_empty() {
            assert!(
                hn.contents.is_empty(),
                "{path}: unfilled THn should have empty lazy fData"
            );
            assert!(hn.sumw2.is_empty(), "{path}");
            continue;
        }
        assert_eq!(hn.contents.len(), total_cells, "{path}");
        for cell in 0..total_cells {
            if let Some(&(val, err2)) = expected.get(&cell) {
                assert_eq!(hn.contents[cell], val, "{path} cell {cell}");
                if err2 < 0.0 {
                    assert!(hn.sumw2.is_empty(), "{path}");
                } else {
                    assert_eq!(hn.sumw2[cell], err2, "{path} cell {cell} sumw2");
                }
            } else {
                assert_eq!(hn.contents[cell], 0.0, "{path} zero cell {cell}");
                if !hn.sumw2.is_empty() {
                    assert_eq!(hn.sumw2[cell], 0.0, "{path} zero cell {cell} sumw2");
                }
            }
        }
    }

    // Verify NdHistogram::cell row-major indexing matches THn::GetBin.
    let h2 = file.nd_histogram_at("nd/h2_d").unwrap();
    assert_eq!(h2.axes[0].edges, [0.0, 1.0, 3.0, 6.0]);
    assert_eq!(h2.cell(&[0, 3]), Some(3));
    assert_eq!(h2.contents[h2.cell(&[0, 3]).unwrap()], 4.0);
    assert_eq!(h2.cell(&[1, 1]), Some(5));
    assert_eq!(h2.contents[h2.cell(&[1, 1]).unwrap()], 5.5);
    assert_eq!(h2.cell(&[2, 2]), Some(10));
    assert_eq!(h2.contents[h2.cell(&[2, 2]).unwrap()], 1.25);
    assert_eq!(h2.cell(&[5, 0]), None);
    assert_eq!(h2.cell(&[1]), None);

    let h3 = file.nd_histogram_at("nd/h3_f").unwrap();
    // (0, 4, 3) -> 0*(5*4) + 4*4 + 3 = 19 (weight 4.5)
    assert_eq!(h3.cell(&[0, 4, 3]), Some(19));
    assert_eq!(h3.contents[19], 4.5);
    // (1, 1, 1) -> 1*20 + 1*4 + 1 = 25 (weight 1.5)
    assert_eq!(h3.cell(&[1, 1, 1]), Some(25));
    assert_eq!(h3.contents[25], 1.5);
}

#[test]
fn profile3d_matches_root() {
    let file = open();
    let mut cells_by_path: BTreeMap<&str, Vec<(usize, f64, f64, f64)>> = BTreeMap::new();
    for row in ref_lines("profile3d") {
        cells_by_path.entry(row[0]).or_default().push((
            row[1].parse().unwrap(),
            row[2].parse().unwrap(),
            row[3].parse().unwrap(),
            row[4].parse().unwrap(),
        ));
    }

    for row in ref_lines("profile3d_meta") {
        let path = row[0];
        let t_min: f64 = row[1].parse().unwrap();
        let t_max: f64 = row[2].parse().unwrap();
        let p = file.profile3d_at(path).unwrap();
        assert_eq!(p.histogram.class_name, "TProfile3D");
        assert_eq!((p.t_min, p.t_max), (t_min, t_max), "{path}");
        let expected = &cells_by_path[path];
        assert_eq!(p.bins.bin_entries.len(), expected.len(), "{path}");
        for &(cell, content, error, eff) in expected {
            close(
                p.bins.content(cell),
                content,
                &format!("{path} cell {cell} content"),
            );
            close(
                p.bins.error(cell),
                error,
                &format!("{path} cell {cell} error"),
            );
            close(
                p.bins.effective_entries(cell),
                eff,
                &format!("{path} cell {cell} eff"),
            );
        }
    }

    assert_eq!(
        file.profile3d_at("profiles3d/mean")
            .unwrap()
            .bins
            .error_mode,
        ProfileErrorMode::Mean
    );
    assert_eq!(
        file.profile3d_at("profiles3d/s_w").unwrap().bins.error_mode,
        ProfileErrorMode::Spread
    );
    assert_eq!(
        file.profile3d_at("profiles3d/i").unwrap().bins.error_mode,
        ProfileErrorMode::SpreadI
    );
    assert_eq!(
        file.profile3d_at("profiles3d/g_w").unwrap().bins.error_mode,
        ProfileErrorMode::SpreadG
    );
}

#[test]
fn graphs2d_match_root() {
    let file = open();
    let mut pts_by_path: BTreeMap<&str, Vec<Vec<f64>>> = BTreeMap::new();
    for row in ref_lines("point2d") {
        pts_by_path
            .entry(row[0])
            .or_default()
            .push(row[1..].iter().map(|s| s.parse().unwrap()).collect());
    }

    for row in ref_lines("graph2d") {
        let path = row[0];
        let n: usize = row[1].parse().unwrap();
        let min: f64 = row[2].parse().unwrap();
        let max: f64 = row[3].parse().unwrap();
        let g = file.graph2d_at(path).unwrap();
        assert_eq!(
            (g.x.len(), g.y.len(), g.z.len(), g.minimum, g.maximum),
            (n, n, n, min, max),
            "{path}"
        );
        let Some(pts) = pts_by_path.get(path) else {
            continue;
        };
        for p in pts {
            let i = p[0] as usize;
            let err = |v: &[f64]| v.get(i).copied().unwrap_or(-1.0);
            let ours = [
                g.x[i],
                g.y[i],
                g.z[i],
                err(&g.ex_low),
                err(&g.ex_high),
                err(&g.ey_low),
                err(&g.ey_high),
                err(&g.ez_low),
                err(&g.ez_high),
            ];
            assert_eq!(ours, p[1..], "{path} point {i}");
        }
    }

    assert_eq!(
        file.graph2d_at("graphs2d/plain").unwrap().class_name,
        "TGraph2D"
    );
    assert_eq!(
        file.graph2d_at("graphs2d/errors").unwrap().class_name,
        "TGraph2DErrors"
    );
    assert_eq!(
        file.graph2d_at("graphs2d/asymm").unwrap().class_name,
        "TGraph2DAsymmErrors"
    );
}

#[test]
fn streamed_bundle_with_bases_and_compressed_floats_matches_root() {
    let file = open();
    let bundle = file.read_streamed_at("track_bundle").unwrap();
    let root = bundle.root();
    assert_eq!(root.class, "TrackBundle");

    // Object-wise vector<TLorentzVector> and vector<TVector3>
    let vlv = root.get_array("vlv").unwrap();
    assert_eq!(vlv.len(), 3);
    assert_eq!(vlv[2].as_object().unwrap().get_f64("fE"), Some(12.0));
    assert_eq!(
        vlv[2]
            .as_object()
            .unwrap()
            .get_object("fP")
            .unwrap()
            .get_f64("fX"),
        Some(3.0)
    );

    let vv3 = root.get_array("vv3").unwrap();
    assert_eq!(vv3.len(), 3);
    assert_eq!(vv3[1].as_object().unwrap().get_f64("fZ"), Some(2.75));

    // Member-wise vector<CustomTrack> with BaseTrack base class + Double32_t/Float16_t ranges + std::string!
    let vtrack = root.get_array("vtrack").unwrap();
    let ref_rows = ref_lines("bundle_track");
    assert_eq!(vtrack.len(), ref_rows.len());
    for (i, row) in ref_rows.iter().enumerate() {
        let obj = vtrack[i].as_object().unwrap();
        assert_eq!(obj.class, "CustomTrack");
        assert!(obj.is("BaseTrack"));
        assert_eq!(obj.get_i64("track_id"), Some(row[1].parse().unwrap()));
        close(
            obj.get_f64("weight").unwrap(),
            row[2].parse().unwrap(),
            "bundle weight",
        );
        close(
            obj.get_f64("charge").unwrap(),
            row[3].parse().unwrap(),
            "bundle charge",
        );
        close(
            obj.get_f64("d32_plain").unwrap(),
            row[4].parse().unwrap(),
            "bundle d32_plain",
        );
        close(
            obj.get_f64("d32_range").unwrap(),
            row[5].parse().unwrap(),
            "bundle d32_range",
        );
        close(
            obj.get_f64("d32_trunc").unwrap(),
            row[6].parse().unwrap(),
            "bundle d32_trunc",
        );
        close(
            obj.get_f64("f16_plain").unwrap(),
            row[7].parse().unwrap(),
            "bundle f16_plain",
        );
        close(
            obj.get_f64("f16_range").unwrap(),
            row[8].parse().unwrap(),
            "bundle f16_range",
        );
        let arr = obj.get_doubles("d32_arr").unwrap();
        assert_eq!(arr.len(), 3);
        close(arr[0], row[9].parse().unwrap(), "bundle d32_arr[0]");
        close(arr[1], row[10].parse().unwrap(), "bundle d32_arr[1]");
        close(arr[2], row[11].parse().unwrap(), "bundle d32_arr[2]");
        assert_eq!(obj.get_str("label"), Some(row[12]));
    }

    // Member-wise vector<ObjTrack> with TObject base class!
    let vobj = root.get_array("vobj").unwrap();
    assert_eq!(vobj.len(), 3);
    assert!(vobj[0].as_object().unwrap().is("TObject"));
    assert_eq!(vobj[0].as_object().unwrap().get_f64("eta"), Some(-1.25));
    assert_eq!(vobj[1].as_object().unwrap().get_i64("pdg"), Some(-13));
    assert_eq!(vobj[2].as_object().unwrap().get_f64("eta"), Some(0.25));
}

#[test]
fn unsplit_tree_objects_and_vectors_match_root() {
    let file = open();
    let tree = file.tree("events").unwrap();
    assert_eq!(tree.entries, 12);
    let table = file.streamer_table().unwrap();

    // Verify branch classification predicates.
    for name in ["lv", "v3", "p4", "p4d", "track", "ptrs"] {
        let b = tree.branch(name).unwrap();
        assert!(is_object_branch(b), "{name} should be an object branch");
        assert!(
            !is_object_vector_branch(b),
            "{name} should not be an object vector branch"
        );
    }
    for name in ["vlv", "vv3", "vtrack", "vobj"] {
        let b = tree.branch(name).unwrap();
        assert!(
            !is_object_branch(b),
            "{name} should not be a scalar object branch"
        );
        assert!(
            is_object_vector_branch(b),
            "{name} should be an object vector branch"
        );
    }

    // 1. TLorentzVector (fType = -1)
    let b_lv = tree.branch("lv").unwrap();
    let all_lv = file.read_object_range(b_lv, 0, 12).unwrap();
    for (i, row) in ref_lines("tree_lv").iter().enumerate() {
        let obj = all_lv[i].root();
        let p = obj.get_object("fP").unwrap();
        assert_eq!(
            [
                p.get_f64("fX").unwrap(),
                p.get_f64("fY").unwrap(),
                p.get_f64("fZ").unwrap(),
                obj.get_f64("fE").unwrap()
            ],
            [
                row[1].parse::<f64>().unwrap(),
                row[2].parse::<f64>().unwrap(),
                row[3].parse::<f64>().unwrap(),
                row[4].parse::<f64>().unwrap(),
            ],
            "lv entry {i}"
        );
    }
    // Single entry matches range entry.
    assert_eq!(file.read_object_entry(b_lv, 7).unwrap(), all_lv[7]);

    // 2. TVector3 (fType = -1)
    let b_v3 = tree.branch("v3").unwrap();
    let all_v3 = file
        .read_object_range_with_table(&table, b_v3, 0, 12)
        .unwrap();
    for (i, row) in ref_lines("tree_v3").iter().enumerate() {
        let obj = all_v3[i].root();
        assert_eq!(
            [
                obj.get_f64("fX").unwrap(),
                obj.get_f64("fY").unwrap(),
                obj.get_f64("fZ").unwrap()
            ],
            [
                row[1].parse::<f64>().unwrap(),
                row[2].parse::<f64>().unwrap(),
                row[3].parse::<f64>().unwrap(),
            ],
            "v3 entry {i}"
        );
    }

    // 3. ROOT::Math::PtEtaPhiMVector (fType = 0, nested fCoordinates with checksum!)
    for (bname, tag) in [("p4", "tree_p4"), ("p4d", "tree_p4d")] {
        let b = tree.branch(bname).unwrap();
        let all = file.read_object_range_with_table(&table, b, 0, 12).unwrap();
        for (i, row) in ref_lines(tag).iter().enumerate() {
            let coords = all[i].root().get_object("fCoordinates").unwrap();
            close(
                coords.get_f64("fPt").unwrap(),
                row[1].parse().unwrap(),
                &format!("{bname}[{i}].fPt"),
            );
            close(
                coords.get_f64("fEta").unwrap(),
                row[2].parse().unwrap(),
                &format!("{bname}[{i}].fEta"),
            );
            close(
                coords.get_f64("fPhi").unwrap(),
                row[3].parse().unwrap(),
                &format!("{bname}[{i}].fPhi"),
            );
            close(
                coords.get_f64("fM").unwrap(),
                row[4].parse().unwrap(),
                &format!("{bname}[{i}].fM"),
            );
        }
    }

    // 4. CustomTrack (fType = 0, BaseTrack base + Double32_t/Float16_t ranges + fixed array + std::string)
    let b_track = tree.branch("track").unwrap();
    let all_track = file
        .read_object_range_with_table(&table, b_track, 0, 12)
        .unwrap();
    for (i, row) in ref_lines("tree_track").iter().enumerate() {
        let obj = all_track[i].root();
        assert_eq!(obj.get_i64("track_id"), Some(row[1].parse().unwrap()));
        close(
            obj.get_f64("weight").unwrap(),
            row[2].parse().unwrap(),
            "track weight",
        );
        close(
            obj.get_f64("charge").unwrap(),
            row[3].parse().unwrap(),
            "track charge",
        );
        close(
            obj.get_f64("d32_plain").unwrap(),
            row[4].parse().unwrap(),
            "track d32_plain",
        );
        close(
            obj.get_f64("d32_range").unwrap(),
            row[5].parse().unwrap(),
            "track d32_range",
        );
        close(
            obj.get_f64("d32_trunc").unwrap(),
            row[6].parse().unwrap(),
            "track d32_trunc",
        );
        close(
            obj.get_f64("f16_plain").unwrap(),
            row[7].parse().unwrap(),
            "track f16_plain",
        );
        close(
            obj.get_f64("f16_range").unwrap(),
            row[8].parse().unwrap(),
            "track f16_range",
        );
        let arr = obj.get_doubles("d32_arr").unwrap();
        close(arr[0], row[9].parse().unwrap(), "track d32_arr[0]");
        close(arr[1], row[10].parse().unwrap(), "track d32_arr[1]");
        close(arr[2], row[11].parse().unwrap(), "track d32_arr[2]");
        assert_eq!(obj.get_str("label"), Some(row[12]));
    }

    // 5. std::vector<TLorentzVector> (object-wise STL vector spanning 3 baskets!)
    let b_vlv = tree.branch("vlv").unwrap();
    assert!(
        b_vlv.basket_count() >= 2,
        "vlv should span multiple baskets"
    );
    let before = file.stats().requests;
    let all_vlv = file
        .read_object_range_with_table(&table, b_vlv, 0, 12)
        .unwrap();
    let reads_used = file.stats().requests - before;
    assert!(
        reads_used <= 2,
        "coalesced range read should take at most 2 I/O requests, took {reads_used}"
    );
    for (i, row) in ref_lines("tree_vlv").iter().enumerate() {
        let root = all_vlv[i].root();
        assert_eq!(root.class, "vector<TLorentzVector>");
        let items = root.get_array("items").unwrap();
        let n: usize = row[1].parse().unwrap();
        assert_eq!(items.len(), n, "vlv entry {i}");
        for (j, item) in items.iter().enumerate() {
            let lv = item.as_object().unwrap();
            let p = lv.get_object("fP").unwrap();
            let base = 2 + j * 4;
            assert_eq!(
                [
                    p.get_f64("fX").unwrap(),
                    p.get_f64("fY").unwrap(),
                    p.get_f64("fZ").unwrap(),
                    lv.get_f64("fE").unwrap()
                ],
                [
                    row[base].parse::<f64>().unwrap(),
                    row[base + 1].parse::<f64>().unwrap(),
                    row[base + 2].parse::<f64>().unwrap(),
                    row[base + 3].parse::<f64>().unwrap(),
                ],
                "vlv[{i}][{j}]"
            );
        }
    }
    // Partial slice across basket boundary & empty slice
    let sub_vlv = file
        .read_object_range_with_table(&table, b_vlv, 2, 9)
        .unwrap();
    assert_eq!(sub_vlv, all_vlv[2..9]);
    assert!(file
        .read_object_range_with_table(&table, b_vlv, 5, 5)
        .unwrap()
        .is_empty());

    // 6. std::vector<TVector3> (object-wise STL vector spanning 3 baskets)
    let b_vv3 = tree.branch("vv3").unwrap();
    let all_vv3 = file
        .read_object_range_with_table(&table, b_vv3, 0, 12)
        .unwrap();
    for (i, row) in ref_lines("tree_vv3").iter().enumerate() {
        assert_eq!(all_vv3[i].root().class, "vector<TVector3>");
        let items = all_vv3[i].root().get_array("items").unwrap();
        let n: usize = row[1].parse().unwrap();
        assert_eq!(items.len(), n);
        for (j, item) in items.iter().enumerate() {
            let v = item.as_object().unwrap();
            let base = 2 + j * 3;
            assert_eq!(
                [
                    v.get_f64("fX").unwrap(),
                    v.get_f64("fY").unwrap(),
                    v.get_f64("fZ").unwrap()
                ],
                [
                    row[base].parse::<f64>().unwrap(),
                    row[base + 1].parse::<f64>().unwrap(),
                    row[base + 2].parse::<f64>().unwrap(),
                ],
                "vv3[{i}][{j}]"
            );
        }
    }

    // 7. std::vector<CustomTrack> (MEMBER-WISE STL vector with base class + compressed floats spanning 3 baskets!)
    let b_vtrack = tree.branch("vtrack").unwrap();
    let all_vtrack = file
        .read_object_range_with_table(&table, b_vtrack, 0, 12)
        .unwrap();
    for (i, row) in ref_lines("tree_vtrack").iter().enumerate() {
        assert_eq!(all_vtrack[i].root().class, "vector<CustomTrack>");
        let items = all_vtrack[i].root().get_array("items").unwrap();
        let n: usize = row[1].parse().unwrap();
        assert_eq!(items.len(), n);
        for (j, item) in items.iter().enumerate() {
            let t = item.as_object().unwrap();
            let base = 2 + j * 4;
            assert_eq!(t.get_i64("track_id"), Some(row[base].parse().unwrap()));
            close(
                t.get_f64("charge").unwrap(),
                row[base + 1].parse().unwrap(),
                "vtrack charge",
            );
            close(
                t.get_f64("d32_range").unwrap(),
                row[base + 2].parse().unwrap(),
                "vtrack d32_range",
            );
            assert_eq!(t.get_str("label"), Some(row[base + 3]));
        }
    }
    assert_eq!(
        file.read_object_entry(b_vtrack, 11).unwrap(),
        all_vtrack[11]
    );

    // 8. std::vector<ObjTrack> (MEMBER-WISE STL vector with TObject base class spanning 2 baskets!)
    let b_vobj = tree.branch("vobj").unwrap();
    let all_vobj = file
        .read_object_range_with_table(&table, b_vobj, 0, 12)
        .unwrap();
    for (i, row) in ref_lines("tree_vobj").iter().enumerate() {
        assert_eq!(all_vobj[i].root().class, "vector<ObjTrack>");
        let items = all_vobj[i].root().get_array("items").unwrap();
        let n: usize = row[1].parse().unwrap();
        assert_eq!(items.len(), n);
        for (j, item) in items.iter().enumerate() {
            let o = item.as_object().unwrap();
            let base = 2 + j * 2;
            assert!(o.is("TObject"));
            assert_eq!(o.get_f64("eta"), Some(row[base].parse().unwrap()));
            assert_eq!(o.get_i64("pdg"), Some(row[base + 1].parse().unwrap()));
        }
    }

    // 9. PtrPair (object pointers with class back-references using basket origin = key_len + start!)
    let b_ptrs = tree.branch("ptrs").unwrap();
    let all_ptrs = file
        .read_object_range_with_table(&table, b_ptrs, 0, 12)
        .unwrap();
    for (i, row) in ref_lines("tree_ptrs").iter().enumerate() {
        let s1 = all_ptrs[i]
            .resolve(all_ptrs[i].root().get("first").unwrap())
            .unwrap()
            .unwrap();
        let s2 = all_ptrs[i]
            .resolve(all_ptrs[i].root().get("second").unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(s1.get_str("fString"), Some(row[1]), "ptrs[{i}].first");
        assert_eq!(s2.get_str("fString"), Some(row[2]), "ptrs[{i}].second");
    }
    assert_eq!(file.read_object_entry(b_ptrs, 5).unwrap(), all_ptrs[5]);
}

#[test]
fn every_key_in_analysis_fixture_is_classified() {
    let file = open();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut dirs = vec![String::new()];
    while let Some(dir) = dirs.pop() {
        for key in hep_root::file::latest_cycles(&file.directory_keys_at(&dir).unwrap()) {
            let kind = classify(&key.class_name);
            if kind == ObjectKind::Directory {
                dirs.push(format!("{dir}/{}", key.name));
            }
            *counts.entry(format!("{kind:?}")).or_default() += 1;
        }
    }
    let expected = [
        ("Collection", 3),
        ("Directory", 8),
        ("Graph2D", 4),
        ("Map", 1),
        ("Matrix", 6),
        ("Named", 1),
        ("NdHistogram", 4),
        ("ObjString", 1),
        ("Parameter", 12),
        ("Profile { dimension: 3 }", 4),
        ("SparseHistogram", 5),
        ("Tree", 1),
        ("Unknown", 1), // TrackBundle (custom user struct)
        ("Vector", 3),
    ];
    assert_eq!(
        counts,
        expected.iter().map(|(k, n)| (k.to_string(), *n)).collect()
    );
}

#[test]
fn wrong_classes_unsupported_versions_and_hostile_inputs_are_refused() {
    let file = open();
    // Wrong-class checks on real keys
    assert!(matches!(
        file.parameter_at("meta/str"),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        file.obj_string_at("meta/named"),
        Err(Error::Format { .. })
    ));
    assert!(matches!(
        file.named_at("meta/str"),
        Err(Error::Format { .. })
    ));
    assert!(matches!(
        file.vector_at("linalg/mat_d"),
        Err(Error::Format { .. })
    ));
    assert!(matches!(
        file.matrix_at("linalg/vec_d"),
        Err(Error::Format { .. })
    ));
    assert!(matches!(
        file.collection_at("colls/map"),
        Err(Error::Format { .. })
    ));
    assert!(matches!(
        file.map_at("colls/list"),
        Err(Error::Format { .. })
    ));
    assert!(matches!(
        file.sparse_histogram_at("nd/h2_d"),
        Err(Error::Format { .. })
    ));
    assert!(matches!(
        file.nd_histogram_at("sparse/s2d_f"),
        Err(Error::Format { .. })
    ));
    assert!(matches!(
        file.profile3d_at("graphs2d/plain"),
        Err(Error::Format { .. })
    ));
    assert!(matches!(
        file.graph2d_at("profiles3d/mean"),
        Err(Error::Format { .. })
    ));

    // Unsupported version checks
    let v99 = [0x40, 0x00, 0x00, 0x02, 0x00, 99];
    assert!(matches!(
        parse_parameter("TParameter<double>", &v99, 0),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        parse_obj_string("TObjString", &v99, 0),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        parse_named("TNamed", &v99, 0),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        parse_vector("TVectorT<double>", &v99, 0),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        parse_matrix("TMatrixT<double>", &v99, 0),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        parse_matrix("TMatrixTSym<double>", &v99, 0),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        parse_sparse_histogram("THnSparseT<TArrayD>", &v99, 0),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        parse_nd_histogram("THnT<double>", &v99, 0),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        parse_profile3d("TProfile3D", &v99, 0),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        parse_graph2d("TGraph2D", &v99, 0),
        Err(Error::Unsupported(_))
    ));

    // Tree object branch out-of-range check
    let tree = file.tree("events").unwrap();
    let b_lv = tree.branch("lv").unwrap();
    assert!(matches!(
        file.read_object_range(b_lv, -1, 2),
        Err(Error::EntryOutOfRange {
            entry: -1,
            entries: 12
        })
    ));
    assert!(matches!(
        file.read_object_range(b_lv, 5, 3),
        Err(Error::EntryOutOfRange {
            entry: 5,
            entries: 12
        })
    ));
    assert!(matches!(
        file.read_object_range(b_lv, 0, 13),
        Err(Error::EntryOutOfRange {
            entry: 13,
            entries: 12
        })
    ));

    // Hostile member-wise container: class inheriting only from an empty base class must be refused!
    let base_el = StreamerElement {
        kind: ElementKind::Base,
        name: "EmptyBase".into(),
        title: String::new(),
        type_code: types::BASE,
        type_name: "BASE".into(),
        size: 0,
        array_length: 0,
        array_dim: 0,
        max_index: [0; 5],
        counter: None,
        base_version: Some(1),
        stl: None,
    };
    let vec_el = StreamerElement {
        kind: ElementKind::Stl,
        name: "items".into(),
        title: String::new(),
        type_code: types::STL,
        type_name: "vector<EmptyDerived>".into(),
        size: 0,
        array_length: 0,
        array_dim: 0,
        max_index: [0; 5],
        counter: None,
        base_version: None,
        stl: Some((stl::VECTOR, types::OBJECT)),
    };
    let table = StreamerTable::new(&[
        StreamerInfo {
            class: "Wrap".into(),
            version: 1,
            checksum: 0,
            elements: vec![vec_el],
        },
        StreamerInfo {
            class: "EmptyDerived".into(),
            version: 1,
            checksum: 0,
            elements: vec![base_el],
        },
        StreamerInfo {
            class: "EmptyBase".into(),
            version: 1,
            checksum: 0,
            elements: vec![],
        },
    ]);
    // Wrap v1 -> member-wise vector (version 0x4009) of 1_000_000 EmptyDerived elements
    let mut vec_body = 1i16.to_be_bytes().to_vec();
    vec_body.extend(1_000_000u32.to_be_bytes());
    let mut vec_rec = (0x4000_0000u32 | (vec_body.len() as u32 + 2))
        .to_be_bytes()
        .to_vec();
    vec_rec.extend((0x4009u16).to_be_bytes());
    vec_rec.extend(vec_body);
    let mut wrap_rec = (0x4000_0000u32 | (vec_rec.len() as u32 + 2))
        .to_be_bytes()
        .to_vec();
    wrap_rec.extend(1u16.to_be_bytes());
    wrap_rec.extend(vec_rec);
    match parse_object(&table, "Wrap", &wrap_rec, 0) {
        Err(Error::Unsupported(msg)) => assert!(msg.contains("has no members"), "{msg}"),
        other => panic!("expected Unsupported for empty-base member-wise container, got {other:?}"),
    }

    // Hostile member-wise container: circular base-class inheritance must be refused without stack overflow!
    let mk_base = |name: &str| StreamerElement {
        kind: ElementKind::Base,
        name: name.into(),
        title: String::new(),
        type_code: types::BASE,
        type_name: "BASE".into(),
        size: 0,
        array_length: 0,
        array_dim: 0,
        max_index: [0; 5],
        counter: None,
        base_version: Some(1),
        stl: None,
    };
    let cycle_vec = StreamerElement {
        kind: ElementKind::Stl,
        name: "items".into(),
        title: String::new(),
        type_code: types::STL,
        type_name: "vector<CycleA>".into(),
        size: 0,
        array_length: 0,
        array_dim: 0,
        max_index: [0; 5],
        counter: None,
        base_version: None,
        stl: Some((stl::VECTOR, types::OBJECT)),
    };
    let cycle_table = StreamerTable::new(&[
        StreamerInfo {
            class: "Wrap".into(),
            version: 1,
            checksum: 0,
            elements: vec![cycle_vec],
        },
        StreamerInfo {
            class: "CycleA".into(),
            version: 1,
            checksum: 0,
            elements: vec![mk_base("CycleB")],
        },
        StreamerInfo {
            class: "CycleB".into(),
            version: 1,
            checksum: 0,
            elements: vec![mk_base("CycleA")],
        },
    ]);
    assert!(matches!(
        parse_object(&cycle_table, "Wrap", &wrap_rec, 0),
        Err(Error::Format { .. })
    ));

    // Hostile TMatrixTSym with huge row count in a tiny buffer
    let mut tiny_sym = Vec::new();
    let mut base_body = vec![0, 1, 0, 0, 0, 0, 0, 0, 0, 0]; // TObject
    base_body.extend(10_000i32.to_be_bytes()); // fNrows
    base_body.extend(10_000i32.to_be_bytes()); // fNcols
    base_body.extend(0i32.to_be_bytes()); // fRowLwb
    base_body.extend(0i32.to_be_bytes()); // fColLwb
    base_body.extend(100_000_000i32.to_be_bytes()); // fNelems
    base_body.extend(0i32.to_be_bytes()); // fNrowIndex
    base_body.extend(0.0f64.to_be_bytes()); // fTol
    tiny_sym.extend((0x4000_0000u32 | (base_body.len() as u32 + 2)).to_be_bytes());
    tiny_sym.extend(5u16.to_be_bytes());
    tiny_sym.extend(base_body);
    assert!(matches!(
        parse_matrix("TMatrixTSym<double>", &tiny_sym, 0),
        Err(Error::Format { .. })
    ));

    // Non-object branches from other fixtures must be classified false and refused where unsupported.
    let stl_file = RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/stl_vectors.root"
        ))
        .unwrap(),
    )
    .unwrap();
    let stl_tree = stl_file.tree_at("ntuple/Events").unwrap();
    let b_vf = stl_tree.branch("jet_pt").unwrap();
    assert!(!is_object_branch(b_vf));
    assert!(!is_object_vector_branch(b_vf));

    let b_str = stl_tree.branch("label").unwrap();
    assert!(!is_object_branch(b_str));
    assert!(!is_object_vector_branch(b_str));
    assert!(matches!(
        stl_file.read_object_entry(b_str, 0),
        Err(Error::Unsupported(_))
    ));

    let b_num = stl_tree.branch("evt").unwrap();
    assert!(!is_object_branch(b_num));
    assert!(!is_object_vector_branch(b_num));
    assert!(matches!(
        stl_file.read_object_entry(b_num, 0),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn generic_streamed_engine_reads_diverse_objects_and_handwritten_streamers() {
    let file = open();
    // Reuse cached StreamerTable across diverse TKey objects via read_streamed_at.
    let table1 = file.streamer_table().unwrap();
    let table2 = file.streamer_table().unwrap();
    assert!(std::sync::Arc::ptr_eq(&table1, &table2));
    assert!(!table1.is_empty());
    assert!(table1.contains("CustomTrack"));

    for path in [
        "linalg/vec_f",
        "linalg/mat_f",
        "colls/map",
        "nd/h2_d",
        "profiles3d/mean",
        "graphs2d/asymm",
    ] {
        let obj = file.read_streamed_at(path).unwrap();
        assert!(!obj.root().class.is_empty(), "{path}");
    }

    // Verify TExMap hand-written streamer against exact ROOT 6.38.04 wire vector (2 entries: 1000->2000, 3000->4000).
    let hex = "4000004c000300010000000000000000000000650000000200000000000000000000006500000000000003e800000000000007d00000006400000000000000c90000000000000bb80000000000000fa0";
    let texmap_bytes: Vec<u8> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect();
    let empty_table = StreamerTable::new(&[]);
    let em = parse_object(&empty_table, "TExMap", &texmap_bytes, 0).unwrap();
    assert_eq!(em.root().get_i64("fSize"), Some(101));
    assert_eq!(em.root().get_i64("fTally"), Some(2));
    let keys: Vec<i64> = em
        .root()
        .get_array("keys")
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    let vals: Vec<i64> = em
        .root()
        .get_array("values")
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    assert_eq!(keys, [1000, 3000]);
    assert_eq!(vals, [2000, 4000]);

    // Verify TPair hand-written streamer directly (TObject + null fKey + TObjString fValue pointer).
    let mut tpair_bytes = vec![0, 1, 0, 0, 0, 0, 0, 0, 0, 0]; // TObject
    tpair_bytes.extend(0u32.to_be_bytes()); // fKey = null
    let mut os_body = vec![0, 1, 0, 0, 0, 0, 0, 0, 0, 0];
    os_body.push(2);
    os_body.extend(b"hi");
    let mut os_rec = (0x4000_0000u32 | (os_body.len() as u32 + 2))
        .to_be_bytes()
        .to_vec();
    os_rec.extend(1u16.to_be_bytes());
    os_rec.extend(os_body);
    let mut ptr_body = 0xFFFF_FFFFu32.to_be_bytes().to_vec();
    ptr_body.extend(b"TObjString\0");
    ptr_body.extend(os_rec);
    tpair_bytes.extend((0x4000_0000u32 | (ptr_body.len() as u32)).to_be_bytes());
    tpair_bytes.extend(ptr_body);
    let tp = parse_object(&empty_table, "TPair", &tpair_bytes, 0).unwrap();
    assert!(tp.root().get("fKey").unwrap().is_null());
    let fval = tp.root().get("fValue").unwrap();
    assert!(fval.as_pointer().is_some());
    assert_eq!(
        tp.resolve(fval).unwrap().unwrap().get_str("fString"),
        Some("hi")
    );

    // Verify TParameter<T> v1 (identical layout to v2) and typedef spelling.
    let mut p1_body = vec![0, 1, 0, 0, 0, 0, 0, 0, 0, 0];
    p1_body.push(3);
    p1_body.extend(b"lum");
    p1_body.extend(137.5f64.to_be_bytes());
    let mut p1_rec = (0x4000_0000u32 | (p1_body.len() as u32 + 2))
        .to_be_bytes()
        .to_vec();
    p1_rec.extend(1u16.to_be_bytes());
    p1_rec.extend(p1_body);
    let p1 = parse_parameter("TParameter<Double_t>", &p1_rec, 0).unwrap();
    assert_eq!((p1.name.as_str(), p1.value.as_f64()), ("lum", Some(137.5)));
}
