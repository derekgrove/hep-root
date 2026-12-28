//! Integration tests for hep-root v0.5.0 Workstream 1:
//! 1. Nested numeric vectors (`std::vector<std::vector<T>>` and depth >= 2)
//! 2. Full string support (`TLeafC`, bulk `read_strings`, `std::vector<std::string>`, `std::vector<TString>`)
//! 3. ROOT 5 `TTree` (v16..=20), `TBranch` (v11..=13), `TBranchElement` (v8..=10) compatibility
//! 4. Compressed float leaves (`Float16_t` and `Double32_t`, plain / range-quantized / bit-truncated / arrays / split collections / flat leaves)
//! 5. Typed `Values` and `NestedValues` ergonomics

use std::collections::HashMap;

use hep_root::bulk::{NestedValues, Values};
use hep_root::columns::{
    inventory, layout, nested_vector_info, nested_vector_values, Kind, Layout, Shape,
    MAX_VECTOR_DEPTH,
};
use hep_root::cursor::{BYTE_COUNT_MASK, CLASS_MASK, MAP_OFFSET, NEW_CLASS_TAG};
use hep_root::strings::{
    is_string, is_string_vector, value as string_value, vector_values as string_vector_values,
};
use hep_root::tree::{entries_from_start, parse_tree, Branch, Leaf};
use hep_root::{Error, LocalFile, RootFile};

fn open(name: &str) -> RootFile<LocalFile> {
    let path = format!("{}/tests/vectors/{name}", env!("CARGO_MANIFEST_DIR"));
    RootFile::open(LocalFile::open(path).unwrap()).unwrap()
}

// ===========================================================================
// 1. Nested numeric vectors (depth 2 and depth 3)
// ===========================================================================

fn expected_vvf(e: usize) -> Vec<Vec<f32>> {
    match e {
        0 => vec![],
        1 => vec![vec![1.5, -2.25], vec![], vec![3.0]],
        2 => vec![vec![0.0]],
        _ => (0..e % 3)
            .map(|i| {
                (0..(e + i) % 4)
                    .map(|j| e as f32 + 0.25 * i as f32 - 0.5 * j as f32)
                    .collect()
            })
            .collect(),
    }
}

fn expected_vvi(e: usize) -> Vec<Vec<i32>> {
    match e {
        0 => vec![vec![]],
        1 => vec![vec![10, 20], vec![-5]],
        2 => vec![],
        _ => (0..e % 3)
            .map(|i| {
                (0..(e + i) % 4)
                    .map(|j| (e * 100 + i * 10 + j) as i32 - 50)
                    .collect()
            })
            .collect(),
    }
}

fn expected_vvb(e: usize) -> Vec<Vec<bool>> {
    match e {
        0 => vec![vec![true, false], vec![]],
        1 => vec![vec![], vec![false, true, true]],
        2 => vec![],
        _ => (0..e % 3)
            .map(|i| {
                (0..(e + i) % 4)
                    .map(|j| (e + i + j).is_multiple_of(2))
                    .collect()
            })
            .collect(),
    }
}

fn expected_vvvi(e: usize) -> Vec<Vec<Vec<i32>>> {
    match e {
        0 => vec![vec![vec![1, 2], vec![]], vec![]],
        1 => vec![vec![], vec![vec![42]]],
        2 => vec![],
        _ => (0..e % 3)
            .map(|i| {
                (0..(e + i) % 4)
                    .map(|j| {
                        (0..j % 3)
                            .map(|k| (e * 10 + i * 3 + j + k) as i32)
                            .collect()
                    })
                    .collect()
            })
            .collect(),
    }
}

fn reconstruct_2d<T: Clone>(nested: &NestedValues, flat: &[T]) -> Vec<Vec<Vec<T>>> {
    assert_eq!(nested.depth(), 2);
    let r0 = nested.level_ranges(0).unwrap();
    let r1 = nested.level_ranges(1).unwrap();
    r0.into_iter()
        .map(|outer| outer.map(|i| flat[r1[i].clone()].to_vec()).collect())
        .collect()
}

fn reconstruct_3d<T: Clone>(nested: &NestedValues, flat: &[T]) -> Vec<Vec<Vec<Vec<T>>>> {
    assert_eq!(nested.depth(), 3);
    let r0 = nested.level_ranges(0).unwrap();
    let r1 = nested.level_ranges(1).unwrap();
    let r2 = nested.level_ranges(2).unwrap();
    r0.into_iter()
        .map(|o0| {
            o0.map(|i1| {
                r1[i1]
                    .clone()
                    .map(|i2| flat[r2[i2].clone()].to_vec())
                    .collect()
            })
            .collect()
        })
        .collect()
}

#[test]
fn nested_numeric_vectors_depth_2_and_3_across_baskets() {
    let file = open("tree_v05.root");
    let tree = file.tree_at("Events").unwrap();
    assert_eq!(tree.entries, 10);

    let inv = inventory(&tree);
    let shape_of = |path: &str| inv.iter().find(|b| b.path == path).unwrap().shape.clone();

    // Classification & Kind::of refusal
    for (name, kind, depth) in [
        ("vvf", Kind::F32, 2usize),
        ("vvi", Kind::I32, 2),
        ("vvb", Kind::Bool, 2),
        ("vvvi", Kind::I32, 3),
    ] {
        let b = tree.branch(name).unwrap();
        assert_eq!(nested_vector_info(b), Some((kind, depth)), "{name}");
        assert_eq!(layout(b), Layout::NestedVector { depth }, "{name}");
        assert_eq!(
            shape_of(name),
            Shape::NestedVector { kind, depth },
            "{name}"
        );
        assert!(
            Kind::of(b).is_err(),
            "Kind::of must refuse nested vector {name}"
        );
        assert!(
            file.read_range(b, 0, 1).is_err(),
            "read_range must refuse nested vector {name}"
        );
        assert!(b.write_basket >= 2, "{name} should span multiple baskets");
    }

    // Full and partial ranges for vvf, vvi, vvb, vvvi
    let b_vvf = tree.branch("vvf").unwrap();
    let b_vvi = tree.branch("vvi").unwrap();
    let b_vvb = tree.branch("vvb").unwrap();
    let b_vvvi = tree.branch("vvvi").unwrap();

    for (first, last) in [(0, 10), (0, 3), (2, 8), (5, 10), (4, 5), (7, 7)] {
        let nv_f = file.read_nested_range(b_vvf, first, last).unwrap();
        assert_eq!(nv_f.entries(), (last - first) as usize);
        assert_eq!(nv_f.depth(), 2);
        assert!(nv_f.level_counts(2).is_none());
        assert!(nv_f.level_ranges(2).is_none());
        let flat_f = nv_f.to_f32_vec().unwrap();
        assert_eq!(nv_f.values().to_f32_vec().unwrap(), flat_f);
        assert_eq!(
            nv_f.to_f64_lossy(),
            flat_f.iter().map(|&v| v as f64).collect::<Vec<_>>()
        );
        assert!(nv_f.to_i32_vec().is_err());
        let want_f: Vec<_> = (first as usize..last as usize).map(expected_vvf).collect();
        assert_eq!(
            reconstruct_2d(&nv_f, &flat_f),
            want_f,
            "vvf {first}..{last}"
        );

        let nv_i = file.read_nested_range(b_vvi, first, last).unwrap();
        let flat_i = nv_i.to_i32_vec().unwrap();
        let want_i: Vec<_> = (first as usize..last as usize).map(expected_vvi).collect();
        assert_eq!(
            reconstruct_2d(&nv_i, &flat_i),
            want_i,
            "vvi {first}..{last}"
        );

        let nv_b = file.read_nested_range(b_vvb, first, last).unwrap();
        let flat_b = nv_b.to_bool_vec().unwrap();
        let want_b: Vec<_> = (first as usize..last as usize).map(expected_vvb).collect();
        assert_eq!(
            reconstruct_2d(&nv_b, &flat_b),
            want_b,
            "vvb {first}..{last}"
        );

        let nv_3 = file.read_nested_range(b_vvvi, first, last).unwrap();
        assert_eq!(nv_3.depth(), 3);
        let flat_3 = nv_3.to_i32_vec().unwrap();
        let want_3: Vec<_> = (first as usize..last as usize).map(expected_vvvi).collect();
        assert_eq!(
            reconstruct_3d(&nv_3, &flat_3),
            want_3,
            "vvvi {first}..{last}"
        );
    }

    // Single-entry read_nested_values agrees with every entry
    for e in 0..10 {
        let nv = file.read_nested_values(b_vvf, e as i64).unwrap();
        assert_eq!(nv.entries(), 1);
        assert_eq!(
            reconstruct_2d(&nv, &nv.to_f32_vec().unwrap()),
            vec![expected_vvf(e)]
        );

        let nv3 = file.read_nested_values(b_vvvi, e as i64).unwrap();
        assert_eq!(nv3.entries(), 1);
        assert_eq!(
            reconstruct_3d(&nv3, &nv3.to_i32_vec().unwrap()),
            vec![expected_vvvi(e)]
        );
    }

    // Non-nested branches refused by read_nested_values / read_nested_range
    assert!(file
        .read_nested_values(tree.branch("idx").unwrap(), 0)
        .is_err());
    assert!(file
        .read_nested_range(tree.branch("vs_std").unwrap(), 0, 1)
        .is_err());
    assert!(file.read_nested_range(b_vvf, 0, 11).is_err());
    assert!(file.read_nested_range(b_vvf, 5, 4).is_err());

    // Coalesced basket reads: 10 baskets read in far fewer requests than 10
    let before = file.stats().requests;
    let _ = file.read_nested_range(b_vvf, 0, 10).unwrap();
    let requests = file.stats().requests - before;
    assert!(
        requests < b_vvf.write_basket as u64,
        "expected coalesced reads for 10 baskets, did {requests}"
    );
}

fn wrap_stl_entry(version: u16, body: &[u8]) -> Vec<u8> {
    let mut out = (BYTE_COUNT_MASK | (body.len() as u32 + 2))
        .to_be_bytes()
        .to_vec();
    out.extend_from_slice(&version.to_be_bytes());
    out.extend_from_slice(body);
    out
}

#[test]
fn nested_vector_all_eleven_kinds_deep_nesting_and_hostile_inputs() {
    // Encode [[v0, v1], []] for every one of the 11 basic numeric Kinds
    let encode_2d = |raw_items: &[u8], count0: i32| -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&2i32.to_be_bytes()); // outer len = 2
        body.extend_from_slice(&count0.to_be_bytes());
        body.extend_from_slice(raw_items);
        body.extend_from_slice(&0i32.to_be_bytes()); // second inner empty
        wrap_stl_entry(10, &body)
    };

    assert_eq!(
        nested_vector_values(Kind::Bool, 2, &encode_2d(&[1, 0], 2))
            .unwrap()
            .to_bool_vec()
            .unwrap(),
        vec![true, false]
    );
    assert_eq!(
        nested_vector_values(Kind::I8, 2, &encode_2d(&[0xff, 7], 2))
            .unwrap()
            .to_i8_vec()
            .unwrap(),
        vec![-1, 7]
    );
    assert_eq!(
        nested_vector_values(Kind::U8, 2, &encode_2d(&[200, 5], 2))
            .unwrap()
            .to_u8_vec()
            .unwrap(),
        vec![200, 5]
    );
    assert_eq!(
        nested_vector_values(
            Kind::I16,
            2,
            &encode_2d(&[(-300i16).to_be_bytes(), 12i16.to_be_bytes()].concat(), 2)
        )
        .unwrap()
        .to_i16_vec()
        .unwrap(),
        vec![-300, 12]
    );
    assert_eq!(
        nested_vector_values(
            Kind::U16,
            2,
            &encode_2d(&[60000u16.to_be_bytes(), 1u16.to_be_bytes()].concat(), 2)
        )
        .unwrap()
        .to_u16_vec()
        .unwrap(),
        vec![60000, 1]
    );
    assert_eq!(
        nested_vector_values(
            Kind::I32,
            2,
            &encode_2d(&[(-70000i32).to_be_bytes(), 9i32.to_be_bytes()].concat(), 2)
        )
        .unwrap()
        .to_i32_vec()
        .unwrap(),
        vec![-70000, 9]
    );
    assert_eq!(
        nested_vector_values(
            Kind::U32,
            2,
            &encode_2d(
                &[3_000_000_001u32.to_be_bytes(), 4u32.to_be_bytes()].concat(),
                2
            )
        )
        .unwrap()
        .to_u32_vec()
        .unwrap(),
        vec![3_000_000_001, 4]
    );
    assert_eq!(
        nested_vector_values(
            Kind::I64,
            2,
            &encode_2d(
                &[(-9_000_000_001i64).to_be_bytes(), 2i64.to_be_bytes()].concat(),
                2
            )
        )
        .unwrap()
        .to_i64_vec()
        .unwrap(),
        vec![-9_000_000_001, 2]
    );
    assert_eq!(
        nested_vector_values(
            Kind::U64,
            2,
            &encode_2d(
                &[10_000_000_001u64.to_be_bytes(), 0u64.to_be_bytes()].concat(),
                2
            )
        )
        .unwrap()
        .to_u64_vec()
        .unwrap(),
        vec![10_000_000_001, 0]
    );
    assert_eq!(
        nested_vector_values(
            Kind::F32,
            2,
            &encode_2d(
                &[1.25f32.to_be_bytes(), (-0.5f32).to_be_bytes()].concat(),
                2
            )
        )
        .unwrap()
        .to_f32_vec()
        .unwrap(),
        vec![1.25, -0.5]
    );
    assert_eq!(
        nested_vector_values(
            Kind::F64,
            2,
            &encode_2d(
                &[3.5f64.to_be_bytes(), (-1.75f64).to_be_bytes()].concat(),
                2
            )
        )
        .unwrap()
        .to_f64_vec()
        .unwrap(),
        vec![3.5, -1.75]
    );

    // Depth 4 test: [[[[99]]]]
    let mut d4_body = Vec::new();
    for _ in 0..4 {
        d4_body.extend_from_slice(&1i32.to_be_bytes());
    }
    d4_body.extend_from_slice(&99i32.to_be_bytes());
    let nv4 = nested_vector_values(Kind::I32, 4, &wrap_stl_entry(10, &d4_body)).unwrap();
    assert_eq!(nv4.depth(), 4);
    assert_eq!(
        nv4.offsets,
        vec![vec![0, 1], vec![0, 1], vec![0, 1], vec![0, 1]]
    );
    assert_eq!(nv4.to_i32_vec().unwrap(), vec![99]);
    assert_eq!(nv4.level_counts(0), Some(vec![1]));

    // Spacing variants & depth cap (MAX_VECTOR_DEPTH = 32)
    let make_vec_branch = |class: &str| Branch {
        name: "v".into(),
        title: "v".into(),
        kind: "TBranchElement".into(),
        version: 10,
        class_name: class.into(),
        compress: 0,
        basket_size: 0,
        entry_offset_len: 12,
        write_basket: 0,
        entry_number: 0,
        split_level: 0,
        entries: 0,
        first_entry: 0,
        tot_bytes: 0,
        zip_bytes: 0,
        basket_bytes: Vec::new(),
        basket_entry: Vec::new(),
        basket_seek: Vec::new(),
        embedded_baskets: Vec::new(),
        kept_unread: None,
        branches: Vec::new(),
        leaves: vec![Leaf {
            name: "v".into(),
            title: "v".into(),
            class: "TLeafElement".into(),
            len: 1,
            offset: 0,
            unsigned: false,
            element_type: -1,
            count: None,
            at: 0,
            leaf_count_at: None,
        }],
        element_type: 0,
        streamer_type: -1,
        checksum: 0,
        class_version: 0,
        element_id: -1,
    };
    assert_eq!(
        nested_vector_info(&make_vec_branch("std::vector<std::vector<double>>")),
        Some((Kind::F64, 2))
    );
    assert_eq!(
        nested_vector_info(&make_vec_branch("vector<vector<unsigned long> >")),
        Some((Kind::U64, 2))
    );
    let max_cls = format!(
        "{}int{}",
        "std::vector<".repeat(MAX_VECTOR_DEPTH),
        ">".repeat(MAX_VECTOR_DEPTH)
    );
    assert_eq!(
        nested_vector_info(&make_vec_branch(&max_cls)),
        Some((Kind::I32, MAX_VECTOR_DEPTH))
    );
    let too_deep = format!(
        "{}int{}",
        "std::vector<".repeat(MAX_VECTOR_DEPTH + 1),
        ">".repeat(MAX_VECTOR_DEPTH + 1)
    );
    assert_eq!(nested_vector_info(&make_vec_branch(&too_deep)), None);
    assert!(matches!(
        nested_vector_values(Kind::I32, 1, &[]),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        nested_vector_values(Kind::I32, MAX_VECTOR_DEPTH + 1, &[]),
        Err(Error::Unsupported(_))
    ));

    // Hostile nested vector inputs: missing byte count, wrong byte count, memberwise flag, negative count, huge count, trailing bytes
    let good = encode_2d(&[1i32.to_be_bytes(), 2i32.to_be_bytes()].concat(), 2);
    let mut no_flag = good.clone();
    no_flag[0] &= !0x40;
    assert!(nested_vector_values(Kind::I32, 2, &no_flag).is_err());

    let mut trailing = good.clone();
    trailing.push(0);
    assert!(nested_vector_values(Kind::I32, 2, &trailing).is_err());

    let memberwise = wrap_stl_entry(0x400a, &0i32.to_be_bytes());
    assert!(matches!(
        nested_vector_values(Kind::I32, 2, &memberwise),
        Err(Error::Unsupported(_))
    ));

    let neg_outer = wrap_stl_entry(10, &(-1i32).to_be_bytes());
    assert!(nested_vector_values(Kind::I32, 2, &neg_outer).is_err());

    let huge_outer = wrap_stl_entry(10, &i32::MAX.to_be_bytes());
    assert!(nested_vector_values(Kind::I32, 2, &huge_outer).is_err());

    let mut huge_inner = Vec::new();
    huge_inner.extend_from_slice(&1i32.to_be_bytes());
    huge_inner.extend_from_slice(&i32::MAX.to_be_bytes());
    assert!(nested_vector_values(Kind::I32, 2, &wrap_stl_entry(10, &huge_inner)).is_err());
}

// ===========================================================================
// 2. Full string support: TLeafC, bulk read_strings, vector<string>, vector<TString>
// ===========================================================================

#[test]
fn strings_tleafc_bulk_and_string_vectors_across_baskets() {
    let file = open("tree_v05.root");
    let tree = file.tree_at("Events").unwrap();
    let inv = inventory(&tree);
    let shape_of = |path: &str| inv.iter().find(|b| b.path == path).unwrap().shape.clone();

    let b_std = tree.branch("s_std").unwrap();
    let b_tstr = tree.branch("s_tstr").unwrap();
    let b_cstr = tree.branch("s_cstr").unwrap();
    let b_vs = tree.branch("vs_std").unwrap();
    let b_vt = tree.branch("vs_tstr").unwrap();

    assert!(is_string(b_std) && is_string(b_tstr) && is_string(b_cstr));
    assert!(!is_string(b_vs) && !is_string(b_vt));
    assert!(is_string_vector(b_vs) && is_string_vector(b_vt));
    assert!(!is_string_vector(b_std) && !is_string_vector(b_tstr) && !is_string_vector(b_cstr));

    assert_eq!(layout(b_std), Layout::String);
    assert_eq!(layout(b_tstr), Layout::String);
    assert_eq!(layout(b_cstr), Layout::CString);
    assert_eq!(layout(b_vs), Layout::VectorString);
    assert_eq!(layout(b_vt), Layout::VectorString);

    assert_eq!(shape_of("s_std"), Shape::String);
    assert_eq!(shape_of("s_tstr"), Shape::String);
    assert_eq!(shape_of("s_cstr"), Shape::String);
    assert_eq!(shape_of("vs_std"), Shape::VectorString);
    assert_eq!(shape_of("vs_tstr"), Shape::VectorString);

    // Scalar string APIs must still refuse string vectors with "scalar" in message
    assert!(file
        .read_string(b_vs, 0)
        .unwrap_err()
        .to_string()
        .contains("scalar"));
    assert!(file
        .read_strings(b_vs, 0, 2)
        .unwrap_err()
        .to_string()
        .contains("scalar"));
    assert!(file
        .read_strings(b_vt, 0, 2)
        .unwrap_err()
        .to_string()
        .contains("scalar"));

    let long_str = "x".repeat(300);
    let nul_str = "a\0b".to_string();

    let want_std: Vec<String> = vec![
        "".into(),
        "ascii".into(),
        "μ-unicode-π".into(),
        long_str.clone(),
        nul_str.clone(),
        "entry-5".into(),
        "entry-6".into(),
        "entry-7".into(),
        "entry-8".into(),
        "entry-9".into(),
    ];
    let want_tstr: Vec<String> = vec![
        "".into(),
        "ascii".into(),
        nul_str.clone(),
        long_str.clone(),
        "μ-unicode-π".into(),
        "entry-5".into(),
        "entry-6".into(),
        "entry-7".into(),
        "entry-8".into(),
        "entry-9".into(),
    ];
    let want_cstr: Vec<String> = vec![
        "".into(),
        "ascii".into(),
        "μ-unicode-π".into(),
        long_str.clone(),
        "".into(),
        "entry-5".into(),
        "entry-6".into(),
        "entry-7".into(),
        "entry-8".into(),
        "entry-9".into(),
    ];
    let want_vs: Vec<Vec<String>> = vec![
        vec![],
        vec!["".into(), "alpha".into(), "μ-beta".into(), long_str.clone()],
        vec!["solo".into()],
        vec!["".into(), "".into()],
        vec!["b1".into(), "b2".into(), "b3".into()],
        vec![],
        vec!["entry-6".into(), "μ-entry-6".into()],
        vec![],
        vec!["entry-8".into(), "μ-entry-8".into()],
        vec![],
    ];
    let want_vt: Vec<Vec<String>> = vec![
        vec![],
        vec![
            "".into(),
            "alpha".into(),
            "μ-beta".into(),
            long_str.clone(),
            nul_str.clone(),
        ],
        vec!["solo".into()],
        vec!["".into(), "".into()],
        vec!["b1".into(), nul_str.clone(), "b3".into()],
        vec![],
        vec!["entry-6".into(), "μ-entry-6".into()],
        vec![],
        vec!["entry-8".into(), "μ-entry-8".into()],
        vec![],
    ];

    // Full and multi-basket sub-ranges
    for (first, last) in [(0, 10), (0, 4), (2, 7), (4, 10), (5, 5)] {
        let r = first as usize..last as usize;
        assert_eq!(
            file.read_strings(b_std, first, last).unwrap(),
            want_std[r.clone()],
            "s_std {first}..{last}"
        );
        assert_eq!(
            file.read_strings(b_tstr, first, last).unwrap(),
            want_tstr[r.clone()],
            "s_tstr {first}..{last}"
        );
        assert_eq!(
            file.read_strings(b_cstr, first, last).unwrap(),
            want_cstr[r.clone()],
            "s_cstr {first}..{last}"
        );
        assert_eq!(
            file.read_string_vectors(b_vs, first, last).unwrap(),
            want_vs[r.clone()],
            "vs_std {first}..{last}"
        );
        assert_eq!(
            file.read_string_vectors(b_vt, first, last).unwrap(),
            want_vt[r.clone()],
            "vs_tstr {first}..{last}"
        );
    }

    // Single-entry reads agree
    for e in 0..10 {
        assert_eq!(file.read_string(b_std, e as i64).unwrap(), want_std[e]);
        assert_eq!(file.read_string(b_tstr, e as i64).unwrap(), want_tstr[e]);
        assert_eq!(file.read_string(b_cstr, e as i64).unwrap(), want_cstr[e]);
        assert_eq!(file.read_string_vector(b_vs, e as i64).unwrap(), want_vs[e]);
        assert_eq!(file.read_string_vector(b_vt, e as i64).unwrap(), want_vt[e]);
    }

    // Existing scalar_strings.root `tags` branch (std::vector<std::string>) also reads cleanly!
    let sf = open("scalar_strings.root");
    let mt = sf.tree_at("MetaData").unwrap();
    let tags = mt.branch("tags").unwrap();
    assert!(is_string_vector(tags));
    assert_eq!(
        sf.read_string_vectors(tags, 0, 5).unwrap(),
        vec![
            vec!["".to_string()],
            vec!["metadata".to_string()],
            vec!["μ-metadata".to_string()],
            vec!["x".repeat(300)],
            vec!["a".to_string()], // ROOT truncates std::string at NUL inside vector<string>
        ]
    );

    // Fixed-length NUL-terminated TLeafC (entry_offset_len == 0)
    let mut fixed_cstr = b_cstr.clone();
    fixed_cstr.entry_offset_len = 0;
    assert_eq!(string_value(&fixed_cstr, b"hello\0\0\0").unwrap(), "hello");
    assert_eq!(string_value(&fixed_cstr, b"\0\0\0\0").unwrap(), "");
    assert_eq!(string_value(&fixed_cstr, b"full").unwrap(), "full");
    assert!(string_value(&fixed_cstr, &[0xff, 0xfe, 0]).is_err());

    // Hostile string vector payloads
    assert!(string_vector_values(b_vs, &[]).is_err());
    assert!(string_vector_values(b_vs, &wrap_stl_entry(10, &(-1i32).to_be_bytes())).is_err());
    assert!(string_vector_values(b_vs, &wrap_stl_entry(10, &i32::MAX.to_be_bytes())).is_err());
    assert!(matches!(
        string_vector_values(b_vs, &wrap_stl_entry(0x400a, &0i32.to_be_bytes())),
        Err(Error::Unsupported(_))
    ));
    let mut bad_utf8 = 1i32.to_be_bytes().to_vec();
    bad_utf8.extend_from_slice(&[1, 0xff]);
    assert!(string_vector_values(b_vs, &wrap_stl_entry(10, &bad_utf8)).is_err());
    let mut trailing = 1i32.to_be_bytes().to_vec();
    trailing.extend_from_slice(&[1, b'a', 0]);
    assert!(string_vector_values(b_vs, &wrap_stl_entry(10, &trailing)).is_err());
}

// ===========================================================================
// 3. ROOT 5 TTree (v16..=20), TBranch (v11..=13), TBranchElement (v8..=10)
// ===========================================================================

/// Helper to read a ROOT versioned header (4-byte byte count + 2-byte version) at `at`.
fn hdr(data: &[u8], at: usize) -> (u16, usize, usize) {
    let bc = u32::from_be_bytes(data[at..at + 4].try_into().unwrap());
    assert!(bc & BYTE_COUNT_MASK != 0, "missing byte count at {at}");
    let end = at + 4 + (bc & !BYTE_COUNT_MASK) as usize;
    let ver = u16::from_be_bytes([data[at + 4], data[at + 5]]);
    (ver, at + 6, end)
}

fn wrap_ver(version: u16, body: &[u8]) -> Vec<u8> {
    let mut out = (BYTE_COUNT_MASK | (body.len() as u32 + 2))
        .to_be_bytes()
        .to_vec();
    out.extend_from_slice(&version.to_be_bytes());
    out.extend_from_slice(body);
    out
}

fn read_tstring(data: &[u8], at: usize) -> (String, usize) {
    let n = data[at] as usize;
    if n == 255 {
        let len = u32::from_be_bytes(data[at + 1..at + 5].try_into().unwrap()) as usize;
        let s = String::from_utf8_lossy(&data[at + 5..at + 5 + len]).into_owned();
        (s, at + 5 + len)
    } else {
        let s = String::from_utf8_lossy(&data[at + 1..at + 1 + n]).into_owned();
        (s, at + 1 + n)
    }
}

fn read_tobject(data: &[u8], at: usize) -> usize {
    let bits = u32::from_be_bytes(data[at + 6..at + 10].try_into().unwrap());
    if bits & (1 << 4) != 0 {
        at + 12
    } else {
        at + 10
    }
}

#[derive(Clone, Copy)]
struct TreeVersions {
    tree: u16,
    branch: u16,
    branch_element: u16,
    seek_flag: u8,
}

/// Rewrite a real ROOT 6 `TTree` (v20) record into an older ROOT 5/6 layout (down to TTree v16,
/// TBranch v11, TBranchElement v8/v9), updating every byte count and remapping class/object
/// back-reference offsets so all branches and leaves remain valid.
struct TreeRewriter<'a> {
    src: &'a [u8],
    origin: u64,
    vers: TreeVersions,
    /// Map from old buffer displacement (origin + old_pos + MAP_OFFSET) to new displacement.
    ref_map: HashMap<u64, u64>,
    /// Class names by old class-tag displacement.
    classes: HashMap<u64, String>,
}

impl<'a> TreeRewriter<'a> {
    fn rewrite_tree(src: &'a [u8], origin: u64, vers: TreeVersions) -> Vec<u8> {
        let mut rw = TreeRewriter {
            src,
            origin,
            vers,
            ref_map: HashMap::new(),
            classes: HashMap::new(),
        };
        let (v, mut p, end) = hdr(src, 0);
        assert_eq!(v, 20);
        let mut body = Vec::new();
        // TNamed, TAttLine, TAttFill, TAttMarker
        for _ in 0..4 {
            let e = hdr(src, p).2;
            body.extend_from_slice(&src[p..e]);
            p = e;
        }
        // fEntries, fTotBytes, fZipBytes, fSavedBytes
        body.extend_from_slice(&src[p..p + 32]);
        p += 32;
        // fFlushedBytes (v18+)
        if vers.tree >= 18 {
            body.extend_from_slice(&src[p..p + 8]);
        }
        p += 8;
        // fWeight(8), fTimerInterval(4), fScanField(4), fUpdate(4)
        body.extend_from_slice(&src[p..p + 20]);
        p += 20;
        // fDefaultEntryOffsetLen (v17+)
        if vers.tree >= 17 {
            body.extend_from_slice(&src[p..p + 4]);
        }
        p += 4;
        // fNClusterRange (v19+)
        let n_cluster = i32::from_be_bytes(src[p..p + 4].try_into().unwrap()) as usize;
        if vers.tree >= 19 {
            body.extend_from_slice(&src[p..p + 4]);
        }
        p += 4;
        // fMaxEntries, fMaxEntryLoop, fMaxVirtualSize, fAutoSave
        body.extend_from_slice(&src[p..p + 32]);
        p += 32;
        // fAutoFlush (v18+)
        if vers.tree >= 18 {
            body.extend_from_slice(&src[p..p + 8]);
        }
        p += 8;
        // fEstimate
        body.extend_from_slice(&src[p..p + 8]);
        p += 8;
        // fClusterRangeEnd & fClusterSize (v19+)
        let cluster_len = 1 + n_cluster * 8 + 1 + n_cluster * 8;
        if vers.tree >= 19 {
            body.extend_from_slice(&src[p..p + cluster_len]);
        }
        p += cluster_len;
        // TIOFeatures (v20+)
        let tio_end = hdr(src, p).2;
        if vers.tree >= 20 {
            body.extend_from_slice(&src[p..tio_end]);
        }
        p = tio_end;
        // fBranches (TObjArray): base offset in output is 6 (4B byte count + 2B version) + body.len()
        let out_at = 6 + body.len();
        let (branches_bytes, next_p) = rw.rewrite_branch_array(p, out_at);
        body.extend_from_slice(&branches_bytes);
        // Copy remaining tail (fLeaves, fAliases, ...) unchanged; parse_tree stops after fBranches.
        body.extend_from_slice(&src[next_p..end]);
        wrap_ver(vers.tree, &body)
    }

    fn rewrite_branch_array(&mut self, at: usize, out_base: usize) -> (Vec<u8>, usize) {
        let (v, mut p, end) = hdr(self.src, at);
        assert_eq!(v, 3);
        let mut body = Vec::new();
        let to_end = read_tobject(self.src, p);
        body.extend_from_slice(&self.src[p..to_end]);
        p = to_end;
        let (_, name_end) = read_tstring(self.src, p);
        body.extend_from_slice(&self.src[p..name_end]);
        p = name_end;
        let n = i32::from_be_bytes(self.src[p..p + 4].try_into().unwrap());
        body.extend_from_slice(&self.src[p..p + 8]); // n + lower_bound
        p += 8;
        for _ in 0..n.max(0) {
            let elem_out = out_base + 6 + body.len();
            let (elem_bytes, next_p) = self.rewrite_object_any(p, elem_out, true);
            body.extend_from_slice(&elem_bytes);
            p = next_p;
        }
        (wrap_ver(3, &body), end)
    }

    fn rewrite_object_any(
        &mut self,
        at: usize,
        out_at: usize,
        rewrite_branches: bool,
    ) -> (Vec<u8>, usize) {
        let first = u32::from_be_bytes(self.src[at..at + 4].try_into().unwrap());
        if first == 0 {
            return (0u32.to_be_bytes().to_vec(), at + 4);
        }
        if first & BYTE_COUNT_MASK == 0 || first == NEW_CLASS_TAG {
            assert_eq!(first & CLASS_MASK, 0);
            let mapped = self
                .ref_map
                .get(&(first as u64))
                .copied()
                .unwrap_or(first as u64);
            return ((mapped as u32).to_be_bytes().to_vec(), at + 4);
        }
        let obj_end = at + 4 + (first & !BYTE_COUNT_MASK) as usize;
        let tag_pos = at + 4;
        let tag = u32::from_be_bytes(self.src[tag_pos..tag_pos + 4].try_into().unwrap());
        let old_obj_ref = self.origin + at as u64 + MAP_OFFSET;
        let new_obj_ref = self.origin + out_at as u64 + MAP_OFFSET;
        self.ref_map.insert(old_obj_ref, new_obj_ref);

        let mut inner = Vec::new();
        let body_start;
        let class = if tag == NEW_CLASS_TAG {
            let nul = self.src[tag_pos + 4..]
                .iter()
                .position(|&b| b == 0)
                .unwrap();
            let name =
                String::from_utf8_lossy(&self.src[tag_pos + 4..tag_pos + 4 + nul]).into_owned();
            let old_cls_ref = self.origin + tag_pos as u64 + MAP_OFFSET;
            let new_cls_ref = self.origin + (out_at + 4) as u64 + MAP_OFFSET;
            self.ref_map.insert(old_cls_ref, new_cls_ref);
            self.classes.insert(old_cls_ref, name.clone());
            inner.extend_from_slice(&NEW_CLASS_TAG.to_be_bytes());
            inner.extend_from_slice(&self.src[tag_pos + 4..tag_pos + 4 + nul + 1]);
            body_start = tag_pos + 4 + nul + 1;
            name
        } else {
            let old_cls_ref = (tag & !CLASS_MASK) as u64;
            let name = self.classes.get(&old_cls_ref).cloned().unwrap();
            let new_cls_ref = self
                .ref_map
                .get(&old_cls_ref)
                .copied()
                .unwrap_or(old_cls_ref);
            inner.extend_from_slice(&((new_cls_ref as u32) | CLASS_MASK).to_be_bytes());
            body_start = tag_pos + 4;
            name
        };

        let body_out_at = out_at + 4 + inner.len();
        if rewrite_branches && (class == "TBranch" || class == "TBranchElement") {
            let rewritten = self.rewrite_branch(body_start, &class, obj_end, body_out_at);
            inner.extend_from_slice(&rewritten);
        } else {
            // Copy leaves or other objects verbatim (remapping any back-reference in TLeaf::fLeafCount is handled if needed)
            if class.starts_with("TLeaf") {
                let rewritten = self.rewrite_leaf(body_start, &class, obj_end, body_out_at);
                inner.extend_from_slice(&rewritten);
            } else {
                inner.extend_from_slice(&self.src[body_start..obj_end]);
            }
        }
        let mut out = (BYTE_COUNT_MASK | inner.len() as u32)
            .to_be_bytes()
            .to_vec();
        out.extend_from_slice(&inner);
        (out, obj_end)
    }

    fn rewrite_leaf_array(&mut self, at: usize, out_base: usize) -> (Vec<u8>, usize) {
        let (v, mut p, end) = hdr(self.src, at);
        let mut body = Vec::new();
        let to_end = read_tobject(self.src, p);
        body.extend_from_slice(&self.src[p..to_end]);
        p = to_end;
        let (_, name_end) = read_tstring(self.src, p);
        body.extend_from_slice(&self.src[p..name_end]);
        p = name_end;
        let n = i32::from_be_bytes(self.src[p..p + 4].try_into().unwrap());
        body.extend_from_slice(&self.src[p..p + 8]);
        p += 8;
        for _ in 0..n.max(0) {
            let elem_out = out_base + 6 + body.len();
            let (elem_bytes, next_p) = self.rewrite_object_any(p, elem_out, false);
            body.extend_from_slice(&elem_bytes);
            p = next_p;
        }
        (wrap_ver(v, &body), end)
    }

    fn rewrite_leaf(&mut self, at: usize, _class: &str, obj_end: usize, out_at: usize) -> Vec<u8> {
        let (leaf_ver, p_base, leaf_end) = hdr(self.src, at);
        let (base_ver, mut p, base_end) = hdr(self.src, p_base);
        let mut base_body = Vec::new();
        // TNamed
        let tn_end = hdr(self.src, p).2;
        base_body.extend_from_slice(&self.src[p..tn_end]);
        p = tn_end;
        // fLen(4), fLenType(4), fOffset(4), fIsRange(1), fIsUnsigned(1) = 14 bytes
        base_body.extend_from_slice(&self.src[p..p + 14]);
        p += 14;
        // fLeafCount object pointer
        let count_out = out_at + 6 + 6 + base_body.len();
        let (count_bytes, next_p) = self.rewrite_object_any(p, count_out, false);
        base_body.extend_from_slice(&count_bytes);
        base_body.extend_from_slice(&self.src[next_p..base_end]);
        let mut leaf_body = wrap_ver(base_ver, &base_body);
        leaf_body.extend_from_slice(&self.src[base_end..leaf_end]);
        let mut out = wrap_ver(leaf_ver, &leaf_body);
        out.extend_from_slice(&self.src[leaf_end..obj_end]);
        out
    }

    fn rewrite_tbranch_base(&mut self, at: usize, out_at: usize) -> (Vec<u8>, usize) {
        let (v, mut p, end) = hdr(self.src, at);
        assert_eq!(v, 13);
        let mut body = Vec::new();
        // TNamed, TAttFill
        for _ in 0..2 {
            let e = hdr(self.src, p).2;
            body.extend_from_slice(&self.src[p..e]);
            p = e;
        }
        // fCompress(4), fBasketSize(4), fEntryOffsetLen(4), fWriteBasket(4), fEntryNumber(8) = 24 bytes
        body.extend_from_slice(&self.src[p..p + 24]);
        p += 24;
        // TIOFeatures (v13+)
        let tio_end = hdr(self.src, p).2;
        if self.vers.branch >= 13 {
            body.extend_from_slice(&self.src[p..tio_end]);
        }
        p = tio_end;
        // fOffset(4), fMaxBaskets(4), fSplitLevel(4), fEntries(8), fFirstEntry(8), fTotBytes(8), fZipBytes(8) = 44 bytes
        let max_baskets = i32::from_be_bytes(self.src[p + 4..p + 8].try_into().unwrap()) as usize;
        body.extend_from_slice(&self.src[p..p + 44]);
        p += 44;
        // fBranches
        let (sub_branches, next_p) = self.rewrite_branch_array(p, out_at + 6 + body.len());
        body.extend_from_slice(&sub_branches);
        p = next_p;
        // fLeaves
        let (leaves_bytes, next_p) = self.rewrite_leaf_array(p, out_at + 6 + body.len());
        body.extend_from_slice(&leaves_bytes);
        p = next_p;
        // fBaskets (copy verbatim)
        let baskets_end = hdr(self.src, p).2;
        body.extend_from_slice(&self.src[p..baskets_end]);
        p = baskets_end;
        // fBasketBytes (1 + 4*max_baskets), fBasketEntry (1 + 8*max_baskets), fBasketSeek (1 + 8*max_baskets)
        let bytes_len = 1 + max_baskets * 4;
        body.extend_from_slice(&self.src[p..p + bytes_len]);
        p += bytes_len;
        let entry_len = 1 + max_baskets * 8;
        body.extend_from_slice(&self.src[p..p + entry_len]);
        p += entry_len;
        // Rewrite fBasketSeek speedbump byte to vers.seek_flag (1 or 2)
        let orig_flag = self.src[p];
        body.push(if orig_flag == 0 {
            0
        } else {
            self.vers.seek_flag
        });
        p += 1;
        if orig_flag != 0 {
            body.extend_from_slice(&self.src[p..p + max_baskets * 8]);
            p += max_baskets * 8;
        }
        // fFileName + remainder
        body.extend_from_slice(&self.src[p..end]);
        (wrap_ver(self.vers.branch, &body), end)
    }

    fn rewrite_branch(&mut self, at: usize, class: &str, obj_end: usize, out_at: usize) -> Vec<u8> {
        if class == "TBranch" {
            let (base, _) = self.rewrite_tbranch_base(at, out_at);
            return base;
        }
        // TBranchElement v10 -> vers.branch_element (8..=10)
        let (ev, p_base, elem_end) = hdr(self.src, at);
        assert_eq!(ev, 10);
        let mut body = Vec::new();
        let (base_bytes, mut p) = self.rewrite_tbranch_base(p_base, out_at + 6);
        body.extend_from_slice(&base_bytes);
        // fClassName, fParentName, fClonesName
        for _ in 0..3 {
            let (_, next_p) = read_tstring(self.src, p);
            body.extend_from_slice(&self.src[p..next_p]);
            p = next_p;
        }
        // fCheckSum (u32)
        body.extend_from_slice(&self.src[p..p + 4]);
        p += 4;
        // fClassVersion: v10 has i16 (2 bytes), v8 & v9 have i32 (4 bytes)!
        let cls_ver = i16::from_be_bytes(self.src[p..p + 2].try_into().unwrap()) as i32;
        p += 2;
        if self.vers.branch_element >= 10 {
            body.extend_from_slice(&(cls_ver as i16).to_be_bytes());
        } else {
            body.extend_from_slice(&cls_ver.to_be_bytes());
        }
        // fID, fType, fStreamerType, fMaximum, fBranchCount, fBranchCount2
        body.extend_from_slice(&self.src[p..elem_end]);
        let mut out = wrap_ver(self.vers.branch_element, &body);
        out.extend_from_slice(&self.src[elem_end..obj_end]);
        out
    }
}

#[test]
fn root5_ttree_v16_17_18_tbranch_v11_tbranchelement_v8_9_parse_and_read() {
    let cases = [
        (
            "uproot_flat.root",
            "analysis",
            &["event", "weight", "Jet_pt"][..],
        ),
        (
            "stl_vectors.root",
            "ntuple/Events",
            &["jet_pt", "run", "evt"][..],
        ),
        (
            "tree_v05.root",
            "Events",
            &["idx", "ps/f16_range12", "ps/d32_range16"][..],
        ),
    ];
    let layouts = [
        TreeVersions {
            tree: 19,
            branch: 12,
            branch_element: 10,
            seek_flag: 1,
        },
        TreeVersions {
            tree: 18,
            branch: 11,
            branch_element: 9,
            seek_flag: 2,
        },
        TreeVersions {
            tree: 17,
            branch: 11,
            branch_element: 8,
            seek_flag: 1,
        },
        TreeVersions {
            tree: 16,
            branch: 11,
            branch_element: 8,
            seek_flag: 2,
        },
    ];

    for (fixture, tree_path, check_branches) in cases {
        let file = open(fixture);
        let key = file.tree_key(tree_path).unwrap();
        let (orig_bytes, origin) = file.read_object(&key).unwrap();
        let orig_tree = parse_tree(&orig_bytes, origin).unwrap();

        for vers in layouts {
            let rewritten = TreeRewriter::rewrite_tree(&orig_bytes, origin, vers);
            assert_eq!(
                entries_from_start(&rewritten),
                Some(orig_tree.entries),
                "{fixture} v{}",
                vers.tree
            );
            let old_tree = parse_tree(&rewritten, origin).unwrap_or_else(|e| {
                panic!(
                    "{fixture} TTree v{} TBranch v{} TBranchElement v{}: {e}",
                    vers.tree, vers.branch, vers.branch_element
                )
            });
            assert_eq!(old_tree.version, vers.tree);
            assert_eq!(old_tree.entries, orig_tree.entries);
            assert_eq!(old_tree.walk().len(), orig_tree.walk().len());

            // Read actual basket values through the rewritten ROOT 5 branch records!
            for &bpath in check_branches {
                let orig_b = orig_tree.branch(bpath).unwrap();
                let old_b = old_tree.branch(bpath).unwrap();
                assert_eq!(old_b.class_name, orig_b.class_name);
                assert_eq!(old_b.class_version, orig_b.class_version);
                assert_eq!(old_b.element_type, orig_b.element_type);
                assert_eq!(old_b.streamer_type, orig_b.streamer_type);
                assert_eq!(old_b.checksum, orig_b.checksum);
                assert_eq!(old_b.basket_seek, orig_b.basket_seek);
                assert_eq!(
                    file.read_range(old_b, 0, old_tree.entries).unwrap(),
                    file.read_range(orig_b, 0, orig_tree.entries).unwrap(),
                    "{fixture} {bpath} v{}",
                    vers.tree
                );
            }
        }
    }

    // Unsupported versions outside 16..=20, 11..=13, 8..=10 are refused with Error::Unsupported
    let file = open("stl_vectors.root");
    let key = file.tree_key("ntuple/Events").unwrap();
    let (orig_bytes, origin) = file.read_object(&key).unwrap();

    for bad_tree in [15u16, 21u16] {
        let mut raw = orig_bytes.clone();
        raw[4..6].copy_from_slice(&bad_tree.to_be_bytes());
        assert_eq!(entries_from_start(&raw), None);
        let err = parse_tree(&raw, origin).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref msg) if msg.contains(&format!("TTree version {bad_tree}"))),
            "{err:?}"
        );
    }
    for bad_branch in [10u16, 14u16] {
        let bad = TreeRewriter::rewrite_tree(
            &orig_bytes,
            origin,
            TreeVersions {
                tree: 18,
                branch: bad_branch,
                branch_element: 10,
                seek_flag: 1,
            },
        );
        let err = parse_tree(&bad, origin).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref msg) if msg.contains(&format!("TBranch version {bad_branch}"))),
            "{err:?}"
        );
    }
    for bad_be in [7u16, 11u16] {
        let bad = TreeRewriter::rewrite_tree(
            &orig_bytes,
            origin,
            TreeVersions {
                tree: 18,
                branch: 12,
                branch_element: bad_be,
                seek_flag: 1,
            },
        );
        let err = parse_tree(&bad, origin).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref msg) if msg.contains(&format!("TBranchElement version {bad_be}"))),
            "{err:?}"
        );
    }
}

// ===========================================================================
// 4. Compressed float leaves: Float16_t and Double32_t (exact ROOT 6.38.04 bits)
// ===========================================================================

// Exact IEEE-754 bit patterns read back by ROOT 6.38.04 from tests/vectors/tree_v05.root.
const F16_PLAIN: &[u32] = &[
    0xc0485000, 0xc0199800, 0xbfd5c000, 0xbf70a000, 0x00000000, 0x3f052000, 0x3fa00000, 0x3ffd7000,
    0x402d7000, 0x405c2800,
];
const F16_RANGE12: &[u32] = &[
    0xc0485000, 0xc019c000, 0xbfd5c000, 0xbf714000, 0x00000000, 0x3f048000, 0x3fa00000, 0x3ffdc000,
    0x402d7000, 0x405c5000,
];
const F16_PI: &[u32] = &[
    0xc0200000, 0xbff9999a, 0xbfb33333, 0xbf59999a, 0xbe99999a, 0x3e800000, 0x3f4ccccd, 0x3faccccd,
    0x3ff33333, 0x401ccccd,
];
const F16_TRUNC10: &[u32] = &[
    0xc06a6000, 0xc033c000, 0xbffa2000, 0xbf8cc000, 0x00000000, 0x3f1bc000, 0x3fbb4000, 0x40144000,
    0x404ae000, 0x4080c000,
];
const F16_TRUNC15: &[u32] = &[
    0xc06a6000, 0xc033b800, 0xbffa1800, 0xbf8cc800, 0x00000000, 0x3f1bc000, 0x3fbb3000, 0x40144000,
    0x404af000, 0x4080c800,
];

const D32_PLAIN: &[u64] = &[
    0xc03f4cccc0000000,
    0xc038000000000000,
    0xc030b33340000000,
    0xc022ccccc0000000,
    0x0000000000000000,
    0x4014ccccc0000000,
    0x4029000000000000,
    0x4033ccccc0000000,
    0x403b1999a0000000,
    0x4041333340000000,
];
const D32_RANGE16: &[u64] = &[
    0xc0090a5000000000,
    0xc003335000000000,
    0xbffab8a000000000,
    0xbfee140000000000,
    0x0000000000000000,
    0x3fe0a40000000000,
    0x3ff4000000000000,
    0x3fffae0000000000,
    0x4005ae0000000000,
    0x400b850000000000,
];
const D32_RANGE32: &[u64] = &[
    0xc03f4cccccab4cd0,
    0xc038000000140000,
    0xc030b333337cb334,
    0xc022cccccc3accd0,
    0x3e59000000000000,
    0x4014cccccc44ccc0,
    0x4028ffffff50fff8,
    0x4033cccccd07cccc,
    0x403b1999999f1998,
    0x40413333331b3330,
];
const D32_TWOPI: &[u64] = &[
    0xc00dfffdcc331c13,
    0xc007666752342cd3,
    0xc000ccca8fb66882,
    0xbff466682b6ef288,
    0xbfdcccba99cda790,
    0x3fd7fff93629d260,
    0x3ff33337d285fd3c,
    0x400033326341eddc,
    0x4006cccf25bfb22c,
    0x400d66659fbea16c,
];
const D32_TRUNC14: &[u64] = &[
    0xc00d4c0000000000,
    0xc00676c000000000,
    0xbfff434000000000,
    0xbff198c000000000,
    0x0000000000000000,
    0x3fe3780000000000,
    0x3ff7668000000000,
    0x4002888000000000,
    0x40095d8000000000,
    0x4010198000000000,
];
const D32_TRUNC15: &[u64] = &[
    0xc00d4bfb20000000,
    0xc00676c8c0000000,
    0xbfff432ca0000000,
    0xbff198c7e0000000,
    0x0000000000000000,
    0x3fe3780340000000,
    0x3ff7666660000000,
    0x40028865a0000000,
    0x40095d9800000000,
    0x4010196520000000,
];
const D32_ARR: &[u64] = &[
    0xc02499c000000000,
    0x402f667000000000,
    0xc020667000000000,
    0x4029334000000000,
    0xc018664000000000,
    0x4023001000000000,
    0xc010004000000000,
    0x401999c000000000,
    0xbffe668000000000,
    0x400a66c000000000,
    0x3fc9a00000000000,
    0x3fc9a00000000000,
    0x4002660000000000,
    0xc00732c000000000,
    0x401199a000000000,
    0xc017ffc000000000,
    0x401a004000000000,
    0xc022331000000000,
    0x4021332000000000,
    0xc028664000000000,
];

const IT_PT: &[u32] = &[
    0x416fd800, 0x418c0a00, 0x4201fb00, 0x41b41400, 0x41c80000, 0x421ff600, 0x41f00a00, 0x4201fb00,
    0x423e0a00,
];
const IT_PF16: &[u32] = &[
    0xbf400000, 0x00000000, 0x3e800000, 0x3fc00000, 0x40100000, 0x40200000, 0x40700000, 0x40900000,
    0x40980000,
];
const IT_ETA: &[u64] = &[
    0xbfffffe000000000,
    0xbff7ffc000000000,
    0xbff4000000000000,
    0xbfe0004000000000,
    0x0000000000000000,
    0x3fcffe0000000000,
    0x3ff0004000000000,
    0x3ff7ffc000000000,
    0x3ffc002000000000,
];
const IT_PHI: &[u64] = &[
    0xbff999999988bf29,
    0xbff333333333205c,
    0xbff19999996b74b2,
    0xbfd999999a1f8b08,
    0xbe0921fb00000000,
    0x3fb9999999567b40,
    0x3fe9999999bb0324,
    0x3ff333333333205c,
    0x3ff4ccccccfacc08,
];
const IT_PAIR: &[u64] = &[
    0xc00999c000000000,
    0x400fffe000000000,
    0xc003330000000000,
    0x400fffe000000000,
    0xc003330000000000,
    0x400c002000000000,
    0xbfe9988000000000,
    0x400fffe000000000,
    0x0000000000000000,
    0x400fffe000000000,
    0x0000000000000000,
    0x400c002000000000,
    0x3ff999c000000000,
    0x400fffe000000000,
    0x4003330000000000,
    0x400fffe000000000,
    0x4003330000000000,
    0x400c002000000000,
];

#[test]
fn compressed_float16_and_double32_match_root638_bit_for_bit() {
    let file = open("tree_v05.root");
    let tree = file.tree_at("Events").unwrap();

    // Scalar Float16_t (split struct + flat TLeafF16)
    for (path, want_bits) in [
        ("ps/f16_plain", F16_PLAIN),
        ("ps/f16_range12", F16_RANGE12),
        ("ps/f16_pi", F16_PI),
        ("ps/f16_trunc10", F16_TRUNC10),
        ("ps/f16_trunc15", F16_TRUNC15),
        ("leaf_f16_plain", F16_PLAIN),
        ("leaf_f16_range", F16_RANGE12),
    ] {
        let b = tree.branch(path).unwrap();
        assert_eq!(Kind::of(b).unwrap(), Kind::F32, "{path}");
        let vals = file.read_range(b, 0, 10).unwrap();
        assert_eq!(vals.counts, None, "{path}");
        let got: Vec<u32> = vals
            .to_f32_vec()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(got, want_bits, "read_range {path}");
        // Multi-basket sub-range
        let sub = file.read_range(b, 2, 8).unwrap().to_f32_vec().unwrap();
        assert_eq!(
            sub.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            want_bits[2..8],
            "sub {path}"
        );
        // Entry-by-entry read_values agrees bit-for-bit
        for (e, &bits) in want_bits.iter().enumerate() {
            let one = file.read_values(b, e as i64).unwrap();
            assert_eq!(one.len(), 1, "{path} e={e}");
            assert_eq!((one[0] as f32).to_bits(), bits, "read_values {path} e={e}");
        }
    }

    // Scalar Double32_t (split struct + flat TLeafD32)
    for (path, want_bits) in [
        ("ps/d32_plain", D32_PLAIN),
        ("ps/d32_range16", D32_RANGE16),
        ("ps/d32_range32", D32_RANGE32),
        ("ps/d32_twopi", D32_TWOPI),
        ("ps/d32_trunc14", D32_TRUNC14),
        ("ps/d32_trunc15", D32_TRUNC15),
        ("leaf_d32_plain", D32_PLAIN),
        ("leaf_d32_range", D32_RANGE16),
    ] {
        let b = tree.branch(path).unwrap();
        assert_eq!(Kind::of(b).unwrap(), Kind::F64, "{path}");
        let vals = file.read_range(b, 0, 10).unwrap();
        assert_eq!(vals.counts, None, "{path}");
        let got: Vec<u64> = vals
            .to_f64_vec()
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect();
        assert_eq!(got, want_bits, "read_range {path}");
        let sub = file.read_range(b, 3, 9).unwrap().to_f64_vec().unwrap();
        assert_eq!(
            sub.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
            want_bits[3..9],
            "sub {path}"
        );
        for (e, &bits) in want_bits.iter().enumerate() {
            let one = file.read_values(b, e as i64).unwrap();
            assert_eq!(one.len(), 1, "{path} e={e}");
            assert_eq!(one[0].to_bits(), bits, "read_values {path} e={e}");
        }
    }

    // Fixed array Double32_t[2] inside split struct
    let b_arr = tree.branch("ps/d32_arr[2]").unwrap();
    assert_eq!(Kind::of(b_arr).unwrap(), Kind::F64);
    let arr_vals = file.read_range(b_arr, 0, 10).unwrap();
    assert_eq!(arr_vals.counts, Some(vec![2; 10]));
    let got_arr: Vec<u64> = arr_vals
        .to_f64_vec()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect();
    assert_eq!(got_arr, D32_ARR);
    for e in 0..10 {
        let one: Vec<u64> = file
            .read_values(b_arr, e as i64)
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect();
        assert_eq!(one, D32_ARR[e * 2..e * 2 + 2], "d32_arr e={e}");
    }

    // Split collection (element_type == 41) with Float16_t & Double32_t members and fixed array member
    let item_counts: Vec<usize> = (0..10).map(|e| e % 3).collect();
    for (path, want_bits) in [
        ("items/items.pt", IT_PT),
        ("items/items.plain_f16", IT_PF16),
    ] {
        let b = tree.branch(path).unwrap();
        assert_eq!(Kind::of(b).unwrap(), Kind::F32, "{path}");
        let vals = file.read_range(b, 0, 10).unwrap();
        assert_eq!(
            vals.counts.as_deref(),
            Some(item_counts.as_slice()),
            "{path}"
        );
        let got: Vec<u32> = vals
            .to_f32_vec()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(got, want_bits, "{path}");
    }
    for (path, want_bits) in [("items/items.eta", IT_ETA), ("items/items.phi", IT_PHI)] {
        let b = tree.branch(path).unwrap();
        assert_eq!(Kind::of(b).unwrap(), Kind::F64, "{path}");
        let vals = file.read_range(b, 0, 10).unwrap();
        assert_eq!(
            vals.counts.as_deref(),
            Some(item_counts.as_slice()),
            "{path}"
        );
        let got: Vec<u64> = vals
            .to_f64_vec()
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect();
        assert_eq!(got, want_bits, "{path}");
    }
    let b_pair = tree.branch("items/items.pair_d32[2]").unwrap();
    assert_eq!(Kind::of(b_pair).unwrap(), Kind::F64);
    let pair_vals = file.read_range(b_pair, 0, 10).unwrap();
    let pair_counts: Vec<usize> = item_counts.iter().map(|c| c * 2).collect();
    assert_eq!(pair_vals.counts.as_deref(), Some(pair_counts.as_slice()));
    let got_pair: Vec<u64> = pair_vals
        .to_f64_vec()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect();
    assert_eq!(got_pair, IT_PAIR);

    // Split parent branch `ps` must remain Unreadable (not falsely Shape::Object)
    let inv = inventory(&tree);
    assert!(matches!(
        inv.iter().find(|b| b.path == "ps").unwrap().shape,
        Shape::Unreadable { .. }
    ));
}

// ===========================================================================
// 5. Typed Values helpers (all 11 kinds, jagged iterators, mismatches)
// ===========================================================================

#[test]
fn typed_values_helpers_cover_all_kinds_flat_and_jagged() {
    let file = open("codecs-zlib.root");
    let tree = file.tree_at("Events").unwrap();

    // All 11 flat scalar kinds
    let b1 = file.read_range(tree.branch("b1").unwrap(), 0, 7).unwrap();
    let i1 = file.read_range(tree.branch("i1").unwrap(), 0, 7).unwrap();
    let u1 = file.read_range(tree.branch("u1").unwrap(), 0, 7).unwrap();
    let i2 = file.read_range(tree.branch("i2").unwrap(), 0, 7).unwrap();
    let u2 = file.read_range(tree.branch("u2").unwrap(), 0, 7).unwrap();
    let i4 = file.read_range(tree.branch("i4").unwrap(), 0, 7).unwrap();
    let u4 = file.read_range(tree.branch("u4").unwrap(), 0, 7).unwrap();
    let i8 = file.read_range(tree.branch("i8").unwrap(), 0, 7).unwrap();
    let u8 = file.read_range(tree.branch("u8").unwrap(), 0, 7).unwrap();
    let f4 = file.read_range(tree.branch("f4").unwrap(), 0, 7).unwrap();
    let f8 = file.read_range(tree.branch("f8").unwrap(), 0, 7).unwrap();

    assert_eq!((b1.len(), b1.is_empty(), b1.entries()), (7, false, 7));
    assert_eq!(b1.offsets(), None);
    assert_eq!(
        b1.to_bool_vec().unwrap(),
        (0..7).map(|i| i % 2 == 1).collect::<Vec<_>>()
    );
    assert_eq!(
        i1.to_i8_vec().unwrap(),
        (0..7).map(|i| i as i8 - 3).collect::<Vec<_>>()
    );
    assert_eq!(
        u1.to_u8_vec().unwrap(),
        (0..7)
            .map(|i| (i as u8).wrapping_add(250))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        i2.to_i16_vec().unwrap(),
        (0..7).map(|i| i as i16 * -1000).collect::<Vec<_>>()
    );
    assert_eq!(
        u2.to_u16_vec().unwrap(),
        (0..7).map(|i| i as u16 * 9000).collect::<Vec<_>>()
    );
    assert_eq!(
        i4.to_i32_vec().unwrap(),
        (0..7i32).map(|i| (i - 3) * 100000).collect::<Vec<_>>()
    );
    assert_eq!(
        u4.to_u32_vec().unwrap(),
        (0..7).map(|i| i as u32 + 4_294_967_289).collect::<Vec<_>>()
    );
    assert_eq!(
        i8.to_i64_vec().unwrap(),
        (0..7).map(|i| i as i64 - (1 << 62)).collect::<Vec<_>>()
    );
    assert_eq!(
        u8.to_u64_vec().unwrap(),
        (0..7).map(|i| i as u64 + (1 << 63)).collect::<Vec<_>>()
    );
    assert_eq!(
        f4.to_f32_vec().unwrap(),
        (0..7).map(|i| i as f32 * 0.5).collect::<Vec<_>>()
    );
    assert_eq!(
        f8.to_f64_vec().unwrap(),
        (0..7).map(|i| i as f64 * -1.25).collect::<Vec<_>>()
    );

    // to_f64_lossy across kinds
    assert_eq!(b1.to_f64_lossy(), vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
    assert_eq!(
        i1.to_f64_lossy(),
        vec![-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    );
    assert_eq!(f4.to_f64_lossy(), vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]);

    // Kind mismatch names both expected and actual
    let err = f4.to_f64_vec().unwrap_err();
    assert!(
        matches!(err, Error::Unsupported(ref m) if m.contains("double") && m.contains("float")),
        "{err:?}"
    );
    let err2 = i4.to_u32_vec().unwrap_err();
    assert!(
        matches!(err2, Error::Unsupported(ref m) if m.contains("uint32") && m.contains("int32")),
        "{err2:?}"
    );

    // Flat iterators
    let flat_ranges: Vec<_> = f4.entry_ranges().collect();
    assert_eq!(flat_ranges, vec![0..1, 1..2, 2..3, 3..4, 4..5, 5..6, 6..7]);
    assert_eq!(f4.entry_ranges().len(), 7);
    assert_eq!(f4.jagged_bytes().len(), 7);
    assert!(f4.jagged_bytes().all(|s| s.len() == 4));
    let f4_vec = f4.to_f32_vec().unwrap();
    let flat_slices: Vec<&[f32]> = f4.iter_entries(&f4_vec).collect();
    assert_eq!(flat_slices.len(), 7);
    assert_eq!(flat_slices[3], &[1.5f32]);

    // Jagged branches (counts = [2, 0, 1, 3, 0, 1, 0])
    let pt = file.read_range(tree.branch("pt").unwrap(), 0, 7).unwrap();
    let id = file.read_range(tree.branch("id").unwrap(), 0, 7).unwrap();
    let ok = file.read_range(tree.branch("ok").unwrap(), 0, 7).unwrap();

    assert_eq!((pt.len(), pt.is_empty(), pt.entries()), (7, false, 7));
    assert_eq!(pt.offsets(), Some(vec![0, 2, 2, 3, 6, 6, 7, 7]));
    assert_eq!(
        pt.entry_ranges().collect::<Vec<_>>(),
        vec![0..2, 2..2, 2..3, 3..6, 6..6, 6..7, 7..7]
    );
    assert_eq!(
        pt.jagged_bytes().map(|s| s.len()).collect::<Vec<_>>(),
        vec![8, 0, 4, 12, 0, 4, 0]
    );

    let pt_flat = pt.to_f32_vec().unwrap();
    let pt_slices: Vec<&[f32]> = pt.iter_entries(&pt_flat).collect();
    assert_eq!(
        pt_slices,
        vec![
            &[0.0, 1.5][..],
            &[],
            &[3.0],
            &[4.5, 6.0, 7.5],
            &[],
            &[9.0],
            &[]
        ]
    );
    assert_eq!(
        pt.jagged_f32().unwrap(),
        vec![
            vec![0.0, 1.5],
            vec![],
            vec![3.0],
            vec![4.5, 6.0, 7.5],
            vec![],
            vec![9.0],
            vec![]
        ]
    );
    assert_eq!(
        id.jagged_i32().unwrap(),
        vec![
            vec![-2, -1],
            vec![],
            vec![0],
            vec![1, 2, 3],
            vec![],
            vec![4],
            vec![]
        ]
    );
    assert_eq!(
        ok.jagged_bool().unwrap(),
        vec![
            vec![true, false],
            vec![],
            vec![false],
            vec![true, false, false],
            vec![],
            vec![true],
            vec![]
        ]
    );

    // Also exercise jagged_f64, jagged_u32, jagged_i64, jagged_u64 + empty Values
    assert_eq!(f8.jagged_f64().unwrap().len(), 7);
    assert_eq!(u4.jagged_u32().unwrap()[0], vec![4_294_967_289]);
    assert_eq!(i8.jagged_i64().unwrap()[0], vec![-(1i64 << 62)]);
    assert_eq!(u8.jagged_u64().unwrap()[0], vec![1u64 << 63]);

    let empty = Values {
        kind: Kind::F64,
        bytes: Vec::new(),
        counts: Some(vec![0, 0]),
    };
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.entries(), 2);
    assert_eq!(empty.offsets(), Some(vec![0, 0, 0]));
    assert_eq!(
        empty.jagged_f64().unwrap(),
        vec![Vec::<f64>::new(), Vec::<f64>::new()]
    );

    // Inconsistent manual Values fails cleanly rather than panicking
    let bad = Values {
        kind: Kind::I32,
        bytes: vec![0; 4],
        counts: Some(vec![2]),
    };
    assert!(bad.jagged_i32().is_err());
}

// ===========================================================================
// 6. F3: DirHandle (cached key lists, name;cycle lookup, typed getters) & zero-copy read_baskets
// ===========================================================================

#[test]
fn dir_handle_cached_navigation_name_cycle_and_typed_getters() {
    // 1. Nested multi-cycle directory in objects.root (`deep/a/b` has h2;2, h2;1, p;2, p;1, g;2, g;1, e;1).
    let file = open("objects.root");
    let root = file.root_dir();
    assert_eq!(root.path(), "");
    assert_eq!(root.keys().len(), file.keys().len());

    // Navigate via chained .dir(), relative path .dir("deep/a/b"), and file.dir_at().
    let d_chained = root
        .dir("deep")
        .unwrap()
        .dir("a")
        .unwrap()
        .dir("b")
        .unwrap();
    let d_rel = root.dir("deep/a/b").unwrap();
    let d_at = file.dir_at("deep/a/b").unwrap();
    let d_slashes = file.dir_at("/deep//a///b/").unwrap();
    assert_eq!(d_chained.path(), "deep/a/b");
    assert_eq!(d_rel.path(), "deep/a/b");
    assert_eq!(d_at.path(), "deep/a/b");
    assert_eq!(d_slashes.path(), "deep/a/b");

    // Repeated lookups hit DirCache with zero extra I/O requests.
    let req_before = file.stats().requests;
    for _ in 0..500 {
        let h = file.dir_at("deep/a/b").unwrap();
        let k1 = h.key("h2;1").unwrap();
        let k2 = h.key("h2;2").unwrap();
        let k_latest = h.key("h2").unwrap();
        assert_eq!(k1.cycle, 1);
        assert_eq!(k2.cycle, 2);
        assert_eq!(k_latest.seek_key, k2.seek_key);
        let _cloned = h.clone();
    }
    assert_eq!(
        file.stats().requests,
        req_before,
        "DirHandle & dir_at must hit DirCache with 0 extra reads"
    );

    // keys() has all cycles; latest() has only the highest cycle of each name in first-appearance order.
    assert_eq!(d_at.keys().len(), 7);
    let latest_pairs: Vec<(&str, u16)> =
        d_at.latest().map(|k| (k.name.as_str(), k.cycle)).collect();
    let expected_latest: Vec<(&str, u16)> = hep_root::file::latest_cycles(d_at.keys())
        .into_iter()
        .map(|k| (k.name.as_str(), k.cycle))
        .collect();
    assert_eq!(latest_pairs, expected_latest);
    assert_eq!(latest_pairs.len(), 4);

    // Explicit cycles via DirHandle typed getters AND RootFile::key_at / histogram2d_at.
    assert_eq!(d_at.histogram2d("h2;1").unwrap().entries, 1.0);
    assert_eq!(d_at.histogram2d("h2;2").unwrap().entries, 2.0);
    assert_eq!(d_at.histogram2d("h2").unwrap().entries, 2.0);
    assert_eq!(file.key_at("deep/a/b/h2;1").unwrap().cycle, 1);
    assert_eq!(file.key_at("deep/a/b/h2;2").unwrap().cycle, 2);
    assert_eq!(file.key_at("deep/a/b/h2").unwrap().cycle, 2);
    assert_eq!(file.histogram2d_at("deep/a/b/h2;1").unwrap().entries, 1.0);
    assert_eq!(file.histogram2d_at("deep/a/b/h2;2").unwrap().entries, 2.0);

    assert!(
        matches!(d_at.any_histogram("h2;1").unwrap(), hep_root::AnyHistogram::Two(h) if h.entries == 1.0)
    );
    assert_eq!(d_at.profile("p;1").unwrap().values(), [1.0, 0.0]);
    assert_eq!(d_at.profile("p").unwrap().values(), [2.0, 0.0]);
    assert_eq!(d_at.graph("g;1").unwrap().x, [1.0]);
    assert_eq!(d_at.graph("g").unwrap().x, [1.0, 7.0]);
    assert_eq!(d_at.efficiency("e").unwrap().dimension(), 1);

    // 3D histogram getter via DirHandle.
    let h3_dir = file.dir_at("h3").unwrap();
    assert_eq!(h3_dir.histogram3d("d").unwrap().class_name, "TH3D");

    // Reject invalid / zero / non-numeric / overflowing / missing cycles cleanly.
    for bad in [
        "h2;0", "h2;abc", "h2;", "h2;-1", "h2;+1", "h2;65536", "h2; 1", "h2;99",
    ] {
        assert!(
            matches!(d_at.key(bad), Err(Error::KeyNotFound(_))),
            "DirHandle::key({bad:?}) should fail"
        );
        let full = format!("deep/a/b/{bad}");
        assert!(
            matches!(file.key_at(&full), Err(Error::KeyNotFound(_))),
            "key_at({full:?}) should fail"
        );
    }
    assert!(matches!(
        file.key_at("deep;0/a/b/h2"),
        Err(Error::KeyNotFound(_))
    ));
    assert!(matches!(
        file.key_at("deep;bad/a/b/h2"),
        Err(Error::KeyNotFound(_))
    ));
    assert!(matches!(d_at.dir("h2"), Err(Error::KeyNotFound(_))));
    assert!(matches!(d_at.dir(""), Err(Error::KeyNotFound(_))));
    assert_eq!(file.dir_at("").unwrap().path(), "");
    assert_eq!(file.dir_at("/").unwrap().path(), "");

    // 2. Multi-cycle 1D histogram in histograms.root (`binA/bkg;1` vs `binA/bkg;2` vs `binA/bkg`)
    // plus top-level multi-cycle histogram via FileUpdater!
    let hf = open("histograms.root");
    let bin_a = hf.dir_at("binA").unwrap();
    let h_c1 = bin_a.histogram("bkg;1").unwrap();
    let h_c2 = bin_a.histogram("bkg;2").unwrap();
    let h_latest = bin_a.histogram("bkg").unwrap();
    assert_eq!(h_c1.values(), [7.0]);
    assert_eq!(h_c2.values(), [8.0]);
    assert_eq!(h_latest.values(), [8.0]);
    assert_eq!(hf.histogram_at("binA/bkg;1").unwrap().values(), [7.0]);
    assert_eq!(hf.histogram_at("binA/bkg;2").unwrap().values(), [8.0]);
    assert_eq!(hf.key_at("binA/bkg;1").unwrap().cycle, 1);

    // Top-level multi-cycle keys (`h;1` vs `h;2` vs `h`) in RootFile::root_dir() and RootFile::key().
    {
        use hep_root::source::MemorySource;
        use hep_root::write::{Axis, FileUpdater, FileWriter, Histogram, HistogramClass, Options};
        let mut fw = FileWriter::new(
            std::io::Cursor::new(Vec::new()),
            "cycles.root",
            &Options::default(),
        )
        .unwrap();
        fw.add_histogram(
            "",
            &Histogram::new(
                HistogramClass::TH1D,
                "top",
                "v1",
                Axis::Fixed {
                    bins: 1,
                    min: 0.0,
                    max: 1.0,
                },
            )
            .with_values(&[1.0]),
        )
        .unwrap();
        let bytes1 = fw.finish().unwrap().into_inner();
        let mut up = FileUpdater::new(std::io::Cursor::new(bytes1), &Options::default()).unwrap();
        up.add_histogram(
            "",
            &Histogram::new(
                HistogramClass::TH1D,
                "top",
                "v2",
                Axis::Fixed {
                    bins: 1,
                    min: 0.0,
                    max: 1.0,
                },
            )
            .with_values(&[2.0]),
        )
        .unwrap();
        let bytes2 = up.finish().unwrap().into_inner();
        let cf = RootFile::open(MemorySource(bytes2)).unwrap();
        let croot = cf.root_dir();
        assert_eq!(croot.keys().len(), 2);
        assert_eq!(croot.latest().count(), 1);
        assert_eq!(croot.key("top;1").unwrap().cycle, 1);
        assert_eq!(croot.key("top;2").unwrap().cycle, 2);
        assert_eq!(croot.key("top").unwrap().cycle, 2);
        assert_eq!(croot.histogram("top;1").unwrap().values(), [1.0]);
        assert_eq!(croot.histogram("top;2").unwrap().values(), [2.0]);
        assert_eq!(croot.histogram("top").unwrap().values(), [2.0]);
        assert_eq!(cf.key("top;1").unwrap().cycle, 1);
        assert_eq!(cf.histogram_at("top;1").unwrap().values(), [1.0]);
        assert!(matches!(cf.key("top;0"), Err(Error::KeyNotFound(_))));
        assert!(matches!(cf.key("top;xyz"), Err(Error::KeyNotFound(_))));
    }

    // 3. Tree getter via DirHandle (root + nested).
    let tf = open("uproot_flat.root");
    assert_eq!(
        tf.root_dir().tree("analysis").unwrap().entries,
        tf.tree("analysis").unwrap().entries
    );
    assert_eq!(
        tf.dir_at("deep/a/b").unwrap().tree("t").unwrap().entries,
        tf.tree_at("deep/a/b/t").unwrap().entries
    );

    // 4. RNTuple getter via DirHandle.
    let rnf = open("rntuple_types.root");
    assert_eq!(
        rnf.root_dir().rntuple("types").unwrap().entries,
        rnf.rntuple_at("types").unwrap().entries
    );

    // 5. Parameter getter via DirHandle.
    let af = open("analysis_objects.root");
    assert_eq!(
        af.dir_at("params")
            .unwrap()
            .parameter("p_bool_true")
            .unwrap()
            .value
            .as_bool(),
        Some(true)
    );

    // 6. Workspace & FitResult getters via DirHandle.
    let rff = open("roofit-6.38.root");
    let rf_root = rff.root_dir();
    assert_eq!(
        rf_root.workspace("w").unwrap(),
        rff.workspace_at("w").unwrap()
    );
    assert_eq!(
        rf_root.fit_result("fit").unwrap(),
        rff.fit_result_at("fit").unwrap()
    );

    // 7. Zero-copy read_baskets reads multi-basket branches identically to read_basket.
    let bfile = open("tree_v05.root");
    let btree = bfile.tree_at("Events").unwrap();
    let b_vvf = btree.branch("vvf").unwrap();
    let wanted: Vec<_> = (0..b_vvf.write_basket as usize)
        .map(|i| (b_vvf, i))
        .collect();
    assert!(wanted.len() >= 2);
    let batch = bfile.read_baskets(&wanted).unwrap();
    assert_eq!(batch.len(), wanted.len());
    for (i, basket) in batch.iter().enumerate() {
        let single = bfile.read_basket(b_vvf, i).unwrap();
        assert_eq!(basket.index, single.index);
        assert_eq!(basket.first_entry, single.first_entry);
        assert_eq!(basket.nev_buf, single.nev_buf);
        assert_eq!(basket.data, single.data);
    }
}
