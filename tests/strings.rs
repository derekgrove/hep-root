use hep_root::streamer_info::{stl, types, ElementKind, StreamerElement, StreamerInfo};
use hep_root::strings::{
    is_string, is_string_vector_with_infos, is_string_with_infos, split_stl_string_value, value,
};
use hep_root::{LocalFile, RootFile};

#[test]
fn scalar_std_strings_and_tstrings_from_a_real_root_file() {
    let file = RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/scalar_strings.root"
        ))
        .unwrap(),
    )
    .unwrap();
    let tree = file.tree_at("MetaData").unwrap();
    let std = tree.branch("text").unwrap();
    let tstring = tree.branch("title").unwrap();
    let expected = [
        "".to_string(),
        "metadata".into(),
        "μ-metadata".into(),
        "x".repeat(300),
        "a\0b".into(),
    ];
    for (entry, text) in expected.iter().enumerate() {
        assert_eq!(file.read_string(std, entry as i64).unwrap(), *text);
        assert_eq!(
            file.read_string(tstring, entry as i64).unwrap(),
            text.as_str()
        );
    }
    assert!(file.read_string(std, 5).is_err());
    let vector = tree.branch("tags").unwrap();
    assert!(!is_string(vector));
    assert!(file
        .read_string(vector, 0)
        .unwrap_err()
        .to_string()
        .contains("scalar"));
    assert!(
        file.read_values(std, 0).is_err(),
        "numeric columns never pretend that string values are numbers"
    );
}

#[test]
fn scalar_string_decoder_checks_lengths_utf8_and_exact_boundaries() {
    let file = RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/scalar_strings.root"
        ))
        .unwrap(),
    )
    .unwrap();
    let tree = file.tree_at("MetaData").unwrap();
    let branch = tree.branch("text").unwrap();
    for bytes in [
        &[][..],
        &[255],
        &[255, 0, 0, 0, 3, b'a'],
        &[255, 255, 255, 255, 255],
        &[2, b'a'],
        &[1, 255],
        &[1, b'a', b'b'],
    ] {
        assert!(
            value(branch, bytes).is_err(),
            "accepted malformed string {bytes:?}"
        );
    }
    assert_eq!(value(branch, &[3, b'a', 0, b'b']).unwrap(), "a\0b");
    for code in [65, 365] {
        let mut member = branch.clone();
        member.class_name = "SomeMetadata".into();
        member.element_type = 0;
        member.streamer_type = code;
        member.leaves[0].element_type = code;
        assert_eq!(value(&member, &[1, b'x']).unwrap(), "x");
        member.element_type = 41;
        assert!(
            !is_string(&member),
            "a split collection member is not one scalar"
        );
        member.element_type = 0;
        member.leaves[0].len = 2;
        assert!(!is_string(&member), "an array of strings is not one scalar");
    }
}

#[test]
fn previously_committed_string_branch_reads_without_numeric_api_changes() {
    let file = RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/stl_vectors.root"
        ))
        .unwrap(),
    )
    .unwrap();
    let tree = file.tree_at("ntuple/Events").unwrap();
    let label = tree.branch("label").unwrap();
    for entry in 0..6 {
        assert_eq!(
            file.read_string(label, entry).unwrap(),
            if entry % 2 == 0 { "even" } else { "odd" }
        );
    }
    assert!(file.read_string(tree.branch("run").unwrap(), 0).is_err());
}

#[test]
fn split_stl_string_requires_streamer_info_and_decodes_root638_versioned_bytes() {
    let file = RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/scalar_strings.root"
        ))
        .unwrap(),
    )
    .unwrap();
    let tree = file.tree_at("MetaData").unwrap();
    let base = tree.branch("text").unwrap();

    // A split STL member branch (`fType == 0`, `fStreamerType == 300`, `TLeafElement` code 300)
    // is ambiguous without StreamerInfo: `is_string` MUST return false so vectors/maps/sets are never misclassified.
    let make_split_stl = |name: &str| {
        let mut b = base.clone();
        b.name = name.into();
        b.class_name = "MyStruct".into();
        b.class_version = 1;
        b.element_type = 0;
        b.streamer_type = types::STL;
        b.leaves[0].name = name.into();
        b.leaves[0].element_type = types::STL;
        b
    };
    let b_str = make_split_stl("std_str");
    let b_vec_f = make_split_stl("vec_f");
    let b_vec_s = make_split_stl("vec_s");
    let b_map = make_split_stl("m");

    assert!(
        !is_string(&b_str),
        "code 300 alone must not classify as scalar string"
    );
    assert!(!is_string(&b_vec_f));
    assert!(!is_string(&b_map));

    let mk_el = |kind, name: &str, tname: &str, stl_info| StreamerElement {
        kind,
        name: name.into(),
        title: String::new(),
        type_code: types::STL,
        type_name: tname.into(),
        size: 0,
        array_length: 0,
        array_dim: 0,
        max_index: [0; 5],
        counter: None,
        base_version: None,
        stl: Some(stl_info),
    };
    let infos = vec![StreamerInfo {
        class: "MyStruct".into(),
        version: 1,
        checksum: 0,
        elements: vec![
            mk_el(
                ElementKind::StlString,
                "std_str",
                "string",
                (types::STL_STRING, types::STL_STRING),
            ),
            mk_el(
                ElementKind::Stl,
                "vec_f",
                "vector<float>",
                (stl::VECTOR, types::FLOAT),
            ),
            mk_el(
                ElementKind::Stl,
                "vec_s",
                "vector<string>",
                (stl::VECTOR, types::STL_STRING),
            ),
            mk_el(
                ElementKind::Stl,
                "m",
                "map<int,int>",
                (stl::MAP, types::INT),
            ),
        ],
    }];

    assert!(is_string_with_infos(&b_str, &infos));
    assert!(!is_string_with_infos(&b_vec_f, &infos));
    assert!(!is_string_with_infos(&b_vec_s, &infos));
    assert!(!is_string_with_infos(&b_map, &infos));
    assert!(is_string_vector_with_infos(&b_vec_s, &infos));
    assert!(!is_string_vector_with_infos(&b_str, &infos));
    assert!(!is_string_vector_with_infos(&b_vec_f, &infos));

    // Exact wire bytes captured from ROOT 6.38.04 split `std::string` basket:
    // empty: 40000003 000a 00
    assert_eq!(
        split_stl_string_value(&b_str, &[0x40, 0x00, 0x00, 0x03, 0x00, 0x0a, 0x00]).unwrap(),
        ""
    );
    // "hello": 40000008 000a 05 "hello"
    assert_eq!(
        split_stl_string_value(
            &b_str,
            &[0x40, 0x00, 0x00, 0x08, 0x00, 0x0a, 0x05, b'h', b'e', b'l', b'l', b'o']
        )
        .unwrap(),
        "hello"
    );
    // 300 'z's: 40000133 000a ff 0000012c 'z'*300
    let mut long = vec![
        0x40, 0x00, 0x01, 0x33, 0x00, 0x0a, 0xff, 0x00, 0x00, 0x01, 0x2c,
    ];
    long.extend(std::iter::repeat_n(b'z', 300));
    assert_eq!(
        split_stl_string_value(&b_str, &long).unwrap(),
        "z".repeat(300)
    );

    // Malformed split std::string payloads must fail cleanly
    for bad in [
        &[][..],
        &[0x00, 0x00, 0x00, 0x03, 0x00, 0x0a, 0x00], // missing BYTE_COUNT_MASK
        &[0x40, 0x00, 0x00, 0x04, 0x00, 0x0a, 0x00], // byte count mismatch
        &[0x40, 0x00, 0x00, 0x03, 0x40, 0x0a, 0x00], // member-wise bit set
        &[0x40, 0x00, 0x00, 0x04, 0x00, 0x0a, 0x00, 0x00], // trailing byte
        &[0x40, 0x00, 0x00, 0x04, 0x00, 0x0a, 0x01, 0xff], // invalid UTF-8
    ] {
        assert!(
            split_stl_string_value(&b_str, bad).is_err(),
            "accepted bad split string {bad:?}"
        );
    }
}
