use hep_root::{LocalFile, RootFile};
use hep_root::strings::{is_string, value};

#[test]
fn scalar_std_strings_and_tstrings_from_a_real_root_file() {
    let file = RootFile::open(LocalFile::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/scalar_strings.root")).unwrap()).unwrap();
    let tree = file.tree_at("MetaData").unwrap();
    let std = tree.branch("text").unwrap();
    let tstring = tree.branch("title").unwrap();
    let expected = ["".to_string(), "metadata".into(), "μ-metadata".into(), "x".repeat(300), "a\0b".into()];
    for (entry, text) in expected.iter().enumerate() {
        assert_eq!(file.read_string(std, entry as i64).unwrap(), *text);
        assert_eq!(file.read_string(tstring, entry as i64).unwrap(), text.as_str());
    }
    assert!(file.read_string(std, 5).is_err());
    let vector = tree.branch("tags").unwrap();
    assert!(!is_string(vector));
    assert!(file.read_string(vector, 0).unwrap_err().to_string().contains("scalar"));
    assert!(file.read_values(std, 0).is_err(), "numeric columns never pretend that string values are numbers");
}

#[test]
fn scalar_string_decoder_checks_lengths_utf8_and_exact_boundaries() {
    let file = RootFile::open(LocalFile::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/scalar_strings.root")).unwrap()).unwrap();
    let tree = file.tree_at("MetaData").unwrap();
    let branch = tree.branch("text").unwrap();
    for bytes in [&[][..], &[255], &[255, 0, 0, 0, 3, b'a'], &[255, 255, 255, 255, 255], &[2, b'a'], &[1, 255], &[1, b'a', b'b']] {
        assert!(value(branch, bytes).is_err(), "accepted malformed string {bytes:?}");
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
        assert!(!is_string(&member), "a split collection member is not one scalar");
        member.element_type = 0;
        member.leaves[0].len = 2;
        assert!(!is_string(&member), "an array of strings is not one scalar");
    }
}

#[test]
fn previously_committed_string_branch_reads_without_numeric_api_changes() {
    let file = RootFile::open(LocalFile::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/stl_vectors.root")).unwrap()).unwrap();
    let tree = file.tree_at("ntuple/Events").unwrap();
    let label = tree.branch("label").unwrap();
    for entry in 0..6 { assert_eq!(file.read_string(label, entry).unwrap(), if entry % 2 == 0 { "even" } else { "odd" }); }
    assert!(file.read_string(tree.branch("run").unwrap(), 0).is_err());
}
