use hep_root::columns::{inventory, Kind, Shape};
use hep_root::{LocalFile, RootFile};
#[test]
fn reads_empty_single_and_multiple_vector_entries_without_a_detector() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/vectors/stl_vectors.root"
    );
    let file = RootFile::open(LocalFile::open(path).unwrap()).unwrap();
    let tree = file.tree_at("ntuple/Events").unwrap();
    let branch = tree.branch("jet_pt").unwrap();
    assert_eq!(file.read_values(branch, 0).unwrap(), Vec::<f64>::new());
    assert_eq!(file.read_values(branch, 1).unwrap(), [30.5]);
    assert_eq!(file.read_values(branch, 2).unwrap(), [30.5, 31.5]);
    assert_eq!(
        inventory(&tree)
            .iter()
            .find(|b| b.path == "jet_pt")
            .unwrap()
            .shape,
        Shape::Vector(Kind::F32)
    );
    assert_eq!(file.read_u64(tree.branch("evt").unwrap(), 1).unwrap(), 1001);
}
