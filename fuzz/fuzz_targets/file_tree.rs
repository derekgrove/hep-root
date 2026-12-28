//! Arbitrary bytes as a ROOT file: open, streamer infos, tree listing, trees, branches, bulk reads and objects.
#![no_main]

use hep_root::file::is_tree;
use hep_root::histogram::histogram_dimension;
use hep_root::source::MemorySource;
use hep_root::RootFile;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(file) = RootFile::open(MemorySource(data.to_vec())) else {
        return;
    };
    let _ = file.streamer_infos();
    let _ = file.trees_listing();
    for key in file.keys().iter().take(16) {
        let _ = file.read_object(key);
        let _ = file.read_streamed(key);
        if is_tree(&key.class_name) {
            if let Ok(tree) = file.tree(&key.name) {
                let _ = file.tree_entries(&key.name);
                for (_, branch) in tree.walk().into_iter().take(16) {
                    let end = branch.entries.clamp(0, 64);
                    let _ = file.read_range(branch, 0, end);
                    let _ = file.read_nested_range(branch, 0, end);
                    let _ = file.read_strings(branch, 0, end);
                    let _ = file.read_string_vectors(branch, 0, end);
                    let _ = file.read_object_range(branch, 0, end.min(8));
                    if end > 0 {
                        let _ = file.read_entry(branch, 0);
                        let _ = file.read_values(branch, 0);
                        let _ = file.read_string(branch, 0);
                    }
                    if branch.write_basket > 0 {
                        let _ = file.read_basket(branch, 0);
                    }
                }
            }
        } else if histogram_dimension(&key.class_name).is_some() {
            let _ = file.any_histogram(key);
        }
    }
});
