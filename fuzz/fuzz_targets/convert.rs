//! Arbitrary bytes opened as a `RootFile<MemorySource>` and converted via `tree_to_rntuple` into an in-memory
//! Format 1.0 `ROOT::RNTuple`.
//!
//! Input layout (capped at 256 KiB):
//! - byte 0 (`flags`):
//!   - bit 0: `UnsupportedBranchPolicy::Skip` vs `Error`
//!   - bit 1: `JaggedContainer::RVec` vs `StdVector`
//!   - bits 2..=3: output compression (`None`, `Zlib(1)`, `Lz4(1)`, `Zstd(1)`)
//!   - bit 4: page XXH3-64 checksums (`true` / `false`)
//!   - bit 5: `cluster_entries` (`0` single-cluster vs `8` multi-cluster)
//!   - bit 6: `batch_entries` (`4` vs `32`)
//! - remaining bytes: raw ROOT file bytes.
//!
//! Any conversion that succeeds MUST reopen cleanly with `RootFile::open` and read fields back cleanly.
#![no_main]
#![forbid(unsafe_code)]

use std::io::Cursor;

use hep_root::convert::{
    infer_rntuple_schema, tree_to_rntuple, ConvertOptions, JaggedContainer, UnsupportedBranchPolicy,
};
use hep_root::file::is_tree;
use hep_root::source::MemorySource;
use hep_root::write::{Compression, FileWriter, Options};
use hep_root::RootFile;
use libfuzzer_sys::fuzz_target;

const MAX_INPUT_BYTES: usize = 256 * 1024;

fn run_convert(file: &RootFile<MemorySource>, tree_path: &str, opts: &ConvertOptions) {
    let mut fw = match FileWriter::new(
        Cursor::new(Vec::new()),
        "fuzz_conv.root",
        &opts.write_options,
    ) {
        Ok(fw) => fw,
        Err(_) => return,
    };
    let Ok(report) = tree_to_rntuple(file, tree_path, &mut fw, "", Some("fuzz_nt"), opts) else {
        return;
    };
    let Ok(cursor) = fw.finish() else { return };
    let out_bytes = cursor.into_inner();
    let dst = RootFile::open(MemorySource(out_bytes))
        .expect("converted RNTuple file must reopen cleanly");
    dst.set_decompression_threads(1);
    let nt = dst
        .rntuple_at("fuzz_nt")
        .expect("converted ROOT::RNTuple must open cleanly");
    assert_eq!(nt.entries, report.entries);
    assert_eq!(nt.clusters.len(), report.clusters);

    let last = nt.entries.min(64);
    for field in nt.top_fields() {
        let mut repetitions = 1u64;
        let mut stack = vec![field.id];
        while let Some(id) = stack.pop() {
            repetitions = repetitions.saturating_mul(nt.fields[id].repetitions.max(1));
            stack.extend(&nt.fields[id].children);
        }
        if repetitions > 4096 {
            continue;
        }
        let values = dst
            .read_field(&nt, &field.name, 0, last)
            .expect("converted RNTuple field must read back cleanly");
        assert_eq!(values.len() as u64, last);
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_BYTES {
        return;
    }
    let [flags, rest @ ..] = data else { return };
    let Ok(file) = RootFile::open(MemorySource(rest.to_vec())) else {
        return;
    };
    file.set_decompression_threads(1);

    let compression = match (flags >> 2) & 3 {
        0 => Compression::None,
        1 => Compression::Zlib(1),
        2 => Compression::Lz4(1),
        _ => Compression::Zstd(1),
    };
    let mut wopts = Options::default();
    wopts.compression = compression;
    wopts.time = Some(1_795_700_525);
    wopts.uuid = Some([0x3c; 16]);

    let base_opts = ConvertOptions::default()
        .with_compression(compression)
        .with_jagged_container(if (flags & 2) != 0 {
            JaggedContainer::RVec
        } else {
            JaggedContainer::StdVector
        })
        .with_checksums((flags & 16) != 0)
        .with_cluster_entries(if (flags & 32) != 0 { 0 } else { 8 })
        .with_batch_entries(if (flags & 64) != 0 { 32 } else { 4 })
        .with_page_size(4096)
        .with_write_options(wopts);

    let mut tree_paths: Vec<String> = Vec::new();
    if let Ok(listing) = file.trees_listing() {
        for entry in listing.trees.into_iter().take(4) {
            tree_paths.push(entry.path);
        }
    }
    if tree_paths.is_empty() {
        for key in file
            .keys()
            .iter()
            .filter(|k| is_tree(&k.class_name))
            .take(4)
        {
            tree_paths.push(key.name.clone());
        }
    }

    for path in tree_paths {
        if let Ok(tree) = file.tree_at(&path) {
            let _ = infer_rntuple_schema(&file, &tree, &base_opts);
        }
        // Exercise BOTH Error and Skip policies (starting with the flag-selected one).
        let first_policy = if (flags & 1) != 0 {
            UnsupportedBranchPolicy::Skip
        } else {
            UnsupportedBranchPolicy::Error
        };
        let second_policy = match first_policy {
            UnsupportedBranchPolicy::Skip => UnsupportedBranchPolicy::Error,
            UnsupportedBranchPolicy::Error => UnsupportedBranchPolicy::Skip,
        };
        run_convert(
            &file,
            &path,
            &base_opts.clone().with_unsupported_policy(first_policy),
        );
        run_convert(
            &file,
            &path,
            &base_opts.clone().with_unsupported_policy(second_policy),
        );
    }
});
