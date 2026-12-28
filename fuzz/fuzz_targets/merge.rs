//! Arbitrary bytes split into 1–3 synthetic ROOT files and merged with `merge_sources`.
//!
//! Input layout (capped at 256 KiB):
//! - byte 0 (`flags`):
//!   - bit 0: `fast_tree_copy`
//!   - bit 1: `MetadataConflictPolicy::ErrorOnMismatch` vs `KeepFirst`
//!   - bits 2..=3: output compression (`None`, `Zlib(1)`, `Lz4(1)`, `Zstd(1)`)
//!   - bits 4..=5: file count & 64-bit threshold (`0` => 1 file, `1` => 2 files, `2` => 3 files,
//!     `3` => 2 files with `large_file_threshold = 4096`)
//! - 0, 4, or 8 bytes of big-endian `u32` split lengths for 1, 2, or 3 files respectively
//! - concatenated raw file bytes.
//!
//! Any input that merges cleanly MUST reopen cleanly with `RootFile::open`.
#![no_main]
#![forbid(unsafe_code)]

use std::io::Cursor;

use hep_root::source::MemorySource;
use hep_root::write::Compression;
use hep_root::{merge_sources, MergeOptions, MetadataConflictPolicy, RootFile};
use libfuzzer_sys::fuzz_target;

const MAX_INPUT_BYTES: usize = 256 * 1024;

fn split_files(mode: u8, rest: &[u8]) -> Vec<&[u8]> {
    match mode {
        0 => vec![rest],
        1 | 3 => {
            let Some((len_bytes, body)) = rest.split_at_checked(4) else {
                return Vec::new();
            };
            let len0 = (u32::from_be_bytes(len_bytes.try_into().unwrap()) as usize).min(body.len());
            let (a, b) = body.split_at(len0);
            vec![a, b]
        }
        _ => {
            let Some((len_bytes, body)) = rest.split_at_checked(8) else {
                return Vec::new();
            };
            let len0 =
                (u32::from_be_bytes(len_bytes[0..4].try_into().unwrap()) as usize).min(body.len());
            let (a, tail) = body.split_at(len0);
            let len1 =
                (u32::from_be_bytes(len_bytes[4..8].try_into().unwrap()) as usize).min(tail.len());
            let (b, c) = tail.split_at(len1);
            vec![a, b, c]
        }
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_BYTES {
        return;
    }
    let [flags, rest @ ..] = data else { return };
    let mode = (flags >> 4) & 3;
    let slices = split_files(mode, rest);
    if slices.is_empty() {
        return;
    }

    let mut opened = Vec::with_capacity(slices.len());
    for slice in slices {
        if let Ok(rf) = RootFile::open(MemorySource(slice.to_vec())) {
            rf.set_decompression_threads(1);
            opened.push(rf);
        }
    }
    if opened.is_empty() {
        return;
    }

    let compression = match (flags >> 2) & 3 {
        0 => Compression::None,
        1 => Compression::Zlib(1),
        2 => Compression::Lz4(1),
        _ => Compression::Zstd(1),
    };
    let policy = if (flags & 2) != 0 {
        MetadataConflictPolicy::ErrorOnMismatch
    } else {
        MetadataConflictPolicy::KeepFirst
    };
    let mut opts = MergeOptions::default()
        .with_compression(compression)
        .with_fast_tree_copy((flags & 1) != 0)
        .with_metadata_conflict(policy)
        .with_tree_batch_entries(64)
        .with_time(1_795_700_525)
        .with_uuid([0x5a; 16]);
    if mode == 3 {
        opts = opts.with_large_file_threshold(4096);
    }

    let Ok((cursor, report)) =
        merge_sources(&opened, Cursor::new(Vec::new()), "fuzz_merged.root", &opts)
    else {
        return;
    };
    assert_eq!(report.files_merged, opened.len());
    assert_eq!(
        report.trees_merged,
        report.trees_fast_copied + report.trees_reencoded
    );

    let merged_bytes = cursor.into_inner();
    let reopened =
        RootFile::open(MemorySource(merged_bytes)).expect("merged output must reopen cleanly");
    let _ = reopened.keys();
    let _ = reopened.trees_listing();
});
