//! Arbitrary bytes split into 1–3 synthetic ROOT files and exercised through
//! `RootFile::read_branches`, `RootFile::iter_branches`, `TreeChain`, and `LazyTreeChain`.
//!
//! Ensures multi-branch coalesced reads, basket-aligned streaming batches, cross-file schema
//! validation, and LRU file-handle eviction never panic, overflow, or exceed `max_open`.
#![no_main]
#![forbid(unsafe_code)]

use hep_root::file::is_tree;
use hep_root::source::MemorySource;
use hep_root::{LazyTreeChain, RootFile, TreeChain};
use libfuzzer_sys::fuzz_target;

const MAX_INPUT_BYTES: usize = 256 * 1024;
const MAX_FUZZ_ENTRIES: i64 = 64;
const MAX_FUZZ_BRANCHES: usize = 4;

fn split_files(mode: u8, rest: &[u8]) -> Vec<&[u8]> {
    match mode {
        0 => vec![rest],
        1 => {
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
    let slices = split_files(flags & 3, rest);
    if slices.is_empty() {
        return;
    }

    let mut opened = Vec::with_capacity(slices.len());
    let mut raw_bufs: Vec<Vec<u8>> = Vec::with_capacity(slices.len());
    for slice in slices {
        let buf = slice.to_vec();
        if let Ok(rf) = RootFile::open(MemorySource(buf.clone())) {
            rf.set_decompression_threads(1);
            opened.push(rf);
            raw_bufs.push(buf);
        }
    }
    if opened.is_empty() {
        return;
    }

    // Discover a TTree path and up to 4 branches from the first file.
    let tree_path = opened[0]
        .trees_listing()
        .ok()
        .and_then(|l| l.trees.into_iter().next().map(|t| t.path))
        .or_else(|| {
            opened[0]
                .keys()
                .iter()
                .find(|k| is_tree(&k.class_name))
                .map(|k| k.name.clone())
        });
    let Some(tree_path) = tree_path else { return };
    let Ok(first_tree) = opened[0].tree_at(&tree_path) else {
        return;
    };

    let branch_objs: Vec<&hep_root::Branch> = first_tree
        .walk()
        .into_iter()
        .take(MAX_FUZZ_BRANCHES)
        .map(|(_, b)| b)
        .collect();
    if branch_objs.is_empty() {
        return;
    }
    let branch_names: Vec<String> = branch_objs.iter().map(|b| b.name.clone()).collect();
    let branch_refs: Vec<&str> = branch_names.iter().map(String::as_str).collect();
    let batch_size = match (flags >> 3) & 3 {
        0 => 1i64,
        1 => 4,
        2 => 16,
        _ => 64,
    };

    // 1. Single-file `read_branches` & basket-aligned `iter_branches`.
    let single_end = first_tree.entries.clamp(0, MAX_FUZZ_ENTRIES);
    let _ = opened[0].read_branches(&branch_objs, 0, single_end);
    if let Ok(batches) = opened[0].iter_branches(&first_tree, &branch_objs, batch_size) {
        for batch in batches.take(8) {
            if batch.is_err() {
                break;
            }
        }
    }

    // 2. Eager `TreeChain`: multi-branch reads, nested/string/object reads, and `iter_branches`.
    if let Ok(chain) = TreeChain::from_files(opened, &tree_path) {
        chain.set_decompression_threads(1);
        let chain_end = chain.entries().clamp(0, MAX_FUZZ_ENTRIES);
        let _ = chain.read_branches(&branch_refs, 0, chain_end);
        for &b in &branch_refs {
            let _ = chain.read_range(b, 0, chain_end);
            let _ = chain.read_nested_range(b, 0, chain_end);
            let _ = chain.read_strings(b, 0, chain_end);
            let _ = chain.read_string_vectors(b, 0, chain_end);
            let _ = chain.read_object_range(b, 0, chain_end.min(8));
        }
        for batch in chain.iter_branches(&branch_refs, batch_size).take(8) {
            if batch.is_err() {
                break;
            }
        }
    }

    // 3. FD-bounded `LazyTreeChain`: verify `open_count() <= max_open()` across reads & batches.
    let max_open = if (flags & 4) != 0 { 2 } else { 1 };
    let openers = raw_bufs
        .into_iter()
        .map(
            |buf| -> Box<dyn Fn() -> hep_root::Result<MemorySource> + Send + Sync> {
                Box::new(move || Ok(MemorySource(buf.clone())))
            },
        )
        .collect();
    let lazy = LazyTreeChain::from_openers(openers, &tree_path, max_open);
    lazy.set_decompression_threads(1);
    if let Ok(total) = lazy.entries() {
        assert!(lazy.open_count() <= lazy.max_open());
        let lazy_end = total.clamp(0, MAX_FUZZ_ENTRIES);
        let _ = lazy.read_branches(&branch_refs, 0, lazy_end);
        assert!(lazy.open_count() <= lazy.max_open());
        for batch in lazy.iter_branches(&branch_refs, batch_size).take(8) {
            assert!(lazy.open_count() <= lazy.max_open());
            if batch.is_err() {
                break;
            }
        }
    }
});
