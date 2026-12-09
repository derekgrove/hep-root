//! `RootFile::read_range` against the values uproot wrote, for every codec, and against the
//! one-entry reader for every readable branch of every fixture.

use hep_root::columns::Kind;
use hep_root::{LocalFile, RootFile, Values};

fn open(name: &str) -> RootFile<LocalFile> {
    let path = format!("{}/tests/vectors/{name}", env!("CARGO_MANIFEST_DIR"));
    RootFile::open(LocalFile::open(path).unwrap()).unwrap()
}

/// Little-endian bytes of the values a generator expression gives.
fn bytes<T, const N: usize>(count: usize, value: impl Fn(usize) -> T, raw: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    (0..count).flat_map(|index| raw(value(index))).collect()
}

/// The entries of `make_codec_fixtures.py`'s jagged branches.
const COUNTS: [usize; 7] = [2, 0, 1, 3, 0, 1, 0];

/// Values of `first..last`, of a branch whose entries are `width` bytes each or (jagged) `counts`.
fn slice(values: &Values, width: usize, first: usize, last: usize) -> Values {
    let Some(counts) = &values.counts else {
        return Values { kind: values.kind, bytes: values.bytes[first * width..last * width].to_vec(), counts: None };
    };
    let before: usize = counts[..first].iter().sum();
    let within: usize = counts[first..last].iter().sum();
    Values {
        kind: values.kind,
        bytes: values.bytes[before * width..(before + within) * width].to_vec(),
        counts: Some(counts[first..last].to_vec()),
    }
}

#[test]
fn every_kind_and_codec_reads_what_uproot_wrote_over_any_range() {
    for codec in ["zlib", "lz4", "zstd", "lzma", "none"] {
        let file = open(&format!("codecs-{codec}.root"));
        let tree = file.tree_at("Events").unwrap();
        assert_eq!(tree.entries, 7);
        let flat = [
            ("f4", Kind::F32, bytes(7, |i| i as f32 * 0.5, f32::to_le_bytes)),
            ("f8", Kind::F64, bytes(7, |i| i as f64 * -1.25, f64::to_le_bytes)),
            ("i1", Kind::I8, bytes(7, |i| i as i8 - 3, i8::to_le_bytes)),
            ("u1", Kind::U8, bytes(7, |i| (i as u8).wrapping_add(250), u8::to_le_bytes)),
            ("i2", Kind::I16, bytes(7, |i| i as i16 * -1000, i16::to_le_bytes)),
            ("u2", Kind::U16, bytes(7, |i| i as u16 * 9000, u16::to_le_bytes)),
            ("i4", Kind::I32, bytes(7, |i| (i as i32 - 3) * 100000, i32::to_le_bytes)),
            ("u4", Kind::U32, bytes(7, |i| i as u32 + 4294967289, u32::to_le_bytes)),
            ("i8", Kind::I64, bytes(7, |i| i as i64 - (1 << 62), i64::to_le_bytes)),
            ("u8", Kind::U64, bytes(7, |i| i as u64 + (1 << 63), u64::to_le_bytes)),
            ("b1", Kind::Bool, bytes(7, |i| (i % 2) as u8, u8::to_le_bytes)),
        ];
        let jagged = [
            ("pt", Kind::F32, bytes(7, |i| i as f32 * 1.5, f32::to_le_bytes)),
            ("id", Kind::I32, bytes(7, |i| i as i32 - 2, i32::to_le_bytes)),
            ("ok", Kind::Bool, bytes(7, |i| (i % 3 == 0) as u8, u8::to_le_bytes)),
        ];
        let wanted = flat.into_iter().map(|(n, k, b)| (n, Values { kind: k, bytes: b, counts: None }))
            .chain(jagged.into_iter().map(|(n, k, b)| (n, Values { kind: k, bytes: b, counts: Some(COUNTS.to_vec()) })));
        for (name, whole) in wanted {
            let branch = tree.branch(name).unwrap();
            let width = whole.kind.size();
            assert_eq!(file.read_range(branch, 0, 7).unwrap(), whole, "{codec} {name}");
            // The baskets hold entries 0..4 and 4..7: ranges inside one, across both, and empty.
            for (first, last) in [(0, 4), (4, 7), (2, 6), (3, 5), (6, 7), (5, 5)] {
                assert_eq!(file.read_range(branch, first, last).unwrap(), slice(&whole, width, first as usize, last as usize),
                           "{codec} {name} {first}..{last}");
            }
            assert!(file.read_range(branch, 0, 8).is_err(), "{codec} {name}");
            assert!(file.read_range(branch, 5, 4).is_err(), "{codec} {name}");
        }
        let empty = file.tree_at("Empty").unwrap();
        for name in ["x", "list"] {
            let values = file.read_range(empty.branch(name).unwrap(), 0, 0).unwrap();
            assert!(values.bytes.is_empty(), "{codec} Empty {name}");
        }
    }
}

/// Every readable branch of every fixture: the bulk read gives what the one-entry reader gives.
#[test]
fn bulk_reads_agree_with_the_one_entry_reader() {
    let files = [
        ("codecs-zlib.root", "Events"),
        ("stl_vectors.root", "ntuple/Events"),
        ("uproot_flat.root", "Events"),
        ("embedded_basket.root", "Events"),
    ];
    let mut checked = 0;
    for (name, path) in files {
        let file = open(name);
        let Ok(tree) = file.tree_at(path) else { continue };
        for (_, branch) in tree.walk() {
            let Ok(kind) = Kind::of(branch) else { continue };
            if !branch.branches.is_empty() {
                continue;
            }
            let values = file.read_range(branch, 0, tree.entries).unwrap_or_else(|e| panic!("{name} {}: {e}", branch.name));
            let mut at = 0;
            for entry in 0..tree.entries {
                let one = file.read_values(branch, entry).unwrap();
                let n = values.counts.as_ref().map_or(1, |counts| counts[entry as usize]);
                let bulk: Vec<f64> = hep_root::columns::values(kind, &big_endian(&values.bytes[at..at + n * kind.size()], kind.size())).unwrap();
                assert_eq!(bulk.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                           one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{name} {} entry {entry}", branch.name);
                at += n * kind.size();
            }
            assert_eq!(at, values.bytes.len(), "{name} {}", branch.name);
            checked += 1;
        }
    }
    assert!(checked >= 25, "only {checked} branches checked");
}

/// The last basket ROOT kept in the branch record, still in memory at close, reads with those in the file:
/// `make_embedded_fixture.C`'s values over any range, flat and jagged, in bulk and one entry at a time.
#[test]
fn a_basket_kept_in_the_branch_record_is_read() {
    let file = open("embedded_basket.root");
    let tree = file.tree_at("Events").unwrap();
    assert_eq!(tree.entries, 100);
    let n = |e: usize| if e % 4 == 3 { 0 } else { e % 4 };
    let jagged = |kind, counts: Vec<usize>, bytes| Values { kind, bytes, counts: Some(counts) };
    let wanted = [
        ("x", Values { kind: Kind::F32, bytes: bytes(100, |e| e as f32 * 0.5, f32::to_le_bytes), counts: None }),
        ("n", Values { kind: Kind::I32, bytes: bytes(100, |e| n(e) as i32, i32::to_le_bytes), counts: None }),
        ("pt", jagged(Kind::F32, (0..100).map(n).collect(), (0..100).flat_map(|e| (0..n(e)).flat_map(move |i| (e as f32 + 0.25 * i as f32).to_le_bytes())).collect())),
        ("xyz", jagged(Kind::F64, vec![3; 100], (0..100).flat_map(|e| [e as f64, -e as f64, 0.5 * e as f64]).flat_map(f64::to_le_bytes).collect())),
        ("ids", jagged(Kind::I32, (0..100).map(|e| e % 3).collect(), (0..100i32).flat_map(|e| (0..e % 3).flat_map(move |i| (10 * e + i).to_le_bytes())).collect())),
    ];
    for (name, whole) in wanted {
        let branch = tree.branch(name).unwrap();
        // The last basket of xyz filled up and went to the file; each other branch keeps its last one.
        assert_eq!(branch.embedded_baskets.len(), usize::from(name != "xyz"), "{name}");
        assert!(branch.write_basket >= 7, "{name}: {} baskets in the file", branch.write_basket);
        assert_eq!(file.read_range(branch, 0, 100).unwrap(), whole, "{name}");
        // Where the kept basket starts (for xyz, the last basket in the file): ranges after, across and before it.
        let wb = branch.write_basket as usize;
        let kept = branch.embedded_baskets.first().map_or(branch.basket_entry[wb - 1], |b| b.first_entry);
        assert!(branch.embedded_baskets.iter().all(|b| b.index == wb && b.first_entry == branch.basket_entry[wb]), "{name}");
        for (first, last) in [(kept, 100), (kept - 1, 100), (99, 100), (0, kept + 1), (kept, kept)] {
            assert_eq!(file.read_range(branch, first, last).unwrap(), slice(&whole, whole.kind.size(), first as usize, last as usize),
                       "{name} {first}..{last}");
        }
        assert_eq!(file.read_values(branch, 99).unwrap().len(), whole.counts.as_ref().map_or(1, |c| c[99]), "{name}");
        // Entries picked one by one across the kept basket are served from it, as from the file.
        let picked = [kept - 1, kept, 99];
        let held = file.baskets_for_entries(&[branch], &picked).unwrap();
        let mut served: Vec<i64> = held[0].iter().flat_map(|(_, entries)| entries.clone()).collect();
        served.sort_unstable();
        assert_eq!(served, picked, "{name}");
        let holds = |basket: &hep_root::tree::Basket, e: &i64| (basket.first_entry..basket.first_entry + i64::from(basket.nev_buf)).contains(e);
        assert!(held[0].iter().all(|(basket, entries)| entries.iter().all(|e| holds(basket, e))), "{name}");
        assert!(branch.kept_unread.is_none(), "{name}");
    }
    assert!(file.read_values(tree.branch("x").unwrap(), 100).is_err());
}

/// Little-endian values back to the big-endian bytes ROOT stores, for `columns::values`.
fn big_endian(bytes: &[u8], width: usize) -> Vec<u8> {
    bytes.chunks_exact(width).flat_map(|c| c.iter().rev().copied()).collect()
}

/// `tree_entries`, read from the start of a tree's record, agrees with the whole tree for every
/// codec (zlib and zstd take the short read; lz4, lzma and an uncompressed record are covered too),
/// an empty tree, and a tree inside a directory.
#[test]
fn tree_entries_agrees_with_the_whole_tree() {
    let mut checked = 0;
    for name in ["codecs-zlib.root", "codecs-lz4.root", "codecs-zstd.root", "codecs-lzma.root", "codecs-none.root", "stl_vectors.root", "uproot_flat.root"] {
        let file = open(name);
        for path in ["Events", "Empty", "ntuple/Events"] {
            let Ok(tree) = file.tree_at(path) else { continue };
            assert_eq!(file.tree_entries(path).unwrap(), tree.entries, "{name} {path}");
            checked += 1;
        }
        assert!(file.tree_entries("no such tree").is_err());
    }
    assert!(checked >= 12, "only {checked} trees checked");
}

/// fEntries reads from a few hundred bytes of a tree's record, however short of the whole record
/// they are; nothing that is not a TTree's start reads as one.
#[test]
fn entries_read_from_the_start_of_a_tree_record_alone() {
    for (name, path) in [("codecs-zlib.root", "Events"), ("codecs-none.root", "Events"), ("stl_vectors.root", "ntuple/Events")] {
        let file = open(name);
        let tree = file.tree_at(path).unwrap();
        let (object, _) = file.read_object(&file.tree_key(path).unwrap()).unwrap();
        for cut in [200, 400, object.len() / 2, object.len()] {
            assert_eq!(hep_root::tree::entries_from_start(&object[..cut.min(object.len())]), Some(tree.entries), "{name} first {cut} bytes");
        }
        assert_eq!(hep_root::tree::entries_from_start(&object[..20]), None, "{name}: too short");
    }
    assert_eq!(hep_root::tree::entries_from_start(b"not a tree at all, just some bytes"), None);
}

/// A damaged basket says which basket, branch, entries and bytes it is.
#[test]
fn a_damaged_basket_says_where_it_is() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/codecs-zlib.root");
    let mut bytes = std::fs::read(path).unwrap();
    let (seek, nbytes, name) = {
        let file = open("codecs-zlib.root");
        let tree = file.tree_at("Events").unwrap();
        let branch = tree.walk().into_iter().map(|(_, b)| b).filter(|b| !b.basket_bytes.is_empty()).max_by_key(|b| b.basket_bytes[0]).unwrap();
        (branch.basket_seek[0] as usize, branch.basket_bytes[0] as usize, branch.name.clone())
    };
    for b in &mut bytes[seek + nbytes - 12..seek + nbytes] {
        *b ^= 0x5a;
    }
    let file = RootFile::open(hep_root::source::MemorySource(bytes)).unwrap();
    let tree = file.tree_at("Events").unwrap();
    let error = file.read_range(tree.branch(&name).unwrap(), 0, tree.entries).unwrap_err().to_string();
    assert!(error.contains(&format!("in basket 0 of branch {name} (entries 0 to ")), "{error}");
    assert!(error.contains(&format!("{nbytes} bytes at byte {seek})")), "{error}");
}

#[test]
fn out_of_range_bulk_reads_return_entry_out_of_range() {
    use hep_root::Error;
    let file = open("codecs-zlib.root");
    let tree = file.tree_at("Events").unwrap();
    let f4 = tree.branch("f4").unwrap();
    let pt = tree.branch("pt").unwrap();

    assert!(matches!(file.read_range(f4, -1, 2), Err(Error::EntryOutOfRange { entry: -1, entries: 7 })));
    assert!(matches!(file.read_range(f4, 5, 4), Err(Error::EntryOutOfRange { entry: 5, entries: 7 })));
    assert!(matches!(file.read_range(f4, 0, 8), Err(Error::EntryOutOfRange { entry: 8, entries: 7 })));

    assert!(matches!(file.read_branches(&[f4, pt], -1, 2), Err(Error::EntryOutOfRange { entry: -1, entries: 7 })));
    assert!(matches!(file.read_branches(&[f4, pt], 5, 4), Err(Error::EntryOutOfRange { entry: 5, entries: 7 })));
    assert!(matches!(file.read_branches(&[f4, pt], 0, 8), Err(Error::EntryOutOfRange { entry: 8, entries: 7 })));
    assert!(matches!(file.read_branches(&[], -1, 0), Err(Error::EntryOutOfRange { entry: -1, entries: 0 })));
    assert!(matches!(file.read_branches(&[], 5, 3), Err(Error::EntryOutOfRange { entry: 5, entries: 0 })));
}

#[test]
fn boundary_basket_cache_avoids_rereads_across_batches_without_churning_full_scans() {
    use hep_root::source::MemorySource;
    use hep_root::write::{Column, Compression, Directory, Options, Tree};

    // Build a multi-basket tree (small basket_size => ~5+ baskets per branch, scalar + std::vector).
    let n = 4000usize;
    let xs: Vec<f64> = (0..n).map(|i| i as f64 * 0.5).collect();
    let vs: Vec<Vec<f32>> = (0..n).map(|i| (0..(i % 5)).map(|k| i as f32 + 0.25 * k as f32).collect()).collect();
    let mut dir = Directory::new();
    dir.add_tree(Tree::new("Events", vec![("x".into(), Column::F64(xs.clone())), ("v".into(), Column::vec_f32(vs.clone()))]))
        .unwrap();
    let mut opts = Options::default();
    opts.compression = Compression::Lz4(1);
    opts.basket_size = 4096;
    let raw_bytes = dir.to_bytes("batched.root", &opts).unwrap();

    // 1. Full scan on a fresh file: streams baskets without churning the LRU basket cache.
    let full_file = RootFile::open(MemorySource(raw_bytes.clone())).unwrap();
    let full_tree = full_file.tree("Events").unwrap();
    let bx = full_tree.branch("x").unwrap();
    let bv = full_tree.branch("v").unwrap();
    assert!(bx.write_basket >= 4 && bv.write_basket >= 4, "expected multiple baskets");
    let before_full = full_file.stats().bytes;
    let full_vals = full_file.read_branches(&[bx, bv], 0, n as i64).unwrap();
    let full_io_bytes = full_file.stats().bytes - before_full;
    assert_eq!(full_vals[0].to_f64_vec().unwrap(), xs);
    assert_eq!(full_vals[1].jagged_f32().unwrap(), vs);
    assert_eq!(
        full_file.basket_cache_stats().2,
        0,
        "full-range scan must stream covered baskets without churning the LRU cache"
    );

    // 2. Small-batch iteration (batch = 73 entries, ~55 batches over ~8 baskets):
    // Boundary baskets stay cached so total I/O bytes stay near 1x full scan (not 7x!).
    let batch_file = RootFile::open(MemorySource(raw_bytes)).unwrap();
    let batch_tree = batch_file.tree("Events").unwrap();
    let bx = batch_tree.branch("x").unwrap();
    let bv = batch_tree.branch("v").unwrap();
    let before_batches = batch_file.stats().bytes;
    let mut got_x = Vec::with_capacity(n);
    let mut got_v = Vec::with_capacity(n);
    let mut pos = 0i64;
    while pos < n as i64 {
        let end = (pos + 73).min(n as i64);
        let cols = batch_file.read_branches(&[bx, bv], pos, end).unwrap();
        got_x.extend(cols[0].to_f64_vec().unwrap());
        got_v.extend(cols[1].jagged_f32().unwrap());
        pos = end;
    }
    let batch_io_bytes = batch_file.stats().bytes - before_batches;
    assert_eq!(got_x, xs);
    assert_eq!(got_v, vs);
    let (hits, _, resident) = batch_file.basket_cache_stats();
    assert!(hits >= 40, "expected many boundary-basket cache hits, got {hits}");
    assert!(resident > 0);
    assert!(
        batch_io_bytes <= full_io_bytes + full_io_bytes / 2,
        "batched reads transferred {batch_io_bytes} bytes vs single-pass {full_io_bytes} bytes"
    );
}

fn synthetic_tree(
    entries: i64,
    auto_flush: i64,
    cluster_range_end: Vec<i64>,
    cluster_size: Vec<i64>,
    basket_entries: &[&[i64]],
) -> hep_root::Tree {
    use hep_root::Branch;
    let branches = basket_entries
        .iter()
        .enumerate()
        .map(|(idx, &be)| Branch {
            name: format!("b{idx}"),
            title: format!("b{idx}/I"),
            kind: "TBranch".into(),
            version: 13,
            class_name: String::new(),
            compress: 0,
            basket_size: 4096,
            entry_offset_len: 0,
            write_basket: be.len().saturating_sub(1) as i32,
            entry_number: entries,
            split_level: 0,
            entries,
            first_entry: 0,
            tot_bytes: 0,
            zip_bytes: 0,
            basket_bytes: vec![16; be.len().saturating_sub(1)],
            basket_entry: be.to_vec(),
            basket_seek: (1..be.len()).map(|k| (k * 100) as i64).collect(),
            embedded_baskets: Vec::new(),
            kept_unread: None,
            branches: Vec::new(),
            leaves: Vec::new(),
            element_type: 0,
            streamer_type: -1,
            checksum: 0,
            class_version: 0,
            element_id: -1,
        })
        .collect();
    hep_root::Tree {
        name: "t".into(),
        title: String::new(),
        version: 20,
        entries,
        branches,
        unread_branches: Vec::new(),
        auto_flush,
        cluster_range_end,
        cluster_size,
        aliases: None,
    }
}

fn assert_exact_partition(ranges: &[std::ops::Range<i64>], total: i64, label: &str) {
    let mut pos = 0i64;
    for r in ranges {
        assert!(r.start < r.end, "{label}: empty/inverted range {r:?}");
        assert_eq!(r.start, pos, "{label}: gap or overlap at {r:?} (expected start {pos})");
        pos = r.end;
    }
    assert_eq!(pos, total, "{label}: did not cover 0..{total} (ended at {pos})");
}

#[test]
fn cluster_ranges_covers_every_entry_exactly_once_and_guards_hostile_metadata() {
    // 1. Multi-stretch fClusterRangeEnd / fClusterSize + positive fAutoFlush (matches ROOT 6.38.04).
    let t_multi = synthetic_tree(40, 7, vec![24], vec![10], &[]);
    let single: Vec<_> = t_multi.cluster_ranges(1).collect();
    assert_eq!(single, vec![0..10, 10..20, 20..25, 25..32, 32..39, 39..40]);
    assert_eq!(t_multi.cluster_ranges(0).collect::<Vec<_>>(), single);
    assert_eq!(t_multi.cluster_ranges(15).collect::<Vec<_>>(), vec![0..20, 20..39, 39..40]);
    assert_eq!(t_multi.cluster_ranges(28).collect::<Vec<_>>(), vec![0..32, 32..40]);
    assert_eq!(t_multi.cluster_ranges(100).collect::<Vec<_>>(), vec![0..40]);

    // 2. Only positive auto_flush (no cluster ranges).
    let t_flush = synthetic_tree(25, 8, vec![], vec![], &[]);
    assert_eq!(t_flush.cluster_ranges(1).collect::<Vec<_>>(), vec![0..8, 8..16, 16..24, 24..25]);
    assert_eq!(t_flush.cluster_ranges(10).collect::<Vec<_>>(), vec![0..16, 16..25]);

    // 3. Neither cluster ranges nor positive auto_flush -> falls back to Branch::basket_entry.
    let t_baskets = synthetic_tree(100, 0, vec![], vec![], &[&[0, 50, 100], &[0, 25, 50, 75, 100]]);
    assert_eq!(t_baskets.cluster_ranges(1).collect::<Vec<_>>(), vec![0..25, 25..50, 50..75, 75..100]);
    assert_eq!(t_baskets.cluster_ranges(30).collect::<Vec<_>>(), vec![0..50, 50..100]);
    let t_neg_flush = synthetic_tree(100, -30_000_000, vec![], vec![], &[&[0, 25, 50, 75, 100]]);
    assert_eq!(t_neg_flush.cluster_ranges(1).collect::<Vec<_>>(), vec![0..25, 25..50, 50..75, 75..100]);

    // 3b. No cluster metadata and no baskets -> falls back to min_entries (or whole tree if <= 0).
    let t_none = synthetic_tree(100, 0, vec![], vec![], &[]);
    assert_eq!(t_none.cluster_ranges(30).collect::<Vec<_>>(), vec![0..30, 30..60, 60..90, 90..100]);
    assert_eq!(t_none.cluster_ranges(0).collect::<Vec<_>>(), vec![0..100]);

    // 4. Hostile tree claiming entries = 1 << 60, cluster_size = 1: lazy, zero allocation, O(1) per step!
    let huge = 1i64 << 60;
    let t_hostile_range = synthetic_tree(huge, 1, vec![huge], vec![1], &[]);
    assert_eq!(
        t_hostile_range.cluster_ranges(1).take(5).collect::<Vec<_>>(),
        vec![0..1, 1..2, 2..3, 3..4, 4..5]
    );
    assert_eq!(
        t_hostile_range.cluster_ranges(1_000_000_000).take(3).collect::<Vec<_>>(),
        vec![0..1_000_000_000, 1_000_000_000..2_000_000_000, 2_000_000_000..3_000_000_000]
    );
    assert_eq!(t_hostile_range.cluster_ranges(i64::MAX).collect::<Vec<_>>(), vec![0..huge]);

    let t_hostile_flush = synthetic_tree(huge, 1, vec![], vec![], &[]);
    assert_eq!(
        t_hostile_flush.cluster_ranges(500_000_000).take(2).collect::<Vec<_>>(),
        vec![0..500_000_000, 500_000_000..1_000_000_000]
    );

    // 5. Hostile non-monotonic, negative, zero, overflowing, and mismatched cluster metadata.
    let t_corrupt = synthetic_tree(
        50,
        -10,
        vec![-5, 14, 5, i64::MIN, 29, i64::MAX, 49],
        vec![5, 0, -3, 1, 7, i64::MAX], // intentionally shorter than cluster_range_end
        &[&[0, 10, 500, 20, 40, 50]], // non-monotonic / out-of-bounds basket_entry
    );
    for min_e in [i64::MIN, -1, 0, 1, 6, 17, 100, i64::MAX] {
        let ranges: Vec<_> = t_corrupt.cluster_ranges(min_e).collect();
        assert_exact_partition(&ranges, 50, &format!("corrupt min={min_e}"));
    }

    // Negative / zero entries yield empty iterator.
    assert!(synthetic_tree(0, 10, vec![], vec![], &[]).cluster_ranges(1).next().is_none());
    assert!(synthetic_tree(-42, 10, vec![10], vec![1], &[]).cluster_ranges(1).next().is_none());

    // 6. Real fixtures (including embedded_basket.root) cover every entry exactly once.
    for (fixture, path) in [
        ("codecs-zlib.root", "Events"),
        ("uproot_flat.root", "analysis"),
        ("tree_v05.root", "Events"),
        ("embedded_basket.root", "Events"),
    ] {
        let f = open(fixture);
        let t = f.tree_at(path).unwrap();
        for min_e in [0, 1, 3, 25, 10_000] {
            let ranges: Vec<_> = t.cluster_ranges(min_e).collect();
            assert_exact_partition(&ranges, t.entries, &format!("{fixture}:{path} min={min_e}"));
        }
    }
}

#[test]
fn branch_batches_fetches_every_basket_once_across_batch_sizes_100_1000_10000() {
    use hep_root::source::MemorySource;
    use hep_root::write::{Column, Compression, Directory, Options, Tree};

    // 8 branches (> DEFAULT_BASKET_CACHE = 6!), 20,000 entries, 16 KiB baskets (> 8 KiB read_spans
    // coalescing gap, so read_span_slices never bridges over an unrequested neighbouring basket):
    // proves BOTH exact 1x basket fetches/decompression AND exact 1.000x byte transfer across all
    // batch sizes 100, 1_000, and 10_000!
    let n = 20_000usize;
    let c0: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 + ((i * 73) % 97) as f64).collect();
    let c1: Vec<f32> = (0..n).map(|i| (i as f32) * -0.5 + ((i * 31) % 89) as f32).collect();
    let c2: Vec<i32> = (0..n).map(|i| (i as i32).wrapping_mul(2654435761u32 as i32)).collect();
    let c3: Vec<u64> = (0..n).map(|i| (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1)).collect();
    let c4: Vec<i64> = (0..n).map(|i| -((i as i64).wrapping_mul(1442695040888963407))).collect();
    let c5: Vec<u32> = (0..n).map(|i| (i as u32).wrapping_mul(1664525).wrapping_add(1013904223)).collect();
    let c6: Vec<Vec<f32>> = (0..n)
        .map(|i| {
            (0..(i % 5 + 1))
                .map(|k| f32::from_bits(((i.wrapping_mul(1664525) ^ k.wrapping_mul(2246822519)) as u32 & 0x007f_ffff) | 0x3f80_0000))
                .collect()
        })
        .collect();
    let c7: Vec<Vec<i32>> = (0..n)
        .map(|i| {
            (0..(i % 4 + 1))
                .map(|k| (i as i32).wrapping_mul(1103515245).wrapping_add((k as i32).wrapping_mul(12345)))
                .collect()
        })
        .collect();

    let mut dir = Directory::new();
    dir.add_tree(Tree::new(
        "Events",
        vec![
            ("c0".into(), Column::F64(c0.clone())),
            ("c1".into(), Column::F32(c1.clone())),
            ("c2".into(), Column::I32(c2.clone())),
            ("c3".into(), Column::U64(c3.clone())),
            ("c4".into(), Column::I64(c4.clone())),
            ("c5".into(), Column::U32(c5.clone())),
            ("c6".into(), Column::vec_f32(c6.clone())),
            ("c7".into(), Column::vec_i32(c7.clone())),
        ],
    ))
    .unwrap();
    let mut opts = Options::default();
    opts.compression = Compression::Lz4(1);
    opts.basket_size = 16_384;
    let raw_bytes = dir.to_bytes("many_baskets.root", &opts).unwrap();

    let names = ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"];

    // Reference full scan & exact on-disk basket byte sum.
    let ref_file = RootFile::open(MemorySource(raw_bytes.clone())).unwrap();
    let ref_tree = ref_file.tree("Events").unwrap();
    let ref_branches: Vec<_> = names.iter().map(|&bn| ref_tree.branch(bn).unwrap()).collect();
    let mut basket_spans: Vec<(u64, u64)> = Vec::new();
    for b in &ref_branches {
        assert!(b.write_basket >= 4, "branch {} has only {} baskets", b.name, b.write_basket);
        for i in 0..b.write_basket as usize {
            basket_spans.push((b.basket_seek[i] as u64, b.basket_bytes[i] as u64));
        }
    }
    let exact_basket_bytes: u64 = basket_spans.iter().map(|&(_, len)| len).sum();
    let ref_cols = ref_file.read_branches(&ref_branches, 0, n as i64).unwrap();
    assert_eq!(ref_cols[0].to_f64_vec().unwrap(), c0);
    assert_eq!(ref_cols[6].jagged_f32().unwrap(), c6);
    assert_eq!(ref_cols[7].jagged_i32().unwrap(), c7);

    // Check BOTH fixed unaligned batch sizes AND cluster-aligned batch sizes for 100, 1_000, 10_000.
    for &batch_size in &[100i64, 1_000, 10_000] {
        for mode in ["fixed", "cluster"] {
            let f = RootFile::open(MemorySource(raw_bytes.clone())).unwrap();
            let tree = f.tree("Events").unwrap();
            let branches: Vec<_> = names.iter().map(|&bn| tree.branch(bn).unwrap()).collect();
            f.trace_ranges(true);
            let before_bytes = f.stats().bytes;
            let before_ranges_len = f.stats().ranges.len();

            let mut iter = if mode == "fixed" {
                f.iter_branches_fixed(&tree, &branches, batch_size).unwrap()
            } else {
                f.iter_branches(&tree, &branches, batch_size).unwrap()
            };

            let mut got_c0 = Vec::with_capacity(n);
            let mut got_c1 = Vec::with_capacity(n);
            let mut got_c2 = Vec::with_capacity(n);
            let mut got_c3 = Vec::with_capacity(n);
            let mut got_c4 = Vec::with_capacity(n);
            let mut got_c5 = Vec::with_capacity(n);
            let mut got_c6 = Vec::with_capacity(n);
            let mut got_c7 = Vec::with_capacity(n);
            let mut ranges = Vec::new();

            while let Some(res) = iter.next_with_range() {
                let (range, cols) = res.unwrap();
                assert_eq!(iter.last_range(), Some(range.clone()));
                assert_eq!(cols.len(), 8);
                ranges.push(range);
                got_c0.extend(cols[0].to_f64_vec().unwrap());
                got_c1.extend(cols[1].to_f32_vec().unwrap());
                got_c2.extend(cols[2].to_i32_vec().unwrap());
                got_c3.extend(cols[3].to_u64_vec().unwrap());
                got_c4.extend(cols[4].to_i64_vec().unwrap());
                got_c5.extend(cols[5].to_u32_vec().unwrap());
                got_c6.extend(cols[6].jagged_f32().unwrap());
                got_c7.extend(cols[7].jagged_i32().unwrap());
            }
            // Fused after exhaustion.
            assert!(iter.next().is_none());
            assert_exact_partition(&ranges, n as i64, &format!("{mode} batch={batch_size}"));

            assert_eq!(got_c0, c0);
            assert_eq!(got_c1, c1);
            assert_eq!(got_c2, c2);
            assert_eq!(got_c3, c3);
            assert_eq!(got_c4, c4);
            assert_eq!(got_c5, c5);
            assert_eq!(got_c6, c6);
            assert_eq!(got_c7, c7);

            // Every single on-disk basket across all 8 (> 6) branches fetched & inflated EXACTLY once!
            assert_eq!(
                iter.baskets_fetched(),
                basket_spans.len() as u64,
                "{mode} batch={batch_size}: expected exactly {} basket fetches, got {}",
                basket_spans.len(),
                iter.baskets_fetched()
            );
            if mode == "fixed" && batch_size == 100 {
                assert!(iter.baskets_reused() > 500, "expected heavy tail reuse, got {}", iter.baskets_reused());
            }

            let stats = f.stats();
            let transferred = stats.bytes - before_bytes;
            let read_ranges = &stats.ranges[before_ranges_len..];

            // Verify EVERY on-disk basket was covered by AT MOST ONE (in fact, exactly one) byte read!
            for &(seek, len) in &basket_spans {
                let end = seek + len;
                let hits = read_ranges
                    .iter()
                    .filter(|r| r.offset <= seek && r.offset + r.length >= end)
                    .count();
                assert_eq!(
                    hits, 1,
                    "{mode} batch={batch_size}: basket at {seek}..{end} was fetched {hits} times (expected 1)"
                );
            }
            assert_eq!(
                transferred, exact_basket_bytes,
                "{mode} batch={batch_size}: transferred {transferred} bytes vs exact basket sum {exact_basket_bytes}"
            );
            assert_eq!(
                f.basket_cache_stats().2,
                0,
                "{mode} batch={batch_size}: BranchBatches must not churn file.baskets LRU"
            );
        }
    }

    // Sub-range iteration (`iter_branches_in_range`), duplicate branch, empty branches, empty tree, errors.
    let f = RootFile::open(MemorySource(raw_bytes)).unwrap();
    let tree = f.tree("Events").unwrap();
    let b0 = tree.branch("c0").unwrap();
    let b6 = tree.branch("c6").unwrap();
    let expected_sub = f.read_branches(&[b0, b6], 333, 11_555).unwrap();
    let mut sub_c0 = Vec::new();
    let mut sub_c6 = Vec::new();
    for batch in f.iter_branches_in_range(&tree, &[b0, b6], 333..11_555, 1_000).unwrap() {
        let cols = batch.unwrap();
        sub_c0.extend(cols[0].to_f64_vec().unwrap());
        sub_c6.extend(cols[1].jagged_f32().unwrap());
    }
    assert_eq!(sub_c0, expected_sub[0].to_f64_vec().unwrap());
    assert_eq!(sub_c6, expected_sub[1].jagged_f32().unwrap());

    // Duplicate branch in request reads cleanly.
    let mut dup_sum = 0usize;
    for batch in f.iter_branches_fixed(&tree, &[b0, b0], 3000).unwrap() {
        let cols = batch.unwrap();
        assert_eq!(cols[0], cols[1]);
        dup_sum += cols[0].entries();
    }
    assert_eq!(dup_sum, n);

    // Empty range & out-of-range error.
    assert!(f.iter_branches_in_range(&tree, &[b0], 5..5, 100).unwrap().next().is_none());
    assert!(f.iter_branches_in_range(&tree, &[b0], -1..5, 100).is_err());
    assert!(f.iter_branches_in_range(&tree, &[b0], std::ops::Range { start: 5, end: 4 }, 100).is_err());
    assert!(f.iter_branches_in_range(&tree, &[b0], 0..(n as i64 + 1), 100).is_err());
}
