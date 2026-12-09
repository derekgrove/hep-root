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
