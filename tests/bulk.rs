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
    assert!(checked >= 20, "only {checked} branches checked");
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
        let branch = tree.walk().into_iter().map(|(_, b)| b).filter(|b| b.basket_bytes.first().is_some()).max_by_key(|b| b.basket_bytes[0]).unwrap();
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
