//! Hostile and corrupted ROOT file inputs: every length read from the file header, directory record, key list,
//! streamer-info header, branch basket table or basket key must fail with a clean error and without allocating beyond
//! the file's size, and no corrupted basket or header may panic.
//!
//! Uses a counting global allocator (one test entry point so nothing else allocates concurrently while measuring).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use hep_root::cursor::Cursor;
use hep_root::efficiency::feldman_cousins;
use hep_root::file::{parse_header, parse_key_list};
use hep_root::source::{joined, ByteSource, MemorySource};
use hep_root::write::{Column, Compression, FileWriter, Options, Tree as WriteTree};
use hep_root::{Error, RootFile, TreeChain};

struct Counting;

static HELD: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);
static LARGEST_ALLOC: AtomicUsize = AtomicUsize::new(0);

fn took(bytes: usize) {
    LARGEST_ALLOC.fetch_max(bytes, Relaxed);
    MOST.fetch_max(HELD.fetch_add(bytes, Relaxed) + bytes, Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        took(layout.size());
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        took(layout.size());
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        HELD.fetch_sub(layout.size(), Relaxed);
        took(size);
        System.realloc(pointer, layout, size)
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        HELD.fetch_sub(layout.size(), Relaxed);
        System.dealloc(pointer, layout)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn measure<T>(run: impl FnOnce() -> T) -> (T, usize, usize) {
    let before = HELD.load(Relaxed);
    MOST.store(before, Relaxed);
    LARGEST_ALLOC.store(0, Relaxed);
    let out = run();
    let peak = MOST.load(Relaxed).saturating_sub(before);
    let largest = LARGEST_ALLOC.load(Relaxed);
    (out, peak, largest)
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/tests/vectors/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn put_u32(buf: &mut [u8], at: usize, value: u32) {
    buf[at..at + 4].copy_from_slice(&value.to_be_bytes());
}

fn put_u16(buf: &mut [u8], at: usize, value: u16) {
    buf[at..at + 2].copy_from_slice(&value.to_be_bytes());
}

fn exercise_file(bytes: Vec<u8>) {
    let Ok(file) = RootFile::open(MemorySource(bytes)) else {
        return;
    };
    let _ = file.streamer_infos();
    let _ = file.trees_listing();
    for key in file.keys() {
        let _ = file.read_object(key);
        if hep_root::file::is_tree(&key.class_name) {
            if let Ok(tree) = file.tree(&key.name) {
                let _ = file.tree_entries(&key.name);
                for (_, branch) in tree.walk() {
                    let end = branch.entries.clamp(0, 16);
                    let _ = file.read_range(branch, 0, end);
                    if end > 0 {
                        let _ = file.read_entry(branch, 0);
                        let _ = file.read_values(branch, 0);
                    }
                    if branch.write_basket > 0 {
                        let _ = file.read_basket(branch, 0);
                    }
                }
            }
        } else if hep_root::histogram::histogram_dimension(&key.class_name).is_some() {
            let _ = file.any_histogram(key);
        }
    }
}

#[test]
fn hostile_file_inputs_never_oom_or_panic() {
    const MIB: usize = 1 << 20;

    // --- 1. Audit A1: corrupted top-directory fNbytesKeys (~3.19 GiB) in RootFile::open ---
    {
        let mut bytes = fixture("histograms.root");
        let header = parse_header(&bytes).unwrap();
        let dir_start = (header.begin + header.nbytes_name as u64) as usize;
        // TDirectory: version(2), datime_c(4), datime_m(4), fNbytesKeys(4) at +10.
        put_u32(&mut bytes, dir_start + 10, 0xBE6D_F36D);
        let (res, peak, largest) = measure(|| RootFile::open(MemorySource(bytes)));
        let err = res.err();
        assert!(
            matches!(err, Some(Error::Format { .. })),
            "expected format error, got {err:?}"
        );
        assert!(
            largest < MIB && peak < 2 * MIB,
            "A1 allocated too much: peak={peak}, largest={largest}"
        );
    }

    // --- 2. Audit A2: corrupted header fNbytesInfo (~4.28 GiB) in streamer_infos ---
    {
        let mut bytes = fixture("roofit-6.38.root");
        // Small (32-bit) header layout:
        // magic(4) version(4) begin(4) end(4) seek_free(4) nbytes_free(4) nfree(4) nbytes_name(4)
        // units(1) compress(4) seek_info(4) nbytes_info(4) => fNbytesInfo is at offset 41.
        let header = parse_header(&bytes).unwrap();
        assert!(!header.large());
        put_u32(&mut bytes, 41, 0xFEFF_F609);
        let file = RootFile::open(MemorySource(bytes)).unwrap();
        let (res, peak, largest) = measure(|| file.streamer_infos());
        let err = res.err();
        assert!(
            matches!(err, Some(Error::Format { .. })),
            "expected format error, got {err:?}"
        );
        assert!(
            largest < MIB && peak < 2 * MIB,
            "A2 allocated too much: peak={peak}, largest={largest}"
        );
    }

    // --- 3. Audit A3: corrupted key fNbytes (2.15 GiB) in read_object ---
    {
        let bytes = fixture("histograms.root");
        let file = RootFile::open(MemorySource(bytes)).unwrap();
        let mut bad_key = file.keys()[0].clone();
        bad_key.nbytes = 0x7FFF_FFFF;
        let (res, peak, largest) = measure(|| file.read_object(&bad_key));
        let err = res.err();
        assert!(
            matches!(err, Some(Error::Format { .. })),
            "expected format error, got {err:?}"
        );
        assert!(
            largest < MIB && peak < 2 * MIB,
            "A3 allocated too much: peak={peak}, largest={largest}"
        );
    }

    // --- 4. Audit A5: corrupted basket byte count (2.15 GiB) in read_spans / read_ranges / read_range ---
    {
        let bytes = fixture("uproot_flat.root");
        let file = RootFile::open(MemorySource(bytes)).unwrap();
        let tree = file.tree("analysis").unwrap();
        let mut branch = tree.branches[0].clone();
        assert!(branch.write_basket > 0);
        branch.basket_bytes[0] = i32::MAX;
        let (res, peak, largest) = measure(|| file.read_range(&branch, 0, 1));
        let err = res.err();
        assert!(
            matches!(err, Some(Error::Format { .. })),
            "expected format error, got {err:?}"
        );
        assert!(
            largest < MIB && peak < 2 * MIB,
            "A5 read_range allocated too much: peak={peak}, largest={largest}"
        );

        // Direct ByteSource::read_ranges bounds check.
        let src = MemorySource(vec![0u8; 64]);
        let (res, peak, largest) = measure(|| src.read_ranges(&[(16, i32::MAX as usize)]));
        let err = res.err();
        assert!(
            matches!(err, Some(Error::Format { .. })),
            "expected format error, got {err:?}"
        );
        assert!(
            largest < MIB && peak < 2 * MIB,
            "A5 read_ranges allocated too much: peak={peak}, largest={largest}"
        );
    }

    // --- 5. Audit P1: TBasket fKeylen larger than raw basket buffer in parse_basket ---
    {
        let mut bytes = fixture("uproot_flat.root");
        let file = RootFile::open(MemorySource(bytes.clone())).unwrap();
        let tree = file.tree("analysis").unwrap();
        let branch = &tree.branches[0];
        let seek = branch.basket_seek[0] as usize;
        // TKey layout: fNbytes(4), fVersion(2), fObjlen(4), fDatime(4), fKeylen(2) at +14.
        put_u16(&mut bytes, seek + 14, u16::MAX);
        let mutated = RootFile::open(MemorySource(bytes)).unwrap();
        let tree = mutated.tree("analysis").unwrap();
        let res = mutated.read_basket(&tree.branches[0], 0);
        assert!(
            matches!(res, Err(Error::Format { .. })),
            "expected format error for oversized fKeylen, got {res:?}"
        );
    }

    // --- 6. Audit P2: corrupted fBasketEntry in bulk::read_range ---
    {
        let bytes = fixture("uproot_flat.root");
        let file = RootFile::open(MemorySource(bytes)).unwrap();
        let tree = file.tree("analysis").unwrap();
        let mut branch = tree.branches[0].clone();
        // Corrupt basket_entry so start index is huge (2^50) and end is larger, triggering take() mismatch.
        branch.entries = (1i64 << 50) + 100;
        branch.basket_entry[0] = 1i64 << 50;
        branch.basket_entry[1] = (1i64 << 50) + 100;
        let res = file.read_range(&branch, 0, 1);
        assert!(res.is_err());

        // Overlapping requested range where basket_entry[0] disagrees with basket nev_buf (from > to or to > nev_buf).
        let mut branch2 = tree.branches[0].clone();
        branch2.entries = 1_000_000;
        branch2.basket_entry[0] = 0;
        branch2.basket_entry[1] = 1_000_000;
        let res2 = file.read_range(&branch2, 999_000, 999_005);
        assert!(
            matches!(res2, Err(Error::Format { .. })),
            "expected format error for out-of-basket range, got {res2:?}"
        );

        // Huge negative/overflowing basket_entry[0].
        let mut branch3 = tree.branches[0].clone();
        branch3.basket_entry[0] = i64::MAX - 1;
        branch3.basket_entry[1] = i64::MAX;
        branch3.entries = i64::MAX;
        let res3 = file.read_range(&branch3, i64::MAX - 1, i64::MAX);
        assert!(res3.is_err());
    }

    // --- 7. ROOT signed fVersion = 0xFFC3EA00 (real CMS TH1D files) ---
    {
        let mut bytes = fixture("histograms.root");
        let orig = RootFile::open(MemorySource(bytes.clone())).unwrap();
        let orig_keys: Vec<String> = orig.keys().iter().map(|k| k.name.clone()).collect();
        let orig_hist = orig.histogram_at(&orig_keys[0]).unwrap();
        // Patch fVersion (bytes 4..8) to 0xFFC3EA00 (-3937792 as signed i32), matching real CMS datacard_{ele,mu}.root.
        put_u32(&mut bytes, 4, 0xFFC3_EA00);
        let opened = RootFile::open(MemorySource(bytes))
            .expect("signed negative fVersion must open as 32-bit header");
        assert!(
            !opened.header().large(),
            "negative signed fVersion must not be treated as a 64-bit large header"
        );
        assert_eq!(opened.header().version, 0xFFC3_EA00);
        let hist = opened.histogram_at(&orig_keys[0]).unwrap();
        assert_eq!(hist, orig_hist);
    }

    // --- 8. Extra edge cases caught during audit ---
    {
        // dir_start > file size must return Err, not underflow-panic in RootFile::open.
        let mut bytes = fixture("histograms.root");
        // fNbytesName is at offset 28 in a small header.
        put_u32(&mut bytes, 28, 0x7FFF_FFFF);
        assert!(matches!(
            RootFile::open(MemorySource(bytes)),
            Err(Error::Format { .. })
        ));

        // Cursor::skip overflow must return Err, not panic.
        let mut c = Cursor::new(&[1, 2, 3, 4], 0);
        c.skip(2).unwrap();
        assert!(matches!(c.skip(usize::MAX), Err(Error::Format { .. })));

        // source::joined with extreme u64 offsets must not overflow.
        let j = joined(&[(u64::MAX - 4, 100), (0, 10)], 8192);
        assert_eq!(j.len(), 2);

        // parse_key_list with absurd count n = u32::MAX must fail immediately with 0 huge alloc.
        let mut kl = vec![0u8; 40];
        put_u32(&mut kl, 0, 40); // nbytes
        put_u16(&mut kl, 4, 4); // version
        put_u32(&mut kl, 6, 4); // objlen
        put_u16(&mut kl, 14, 32); // keylen
        put_u32(&mut kl, 32, u32::MAX); // n keys
        let (res, peak, largest) = measure(|| parse_key_list(&kl, 0));
        assert!(matches!(res, Err(Error::Format { .. })));
        assert!(largest < MIB && peak < MIB);

        // feldman_cousins with NaN or negative total must return Err::Interval.
        assert!(matches!(
            feldman_cousins(f64::NAN, 0.0, 0.68),
            Err(Error::Interval(_))
        ));
        assert!(matches!(
            feldman_cousins(-5.0, 0.0, 0.68),
            Err(Error::Interval(_))
        ));
        assert!(matches!(
            feldman_cousins(f64::INFINITY, 0.0, 0.68),
            Err(Error::Interval(_))
        ));
    }

    // --- 8b. R1: Hostile TTree with fEntries = 1 << 45 in TreeChain must never OOM-abort ---
    {
        let sentinel: usize = 137;
        let mut opts = Options::default();
        opts.compression = Compression::None;
        let mut fw =
            FileWriter::new(std::io::Cursor::new(Vec::new()), "huge_entries.root", &opts).unwrap();
        fw.add_tree(
            "",
            &WriteTree::new(
                "Events",
                vec![
                    (
                        "label".into(),
                        Column::StdString(vec!["a".into(); sentinel]),
                    ),
                    (
                        "tags".into(),
                        Column::VectorString(vec![vec!["t".into()]; sentinel]),
                    ),
                ],
            ),
        )
        .unwrap();
        let mut bytes = fw.finish().unwrap().into_inner();
        let orig = RootFile::open(MemorySource(bytes.clone())).unwrap();
        let key = orig.key("Events").unwrap();
        let start = (key.seek_key + key.key_len as u64) as usize;
        let end = (key.seek_key + key.nbytes as u64) as usize;
        let needle = (sentinel as i64).to_be_bytes();
        let huge = (1i64 << 45).to_be_bytes();
        let mut patched_count = 0usize;
        let mut pos = start;
        while pos + 8 <= end {
            if bytes[pos..pos + 8] == needle {
                bytes[pos..pos + 8].copy_from_slice(&huge);
                patched_count += 1;
                pos += 8;
            } else {
                pos += 1;
            }
        }
        assert!(
            patched_count >= 2,
            "expected to patch tree + branch fEntries"
        );
        let chain = TreeChain::open(vec![MemorySource(bytes)], "Events").unwrap();
        assert_eq!(chain.entries(), 1i64 << 45);

        let (res_s, peak_s, largest_s) = measure(|| chain.read_strings("label", 0, 1i64 << 45));
        assert!(res_s.is_err(), "read_strings over huge fEntries must fail");
        assert!(
            peak_s < 2 * MIB && largest_s < MIB,
            "R1 read_strings: peak={peak_s}, largest={largest_s}"
        );

        let (res_sv, peak_sv, largest_sv) =
            measure(|| chain.read_string_vectors("tags", 0, 1i64 << 45));
        assert!(
            res_sv.is_err(),
            "read_string_vectors over huge fEntries must fail"
        );
        assert!(
            peak_sv < 2 * MIB && largest_sv < MIB,
            "R1 read_string_vectors: peak={peak_sv}, largest={largest_sv}"
        );

        let (res_o, peak_o, largest_o) =
            measure(|| chain.read_object_range("label", 0, 1i64 << 45));
        assert!(
            res_o.is_err(),
            "read_object_range over huge fEntries must fail"
        );
        assert!(
            peak_o < 2 * MIB && largest_o < MIB,
            "R1 read_object_range: peak={peak_o}, largest={largest_o}"
        );
    }

    // --- 9. Deterministic mutation sweep across real ROOT fixtures ---
    // Exercises header, directory, key list, streamer info, tree, branch, and basket bytes with hostile 32-bit values
    // and truncations: 0 panics, 0 hangs, and peak allocation strictly bounded.
    {
        let fixtures = [
            fixture("uproot_flat.root"),
            fixture("histograms.root"),
            fixture("embedded_basket.root"),
            fixture("roofit-6.38.root"),
        ];
        let patterns: &[u32] = &[
            0x7FFF_FFFF,
            0xFFFF_FFFF,
            0x4000_0000,
            0x8000_0000,
            0x0000_0000,
        ];
        let mut mutants = 0usize;
        for base in &fixtures {
            // Truncations across the first 512 bytes and strided through the file.
            for cut in (0..base.len().min(256))
                .step_by(7)
                .chain((256..base.len()).step_by(512))
            {
                let (_, _, largest) = measure(|| exercise_file(base[..cut].to_vec()));
                assert!(
                    largest < 32 * MIB,
                    "truncation {cut} allocated {largest} bytes"
                );
                mutants += 1;
            }
            // Hostile 4-byte overwrites in header + directory + strided across the whole file.
            let mut offsets: Vec<usize> = (0..base.len().saturating_sub(4).min(300))
                .step_by(3)
                .collect();
            offsets.extend((300..base.len().saturating_sub(4)).step_by(97));
            for off in offsets {
                for &pat in patterns {
                    let mut m = base.clone();
                    put_u32(&mut m, off, pat);
                    let (_, _, largest) = measure(|| exercise_file(m));
                    assert!(
                        largest < 32 * MIB,
                        "mutant at offset {off} pattern {pat:#x} allocated {largest} bytes"
                    );
                    mutants += 1;
                }
            }
        }
        assert!(
            mutants > 2000,
            "expected thorough mutation sweep, ran {mutants}"
        );
    }
}
