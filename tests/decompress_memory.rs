//! What decompressing may allocate, measured across all four ROOT codecs (`ZL`, `L4`, `ZS`, `XZ`):
//! for an object, what its blocks produce and not the length its key claims; a block claiming more
//! uncompressed bytes than remain of `object_len` is refused before allocating; each block decodes
//! directly into the output buffer without per-block temporary copies or `Vec` doubling; and for an
//! XZ block, the dictionary its stream declares (at most `XZ_DICTIONARY_LIMIT`), whatever the stream
//! would produce. One test, so that nothing else allocates while it measures.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use hep_root::decompress::{decompress, XZ_DICTIONARY_LIMIT};
use hep_root::rntuple::{
    FieldData, FieldSpec, RNTupleFileWriter, RNTupleSchema, RNTupleWriteOptions,
};
use hep_root::source::MemorySource;
use hep_root::write::Compression;
use hep_root::{columns::Kind, RootFile, Values};

/// The system allocator, counting the bytes held and the most ever held.
struct Counting;

static HELD: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

fn took(bytes: usize) {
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

/// The most bytes held at once while `run` runs, beyond those held when it starts.
fn most_held(run: impl FnOnce()) -> usize {
    let before = HELD.load(Relaxed);
    MOST.store(before, Relaxed);
    run();
    MOST.load(Relaxed) - before
}

/// A ROOT compression block: the two-letter algorithm, a method byte, the compressed and uncompressed sizes in three
/// bytes each, then the stream.
fn block_alg(alg: &[u8; 2], stream: &[u8], uncompressed: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 + stream.len());
    out.extend_from_slice(alg);
    out.push(0);
    out.extend_from_slice(&(stream.len() as u32).to_le_bytes()[..3]);
    out.extend_from_slice(&(uncompressed as u32).to_le_bytes()[..3]);
    out.extend_from_slice(stream);
    out
}

fn block(stream: &[u8], uncompressed: usize) -> Vec<u8> {
    block_alg(b"XZ", stream, uncompressed)
}

fn make_zlib_block(data: &[u8]) -> Vec<u8> {
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    enc.write_all(data).unwrap();
    block_alg(b"ZL", &enc.finish().unwrap(), data.len())
}

fn make_lz4_block(data: &[u8]) -> Vec<u8> {
    let comp = lz4_flex::block::compress(data);
    let mut payload = xxhash_rust::xxh64::xxh64(&comp, 0).to_be_bytes().to_vec();
    payload.extend_from_slice(&comp);
    block_alg(b"L4", &payload, data.len())
}

/// Produce a real single-block Zstd ROOT payload (`b"ZS"...`) using the crate's pure-Rust Zstd writer.
fn make_zstd_block(data: &[u8]) -> Vec<u8> {
    let schema = RNTupleSchema::new().field("b", FieldSpec::U8);
    let opts = RNTupleWriteOptions::default()
        .with_compression(Compression::Zstd(1))
        .with_page_size(data.len().max(64))
        .with_checksums(false);
    let mut w = RNTupleFileWriter::new(
        std::io::Cursor::new(Vec::new()),
        "zs.root",
        "nt",
        schema,
        opts,
    )
    .unwrap();
    let batch = vec![FieldData::Values(Values {
        kind: Kind::U8,
        bytes: data.to_vec(),
        counts: None,
    })];
    w.fill_batch(&batch).unwrap();
    let bytes = w.finish().unwrap().into_inner();
    let rf = RootFile::open(MemorySource(bytes.clone())).unwrap();
    let nt = rf.rntuple_at("nt").unwrap();
    let page = nt.clusters[0].pages(0)[0];
    let body = bytes
        [page.locator.offset as usize..(page.locator.offset + page.locator.size) as usize]
        .to_vec();
    assert_eq!(&body[0..2], b"ZS", "expected Zstd compressed page");
    body
}

#[test]
fn memory_follows_the_blocks_and_not_the_lengths_claimed() {
    const MIB: usize = 1 << 20;
    let plain = include_bytes!("vectors/block.bin");

    // --- 1. Hostile object_len = 100 whose block header claims uncompressed = 0xff_ffff (16 MiB) ---
    // Must be rejected BEFORE any reserve/resize (< 1 MiB allocated, NOT 16 MiB!) across all 4 codecs.
    let zl_small = make_zlib_block(plain);
    let l4_small = make_lz4_block(plain);
    let zs_raw = include_bytes!("vectors/block.zst");
    let xz_raw = include_bytes!("vectors/block-crc32.xz");
    for (name, bomb) in [
        ("ZL", block_alg(b"ZL", &zl_small[9..], 0xff_ffff)),
        ("L4", block_alg(b"L4", &l4_small[9..], 0xff_ffff)),
        ("ZS", block_alg(b"ZS", zs_raw, 0xff_ffff)),
        ("XZ", block_alg(b"XZ", xz_raw, 0xff_ffff)),
    ] {
        let held = most_held(|| {
            assert!(
                decompress(&bomb, 100).is_err(),
                "{name} oversized block must fail"
            )
        });
        assert!(
            held < MIB,
            "{name} held {held} bytes for object_len=100 claiming 16 MiB block"
        );
    }

    // --- 2. Hostile object_len = 2 GiB over one small block across all 4 codecs ---
    for (name, one, limit) in [
        ("ZL", zl_small.as_slice(), MIB),
        ("L4", l4_small.as_slice(), MIB),
        ("ZS", &block_alg(b"ZS", zs_raw, plain.len()), MIB),
        ("XZ", &block(xz_raw, plain.len()), 8 * MIB + MIB),
    ] {
        let held = most_held(|| {
            assert!(
                decompress(one, i32::MAX as usize).is_err(),
                "{name} 2 GiB key must fail"
            )
        });
        assert!(
            held < limit,
            "{name} held {held} bytes for a key that claims 2 GiB (limit {limit})"
        );
    }

    // --- 3. Direct-decode peak memory (no 2x Vec doubling, no per-block temp copy) for ZL, L4, ZS ---
    // A 2 MiB payload must peak well under 2 MiB + 1 MiB for ZL, L4, and multi-block ZS (small window),
    // and under 6 MiB for a single 2 MiB ZS frame (which needs a 2 MiB zstd history window in ruzstd,
    // vs ~9 MiB if read_to_end doubled a per-block temp buffer).
    let big: Vec<u8> = (0..(2 * MIB))
        .map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xff) as u8)
        .collect();
    let big_zl = make_zlib_block(&big);
    let big_l4 = make_lz4_block(&big);
    let big_zs_single = make_zstd_block(&big);
    let mut big_zs_multi = Vec::new();
    for chunk in big.chunks(256 * 1024) {
        big_zs_multi.extend_from_slice(&make_zstd_block(chunk));
    }
    for (name, body, limit) in [
        ("ZL", &big_zl, 2 * MIB + MIB),
        ("L4", &big_l4, 2 * MIB + MIB),
        ("ZS-multi", &big_zs_multi, 2 * MIB + MIB),
        ("ZS-single", &big_zs_single, 6 * MIB),
    ] {
        let held = most_held(|| {
            let out = decompress(body, big.len()).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(out, big, "{name} roundtrip mismatch");
        });
        assert!(
            held < limit,
            "{name} held {held} bytes to decode a 2 MiB payload (limit {limit})"
        );
    }

    // --- 4. XZ zero-bomb and dictionary limits ---
    // 64 MiB of zeros in 10 kB, declaring a dictionary of 8 MiB (tests/vectors/make_xz_vectors.py).
    let zeros = include_bytes!("vectors/zeros.xz");
    let dictionary = 8 * MIB;

    // In a block that says 100 bytes: the dictionary and little else.
    let small = block(zeros, 100);
    let held = most_held(|| assert!(decompress(&small, 100).is_err()));
    assert!(
        (dictionary..dictionary + MIB).contains(&held),
        "{held} bytes held for a block of 100 bytes"
    );

    // In a block that says the most a block can (16 MiB less one byte): direct decode into `out`
    // holds only ONE 16 MiB buffer plus the 8 MiB dictionary (not 2x 16 MiB!).
    let large = block(zeros, 0xff_ffff);
    let held = most_held(|| assert!(decompress(&large, 0xff_ffff).is_err()));
    assert!(
        held < 16 * MIB + dictionary + MIB,
        "{held} bytes held for a block of 16 MiB"
    );

    // A real block: its content (once) and the dictionary its stream declares (64 MiB, the limit).
    let real = block(include_bytes!("vectors/block.xz"), plain.len());
    let held = most_held(|| assert_eq!(decompress(&real, plain.len()).unwrap(), plain));
    assert!(
        (XZ_DICTIONARY_LIMIT..XZ_DICTIONARY_LIMIT + MIB).contains(&held),
        "{held} bytes held for a block of {} bytes",
        plain.len()
    );
}
