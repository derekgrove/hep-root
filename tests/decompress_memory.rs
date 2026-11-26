//! What decompressing may allocate, measured: for an object, what its blocks produce and not the length its key
//! claims; for an XZ block, the bytes its block header says it holds (less than 16 MiB) and the dictionary its stream
//! declares (at most `XZ_DICTIONARY_LIMIT`), whatever the stream would produce. One test, so that nothing else
//! allocates while it measures.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use hep_root::decompress::{decompress, XZ_DICTIONARY_LIMIT};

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
fn block(stream: &[u8], uncompressed: usize) -> Vec<u8> {
    let mut out = b"XZ\0".to_vec();
    out.extend_from_slice(&(stream.len() as u32).to_le_bytes()[..3]);
    out.extend_from_slice(&(uncompressed as u32).to_le_bytes()[..3]);
    out.extend_from_slice(stream);
    out
}

#[test]
fn memory_follows_the_blocks_and_not_the_lengths_claimed() {
    const MIB: usize = 1 << 20;
    // A key that claims 2 GiB over a body of one small block: one block's worth is reserved, no more.
    let plain = include_bytes!("vectors/block.bin");
    let one = block(include_bytes!("vectors/block-crc32.xz"), plain.len());
    let held = most_held(|| assert!(decompress(&one, i32::MAX as usize).is_err()));
    assert!(held < 16 * MIB + 8 * MIB + MIB, "{held} bytes held for a key that claims 2 GiB");

    // 64 MiB of zeros in 10 kB, declaring a dictionary of 8 MiB (tests/vectors/make_xz_vectors.py).
    let zeros = include_bytes!("vectors/zeros.xz");
    let dictionary = 8 * MIB;

    // In a block that says 100 bytes: the dictionary and little else.
    let small = block(zeros, 100);
    let held = most_held(|| assert!(decompress(&small, 100).is_err()));
    assert!((dictionary..dictionary + MIB).contains(&held), "{held} bytes held for a block of 100 bytes");

    // In a block that says the most a block can (16 MiB less one byte): that, twice (the block's bytes, and the
    // object they are appended to), and the dictionary.
    let large = block(zeros, 0xff_ffff);
    let held = most_held(|| assert!(decompress(&large, 0xff_ffff).is_err()));
    assert!(held < 2 * 16 * MIB + dictionary + MIB, "{held} bytes held for a block of 16 MiB");

    // A real block: its content, twice, and the dictionary its stream declares (64 MiB, the limit).
    let real = block(include_bytes!("vectors/block.xz"), plain.len());
    let held = most_held(|| assert_eq!(decompress(&real, plain.len()).unwrap(), plain));
    assert!((XZ_DICTIONARY_LIMIT..XZ_DICTIONARY_LIMIT + MIB).contains(&held), "{held} bytes held for a block of {} bytes", plain.len());
}
