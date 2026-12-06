//! Hostile and adversarial input tests for all v0.5.0 readers and `FileUpdater`:
//! nested numeric vectors, strings / `TLeafC` / `vector<string>`, ROOT 5 trees, `Float16_t` / `Double32_t`,
//! generic streamed objects & new `TKey` analysis classes, chunked RNTuple blobs & `Structure::Streamer`,
//! and `FileUpdater` on corrupt/truncated files.
//!
//! Uses a counting global allocator (single test entry point so nothing allocates concurrently while measuring).

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use hep_root::analysis::{
    parse_matrix, parse_nd_histogram, parse_obj_string, parse_parameter, parse_sparse_histogram, parse_vector,
};
use hep_root::columns::{nested_vector_values, Kind};
use hep_root::float_pack::FloatPack;
use hep_root::graph::parse_graph2d;
use hep_root::members::{parse_object, StreamerTable};
use hep_root::profile::parse_profile3d;
use hep_root::rntuple::{open_with_anchor, read_field_from, Anchor};
use hep_root::source::MemorySource;
use hep_root::streamer_info::{stl, types, ElementKind, StreamerElement, StreamerInfo};
use hep_root::tree::parse_tree;
use hep_root::write::{FileUpdater, Options, Parameter};
use hep_root::{Error, RootFile};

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

fn record(version: u16, body: &[u8]) -> Vec<u8> {
    let mut out = (0x4000_0000u32 | (body.len() as u32 + 2)).to_be_bytes().to_vec();
    out.extend_from_slice(&version.to_be_bytes());
    out.extend_from_slice(body);
    out
}

fn tobject_bytes(uid: u32, bits: u32) -> Vec<u8> {
    let mut out = 1u16.to_be_bytes().to_vec();
    out.extend_from_slice(&uid.to_be_bytes());
    out.extend_from_slice(&bits.to_be_bytes());
    out
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/vectors/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

#[test]
fn hostile_v05_readers_and_updater_never_oom_or_panic() {
    const MIB: usize = 1 << 20;

    // 1. Nested numeric vectors: huge outer/inner counts, deep nesting > MAX_VECTOR_DEPTH, member-wise bit
    {
        // Claim 0x7FFF_FFFF outer elements in 10 bytes
        let mut bad = (0x4000_0000u32 | 6).to_be_bytes().to_vec();
        bad.extend_from_slice(&10u16.to_be_bytes());
        bad.extend_from_slice(&i32::MAX.to_be_bytes());
        let (res, peak, largest) = measure(|| nested_vector_values(Kind::F32, 2, &bad));
        assert!(res.is_err());
        assert!(peak < MIB && largest < MIB, "nested vec huge outer: peak={peak}, largest={largest}");

        // Claim 1 outer element holding i32::MAX inner elements
        let mut bad_inner = (0x4000_0000u32 | 10).to_be_bytes().to_vec();
        bad_inner.extend_from_slice(&10u16.to_be_bytes());
        bad_inner.extend_from_slice(&1i32.to_be_bytes());
        bad_inner.extend_from_slice(&i32::MAX.to_be_bytes());
        let (res, peak, largest) = measure(|| nested_vector_values(Kind::F64, 2, &bad_inner));
        assert!(res.is_err());
        assert!(peak < MIB && largest < MIB, "nested vec huge inner: peak={peak}, largest={largest}");

        // Depth exceeding MAX_VECTOR_DEPTH
        let (res, peak, _) = measure(|| nested_vector_values(Kind::I32, 100, &bad));
        assert!(matches!(res, Err(Error::Unsupported(_))));
        assert!(peak < MIB);

        // Member-wise bit set on nested vector
        let mut mw = (0x4000_0000u32 | 6).to_be_bytes().to_vec();
        mw.extend_from_slice(&(0x4000u16 | 10).to_be_bytes());
        mw.extend_from_slice(&0i32.to_be_bytes());
        assert!(matches!(nested_vector_values(Kind::F32, 2, &mw), Err(Error::Unsupported(_))));
    }

    // 2. Hostile Float16_t / Double32_t titles and truncated 3-byte inputs
    {
        for bad in [
            "[0, 0, 1]",
            "[0, 0, 33]",
            "[0, 0, -5]",
            "[10, 10, 12]",
            "[10, -10, 12]",
            "[nan, 1, 12]",
            "[-inf, inf, 12]",
            "[0, 10, 99999999999999999999]",
        ] {
            assert!(FloatPack::from_title(bad, false).is_err(), "{bad}");
            assert!(FloatPack::from_title(bad, true).is_err(), "{bad}");
        }
        let trunc = FloatPack::Truncated { bits: 12 };
        let mut out = Vec::new();
        assert!(trunc.decode_to_le(&[0x80, 0x28], false, &mut out).is_err());
        assert!(FloatPack::Range { min: -1.0, max: 1.0, bits: 12 }.decode_to_le(&[0, 1, 2], true, &mut out).is_err());
    }

    // 3. Hostile ROOT 5 TTree/TBranch versions & bogus fNClusterRange / fMaxBaskets
    {
        for bad_ver in [15u16, 21u16, 0u16, 999u16] {
            let bytes = record(bad_ver, &[0u8; 64]);
            let (res, peak, _) = measure(|| parse_tree(&bytes, 0));
            assert!(matches!(res, Err(Error::Unsupported(_))), "version {bad_ver}: {res:?}");
            assert!(peak < MIB);
        }
        // TTree v19 with huge fNClusterRange
        let mut body = Vec::new();
        // TNamed
        let mut tn = tobject_bytes(0, 0);
        tn.extend_from_slice(&[1, b't', 0]);
        body.extend_from_slice(&record(1, &tn));
        body.extend_from_slice(&record(2, &[0u8; 6])); // TAttLine
        body.extend_from_slice(&record(2, &[0u8; 4])); // TAttFill
        body.extend_from_slice(&record(2, &[0u8; 8])); // TAttMarker
        body.extend_from_slice(&[0u8; 40]); // 5 i64
        body.extend_from_slice(&1.0f64.to_be_bytes());
        body.extend_from_slice(&[0u8; 16]); // 4 i32
        body.extend_from_slice(&i32::MAX.to_be_bytes()); // fNClusterRange = i32::MAX
        body.extend_from_slice(&[0u8; 48]); // 6 i64
        body.push(1); // speedbump
        let bytes = record(19, &body);
        let (res, peak, largest) = measure(|| parse_tree(&bytes, 0));
        assert!(res.is_err());
        assert!(peak < MIB && largest < MIB, "huge fNClusterRange: peak={peak}, largest={largest}");
    }

    // 4. Hostile first-class analysis object parsers (TVectorT, TMatrixT, TMatrixTSym, TGraph2D, TProfile3D, THnSparse, THn, TParameter, TObjString)
    {
        // TVectorT<double> claiming 0x7FFF_FFFF rows
        let mut vbody = tobject_bytes(0, 0);
        vbody.extend_from_slice(&i32::MAX.to_be_bytes()); // fNrows
        vbody.extend_from_slice(&0i32.to_be_bytes()); // fRowLwb
        vbody.push(1); // present
        let vbytes = record(4, &vbody);
        let (res, peak, largest) = measure(|| parse_vector("TVectorT<double>", &vbytes, 0));
        assert!(res.is_err());
        assert!(peak < MIB && largest < MIB, "TVectorT OOM guard: peak={peak}, largest={largest}");

        // TMatrixT<double> with rows * cols overflow (100_000 x 100_000)
        let mut base = tobject_bytes(0, 0);
        base.extend_from_slice(&100_000i32.to_be_bytes()); // fNrows
        base.extend_from_slice(&100_000i32.to_be_bytes()); // fNcols
        base.extend_from_slice(&0i32.to_be_bytes());
        base.extend_from_slice(&0i32.to_be_bytes());
        base.extend_from_slice(&100_000i32.to_be_bytes()); // mismatched fNelems
        base.extend_from_slice(&0i32.to_be_bytes());
        base.extend_from_slice(&0.0f64.to_be_bytes());
        let mut mbody = record(5, &base);
        mbody.push(1);
        let mbytes = record(4, &mbody);
        let (res, peak, largest) = measure(|| parse_matrix("TMatrixT<double>", &mbytes, 0));
        assert!(res.is_err());
        assert!(peak < MIB && largest < MIB, "TMatrixT OOM guard: peak={peak}, largest={largest}");

        // TMatrixTSym<float> claiming huge rows
        let mut sym = tobject_bytes(0, 0);
        sym.extend_from_slice(&100_000i32.to_be_bytes());
        sym.extend_from_slice(&100_000i32.to_be_bytes());
        sym.extend_from_slice(&0i32.to_be_bytes());
        sym.extend_from_slice(&0i32.to_be_bytes());
        sym.extend_from_slice(&i32::MAX.to_be_bytes());
        sym.extend_from_slice(&0i32.to_be_bytes());
        sym.extend_from_slice(&0.0f32.to_be_bytes());
        let sym_bytes = record(5, &sym);
        let (res, peak, largest) = measure(|| parse_matrix("TMatrixTSym<float>", &sym_bytes, 0));
        assert!(res.is_err());
        assert!(peak < MIB && largest < MIB, "TMatrixTSym OOM guard: peak={peak}, largest={largest}");

        // TGraph2D claiming i32::MAX points
        let mut gbody = Vec::new();
        let mut tn = tobject_bytes(0, 0);
        tn.extend_from_slice(&[1, b'g', 0]);
        gbody.extend_from_slice(&record(1, &tn));
        gbody.extend_from_slice(&record(2, &[0u8; 6]));
        gbody.extend_from_slice(&record(2, &[0u8; 4]));
        gbody.extend_from_slice(&record(2, &[0u8; 8]));
        gbody.extend_from_slice(&i32::MAX.to_be_bytes()); // fNpoints
        gbody.extend_from_slice(&[0u8; 12]);
        gbody.push(1);
        let gbytes = record(1, &gbody);
        let (res, peak, largest) = measure(|| parse_graph2d("TGraph2D", &gbytes, 0));
        assert!(res.is_err());
        assert!(peak < MIB && largest < MIB, "TGraph2D OOM guard: peak={peak}, largest={largest}");

        // Bad versions & truncated payloads on TProfile3D, THnSparseD, THnD, TParameter, TObjString
        assert!(parse_profile3d("TProfile3D", &record(99, &[0u8; 16]), 0).is_err());
        assert!(parse_sparse_histogram("THnSparseT<TArrayD>", &record(99, &[0u8; 16]), 0).is_err());
        assert!(parse_nd_histogram("THnT<double>", &record(99, &[0u8; 16]), 0).is_err());
        assert!(parse_parameter("TParameter<double>", &record(99, &[0u8; 16]), 0).is_err());
        assert!(parse_obj_string("TObjString", &record(99, &[0u8; 16]), 0).is_err());

        // Hostile member-wise base-class memory bomb via public parse_object
        let el = |kind, name: &str, code, tname: &str| StreamerElement {
            kind,
            name: name.into(),
            title: String::new(),
            type_code: code,
            type_name: tname.into(),
            size: 0,
            array_length: 0,
            array_dim: 0,
            max_index: [0; 5],
            counter: None,
            base_version: None,
            stl: None,
        };
        let mut vec_el = el(ElementKind::Stl, "items", types::STL, "vector<Child>");
        vec_el.stl = Some((stl::VECTOR, types::OBJECT));
        let mut base_el = el(ElementKind::Base, "Base", types::BASE, "BASE");
        base_el.base_version = Some(1);
        let table = StreamerTable::new(&[
            StreamerInfo { class: "Holder".into(), version: 1, checksum: 0, elements: vec![vec_el] },
            StreamerInfo { class: "Base".into(), version: 1, checksum: 0, elements: vec![el(ElementKind::BasicType, "x", types::CHAR, "char")] },
            StreamerInfo { class: "Child".into(), version: 1, checksum: 0, elements: vec![base_el] },
        ]);
        // Claim 500_000 member-wise Child elements in a tiny buffer
        let n: u32 = 500_000;
        let mut mw_body = 1i16.to_be_bytes().to_vec();
        mw_body.extend_from_slice(&n.to_be_bytes());
        mw_body.extend(std::iter::repeat_n(1u8, 64)); // truncated payload
        let holder = record(1, &record(0x4000 | 9, &mw_body));
        let (res, peak, largest) = measure(|| parse_object(&table, "Holder", &holder, 0));
        assert!(res.is_err());
        assert!(peak < 2 * MIB && largest < 2 * MIB, "member-wise base bomb: peak={peak}, largest={largest}");
    }

    // 5. Hostile RNTuple chunked blobs & Structure::Streamer
    {
        let src = MemorySource(vec![0u8; 4096]);
        // max_key_size <= 8 with size > max_key_size
        for m in [1u64, 4, 8] {
            let anchor = Anchor {
                version: [1, 0, 1, 0],
                seek_header: 0,
                nbytes_header: 100,
                len_header: 100,
                seek_footer: 200,
                nbytes_footer: 100,
                len_footer: 100,
                max_key_size: m,
            };
            let (res, peak, largest) = measure(|| open_with_anchor(&src, anchor, "bad_m"));
            assert!(res.is_err(), "max_key_size={m} should fail");
            assert!(peak < MIB && largest < MIB);
        }
        // Huge nbytes_header (1 TiB) claiming chunking on tiny 4 KiB file
        let huge_anchor = Anchor {
            version: [1, 0, 1, 0],
            seek_header: 0,
            nbytes_header: 1 << 40,
            len_header: 1 << 40,
            seek_footer: 0,
            nbytes_footer: 64,
            len_footer: 64,
            max_key_size: 16,
        };
        let (res, peak, largest) = measure(|| open_with_anchor(&src, huge_anchor, "huge_chunk"));
        assert!(res.is_err());
        assert!(peak < MIB && largest < MIB, "huge chunked blob: peak={peak}, largest={largest}");

        // Corrupt extra_type_info / streamer entry bytes in rntuple_streamer.root
        let mut sbytes = fixture("rntuple_streamer.root");
        // Flip a byte inside the streamer page payload (offset 570)
        if sbytes.len() > 580 {
            sbytes[570] ^= 0xff;
            let (res, peak, _) = measure(|| -> hep_root::Result<()> {
                let f = RootFile::open(MemorySource(sbytes))?;
                let nt = f.rntuple_at("streamer")?;
                let _ = f.read_field(&nt, "obj", 0, nt.entries)?;
                Ok(())
            });
            assert!(res.is_err());
            assert!(peak < 4 * MIB);
        }

        // Corrupt chunk pointer in rntuple_chunked.root to point past EOF
        let mut cbytes = fixture("rntuple_chunked.root");
        // In rntuple_chunked.root, first chunk is at 4705..8801; last 8 bytes (8793..8801) hold chunk 1 offset (743)
        let tail = 4705 + 4088;
        cbytes[tail..tail + 8].copy_from_slice(&999_999_999u64.to_le_bytes());
        let (res, peak, _) = measure(|| -> hep_root::Result<()> {
            let f = RootFile::open(MemorySource(cbytes))?;
            let nt = f.rntuple_at("chunked")?;
            let _ = read_field_from(f.source(), &nt, "big", 0, 1)?;
            Ok(())
        });
        assert!(res.is_err());
        assert!(peak < 2 * MIB);
    }

    // 6. Hostile FileUpdater inputs: must fail cleanly WITHOUT mutating a single byte!
    {
        let cases: Vec<Vec<u8>> = vec![
            vec![],
            b"not a root file".to_vec(),
            b"root\0\0\0\0".to_vec(),
            {
                let mut b = fixture("histograms.root");
                b.truncate(120); // truncated past header
                b
            },
            {
                let mut b = fixture("histograms.root");
                // Corrupt fEND to exceed file length
                b[12..16].copy_from_slice(&0x7FFF_FFFFu32.to_be_bytes());
                b
            },
            {
                let mut b = fixture("histograms.root");
                // Corrupt fNbytesFree to huge value
                b[20..24].copy_from_slice(&0x7FFF_FFFFu32.to_be_bytes());
                b
            },
            {
                let mut b = fixture("histograms.root");
                // Corrupt fNbytesInfo to huge value
                b[41..45].copy_from_slice(&0x7FFF_FFFFu32.to_be_bytes());
                b
            },
        ];
        for (i, original) in cases.into_iter().enumerate() {
            let buf = original.clone();
            let (res, peak, largest) = measure(|| {
                let mut cur = Cursor::new(buf);
                let out = FileUpdater::new(&mut cur, &Options::default()).and_then(|mut u| {
                    u.add_parameter("", &Parameter::i32("p", 1))?;
                    u.finish()
                });
                (out.is_err(), cur.into_inner())
            });
            assert!(res.0, "hostile FileUpdater case {i} unexpectedly succeeded");
            assert_eq!(res.1, original, "hostile FileUpdater case {i} mutated input bytes on failure");
            assert!(peak < 4 * MIB && largest < 2 * MIB, "hostile FileUpdater case {i}: peak={peak}, largest={largest}");
        }
    }
}
