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
    parse_matrix, parse_nd_histogram, parse_obj_string, parse_parameter, parse_sparse_histogram,
    parse_vector, ParameterValue, MAX_SPARSE_AXIS_BINS,
};
use hep_root::columns::{nested_vector_values, Kind};
use hep_root::float_pack::FloatPack;
use hep_root::graph::parse_graph2d;
use hep_root::histogram::{parse_histogram1d, parse_histogram2d, MAX_UNUSED_AXIS_BINS};
use hep_root::members::{parse_object, StreamerTable};
use hep_root::profile::{parse_profile, parse_profile2d, parse_profile3d};
use hep_root::rntuple::{open_with_anchor, read_field_from, Anchor};
use hep_root::source::MemorySource;
use hep_root::streamer_info::{stl, types, ElementKind, StreamerElement, StreamerInfo};
use hep_root::tree::{parse_tree, UnreadBranch};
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
    let mut out = (0x4000_0000u32 | (body.len() as u32 + 2))
        .to_be_bytes()
        .to_vec();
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
    std::fs::read(format!(
        "{}/tests/vectors/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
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
        assert!(
            peak < MIB && largest < MIB,
            "nested vec huge outer: peak={peak}, largest={largest}"
        );

        // Claim 1 outer element holding i32::MAX inner elements
        let mut bad_inner = (0x4000_0000u32 | 10).to_be_bytes().to_vec();
        bad_inner.extend_from_slice(&10u16.to_be_bytes());
        bad_inner.extend_from_slice(&1i32.to_be_bytes());
        bad_inner.extend_from_slice(&i32::MAX.to_be_bytes());
        let (res, peak, largest) = measure(|| nested_vector_values(Kind::F64, 2, &bad_inner));
        assert!(res.is_err());
        assert!(
            peak < MIB && largest < MIB,
            "nested vec huge inner: peak={peak}, largest={largest}"
        );

        // Depth exceeding MAX_VECTOR_DEPTH
        let (res, peak, _) = measure(|| nested_vector_values(Kind::I32, 100, &bad));
        assert!(matches!(res, Err(Error::Unsupported(_))));
        assert!(peak < MIB);

        // Member-wise bit set on nested vector
        let mut mw = (0x4000_0000u32 | 6).to_be_bytes().to_vec();
        mw.extend_from_slice(&(0x4000u16 | 10).to_be_bytes());
        mw.extend_from_slice(&0i32.to_be_bytes());
        assert!(matches!(
            nested_vector_values(Kind::F32, 2, &mw),
            Err(Error::Unsupported(_))
        ));
    }

    // 2. Hostile Float16_t / Double32_t titles, recursive-expression bombs, and invalid pack params
    {
        // ROOT's TStreamerElement::GetRange rejects non-finite bounds, f64 span overflow, and invalid truncated bit counts.
        for bad in [
            "[-1e308, 1e308, 16]",
            "[nan, 1, 12]",
            "[-inf, inf, 12]",
            "[0, inf, 8]",
            "[-5, -5]",
            "[15, 15]",
            "[23, 23]",
        ] {
            assert!(FloatPack::from_title(bad, false).is_err(), "{bad}");
            assert!(FloatPack::from_title(bad, true).is_err(), "{bad}");
        }
        // ROOT resets out-of-range nbits (0, 1, 33, -5, huge integer) to 32 rather than crashing or looping.
        assert_eq!(
            FloatPack::from_title("[0, 0, 1]", false).unwrap(),
            FloatPack::PlainF32
        );
        assert_eq!(
            FloatPack::from_title("[0, 0, 1]", true).unwrap(),
            FloatPack::Truncated { bits: 12 }
        );
        assert_eq!(
            FloatPack::from_title("[0, 10, 99999999999999999999]", false).unwrap(),
            FloatPack::Range {
                min: 0.0,
                max: 10.0,
                bits: 32
            }
        );
        // Deeply repeated arithmetic operators must never recurse or overflow the stack in debug builds.
        let bomb = format!("[0, {}1, 12]", "1*".repeat(50_000));
        let (res, peak, _) = measure(|| FloatPack::from_title(&bomb, false));
        assert_eq!(
            res.unwrap(),
            FloatPack::Range {
                min: 0.0,
                max: 1.0,
                bits: 12
            }
        );
        assert!(peak < MIB);

        let trunc = FloatPack::Truncated { bits: 12 };
        let mut out = Vec::new();
        assert!(trunc.decode_to_le(&[0x80, 0x28], false, &mut out).is_err());
        assert!(FloatPack::Range {
            min: -1.0,
            max: 1.0,
            bits: 12
        }
        .decode_to_le(&[0, 1, 2], true, &mut out)
        .is_err());
        // Direct invalid Truncated bits >= 23 must return Err rather than shift-panicking in debug builds.
        assert!(FloatPack::Truncated { bits: 23 }
            .decode_to_le(&[0, 0, 0], false, &mut out)
            .is_err());
        assert!(FloatPack::Truncated { bits: 32 }
            .decode_f64(&[0, 0, 0])
            .is_err());
    }

    // 3. Hostile ROOT 5 TTree/TBranch versions & bogus fNClusterRange / fMaxBaskets
    {
        for bad_ver in [15u16, 21u16, 0u16, 999u16] {
            let bytes = record(bad_ver, &[0u8; 64]);
            let (res, peak, _) = measure(|| parse_tree(&bytes, 0));
            assert!(
                matches!(res, Err(Error::Unsupported(_))),
                "version {bad_ver}: {res:?}"
            );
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
        assert!(
            peak < MIB && largest < MIB,
            "huge fNClusterRange: peak={peak}, largest={largest}"
        );

        // R9 + F1-tree: TTree v19 retaining fAutoFlush / fClusterRangeEnd / fClusterSize and surfacing unread branch classes
        let make_tstring = |s: &str| -> Vec<u8> {
            let mut v = vec![s.len() as u8];
            v.extend_from_slice(s.as_bytes());
            v
        };
        let make_tnamed = |name: &str, title: &str| -> Vec<u8> {
            let mut b = tobject_bytes(0, 0);
            b.extend_from_slice(&make_tstring(name));
            b.extend_from_slice(&make_tstring(title));
            record(1, &b)
        };
        let make_obj_any = |class: &str, payload: &[u8]| -> Vec<u8> {
            let mut inner = 0xFFFF_FFFFu32.to_be_bytes().to_vec();
            inner.extend_from_slice(class.as_bytes());
            inner.push(0);
            inner.extend_from_slice(payload);
            let mut out = (0x4000_0000u32 | inner.len() as u32).to_be_bytes().to_vec();
            out.extend_from_slice(&inner);
            out
        };
        let make_unread_tbranch = |class: &str, name: &str| -> Vec<u8> {
            let base = record(13, &make_tnamed(name, name));
            let outer = record(1, &base);
            make_obj_any(class, &outer)
        };
        let mut t19 = Vec::new();
        t19.extend_from_slice(&make_tnamed("T", "title"));
        t19.extend_from_slice(&record(2, &[0u8; 6])); // TAttLine
        t19.extend_from_slice(&record(2, &[0u8; 4])); // TAttFill
        t19.extend_from_slice(&record(2, &[0u8; 8])); // TAttMarker
        t19.extend_from_slice(&42i64.to_be_bytes()); // fEntries
        t19.extend_from_slice(&[0u8; 32]); // fTotBytes, fZipBytes, fSavedBytes, fFlushedBytes
        t19.extend_from_slice(&1.0f64.to_be_bytes()); // fWeight
        t19.extend_from_slice(&[0u8; 16]); // timer, scan, update, default_entry_offset_len
        t19.extend_from_slice(&2i32.to_be_bytes()); // fNClusterRange = 2
        t19.extend_from_slice(&[0u8; 32]); // max_entries, max_entry_loop, max_virtual_size, auto_save
        t19.extend_from_slice(&(-30_000_000i64).to_be_bytes()); // fAutoFlush
        t19.extend_from_slice(&1_000_000i64.to_be_bytes()); // fEstimate
        t19.push(1); // has cluster_range_end
        t19.extend_from_slice(&100i64.to_be_bytes());
        t19.extend_from_slice(&500i64.to_be_bytes());
        t19.push(1); // has cluster_size
        t19.extend_from_slice(&50i64.to_be_bytes());
        t19.extend_from_slice(&200i64.to_be_bytes());
        // fBranches TObjArray v3 containing 4 unsupported branch subclasses
        let mut arr = tobject_bytes(0, 0);
        arr.extend_from_slice(&make_tstring(""));
        arr.extend_from_slice(&4i32.to_be_bytes());
        arr.extend_from_slice(&0i32.to_be_bytes());
        arr.extend_from_slice(&make_unread_tbranch("TBranchObject", "obj_br"));
        arr.extend_from_slice(&make_unread_tbranch("TBranchSTL", "stl_br"));
        arr.extend_from_slice(&make_unread_tbranch("TBranchClones", "clones_br"));
        arr.extend_from_slice(&make_unread_tbranch("TBranchRef", "ref_br"));
        t19.extend_from_slice(&record(3, &arr));
        let tree_bytes = record(19, &t19);
        let parsed = parse_tree(&tree_bytes, 0).unwrap();
        assert_eq!(parsed.auto_flush, -30_000_000);
        assert_eq!(parsed.cluster_range_end, vec![100, 500]);
        assert_eq!(parsed.cluster_size, vec![50, 200]);
        assert_eq!(
            parsed.unread_branches,
            vec![
                UnreadBranch {
                    name: "obj_br".into(),
                    class_name: "TBranchObject".into(),
                    reason: "branch class TBranchObject is not supported (only TBranch and TBranchElement are read)".into(),
                },
                UnreadBranch {
                    name: "stl_br".into(),
                    class_name: "TBranchSTL".into(),
                    reason: "branch class TBranchSTL is not supported (only TBranch and TBranchElement are read)".into(),
                },
                UnreadBranch {
                    name: "clones_br".into(),
                    class_name: "TBranchClones".into(),
                    reason: "branch class TBranchClones is not supported (only TBranch and TBranchElement are read)".into(),
                },
                UnreadBranch {
                    name: "ref_br".into(),
                    class_name: "TBranchRef".into(),
                    reason: "branch class TBranchRef is not supported (only TBranch and TBranchElement are read)".into(),
                },
            ]
        );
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
        assert!(
            peak < MIB && largest < MIB,
            "TVectorT OOM guard: peak={peak}, largest={largest}"
        );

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
        assert!(
            peak < MIB && largest < MIB,
            "TMatrixT OOM guard: peak={peak}, largest={largest}"
        );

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
        assert!(
            peak < MIB && largest < MIB,
            "TMatrixTSym OOM guard: peak={peak}, largest={largest}"
        );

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
        assert!(
            peak < MIB && largest < MIB,
            "TGraph2D OOM guard: peak={peak}, largest={largest}"
        );

        // Bad versions & truncated payloads on TProfile3D, THnSparseD, THnD, TParameter, TObjString
        assert!(parse_profile3d("TProfile3D", &record(99, &[0u8; 16]), 0).is_err());
        assert!(parse_sparse_histogram("THnSparseT<TArrayD>", &record(99, &[0u8; 16]), 0).is_err());
        assert!(parse_nd_histogram("THnT<double>", &record(99, &[0u8; 16]), 0).is_err());
        assert!(parse_parameter("TParameter<double>", &record(99, &[0u8; 16]), 0).is_err());
        assert!(parse_obj_string("TObjString", &record(99, &[0u8; 16]), 0).is_err());

        // C5-read: TParameter<T> preserves TObject::fBits (including merge-mode bits 19..=22)
        {
            let expected_bits: u32 = 0x0320_0000;
            let mut pbody = tobject_bytes(0, expected_bits);
            pbody.extend_from_slice(&[1, b'p']);
            pbody.extend_from_slice(&42.5f64.to_be_bytes());
            let pbytes = record(2, &pbody);
            let param = parse_parameter("TParameter<double>", &pbytes, 0).unwrap();
            assert_eq!(param.name, "p");
            assert_eq!(param.value, ParameterValue::Float(42.5));
            assert_eq!(param.bits, expected_bits);
        }

        // R11 + R11b: hostile uniform TAxis::fNbins = i32::MAX on unused TH1/TH2/TProfile/TProfile2D axes
        // and on empty THnSparse / unfilled THn must be rejected with bounded memory (no 16 GiB OOM in bin_edges).
        {
            let make_taxis = |name: &str, nbins: i32| -> Vec<u8> {
                let mut tn = tobject_bytes(0, 0);
                tn.push(name.len() as u8);
                tn.extend_from_slice(name.as_bytes());
                tn.push(0);
                let mut ax = record(1, &tn);
                // TAttAxis v4: i32 + 3*i16 + 5*f32 + 2*i16 = 34 bytes
                ax.extend_from_slice(&record(4, &[0u8; 34]));
                ax.extend_from_slice(&nbins.to_be_bytes());
                ax.extend_from_slice(&0.0f64.to_be_bytes());
                ax.extend_from_slice(&1.0f64.to_be_bytes());
                ax.extend_from_slice(&0i32.to_be_bytes()); // empty fXbins
                ax.extend_from_slice(&0i32.to_be_bytes()); // fFirst
                ax.extend_from_slice(&0i32.to_be_bytes()); // fLast
                ax.extend_from_slice(&0u16.to_be_bytes()); // fBits2
                ax.push(0); // fTimeDisplay
                ax.push(0); // empty fTimeFormat
                ax.extend_from_slice(&0u32.to_be_bytes()); // null fLabels
                ax.extend_from_slice(&0u32.to_be_bytes()); // null fModLabs
                record(10, &ax)
            };
            let make_th1_record = |cells: i32, nx: i32, ny: i32, nz: i32| -> Vec<u8> {
                let mut tn = tobject_bytes(0, 0);
                tn.extend_from_slice(&[1, b'h', 0]);
                let mut body = record(1, &tn);
                body.extend_from_slice(&record(2, &[0u8; 6])); // TAttLine
                body.extend_from_slice(&record(2, &[0u8; 4])); // TAttFill
                body.extend_from_slice(&record(2, &[0u8; 8])); // TAttMarker
                body.extend_from_slice(&cells.to_be_bytes());
                body.extend_from_slice(&make_taxis("xaxis", nx));
                body.extend_from_slice(&make_taxis("yaxis", ny));
                body.extend_from_slice(&make_taxis("zaxis", nz));
                body.extend_from_slice(&[0u8; 4]); // fBarOffset, fBarWidth
                body.extend_from_slice(&[0u8; 64]); // entries, 4 stats, max, min, norm
                body.extend_from_slice(&0i32.to_be_bytes()); // fContour
                body.extend_from_slice(&0i32.to_be_bytes()); // fSumw2
                body.push(0); // fOption
                body.extend_from_slice(&record(5, &{
                    let mut fl = tobject_bytes(0, 0);
                    fl.push(0);
                    fl.extend_from_slice(&0i32.to_be_bytes());
                    fl
                })); // fFunctions
                body.extend_from_slice(&0i32.to_be_bytes()); // fBufferSize
                body.push(0); // null fBuffer
                body.extend_from_slice(&0i32.to_be_bytes()); // fBinStatErrOpt
                body.extend_from_slice(&0i32.to_be_bytes()); // fStatOverflows
                record(8, &body)
            };

            // 1D TH1D with unused y-axis fNbins = i32::MAX (and MAX_UNUSED_AXIS_BINS + 1)
            for bad_y in [i32::MAX, (MAX_UNUSED_AXIS_BINS + 1) as i32] {
                let mut h1 = make_th1_record(3, 1, bad_y, 1);
                h1.extend_from_slice(&3i32.to_be_bytes());
                h1.extend_from_slice(&[0u8; 24]);
                let raw = record(3, &h1);
                let (res, peak, largest) = measure(|| parse_histogram1d("TH1D", &raw, 0));
                assert!(res.is_err(), "TH1D unused y-axis {bad_y} should fail");
                assert!(
                    peak < MIB && largest < MIB,
                    "TH1D unused axis OOM: peak={peak}, largest={largest}"
                );

                // TProfile wrapping the same hostile TH1D base
                let mut prof = raw.clone();
                prof.extend_from_slice(&3i32.to_be_bytes());
                prof.extend_from_slice(&[0u8; 24]); // fBinEntries
                prof.extend_from_slice(&0i32.to_be_bytes()); // fErrorMode
                prof.extend_from_slice(&[0u8; 32]); // ymin, ymax, tsumwy, tsumwy2
                prof.extend_from_slice(&0i32.to_be_bytes()); // fBinSumw2
                let prof_raw = record(7, &prof);
                let (res, peak, largest) = measure(|| parse_profile("TProfile", &prof_raw, 0));
                assert!(res.is_err(), "TProfile unused y-axis {bad_y} should fail");
                assert!(peak < MIB && largest < MIB);
            }

            // 2D TH2D & TProfile2D with unused z-axis fNbins = i32::MAX
            {
                let mut th2 = make_th1_record(9, 1, 1, i32::MAX);
                th2.extend_from_slice(&[0u8; 32]); // scalefactor + 3 sums
                let mut h2 = record(5, &th2);
                h2.extend_from_slice(&9i32.to_be_bytes());
                h2.extend_from_slice(&[0u8; 72]);
                let raw2 = record(4, &h2);
                let (res, peak, largest) = measure(|| parse_histogram2d("TH2D", &raw2, 0));
                assert!(res.is_err(), "TH2D unused z-axis i32::MAX should fail");
                assert!(peak < MIB && largest < MIB);

                let mut prof2 = raw2.clone();
                prof2.extend_from_slice(&9i32.to_be_bytes());
                prof2.extend_from_slice(&[0u8; 72]);
                prof2.extend_from_slice(&0i32.to_be_bytes());
                prof2.extend_from_slice(&[0u8; 32]);
                prof2.extend_from_slice(&0i32.to_be_bytes());
                let prof2_raw = record(8, &prof2);
                let (res, peak, largest) = measure(|| parse_profile2d("TProfile2D", &prof2_raw, 0));
                assert!(
                    res.is_err(),
                    "TProfile2D unused z-axis i32::MAX should fail"
                );
                assert!(peak < MIB && largest < MIB);
            }

            // Empty THnSparseD and unfilled THnD with uniform axis fNbins = i32::MAX / MAX_SPARSE_AXIS_BINS + 1
            let make_thn_base = |nbins: i32| -> Vec<u8> {
                let mut tn = tobject_bytes(0, 0);
                tn.extend_from_slice(&[2, b'h', b'n', 0]);
                let mut base = record(1, &tn);
                base.extend_from_slice(&1i32.to_be_bytes()); // fNdimensions = 1
                                                             // fAxes TObjArray v3 with 1 TAxis*
                let mut ax_ptr_inner = 0xFFFF_FFFFu32.to_be_bytes().to_vec();
                ax_ptr_inner.extend_from_slice(b"TAxis\0");
                ax_ptr_inner.extend_from_slice(&make_taxis("axis0", nbins));
                let mut ax_ptr = (0x4000_0000u32 | ax_ptr_inner.len() as u32)
                    .to_be_bytes()
                    .to_vec();
                ax_ptr.extend_from_slice(&ax_ptr_inner);
                let mut arr = tobject_bytes(0, 0);
                arr.push(0); // name
                arr.extend_from_slice(&1i32.to_be_bytes()); // naxes = 1
                arr.extend_from_slice(&0i32.to_be_bytes()); // lower_bound
                arr.extend_from_slice(&ax_ptr);
                base.extend_from_slice(&record(3, &arr));
                base.extend_from_slice(&[0u8; 24]); // entries, tsumw, tsumw2
                base.extend_from_slice(&0i32.to_be_bytes()); // fTsumwx
                base.extend_from_slice(&0i32.to_be_bytes()); // fTsumwx2
                record(1, &base)
            };
            for bad_nbins in [i32::MAX, (MAX_SPARSE_AXIS_BINS + 1) as i32] {
                // Hostile empty THnSparseT<TArrayD>
                let mut sparse_body = make_thn_base(bad_nbins);
                sparse_body.extend_from_slice(&1024i32.to_be_bytes()); // fChunkSize
                sparse_body.extend_from_slice(&0i64.to_be_bytes()); // fFilledBins = 0
                let mut chunks_arr = tobject_bytes(0, 0);
                chunks_arr.push(0);
                chunks_arr.extend_from_slice(&0i32.to_be_bytes());
                chunks_arr.extend_from_slice(&0i32.to_be_bytes());
                sparse_body.extend_from_slice(&record(3, &chunks_arr));
                let sparse_raw = record(1, &record(3, &sparse_body));
                let (res, peak, largest) =
                    measure(|| parse_sparse_histogram("THnSparseT<TArrayD>", &sparse_raw, 0));
                assert!(
                    res.is_err(),
                    "empty THnSparseD with fNbins={bad_nbins} should fail"
                );
                assert!(
                    peak < MIB && largest < MIB,
                    "THnSparseD OOM: peak={peak}, largest={largest}"
                );

                // Hostile unfilled THnT<double>
                let empty_stl_vec = record(10, &0i32.to_be_bytes());
                let mut tnd_base = tobject_bytes(0, 0);
                tnd_base.extend_from_slice(&empty_stl_vec);
                let mut empty_nd_arr = record(2, &tnd_base);
                empty_nd_arr.extend_from_slice(&empty_stl_vec);
                let empty_nd_arr = record(2, &empty_nd_arr);
                let mut thn_body = make_thn_base(bad_nbins);
                thn_body.extend_from_slice(&empty_nd_arr); // fSumw2
                let mut outer_thn = record(1, &thn_body);
                outer_thn.extend_from_slice(&empty_nd_arr); // fArray
                let thn_raw = record(1, &outer_thn);
                let (res, peak, largest) =
                    measure(|| parse_nd_histogram("THnT<double>", &thn_raw, 0));
                assert!(
                    res.is_err(),
                    "unfilled THnD with fNbins={bad_nbins} should fail"
                );
                assert!(
                    peak < MIB && largest < MIB,
                    "THnD OOM: peak={peak}, largest={largest}"
                );
            }
        }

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
            StreamerInfo {
                class: "Holder".into(),
                version: 1,
                checksum: 0,
                elements: vec![vec_el],
            },
            StreamerInfo {
                class: "Base".into(),
                version: 1,
                checksum: 0,
                elements: vec![el(ElementKind::BasicType, "x", types::CHAR, "char")],
            },
            StreamerInfo {
                class: "Child".into(),
                version: 1,
                checksum: 0,
                elements: vec![base_el],
            },
        ]);
        // Claim 500_000 member-wise Child elements in a tiny buffer
        let n: u32 = 500_000;
        let mut mw_body = 1i16.to_be_bytes().to_vec();
        mw_body.extend_from_slice(&n.to_be_bytes());
        mw_body.extend(std::iter::repeat_n(1u8, 64)); // truncated payload
        let holder = record(1, &record(0x4000 | 9, &mw_body));
        let (res, peak, largest) = measure(|| parse_object(&table, "Holder", &holder, 0));
        assert!(res.is_err());
        assert!(
            peak < 2 * MIB && largest < 2 * MIB,
            "member-wise base bomb: peak={peak}, largest={largest}"
        );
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
        assert!(
            peak < MIB && largest < MIB,
            "huge chunked blob: peak={peak}, largest={largest}"
        );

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
            assert_eq!(
                res.1, original,
                "hostile FileUpdater case {i} mutated input bytes on failure"
            );
            assert!(
                peak < 4 * MIB && largest < 2 * MIB,
                "hostile FileUpdater case {i}: peak={peak}, largest={largest}"
            );
        }
    }
}
