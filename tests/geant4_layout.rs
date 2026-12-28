//! The layout Geant4's own ROOT writer (`tools::wroot`, `source/externals/g4tools/include/tools/wroot/streamers` in
//! Geant4) gives histograms and profiles, built at test time from records of `objects.root` (ROOT 6.38). What
//! `tools::wroot` does differently from ROOT:
//!
//! - the records of the histogram classes (`TH1D` and the other kinds, `TH1`, `TH2`, `TH3`, `TProfile`,
//!   `TProfile2D`) are written with `buffer::write_version(short)`: a version and no byte count;
//! - those versions are ROOT 3's: `TH1F`/`TH1D` 1, `TH2F`/`TH2D`/`TH3F`/`TH3D` 3, `TH1` 3, `TH2` 3, `TH3` 4,
//!   `TProfile` 4, `TProfile2D` 5;
//! - `TH1` version 3 ends with `fFunctions` (always an empty `TList`): no `fBufferSize`, `fBuffer`, `fBinStatErrOpt`
//!   or `fStatOverflows`;
//! - each `TAxis` is version 6 (with a byte count), which ends with `fFirst`, `fLast`, `fTimeDisplay` and
//!   `fTimeFormat`: no `fBits2`, `fLabels` or `fModLabs`;
//! - `TProfile` 4 and `TProfile2D` 5 end with `fTsumwy`, `fTsumwy2` (`fTsumwz`, `fTsumwz2`): no `fBinSumw2`.
//!
//! The members that are kept are written as ROOT writes them, so each rewritten record must read as the original
//! does, without bin labels (which `TAxis` 6 cannot hold) and with the `Normal` bin error option (which `TH1` 3
//! cannot change). The Geant4-written public files `uproot-from-geant4.root` and `uproot-issue-250.root` were
//! compared with ROOT and uproot outside the repository (see `tests/vectors/README.md`).

use hep_root::histogram::{parse_histogram, AnyHistogram};
use hep_root::profile::{parse_profile, parse_profile2d};
use hep_root::{BinErrorOption, Error, LocalFile, RootFile};

const BYTE_COUNT: u32 = 0x4000_0000;

fn object(path: &str) -> (String, Vec<u8>, u64) {
    let file = RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/objects.root"
        ))
        .unwrap(),
    )
    .unwrap();
    let key = file.key_at(path).unwrap();
    let (bytes, origin) = file.read_object(&key).unwrap();
    (key.class_name, bytes, origin)
}

fn u32_at(data: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(data[at..at + 4].try_into().unwrap())
}

/// The record at `at`: (version, start of its body, end).
fn header(data: &[u8], at: usize) -> (u16, usize, usize) {
    let count = u32_at(data, at);
    assert!(count & BYTE_COUNT != 0, "no byte count at {at}");
    (
        u16::from_be_bytes([data[at + 4], data[at + 5]]),
        at + 6,
        at + 4 + (count & !BYTE_COUNT) as usize,
    )
}

/// The end of the counted record at `at`.
fn skip_record(data: &[u8], at: usize) -> usize {
    header(data, at).2
}

/// The end of the `TArrayD` (`fN`, then `fN` doubles) at `at`.
fn skip_array(data: &[u8], at: usize) -> usize {
    at + 4 + 8 * u32_at(data, at) as usize
}

/// The end of the `TString` at `at`.
fn skip_string(data: &[u8], at: usize) -> usize {
    match data[at] {
        255 => at + 5 + u32_at(data, at + 1) as usize,
        n => at + 1 + n as usize,
    }
}

/// A record of `version` around `body`, with its byte count.
fn wrap(version: u16, body: &[u8]) -> Vec<u8> {
    let mut out = ((body.len() as u32 + 2) | BYTE_COUNT)
        .to_be_bytes()
        .to_vec();
    out.extend(version.to_be_bytes());
    out.extend(body);
    out
}

/// A version without a byte count, then `body`, as `tools::wroot::buffer::write_version(short)` writes it.
fn uncounted(version: u16, body: &[u8]) -> Vec<u8> {
    let mut out = version.to_be_bytes().to_vec();
    out.extend(body);
    out
}

/// A `TAxis` version 10 record as version 6: `fBits2`, the `fLabels` pointer and the null `fModLabs` dropped.
fn axis(data: &[u8], at: usize) -> (Vec<u8>, usize) {
    let (v, body, end) = header(data, at);
    assert_eq!(v, 10);
    let mut p = skip_record(data, skip_record(data, body)); // TNamed, TAttAxis
    p = skip_array(data, p + 4 + 8 + 8); // fNbins, fXmin, fXmax, fXbins
    let mut out = data[body..p + 8].to_vec(); // ... fFirst, fLast
    p += 8 + 2; // fBits2
    let time_end = skip_string(data, p + 1);
    out.extend(&data[p..time_end]); // fTimeDisplay, fTimeFormat
    p = time_end;
    p += if u32_at(data, p) == 0 {
        4
    } else {
        4 + (u32_at(data, p) & !BYTE_COUNT) as usize
    }; // fLabels
    assert_eq!(u32_at(data, p), 0, "fModLabs is not null");
    assert_eq!(p + 4, end);
    (wrap(6, &out), end)
}

/// A `TH1` version 8 record as `tools::wroot` writes version 3.
fn th1(data: &[u8], at: usize) -> (Vec<u8>, usize) {
    let (v, body, end) = header(data, at);
    assert_eq!(v, 8);
    let mut p = body;
    for _ in 0..4 {
        p = skip_record(data, p); // TNamed, TAttLine, TAttFill, TAttMarker
    }
    p += 4; // fNcells
    let mut out = data[body..p].to_vec();
    for _ in 0..3 {
        let (a, e) = axis(data, p);
        out.extend(a);
        p = e;
    }
    let start = p;
    p = skip_array(data, skip_array(data, p + 2 + 2 + 8 * 8)); // fBarOffset ... fNormFactor, fContour, fSumw2
    p = skip_record(data, skip_string(data, p)); // fOption, fFunctions
    out.extend(&data[start..p]);
    // fBufferSize, fBuffer, fBinStatErrOpt and fStatOverflows are dropped.
    (uncounted(3, &out), end)
}

/// The record at `at` with each enclosing record's version replaced by `versions` (outermost first, all without
/// byte counts) down to the `TH1` base; `drop` bytes are removed from the end of the outermost record.
fn rewrite(data: &[u8], at: usize, versions: &[u16], drop: usize) -> (Vec<u8>, usize) {
    let Some((&version, inner)) = versions.split_first() else {
        return th1(data, at);
    };
    let (_, body, end) = header(data, at);
    let (mut out, e) = rewrite(data, body, inner, 0);
    out.extend(&data[e..end - drop]);
    (uncounted(version, &out), end)
}

fn geant4(path: &str, versions: &[u16], drop: usize) -> (String, Vec<u8>, Vec<u8>, u64) {
    let (class, data, origin) = object(path);
    let (out, end) = rewrite(&data, 0, versions, drop);
    assert_eq!(end, data.len());
    (class, data, out, origin)
}

/// What a histogram of `tools::wroot`'s layout keeps: no labels, the `Normal` bin error option.
fn without_labels(h: &mut AnyHistogram) {
    match h {
        AnyHistogram::One(h) => {
            h.bin_error_option = BinErrorOption::Normal;
            for a in [&mut h.x_axis, &mut h.y_axis, &mut h.z_axis] {
                a.labels.clear();
            }
        }
        AnyHistogram::Two(h) => {
            h.bin_error_option = BinErrorOption::Normal;
            [&mut h.x_axis, &mut h.y_axis, &mut h.z_axis]
                .into_iter()
                .for_each(|a| a.labels.clear());
        }
        AnyHistogram::Three(h) => {
            h.bin_error_option = BinErrorOption::Normal;
            [&mut h.x_axis, &mut h.y_axis, &mut h.z_axis]
                .into_iter()
                .for_each(|a| a.labels.clear());
        }
    }
}

/// The rewritten histogram reads as the original (compared by their Debug text, as NaN is not equal to itself).
fn same_histogram(path: &str, versions: &[u16]) -> AnyHistogram {
    let (class, data, out, origin) = geant4(path, versions, 0);
    let mut original = parse_histogram(&class, &data, origin).unwrap();
    without_labels(&mut original);
    let read = parse_histogram(&class, &out, origin)
        .unwrap_or_else(|e| panic!("{path} as tools::wroot writes it: {e}"));
    assert_eq!(format!("{read:?}"), format!("{original:?}"), "{path}");
    read
}

#[test]
fn histograms_of_one_two_and_three_dimensions() {
    // TH1F 1 / TH1 3: a function in fFunctions in the original, and fSumw2.
    same_histogram("h1/f", &[1]);
    // TH1D 1, with labels in the original (dropped) and a kept buffer (dropped).
    let h = same_histogram("h1/d", &[1]);
    assert!(h.axes()[0].labels.is_empty());
    same_histogram("flushed", &[1]);
    // TH2F and TH2D 3 around TH2 3 (a labelled y axis in h2/f).
    same_histogram("h2/f", &[3, 3]);
    same_histogram("h2/d", &[3, 3]);
    same_histogram("deep/a/b/h2", &[3, 3]);
    // TH3F and TH3D 3 around TH3 4, with TAtt3D.
    same_histogram("h3/f", &[3, 4]);
    same_histogram("h3/d", &[3, 4]);
}

#[test]
fn profiles_without_bin_sumw2() {
    // TProfile 4 around TH1D 1: fBinSumw2 (empty, 4 bytes) is dropped from the end.
    for path in [
        "profiles/mean",
        "profiles/s",
        "deep/a/b/p",
        "flushed_profile",
    ] {
        let (class, data, out, origin) = geant4(path, &[4, 1], 4);
        assert_eq!(u32_at(&data, data.len() - 4), 0, "{path} has fBinSumw2");
        let mut original = parse_profile(&class, &data, origin).unwrap();
        original.histogram.bin_error_option = BinErrorOption::Normal;
        let read = parse_profile(&class, &out, origin).unwrap_or_else(|e| panic!("{path}: {e}"));
        assert_eq!(format!("{read:?}"), format!("{original:?}"), "{path}");
    }
    // TProfile2D 5 around TH2D 3 around TH2 3.
    let (class, data, out, origin) = geant4("profiles2d/i", &[5, 3, 3], 4);
    let original = parse_profile2d(&class, &data, origin).unwrap();
    let read = parse_profile2d(&class, &out, origin).unwrap();
    assert_eq!(format!("{read:?}"), format!("{original:?}"));
    assert!(read.bins.bin_sumw2.is_empty());
}

fn refused(class: &str, out: &[u8], origin: u64) -> Error {
    match parse_histogram(class, out, origin) {
        Ok(_) => panic!("{class} read"),
        Err(e) => e,
    }
}

fn unsupported(class: &str, out: &[u8], origin: u64) -> String {
    match refused(class, out, origin) {
        Error::Unsupported(message) => message,
        other => panic!("{other:?}"),
    }
}

#[test]
fn other_layouts_without_byte_counts_are_refused() {
    let (class, _, out, origin) = geant4("h1/f", &[1], 0);
    // Versions tools::wroot does not write.
    let mut v = out.clone();
    v[0..2].copy_from_slice(&2u16.to_be_bytes());
    assert_eq!(
        unsupported(&class, &v, origin),
        "TH1F class version 2 without a byte count (tools::wroot writes version 1)"
    );
    let mut v = out.clone();
    v[2..4].copy_from_slice(&4u16.to_be_bytes());
    assert_eq!(
        unsupported(&class, &v, origin),
        "TH1 class version 4 without a byte count (tools::wroot writes version 3)"
    );
    // Kinds tools::wroot does not write.
    let (class, _, out_i, origin) = geant4("h1/i", &[1], 0);
    assert_eq!(
        unsupported(&class, &out_i, origin),
        "TH1I without a byte count (tools::wroot writes only F and D kinds)"
    );
    // A ROOT TAxis (version 10) inside the Geant4 layout.
    let (class, data, origin) = object("h1/f");
    let (_, body, _) = header(&data, 6);
    let mut p = body;
    for _ in 0..4 {
        p = skip_record(&data, p);
    }
    let mut ten = uncounted(1, &uncounted(3, &data[body..p + 4]));
    ten.extend(&data[p + 4..skip_record(&data, p + 4)]);
    assert_eq!(unsupported(&class, &ten, origin), "TAxis version 10");
    // A counted TH1 inside an uncounted TH1F.
    let mut counted = uncounted(1, &[]);
    counted.extend(&data[6..]);
    let error = refused(&class, &counted, origin).to_string();
    assert!(
        error.contains("TH1 with a byte count inside a histogram written without them"),
        "{error}"
    );
    // Bytes after the last member: with no byte count, the object must end at the end of the key.
    let mut extra = out.clone();
    extra.extend([0, 0, 0, 0]);
    let error = refused(&class, &extra, origin).to_string();
    assert!(
        error.contains(
            "TH1F written without byte counts (tools::wroot): 4 bytes left after its last member"
        ),
        "{error}"
    );
    // Cut short anywhere: an error naming the byte, never a panic.
    for n in 0..out.len() {
        assert!(
            matches!(
                parse_histogram(&class, &out[..n], origin),
                Err(Error::Format { .. })
            ),
            "cut at {n}"
        );
    }
    // A profile with fBinSumw2 kept in the Geant4 layout has 4 bytes too many.
    let (class, _, out, origin) = geant4("profiles/mean", &[4, 1], 0);
    let error = parse_profile(&class, &out, origin).unwrap_err().to_string();
    assert!(
        error.contains("TProfile written without byte counts (tools::wroot): 4 bytes left"),
        "{error}"
    );
}
