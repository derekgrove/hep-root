//! The layouts of older ROOT releases, read from records rewritten at test time: records of `objects.root` (ROOT
//! 6.38) turned into the layout an older release writes, by changing class versions, dropping the members those
//! versions lack (`fModLabs` from each `TAxis` for version 9, `fStatOverflows` from `TH1` for version 7, and also
//! `fBinStatErrOpt` for version 6) and fixing every enclosing byte count. These are not files ROOT 5 or ROOT 6.12
//! wrote (there is no such ROOT here); the class versions and member lists come from ROOT's headers at each release
//! and the streamer records of files those releases wrote, and real files of those releases were compared with
//! uproot outside the repository (see `tests/vectors/README.md`).
//!
//! Each rewritten record must read exactly as the original does.

use hep_root::histogram::parse_histogram;
use hep_root::profile::{parse_profile, parse_profile2d};
use hep_root::{Error, LocalFile, RootFile};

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

/// The record at `at`: (version, start of its body, end).
fn header(data: &[u8], at: usize) -> (u16, usize, usize) {
    let count = u32::from_be_bytes(data[at..at + 4].try_into().unwrap());
    assert!(count & BYTE_COUNT != 0, "no byte count at {at}");
    let end = at + 4 + (count & !BYTE_COUNT) as usize;
    (
        u16::from_be_bytes([data[at + 4], data[at + 5]]),
        at + 6,
        end,
    )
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

/// The versions of an older layout: `TH1`, `TAxis`, and bytes to add at the end of the `TH1` record.
#[derive(Clone, Copy)]
struct Old {
    th1: u16,
    axis: u16,
    extra: usize,
}

/// A `TAxis` version 10 record as version `version` (9 drops the null `fModLabs` pointer).
fn axis(data: &[u8], at: usize, version: u16) -> (Vec<u8>, usize) {
    let (v, body, end) = header(data, at);
    assert_eq!(v, 10);
    let mut out = data[body..end].to_vec();
    if version == 9 {
        assert_eq!(out[out.len() - 4..], [0, 0, 0, 0], "fModLabs is not null");
        out.truncate(out.len() - 4);
    }
    (wrap(version, &out), end)
}

/// A `TH1` version 8 record in the older layout.
fn th1(data: &[u8], at: usize, old: Old) -> (Vec<u8>, usize) {
    let (v, body, end) = header(data, at);
    assert_eq!(v, 8);
    let mut out = Vec::new();
    let mut p = body;
    // TNamed, TAttLine, TAttFill, TAttMarker.
    for _ in 0..4 {
        let e = header(data, p).2;
        out.extend(&data[p..e]);
        p = e;
    }
    out.extend(&data[p..p + 4]); // fNcells
    p += 4;
    for _ in 0..3 {
        let (a, e) = axis(data, p, old.axis);
        out.extend(a);
        p = e;
    }
    let mut rest = data[p..end].to_vec();
    // fStatOverflows (version 8 only), then fBinStatErrOpt (from version 7) are the last members.
    let dropped = match old.th1 {
        6 => 8,
        7 => 4,
        _ => 0,
    };
    if old.th1 == 6 {
        assert_eq!(
            rest[rest.len() - 8..rest.len() - 4],
            [0, 0, 0, 0],
            "a bin error option version 6 cannot hold"
        );
    }
    rest.truncate(rest.len() - dropped);
    rest.extend(vec![0; old.extra]);
    out.extend(rest);
    (wrap(old.th1, &out), end)
}

/// The record at `at` with each enclosing record's version replaced by `versions` (outermost first) down to the
/// `TH1` base, which becomes `old`; every enclosing record's first member is the next one down.
fn rewrite(data: &[u8], at: usize, versions: &[u16], old: Old) -> (Vec<u8>, usize) {
    let Some((&version, inner)) = versions.split_first() else {
        return th1(data, at, old);
    };
    let (_, body, end) = header(data, at);
    let (mut out, e) = rewrite(data, body, inner, old);
    out.extend(&data[e..end]);
    (wrap(version, &out), end)
}

fn rewritten(path: &str, versions: &[u16], old: Old) -> (String, Vec<u8>, Vec<u8>, u64) {
    let (class, data, origin) = object(path);
    let (out, end) = rewrite(&data, 0, versions, old);
    assert_eq!(end, data.len());
    (class, data, out, origin)
}

/// The rewritten histogram reads as the original (compared by their Debug text, as NaN is not equal to itself).
fn same_histogram(path: &str, versions: &[u16], old: Old) {
    let (class, data, out, origin) = rewritten(path, versions, old);
    let original = parse_histogram(&class, &data, origin).unwrap();
    let older = parse_histogram(&class, &out, origin)
        .unwrap_or_else(|e| panic!("{path} as {versions:?}: {e}"));
    assert_eq!(
        format!("{older:?}"),
        format!("{original:?}"),
        "{path} as {versions:?}"
    );
}

const ROOT_5_34: Old = Old {
    th1: 7,
    axis: 9,
    extra: 0,
};
const ROOT_5_28: Old = Old {
    th1: 6,
    axis: 9,
    extra: 0,
};
const ROOT_6_12: Old = Old {
    th1: 8,
    axis: 10,
    extra: 0,
};

#[test]
fn one_dimensional_layouts_of_root_5_and_6() {
    // ROOT 5.34: TH1F version 1, TH1 version 7, TAxis version 9 (a function in fFunctions; weights).
    same_histogram("h1/f", &[1], ROOT_5_34);
    // ROOT 5.28: TH1D version 1, TH1 version 6 (no fBinStatErrOpt), TAxis version 9, with labels.
    same_histogram("h1/d", &[1], ROOT_5_28);
    // ROOT 6.12: TH1F version 2, TH1 version 8, TAxis version 10.
    same_histogram("h1/f", &[2], ROOT_6_12);
    // A labelled axis in the version 9 layout.
    same_histogram("h1/c", &[1], ROOT_5_34);
    let (class, _, out, origin) = rewritten("h1/c", &[1], ROOT_5_34);
    let h = parse_histogram(&class, &out, origin).unwrap();
    assert_eq!(
        h.axes()[0].labels,
        [(1, "one".to_string()), (3, "three".to_string())]
    );
}

#[test]
fn two_and_three_dimensional_layouts_before_root_6_14() {
    // TH2F version 3 around TH2 version 4, with TH1 7 / TAxis 9 (ROOT 5.34 to 6.10) and TH1 8 / TAxis 10 (6.12).
    same_histogram("h2/f", &[3, 4], ROOT_5_34);
    same_histogram("h2/f", &[3, 4], ROOT_6_12);
    same_histogram("h2/i", &[3, 4], ROOT_5_34);
    // TH3D version 3 around TH3 version 5.
    same_histogram("h3/d", &[3, 5], ROOT_5_34);
    same_histogram("h3/s", &[3, 5], ROOT_6_12);
}

#[test]
fn profile_layouts_before_root_6_14() {
    // TProfile version 6 around a TH1D version 1.
    for path in ["profiles/s_w", "profiles/i"] {
        let (class, data, out, origin) = rewritten(path, &[6, 1], ROOT_5_34);
        let original = parse_profile(&class, &data, origin).unwrap();
        let older = parse_profile(&class, &out, origin).unwrap();
        assert_eq!(format!("{older:?}"), format!("{original:?}"), "{path}");
    }
    // TProfile2D version 7 around a TH2D version 3 around TH2 version 4.
    let (class, data, out, origin) = rewritten("profiles2d/g_w", &[7, 3, 4], ROOT_5_34);
    let original = parse_profile2d(&class, &data, origin).unwrap();
    let older = parse_profile2d(&class, &out, origin).unwrap();
    assert_eq!(format!("{older:?}"), format!("{original:?}"));
}

fn unsupported(path: &str, versions: &[u16], old: Old) -> String {
    let (class, _, out, origin) = rewritten(path, versions, old);
    match parse_histogram(&class, &out, origin) {
        Err(Error::Unsupported(message)) => message,
        other => panic!("{path} as {versions:?}: {other:?}"),
    }
}

#[test]
fn versions_outside_the_known_ranges_and_leftover_bytes_are_refused() {
    assert_eq!(
        unsupported(
            "h1/d",
            &[3],
            Old {
                th1: 5,
                axis: 10,
                extra: 0
            }
        ),
        "TH1 class version 5 (written before ROOT 5.10)"
    );
    assert_eq!(
        unsupported("h2/f", &[4, 3], ROOT_6_12),
        "TH2 class version 3"
    );
    assert_eq!(
        unsupported("h2/f", &[5, 5], ROOT_6_12),
        "TH2F class version 5"
    );
    assert_eq!(unsupported("h1/f", &[4], ROOT_6_12), "TH1F class version 4");
    assert_eq!(
        unsupported("h3/d", &[4, 4], ROOT_6_12),
        "TH3 class version 4"
    );
    // A layout that reads short of its byte count is an error, not skipped over.
    let (class, _, out, origin) = rewritten(
        "h1/f",
        &[3],
        Old {
            th1: 8,
            axis: 10,
            extra: 4,
        },
    );
    let error = parse_histogram(&class, &out, origin)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("TH1 version 8: 4 bytes left after its last member"),
        "{error}"
    );
    // TH1 version 7 with the version 8 layout: 4 bytes (fStatOverflows) left.
    let (class, _, out, origin) = rewritten(
        "h1/f",
        &[3],
        Old {
            th1: 8,
            axis: 10,
            extra: 0,
        },
    );
    let mut out = out;
    out[10..12].copy_from_slice(&7u16.to_be_bytes());
    let error = parse_histogram(&class, &out, origin)
        .unwrap_err()
        .to_string();
    assert!(error.contains("TH1 version 7: 4 bytes left"), "{error}");
}
