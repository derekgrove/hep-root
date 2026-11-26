//! Streamer infos and object bytes built to make the reader allocate far more than the buffer holds: each must be
//! an error, quickly, with memory bounded by a small multiple of the buffer (the bound is in `src/members.rs`). The
//! file sets both the infos and the bytes, so the infos here are made by hand.

use std::time::{Duration, Instant};

use hep_root::streamer_info::{stl, types, ElementKind, StreamerElement, StreamerInfo};
use hep_root::{roofit, Error};

fn element(kind: ElementKind, name: &str, type_code: i32, type_name: &str) -> StreamerElement {
    StreamerElement {
        kind, name: name.into(), title: String::new(), type_code, type_name: type_name.into(), size: 0, array_length: 0, array_dim: 0,
        max_index: [0; 5], counter: None, base_version: None, stl: None,
    }
}

fn info(class: &str, elements: Vec<StreamerElement>) -> StreamerInfo {
    StreamerInfo { class: class.into(), version: 1, checksum: 0, elements }
}

/// A `RooArgSet` (version 1) whose only member is a container `_list` of type `container`.
fn set_of(container: &str) -> StreamerInfo {
    let mut list = element(ElementKind::Stl, "_list", types::STL, container);
    list.stl = Some((stl::VECTOR, 61));
    info("RooArgSet", vec![list])
}

/// A record: a byte count and `version`, then `body`.
fn record(version: u16, body: &[u8]) -> Vec<u8> {
    let mut out = (0x4000_0000u32 | (body.len() as u32 + 2)).to_be_bytes().to_vec();
    out.extend(version.to_be_bytes());
    out.extend(body);
    out
}

/// A `RooArgSet` record around a container record of `version` holding `body`.
fn set_record(container_version: u16, body: &[u8]) -> Vec<u8> {
    record(1, &record(container_version, body))
}

/// A member-wise container: the value class's version (1) and `n`, then `members`.
fn member_wise(n: u32, members: &[u8]) -> Vec<u8> {
    let mut body = 1i16.to_be_bytes().to_vec();
    body.extend(n.to_be_bytes());
    body.extend(members);
    body
}

const MEMBER_WISE: u16 = 0x4000 | 9;

/// Runs `read` and requires an error within a few seconds (an unoptimised build).
fn refused<T: std::fmt::Debug>(what: &str, read: impl FnOnce() -> hep_root::Result<T>) -> Error {
    let start = Instant::now();
    let result = read();
    assert!(start.elapsed() < Duration::from_secs(10), "{what}: {:?}", start.elapsed());
    match result {
        Err(e) => e,
        Ok(v) => panic!("{what}: read {v:?}"),
    }
}

#[test]
fn a_long_member_name_in_a_million_element_member_wise_container() {
    // One `char` member with a 1 MB name, a million elements of one byte each: shared names, and the budget refuses
    // the million objects (152 MB of them) for a 1 MB buffer.
    let name = "m".repeat(1 << 20);
    let infos = [set_of("vector<Evil>"), info("Evil", vec![element(ElementKind::BasicType, &name, types::CHAR, "char")])];
    let n = 1_000_000;
    let object = set_record(MEMBER_WISE, &member_wise(n, &vec![7u8; n as usize]));
    match refused("long member name", || roofit::parse_variables(&infos, "RooArgSet", &object, 0)) {
        Error::Format { message, .. } => assert!(message.contains("bytes of memory per byte"), "{message}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_long_class_name_behind_many_class_references() {
    // The first object pointer names a class of 1000 characters, every later one refers back to it: 14 bytes per
    // object, one shared name for all of them.
    let class = "L".repeat(1000);
    let infos = [set_of("vector<RooAbsArg*>"), info(&class, Vec::new())];
    let mut items = Vec::new();
    let n: u32 = 70_000;
    let mut tag_position = 0;
    for i in 0..n {
        // After the set's and the container's headers (6 bytes each) and the count.
        let start = 6 + 6 + 4 + items.len() as u32;
        if i == 0 {
            let mut body = 0xFFFF_FFFFu32.to_be_bytes().to_vec();
            tag_position = start + 4;
            body.extend(class.as_bytes());
            body.push(0);
            body.extend(record(1, &[]));
            items.extend((0x4000_0000u32 | body.len() as u32).to_be_bytes());
            items.extend(body);
        } else {
            let mut body = (0x8000_0000u32 | (tag_position + 2)).to_be_bytes().to_vec();
            body.extend(record(1, &[]));
            items.extend((0x4000_0000u32 | body.len() as u32).to_be_bytes());
            items.extend(body);
        }
    }
    let mut body = n.to_be_bytes().to_vec();
    body.extend(items);
    let object = set_record(9, &body);
    // Every object is read (the buffer's budget covers them); the set is then refused, holding no RooRealVar.
    match refused("class references", || roofit::parse_variables(&infos, "RooArgSet", &object, 0)) {
        Error::Unsupported(message) => assert!(message.contains("where a RooRealVar is expected"), "{message}"),
        other => panic!("{other:?}"),
    }
    // A class name longer than 1024 characters is refused where it is read.
    let long = "L".repeat(2000);
    let infos = [set_of("vector<RooAbsArg*>"), info(&long, Vec::new())];
    let mut body = 0xFFFF_FFFFu32.to_be_bytes().to_vec();
    body.extend(long.as_bytes());
    body.push(0);
    body.extend(record(1, &[]));
    let mut items = 1u32.to_be_bytes().to_vec();
    items.extend((0x4000_0000u32 | body.len() as u32).to_be_bytes());
    items.extend(body);
    match refused("long class name", || roofit::parse_variables(&infos, "RooArgSet", &set_record(9, &items), 0)) {
        Error::Unsupported(message) => assert!(message.contains("class name of 2000 characters"), "{message}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn objects_that_take_no_bytes_are_refused() {
    // A member-wise container of a class without members: as many objects as the buffer has bytes, none read.
    let infos = [set_of("vector<Empty>"), info("Empty", Vec::new())];
    let n = 1_000_000u32;
    let object = set_record(MEMBER_WISE, &member_wise(n, &vec![0u8; n as usize]));
    match refused("class without members", || roofit::parse_variables(&infos, "RooArgSet", &object, 0)) {
        Error::Unsupported(message) => assert!(message.contains("has no members"), "{message}"),
        other => panic!("{other:?}"),
    }
    // Members that are fixed arrays of length 0.
    let empty = element(ElementKind::BasicType, "fNone", types::OFFSET_L + types::DOUBLE, "double");
    let infos = [set_of("vector<Hollow>"), info("Hollow", vec![empty])];
    match refused("fixed array of length 0", || roofit::parse_variables(&infos, "RooArgSet", &object, 0)) {
        Error::Unsupported(message) => assert!(message.contains("fixed array of length 0"), "{message}"),
        other => panic!("{other:?}"),
    }
    // A million one-byte members of a million elements in a megabyte: within what a buffer may make, each value is
    // charged, and the budget stops it.
    let infos = [set_of("vector<Evil>"), info("Evil", vec![element(ElementKind::BasicType, "b", types::BOOL, "bool")])];
    let object = set_record(MEMBER_WISE, &member_wise(n, &vec![1u8; n as usize]));
    assert!(matches!(refused("a million bools", || roofit::parse_variables(&infos, "RooArgSet", &object, 0)), Error::Format { .. }));
}
