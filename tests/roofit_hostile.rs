//! Streamer infos and object bytes built to make the reader allocate far more than the buffer holds: each must be
//! an error, quickly, with memory bounded by a small multiple of the buffer (the bound is in `src/members.rs`). The
//! file sets both the infos and the bytes, so the infos here are made by hand.

use std::time::{Duration, Instant};

use hep_root::streamer_info::{stl, types, ElementKind, StreamerElement, StreamerInfo};
use hep_root::{roofit, Error};

fn element(kind: ElementKind, name: &str, type_code: i32, type_name: &str) -> StreamerElement {
    StreamerElement {
        kind,
        name: name.into(),
        title: String::new(),
        type_code,
        type_name: type_name.into(),
        size: 0,
        array_length: 0,
        array_dim: 0,
        max_index: [0; 5],
        counter: None,
        base_version: None,
        stl: None,
    }
}

fn info(class: &str, elements: Vec<StreamerElement>) -> StreamerInfo {
    StreamerInfo {
        class: class.into(),
        version: 1,
        checksum: 0,
        elements,
    }
}

/// A `RooArgSet` (version 1) whose only member is a container `_list` of type `container`.
fn set_of(container: &str) -> StreamerInfo {
    let mut list = element(ElementKind::Stl, "_list", types::STL, container);
    list.stl = Some((stl::VECTOR, 61));
    info("RooArgSet", vec![list])
}

/// A record: a byte count and `version`, then `body`.
fn record(version: u16, body: &[u8]) -> Vec<u8> {
    let mut out = (0x4000_0000u32 | (body.len() as u32 + 2))
        .to_be_bytes()
        .to_vec();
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
    assert!(
        start.elapsed() < Duration::from_secs(10),
        "{what}: {:?}",
        start.elapsed()
    );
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
    let infos = [
        set_of("vector<Evil>"),
        info(
            "Evil",
            vec![element(ElementKind::BasicType, &name, types::CHAR, "char")],
        ),
    ];
    let n = 1_000_000;
    let object = set_record(MEMBER_WISE, &member_wise(n, &vec![7u8; n as usize]));
    match refused("long member name", || {
        roofit::parse_variables(&infos, "RooArgSet", &object, 0)
    }) {
        Error::Format { message, .. } => {
            assert!(message.contains("bytes of memory per byte"), "{message}")
        }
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
    match refused("class references", || {
        roofit::parse_variables(&infos, "RooArgSet", &object, 0)
    }) {
        Error::Unsupported(message) => assert!(
            message.contains("where a RooRealVar is expected"),
            "{message}"
        ),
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
    match refused("long class name", || {
        roofit::parse_variables(&infos, "RooArgSet", &set_record(9, &items), 0)
    }) {
        Error::Unsupported(message) => assert!(
            message.contains("class name of 2000 characters"),
            "{message}"
        ),
        other => panic!("{other:?}"),
    }
}

#[test]
fn objects_that_take_no_bytes_are_refused() {
    // A member-wise container of a class without members: as many objects as the buffer has bytes, none read.
    let infos = [set_of("vector<Empty>"), info("Empty", Vec::new())];
    let n = 1_000_000u32;
    let object = set_record(MEMBER_WISE, &member_wise(n, &vec![0u8; n as usize]));
    match refused("class without members", || {
        roofit::parse_variables(&infos, "RooArgSet", &object, 0)
    }) {
        Error::Unsupported(message) => assert!(message.contains("has no members"), "{message}"),
        other => panic!("{other:?}"),
    }
    // Members that are fixed arrays of length 0.
    let empty = element(
        ElementKind::BasicType,
        "fNone",
        types::OFFSET_L + types::DOUBLE,
        "double",
    );
    let infos = [set_of("vector<Hollow>"), info("Hollow", vec![empty])];
    match refused("fixed array of length 0", || {
        roofit::parse_variables(&infos, "RooArgSet", &object, 0)
    }) {
        Error::Unsupported(message) => {
            assert!(message.contains("fixed array of length 0"), "{message}")
        }
        other => panic!("{other:?}"),
    }
    // A million one-byte members of a million elements in a megabyte: within what a buffer may make, each value is
    // charged, and the budget stops it.
    let infos = [
        set_of("vector<Evil>"),
        info(
            "Evil",
            vec![element(ElementKind::BasicType, "b", types::BOOL, "bool")],
        ),
    ];
    let object = set_record(MEMBER_WISE, &member_wise(n, &vec![1u8; n as usize]));
    assert!(matches!(
        refused("a million bools", || roofit::parse_variables(
            &infos,
            "RooArgSet",
            &object,
            0
        )),
        Error::Format { .. }
    ));
}

fn tstr(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    if s.len() < 255 {
        out.push(s.len() as u8);
    } else {
        out.push(255);
        out.extend((s.len() as u32).to_be_bytes());
    }
    out.extend_from_slice(s.as_bytes());
    out
}

fn tobject_bytes() -> Vec<u8> {
    let mut out = 1u16.to_be_bytes().to_vec();
    out.extend(0u32.to_be_bytes());
    out.extend(0x0300_0000u32.to_be_bytes());
    out
}

fn tnamed_bytes(name: &str, title: &str) -> Vec<u8> {
    let mut body = tobject_bytes();
    body.extend(tstr(name));
    body.extend(tstr(title));
    record(1, &body)
}

fn wrap_ptr_new(class: &str, obj_bytes: &[u8]) -> Vec<u8> {
    let mut body = 0xFFFF_FFFFu32.to_be_bytes().to_vec();
    body.extend_from_slice(class.as_bytes());
    body.push(0);
    body.extend_from_slice(obj_bytes);
    let mut out = (0x4000_0000u32 | body.len() as u32).to_be_bytes().to_vec();
    out.extend(body);
    out
}

/// Build an `n`-deep nested `TList` (each holding 1 object pointer to the next `TList`, ending in an empty `TList`).
fn nested_tlist_bytes(depth: usize) -> Vec<u8> {
    // Innermost empty TList (version 3: TObject, fName="", n=0).
    let mut inner_body = tobject_bytes();
    inner_body.extend(tstr(""));
    inner_body.extend(0i32.to_be_bytes());
    let mut cur = record(3, &inner_body);
    for _ in 0..depth {
        let mut body = tobject_bytes();
        body.extend(tstr(""));
        body.extend(1i32.to_be_bytes());
        body.extend(wrap_ptr_new("TList", &cur));
        cur = record(3, &body);
    }
    cur
}

/// Build an `n`-deep generic streamed `ChainNode { ChainNode *next; }` pointer chain.
fn nested_chain_node_bytes(depth: usize) -> Vec<u8> {
    let mut cur = record(1, &0u32.to_be_bytes()); // leaf: next = nullptr
    for _ in 0..depth {
        cur = record(1, &wrap_ptr_new("ChainNode", &cur));
    }
    cur
}

/// Build an `n`-deep pure by-value nested `ByValNode { ByValNode inner; }` (no pointers).
fn nested_by_value_bytes(depth: usize) -> Vec<u8> {
    // Build from innermost outward; the innermost record doesn't even need valid content because the cap triggers first.
    let mut cur = record(1, &[]);
    for _ in 0..depth {
        cur = record(1, &cur);
    }
    cur
}

#[test]
fn deep_tlist_and_generic_objects_parse_and_drop_safely_on_512k_debug_stack() {
    use hep_root::members::{parse_object, StreamerTable};

    let tlist_9990 = nested_tlist_bytes(9_990);
    let tlist_10005 = nested_tlist_bytes(10_005);
    let chain_9990 = nested_chain_node_bytes(9_990);
    let byval_300 = nested_by_value_bytes(300);

    let chain_infos = vec![
        info(
            "ChainNode",
            vec![element(
                ElementKind::ObjectPointer,
                "next",
                types::OBJECT_POINTER,
                "ChainNode*",
            )],
        ),
        info(
            "ByValNode",
            vec![element(
                ElementKind::ObjectAny,
                "inner",
                types::ANY,
                "ByValNode",
            )],
        ),
    ];
    let table = StreamerTable::new(&chain_infos);

    // Run on a tiny 512 KiB stack thread (including debug frames AND dropping the returned StreamedObject!).
    let handle = std::thread::Builder::new()
        .name("hostile-512k-stack".into())
        .stack_size(512 * 1024)
        .spawn(move || {
            // 1. 9,990-deep TList via `parse_object`: parses AND drops cleanly on a 512 KiB stack.
            let parsed = parse_object(&table, "TList", &tlist_9990, 0)
                .expect("9,990-deep TList must succeed");
            assert_eq!(parsed.objects().len(), 9_991);
            drop(parsed);

            // 2. 10,005-deep TList exceeds DEEPEST (10,000): cleanly refused.
            match parse_object(&table, "TList", &tlist_10005, 0) {
                Err(Error::Format { message, .. }) => {
                    assert!(message.contains("10000"), "{message}")
                }
                other => panic!("expected depth limit error, got {other:?}"),
            }

            // 3. 9,990-deep generic streamed `ChainNode` pointer chain: parses AND drops cleanly on a 512 KiB stack.
            let parsed_chain = parse_object(&table, "ChainNode", &chain_9990, 0)
                .expect("9,990-deep ChainNode must succeed");
            assert_eq!(parsed_chain.objects().len(), 9_991);
            drop(parsed_chain);

            // 4. 300-deep pure by-value nesting (no pointers): cleanly refused at MAX_VALUE_DEPTH (256).
            match parse_object(&table, "ByValNode", &byval_300, 0) {
                Err(Error::Format { message, .. }) => {
                    assert!(message.contains("by-value"), "{message}")
                }
                other => panic!("expected by-value depth limit error, got {other:?}"),
            }
        })
        .unwrap();
    handle.join().unwrap();
}

#[test]
fn rooargset_backref_title_amplification_is_bounded_by_extract_budget() {
    // One RooRealVar with a 100 KB `fTitle` back-referenced 20,000 times inside a `RooArgSet`:
    // buffer is ~180 KB, raw Reader stays well inside budget (20,000 Value::Pointer = 640 KB),
    // but unbounded extraction would clone 20,000 * 100 KB = 2 GB of `Variable::title`!
    let mut base_tnamed = element(ElementKind::Base, "TNamed", types::TNAMED, "BASE");
    base_tnamed.base_version = Some(1);
    let mut bool_attr = element(ElementKind::Stl, "_boolAttrib", types::STL, "set<string>");
    bool_attr.stl = Some((stl::SET, 61));

    let infos = vec![
        set_of("vector<RooAbsArg*>"),
        info(
            "RooAbsRealLValue",
            vec![
                base_tnamed,
                element(ElementKind::BasicType, "_value", types::DOUBLE, "double"),
                bool_attr,
            ],
        ),
        info("RooRealVarSharedProperties", vec![]),
        info(
            "RooUniformBinning",
            vec![
                element(ElementKind::BasicType, "_xlo", types::DOUBLE, "double"),
                element(ElementKind::BasicType, "_xhi", types::DOUBLE, "double"),
                element(ElementKind::BasicType, "_nbins", types::INT, "int"),
            ],
        ),
    ];

    // Build RooRealVar v4 with a 100 KB fTitle:
    let big_title = "T".repeat(100_000);
    let mut lval_body = tnamed_bytes("x", &big_title);
    lval_body.extend(1.0f64.to_be_bytes()); // _value
    lval_body.extend(record(9, &0i32.to_be_bytes())); // empty _boolAttrib set<string>
    let mut rv_body = record(1, &lval_body);
    rv_body.extend((-1.0f64).to_be_bytes()); // _error
    rv_body.extend(1.0f64.to_be_bytes()); // _asymErrLo
    rv_body.extend((-1.0f64).to_be_bytes()); // _asymErrHi
                                             // _binning pointer -> RooUniformBinning
    let mut bin_body = 0.0f64.to_be_bytes().to_vec();
    bin_body.extend(10.0f64.to_be_bytes());
    bin_body.extend(10i32.to_be_bytes());
    rv_body.extend(wrap_ptr_new("RooUniformBinning", &record(1, &bin_body)));
    // _sharedProp (v4 inline RooRealVarSharedProperties)
    rv_body.extend(record(1, &[]));
    let rv_rec = record(4, &rv_body);

    // Outer RooArgSet record (6B header) + vector<RooAbsArg*> record (6B header) + count (4B) = offset 16.
    // The first pointer starts at displacement 16, so ROOT registers it at `16 + MAP_OFFSET(2) = 18`.
    let n: u32 = 20_000;
    let first_ptr_ref: u32 = 16 + 2;
    let mut vec_body = n.to_be_bytes().to_vec();
    vec_body.extend(wrap_ptr_new("RooRealVar", &rv_rec));
    for _ in 1..n {
        vec_body.extend(first_ptr_ref.to_be_bytes());
    }
    let object = set_record(9, &vec_body);
    assert!(
        object.len() < 250_000,
        "test payload should stay compact: {} bytes",
        object.len()
    );

    match refused("RooArgSet back-ref title amplification", || {
        roofit::parse_variables(&infos, "RooArgSet", &object, 0)
    }) {
        Error::Format { message, .. } => assert!(message.contains("memory budget"), "{message}"),
        other => panic!("expected ExtractBudget format error, got {other:?}"),
    }
}

#[test]
fn workspace_model_config_named_set_backref_amplification_is_bounded() {
    // A RooWorkspace with 1 small RooRealVar ("x" * 200 bytes) back-referenced 400 times in `_namedSets["big"]`
    // and 400 back-references to ONE `RooStats::ModelConfig` in `_genObjects` resolving all 4 set names
    // (`fPOIName`, `fNuisParamsName`, `fObservablesName`, `fGlobalObsName`) to `"big"`:
    // Buffer is ~10 KB (ExtractBudget ~1.6 MB), while unbounded cloning of 400 * 4 * 400 * 200 B = 128 MB!
    let mut base_tnamed = element(ElementKind::Base, "TNamed", types::TNAMED, "BASE");
    base_tnamed.base_version = Some(1);
    let mut vec_arg = element(ElementKind::Stl, "_list", types::STL, "vector<RooAbsArg*>");
    vec_arg.stl = Some((stl::VECTOR, 64));
    let mut map_sets = element(
        ElementKind::Stl,
        "_namedSets",
        types::STL,
        "map<string,RooArgSet>",
    );
    map_sets.stl = Some((stl::MAP, 61));

    let infos = vec![
        info("RooArgSet", vec![vec_arg]),
        info("RooAbsReal", vec![base_tnamed.clone()]),
        info(
            "RooStats::ModelConfig",
            vec![
                base_tnamed.clone(),
                element(ElementKind::String, "fPOIName", types::TSTRING, "TString"),
                element(
                    ElementKind::String,
                    "fNuisParamsName",
                    types::TSTRING,
                    "TString",
                ),
                element(
                    ElementKind::String,
                    "fObservablesName",
                    types::TSTRING,
                    "TString",
                ),
                element(
                    ElementKind::String,
                    "fGlobalObsName",
                    types::TSTRING,
                    "TString",
                ),
            ],
        ),
        info(
            "RooWorkspace",
            vec![
                base_tnamed,
                element(
                    ElementKind::Object,
                    "_allOwnedNodes",
                    types::OBJECT,
                    "RooArgSet",
                ),
                map_sets,
                element(
                    ElementKind::Object,
                    "_genObjects",
                    types::OBJECT,
                    "RooLinkedList",
                ),
            ],
        ),
    ];

    // Build RooWorkspace body carefully tracking byte displacement for back-references (origin = 0).
    // Outer RooWorkspace record has 6-byte header (4B byte count + 2B version).
    let mut ws_body = tnamed_bytes("w", "ws");
    // _allOwnedNodes: empty RooArgSet holding 1 RooAbsReal with a 200-byte name.
    let long_name = "v".repeat(200);
    let arg_rec = record(1, &tnamed_bytes(&long_name, ""));
    let owned_vec_header_start = 6 + ws_body.len();
    // RooArgSet header (6) + vector header (6) + count (4) = +16 to first pointer!
    let first_arg_disp = (owned_vec_header_start + 16) as u32;
    let first_arg_ref = first_arg_disp + 2;
    let mut owned_vec = 1u32.to_be_bytes().to_vec();
    owned_vec.extend(wrap_ptr_new("RooAbsReal", &arg_rec));
    ws_body.extend(set_record(9, &owned_vec));

    // _namedSets: 1 entry ("big", RooArgSet of 400 back-references to first_arg_ref).
    let mut big_vec = 400u32.to_be_bytes().to_vec();
    for _ in 0..400 {
        big_vec.extend(first_arg_ref.to_be_bytes());
    }
    let mut map_body = 1u32.to_be_bytes().to_vec();
    map_body.extend(tstr("big"));
    map_body.extend(set_record(9, &big_vec));
    ws_body.extend(record(9, &map_body));

    // _genObjects: RooLinkedList v2 (no byte count needed: u16 version=2, TObject, n=400, 1 ModelConfig + 399 back-refs, _name="").
    let mut mc_body = tnamed_bytes("mc", "");
    for _ in 0..4 {
        mc_body.extend(tstr("big"));
    }
    let mc_rec = record(1, &mc_body);
    let mut rll = 2u16.to_be_bytes().to_vec();
    rll.extend(tobject_bytes());
    rll.extend(400i32.to_be_bytes());
    let first_mc_disp = (6 + ws_body.len() + rll.len()) as u32;
    let first_mc_ref = first_mc_disp + 2;
    rll.extend(wrap_ptr_new("RooStats::ModelConfig", &mc_rec));
    for _ in 1..400 {
        rll.extend(first_mc_ref.to_be_bytes());
    }
    rll.extend(tstr("_genObjects"));
    ws_body.extend(rll);

    let object = record(1, &ws_body);
    assert!(
        object.len() < 16_000,
        "test payload should stay compact: {} bytes",
        object.len()
    );
    match refused("Workspace ModelConfig named_set amplification", || {
        roofit::parse_workspace(&infos, &object, 0)
    }) {
        Error::Format { message, .. } => assert!(message.contains("memory budget"), "{message}"),
        other => panic!("expected ExtractBudget format error, got {other:?}"),
    }
}
