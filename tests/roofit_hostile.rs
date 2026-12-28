//! Streamer infos and object bytes built to make the reader allocate far more than the buffer holds: each must be
//! an error, quickly, with memory bounded by a small multiple of the buffer (the bound is in `src/members.rs`). The
//! file sets both the infos and the bytes, so the infos here are made by hand.
//!
//! Then objects that refer to one another so often that following every reference would never end, real objects cut
//! short, overwritten or read with damaged streamer infos, and weights, edges and scans that are not finite.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use hep_root::streamer_info::{stl, types, ElementKind, StreamerElement, StreamerInfo};
use hep_root::{roofit, DataHistAxis, Error, LocalFile, RootFile};

/// Keeps the size of the largest allocation of each thread.
struct Watched;

thread_local!(static LARGEST: Cell<usize> = const { Cell::new(0) });

fn watch(size: usize) {
    let _ = LARGEST.try_with(|largest| largest.set(largest.get().max(size)));
}

unsafe impl GlobalAlloc for Watched {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        watch(layout.size());
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        watch(layout.size());
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        watch(size);
        System.realloc(pointer, layout, size)
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        System.dealloc(pointer, layout)
    }
}

#[global_allocator]
static ALLOCATOR: Watched = Watched;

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

/// Runs `read` on a thread of its own and requires it to end within a minute (an unoptimised build), so that one that never ends fails here.
fn ends<T: Send + 'static>(what: &str, read: impl FnOnce() -> T + Send + 'static) -> T {
    let (done, result) = mpsc::channel();
    std::thread::spawn(move || done.send(read()));
    match result.recv_timeout(Duration::from_secs(60)) {
        Ok(value) => value,
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("{what}: still running"),
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("{what}: panicked"),
    }
}

fn base(class: &str, type_code: i32) -> StreamerElement {
    let mut base = element(ElementKind::Base, class, type_code, "BASE");
    base.base_version = Some(1);
    base
}

fn container(name: &str, kind: i32, type_name: &str) -> StreamerElement {
    let mut container = element(ElementKind::Stl, name, types::STL, type_name);
    container.stl = Some((kind, 61));
    container
}

fn pointer_to(name: &str, class: &str) -> StreamerElement {
    let class = format!("{class}*");
    element(
        ElementKind::ObjectPointer,
        name,
        types::OBJECT_POINTER,
        &class,
    )
}

fn number(name: &str) -> StreamerElement {
    element(ElementKind::BasicType, name, types::DOUBLE, "double")
}

fn integer(name: &str) -> StreamerElement {
    element(ElementKind::BasicType, name, types::INT, "int")
}

/// `n` object pointers from displacement `at` on: one to the new object of `class` whose record `object` makes for
/// the displacement it starts at, the others back to it.
fn repeated(at: usize, n: u32, class: &str, object: impl FnOnce(usize) -> Vec<u8>) -> Vec<u8> {
    // The byte count, the tag of a new class and the class name.
    let mut out = wrap_ptr_new(class, &object(at + 4 + 4 + class.len() + 1));
    for _ in 1..n {
        out.extend((at as u32 + 2).to_be_bytes());
    }
    out
}

/// A workspace without nodes whose `RooLinkedList` member `list` holds `n` times one dataset of `class`, whose
/// record `dataset` makes for the displacement it starts at; and the infos of the workspace.
fn workspace_listing(
    list: &str,
    n: u32,
    class: &str,
    dataset: impl FnOnce(usize) -> Vec<u8>,
) -> (Vec<StreamerInfo>, Vec<u8>) {
    let object = |name: &str, class: &str| element(ElementKind::Object, name, types::OBJECT, class);
    let members = vec![
        base("TNamed", types::TNAMED),
        object("_allOwnedNodes", "RooArgSet"),
        object(list, "RooLinkedList"),
    ];
    let infos = vec![info("RooWorkspace", members), set_of("vector<RooAbsArg*>")];
    let mut body = tnamed_bytes("w", "");
    body.extend(set_record(9, &0u32.to_be_bytes()));
    body.extend(2u16.to_be_bytes());
    body.extend(tobject_bytes());
    body.extend(n.to_be_bytes());
    body.extend(repeated(6 + body.len(), n, class, dataset));
    body.extend(tstr(list));
    (infos, record(1, &body))
}

/// `RooAbsData` with its name, title and data store.
fn abs_data() -> StreamerInfo {
    let store = pointer_to("_dstore", "RooAbsDataStore");
    info("RooAbsData", vec![base("TNamed", types::TNAMED), store])
}

fn assert_over_budget<T: std::fmt::Debug>(result: hep_root::Result<T>, budget: &str) {
    match result {
        Err(Error::Format { message, .. }) => assert!(message.contains(budget), "{message}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn base_classes_shared_over_and_over_are_looked_into_once() {
    // Each of 40 classes has the next one as a base class twice: 2^40 ways down from the first to the last.
    let mut infos = vec![set_of("vector<K0>")];
    for i in 0..40 {
        let next = format!("K{}", i + 1);
        let bases = vec![base(&next, types::BASE), base(&next, types::BASE)];
        infos.push(info(&format!("K{i}"), bases));
    }
    infos.push(info(
        "K40",
        vec![element(ElementKind::BasicType, "c", types::CHAR, "char")],
    ));
    let object = set_record(MEMBER_WISE, &member_wise(1, &[7; 64]));
    let read = ends("shared base classes", move || {
        roofit::parse_variables(&infos, "RooArgSet", &object, 0)
    });
    assert_over_budget(read, "bytes of memory per byte");
}

/// A `RooCompositeDataStore` record at displacement `at` with one component `n` times: another composite of the
/// kind when there are any `below`, else a store of 3 entries.
fn composite_store(at: usize, n: u32, below: u32) -> Vec<u8> {
    // The headers of the store and its map, the number of pairs and the first key.
    let first = at + 6 + 6 + 4 + 4;
    let component = if below == 0 {
        repeated(first, 1, "RooVectorDataStore", |_| {
            record(1, &3i32.to_be_bytes())
        })
    } else {
        repeated(first, 1, "RooCompositeDataStore", |at| {
            composite_store(at, n, below - 1)
        })
    };
    let mut map = n.to_be_bytes().to_vec();
    map.extend(0i32.to_be_bytes());
    map.extend(component);
    for key in 1..n {
        map.extend(key.to_be_bytes());
        map.extend((first as u32 + 2).to_be_bytes());
    }
    record(1, &record(9, &map))
}

#[test]
fn composite_stores_sharing_their_components_are_not_followed_without_end() {
    let workspace = |n: u32, below: u32| {
        let (mut infos, object) = workspace_listing("_dataList", 1, "RooAbsData", |at| {
            let mut body = tnamed_bytes("d", "");
            body.extend(repeated(
                at + 6 + body.len(),
                1,
                "RooCompositeDataStore",
                |at| composite_store(at, n, below),
            ));
            record(1, &body)
        });
        let map = container("_dataMap", stl::MAP, "map<int,RooAbsDataStore*>");
        infos.push(abs_data());
        infos.push(info("RooCompositeDataStore", vec![map]));
        infos.push(info("RooVectorDataStore", vec![integer("_nEntries")]));
        (infos, object)
    };
    let (infos, object) = workspace(5, 1);
    let w = roofit::parse_workspace(&infos, &object, 0).unwrap();
    assert_eq!(w.datasets[0].entries, Some(3 * 5 * 5));
    // 200^7 ways to the store with the entries.
    let (infos, object) = workspace(200, 6);
    let read = ends("shared components", move || {
        roofit::parse_workspace(&infos, &object, 0)
    });
    assert_over_budget(read, "too many references to follow");
}

#[test]
fn categories_shared_by_many_datasets_are_not_counted_without_end() {
    // `n` references to a histogram with `n` references to a category with `n` references to a state.
    let workspace = |n: u32| {
        // The record of a container of `n` references to one object, which starts at `at`.
        let container_of = |at: usize, class: &str, object: &dyn Fn(usize) -> Vec<u8>| {
            let mut body = n.to_be_bytes().to_vec();
            body.extend(repeated(at + 6 + 4, n, class, object));
            record(9, &body)
        };
        let category = |at: usize| {
            let states = container_of(at + 6, "RooCatType", &|_| record(1, &[]));
            record(3, &states)
        };
        let histogram = |at: usize| {
            let mut data = tnamed_bytes("h", "");
            data.extend(0u32.to_be_bytes());
            let mut body = record(1, &data);
            body.extend(1i32.to_be_bytes());
            let mut weights = 1u32.to_be_bytes().to_vec();
            weights.extend(0.5f64.to_be_bytes());
            body.extend(record(9, &weights));
            let set = at + 6 + body.len();
            body.extend(record(1, &container_of(set + 6, "RooCategory", &category)));
            record(3, &body)
        };
        let (mut infos, object) =
            workspace_listing("_embeddedDataList", n, "RooDataHist", histogram);
        let members = vec![
            base("RooAbsData", types::BASE),
            integer("_arrSize"),
            container("_wgt", stl::VECTOR, "vector<double>"),
            element(ElementKind::Object, "_vars", types::OBJECT, "RooArgSet"),
        ];
        let states = container("_types", stl::VECTOR, "vector<RooCatType*>");
        infos.push(abs_data());
        infos.push(info("RooDataHist", members));
        infos.push(info("RooCategory", vec![states]));
        for info in infos.iter_mut().rev().take(2) {
            info.version = 3;
        }
        infos.push(info("RooCatType", Vec::new()));
        (infos, object)
    };
    let (infos, object) = workspace(1);
    let w = roofit::parse_workspace(&infos, &object, 0).unwrap();
    assert_eq!(w.embedded_datasets[0].sum_entries, Some(0.5));
    let (infos, object) = workspace(4000);
    assert!(object.len() < 50_000, "{} bytes", object.len());
    let read = ends("shared categories", move || {
        roofit::parse_workspace(&infos, &object, 0)
    });
    assert_over_budget(read, "too many references to follow");
}

#[test]
fn objects_that_refer_to_themselves_are_refused_by_class() {
    // A set in a set, holding itself: its position is the first pointer's, after two headers and a count.
    let reference = 6 + 6 + 4 + 2u32;
    let mut inner = 1u32.to_be_bytes().to_vec();
    inner.extend(reference.to_be_bytes());
    let mut outer = 1u32.to_be_bytes().to_vec();
    outer.extend(wrap_ptr_new("RooArgSet", &set_record(9, &inner)));
    let infos = [set_of("vector<RooAbsArg*>")];
    let object = set_record(9, &outer);
    let table = hep_root::members::StreamerTable::new(&infos);
    let read = hep_root::members::parse_object(&table, "RooArgSet", &object, 0).unwrap();
    assert_eq!(read.objects().len(), 2);
    match roofit::parse_variables(&infos, "RooArgSet", &object, 0) {
        Err(Error::Unsupported(message)) => {
            assert!(
                message.starts_with("RooArgSet  where a RooRealVar"),
                "{message}"
            )
        }
        other => panic!("{other:?}"),
    }
    // A composite data store that is its own component.
    let (mut infos, object) = workspace_listing("_dataList", 1, "RooAbsData", |at| {
        let mut body = tnamed_bytes("d", "");
        let store = at + 6 + body.len();
        let mut map = 1u32.to_be_bytes().to_vec();
        map.extend(0i32.to_be_bytes());
        map.extend((store as u32 + 2).to_be_bytes());
        body.extend(wrap_ptr_new(
            "RooCompositeDataStore",
            &record(1, &record(9, &map)),
        ));
        record(1, &body)
    });
    let map = container("_dataMap", stl::MAP, "map<int,RooAbsDataStore*>");
    infos.push(abs_data());
    infos.push(info("RooCompositeDataStore", vec![map]));
    match roofit::parse_workspace(&infos, &object, 0) {
        Err(Error::Unsupported(message)) => {
            assert_eq!(message, "data store RooCompositeDataStore")
        }
        other => panic!("{other:?}"),
    }
}

/// An object of a test vector, with the streamer infos that reading it takes.
struct Sample {
    name: String,
    class: String,
    infos: Vec<StreamerInfo>,
    object: Vec<u8>,
    origin: u64,
}

impl Sample {
    fn read(&self, object: &[u8]) -> hep_root::Result<()> {
        self.read_with(&self.infos, object)
    }

    fn read_with(&self, infos: &[StreamerInfo], object: &[u8]) -> hep_root::Result<()> {
        let at = self.origin;
        match self.class.as_str() {
            "RooFitResult" => roofit::parse_fit_result(infos, object, at).map(drop),
            "RooDataHist" => roofit::parse_data_hist(infos, object, at).map(drop),
            "RooDataSet" => match roofit::parse_data_set(infos, object, at) {
                Err(Error::Unsupported(message)) if message.contains("external tree") => Ok(()),
                other => other.map(drop),
            },
            "RooHistPdf" => roofit::parse_hist_pdf(infos, object, at).map(drop),
            "RooFormulaVar" => roofit::parse_formula_var(infos, object, at).map(drop),
            "RooStats::ModelConfig" => roofit::parse_model_config(infos, object, at).map(drop),
            "RooStats::HypoTestResult" => {
                roofit::parse_hypo_test_result(infos, object, at).map(drop)
            }
            "RooStats::HypoTestInverterResult" => {
                roofit::parse_hypo_test_inverter_result(infos, object, at).map(drop)
            }
            "RooWorkspace" => roofit::parse_workspace(infos, object, at).map(drop),
            class => roofit::parse_variables(infos, class, object, at).map(drop),
        }
    }

    /// Reads a damaged object and requires every allocation to stay within what a buffer of its size may take.
    fn read_damaged(&self, infos: &[StreamerInfo], object: &[u8], damage: &str) {
        LARGEST.set(0);
        let _ = self.read_with(infos, object);
        // A vector grows to at most twice the memory it was charged for.
        let most = 2 * (64 * object.len() + (1 << 20));
        let largest = LARGEST.get();
        assert!(
            largest <= most,
            "{} with {damage}: allocated {largest}",
            self.name
        );
    }
}

/// The RooFit objects of two test vectors of up to `longest` bytes.
fn samples(longest: usize) -> Vec<Sample> {
    let mut samples = Vec::new();
    for file in ["roofit-6.34", "roofit_v06"] {
        let path = format!("{}/tests/vectors/{file}.root", env!("CARGO_MANIFEST_DIR"));
        let f = RootFile::open(LocalFile::open(path).unwrap()).unwrap();
        let infos = f.streamer_infos().unwrap();
        for key in f.keys().iter().filter(|k| k.class_name.starts_with("Roo")) {
            let (object, origin) = f.read_object(key).unwrap();
            if object.len() > longest {
                continue;
            }
            let mut sample = Sample {
                name: format!("{file} {}", key.name),
                class: key.class_name.clone(),
                infos: infos.clone(),
                object,
                origin,
            };
            sample.read(&sample.object).unwrap();
            for i in (0..infos.len()).rev() {
                let info = sample.infos.remove(i);
                if sample.read(&sample.object).is_err() {
                    sample.infos.insert(i, info);
                }
            }
            samples.push(sample);
        }
    }
    samples
}

/// Runs `check` on every sample, each on a thread of its own.
fn check_samples(longest: usize, check: impl Fn(&Sample) + Sync) {
    let samples = samples(longest);
    assert!(samples.len() >= 10, "{} samples", samples.len());
    std::thread::scope(|scope| {
        for sample in &samples {
            scope.spawn(|| check(sample));
        }
    });
}

#[test]
fn objects_cut_short_at_any_byte_are_errors() {
    check_samples(10_000, |sample| {
        for end in 0..sample.object.len() {
            let cut = sample.read(&sample.object[..end]);
            assert!(cut.is_err(), "{} cut at {end}", sample.name);
        }
    });
}

#[test]
fn objects_with_a_count_or_number_overwritten_end_within_their_memory() {
    let counts = [0, 0x3FFF_FFFF, 0x4000_0000, 0x7FFF_FFFF, 0xFFFF_FFFF_u32];
    let numbers = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX, -0.0];
    let mut patterns: Vec<Vec<u8>> = Vec::new();
    patterns.extend(counts.iter().map(|n| n.to_be_bytes().to_vec()));
    patterns.extend(numbers.iter().map(|x| x.to_be_bytes().to_vec()));
    check_samples(10_000, |sample| {
        let step = sample.object.len() / 700 + 1;
        for (i, pattern) in patterns.iter().enumerate() {
            for at in (i % step..sample.object.len() - pattern.len()).step_by(step) {
                let mut object = sample.object.clone();
                object[at..at + pattern.len()].copy_from_slice(pattern);
                sample.read_damaged(&sample.infos, &object, &format!("{pattern:x?} at {at}"));
            }
        }
    });
}

#[test]
fn objects_read_with_damaged_streamer_infos_end_within_their_memory() {
    fn retyped(e: &StreamerElement, type_code: i32) -> StreamerElement {
        StreamerElement {
            type_code,
            ..e.clone()
        }
    }
    fn renamed(e: &StreamerElement, type_name: &str) -> StreamerElement {
        StreamerElement {
            type_name: type_name.into(),
            ..e.clone()
        }
    }
    let codes = [
        -1,
        0,
        1,
        3,
        6,
        8,
        15,
        19,
        28,
        45,
        61,
        62,
        63,
        64,
        66,
        67,
        69,
        81,
        300,
        365,
        501,
        i32::MAX,
    ];
    let type_names = [
        "",
        "vector<",
        "map<int>",
        "vector<vector<vector<char>>>",
        "RooWorkspace*",
        "RooArgSet",
    ];
    check_samples(3000, |sample| {
        for (i, info) in sample.infos.iter().enumerate() {
            let class = &info.class;
            let mut infos = sample.infos.clone();
            infos.remove(i);
            match sample.read_with(&infos, &sample.object) {
                Err(Error::Unsupported(message)) => {
                    let named = message.contains(class.as_str());
                    assert!(named, "{} without {class}: {message}", sample.name);
                }
                other => panic!("{} without {class}: {other:?}", sample.name),
            }
            for version in [-1, 0, 1, info.version + 1, i32::MAX] {
                let mut infos = sample.infos.clone();
                infos[i].version = version;
                let damage = format!("{class} version {version}");
                sample.read_damaged(&infos, &sample.object, &damage);
            }
            for (j, e) in info.elements.iter().enumerate() {
                let mut elements: Vec<Option<StreamerElement>> = vec![None];
                elements.extend(codes.map(|code| Some(retyped(e, code))));
                elements.extend(type_names.map(|name| Some(renamed(e, name))));
                elements.extend([-1, 0, i32::MAX].map(|n| {
                    Some(StreamerElement {
                        array_length: n,
                        type_code: e.type_code % 20 + types::OFFSET_L,
                        base_version: Some(n),
                        ..e.clone()
                    })
                }));
                elements.push(Some(StreamerElement {
                    counter: None,
                    ..e.clone()
                }));
                // A class that is its own base.
                elements.push(Some(base(class, types::BASE)));
                for element in elements {
                    let damage = format!("{class}::{} as {element:?}", e.name);
                    let mut infos = sample.infos.clone();
                    infos[i].elements.splice(j..=j, element);
                    sample.read_damaged(&infos, &sample.object, &damage);
                }
            }
        }
    });
}

#[test]
fn a_fit_result_without_one_of_its_members_names_it() {
    let null = |name: &str, class: &str| (pointer_to(name, class), vec![0; 4]);
    let int = |name: &str| (integer(name), 7i32.to_be_bytes().to_vec());
    let double = |name: &str| (number(name), 0.25f64.to_be_bytes().to_vec());
    let history = container("_statusHistory", stl::VECTOR, "vector<pair<string,int> >");
    let members = [
        int("_status"),
        int("_covQual"),
        int("_numBadNLL"),
        double("_minNLL"),
        double("_edm"),
        null("_constPars", "RooArgList"),
        null("_initPars", "RooArgList"),
        null("_finalPars", "RooArgList"),
        null("_CM", "TMatrixTSym<double>"),
        null("_VM", "TMatrixTSym<double>"),
        null("_GC", "TVectorT<double>"),
        (history, record(9, &0u32.to_be_bytes())),
    ];
    // The fit result with only the members `kept`, in a record of version `version`.
    let read = |version: i32, kept: &dyn Fn(&str) -> bool| {
        let mut elements = vec![base("TNamed", types::TNAMED)];
        let mut body = tnamed_bytes("fit", "a fit");
        for (element, bytes) in members.iter().filter(|(e, _)| kept(&e.name)) {
            elements.push(element.clone());
            body.extend(bytes);
        }
        let infos = [StreamerInfo {
            version,
            ..info("RooFitResult", elements)
        }];
        roofit::parse_fit_result(&infos, &record(version as u16, &body), 0)
    };
    let fit = read(5, &|_| true).unwrap();
    assert_eq!((fit.status, fit.min_nll, fit.invalid_nll), (7, 0.25, 7));
    for (element, _) in &members {
        let result = read(5, &|name| name != element.name);
        if element.name == "_statusHistory" {
            assert!(result.unwrap().status_history.is_empty());
            continue;
        }
        match result {
            Err(Error::Unsupported(message)) => assert_eq!(
                message,
                format!("RooFitResult version 5 without {}", element.name)
            ),
            other => panic!("without {}: {other:?}", element.name),
        }
    }
    for version in [3, 6, 0x3FFF] {
        match read(version, &|_| true) {
            Err(Error::Unsupported(message)) => {
                let named = message.starts_with(&format!("RooFitResult version {version}"));
                assert!(named, "{message}")
            }
            other => panic!("version {version}: {other:?}"),
        }
    }
}

/// Where the big-endian doubles `values` follow one another in `object`.
fn find(object: &[u8], values: &[f64]) -> usize {
    let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_be_bytes()).collect();
    let mut places = object.windows(bytes.len());
    places.position(|window| window == bytes).unwrap()
}

#[test]
fn weights_and_edges_that_are_not_finite_are_given_as_they_are() {
    let samples = samples(3000);
    let sample = |name: &str| samples.iter().find(|s| s.name.ends_with(name)).unwrap();
    let odd = [
        f64::from_bits(0x7FF8_0000_0000_1234),
        f64::from_bits(0xFFF0_0000_0000_0001),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MAX,
        -0.0,
    ];
    let bits = |values: &[f64]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

    let histogram = sample(" standalone_dh");
    let read = |object: &[u8]| roofit::parse_data_hist(&histogram.infos, object, histogram.origin);
    let before = read(&histogram.object).unwrap();
    let at = find(&histogram.object, &before.weights);
    for x in odd {
        let mut object = histogram.object.clone();
        object[at..at + 8].copy_from_slice(&x.to_be_bytes());
        let after = read(&object).unwrap();
        assert_eq!(after.weights[0].to_bits(), x.to_bits());
        assert_eq!(bits(&after.weights[1..]), bits(&before.weights[1..]));
        assert_eq!(after.sum_entries.is_nan(), !x.is_finite(), "sum with {x}");
        assert_eq!(after.axes, before.axes);
    }
    for (i, axis) in before.axes.iter().enumerate() {
        let DataHistAxis::Real {
            min, max, uniform, ..
        } = axis
        else {
            continue;
        };
        let at = find(&histogram.object, &[*min, *max]);
        for x in odd {
            for end in 0..2 {
                let mut object = histogram.object.clone();
                object[at + 8 * end..][..8].copy_from_slice(&x.to_be_bytes());
                let after = match read(&object) {
                    Ok(after) => after,
                    // Other boundaries of the binning are inside the range now.
                    Err(Error::Unsupported(message)) if !uniform => {
                        assert!(message.contains("exceeding bound"), "{message}");
                        continue;
                    }
                    Err(e) => panic!("{e:?}"),
                };
                let DataHistAxis::Real {
                    min, max, edges, ..
                } = &after.axes[i]
                else {
                    panic!("{:?}", after.axes[i]);
                };
                assert_eq!([*min, *max][end].to_bits(), x.to_bits());
                assert_eq!(after.axes[i].len(), before.axes[i].len());
                let outer = [edges[0], edges[edges.len() - 1]];
                assert_eq!(bits(&outer), bits(&[*min, *max]));
            }
        }
    }

    let dataset = sample(" standalone_ds_vec");
    let read =
        |object: &[u8]| roofit::parse_data_set(&dataset.infos, object, dataset.origin).unwrap();
    let before = read(&dataset.object).weights.unwrap();
    let at = find(&dataset.object, &before);
    for x in odd {
        let mut object = dataset.object.clone();
        object[at..at + 8].copy_from_slice(&x.to_be_bytes());
        let after = read(&object).weights.unwrap();
        assert_eq!(after[0].to_bits(), x.to_bits());
        assert_eq!(bits(&after[1..]), bits(&before[1..]));
    }
}
