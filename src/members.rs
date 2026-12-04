//! Objects read member by member as the file's streamer infos describe them, which is what ROOT's
//! `TBuffer::ReadClassBuffer` does: each class's version header (a byte count, the version, and a checksum after a
//! version of 0 for a class without a `ClassDef`), its base classes and members in order, and an exact end at its
//! byte count. Classes whose `Streamer` ROOT writes by hand (`TObject`, `TNamed`, `TList`, `TObjArray`, `TRefArray`,
//! `TRef`, `TArrayD`, `TMatrixTSym<double>`, and the RooFit classes in `custom`) are read by hand, as their
//! `Streamer` reads them.
//!
//! Object pointers follow ROOT's rules (`TBufferFile::ReadObjectAny`): a null tag, a reference to an object read
//! earlier in the buffer (by the position of its byte count, plus 2), or a byte count, a class tag (a new class
//! name, or a reference to where that name was first written) and the object. Every object read through a pointer
//! is kept in `Reader::objects`, so references resolve, also to an object still being read.
//!
//! An unknown class, version or member kind is `Error::Unsupported` naming it; a count larger than the bytes left,
//! a byte count that does not end where the members do, or objects nested deeper than `DEEPEST` are errors that
//! name the byte offset.
//!
//! Both the object bytes and the streamer infos come from the file, so what one buffer can make the reader allocate
//! is bounded whatever the infos say. Class and member names are shared (`Name`), worked out once per streamer
//! element or class tag, never copied per object; a class tag's name is at most 1024 characters. Every object,
//! member and array value made is charged to a budget of `BUDGET_PER_BYTE` (64) bytes per byte of the buffer plus
//! `BUDGET_FLOOR` (1 MiB), and the read stops with an error once it is spent. So a buffer of `n` bytes makes the
//! reader hold at most about `64 n + 1 MiB` bytes of objects (twice that with the spare capacity of growing
//! vectors), plus its strings, which are no longer than the bytes they are read from. A fixed array of length 0 and
//! a member-wise container of a class without members, which ROOT would fill without reading a byte, are refused.

use std::collections::HashMap;
use std::sync::Arc;

use crate::cursor::{Cursor, BYTE_COUNT_MASK, CLASS_MASK, MAP_OFFSET, NEW_CLASS_TAG, STREAMED_MEMBER_WISE};
use crate::error::{Error, Result};
use crate::streamed::{counted_version, exact, tobject, values};
use crate::streamer_info::{stl, types, ElementKind, StreamerElement, StreamerInfo};

/// A member's value.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Value {
    /// A null object pointer.
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    /// A `TString`, `std::string` or `char*`.
    Str(String),
    /// An array or container of floating-point numbers.
    Doubles(Vec<f64>),
    /// Any other array or container.
    Array(Vec<Value>),
    /// An object streamed in place.
    Object(Box<Object>),
    /// An object read through an object pointer: its index in `Reader::objects`.
    Pointer(usize),
}

/// A class or member name, shared by every object and member that has it: one allocation per name in the file's
/// streamer infos or class tags, however many objects use it.
#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub(crate) struct Name(Arc<str>);

impl Name {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::ops::Deref for Name {
    type Target = str;
    fn deref(&self) -> &str {
        &self.0
    }
}

impl std::borrow::Borrow<str> for Name {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl From<&str> for Name {
    fn from(s: &str) -> Name {
        Name(Arc::from(s))
    }
}

impl From<String> for Name {
    fn from(s: String) -> Name {
        Name(Arc::from(s))
    }
}

impl PartialEq<str> for Name {
    fn eq(&self, other: &str) -> bool {
        &*self.0 == other
    }
}

impl PartialEq<&str> for Name {
    fn eq(&self, other: &&str) -> bool {
        &*self.0 == *other
    }
}

impl std::fmt::Debug for Name {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&*self.0, f)
    }
}

impl std::fmt::Display for Name {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// An object as read: its class, the class version it was written with, its base classes and its members in order.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Object {
    pub class: Name,
    pub version: i32,
    pub bases: Vec<Object>,
    pub members: Vec<(Name, Value)>,
}

impl Object {
    fn new(class: impl Into<Name>, version: i32) -> Object {
        Object { class: class.into(), version, bases: Vec::new(), members: Vec::new() }
    }

    fn with(mut self, name: &str, value: Value) -> Object {
        self.members.push((name.into(), value));
        self
    }

    /// The member `name` of this object or, when it has none, of its base classes (depth first).
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.members.iter().find(|(n, _)| n == name).map(|(_, v)| v).or_else(|| self.bases.iter().find_map(|b| b.get(name)))
    }

    /// The base class `class` (at any depth).
    pub fn base(&self, class: &str) -> Option<&Object> {
        self.bases.iter().find_map(|b| if b.class == class { Some(b) } else { b.base(class) })
    }

    /// Whether the object is of class `class` or derives from it.
    pub fn is(&self, class: &str) -> bool {
        self.class == class || self.base(class).is_some()
    }
}

/// A streamer info as the reader uses it: its class name normalised and every element's names worked out once.
pub(crate) struct Info {
    pub class: Name,
    pub version: i32,
    pub elements: Vec<Element>,
}

/// A streamer element with what the reader derives from it: its name, `Class::member` for messages, the class of
/// an object member or base (normalised, without `*`) and, for a container, its parsed type.
pub(crate) struct Element {
    pub e: StreamerElement,
    pub name: Name,
    pub what: Name,
    pub class: Name,
    ty: Option<Type>,
}

impl Info {
    fn new(info: StreamerInfo) -> Info {
        let class = Name::from(normalise(&info.class));
        let elements = info
            .elements
            .into_iter()
            .map(|e| {
                let of = if e.kind == ElementKind::Base { &e.name } else { e.type_name.trim_end_matches('*') };
                let ty = if matches!(e.type_code, types::STL | types::STL_POINTER) { parse_type(e.type_name.trim_end_matches('*')).ok() } else { None };
                Element { name: Name::from(e.name.as_str()), what: Name::from(format!("{}::{}", info.class, e.name)), class: Name::from(normalise(of)), ty, e }
            })
            .collect();
        Info { class, version: info.version, elements }
    }
}

/// The streamer infos of a file, by class (normalised, see `normalise`) and version, and by class and checksum.
pub(crate) struct Infos {
    list: Vec<Info>,
    by_version: HashMap<Name, HashMap<i32, usize>>,
    by_checksum: HashMap<Name, HashMap<u32, usize>>,
    nonzero: HashMap<Name, bool>,
}

impl Infos {
    pub fn new(list: &[StreamerInfo]) -> Infos {
        let mut by_version: HashMap<Name, HashMap<i32, usize>> = HashMap::new();
        let mut by_checksum: HashMap<Name, HashMap<u32, usize>> = HashMap::new();
        let mut nonzero = HashMap::new();
        let list: Vec<Info> = list
            .iter()
            .map(|info| {
                let checksum = info.checksum;
                (Info::new(info.clone()), checksum)
            })
            .enumerate()
            .map(|(i, (info, checksum))| {
                by_version.entry(info.class.clone()).or_default().entry(info.version).or_insert(i);
                by_checksum.entry(info.class.clone()).or_default().entry(checksum).or_insert(i);
                *nonzero.entry(info.class.clone()).or_insert(false) |= info.version != 0;
                info
            })
            .collect();
        Infos { list, by_version, by_checksum, nonzero }
    }

    fn at_version(&self, class: &str, version: i32) -> Option<&Info> {
        self.by_version.get(class).and_then(|m| m.get(&version)).map(|&i| &self.list[i])
    }

    fn at_checksum(&self, class: &str, checksum: u32) -> Option<&Info> {
        self.by_checksum.get(class).and_then(|m| m.get(&checksum)).map(|&i| &self.list[i])
    }
}

/// A C++ type name without `std::`, `const ` and the spaces ROOT puts around `<`, `>`, `,` and `*`.
pub(crate) fn normalise(name: &str) -> String {
    let name = name.replace("std::", "").replace("const ", "");
    let words: Vec<&str> = name.split_whitespace().collect();
    let mut out = String::new();
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            let prev = out.chars().last().unwrap_or(' ');
            let next = w.chars().next().unwrap_or(' ');
            if !matches!(prev, '<' | '>' | ',' | '*' | '&') && !matches!(next, '<' | '>' | ',' | '*' | '&') {
                out.push(' ');
            }
        }
        out.push_str(w);
    }
    out
}

/// The basic type code (`streamer_info::types`) of a C++ type name.
fn basic_code(name: &str) -> Option<i32> {
    use types::*;
    Some(match name {
        "bool" | "Bool_t" => BOOL,
        "char" | "Char_t" => CHAR,
        "unsigned char" | "UChar_t" => UCHAR,
        "short" | "Short_t" => SHORT,
        "unsigned short" | "UShort_t" => USHORT,
        "int" | "Int_t" => INT,
        "unsigned int" | "unsigned" | "UInt_t" => UINT,
        "long" | "Long_t" => LONG,
        "unsigned long" | "ULong_t" => ULONG,
        "long long" | "Long64_t" => LONG64,
        "unsigned long long" | "ULong64_t" => ULONG64,
        "float" | "Float_t" => FLOAT,
        "double" | "Double_t" => DOUBLE,
        "Double32_t" => DOUBLE32,
        "Float16_t" => FLOAT16,
        _ => return None,
    })
}

/// The type of a container's element, from its type name.
#[derive(Debug, Clone, PartialEq)]
enum Type {
    Basic(i32),
    StdString,
    TString,
    Pointer(String),
    Class(String),
    Stl { kind: i32, args: Vec<Type> },
}

/// The arguments of a template name `outer<a,b>`, split at its top-level commas.
fn template_args(name: &str) -> Option<(&str, Vec<&str>)> {
    let open = name.find('<')?;
    if !name.ends_with('>') {
        return None;
    }
    let inner = &name[open + 1..name.len() - 1];
    let mut args = Vec::new();
    let (mut depth, mut from) = (0i32, 0);
    for (i, ch) in inner.char_indices() {
        match ch {
            '<' => depth += 1,
            '>' => depth -= 1,
            ',' if depth == 0 => {
                args.push(&inner[from..i]);
                from = i + 1;
            }
            _ => {}
        }
    }
    args.push(&inner[from..]);
    Some((&name[..open], args))
}

/// The longest type name parsed; deeper or longer names are refused (a name is parsed recursively).
const LONGEST_TYPE_NAME: usize = 1024;

fn parse_type(name: &str) -> Result<Type> {
    let name = normalise(name);
    if name.len() > LONGEST_TYPE_NAME {
        return Err(Error::Unsupported(format!("type name of {} characters", name.len())));
    }
    parse_normalised(&name)
}

fn parse_normalised(name: &str) -> Result<Type> {
    if let Some(class) = name.strip_suffix('*') {
        if class.ends_with('*') || basic_code(class).is_some() || class.contains('<') && stl_kind(class).is_some() {
            return Err(Error::Unsupported(format!("container element {name}")));
        }
        return Ok(Type::Pointer(class.to_string()));
    }
    if let Some(code) = basic_code(name) {
        return Ok(Type::Basic(code));
    }
    match name {
        "string" => return Ok(Type::StdString),
        "TString" => return Ok(Type::TString),
        _ => {}
    }
    if let Some(kind) = stl_kind(name) {
        let (_, args) = template_args(name).ok_or_else(|| Error::Unsupported(format!("container {name}")))?;
        let args = args.into_iter().map(parse_normalised).collect::<Result<Vec<_>>>()?;
        let wanted = if is_map(kind) { 2 } else { 1 };
        // Allocators and comparators after the element types are not streamed.
        if args.len() < wanted {
            return Err(Error::Unsupported(format!("container {name}")));
        }
        return Ok(Type::Stl { kind, args: args[..wanted].to_vec() });
    }
    Ok(Type::Class(name.to_string()))
}

/// The container kind of a template name, for the containers this reader reads.
fn stl_kind(name: &str) -> Option<i32> {
    let outer = &name[..name.find('<')?];
    Some(match outer {
        "vector" => stl::VECTOR,
        "list" => stl::LIST,
        "deque" => stl::DEQUE,
        "map" => stl::MAP,
        "multimap" => stl::MULTIMAP,
        "set" => stl::SET,
        "multiset" => stl::MULTISET,
        "unordered_set" => stl::UNORDERED_SET,
        "unordered_multiset" => stl::UNORDERED_MULTISET,
        "unordered_map" => stl::UNORDERED_MAP,
        "unordered_multimap" => stl::UNORDERED_MULTIMAP,
        _ => return None,
    })
}

fn is_map(kind: i32) -> bool {
    matches!(kind, stl::MAP | stl::MULTIMAP | stl::UNORDERED_MAP | stl::UNORDERED_MULTIMAP)
}

/// The name of a container's value class: the element class of a sequence, `pair<K,V>` of a map.
fn value_class(kind: i32, args: &[Type]) -> Option<String> {
    fn name(t: &Type) -> String {
        match t {
            Type::Basic(code) => basic_name(*code).to_string(),
            Type::StdString => "string".into(),
            Type::TString => "TString".into(),
            Type::Pointer(c) => format!("{c}*"),
            Type::Class(c) => c.clone(),
            Type::Stl { kind, args } => {
                let outer = match *kind {
                    stl::VECTOR => "vector",
                    stl::LIST => "list",
                    stl::DEQUE => "deque",
                    stl::MAP => "map",
                    stl::MULTIMAP => "multimap",
                    stl::SET => "set",
                    stl::MULTISET => "multiset",
                    stl::UNORDERED_SET => "unordered_set",
                    stl::UNORDERED_MULTISET => "unordered_multiset",
                    stl::UNORDERED_MAP => "unordered_map",
                    _ => "unordered_multimap",
                };
                format!("{outer}<{}>", args.iter().map(name).collect::<Vec<_>>().join(","))
            }
        }
    }
    if is_map(kind) {
        Some(format!("pair<{},{}>", name(&args[0]), name(&args[1])))
    } else {
        match &args[0] {
            Type::Class(c) => Some(c.clone()),
            _ => None,
        }
    }
}

fn basic_name(code: i32) -> &'static str {
    use types::*;
    match code {
        BOOL => "bool",
        CHAR => "char",
        UCHAR => "unsigned char",
        SHORT => "short",
        USHORT => "unsigned short",
        INT => "int",
        UINT => "unsigned int",
        LONG => "long",
        ULONG => "unsigned long",
        LONG64 => "Long64_t",
        ULONG64 => "ULong64_t",
        FLOAT => "float",
        DOUBLE32 => "Double32_t",
        FLOAT16 => "Float16_t",
        _ => "double",
    }
}

/// How many objects may be nested in one another (through members, containers and pointers) before the reader
/// stops: ROOT's own recursion has no bound, this reader's stack has. A workspace's pdfs and variables point to one
/// another and each is read where it is first met, so nesting grows with the size of the graph: 3,247 in the
/// deepest public Combine workspace seen (ROOT 5.28).
pub(crate) const DEEPEST: usize = 10_000;

/// The stack `on_deep_stack` gives the reader: room for `DEEPEST` levels, which take up to about 12 KiB each in an
/// unoptimised build (1.3 KiB optimised), measured on that workspace.
const STACK: usize = DEEPEST * 16 * 1024 + (1 << 20);

/// Runs `read` on a thread of its own whose stack holds `DEEPEST` levels of nesting (the caller's may not: a test
/// thread has 2 MiB).
pub(crate) fn on_deep_stack<T: Send>(read: impl FnOnce() -> Result<T> + Send) -> Result<T> {
    std::thread::scope(|scope| {
        let reader = std::thread::Builder::new()
            .name("hep-root RooFit reader".into())
            .stack_size(STACK)
            .spawn_scoped(scope, read)
            .map_err(|e| Error::Unsupported(format!("cannot start a reader thread with a {STACK}-byte stack: {e}")))?;
        reader.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

/// Classes whose `Streamer` reads the layout of their streamer info only from a version on (older versions have a
/// layout written by hand, which this reader does not read).
const CLASS_BUFFER_FROM: &[(&str, i32)] = &[
    ("TAttAxis", 4),
    ("TAxis", 6),
    ("TH1", 3),
    ("TH2", 3),
    ("TH1C", 2),
    ("TH1S", 2),
    ("TH1I", 2),
    ("TH1F", 2),
    ("TH1D", 2),
    ("TTree", 5),
    ("TBranch", 10),
    ("TLeaf", 2),
    ("TVectorT<double>", 2),
    ("TMatrixT<double>", 3),
    ("RooFitResult", 4),
    ("RooDataHist", 3),
    ("RooDataSet", 2),
    ("RooBinning", 2),
];

/// The object reader over one buffer.
pub(crate) struct Reader<'i> {
    infos: &'i Infos,
    /// Objects read through object pointers, by index (`Value::Pointer`); `None` while one is being read.
    pub objects: Vec<Option<Object>>,
    /// Object index by the buffer position ROOT's references name.
    tags: HashMap<u64, usize>,
    /// Class names (normalised) by the buffer position class references name.
    classes: HashMap<u64, Name>,
    depth: usize,
    /// The memory the objects and values made so far may still take, in bytes (see `BUDGET_PER_BYTE`).
    budget: usize,
}

/// Counter members read so far in an object (with its bases), for arrays counted by them.
type Counters = Vec<(Name, i64)>;

/// The memory the reader's objects and values may take per byte of the buffer it reads, on top of `BUDGET_FLOOR`.
/// Every object, member and array value it makes is charged at its size in memory (`Object`, a member's name and
/// value, `Value`), whatever the streamer infos say; strings are not charged, being no longer than the bytes they
/// are read from. The 612 fit results, sets and workspaces of the real files this was checked on (written by ROOT
/// 5.22 to 6.38) took at most 24 bytes per byte (21 for the buffers above a kilobyte), so 64 leaves room; a vector's
/// spare capacity can at most double what is charged.
pub(crate) const BUDGET_PER_BYTE: usize = 64;
pub(crate) const BUDGET_FLOOR: usize = 1 << 20;

/// The longest class name a class tag may give (a name is hashed and compared per object that refers to it).
const LONGEST_CLASS_NAME: usize = LONGEST_TYPE_NAME;

const OBJECT: usize = std::mem::size_of::<Object>();
const MEMBER: usize = std::mem::size_of::<(Name, Value)>();
const VALUE: usize = std::mem::size_of::<Value>();

impl<'i> Reader<'i> {
    /// A reader of a buffer of `len` bytes.
    pub fn new(infos: &'i Infos, len: usize) -> Reader<'i> {
        let budget = len.saturating_mul(BUDGET_PER_BYTE).saturating_add(BUDGET_FLOOR);
        Reader { infos, objects: Vec::new(), tags: HashMap::new(), classes: HashMap::new(), depth: 0, budget }
    }

    /// Charges `bytes` of memory to the buffer's budget: an error once it is spent.
    fn charge(&mut self, c: &Cursor, bytes: usize) -> Result<()> {
        match self.budget.checked_sub(bytes) {
            Some(left) => {
                self.budget = left;
                Ok(())
            }
            None => Err(c.error(format!("the objects read would take more than {BUDGET_PER_BYTE} bytes of memory per byte of the buffer"))),
        }
    }

    /// `n` things of `size` bytes each.
    fn charge_n(&mut self, c: &Cursor, n: usize, size: usize) -> Result<()> {
        self.charge(c, n.saturating_mul(size))
    }

    /// The object a key holds, of class `class`, read by its class's `Streamer`; returns its index in `objects`.
    /// ROOT registers it as the object at buffer position 1 before reading it (`TKey`'s `MapObject`), so references
    /// to it from inside resolve.
    pub fn top(&mut self, c: &mut Cursor, class: &str) -> Result<usize> {
        let index = self.objects.len();
        self.objects.push(None);
        self.tags.insert(1, index);
        let object = self.class(c, class)?;
        self.objects[index] = Some(object);
        Ok(index)
    }

    /// Whether the file has a streamer info of `class`.
    pub fn has_info(&self, class: &str) -> bool {
        self.infos.nonzero.contains_key(class)
    }

    /// The object at `index` of `objects`.
    pub fn object(&self, index: usize) -> Result<&Object> {
        self.objects.get(index).and_then(Option::as_ref).ok_or_else(|| Error::Unsupported(format!("object {index} not read")))
    }

    /// The object behind pointer value `value`, `None` for a null pointer; an error for anything else.
    pub fn pointee<'a>(&'a self, value: &'a Value, what: &str) -> Result<Option<&'a Object>> {
        match value {
            Value::Null => Ok(None),
            Value::Pointer(i) => match self.objects.get(*i) {
                Some(Some(o)) => Ok(Some(o)),
                _ => Err(Error::Unsupported(format!("{what}: a reference to an object still being read"))),
            },
            Value::Object(o) => Ok(Some(o)),
            other => Err(Error::Unsupported(format!("{what} is not an object ({})", kind_of(other)))),
        }
    }

    fn enter(&mut self, c: &Cursor) -> Result<()> {
        self.depth += 1;
        if self.depth > DEEPEST {
            return Err(c.error(format!("objects nested more than {DEEPEST} deep")));
        }
        Ok(())
    }

    /// An object pointer (`TBufferFile::ReadObjectAny`).
    pub fn pointer(&mut self, c: &mut Cursor) -> Result<Value> {
        let beginning = c.displacement();
        let first = c.u32()?;
        if first == 0 {
            return Ok(Value::Null);
        }
        if first & BYTE_COUNT_MASK == 0 || first == NEW_CLASS_TAG {
            if first & CLASS_MASK != 0 {
                return Err(c.error(format!("class tag {first:#x} without a byte count")));
            }
            return match self.tags.get(&(first as u64)) {
                Some(&i) => Ok(Value::Pointer(i)),
                None => Err(c.error(format!("reference {first} to no object read before it"))),
            };
        }
        let count = (first & !BYTE_COUNT_MASK) as usize;
        let end = c.pos().checked_add(count).filter(|&end| end <= c.pos() + c.remaining()).ok_or_else(|| c.error(format!("object byte count {count} runs past the buffer")))?;
        let tag_position = c.displacement();
        let tag = c.u32()?;
        let class = if tag == NEW_CLASS_TAG {
            let name = c.cstring()?;
            if name.len() > LONGEST_CLASS_NAME {
                return Err(Error::Unsupported(format!("class name of {} characters", name.len())));
            }
            let name = Name::from(normalise(&name));
            self.classes.insert(tag_position.saturating_add(MAP_OFFSET), name.clone());
            name
        } else if tag & CLASS_MASK != 0 {
            let at = (tag & !CLASS_MASK) as u64;
            self.classes.get(&at).cloned().ok_or_else(|| c.error(format!("class reference {at} to no class name read before it")))?
        } else {
            return Err(c.error(format!("object tag {tag:#x} after a byte count")));
        };
        if c.pos() > end {
            return Err(c.error(format!("class name of {class} runs past its object's byte count")));
        }
        self.charge(c, OBJECT + 32)?;
        let index = self.objects.len();
        self.objects.push(None);
        self.tags.insert(beginning.saturating_add(MAP_OFFSET), index);
        let object = self.class(c, &class)?;
        if c.pos() != end {
            return Err(c.error(format!("{class} object ends {} bytes from its byte count", c.pos() as i64 - end as i64)));
        }
        self.objects[index] = Some(object);
        Ok(Value::Pointer(index))
    }

    /// An object of `class` streamed by its class's `Streamer`, version header included.
    pub fn class(&mut self, c: &mut Cursor, class: &str) -> Result<Object> {
        // The object, boxed or kept, and the few members a hand-written `Streamer` gives it.
        self.charge(c, 2 * OBJECT + 4 * MEMBER)?;
        self.enter(c)?;
        let object = self.dispatch(c, class);
        self.depth -= 1;
        object
    }

    fn dispatch(&mut self, c: &mut Cursor, class: &str) -> Result<Object> {
        match class {
            "TObject" => self.tobject(c),
            "TNamed" => self.tnamed(c),
            "TString" => Ok(Object::new("TString", 0).with("fString", Value::Str(c.string()?))),
            "TList" | "THashList" => self.tlist(c, class),
            "TObjArray" => self.tobjarray(c),
            "TRefArray" => self.trefarray(c),
            "TRef" => self.tref(c),
            "TArrayC" | "TArrayS" | "TArrayI" | "TArrayL" | "TArrayL64" | "TArrayF" | "TArrayD" => self.tarray(c, class),
            "TMatrixTSym<double>" => self.matrix_sym(c),
            _ => crate::custom::read(self, c, class),
        }
    }

    /// `ReadClassBuffer`: the version header, then the members the streamer info of that version lists.
    pub fn class_buffer(&mut self, c: &mut Cursor, class: &str) -> Result<Object> {
        let (version, checksum, end) = self.version(c, class)?;
        self.members(c, class, version, checksum, end)
    }

    /// A version header with its byte count, and the checksum after a version of 0 for a class without a `ClassDef`
    /// (one whose streamer infos have a version other than 0, as `TBufferFile::ReadVersion` decides).
    pub fn version(&mut self, c: &mut Cursor, class: &str) -> Result<(i32, Option<u32>, usize)> {
        let (version, end) = counted_version(c, class)?;
        let version = version as i16 as i32;
        let checksum = if version <= 0 && self.infos.nonzero.get(class).copied().unwrap_or(true) { Some(c.u32()?) } else { None };
        Ok((version, checksum, end))
    }

    /// The members of `class` at `version` (or with `checksum`), ending exactly at `end`.
    pub fn members(&mut self, c: &mut Cursor, class: &str, version: i32, checksum: Option<u32>, end: usize) -> Result<Object> {
        if let Some(&(_, from)) = CLASS_BUFFER_FROM.iter().find(|(name, _)| *name == class) {
            if version < from {
                return Err(Error::Unsupported(format!("{class} version {version} (its layout before version {from} is not read)")));
            }
        }
        let infos = self.infos;
        let info = match checksum {
            Some(sum) => infos.at_checksum(class, sum).ok_or_else(|| Error::Unsupported(format!("{class}: no streamer info with checksum {sum:#x} in the file")))?,
            None => infos.at_version(class, version).ok_or_else(|| Error::Unsupported(format!("{class} version {version}: no streamer info in the file")))?,
        };
        let mut object = Object::new(info.class.clone(), info.version);
        let mut counters = Counters::new();
        self.elements(c, info, &mut object, &mut counters)?;
        exact(c, end, class, version.max(0) as u16)?;
        Ok(object)
    }

    fn elements(&mut self, c: &mut Cursor, info: &Info, object: &mut Object, counters: &mut Counters) -> Result<()> {
        for el in &info.elements {
            if el.e.kind == ElementKind::Base {
                let base = match el.e.type_code {
                    types::TOBJECT => self.tobject(c)?,
                    types::TNAMED => self.tnamed(c)?,
                    types::BASE => self.class(c, &el.class)?,
                    other => return Err(Error::Unsupported(format!("{}: base class {} of type {other}", info.class, el.name))),
                };
                collect_counters(&base, counters);
                object.bases.push(base);
            } else {
                self.charge(c, MEMBER)?;
                let value = self.member(c, el, el.e.type_code, counters)?;
                if el.e.type_code == types::COUNTER {
                    if let Value::Int(n) = value {
                        counters.push((el.name.clone(), n));
                    }
                }
                object.members.push((el.name.clone(), value));
            }
        }
        Ok(())
    }

    /// One member, of type `t` (the element's own, or the type of one item of an array of objects), as
    /// `TStreamerInfo::ReadBuffer` reads it.
    fn member(&mut self, c: &mut Cursor, el: &Element, t: i32, counters: &Counters) -> Result<Value> {
        use types::*;
        let e = &el.e;
        let unsupported = || Error::Unsupported(format!("{} of type {t} ({})", el.what, e.type_name));
        let length = || match usize::try_from(e.array_length) {
            Ok(n) if n > 0 => Ok(n),
            _ => Err(Error::Unsupported(format!("{}: fixed array of length {}", el.what, e.array_length))),
        };
        match t {
            CHAR..=FLOAT16 => self.basic(c, t, &el.name, &e.title),
            _ if OFFSET_L < t && t < OFFSET_P => {
                let n = length()?;
                self.basics(c, t - OFFSET_L, n, &el.name, &e.title)
            }
            _ if OFFSET_P < t && t < OFFSET_P + 20 => {
                let name = e.counter.as_ref().map(|k| k.name.as_str()).unwrap_or_default();
                let n = counters.iter().rev().find(|(k, _)| k == name).map(|(_, n)| *n).ok_or_else(|| c.error(format!("{}: no counter {name} read before it", el.what)))?;
                let n = usize::try_from(n).map_err(|_| c.error(format!("{}: count {n}", el.what)))?;
                if c.u8()? == 0 {
                    return Ok(Value::Null);
                }
                self.basics(c, t - OFFSET_P, n, &el.name, &e.title)
            }
            OBJECT | ANY | OBJECT_P_NOT_NULL | ANY_P_NOT_NULL => Ok(Value::Object(Box::new(self.class(c, &el.class)?))),
            OBJECT_POINTER | ANY_POINTER => self.pointer(c),
            TSTRING => Ok(Value::Str(c.string()?)),
            TOBJECT => Ok(Value::Object(Box::new(self.tobject(c)?))),
            TNAMED => Ok(Value::Object(Box::new(self.tnamed(c)?))),
            _ if t == e.type_code && ((OFFSET_L + OBJECT..=OFFSET_L + TNAMED).contains(&t) || t == OFFSET_L + ANY_P_NOT_NULL || t == OFFSET_L + ANY_POINTER) => {
                let n = length()?;
                let mut out = Vec::new();
                for _ in 0..n {
                    // Each element takes at least a byte.
                    if c.remaining() == 0 {
                        return Err(c.error(format!("{}: {n} elements past the buffer", el.what)));
                    }
                    self.charge(c, VALUE)?;
                    out.push(self.member(c, el, t - OFFSET_L, counters)?);
                }
                Ok(Value::Array(out))
            }
            STL | STL_POINTER if t == e.type_code => self.stl_member(c, el),
            STREAM_LOOP if t == e.type_code => self.stream_loop(c, el, counters),
            _ => Err(unsupported()),
        }
    }

    /// A basic value of type `code`.
    fn basic(&mut self, c: &mut Cursor, code: i32, name: &str, title: &str) -> Result<Value> {
        use types::*;
        Ok(match code {
            CHAR => Value::Int(c.u8()? as i8 as i64),
            SHORT => Value::Int(c.i16()? as i64),
            INT | COUNTER => Value::Int(c.i32()? as i64),
            LONG | LONG64 => Value::Int(c.i64()?),
            UCHAR => Value::UInt(c.u8()? as u64),
            USHORT => Value::UInt(c.u16()? as u64),
            UINT => Value::UInt(c.u32()? as u64),
            BITS => {
                let bits = c.u32()?;
                const IS_REFERENCED: u32 = 1 << 4;
                if bits & IS_REFERENCED != 0 {
                    c.u16()?;
                }
                Value::UInt(bits as u64)
            }
            ULONG | ULONG64 => Value::UInt(c.u64()?),
            BOOL => Value::Bool(c.u8()? != 0),
            FLOAT => Value::Float(c.f32()? as f64),
            DOUBLE => Value::Float(c.f64()?),
            DOUBLE32 | FLOAT16 => {
                if has_range(title) {
                    return Err(Error::Unsupported(format!("{} {name} with a range ({})", basic_name(code), title.trim())));
                }
                Value::Float(c.f32()? as f64)
            }
            CHAR_STAR => {
                let n = c.i32()?;
                let n = usize::try_from(n).unwrap_or(0);
                Value::Str(String::from_utf8_lossy(c.bytes(n)?).into_owned())
            }
            _ => return Err(Error::Unsupported(format!("{name} of basic type {code}"))),
        })
    }

    /// `n` basic values of type `code`.
    fn basics(&mut self, c: &mut Cursor, code: i32, n: usize, name: &str, title: &str) -> Result<Value> {
        use types::*;
        let width = match code {
            CHAR | UCHAR | BOOL => 1,
            SHORT | USHORT => 2,
            INT | COUNTER | UINT | FLOAT | BITS | DOUBLE32 | FLOAT16 => 4,
            LONG | LONG64 | ULONG | ULONG64 | DOUBLE => 8,
            _ => return Err(Error::Unsupported(format!("{name}: array of type {code}"))),
        };
        if matches!(code, DOUBLE32 | FLOAT16) && has_range(title) {
            return Err(Error::Unsupported(format!("{} {name} with a range ({})", basic_name(code), title.trim())));
        }
        if n.checked_mul(width).is_none_or(|b| b > c.remaining()) {
            return Err(c.error(format!("{name}: {n} values of {width} bytes, {} bytes remain", c.remaining())));
        }
        match code {
            DOUBLE => {
                self.charge_n(c, n, 8)?;
                Ok(Value::Doubles(values(c, n, 8, name, |c| c.f64())?))
            }
            FLOAT | DOUBLE32 | FLOAT16 => {
                self.charge_n(c, n, 8)?;
                Ok(Value::Doubles(values(c, n, 4, name, |c| Ok(c.f32()? as f64))?))
            }
            _ => {
                self.charge_n(c, n, VALUE)?;
                (0..n).map(|_| self.basic(c, code, name, title)).collect::<Result<Vec<_>>>().map(Value::Array)
            }
        }
    }

    /// A container member (`kSTL`, `kSTLp`): a `std::string`, or a container's version header (with the member-wise
    /// bit when ROOT streamed it member-wise), its size and elements.
    fn stl_member(&mut self, c: &mut Cursor, el: &Element) -> Result<Value> {
        let (stl_type, _) = el.e.stl.unwrap_or((0, 0));
        let t = match &el.ty {
            Some(t) => t,
            None => return Err(parse_type(el.e.type_name.trim_end_matches('*')).err().unwrap_or_else(|| Error::Unsupported(format!("{}: container of type {}", el.what, el.e.type_name)))),
        };
        if stl_type == types::STL_STRING || *t == Type::StdString {
            let (_, end) = counted_version(c, &el.name)?;
            let s = c.string()?;
            exact(c, end, &el.what, 0)?;
            return Ok(Value::Str(s));
        }
        let Type::Stl { kind, args } = t else {
            return Err(Error::Unsupported(format!("{}: container of type {}", el.what, el.e.type_name)));
        };
        self.container(c, *kind, args, &el.what)
    }

    /// A container with its version header: member-wise (the value class's version, then each member of every
    /// element in turn) or object-wise (each element in turn).
    fn container(&mut self, c: &mut Cursor, kind: i32, args: &[Type], what: &str) -> Result<Value> {
        self.enter(c)?;
        let out = self.container_inner(c, kind, args, what);
        self.depth -= 1;
        out
    }

    fn container_inner(&mut self, c: &mut Cursor, kind: i32, args: &[Type], what: &str) -> Result<Value> {
        let (version, end) = counted_version(c, what)?;
        let value = if version & STREAMED_MEMBER_WISE != 0 {
            let class = value_class(kind, args).ok_or_else(|| Error::Unsupported(format!("{what}: member-wise container of {args:?}")))?;
            let class = normalise(&class);
            let v = c.i16()? as i32;
            let checksum = if v <= 0 { Some(c.u32()?) } else { None };
            let n = crate::streamed::count(c, what)?;
            if n == 0 {
                // ROOT needs no streamer info of the value class for an empty container, and may not have written one.
                exact(c, end, what, version & !STREAMED_MEMBER_WISE)?;
                return Ok(Value::Array(Vec::new()));
            }
            let infos = self.infos;
            let found = match checksum {
                Some(sum) => infos.at_checksum(&class, sum),
                None => infos.at_version(&class, v),
            };
            let made;
            let info = match found {
                Some(info) => info,
                None => {
                    made = pair_info(kind, args).ok_or_else(|| match checksum {
                        Some(sum) => Error::Unsupported(format!("{what}: no streamer info of {class} with checksum {sum:#x}")),
                        None => Error::Unsupported(format!("{what}: no streamer info of {class} version {v}")),
                    })?;
                    &made
                }
            };
            if info.elements.iter().any(|el| el.e.kind == ElementKind::Base) {
                return Err(Error::Unsupported(format!("{what}: member-wise container of {class}, which has base classes")));
            }
            if let Some(el) = info.elements.iter().find(|el| is_fixed_array(el.e.type_code) && el.e.array_length <= 0) {
                return Err(Error::Unsupported(format!("{}: fixed array of length {}", el.what, el.e.array_length)));
            }
            if info.elements.is_empty() {
                // ROOT would make `n` objects without reading a byte.
                return Err(Error::Unsupported(format!("{what}: member-wise container of {class}, which has no members")));
            }
            if n > c.remaining() {
                return Err(c.error(format!("{what}: {n} elements, {} bytes remain", c.remaining())));
            }
            self.charge_n(c, n, OBJECT + VALUE + info.elements.len().saturating_mul(MEMBER))?;
            let mut objects: Vec<Object> = (0..n).map(|_| Object::new(info.class.clone(), info.version)).collect();
            let counters = Counters::new();
            for el in &info.elements {
                if el.e.type_code == types::STL {
                    // A container or string member of the value class: one version header around that member of
                    // every element, each without a header of its own.
                    let (v, member_end) = counted_version(c, &el.what)?;
                    if v & STREAMED_MEMBER_WISE != 0 {
                        return Err(Error::Unsupported(format!("{what}: {} streamed member-wise inside a member-wise container", el.what)));
                    }
                    let string = el.e.stl.is_some_and(|(kind, _)| kind == types::STL_STRING);
                    for object in objects.iter_mut() {
                        let value = match &el.ty {
                            _ if string => Value::Str(c.string()?),
                            Some(Type::StdString) => Value::Str(c.string()?),
                            Some(Type::Stl { kind, args }) => self.elements_of(c, *kind, args, &el.what)?,
                            _ => return Err(Error::Unsupported(format!("{what}: {} of type {}", el.what, el.e.type_name))),
                        };
                        object.members.push((el.name.clone(), value));
                    }
                    exact(c, member_end, &el.what, v)?;
                    continue;
                }
                for object in objects.iter_mut() {
                    let value = self.member(c, el, el.e.type_code, &counters)?;
                    object.members.push((el.name.clone(), value));
                }
            }
            Value::Array(objects.into_iter().map(|o| Value::Object(Box::new(o))).collect())
        } else {
            self.elements_of(c, kind, args, what)?
        };
        exact(c, end, what, version & !STREAMED_MEMBER_WISE)?;
        Ok(value)
    }

    /// A container's size and its elements, object-wise, without a version header (as inside another container).
    fn elements_of(&mut self, c: &mut Cursor, kind: i32, args: &[Type], what: &str) -> Result<Value> {
        let n = crate::streamed::count(c, what)?;
        if is_map(kind) {
            if n > c.remaining() / 2 {
                return Err(c.error(format!("{what}: {n} pairs, {} bytes remain", c.remaining())));
            }
            self.charge_n(c, n, OBJECT + VALUE + 2 * MEMBER)?;
            let class = Name::from(value_class(kind, args).unwrap_or_default());
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                let first = self.element(c, &args[0], what)?;
                let second = self.element(c, &args[1], what)?;
                out.push(Value::Object(Box::new(Object::new(class.clone(), 0).with("first", first).with("second", second))));
            }
            return Ok(Value::Array(out));
        }
        match &args[0] {
            Type::Basic(code) => self.basics(c, *code, n, what, ""),
            t => {
                if n > c.remaining() {
                    return Err(c.error(format!("{what}: {n} elements, {} bytes remain", c.remaining())));
                }
                self.charge_n(c, n, VALUE)?;
                (0..n).map(|_| self.element(c, t, what)).collect::<Result<Vec<_>>>().map(Value::Array)
            }
        }
    }

    /// One element of a container, object-wise.
    fn element(&mut self, c: &mut Cursor, t: &Type, what: &str) -> Result<Value> {
        match t {
            Type::Basic(code) => self.basic(c, *code, what, ""),
            Type::StdString | Type::TString => Ok(Value::Str(c.string()?)),
            Type::Pointer(_) => self.pointer(c),
            Type::Class(class) => Ok(Value::Object(Box::new(self.class(c, class)?))),
            Type::Stl { kind, args } => {
                self.enter(c)?;
                let out = self.elements_of(c, *kind, args, what);
                self.depth -= 1;
                out
            }
        }
    }

    /// `TClass* fArr; //[n]` or `TClass** fArr; //[n]` (`kStreamLoop`): a version header, then the counted objects,
    /// each by its class's `Streamer` (or as an object pointer).
    fn stream_loop(&mut self, c: &mut Cursor, el: &Element, counters: &Counters) -> Result<Value> {
        let what = &el.what;
        let (version, end) = counted_version(c, what)?;
        let name = el.e.counter.as_ref().map(|k| k.name.as_str()).unwrap_or_default();
        let n = counters.iter().rev().find(|(k, _)| k == name).map(|(_, n)| *n).ok_or_else(|| c.error(format!("{what}: no counter {name} read before it")))?;
        let n = usize::try_from(n).map_err(|_| c.error(format!("{what}: count {n}")))?;
        if n > c.remaining() {
            return Err(c.error(format!("{what}: {n} objects, {} bytes remain", c.remaining())));
        }
        self.charge_n(c, n, VALUE)?;
        let pointers = el.e.type_name.contains("**");
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(if pointers { self.pointer(c)? } else { Value::Object(Box::new(self.class(c, &el.class)?)) });
        }
        exact(c, end, what, version)?;
        Ok(Value::Array(out))
    }

    /// `TObject::Streamer`: version, `fUniqueID`, `fBits` and the process ID of a referenced object.
    pub fn tobject(&mut self, c: &mut Cursor) -> Result<Object> {
        let (unique_id, bits) = tobject(c)?;
        Ok(Object::new("TObject", 1).with("fUniqueID", Value::UInt(unique_id as u64)).with("fBits", Value::UInt(bits as u64)))
    }

    /// `TNamed::Streamer`: a version header (version 1), its `TObject`, `fName` and `fTitle`.
    pub fn tnamed(&mut self, c: &mut Cursor) -> Result<Object> {
        let (version, end) = counted_version(c, "TNamed")?;
        if version != 1 {
            return Err(Error::Unsupported(format!("TNamed version {version}")));
        }
        let mut object = Object::new("TNamed", 1);
        object.bases.push(self.tobject(c)?);
        let object = object.with("fName", Value::Str(c.string()?)).with("fTitle", Value::Str(c.string()?));
        exact(c, end, "TNamed", version)?;
        Ok(object)
    }

    /// `TList::Streamer` (version 1 to 5; also `THashList`): its `TObject` (from version 3), `fName` (from 2), the
    /// size, then each object pointer and, from version 4, its option string (a length byte and the characters; in
    /// version 5 a length above 254 is the byte 255 and a 4-byte length). Members `fName`, `objects`, `options`.
    fn tlist(&mut self, c: &mut Cursor, class: &str) -> Result<Object> {
        let (version, end) = counted_version(c, class)?;
        if !(1..=5).contains(&version) {
            return Err(Error::Unsupported(format!("{class} version {version}")));
        }
        let mut object = Object::new(class, version as i32);
        if version > 2 {
            object.bases.push(self.tobject(c)?);
        }
        let name = if version > 1 { c.string()? } else { String::new() };
        let n = crate::streamed::count(c, class)?;
        if n > c.remaining() {
            return Err(c.error(format!("{class} of {n} objects, {} bytes remain", c.remaining())));
        }
        self.charge_n(c, n, 2 * VALUE)?;
        let mut objects = Vec::with_capacity(n);
        let mut options = Vec::new();
        for _ in 0..n {
            objects.push(self.pointer(c)?);
            if version > 3 {
                let mut len = c.u8()? as usize;
                if len == 255 && version > 4 {
                    len = c.u32()? as usize;
                }
                options.push(Value::Str(String::from_utf8_lossy(c.bytes(len)?).into_owned()));
            }
        }
        exact(c, end, class, version)?;
        Ok(object.with("fName", Value::Str(name)).with("objects", Value::Array(objects)).with("options", Value::Array(options)))
    }

    /// `TObjArray::Streamer` (version 1 to 3): its `TObject` (from version 3), `fName` (from 2), the size,
    /// `fLowerBound` and each object pointer. Members `fName`, `fLowerBound`, `objects`.
    fn tobjarray(&mut self, c: &mut Cursor) -> Result<Object> {
        let (version, end) = counted_version(c, "TObjArray")?;
        if !(1..=3).contains(&version) {
            return Err(Error::Unsupported(format!("TObjArray version {version}")));
        }
        let mut object = Object::new("TObjArray", version as i32);
        if version > 2 {
            object.bases.push(self.tobject(c)?);
        }
        let name = if version > 1 { c.string()? } else { String::new() };
        let n = crate::streamed::count(c, "TObjArray")?;
        let lower_bound = c.i32()?;
        if n > c.remaining() {
            return Err(c.error(format!("TObjArray of {n} objects, {} bytes remain", c.remaining())));
        }
        self.charge_n(c, n, VALUE)?;
        let objects = (0..n).map(|_| self.pointer(c)).collect::<Result<Vec<_>>>()?;
        exact(c, end, "TObjArray", version)?;
        Ok(object.with("fName", Value::Str(name)).with("fLowerBound", Value::Int(lower_bound as i64)).with("objects", Value::Array(objects)))
    }

    /// `TRefArray::Streamer` (version 1): a version header, its `TObject`, `fName`, the size, `fLowerBound`, the
    /// process ID, then each referenced object's unique ID. Members `fName`, `fLowerBound`, `pid`, `uids`.
    pub fn trefarray(&mut self, c: &mut Cursor) -> Result<Object> {
        let (version, end) = counted_version(c, "TRefArray")?;
        if version != 1 {
            return Err(Error::Unsupported(format!("TRefArray version {version}")));
        }
        let mut object = Object::new("TRefArray", 1);
        object.bases.push(self.tobject(c)?);
        let name = c.string()?;
        let n = crate::streamed::count(c, "TRefArray")?;
        let lower_bound = c.i32()?;
        let pid = c.u16()?;
        if n > c.remaining() / 4 {
            return Err(c.error(format!("TRefArray of {n} objects, {} bytes remain", c.remaining())));
        }
        self.charge_n(c, n, VALUE)?;
        let uids = values(c, n, 4, "TRefArray", |c| Ok(Value::UInt(c.u32()? as u64)))?;
        exact(c, end, "TRefArray", version)?;
        Ok(object
            .with("fName", Value::Str(name))
            .with("fLowerBound", Value::Int(lower_bound as i64))
            .with("pid", Value::UInt(pid as u64))
            .with("uids", Value::Array(uids)))
    }

    /// `TRef::Streamer`: its `TObject`, then the referenced object's process ID, or a UUID string when the `TObject`
    /// bits have `kHasUUID`. No version header of its own. Members `pid` or `uuid`.
    fn tref(&mut self, c: &mut Cursor) -> Result<Object> {
        let mut object = Object::new("TRef", 1);
        let base = self.tobject(c)?;
        const HAS_UUID: u64 = 1 << 7;
        let has_uuid = matches!(base.get("fBits"), Some(Value::UInt(bits)) if bits & HAS_UUID != 0);
        object.bases.push(base);
        Ok(if has_uuid { object.with("uuid", Value::Str(c.string()?)) } else { object.with("pid", Value::UInt(c.u16()? as u64)) })
    }

    /// `TArrayC` ... `TArrayD` as their `Streamer` writes them: `fN`, then `fN` values, no version header. Member
    /// `fArray`.
    fn tarray(&mut self, c: &mut Cursor, class: &str) -> Result<Object> {
        let n = crate::streamed::count(c, class)?;
        if n > c.remaining() {
            return Err(c.error(format!("{class} of {n} values, {} bytes remain", c.remaining())));
        }
        self.charge_n(c, n, VALUE)?;
        let array = match class {
            "TArrayD" => Value::Doubles(values(c, n, 8, class, |c| c.f64())?),
            "TArrayF" => Value::Doubles(values(c, n, 4, class, |c| Ok(c.f32()? as f64))?),
            "TArrayC" => Value::Array(values(c, n, 1, class, |c| Ok(Value::Int(c.u8()? as i8 as i64)))?),
            "TArrayS" => Value::Array(values(c, n, 2, class, |c| Ok(Value::Int(c.i16()? as i64)))?),
            "TArrayI" => Value::Array(values(c, n, 4, class, |c| Ok(Value::Int(c.i32()? as i64)))?),
            _ => Value::Array(values(c, n, 8, class, |c| Ok(Value::Int(c.i64()?)))?),
        };
        Ok(Object::new(class, 1).with("fN", Value::Int(n as i64)).with("fArray", array))
    }

    /// `TMatrixTSym<double>::Streamer`: a `TMatrixTBase<double>` record (its version header and members), then,
    /// after that record's byte count, the upper triangle row by row (`fNcols - i` values of row `i`). Member
    /// `fElements` holds the whole matrix, row by row.
    fn matrix_sym(&mut self, c: &mut Cursor) -> Result<Object> {
        let base = self.class_buffer(c, "TMatrixTBase<double>")?;
        let int = |name: &str| match base.get(name) {
            Some(Value::Int(n)) => usize::try_from(*n).ok(),
            _ => None,
        };
        let (rows, cols) = (int("fNrows"), int("fNcols"));
        let (Some(rows), Some(cols)) = (rows, cols) else {
            return Err(c.error("TMatrixTSym<double> without a size"));
        };
        let Some(nelems) = rows.checked_mul(cols) else {
            return Err(c.error(format!("TMatrixTSym<double> of {rows} x {cols} overflows element count")));
        };
        if rows != cols || int("fNelems") != Some(nelems) {
            return Err(c.error(format!("TMatrixTSym<double> of {rows} x {cols} with {:?} elements", int("fNelems"))));
        }
        let Some(triangle) = rows.checked_add(1).and_then(|r| rows.checked_mul(r)).map(|p| p / 2) else {
            return Err(c.error(format!("TMatrixTSym<double> of {rows} rows overflows triangle count")));
        };
        if triangle > c.remaining() / 8 {
            return Err(c.error(format!("TMatrixTSym<double> of {rows} rows, {} bytes remain", c.remaining())));
        }
        self.charge_n(c, nelems, 8)?;
        let mut elements = vec![0.0; nelems];
        for i in 0..rows {
            for j in i..cols {
                let v = c.f64()?;
                elements[i * cols + j] = v;
                elements[j * cols + i] = v;
            }
        }
        let mut object = Object::new("TMatrixTSym<double>", base.version);
        object.bases.push(base);
        Ok(object.with("fElements", Value::Doubles(elements)))
    }
}

/// The layout of a map's `pair<K,V>` of basic types or strings, which ROOT builds from the type name alone when the
/// file has no streamer info of it (it writes none for some pairs): `first`, then `second`.
fn pair_info(kind: i32, args: &[Type]) -> Option<Info> {
    if !is_map(kind) && !matches!(args.first(), Some(Type::Class(c)) if c.starts_with("pair<")) {
        return None;
    }
    let args = if is_map(kind) {
        args.to_vec()
    } else {
        let Some(Type::Class(c)) = args.first() else { return None };
        let (_, inner) = template_args(c)?;
        inner.into_iter().map(parse_normalised).collect::<Result<Vec<_>>>().ok()?
    };
    let element = |name: &str, t: &Type| -> Option<StreamerElement> {
        let (kind, type_code, stl) = match t {
            Type::Basic(code) => (ElementKind::BasicType, *code, None),
            Type::StdString => (ElementKind::StlString, types::STL, Some((types::STL_STRING, types::STL_STRING))),
            Type::TString => (ElementKind::String, types::TSTRING, None),
            _ => return None,
        };
        Some(StreamerElement {
            kind, name: name.into(), title: String::new(), type_code, type_name: String::new(), size: 0, array_length: 0, array_dim: 0,
            max_index: [0; 5], counter: None, base_version: None, stl,
        })
    };
    let [first, second] = args.as_slice() else { return None };
    let elements = vec![element("first", first)?, element("second", second)?];
    Some(Info::new(StreamerInfo { class: value_class(stl::MAP, &args)?, version: 1, checksum: 0, elements }))
}

/// Whether a type code is a fixed-length array (`kOffsetL` plus a basic or object type).
fn is_fixed_array(t: i32) -> bool {
    types::OFFSET_L < t && t < types::OFFSET_P
}

/// Whether a `Double32_t` or `Float16_t` member's comment gives a range or a precision (`[xmin,xmax,nbits]`),
/// which changes how ROOT packs it.
fn has_range(title: &str) -> bool {
    title.trim_start().starts_with('[')
}

/// The counters a base class read, for counted arrays of the derived class.
fn collect_counters(base: &Object, counters: &mut Counters) {
    for b in &base.bases {
        collect_counters(b, counters);
    }
    for (name, value) in &base.members {
        if let Value::Int(n) = value {
            counters.push((name.clone(), *n));
        }
    }
}

pub(crate) fn kind_of(v: &Value) -> &'static str {
    match v {
        Value::Null => "a null pointer",
        Value::Bool(_) => "a bool",
        Value::Int(_) | Value::UInt(_) => "an integer",
        Value::Float(_) => "a number",
        Value::Str(_) => "a string",
        Value::Doubles(_) | Value::Array(_) => "an array",
        Value::Object(_) | Value::Pointer(_) => "an object",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_names_are_parsed() {
        assert_eq!(normalise("std::vector<std::pair<std::string, int> >"), "vector<pair<string,int>>");
        assert_eq!(normalise("map<string,vector<int> >*"), "map<string,vector<int>>*");
        assert_eq!(normalise("unsigned  long long"), "unsigned long long");
        assert_eq!(normalise("const TNamed *"), "TNamed*");
        assert_eq!(parse_type("vector<unsigned int>").unwrap(), Type::Stl { kind: stl::VECTOR, args: vec![Type::Basic(types::UINT)] });
        let map = parse_type("map<TString,RooExpensiveObjectCache::ExpensiveObject*>").unwrap();
        assert_eq!(map, Type::Stl { kind: stl::MAP, args: vec![Type::TString, Type::Pointer("RooExpensiveObjectCache::ExpensiveObject".into())] });
        let Type::Stl { kind, args } = parse_type("map<string, vector<int> >").unwrap() else { panic!() };
        assert_eq!(value_class(kind, &args).unwrap(), "pair<string,vector<int>>");
        assert_eq!(parse_type("vector<RooAbsArg*>").unwrap(), Type::Stl { kind: stl::VECTOR, args: vec![Type::Pointer("RooAbsArg".into())] });
        assert!(matches!(parse_type("vector<int*>"), Err(Error::Unsupported(_))));
        assert!(matches!(parse_type("bitset<8>").unwrap(), Type::Class(_)));
        assert!(matches!(parse_type(&format!("vector<{}>", "vector<".repeat(600))), Err(Error::Unsupported(_))));
    }
}
