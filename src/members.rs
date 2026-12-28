//! Objects read member by member as the file's streamer infos describe them, which is what ROOT's
//! `TBuffer::ReadClassBuffer` does: each class's version header (a byte count, the version, and a checksum after a
//! version of 0 for a class without a `ClassDef`), its base classes and members in order, and an exact end at its
//! byte count. Classes whose `Streamer` ROOT writes by hand (`TObject`, `TNamed`, `TObjString`, `TList`, `THashList`,
//! `TObjArray`, `TMap`, `TPair`, `TRefArray`, `TRef`, `TExMap`, `TArray*`, `TMatrixTSym<double>`,
//! `TMatrixTSym<float>`, and the RooFit classes in `custom`) are read by hand, as their `Streamer` reads them.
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

use crate::cursor::{
    Cursor, BYTE_COUNT_MASK, CLASS_MASK, MAP_OFFSET, NEW_CLASS_TAG, STREAMED_MEMBER_WISE,
};
use crate::error::{Error, Result};
use crate::streamed::{counted_version, exact, tobject, values};
use crate::streamer_info::{stl, types, ElementKind, StreamerElement, StreamerInfo};

/// A member's value.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Value {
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
    /// Raw byte buffer (e.g. an embedded `TBasket` payload).
    Bytes(Vec<u8>),
    /// An object streamed in place.
    Object(Box<Object>),
    /// An object read through an object pointer: its index in `StreamedObject::objects` (or `Reader::objects`).
    Pointer(usize),
}

impl Value {
    /// Whether this value is [`Value::Null`].
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    /// Borrow as `bool` if this is [`Value::Bool`].
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(v) => Some(*v),
            _ => None,
        }
    }

    /// Borrow as `i64` if this is [`Value::Int`].
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(v) => Some(*v),
            _ => None,
        }
    }

    /// Borrow as `u64` if this is [`Value::UInt`].
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::UInt(v) => Some(*v),
            _ => None,
        }
    }

    /// Borrow as `f64` if this is [`Value::Float`].
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(v) => Some(*v),
            _ => None,
        }
    }

    /// Borrow as `&str` if this is [`Value::Str`].
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Borrow as `&[f64]` if this is [`Value::Doubles`].
    pub fn as_doubles(&self) -> Option<&[f64]> {
        match self {
            Value::Doubles(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Borrow as `&[Value]` if this is [`Value::Array`].
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Borrow as `&[u8]` if this is [`Value::Bytes`].
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Value::Bytes(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Borrow as `&Object` if this is [`Value::Object`].
    pub fn as_object(&self) -> Option<&Object> {
        match self {
            Value::Object(o) => Some(o.as_ref()),
            _ => None,
        }
    }

    /// Borrow the pointer-table index if this is [`Value::Pointer`].
    pub fn as_pointer(&self) -> Option<usize> {
        match self {
            Value::Pointer(i) => Some(*i),
            _ => None,
        }
    }
}

/// A class or member name, shared by every object and member that has it: one allocation per name in the file's
/// streamer infos or class tags, however many objects use it.
#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct Name(Arc<str>);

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

/// Iterative drop worklist shared by [`Value::drop`] and [`Object::drop`] so tearing down deeply
/// nested object graphs never overflows a small caller stack.
fn drain_drop_worklist(stack_vals: &mut Vec<Value>, stack_objs: &mut Vec<Object>) {
    while !stack_vals.is_empty() || !stack_objs.is_empty() {
        while let Some(mut val) = stack_vals.pop() {
            match &mut val {
                Value::Array(v) if !v.is_empty() => stack_vals.extend(std::mem::take(v)),
                Value::Object(o) if !o.bases.is_empty() || !o.members.is_empty() => {
                    stack_objs.push(std::mem::take(o.as_mut()));
                }
                _ => {}
            }
        }
        while let Some(mut obj) = stack_objs.pop() {
            stack_objs.extend(std::mem::take(&mut obj.bases));
            for (_, mut val) in std::mem::take(&mut obj.members) {
                match &mut val {
                    Value::Array(v) if !v.is_empty() => stack_vals.extend(std::mem::take(v)),
                    Value::Object(o) if !o.bases.is_empty() || !o.members.is_empty() => {
                        stack_objs.push(std::mem::take(o.as_mut()));
                    }
                    _ => {}
                }
            }
        }
    }
}

impl Drop for Value {
    fn drop(&mut self) {
        let mut stack_vals = Vec::new();
        let mut stack_objs = Vec::new();
        match self {
            Value::Array(v) if !v.is_empty() => stack_vals.extend(std::mem::take(v)),
            Value::Object(o) if !o.bases.is_empty() || !o.members.is_empty() => {
                stack_objs.push(std::mem::take(o.as_mut()));
            }
            _ => return,
        }
        drain_drop_worklist(&mut stack_vals, &mut stack_objs);
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        if self.bases.is_empty() && self.members.is_empty() {
            return;
        }
        let mut stack_vals = Vec::new();
        let mut stack_objs = Vec::new();
        stack_objs.extend(std::mem::take(&mut self.bases));
        for (_, mut val) in std::mem::take(&mut self.members) {
            match &mut val {
                Value::Array(v) if !v.is_empty() => stack_vals.extend(std::mem::take(v)),
                Value::Object(o) if !o.bases.is_empty() || !o.members.is_empty() => {
                    stack_objs.push(std::mem::take(o.as_mut()));
                }
                _ => {}
            }
        }
        drain_drop_worklist(&mut stack_vals, &mut stack_objs);
    }
}

/// An object as read: its class, the class version it was written with, its base classes and its members in order.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Object {
    pub class: Name,
    pub version: i32,
    pub bases: Vec<Object>,
    pub members: Vec<(Name, Value)>,
}

/// A self-contained top-level object read by the streamer engine, together with the pointer table
/// needed to resolve any [`Value::Pointer`] inside it.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamedObject {
    root: usize,
    objects: Vec<Option<Object>>,
}

impl StreamedObject {
    pub(crate) fn from_reader(root: usize, objects: Vec<Option<Object>>) -> Self {
        StreamedObject { root, objects }
    }

    /// The top-level object.
    pub fn root(&self) -> &Object {
        self.objects[self.root]
            .as_ref()
            .expect("top-level streamed object present")
    }

    /// All objects read through pointers in this record, indexed by [`Value::Pointer`].
    pub fn objects(&self) -> &[Option<Object>] {
        &self.objects
    }

    /// Resolve a [`Value::Pointer`], [`Value::Object`], or [`Value::Null`] to its [`Object`].
    pub fn resolve<'a>(&'a self, value: &'a Value) -> Result<Option<&'a Object>> {
        match value {
            Value::Null => Ok(None),
            Value::Object(o) => Ok(Some(o)),
            Value::Pointer(i) => match self.objects.get(*i) {
                Some(Some(o)) => Ok(Some(o)),
                _ => Err(Error::Unsupported(format!(
                    "dangling object pointer index {i}"
                ))),
            },
            other => Err(Error::Unsupported(format!(
                "expected an object or pointer, found {}",
                kind_of(other)
            ))),
        }
    }

    /// Consume and return the root [`Object`].
    pub fn into_root(mut self) -> Object {
        self.objects[self.root]
            .take()
            .expect("top-level streamed object present")
    }
}

/// Parse an object of `class` from raw uncompressed object bytes (`origin` is the key header length
/// for `TKey` records, or `0` for embedded/RNTuple buffers), using a pre-built [`StreamerTable`].
pub fn parse_object(
    table: &StreamerTable,
    class: &str,
    bytes: &[u8],
    origin: u64,
) -> Result<StreamedObject> {
    let class = normalise(class);
    let mut reader = Reader::new(table, bytes.len());
    let mut cursor = Cursor::new(bytes, origin);
    let root = reader.top(&mut cursor, &class)?;
    Ok(StreamedObject::from_reader(root, reader.objects))
}

/// Same as [`parse_object`]. The unified streamer engine hops onto a dedicated stack lazily only
/// when nesting exceeds the shallow inline threshold, so both entry points are stack-safe without
/// spawning a thread for shallow objects.
pub fn parse_object_deep(
    table: &StreamerTable,
    class: &str,
    bytes: &[u8],
    origin: u64,
) -> Result<StreamedObject> {
    parse_object(table, class, bytes, origin)
}

/// Same as [`parse_object`], verifying that no trailing bytes remain in `bytes`.
pub(crate) fn parse_object_exact(
    table: &StreamerTable,
    class: &str,
    bytes: &[u8],
    origin: u64,
) -> Result<StreamedObject> {
    let class = normalise(class);
    let mut reader = Reader::new(table, bytes.len());
    let mut cursor = Cursor::new(bytes, origin);
    let root = reader.top(&mut cursor, &class)?;
    if !cursor.at_end() {
        return Err(cursor.error(format!(
            "{class}: {} trailing bytes after object",
            cursor.remaining()
        )));
    }
    Ok(StreamedObject::from_reader(root, reader.objects))
}

/// Parse an unsplit `TBranchElement` (`fType == 0`, `fID == -1`) whose entry bytes contain the
/// class's members directly without an outer version header, using the branch's stored class
/// version and checksum to select the [`StreamerInfo`].
pub(crate) fn parse_unsplit_members(
    table: &StreamerTable,
    class: &str,
    version: i32,
    checksum: u32,
    bytes: &[u8],
    origin: u64,
) -> Result<StreamedObject> {
    let class = normalise(class);
    let mut reader = Reader::new(table, bytes.len());
    let mut cursor = Cursor::new(bytes, origin);
    let root = reader.top_unsplit(&mut cursor, &class, version, checksum, bytes.len())?;
    Ok(StreamedObject::from_reader(root, reader.objects))
}

/// Parse an unsplit STL container `TBranchElement` (e.g. `std::vector<Object>`), returning a
/// [`StreamedObject`] whose root [`Object`] has `class = normalise(class)` and member `"items"`.
pub(crate) fn parse_stl_container(
    table: &StreamerTable,
    class: &str,
    bytes: &[u8],
    origin: u64,
) -> Result<StreamedObject> {
    let class = normalise(class);
    let ty = parse_type(&class)?;
    let Type::Stl { kind, args } = ty else {
        return Err(Error::Unsupported(format!(
            "{class} is not an STL container"
        )));
    };
    let mut reader = Reader::new(table, bytes.len());
    let mut cursor = Cursor::new(bytes, origin);
    let root = reader.top_stl(&mut cursor, &class, kind, &args)?;
    Ok(StreamedObject::from_reader(root, reader.objects))
}

/// Whether `class` is an STL `vector<T>` whose element `T` is a class, object pointer, or nested container
/// (rather than a basic numeric type or string).
pub(crate) fn is_object_vector_class(class: &str) -> bool {
    let Ok(Type::Stl {
        kind: stl::VECTOR,
        args,
    }) = parse_type(class)
    else {
        return false;
    };
    matches!(
        args.as_slice(),
        [Type::Class(_) | Type::Pointer(_) | Type::Stl { .. }]
    )
}

/// Whether `class` is any STL container recognised by the streamer engine (`vector<...>`, `map<...>`, etc.).
pub(crate) fn is_stl_container_class(class: &str) -> bool {
    matches!(parse_type(class), Ok(Type::Stl { .. }))
}

impl Object {
    pub(crate) fn new(class: impl Into<Name>, version: i32) -> Object {
        Object {
            class: class.into(),
            version,
            bases: Vec::new(),
            members: Vec::new(),
        }
    }

    fn with(mut self, name: &str, value: Value) -> Object {
        self.members.push((name.into(), value));
        self
    }

    /// The member `name` of this object or, when it has none, of its base classes (depth first).
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.members
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v)
            .or_else(|| self.bases.iter().find_map(|b| b.get(name)))
    }

    /// The string member `name` of this object or its bases.
    pub fn get_str(&self, name: &str) -> Option<&str> {
        self.get(name)?.as_str()
    }

    /// The floating-point member `name` of this object or its bases.
    pub fn get_f64(&self, name: &str) -> Option<f64> {
        self.get(name)?.as_f64()
    }

    /// The signed integer member `name` of this object or its bases.
    pub fn get_i64(&self, name: &str) -> Option<i64> {
        self.get(name)?.as_i64()
    }

    /// The unsigned integer member `name` of this object or its bases.
    pub fn get_u64(&self, name: &str) -> Option<u64> {
        self.get(name)?.as_u64()
    }

    /// The boolean member `name` of this object or its bases.
    pub fn get_bool(&self, name: &str) -> Option<bool> {
        self.get(name)?.as_bool()
    }

    /// The floating-point array member `name` of this object or its bases.
    pub fn get_doubles(&self, name: &str) -> Option<&[f64]> {
        self.get(name)?.as_doubles()
    }

    /// The value array member `name` of this object or its bases.
    pub fn get_array(&self, name: &str) -> Option<&[Value]> {
        self.get(name)?.as_array()
    }

    /// The raw byte buffer member `name` of this object or its bases.
    pub fn get_bytes(&self, name: &str) -> Option<&[u8]> {
        self.get(name)?.as_bytes()
    }

    /// The embedded object member `name` of this object or its bases.
    pub fn get_object(&self, name: &str) -> Option<&Object> {
        self.get(name)?.as_object()
    }

    /// The base class `class` (at any depth).
    pub fn base(&self, class: &str) -> Option<&Object> {
        self.bases.iter().find_map(|b| {
            if b.class == class {
                Some(b)
            } else {
                b.base(class)
            }
        })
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
                let of = if e.kind == ElementKind::Base {
                    &e.name
                } else {
                    e.type_name.trim_end_matches('*')
                };
                let ty = if matches!(e.type_code, types::STL | types::STL_POINTER) {
                    parse_type(e.type_name.trim_end_matches('*')).ok()
                } else {
                    None
                };
                Element {
                    name: Name::from(e.name.as_str()),
                    what: Name::from(format!("{}::{}", info.class, e.name)),
                    class: Name::from(normalise(of)),
                    ty,
                    e,
                }
            })
            .collect();
        Info {
            class,
            version: info.version,
            elements,
        }
    }
}

/// The parsed streamer infos of a file, indexed by normalised class name + version and by class name + checksum.
///
/// Build once per file (via [`crate::RootFile::streamer_table`] or [`StreamerTable::new`]) and reuse across any
/// number of keys or tree/RNTuple entries.
pub struct StreamerTable {
    list: Vec<Info>,
    by_version: HashMap<Name, HashMap<i32, usize>>,
    by_checksum: HashMap<Name, HashMap<u32, usize>>,
    nonzero: HashMap<Name, bool>,
}

pub(crate) type Infos = StreamerTable;

impl StreamerTable {
    /// Build a reusable lookup table from a file's parsed [`StreamerInfo`] records.
    pub fn new(list: &[StreamerInfo]) -> StreamerTable {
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
                by_version
                    .entry(info.class.clone())
                    .or_default()
                    .entry(info.version)
                    .or_insert(i);
                by_checksum
                    .entry(info.class.clone())
                    .or_default()
                    .entry(checksum)
                    .or_insert(i);
                *nonzero.entry(info.class.clone()).or_insert(false) |= info.version != 0;
                info
            })
            .collect();
        StreamerTable {
            list,
            by_version,
            by_checksum,
            nonzero,
        }
    }

    /// Whether this table holds at least one streamer info for `class` (normalised).
    pub fn contains(&self, class: &str) -> bool {
        let norm = normalise(class);
        self.nonzero.contains_key(norm.as_str())
    }

    /// Number of `StreamerInfo` entries in this table.
    pub fn len(&self) -> usize {
        self.list.len()
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// Look up the [`StreamerElement`] for a member of `class`, recursing deterministically through
    /// `TStreamerBase` base classes and embedded struct/container members.
    pub(crate) fn member_element(&self, class: &str, member: &str) -> Option<&StreamerElement> {
        self.member_element_versioned(class, None, None, member)
    }

    /// Look up the `TStreamerElement::title` comment for a member of `class` (used e.g. to decode
    /// range-quantized `Double32_t` / `Float16_t` leaves in split `TTree` branches).
    ///
    /// Selects a deterministic `StreamerInfo` version (`checksum` → `version` → highest stored
    /// version) and recurses through base classes (`ElementKind::Base`) and embedded object/struct
    /// members (`ElementKind::Object`, `ElementKind::ObjectAny`, etc.) with cycle protection.
    pub fn member_title(
        &self,
        class: &str,
        version: Option<i32>,
        checksum: Option<u32>,
        member: &str,
    ) -> Option<&str> {
        let el = if version.is_none() && checksum.is_none() {
            self.member_element(class, member)
        } else {
            self.member_element_versioned(class, version, checksum, member)
        };
        el.map(|e| e.title.as_str())
    }

    fn member_element_versioned(
        &self,
        class: &str,
        version: Option<i32>,
        checksum: Option<u32>,
        member: &str,
    ) -> Option<&StreamerElement> {
        let norm = normalise(class);
        let target_class = if self.by_version.contains_key(norm.as_str()) {
            norm
        } else if let Ok(Type::Stl { kind, args }) = parse_type(&norm) {
            normalise(&value_class(kind, &args)?)
        } else {
            return None;
        };
        let segments: Vec<&str> = member.split('.').filter(|s| !s.is_empty()).collect();
        if segments.is_empty() {
            return None;
        }
        let candidates = self.candidate_infos(&target_class, version, checksum);
        for info in candidates {
            // Try longest dotted suffix first (e.g. `evt.fInner.fX` -> `fInner.fX` -> `fX`) so an
            // explicit embedded-struct path always beats an ambiguous bare leaf name.
            for start in 0..segments.len() {
                let mut visited = Vec::new();
                let mut steps = 0usize;
                if let Some(el) =
                    self.find_member_path(info, &segments[start..], false, &mut visited, &mut steps)
                {
                    return Some(el);
                }
            }
            // Fallback: bare leaf name inside an embedded struct when no prefix segment matched.
            let leaf = *segments.last().unwrap();
            let mut visited = Vec::new();
            let mut steps = 0usize;
            if let Some(el) = self.find_member_path(info, &[leaf], true, &mut visited, &mut steps) {
                return Some(el);
            }
        }
        None
    }

    /// Deterministic ordered list of `Info` records for `norm_class`: exact `checksum` first, then
    /// exact `version`, then remaining stored versions in descending version order.
    fn candidate_infos(
        &self,
        norm_class: &str,
        version: Option<i32>,
        checksum: Option<u32>,
    ) -> Vec<&Info> {
        let mut out: Vec<&Info> = Vec::new();
        let mut seen: Vec<usize> = Vec::new();
        let mut push_idx = |idx: usize| {
            if !seen.contains(&idx) {
                seen.push(idx);
                out.push(&self.list[idx]);
            }
        };
        if let Some(s) = checksum {
            if let Some(&idx) = self.by_checksum.get(norm_class).and_then(|m| m.get(&s)) {
                push_idx(idx);
            }
        }
        if let Some(v) = version {
            if let Some(&idx) = self.by_version.get(norm_class).and_then(|m| m.get(&v)) {
                push_idx(idx);
            }
        }
        if let Some(versions) = self.by_version.get(norm_class) {
            let mut sorted: Vec<(i32, usize)> = versions.iter().map(|(&v, &i)| (v, i)).collect();
            sorted.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (_, idx) in sorted {
                push_idx(idx);
            }
        }
        out
    }

    fn find_member_path<'a>(
        &'a self,
        info: &'a Info,
        path: &[&str],
        search_embedded_leaf: bool,
        visited: &mut Vec<(&'a str, i32)>,
        steps: &mut usize,
    ) -> Option<&'a StreamerElement> {
        const MAX_STEPS: usize = 1024;
        const MAX_DEPTH: usize = 64;
        if path.is_empty() || *steps >= MAX_STEPS || visited.len() >= MAX_DEPTH {
            return None;
        }
        let key = (info.class.as_str(), info.version);
        if visited.contains(&key) {
            return None;
        }
        *steps += 1;
        visited.push(key);

        let head = path[0];
        let rest = &path[1..];
        let mut found = None;

        // 1. Direct non-base members.
        if rest.is_empty() {
            if let Some(el) = info
                .elements
                .iter()
                .find(|el| el.e.kind != ElementKind::Base && el.name == head)
            {
                found = Some(&el.e);
            }
        } else {
            'outer: for el in &info.elements {
                if el.e.kind == ElementKind::Base || el.name != head {
                    continue;
                }
                let nested_class = match el.e.kind {
                    ElementKind::Object
                    | ElementKind::ObjectAny
                    | ElementKind::ObjectPointer
                    | ElementKind::ObjectAnyPointer => Some(el.class.as_str().to_string()),
                    ElementKind::Stl => el.ty.as_ref().and_then(|t| match t {
                        Type::Stl { kind, args } => value_class(*kind, args).map(|c| normalise(&c)),
                        _ => None,
                    }),
                    _ => None,
                };
                if let Some(nested) = nested_class {
                    for sub in self.candidate_infos(&nested, None, None) {
                        if let Some(hit) = self.find_member_path(sub, rest, false, visited, steps) {
                            found = Some(hit);
                            break 'outer;
                        }
                    }
                }
            }
        }

        // 2. Recurse into base classes (`ElementKind::Base`).
        if found.is_none() {
            'bases: for el in &info.elements {
                if el.e.kind != ElementKind::Base {
                    continue;
                }
                let base_ver = el.e.base_version.filter(|&v| v > 0);
                let base_infos = self.candidate_infos(el.class.as_str(), base_ver, None);
                for base_info in &base_infos {
                    if let Some(hit) =
                        self.find_member_path(base_info, path, search_embedded_leaf, visited, steps)
                    {
                        found = Some(hit);
                        break 'bases;
                    }
                    // Also allow an explicit base-class prefix segment (e.g. `Base.fX`).
                    if !rest.is_empty() && (el.name == head || el.class == head) {
                        if let Some(hit) =
                            self.find_member_path(base_info, rest, false, visited, steps)
                        {
                            found = Some(hit);
                            break 'bases;
                        }
                    }
                }
            }
        }

        // 3. Optional fallback for a bare leaf name inside an embedded struct (`Object` / `ObjectAny`).
        if found.is_none() && search_embedded_leaf && rest.is_empty() {
            'emb: for el in &info.elements {
                if !matches!(el.e.kind, ElementKind::Object | ElementKind::ObjectAny) {
                    continue;
                }
                for sub in self.candidate_infos(el.class.as_str(), None, None) {
                    if let Some(hit) = self.find_member_path(sub, path, true, visited, steps) {
                        found = Some(hit);
                        break 'emb;
                    }
                }
            }
        }

        visited.pop();
        found
    }

    fn at_version(&self, class: &str, version: i32) -> Option<&Info> {
        self.by_version
            .get(class)
            .and_then(|m| m.get(&version))
            .map(|&i| &self.list[i])
    }

    fn at_checksum(&self, class: &str, checksum: u32) -> Option<&Info> {
        self.by_checksum
            .get(class)
            .and_then(|m| m.get(&checksum))
            .map(|&i| &self.list[i])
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
            if !matches!(prev, '<' | '>' | ',' | '*' | '&')
                && !matches!(next, '<' | '>' | ',' | '*' | '&')
            {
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
        return Err(Error::Unsupported(format!(
            "type name of {} characters",
            name.len()
        )));
    }
    parse_normalised(&name)
}

fn parse_normalised(name: &str) -> Result<Type> {
    if let Some(class) = name.strip_suffix('*') {
        if class.ends_with('*')
            || basic_code(class).is_some()
            || class.contains('<') && stl_kind(class).is_some()
        {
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
        let (_, args) =
            template_args(name).ok_or_else(|| Error::Unsupported(format!("container {name}")))?;
        let args = args
            .into_iter()
            .map(parse_normalised)
            .collect::<Result<Vec<_>>>()?;
        let wanted = if is_map(kind) { 2 } else { 1 };
        // Allocators and comparators after the element types are not streamed.
        if args.len() < wanted {
            return Err(Error::Unsupported(format!("container {name}")));
        }
        return Ok(Type::Stl {
            kind,
            args: args[..wanted].to_vec(),
        });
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
    matches!(
        kind,
        stl::MAP | stl::MULTIMAP | stl::UNORDERED_MAP | stl::UNORDERED_MULTIMAP
    )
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
                format!(
                    "{outer}<{}>",
                    args.iter().map(name).collect::<Vec<_>>().join(",")
                )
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

/// Initial inline depth allowed on an arbitrary caller stack before hopping to a dedicated reader thread.
/// In unoptimized debug builds a single generic-class recursion cycle (`elements` → `member` → `pointer`
/// → `class` → `dispatch` → `custom::read` → `class_buffer` → `members`) uses ~16–20 KiB of stack, so
/// hopping at 16 keeps inline stack usage under ~320 KiB (safe even on a 512 KiB debug thread) while
/// keeping shallow objects (histograms, trees, vectors, `RooRealVar`, `RooDataHist`, `RooFitResult`)
/// 100% inline with zero thread-spawn overhead.
const INITIAL_STACK_HOP: usize = 16;

/// Recursion depth per dedicated 16 MiB hopped thread (~512 debug frames fits comfortably inside 16 MiB,
/// bounding live OS threads to at most ~20 even at `DEEPEST = 10_000`).
const SUBSEQUENT_STACK_HOP: usize = 512;

/// Stack size for each hopped reader thread (16 MiB).
const HOP_STACK_SIZE: usize = 16 * 1024 * 1024;

/// Maximum pure by-value nesting depth (embedded objects, base classes, and containers without an
/// intervening object pointer).
const MAX_VALUE_DEPTH: usize = 256;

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
    ("TVectorT<float>", 2),
    ("TMatrixT<double>", 3),
    ("TMatrixT<float>", 3),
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
    stack_depth: usize,
    stack_limit: usize,
    value_depth: usize,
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
        let budget = len
            .saturating_mul(BUDGET_PER_BYTE)
            .saturating_add(BUDGET_FLOOR);
        Reader {
            infos,
            objects: Vec::new(),
            tags: HashMap::new(),
            classes: HashMap::new(),
            depth: 0,
            stack_depth: 0,
            stack_limit: INITIAL_STACK_HOP,
            value_depth: 0,
            budget,
        }
    }

    /// Charges `bytes` of memory to the buffer's budget: an error once it is spent.
    pub(crate) fn charge(&mut self, c: &Cursor, bytes: usize) -> Result<()> {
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
        let object = self.class_inner(c, class, false)?;
        self.objects[index] = Some(object);
        Ok(index)
    }

    /// An unsplit `TBranchElement` (`fType == 0`, `fID == -1`) object whose members are streamed directly
    /// without an outer version header; the branch provides `version` and `checksum`.
    pub fn top_unsplit(
        &mut self,
        c: &mut Cursor,
        class: &str,
        version: i32,
        checksum: u32,
        end: usize,
    ) -> Result<usize> {
        let index = self.objects.len();
        self.objects.push(None);
        self.tags.insert(1, index);
        if let Some(&(_, from)) = CLASS_BUFFER_FROM.iter().find(|(name, _)| *name == class) {
            if version > 0 && version < from {
                return Err(Error::Unsupported(format!(
                    "{class} version {version} (its layout before version {from} is not read)"
                )));
            }
        }
        let info = if checksum != 0 {
            self.infos.at_checksum(class, checksum).or_else(|| if version > 0 { self.infos.at_version(class, version) } else { None })
        } else {
            self.infos.at_version(class, version)
        }
        .ok_or_else(|| {
            if checksum != 0 {
                Error::Unsupported(format!("{class} version {version} (checksum {checksum:#x}): no streamer info in the file"))
            } else {
                Error::Unsupported(format!("{class} version {version}: no streamer info in the file"))
            }
        })?;
        self.charge(c, 2 * OBJECT + 4 * MEMBER)?;
        let mut object = Object::new(info.class.clone(), info.version);
        let mut counters = Counters::new();
        self.elements(c, info, &mut object, &mut counters)?;
        exact(c, end, class, info.version.max(0) as u16)?;
        self.objects[index] = Some(object);
        Ok(index)
    }

    /// An unsplit STL container `TBranchElement`, wrapped in a synthetic root `Object` of `class` with member `"items"`.
    fn top_stl(&mut self, c: &mut Cursor, class: &str, kind: i32, args: &[Type]) -> Result<usize> {
        let index = self.objects.len();
        self.objects.push(None);
        self.tags.insert(1, index);
        self.charge(c, 2 * OBJECT + MEMBER)?;
        let items = self.container(c, kind, args, class)?;
        if !c.at_end() {
            return Err(c.error(format!(
                "{class}: {} trailing bytes after STL container",
                c.remaining()
            )));
        }
        let object = Object::new(class, 0).with("items", items);
        self.objects[index] = Some(object);
        Ok(index)
    }

    /// Whether the file has a streamer info of `class`.
    pub fn has_info(&self, class: &str) -> bool {
        self.infos.nonzero.contains_key(class)
    }

    /// The object at `index` of `objects`.
    pub fn object(&self, index: usize) -> Result<&Object> {
        self.objects
            .get(index)
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::Unsupported(format!("object {index} not read")))
    }

    /// The object behind pointer value `value`, `None` for a null pointer; an error for anything else.
    pub fn pointee<'a>(&'a self, value: &'a Value, what: &str) -> Result<Option<&'a Object>> {
        match value {
            Value::Null => Ok(None),
            Value::Pointer(i) => match self.objects.get(*i) {
                Some(Some(o)) => Ok(Some(o)),
                _ => Err(Error::Unsupported(format!(
                    "{what}: a reference to an object still being read"
                ))),
            },
            Value::Object(o) => Ok(Some(o)),
            other => Err(Error::Unsupported(format!(
                "{what} is not an object ({})",
                kind_of(other)
            ))),
        }
    }

    /// Guard recursive descent with total depth (`DEEPEST`), pure by-value depth (`MAX_VALUE_DEPTH`),
    /// and lazy stack hopping onto a fresh 16 MiB scoped thread whenever `stack_depth` reaches
    /// `stack_limit`.
    fn descend<T: Send>(
        &mut self,
        c: &mut Cursor<'_>,
        by_value: bool,
        f: impl FnOnce(&mut Self, &mut Cursor<'_>) -> Result<T> + Send,
    ) -> Result<T> {
        self.depth += 1;
        if self.depth > DEEPEST {
            self.depth -= 1;
            return Err(c.error(format!("objects nested more than {DEEPEST} deep")));
        }
        let prev_value_depth = self.value_depth;
        if by_value {
            self.value_depth += 1;
            if self.value_depth > MAX_VALUE_DEPTH {
                self.depth -= 1;
                self.value_depth = prev_value_depth;
                return Err(c.error(format!(
                    "by-value objects nested more than {MAX_VALUE_DEPTH} deep"
                )));
            }
        } else {
            self.value_depth = 0;
        }
        let result = if self.stack_depth >= self.stack_limit {
            self.hop_stack(c, f)
        } else {
            self.stack_depth += 1;
            let out = f(self, c);
            self.stack_depth -= 1;
            out
        };
        self.value_depth = prev_value_depth;
        self.depth -= 1;
        result
    }

    #[cold]
    #[inline(never)]
    fn hop_stack<T: Send>(
        &mut self,
        c: &mut Cursor<'_>,
        f: impl FnOnce(&mut Self, &mut Cursor<'_>) -> Result<T> + Send,
    ) -> Result<T> {
        let saved_stack_depth = self.stack_depth;
        let saved_stack_limit = self.stack_limit;
        self.stack_depth = 1;
        self.stack_limit = SUBSEQUENT_STACK_HOP;
        let out = std::thread::scope(|scope| {
            let handle = std::thread::Builder::new()
                .name("hep-root reader".into())
                .stack_size(HOP_STACK_SIZE)
                .spawn_scoped(scope, || f(self, c))
                .map_err(|e| {
                    Error::Unsupported(format!(
                        "cannot start a reader thread with a {HOP_STACK_SIZE}-byte stack: {e}"
                    ))
                })?;
            handle
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        });
        self.stack_depth = saved_stack_depth;
        self.stack_limit = saved_stack_limit;
        out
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
        let end = c
            .pos()
            .checked_add(count)
            .filter(|&end| end <= c.pos() + c.remaining())
            .ok_or_else(|| c.error(format!("object byte count {count} runs past the buffer")))?;
        let tag_position = c.displacement();
        let tag = c.u32()?;
        let class = if tag == NEW_CLASS_TAG {
            let name = c.cstring()?;
            if name.len() > LONGEST_CLASS_NAME {
                return Err(Error::Unsupported(format!(
                    "class name of {} characters",
                    name.len()
                )));
            }
            let name = Name::from(normalise(&name));
            self.classes
                .insert(tag_position.saturating_add(MAP_OFFSET), name.clone());
            name
        } else if tag & CLASS_MASK != 0 {
            let at = (tag & !CLASS_MASK) as u64;
            self.classes.get(&at).cloned().ok_or_else(|| {
                c.error(format!(
                    "class reference {at} to no class name read before it"
                ))
            })?
        } else {
            return Err(c.error(format!("object tag {tag:#x} after a byte count")));
        };
        if c.pos() > end {
            return Err(c.error(format!(
                "class name of {class} runs past its object's byte count"
            )));
        }
        self.charge(c, OBJECT + 32)?;
        let index = self.objects.len();
        self.objects.push(None);
        self.tags
            .insert(beginning.saturating_add(MAP_OFFSET), index);
        let object = self.class_inner(c, &class, false)?;
        if c.pos() != end {
            return Err(c.error(format!(
                "{class} object ends {} bytes from its byte count",
                c.pos() as i64 - end as i64
            )));
        }
        self.objects[index] = Some(object);
        Ok(Value::Pointer(index))
    }

    /// An object of `class` streamed by its class's `Streamer`, version header included.
    pub fn class(&mut self, c: &mut Cursor, class: &str) -> Result<Object> {
        self.class_inner(c, class, true)
    }

    fn class_inner(&mut self, c: &mut Cursor, class: &str, by_value: bool) -> Result<Object> {
        // The object, boxed or kept, and the few members a hand-written `Streamer` gives it.
        self.charge(c, 2 * OBJECT + 4 * MEMBER)?;
        self.descend(c, by_value, |r, c| r.dispatch(c, class))
    }

    fn dispatch(&mut self, c: &mut Cursor, class: &str) -> Result<Object> {
        match class {
            "TObject" => self.tobject(c),
            "TNamed" => self.tnamed(c),
            "TObjString" => self.tobjstring(c),
            "TString" => Ok(Object::new("TString", 0).with("fString", Value::Str(c.string()?))),
            "TList" | "THashList" => self.tlist(c, class),
            "TObjArray" => self.tobjarray(c),
            "TMap" => self.tmap(c),
            "TPair" => self.tpair(c),
            "TRefArray" => self.trefarray(c),
            "TRef" => self.tref(c),
            "TExMap" => self.texmap(c),
            "TArrayC" | "TArrayS" | "TArrayI" | "TArrayL" | "TArrayL64" | "TArrayF" | "TArrayD" => {
                self.tarray(c, class)
            }
            "TMatrixTSym<double>" | "TMatrixDSym" => {
                self.matrix_sym(c, "TMatrixTSym<double>", "TMatrixTBase<double>", false)
            }
            "TMatrixTSym<float>" | "TMatrixFSym" => {
                self.matrix_sym(c, "TMatrixTSym<float>", "TMatrixTBase<float>", true)
            }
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
        let checksum = if version <= 0 && self.infos.nonzero.get(class).copied().unwrap_or(true) {
            Some(c.u32()?)
        } else {
            None
        };
        Ok((version, checksum, end))
    }

    /// The members of `class` at `version` (or with `checksum`), ending exactly at `end`.
    pub fn members(
        &mut self,
        c: &mut Cursor,
        class: &str,
        version: i32,
        checksum: Option<u32>,
        end: usize,
    ) -> Result<Object> {
        if let Some(&(_, from)) = CLASS_BUFFER_FROM.iter().find(|(name, _)| *name == class) {
            if version < from {
                return Err(Error::Unsupported(format!(
                    "{class} version {version} (its layout before version {from} is not read)"
                )));
            }
        }
        let infos = self.infos;
        let info = match checksum {
            Some(sum) => infos.at_checksum(class, sum).ok_or_else(|| {
                Error::Unsupported(format!(
                    "{class}: no streamer info with checksum {sum:#x} in the file"
                ))
            })?,
            None => infos.at_version(class, version).ok_or_else(|| {
                Error::Unsupported(format!(
                    "{class} version {version}: no streamer info in the file"
                ))
            })?,
        };
        let mut object = Object::new(info.class.clone(), info.version);
        let mut counters = Counters::new();
        self.elements(c, info, &mut object, &mut counters)?;
        exact(c, end, class, version.max(0) as u16)?;
        Ok(object)
    }

    fn elements(
        &mut self,
        c: &mut Cursor,
        info: &Info,
        object: &mut Object,
        counters: &mut Counters,
    ) -> Result<()> {
        for el in &info.elements {
            if el.e.kind == ElementKind::Base {
                let base = match el.e.type_code {
                    types::TOBJECT => self.tobject(c)?,
                    types::TNAMED => self.tnamed(c)?,
                    types::BASE => self.class(c, &el.class)?,
                    other => {
                        return Err(Error::Unsupported(format!(
                            "{}: base class {} of type {other}",
                            info.class, el.name
                        )))
                    }
                };
                collect_counters(&base, counters);
                object.bases.push(base);
            } else {
                self.charge(c, MEMBER)?;
                let value = self.member(c, el, el.e.type_code, counters)?;
                if is_integer_counter(el.e.type_code) {
                    if let Some(n) = counter_value(&value) {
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
    fn member(
        &mut self,
        c: &mut Cursor,
        el: &Element,
        t: i32,
        counters: &Counters,
    ) -> Result<Value> {
        use types::*;
        let e = &el.e;
        let unsupported =
            || Error::Unsupported(format!("{} of type {t} ({})", el.what, e.type_name));
        let length = || match usize::try_from(e.array_length) {
            Ok(n) if n > 0 => Ok(n),
            _ => Err(Error::Unsupported(format!(
                "{}: fixed array of length {}",
                el.what, e.array_length
            ))),
        };
        match t {
            CHAR..=FLOAT16 => self.basic(c, t, &el.name, &e.title),
            _ if OFFSET_L < t && t < OFFSET_P => {
                let n = length()?;
                self.basics(c, t - OFFSET_L, n, &el.name, &e.title)
            }
            _ if OFFSET_P < t && t < OFFSET_P + 20 => {
                let name = e
                    .counter
                    .as_ref()
                    .map(|k| k.name.as_str())
                    .unwrap_or_default();
                let n = counters
                    .iter()
                    .rev()
                    .find(|(k, _)| k == name)
                    .map(|(_, n)| *n)
                    .ok_or_else(|| {
                        c.error(format!("{}: no counter {name} read before it", el.what))
                    })?;
                let n =
                    usize::try_from(n).map_err(|_| c.error(format!("{}: count {n}", el.what)))?;
                if c.u8()? == 0 {
                    return Ok(Value::Null);
                }
                self.basics(c, t - OFFSET_P, n, &el.name, &e.title)
            }
            OBJECT | ANY | OBJECT_P_NOT_NULL | ANY_P_NOT_NULL => {
                Ok(Value::Object(Box::new(self.class(c, &el.class)?)))
            }
            OBJECT_POINTER | ANY_POINTER => self.pointer(c),
            TSTRING => Ok(Value::Str(c.string()?)),
            TOBJECT => Ok(Value::Object(Box::new(self.tobject(c)?))),
            TNAMED => Ok(Value::Object(Box::new(self.tnamed(c)?))),
            _ if t == e.type_code
                && ((OFFSET_L + OBJECT..=OFFSET_L + TNAMED).contains(&t)
                    || t == OFFSET_L + ANY_P_NOT_NULL
                    || t == OFFSET_L + ANY_POINTER) =>
            {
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
            DOUBLE32 => {
                let pack = crate::float_pack::FloatPack::from_title(title, false)?;
                let raw = c.bytes(pack.wire_size())?;
                Value::Float(pack.decode_f64(raw)?)
            }
            FLOAT16 => {
                let pack = crate::float_pack::FloatPack::from_title(title, true)?;
                let raw = c.bytes(pack.wire_size())?;
                Value::Float(pack.decode_f32(raw)? as f64)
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
    fn basics(
        &mut self,
        c: &mut Cursor,
        code: i32,
        n: usize,
        name: &str,
        title: &str,
    ) -> Result<Value> {
        use types::*;
        let pack = match code {
            DOUBLE32 => Some(crate::float_pack::FloatPack::from_title(title, false)?),
            FLOAT16 => Some(crate::float_pack::FloatPack::from_title(title, true)?),
            _ => None,
        };
        let width = match code {
            CHAR | UCHAR | BOOL => 1,
            SHORT | USHORT => 2,
            INT | COUNTER | UINT | FLOAT | BITS => 4,
            DOUBLE32 | FLOAT16 => pack.expect("float pack resolved").wire_size(),
            LONG | LONG64 | ULONG | ULONG64 | DOUBLE => 8,
            _ => return Err(Error::Unsupported(format!("{name}: array of type {code}"))),
        };
        if n.checked_mul(width).is_none_or(|b| b > c.remaining()) {
            return Err(c.error(format!(
                "{name}: {n} values of {width} bytes, {} bytes remain",
                c.remaining()
            )));
        }
        match code {
            DOUBLE => {
                self.charge_n(c, n, 8)?;
                Ok(Value::Doubles(values(c, n, 8, name, |c| c.f64())?))
            }
            FLOAT => {
                self.charge_n(c, n, 8)?;
                Ok(Value::Doubles(values(c, n, 4, name, |c| {
                    Ok(c.f32()? as f64)
                })?))
            }
            DOUBLE32 => {
                let p = pack.expect("Double32_t pack");
                self.charge_n(c, n, 8)?;
                Ok(Value::Doubles(values(c, n, width, name, |c| {
                    p.decode_f64(c.bytes(width)?)
                })?))
            }
            FLOAT16 => {
                let p = pack.expect("Float16_t pack");
                self.charge_n(c, n, 8)?;
                Ok(Value::Doubles(values(c, n, width, name, |c| {
                    Ok(p.decode_f32(c.bytes(width)?)? as f64)
                })?))
            }
            _ => {
                self.charge_n(c, n, VALUE)?;
                (0..n)
                    .map(|_| self.basic(c, code, name, title))
                    .collect::<Result<Vec<_>>>()
                    .map(Value::Array)
            }
        }
    }

    /// A container member (`kSTL`, `kSTLp`): a `std::string`, or a container's version header (with the member-wise
    /// bit when ROOT streamed it member-wise), its size and elements.
    fn stl_member(&mut self, c: &mut Cursor, el: &Element) -> Result<Value> {
        let (stl_type, _) = el.e.stl.unwrap_or((0, 0));
        let t = match &el.ty {
            Some(t) => t,
            None => {
                return Err(parse_type(el.e.type_name.trim_end_matches('*'))
                    .err()
                    .unwrap_or_else(|| {
                        Error::Unsupported(format!(
                            "{}: container of type {}",
                            el.what, el.e.type_name
                        ))
                    }))
            }
        };
        if stl_type == types::STL_STRING || *t == Type::StdString {
            let (_, end) = counted_version(c, &el.name)?;
            let s = c.string()?;
            exact(c, end, &el.what, 0)?;
            return Ok(Value::Str(s));
        }
        let Type::Stl { kind, args } = t else {
            return Err(Error::Unsupported(format!(
                "{}: container of type {}",
                el.what, el.e.type_name
            )));
        };
        self.container(c, *kind, args, &el.what)
    }

    /// A container with its version header: member-wise (the value class's version, then each member of every
    /// element in turn) or object-wise (each element in turn).
    fn container(&mut self, c: &mut Cursor, kind: i32, args: &[Type], what: &str) -> Result<Value> {
        self.descend(c, true, |r, c| r.container_inner(c, kind, args, what))
    }

    fn container_inner(
        &mut self,
        c: &mut Cursor,
        kind: i32,
        args: &[Type],
        what: &str,
    ) -> Result<Value> {
        let (version, end) = counted_version(c, what)?;
        let value = if version & STREAMED_MEMBER_WISE != 0 {
            let class = value_class(kind, args).ok_or_else(|| {
                Error::Unsupported(format!("{what}: member-wise container of {args:?}"))
            })?;
            let class = normalise(&class);
            // Match `TBufferFile::ReadVersion` / `ReadVersionForMemberWise`: optional 4-byte byte count
            // flagged by `kByteCountVMask` (0x4000), then signed 16-bit version, with a 4-byte checksum
            // only when `v == 0` (refusing negative versions rather than misreading them as checksums).
            const BYTE_COUNT_VMASK: u16 = 0x4000;
            let mut raw_v = c.u16()?;
            if (raw_v & 0xC000) == BYTE_COUNT_VMASK {
                let low = c.u16()?;
                let bcnt = (((raw_v & !BYTE_COUNT_VMASK) as u32) << 16) | (low as u32);
                if c.pos().checked_add(bcnt as usize).is_none_or(|e| e > end) {
                    return Err(c.error(format!(
                        "{what}: member-wise value-class byte count {bcnt} runs past container"
                    )));
                }
                raw_v = c.u16()?;
            }
            let v = raw_v as i16 as i32;
            if v < 0 {
                return Err(c.error(format!(
                    "{what}: negative member-wise value-class version {v}"
                )));
            }
            let checksum = if v == 0
                && self
                    .infos
                    .nonzero
                    .get(class.as_str())
                    .copied()
                    .unwrap_or(true)
            {
                Some(c.u32()?)
            } else {
                None
            };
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
                        Some(sum) => Error::Unsupported(format!(
                            "{what}: no streamer info of {class} with checksum {sum:#x}"
                        )),
                        None => Error::Unsupported(format!(
                            "{what}: no streamer info of {class} version {v}"
                        )),
                    })?;
                    &made
                }
            };
            let mut visited = Vec::new();
            let stats = self.member_wise_plan(c, info, what, &mut visited)?;
            if stats.leaves == 0 {
                // ROOT would make `n` objects without reading a byte.
                return Err(Error::Unsupported(format!(
                    "{what}: member-wise container of {class}, which has no members"
                )));
            }
            if n > c.remaining() {
                return Err(c.error(format!(
                    "{what}: {n} elements, {} bytes remain",
                    c.remaining()
                )));
            }
            let per_item = stats
                .objects_per_item
                .saturating_mul(OBJECT)
                .saturating_add(VALUE)
                .saturating_add(stats.members_per_item.saturating_mul(MEMBER));
            self.charge_n(c, n, per_item)?;
            let mut objects: Vec<Object> = (0..n)
                .map(|_| Object::new(info.class.clone(), info.version))
                .collect();
            let mut counters: Vec<Counters> = vec![Counters::new(); n];
            self.member_wise_elements(c, info, &mut objects, &mut counters, what)?;
            Value::Array(
                objects
                    .into_iter()
                    .map(|o| Value::Object(Box::new(o)))
                    .collect(),
            )
        } else {
            self.elements_of(c, kind, args, what)?
        };
        exact(c, end, what, version & !STREAMED_MEMBER_WISE)?;
        Ok(value)
    }

    /// Look up the [`Info`] of a `TStreamerBase` element (for flattening base classes inside member-wise STL containers).
    fn base_info(&self, el: &Element) -> Result<&'i Info> {
        let class = el.class.as_str();
        let version = el.e.base_version.unwrap_or(0);
        if let Some(&(_, from)) = CLASS_BUFFER_FROM.iter().find(|(name, _)| *name == class) {
            if version > 0 && version < from {
                return Err(Error::Unsupported(format!(
                    "{class} version {version} (its layout before version {from} is not read)"
                )));
            }
        }
        if let Some(info) = self.infos.at_version(class, version) {
            return Ok(info);
        }
        if version <= 0 {
            if let Some(versions) = self.infos.by_version.get(class) {
                if versions.len() == 1 {
                    let &idx = versions.values().next().unwrap();
                    return Ok(&self.infos.list[idx]);
                }
            }
        }
        Err(Error::Unsupported(format!(
            "{class} version {version}: no streamer info in the file"
        )))
    }

    /// Validate a class's member-wise layout recursively across its base classes before allocating `n` objects,
    /// returning how many leaf fields, `Object` shells, and member slots each element will allocate.
    fn member_wise_plan<'a>(
        &'a self,
        c: &Cursor,
        info: &'a Info,
        what: &str,
        visited: &mut Vec<(&'a str, i32)>,
    ) -> Result<MemberWiseStats> {
        const MAX_BASE_DEPTH: usize = 128;
        let key = (info.class.as_str(), info.version);
        if visited.contains(&key) {
            return Err(c.error(format!(
                "{what}: cyclic base class hierarchy involving {}",
                info.class
            )));
        }
        if visited.len() >= MAX_BASE_DEPTH {
            return Err(c.error(format!(
                "{what}: base classes nested more than {MAX_BASE_DEPTH} deep"
            )));
        }
        visited.push(key);
        let mut stats = MemberWiseStats {
            leaves: 0,
            objects_per_item: 1,
            members_per_item: 0,
        };
        for el in &info.elements {
            if el.e.kind == ElementKind::Base {
                match el.e.type_code {
                    types::TOBJECT => {
                        stats.leaves += 1;
                        stats.objects_per_item = stats.objects_per_item.saturating_add(1);
                        stats.members_per_item = stats.members_per_item.saturating_add(2);
                    }
                    types::TNAMED => {
                        stats.leaves += 1;
                        stats.objects_per_item = stats.objects_per_item.saturating_add(2);
                        stats.members_per_item = stats.members_per_item.saturating_add(4);
                    }
                    types::BASE => {
                        if is_handwritten(&el.class) {
                            stats.leaves += 1;
                            stats.objects_per_item = stats.objects_per_item.saturating_add(1);
                            stats.members_per_item = stats.members_per_item.saturating_add(4);
                        } else {
                            let base_info = self.base_info(el)?;
                            let sub = self.member_wise_plan(c, base_info, what, visited)?;
                            stats.leaves = stats.leaves.saturating_add(sub.leaves);
                            stats.objects_per_item =
                                stats.objects_per_item.saturating_add(sub.objects_per_item);
                            stats.members_per_item =
                                stats.members_per_item.saturating_add(sub.members_per_item);
                        }
                    }
                    other => {
                        visited.pop();
                        return Err(Error::Unsupported(format!(
                            "{}: base class {} of type {other}",
                            info.class, el.name
                        )));
                    }
                }
            } else {
                if is_fixed_array(el.e.type_code) && el.e.array_length <= 0 {
                    visited.pop();
                    return Err(Error::Unsupported(format!(
                        "{}: fixed array of length {}",
                        el.what, el.e.array_length
                    )));
                }
                stats.leaves += 1;
                stats.members_per_item = stats.members_per_item.saturating_add(1);
            }
        }
        visited.pop();
        Ok(stats)
    }

    /// Read member-wise elements of `info` into `objects` (and their per-element `counters`), recursively
    /// flattening `TStreamerBase` classes in the order ROOT streams them.
    fn member_wise_elements(
        &mut self,
        c: &mut Cursor,
        info: &Info,
        objects: &mut [Object],
        counters: &mut [Counters],
        what: &str,
    ) -> Result<()> {
        self.descend(c, true, |r, c| {
            r.member_wise_elements_inner(c, info, objects, counters, what)
        })
    }

    fn member_wise_elements_inner(
        &mut self,
        c: &mut Cursor,
        info: &Info,
        objects: &mut [Object],
        counters: &mut [Counters],
        what: &str,
    ) -> Result<()> {
        for el in &info.elements {
            if el.e.kind == ElementKind::Base {
                match el.e.type_code {
                    types::TOBJECT => {
                        for (object, ctrs) in objects.iter_mut().zip(counters.iter_mut()) {
                            let base = self.tobject(c)?;
                            collect_counters(&base, ctrs);
                            object.bases.push(base);
                        }
                    }
                    types::TNAMED => {
                        for (object, ctrs) in objects.iter_mut().zip(counters.iter_mut()) {
                            let base = self.tnamed(c)?;
                            collect_counters(&base, ctrs);
                            object.bases.push(base);
                        }
                    }
                    types::BASE => {
                        if is_handwritten(&el.class) {
                            for (object, ctrs) in objects.iter_mut().zip(counters.iter_mut()) {
                                let base = self.class(c, &el.class)?;
                                collect_counters(&base, ctrs);
                                object.bases.push(base);
                            }
                        } else {
                            let base_info = self.base_info(el)?;
                            let mut bases: Vec<Object> = (0..objects.len())
                                .map(|_| Object::new(base_info.class.clone(), base_info.version))
                                .collect();
                            self.member_wise_elements(c, base_info, &mut bases, counters, what)?;
                            for (object, base) in objects.iter_mut().zip(bases) {
                                object.bases.push(base);
                            }
                        }
                    }
                    other => {
                        return Err(Error::Unsupported(format!(
                            "{}: base class {} of type {other}",
                            info.class, el.name
                        )))
                    }
                }
                continue;
            }
            if el.e.type_code == types::STL {
                // A container or string member of the value class: one version header around that member of
                // every element, each without a header of its own.
                let (v, member_end) = counted_version(c, &el.what)?;
                if v & STREAMED_MEMBER_WISE != 0 {
                    return Err(Error::Unsupported(format!(
                        "{what}: {} streamed member-wise inside a member-wise container",
                        el.what
                    )));
                }
                let string = el.e.stl.is_some_and(|(kind, _)| kind == types::STL_STRING);
                for object in objects.iter_mut() {
                    let value = match &el.ty {
                        _ if string => Value::Str(c.string()?),
                        Some(Type::StdString) => Value::Str(c.string()?),
                        Some(Type::Stl { kind, args }) => {
                            self.elements_of(c, *kind, args, &el.what)?
                        }
                        _ => {
                            return Err(Error::Unsupported(format!(
                                "{what}: {} of type {}",
                                el.what, el.e.type_name
                            )))
                        }
                    };
                    object.members.push((el.name.clone(), value));
                }
                exact(c, member_end, &el.what, v)?;
                continue;
            }
            for (object, ctrs) in objects.iter_mut().zip(counters.iter_mut()) {
                let value = self.member(c, el, el.e.type_code, ctrs)?;
                if is_integer_counter(el.e.type_code) {
                    if let Some(n) = counter_value(&value) {
                        ctrs.push((el.name.clone(), n));
                    }
                }
                object.members.push((el.name.clone(), value));
            }
        }
        Ok(())
    }

    /// A container's size and its elements, object-wise, without a version header (as inside another container).
    fn elements_of(
        &mut self,
        c: &mut Cursor,
        kind: i32,
        args: &[Type],
        what: &str,
    ) -> Result<Value> {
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
                out.push(Value::Object(Box::new(
                    Object::new(class.clone(), 0)
                        .with("first", first)
                        .with("second", second),
                )));
            }
            return Ok(Value::Array(out));
        }
        match &args[0] {
            // Verified against ROOT 6.38.04: `TGenCollectionProxy` always passes `ele = nullptr` for
            // `Double32_t` / `Float16_t` elements directly inside STL containers (ignoring member title ranges).
            Type::Basic(code) => self.basics(c, *code, n, what, ""),
            t => {
                if n > c.remaining() {
                    return Err(c.error(format!(
                        "{what}: {n} elements, {} bytes remain",
                        c.remaining()
                    )));
                }
                self.charge_n(c, n, VALUE)?;
                (0..n)
                    .map(|_| self.element(c, t, what))
                    .collect::<Result<Vec<_>>>()
                    .map(Value::Array)
            }
        }
    }

    /// One element of a container, object-wise.
    fn element(&mut self, c: &mut Cursor, t: &Type, what: &str) -> Result<Value> {
        match t {
            // See note in `elements_of`: STL element basic types use default `Double32_t`/`Float16_t` packing.
            Type::Basic(code) => self.basic(c, *code, what, ""),
            Type::StdString | Type::TString => Ok(Value::Str(c.string()?)),
            Type::Pointer(_) => self.pointer(c),
            Type::Class(class) => Ok(Value::Object(Box::new(self.class(c, class)?))),
            Type::Stl { kind, args } => {
                self.descend(c, true, |r, c| r.elements_of(c, *kind, args, what))
            }
        }
    }

    /// `TClass* fArr; //[n]` or `TClass** fArr; //[n]` (`kStreamLoop`): a version header, then the counted objects,
    /// each by its class's `Streamer` (or as an object pointer).
    fn stream_loop(&mut self, c: &mut Cursor, el: &Element, counters: &Counters) -> Result<Value> {
        let what = &el.what;
        let (version, end) = counted_version(c, what)?;
        let name =
            el.e.counter
                .as_ref()
                .map(|k| k.name.as_str())
                .unwrap_or_default();
        let n = counters
            .iter()
            .rev()
            .find(|(k, _)| k == name)
            .map(|(_, n)| *n)
            .ok_or_else(|| c.error(format!("{what}: no counter {name} read before it")))?;
        let n = usize::try_from(n).map_err(|_| c.error(format!("{what}: count {n}")))?;
        if n > c.remaining() {
            return Err(c.error(format!(
                "{what}: {n} objects, {} bytes remain",
                c.remaining()
            )));
        }
        self.charge_n(c, n, VALUE)?;
        let pointers = el.e.type_name.contains("**");
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(if pointers {
                self.pointer(c)?
            } else {
                Value::Object(Box::new(self.class(c, &el.class)?))
            });
        }
        exact(c, end, what, version)?;
        Ok(Value::Array(out))
    }

    /// `TObject::Streamer`: version, `fUniqueID`, `fBits` and the process ID of a referenced object.
    pub fn tobject(&mut self, c: &mut Cursor) -> Result<Object> {
        let (unique_id, bits) = tobject(c)?;
        Ok(Object::new("TObject", 1)
            .with("fUniqueID", Value::UInt(unique_id as u64))
            .with("fBits", Value::UInt(bits as u64)))
    }

    /// `TNamed::Streamer`: a version header (version 1), its `TObject`, `fName` and `fTitle`.
    pub fn tnamed(&mut self, c: &mut Cursor) -> Result<Object> {
        let (version, end) = counted_version(c, "TNamed")?;
        if version != 1 {
            return Err(Error::Unsupported(format!("TNamed version {version}")));
        }
        let mut object = Object::new("TNamed", 1);
        object.bases.push(self.tobject(c)?);
        let object = object
            .with("fName", Value::Str(c.string()?))
            .with("fTitle", Value::Str(c.string()?));
        exact(c, end, "TNamed", version)?;
        Ok(object)
    }

    /// `TObjString::Streamer`: a version header (version 1), its `TObject` and `fString`.
    fn tobjstring(&mut self, c: &mut Cursor) -> Result<Object> {
        let (version, end) = counted_version(c, "TObjString")?;
        if version != 1 {
            return Err(Error::Unsupported(format!("TObjString version {version}")));
        }
        let mut object = Object::new("TObjString", 1);
        object.bases.push(self.tobject(c)?);
        let s = c.string()?;
        exact(c, end, "TObjString", version)?;
        Ok(object.with("fString", Value::Str(s)))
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
        let name = if version > 1 {
            c.string()?
        } else {
            String::new()
        };
        let n = crate::streamed::count(c, class)?;
        if n > c.remaining() {
            return Err(c.error(format!(
                "{class} of {n} objects, {} bytes remain",
                c.remaining()
            )));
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
                options.push(Value::Str(
                    String::from_utf8_lossy(c.bytes(len)?).into_owned(),
                ));
            }
        }
        exact(c, end, class, version)?;
        Ok(object
            .with("fName", Value::Str(name))
            .with("objects", Value::Array(objects))
            .with("options", Value::Array(options)))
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
        let name = if version > 1 {
            c.string()?
        } else {
            String::new()
        };
        let n = crate::streamed::count(c, "TObjArray")?;
        let lower_bound = c.i32()?;
        if n > c.remaining() {
            return Err(c.error(format!(
                "TObjArray of {n} objects, {} bytes remain",
                c.remaining()
            )));
        }
        self.charge_n(c, n, VALUE)?;
        let objects = (0..n)
            .map(|_| self.pointer(c))
            .collect::<Result<Vec<_>>>()?;
        exact(c, end, "TObjArray", version)?;
        Ok(object
            .with("fName", Value::Str(name))
            .with("fLowerBound", Value::Int(lower_bound as i64))
            .with("objects", Value::Array(objects)))
    }

    /// `TMap::Streamer` (version 1 to 3): its `TObject` (from version 3), `fName` (from 2), the size,
    /// then `n` pairs of `(key, value)` object pointers. Members `fName`, `keys`, `values`.
    fn tmap(&mut self, c: &mut Cursor) -> Result<Object> {
        let (version, end) = counted_version(c, "TMap")?;
        if !(1..=3).contains(&version) {
            return Err(Error::Unsupported(format!("TMap version {version}")));
        }
        let mut object = Object::new("TMap", version as i32);
        if version > 2 {
            object.bases.push(self.tobject(c)?);
        }
        let name = if version > 1 {
            c.string()?
        } else {
            String::new()
        };
        let n = crate::streamed::count(c, "TMap")?;
        if n > c.remaining() / 8 {
            return Err(c.error(format!(
                "TMap of {n} entries, {} bytes remain",
                c.remaining()
            )));
        }
        self.charge_n(c, n, 2 * VALUE)?;
        let mut keys = Vec::with_capacity(n);
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            keys.push(self.pointer(c)?);
            vals.push(self.pointer(c)?);
        }
        exact(c, end, "TMap", version)?;
        Ok(object
            .with("fName", Value::Str(name))
            .with("keys", Value::Array(keys))
            .with("values", Value::Array(vals)))
    }

    /// `TPair`: `TObject`, `fKey` (object pointer), `fValue` (object pointer).
    fn tpair(&mut self, c: &mut Cursor) -> Result<Object> {
        let mut object = Object::new("TPair", 0);
        object.bases.push(self.tobject(c)?);
        let key = self.pointer(c)?;
        let value = self.pointer(c)?;
        Ok(object.with("fKey", key).with("fValue", value))
    }

    /// `TExMap::Streamer` (version 3): `TObject`, `fSize`, `fTally`, then `fTally` entries of
    /// `(slot: i32, hash: u64, key: i64, value: i64)`. Members `fSize`, `fTally`, `keys`, `values`.
    fn texmap(&mut self, c: &mut Cursor) -> Result<Object> {
        let (version, end) = counted_version(c, "TExMap")?;
        if version != 3 {
            return Err(Error::Unsupported(format!("TExMap version {version}")));
        }
        let mut object = Object::new("TExMap", 3);
        object.bases.push(self.tobject(c)?);
        let size = c.i32()?;
        let tally = crate::streamed::count(c, "TExMap")?;
        if tally > c.remaining() / 28 {
            return Err(c.error(format!(
                "TExMap of {tally} entries, {} bytes remain",
                c.remaining()
            )));
        }
        self.charge_n(c, tally, 2 * VALUE)?;
        let mut keys = Vec::with_capacity(tally);
        let mut vals = Vec::with_capacity(tally);
        for _ in 0..tally {
            let _slot = c.i32()?;
            let _hash = c.u64()?;
            keys.push(Value::Int(c.i64()?));
            vals.push(Value::Int(c.i64()?));
        }
        exact(c, end, "TExMap", version)?;
        Ok(object
            .with("fSize", Value::Int(size as i64))
            .with("fTally", Value::Int(tally as i64))
            .with("keys", Value::Array(keys))
            .with("values", Value::Array(vals)))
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
            return Err(c.error(format!(
                "TRefArray of {n} objects, {} bytes remain",
                c.remaining()
            )));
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
        // `TObject::kHasUUID = BIT(5)` (ROOT `TObject.h`).
        const HAS_UUID: u64 = 1 << 5;
        let has_uuid = matches!(base.get("fBits"), Some(Value::UInt(bits)) if bits & HAS_UUID != 0);
        object.bases.push(base);
        Ok(if has_uuid {
            object.with("uuid", Value::Str(c.string()?))
        } else {
            object.with("pid", Value::UInt(c.u16()? as u64))
        })
    }

    /// `TArrayC` ... `TArrayD` as their `Streamer` writes them: `fN`, then `fN` values, no version header. Member
    /// `fArray`.
    fn tarray(&mut self, c: &mut Cursor, class: &str) -> Result<Object> {
        let n = crate::streamed::count(c, class)?;
        if n > c.remaining() {
            return Err(c.error(format!(
                "{class} of {n} values, {} bytes remain",
                c.remaining()
            )));
        }
        self.charge_n(c, n, VALUE)?;
        let array = match class {
            "TArrayD" => Value::Doubles(values(c, n, 8, class, |c| c.f64())?),
            "TArrayF" => Value::Doubles(values(c, n, 4, class, |c| Ok(c.f32()? as f64))?),
            "TArrayC" => Value::Array(values(c, n, 1, class, |c| {
                Ok(Value::Int(c.u8()? as i8 as i64))
            })?),
            "TArrayS" => Value::Array(values(c, n, 2, class, |c| Ok(Value::Int(c.i16()? as i64)))?),
            "TArrayI" => Value::Array(values(c, n, 4, class, |c| Ok(Value::Int(c.i32()? as i64)))?),
            _ => Value::Array(values(c, n, 8, class, |c| Ok(Value::Int(c.i64()?)))?),
        };
        Ok(Object::new(class, 1)
            .with("fN", Value::Int(n as i64))
            .with("fArray", array))
    }

    /// `TMatrixTSym<double>::Streamer` / `TMatrixTSym<float>::Streamer`: a `TMatrixTBase<T>` record (its version
    /// header and members), then, after that record's byte count, the upper triangle row by row (`fNcols - i`
    /// values of row `i`). Member `fElements` holds the whole matrix, row by row, widened to `f64`.
    fn matrix_sym(
        &mut self,
        c: &mut Cursor,
        class: &str,
        base_class: &str,
        is_float: bool,
    ) -> Result<Object> {
        let base = self.class_buffer(c, base_class)?;
        let int = |name: &str| match base.get(name) {
            Some(Value::Int(n)) => usize::try_from(*n).ok(),
            _ => None,
        };
        let (rows, cols) = (int("fNrows"), int("fNcols"));
        let (Some(rows), Some(cols)) = (rows, cols) else {
            return Err(c.error(format!("{class} without a size")));
        };
        let Some(nelems) = rows.checked_mul(cols) else {
            return Err(c.error(format!(
                "{class} of {rows} x {cols} overflows element count"
            )));
        };
        if rows != cols || int("fNelems") != Some(nelems) {
            return Err(c.error(format!(
                "{class} of {rows} x {cols} with {:?} elements",
                int("fNelems")
            )));
        }
        let Some(triangle) = rows
            .checked_add(1)
            .and_then(|r| rows.checked_mul(r))
            .map(|p| p / 2)
        else {
            return Err(c.error(format!("{class} of {rows} rows overflows triangle count")));
        };
        let width = if is_float { 4 } else { 8 };
        if triangle > c.remaining() / width {
            return Err(c.error(format!(
                "{class} of {rows} rows, {} bytes remain",
                c.remaining()
            )));
        }
        self.charge_n(c, nelems, 8)?;
        let mut elements = vec![0.0; nelems];
        for i in 0..rows {
            for j in i..cols {
                let v = if is_float { c.f32()? as f64 } else { c.f64()? };
                elements[i * cols + j] = v;
                elements[j * cols + i] = v;
            }
        }
        let mut object = Object::new(class, base.version);
        object.bases.push(base);
        Ok(object.with("fElements", Value::Doubles(elements)))
    }
}

struct MemberWiseStats {
    leaves: usize,
    objects_per_item: usize,
    members_per_item: usize,
}

fn is_handwritten(class: &str) -> bool {
    matches!(
        class,
        "TObject"
            | "TNamed"
            | "TObjString"
            | "TString"
            | "TList"
            | "THashList"
            | "TObjArray"
            | "TMap"
            | "TPair"
            | "TRefArray"
            | "TRef"
            | "TExMap"
            | "TArrayC"
            | "TArrayS"
            | "TArrayI"
            | "TArrayL"
            | "TArrayL64"
            | "TArrayF"
            | "TArrayD"
            | "TMatrixTSym<double>"
            | "TMatrixDSym"
            | "TMatrixTSym<float>"
            | "TMatrixFSym"
    ) || crate::custom::is_custom(class)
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
        let Some(Type::Class(c)) = args.first() else {
            return None;
        };
        let (_, inner) = template_args(c)?;
        inner
            .into_iter()
            .map(parse_normalised)
            .collect::<Result<Vec<_>>>()
            .ok()?
    };
    let element = |name: &str, t: &Type| -> Option<StreamerElement> {
        let (kind, type_code, stl) = match t {
            Type::Basic(code) => (ElementKind::BasicType, *code, None),
            Type::StdString => (
                ElementKind::StlString,
                types::STL,
                Some((types::STL_STRING, types::STL_STRING)),
            ),
            Type::TString => (ElementKind::String, types::TSTRING, None),
            _ => return None,
        };
        Some(StreamerElement {
            kind,
            name: name.into(),
            title: String::new(),
            type_code,
            type_name: String::new(),
            size: 0,
            array_length: 0,
            array_dim: 0,
            max_index: [0; 5],
            counter: None,
            base_version: None,
            stl,
        })
    };
    let [first, second] = args.as_slice() else {
        return None;
    };
    let elements = vec![element("first", first)?, element("second", second)?];
    Some(Info::new(StreamerInfo {
        class: value_class(stl::MAP, &args)?,
        version: 1,
        checksum: 0,
        elements,
    }))
}

/// Whether a type code is a fixed-length array (`kOffsetL` plus a basic or object type).
fn is_fixed_array(t: i32) -> bool {
    types::OFFSET_L < t && t < types::OFFSET_P
}

/// Whether `type_code` is a scalar integer basic type that ROOT may use as a counted-array counter.
fn is_integer_counter(type_code: i32) -> bool {
    use types::*;
    matches!(
        type_code,
        CHAR | SHORT | INT | LONG | COUNTER | UCHAR | USHORT | UINT | ULONG | LONG64 | ULONG64
    )
}

/// Extract an integer counter value from `Value::Int` or `Value::UInt`.
fn counter_value(value: &Value) -> Option<i64> {
    match value {
        Value::Int(n) => Some(*n),
        Value::UInt(n) => i64::try_from(*n).ok(),
        _ => None,
    }
}

/// The counters a base class read, for counted arrays of the derived class.
fn collect_counters(base: &Object, counters: &mut Counters) {
    for b in &base.bases {
        collect_counters(b, counters);
    }
    for (name, value) in &base.members {
        if let Some(n) = counter_value(value) {
            counters.push((name.clone(), n));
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
        Value::Bytes(_) => "bytes",
        Value::Object(_) | Value::Pointer(_) => "an object",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_names_are_parsed() {
        assert_eq!(
            normalise("std::vector<std::pair<std::string, int> >"),
            "vector<pair<string,int>>"
        );
        assert_eq!(
            normalise("map<string,vector<int> >*"),
            "map<string,vector<int>>*"
        );
        assert_eq!(normalise("unsigned  long long"), "unsigned long long");
        assert_eq!(normalise("const TNamed *"), "TNamed*");
        assert_eq!(
            parse_type("vector<unsigned int>").unwrap(),
            Type::Stl {
                kind: stl::VECTOR,
                args: vec![Type::Basic(types::UINT)]
            }
        );
        let map = parse_type("map<TString,RooExpensiveObjectCache::ExpensiveObject*>").unwrap();
        assert_eq!(
            map,
            Type::Stl {
                kind: stl::MAP,
                args: vec![
                    Type::TString,
                    Type::Pointer("RooExpensiveObjectCache::ExpensiveObject".into())
                ]
            }
        );
        let Type::Stl { kind, args } = parse_type("map<string, vector<int> >").unwrap() else {
            panic!()
        };
        assert_eq!(
            value_class(kind, &args).unwrap(),
            "pair<string,vector<int>>"
        );
        assert_eq!(
            parse_type("vector<RooAbsArg*>").unwrap(),
            Type::Stl {
                kind: stl::VECTOR,
                args: vec![Type::Pointer("RooAbsArg".into())]
            }
        );
        assert!(matches!(
            parse_type("vector<int*>"),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(parse_type("bitset<8>").unwrap(), Type::Class(_)));
        assert!(matches!(
            parse_type(&format!("vector<{}>", "vector<".repeat(600))),
            Err(Error::Unsupported(_))
        ));
    }

    fn mk_el(
        kind: ElementKind,
        name: &str,
        title: &str,
        type_code: i32,
        type_name: &str,
    ) -> StreamerElement {
        StreamerElement {
            kind,
            name: name.into(),
            title: title.into(),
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

    fn mk_rec(version: u16, body: &[u8]) -> Vec<u8> {
        let mut out = (0x4000_0000u32 | (body.len() as u32 + 2))
            .to_be_bytes()
            .to_vec();
        out.extend(version.to_be_bytes());
        out.extend(body);
        out
    }

    #[test]
    fn tref_uses_khasuuid_bit_5_not_bit_7() {
        let table = StreamerTable::new(&[]);

        // Case 1: TObject bits with bit 5 (kHasUUID = 1 << 5 = 0x20) set -> followed by TString UUID.
        let uuid_str = "f9d77288-f3ec-11f1-ac07-7800a8c0beef";
        let mut bytes_uuid = Vec::new();
        bytes_uuid.extend(1u16.to_be_bytes()); // TObject version 1
        bytes_uuid.extend(0u32.to_be_bytes()); // fUniqueID
        bytes_uuid.extend((1u32 << 5).to_be_bytes()); // fBits = kHasUUID
        bytes_uuid.push(uuid_str.len() as u8);
        bytes_uuid.extend_from_slice(uuid_str.as_bytes());
        let obj = parse_object_exact(&table, "TRef", &bytes_uuid, 0).unwrap();
        assert_eq!(obj.root().get_str("uuid"), Some(uuid_str));
        assert_eq!(obj.root().get("pid"), None);

        // Case 2: TObject bits with bit 7 (1 << 7 = 0x80, NOT kHasUUID) set -> followed by u16 pid.
        let mut bytes_pid = Vec::new();
        bytes_pid.extend(1u16.to_be_bytes()); // TObject version 1
        bytes_pid.extend(42u32.to_be_bytes()); // fUniqueID
        bytes_pid.extend((1u32 << 7).to_be_bytes()); // fBits = BIT(7), not kHasUUID
        bytes_pid.extend(0x1234u16.to_be_bytes()); // pid
        let obj = parse_object_exact(&table, "TRef", &bytes_pid, 0).unwrap();
        assert_eq!(obj.root().get_u64("pid"), Some(0x1234));
        assert_eq!(obj.root().get("uuid"), None);
    }

    #[test]
    fn member_title_and_member_element_recurse_bases_and_embedded_structs_safely() {
        let mut base_el = mk_el(ElementKind::Base, "GrandBase", "", types::BASE, "BASE");
        base_el.base_version = Some(2);
        let mut mid_base_el = mk_el(ElementKind::Base, "MidBase", "", types::BASE, "BASE");
        mid_base_el.base_version = Some(1);
        let mut stl_el = mk_el(
            ElementKind::Stl,
            "tracks",
            "",
            types::STL,
            "std::vector<Track>",
        );
        stl_el.stl = Some((stl::VECTOR, 61));

        let infos = vec![
            // Two versions of GrandBase to verify deterministic highest-version preference.
            StreamerInfo {
                class: "GrandBase".into(),
                version: 1,
                checksum: 111,
                elements: vec![mk_el(
                    ElementKind::BasicType,
                    "fBaseD32",
                    "[-1, 1, 8]",
                    types::DOUBLE32,
                    "Double32_t",
                )],
            },
            StreamerInfo {
                class: "GrandBase".into(),
                version: 2,
                checksum: 222,
                elements: vec![mk_el(
                    ElementKind::BasicType,
                    "fBaseD32",
                    "[-10, 10, 12]",
                    types::DOUBLE32,
                    "Double32_t",
                )],
            },
            StreamerInfo {
                class: "MidBase".into(),
                version: 1,
                checksum: 333,
                elements: vec![
                    base_el,
                    mk_el(ElementKind::ObjectAny, "fOther", "", types::ANY, "Other"),
                ],
            },
            StreamerInfo {
                class: "Other".into(),
                version: 1,
                checksum: 444,
                elements: vec![mk_el(
                    ElementKind::BasicType,
                    "fDup",
                    "[-99, 99, 10]",
                    types::DOUBLE32,
                    "Double32_t",
                )],
            },
            StreamerInfo {
                class: "Inner".into(),
                version: 1,
                checksum: 555,
                elements: vec![
                    mk_el(
                        ElementKind::BasicType,
                        "fDup",
                        "[-5, 5, 16]",
                        types::DOUBLE32,
                        "Double32_t",
                    ),
                    mk_el(
                        ElementKind::StlString,
                        "fLabel",
                        "a label",
                        types::STL,
                        "std::string",
                    ),
                ],
            },
            StreamerInfo {
                class: "Track".into(),
                version: 1,
                checksum: 666,
                elements: vec![mk_el(
                    ElementKind::BasicType,
                    "fPt",
                    "[0, 1000, 14]",
                    types::DOUBLE32,
                    "Double32_t",
                )],
            },
            StreamerInfo {
                class: "Outer".into(),
                version: 1,
                checksum: 777,
                elements: vec![
                    mid_base_el,
                    mk_el(ElementKind::Object, "fInner", "", types::OBJECT, "Inner"),
                    stl_el,
                ],
            },
            // Cyclic base and cyclic embedded struct must terminate cleanly without stack overflow.
            StreamerInfo {
                class: "CycleA".into(),
                version: 1,
                checksum: 888,
                elements: vec![
                    mk_el(ElementKind::Base, "CycleB", "", types::BASE, "BASE"),
                    mk_el(ElementKind::ObjectAny, "self_b", "", types::ANY, "CycleB"),
                ],
            },
            StreamerInfo {
                class: "CycleB".into(),
                version: 1,
                checksum: 999,
                elements: vec![
                    mk_el(ElementKind::Base, "CycleA", "", types::BASE, "BASE"),
                    mk_el(ElementKind::ObjectAny, "self_a", "", types::ANY, "CycleA"),
                ],
            },
        ];
        let table = StreamerTable::new(&infos);

        // Deterministic highest version when version/checksum omitted; explicit version respected.
        assert_eq!(
            table.member_title("GrandBase", None, None, "fBaseD32"),
            Some("[-10, 10, 12]")
        );
        assert_eq!(
            table.member_title("GrandBase", Some(1), None, "fBaseD32"),
            Some("[-1, 1, 8]")
        );
        assert_eq!(
            table.member_title("GrandBase", None, Some(111), "fBaseD32"),
            Some("[-1, 1, 8]")
        );

        // Inherited across 2 base levels (with or without branch/base prefixes).
        assert_eq!(
            table.member_title("Outer", None, None, "fBaseD32"),
            Some("[-10, 10, 12]")
        );
        assert_eq!(
            table.member_title("Outer", None, None, "evt.fBaseD32"),
            Some("[-10, 10, 12]")
        );
        assert_eq!(
            table.member_title("Outer", None, None, "evt.MidBase.GrandBase.fBaseD32"),
            Some("[-10, 10, 12]")
        );

        // Dotted embedded struct path disambiguates `Outer::fInner.fDup` from `MidBase::fOther.fDup`.
        assert_eq!(
            table.member_title("Outer", None, None, "evt.fInner.fDup"),
            Some("[-5, 5, 16]")
        );
        assert_eq!(
            table.member_title("Outer", None, None, "fOther.fDup"),
            Some("[-99, 99, 10]")
        );

        // STL container member and top-level STL class element lookup.
        assert_eq!(
            table.member_title("Outer", None, None, "evt.tracks.fPt"),
            Some("[0, 1000, 14]")
        );
        assert_eq!(
            table.member_title("std::vector<Track>", None, None, "tracks.fPt"),
            Some("[0, 1000, 14]")
        );

        // `member_element` exposes the full `StreamerElement` (e.g. `ElementKind::StlString`).
        let label = table.member_element("Outer", "evt.fInner.fLabel").unwrap();
        assert_eq!(label.kind, ElementKind::StlString);
        assert_eq!(label.title, "a label");

        // Cycles terminate cleanly with `None`.
        assert_eq!(table.member_title("CycleA", None, None, "missing"), None);
        assert_eq!(
            table.member_title("CycleA", None, None, "self_b.self_a.missing"),
            None
        );
    }

    #[test]
    fn all_integer_counter_types_and_member_wise_version_mask() {
        use crate::streamer_info::Counter;

        // 1. Direct UShort_t counter + inherited UInt_t counter from Base!
        let mut base_ref = mk_el(ElementKind::Base, "CounterBase", "", types::BASE, "BASE");
        base_ref.base_version = Some(1);
        let mut arr_from_ushort = mk_el(
            ElementKind::BasicPointer,
            "fVals",
            "[fN]",
            types::OFFSET_P + types::DOUBLE,
            "double*",
        );
        arr_from_ushort.counter = Some(Counter {
            name: "fN".into(),
            class: "Holder".into(),
            version: 1,
        });
        let mut arr_from_base_uint = mk_el(
            ElementKind::BasicPointer,
            "fBaseVals",
            "[fBaseN]",
            types::OFFSET_P + types::INT,
            "int*",
        );
        arr_from_base_uint.counter = Some(Counter {
            name: "fBaseN".into(),
            class: "CounterBase".into(),
            version: 1,
        });

        let mut vec_el = mk_el(
            ElementKind::Stl,
            "fItems",
            "",
            types::STL,
            "std::vector<SmallItem>",
        );
        vec_el.stl = Some((stl::VECTOR, 61));
        let mut mw_arr = mk_el(
            ElementKind::BasicPointer,
            "fData",
            "[fCnt]",
            types::OFFSET_P + types::FLOAT,
            "float*",
        );
        mw_arr.counter = Some(Counter {
            name: "fCnt".into(),
            class: "SmallItem".into(),
            version: 1,
        });

        let infos = vec![
            StreamerInfo {
                class: "CounterBase".into(),
                version: 1,
                checksum: 0,
                elements: vec![mk_el(
                    ElementKind::BasicType,
                    "fBaseN",
                    "",
                    types::UINT,
                    "UInt_t",
                )],
            },
            StreamerInfo {
                class: "Holder".into(),
                version: 1,
                checksum: 0,
                elements: vec![
                    base_ref,
                    mk_el(ElementKind::BasicType, "fN", "", types::USHORT, "UShort_t"),
                    arr_from_ushort,
                    arr_from_base_uint,
                ],
            },
            StreamerInfo {
                class: "SmallItem".into(),
                version: 2,
                checksum: 0,
                elements: vec![
                    mk_el(ElementKind::BasicType, "fCnt", "", types::UCHAR, "UChar_t"),
                    mw_arr,
                ],
            },
            StreamerInfo {
                class: "VecHolder".into(),
                version: 1,
                checksum: 0,
                elements: vec![vec_el],
            },
        ];
        let table = StreamerTable::new(&infos);

        // Build Holder record: CounterBase(fBaseN = 2u32), fN = 3u16, fVals = [1.5, 2.5, 3.5], fBaseVals = [10, 20].
        let mut body = mk_rec(1, &2u32.to_be_bytes());
        body.extend(3u16.to_be_bytes());
        body.push(1); // non-null fVals
        for x in [1.5f64, 2.5, 3.5] {
            body.extend(x.to_be_bytes());
        }
        body.push(1); // non-null fBaseVals
        for x in [10i32, 20] {
            body.extend(x.to_be_bytes());
        }
        let rec = mk_rec(1, &body);
        let parsed = parse_object_exact(&table, "Holder", &rec, 0).unwrap();
        assert_eq!(parsed.root().get_u64("fN"), Some(3));
        assert_eq!(parsed.root().get_u64("fBaseN"), Some(2));
        assert_eq!(
            parsed.root().get_doubles("fVals"),
            Some(&[1.5, 2.5, 3.5][..])
        );
        assert_eq!(
            parsed.root().get_array("fBaseVals"),
            Some(&[Value::Int(10), Value::Int(20)][..])
        );

        // 2. Member-wise STL container with UChar_t counter AND optional kByteCountVMask (0x4000) 4-byte byte count prefix!
        let mut mw_payload = Vec::new();
        mw_payload.extend(2i32.to_be_bytes()); // n = 2 items
        mw_payload.push(1u8); // item 0 fCnt = 1
        mw_payload.push(2u8); // item 1 fCnt = 2
        mw_payload.push(1u8); // item 0 fData non-null
        mw_payload.extend(4.25f32.to_be_bytes());
        mw_payload.push(1u8); // item 1 fData non-null
        mw_payload.extend(1.0f32.to_be_bytes());
        mw_payload.extend(2.0f32.to_be_bytes());
        let mut mw_body = (0x4000_0000u32 | (mw_payload.len() as u32 + 2))
            .to_be_bytes()
            .to_vec(); // kByteCountVMask prefix
        mw_body.extend(2u16.to_be_bytes()); // SmallItem version 2
        mw_body.extend(&mw_payload);
        let vec_holder_rec = mk_rec(1, &mk_rec(0x4000 | 9, &mw_body));
        let parsed_mw = parse_object_exact(&table, "VecHolder", &vec_holder_rec, 0).unwrap();
        let items = parsed_mw.root().get_array("fItems").unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(
            items[0].as_object().unwrap().get_doubles("fData"),
            Some(&[4.25][..])
        );
        assert_eq!(
            items[1].as_object().unwrap().get_doubles("fData"),
            Some(&[1.0, 2.0][..])
        );

        // 3. Negative member-wise version (e.g. 0x8001 = -32767) must be rejected instead of reading 4 bytes as checksum.
        let mut neg_body = (-1i16).to_be_bytes().to_vec();
        neg_body.extend(0u32.to_be_bytes()); // would-be checksum
        neg_body.extend(0i32.to_be_bytes()); // n = 0
        let neg_rec = mk_rec(1, &mk_rec(0x4000 | 9, &neg_body));
        match parse_object_exact(&table, "VecHolder", &neg_rec, 0) {
            Err(Error::Format { message, .. }) => {
                assert!(message.contains("negative member-wise"), "{message}")
            }
            other => panic!("expected negative version error, got {other:?}"),
        }
    }

    #[test]
    fn iterative_drop_handles_deep_object_and_value_on_small_stack() {
        let handle = std::thread::Builder::new()
            .name("small-drop-test".into())
            .stack_size(512 * 1024)
            .spawn(|| {
                // 15,000-deep Object::bases chain
                let mut obj = Object::new("Leaf", 1);
                for _ in 0..15_000 {
                    let mut parent = Object::new("Node", 1);
                    parent.bases.push(obj);
                    obj = parent;
                }
                drop(obj);

                // 15,000-deep Value::Object chain
                let mut val = Value::Int(42);
                for _ in 0..15_000 {
                    let mut parent = Object::new("Wrap", 1);
                    parent.members.push((Name::from("inner"), val));
                    val = Value::Object(Box::new(parent));
                }
                drop(val);

                // 15,000-deep Value::Array chain
                let mut arr = Value::Int(7);
                for _ in 0..15_000 {
                    arr = Value::Array(vec![arr]);
                }
                drop(arr);
            })
            .unwrap();
        handle.join().unwrap();
    }
}
