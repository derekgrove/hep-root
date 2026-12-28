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
use std::ops::RangeInclusive;
use std::sync::Arc;

use crate::cursor::{
    Cursor, BYTE_COUNT_MASK, CLASS_MASK, MAP_OFFSET, NEW_CLASS_TAG, STREAMED_MEMBER_WISE,
};
use crate::error::{Error, Result};
use crate::float_pack::FloatPack;
use crate::streamed::{count, counted_version, exact, tobject, values};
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

/// Iterative drop worklist for deeply nested [`Value`] and [`Object`] trees, avoiding stack overflow on teardown.
#[derive(Default)]
struct Teardown {
    values: Vec<Value>,
    objects: Vec<Object>,
}

impl Teardown {
    /// Push nested container/object values onto the worklist and drop leaf values immediately.
    fn values(&mut self, values: impl Iterator<Item = Value>) {
        self.values.extend(values.filter(|value| match value {
            Value::Array(items) => !items.is_empty(),
            Value::Object(_) => true,
            _ => false,
        }));
    }

    fn object(&mut self, object: &mut Object) {
        self.objects.append(&mut object.bases);
        self.values(object.members.drain(..).map(|(_, value)| value));
    }

    fn run(&mut self) {
        loop {
            if let Some(mut value) = self.values.pop() {
                match &mut value {
                    Value::Array(items) => self.values(items.drain(..)),
                    Value::Object(object) => self.object(object),
                    _ => {}
                }
            } else if let Some(mut object) = self.objects.pop() {
                self.object(&mut object);
            } else {
                return;
            }
        }
    }
}

impl Drop for Value {
    fn drop(&mut self) {
        // Embedded objects drain themselves onto the worklist when dropped.
        if let Value::Array(items) = self {
            if !items.is_empty() {
                let mut parts = Teardown::default();
                parts.values(items.drain(..));
                parts.run();
            }
        }
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        if !self.bases.is_empty() || !self.members.is_empty() {
            let mut parts = Teardown::default();
            parts.object(self);
            parts.run();
        }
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

/// Parse one top-level object of `class` (normalizing the class name for `read`) from `bytes`.
pub(crate) fn parse_with(
    table: &StreamerTable,
    class: &str,
    bytes: &[u8],
    origin: u64,
    read: impl FnOnce(&mut Reader, &mut Cursor, &str) -> Result<Object>,
) -> Result<StreamedObject> {
    let mut reader = Reader::new(table, bytes.len());
    // ROOT registers the object at buffer position 1 before reading it (`TKey`'s `MapObject`), so references to it
    // from inside resolve.
    let root = reader.register(1);
    let object = read(
        &mut reader,
        &mut Cursor::new(bytes, origin),
        &normalise(class),
    )?;
    reader.objects[root] = Some(object);
    Ok(StreamedObject {
        root,
        objects: reader.objects,
    })
}

/// Return `Error::Format` if trailing bytes remain after reading an entry's `what`.
fn no_trailing_bytes(c: &Cursor, class: &str, what: &str) -> Result<()> {
    if c.at_end() {
        return Ok(());
    }
    let left = c.remaining();
    Err(c.error(format!("{class}: {left} trailing bytes after {what}")))
}

/// Parse an object of `class` from raw uncompressed object bytes (`origin` is the key header length
/// for `TKey` records, or `0` for embedded/RNTuple buffers), using a pre-built [`StreamerTable`].
pub fn parse_object(
    table: &StreamerTable,
    class: &str,
    bytes: &[u8],
    origin: u64,
) -> Result<StreamedObject> {
    parse_with(table, class, bytes, origin, |r, c, class| {
        r.object(c, class, false)
    })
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
    parse_with(table, class, bytes, origin, |r, c, class| {
        let object = r.object(c, class, false)?;
        no_trailing_bytes(c, class, "object")?;
        Ok(object)
    })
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
    parse_with(table, class, bytes, origin, |r, c, class| {
        r.unsplit(c, class, version, checksum, bytes.len())
    })
}

/// Parse an unsplit STL container `TBranchElement` (e.g. `std::vector<Object>`), returning a
/// [`StreamedObject`] whose root [`Object`] has `class = normalise(class)` and member `"items"`.
pub(crate) fn parse_stl_container(
    table: &StreamerTable,
    class: &str,
    bytes: &[u8],
    origin: u64,
) -> Result<StreamedObject> {
    parse_with(table, class, bytes, origin, |r, c, class| {
        let Type::Stl { kind, args } = parse_type(class)? else {
            return Err(Error::Unsupported(format!(
                "{class} is not an STL container"
            )));
        };
        r.charge(c, 2 * OBJECT + MEMBER)?;
        let items = r.container(c, kind, &args, class)?;
        no_trailing_bytes(c, class, "STL container")?;
        Ok(Object::new(class, 0).with("items", items))
    })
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

    /// Append a base class object and return `self`.
    pub(crate) fn with_base(mut self, base: Object) -> Object {
        self.bases.push(base);
        self
    }

    /// Append a named member and return `self`.
    pub(crate) fn with(mut self, name: &str, value: Value) -> Object {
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
        let class = info.class;
        Info {
            version: info.version,
            elements: info
                .elements
                .into_iter()
                .map(|e| Element::new(&class, e))
                .collect(),
            class: normalise(&class).into(),
        }
    }
}

impl Element {
    fn new(class: &str, e: StreamerElement) -> Element {
        let type_name = e.type_name.trim_end_matches('*');
        let of = if e.kind == ElementKind::Base {
            &e.name
        } else {
            type_name
        };
        let is_container = matches!(e.type_code, types::STL | types::STL_POINTER);
        Element {
            name: e.name.as_str().into(),
            what: format!("{class}::{}", e.name).into(),
            class: normalise(of).into(),
            ty: if is_container {
                parse_type(type_name).ok()
            } else {
                None
            },
            e,
        }
    }

    /// Whether a container member is a `std::string`.
    fn is_string(&self) -> bool {
        self.ty == Some(Type::StdString)
            || self
                .e
                .stl
                .is_some_and(|(kind, _)| kind == types::STL_STRING)
    }

    /// The length of a fixed array.
    fn array_length(&self) -> Result<usize> {
        match usize::try_from(self.e.array_length) {
            Ok(n) if n > 0 => Ok(n),
            _ => Err(Error::Unsupported(format!(
                "{}: fixed array of length {}",
                self.what, self.e.array_length
            ))),
        }
    }
}

/// The parsed streamer infos of a file, indexed by normalised class name + version and by class name + checksum.
///
/// Build once per file (via [`crate::RootFile::streamer_table`] or [`StreamerTable::new`]) and reuse across any
/// number of keys or tree/RNTuple entries.
pub struct StreamerTable {
    list: Vec<Info>,
    classes: HashMap<Name, Layouts>,
}

/// Indices into [`StreamerTable::list`] for all `TStreamerInfo` records of one class.
#[derive(Default)]
struct Layouts {
    by_version: HashMap<i32, usize>,
    by_checksum: HashMap<u32, usize>,
    /// Whether any recorded `StreamerInfo` for this class has a non-zero version (indicating `ClassDef`).
    versioned: bool,
}

impl StreamerTable {
    /// Build a reusable lookup table from a file's parsed [`StreamerInfo`] records.
    pub fn new(list: &[StreamerInfo]) -> StreamerTable {
        let mut classes: HashMap<Name, Layouts> = HashMap::new();
        let checksums = list.iter().map(|info| info.checksum);
        let list: Vec<Info> = list.iter().cloned().map(Info::new).collect();
        for (i, (info, checksum)) in list.iter().zip(checksums).enumerate() {
            let layouts = classes.entry(info.class.clone()).or_default();
            layouts.by_version.entry(info.version).or_insert(i);
            layouts.by_checksum.entry(checksum).or_insert(i);
            layouts.versioned |= info.version != 0;
        }
        StreamerTable { list, classes }
    }

    /// Whether this table holds at least one streamer info for `class` (normalised).
    pub fn contains(&self, class: &str) -> bool {
        self.classes.contains_key(normalise(class).as_str())
    }

    /// Number of `StreamerInfo` entries in this table.
    pub fn len(&self) -> usize {
        self.list.len()
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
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
        self.member_element(class, version, checksum, member)
            .map(|e| e.title.as_str())
    }

    fn member_element(
        &self,
        class: &str,
        version: Option<i32>,
        checksum: Option<u32>,
        member: &str,
    ) -> Option<&StreamerElement> {
        let mut class = normalise(class);
        if !self.classes.contains_key(class.as_str()) {
            class = parse_type(&class).ok()?.item_class()?;
        }
        let segments: Vec<&str> = member.split('.').filter(|s| !s.is_empty()).collect();
        let leaf = segments.len().checked_sub(1)?;
        self.candidate_infos(&class, version, checksum)
            .into_iter()
            .find_map(|info| {
                // Try the longest dotted suffix first (e.g. `evt.fInner.fX` -> `fInner.fX` -> `fX`) so an explicit
                // embedded-struct path always beats an ambiguous bare leaf name.
                (0..segments.len())
                    .find_map(|start| {
                        self.find_member(info, &segments[start..], false, &mut Search::default())
                    })
                    // Fallback: bare leaf name inside an embedded struct when no prefix segment matched.
                    .or_else(|| {
                        self.find_member(info, &segments[leaf..], true, &mut Search::default())
                    })
            })
    }

    /// Deterministic ordered list of `Info` records for `class` (normalised): exact `checksum` first, then
    /// exact `version`, then remaining stored versions in descending version order.
    fn candidate_infos(
        &self,
        class: &str,
        version: Option<i32>,
        checksum: Option<u32>,
    ) -> Vec<&Info> {
        let Some(layouts) = self.classes.get(class) else {
            return Vec::new();
        };
        let asked_for = [
            checksum.and_then(|sum| layouts.by_checksum.get(&sum)),
            version.and_then(|version| layouts.by_version.get(&version)),
        ];
        let mut stored: Vec<(&i32, &usize)> = layouts.by_version.iter().collect();
        stored.sort_by(|a, b| b.0.cmp(a.0));
        let mut order: Vec<usize> = Vec::new();
        for &i in asked_for
            .into_iter()
            .flatten()
            .chain(stored.into_iter().map(|(_, i)| i))
        {
            if !order.contains(&i) {
                order.push(i);
            }
        }
        order.into_iter().map(|i| &self.list[i]).collect()
    }

    /// Resolve dotted member `path` starting from `info`, traversing base classes and (when `embedded` is true) embedded structs.
    fn find_member<'a>(
        &'a self,
        info: &'a Info,
        path: &[&str],
        embedded: bool,
        search: &mut Search<'a>,
    ) -> Option<&'a StreamerElement> {
        const MAX_STEPS: usize = 1024;
        const MAX_DEPTH: usize = 64;
        let key = (info.class.as_str(), info.version);
        if search.steps >= MAX_STEPS
            || search.visited.len() >= MAX_DEPTH
            || search.visited.contains(&key)
        {
            return None;
        }
        search.steps += 1;
        search.visited.push(key);
        let found = self.find_member_in(info, path, embedded, search);
        search.visited.pop();
        found
    }

    fn find_member_in<'a>(
        &'a self,
        info: &'a Info,
        path: &[&str],
        embedded: bool,
        search: &mut Search<'a>,
    ) -> Option<&'a StreamerElement> {
        let (&head, rest) = path.split_first()?;
        let is_base = |el: &&Element| el.e.kind == ElementKind::Base;
        let mut members = info
            .elements
            .iter()
            .filter(|el| !is_base(el) && el.name == head);
        // 1. Direct non-base members.
        if rest.is_empty() {
            if let Some(el) = members.next() {
                return Some(&el.e);
            }
        }
        for el in members {
            let class = match el.e.kind {
                ElementKind::Object
                | ElementKind::ObjectAny
                | ElementKind::ObjectPointer
                | ElementKind::ObjectAnyPointer => Some(el.class.to_string()),
                ElementKind::Stl => el.ty.as_ref().and_then(Type::item_class),
                _ => None,
            };
            let Some(class) = class else { continue };
            for info in self.candidate_infos(&class, None, None) {
                if let Some(found) = self.find_member(info, rest, false, search) {
                    return Some(found);
                }
            }
        }
        // 2. Base classes.
        for el in info.elements.iter().filter(is_base) {
            let version = el.e.base_version.filter(|&v| v > 0);
            for info in self.candidate_infos(&el.class, version, None) {
                if let Some(found) = self.find_member(info, path, embedded, search) {
                    return Some(found);
                }
                // Also allow an explicit base-class prefix segment (e.g. `Base.fX`).
                if !rest.is_empty() && (el.name == head || el.class == head) {
                    if let Some(found) = self.find_member(info, rest, false, search) {
                        return Some(found);
                    }
                }
            }
        }
        // 3. Optional fallback for a bare leaf name inside an embedded struct.
        if embedded {
            for el in &info.elements {
                if matches!(el.e.kind, ElementKind::Object | ElementKind::ObjectAny) {
                    for info in self.candidate_infos(&el.class, None, None) {
                        if let Some(found) = self.find_member(info, path, true, search) {
                            return Some(found);
                        }
                    }
                }
            }
        }
        None
    }

    fn at_version(&self, class: &str, version: i32) -> Option<&Info> {
        let i = *self.classes.get(class)?.by_version.get(&version)?;
        Some(&self.list[i])
    }

    fn at_checksum(&self, class: &str, checksum: u32) -> Option<&Info> {
        let i = *self.classes.get(class)?.by_checksum.get(&checksum)?;
        Some(&self.list[i])
    }

    /// Look up `class`'s `StreamerInfo` by `checksum` if given, otherwise by `version`.
    fn find(&self, class: &str, version: i32, checksum: Option<u32>) -> Option<&Info> {
        match checksum {
            Some(checksum) => self.at_checksum(class, checksum),
            None => self.at_version(class, version),
        }
    }
}

/// Cycle-detection path and step counter for [`StreamerTable::find_member`].
#[derive(Default)]
struct Search<'a> {
    visited: Vec<(&'a str, i32)>,
    steps: usize,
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

/// Basic ROOT type codes paired with their C++ aliases (canonical ROOT name listed first).
const BASIC_NAMES: &[(i32, &[&str])] = &[
    (types::BOOL, &["bool", "Bool_t"]),
    (types::CHAR, &["char", "Char_t"]),
    (types::UCHAR, &["unsigned char", "UChar_t"]),
    (types::SHORT, &["short", "Short_t"]),
    (types::USHORT, &["unsigned short", "UShort_t"]),
    (types::INT, &["int", "Int_t"]),
    (types::UINT, &["unsigned int", "unsigned", "UInt_t"]),
    (types::LONG, &["long", "Long_t"]),
    (types::ULONG, &["unsigned long", "ULong_t"]),
    (types::LONG64, &["Long64_t", "long long"]),
    (types::ULONG64, &["ULong64_t", "unsigned long long"]),
    (types::FLOAT, &["float", "Float_t"]),
    (types::DOUBLE, &["double", "Double_t"]),
    (types::DOUBLE32, &["Double32_t"]),
    (types::FLOAT16, &["Float16_t"]),
];

/// The basic type code (`streamer_info::types`) of a C++ type name.
fn basic_code(name: &str) -> Option<i32> {
    let mut names = BASIC_NAMES.iter();
    Some(names.find(|(_, names)| names.contains(&name))?.0)
}

/// Supported STL container categories.
const CONTAINERS: &[(i32, &str)] = &[
    (stl::VECTOR, "vector"),
    (stl::LIST, "list"),
    (stl::DEQUE, "deque"),
    (stl::MAP, "map"),
    (stl::MULTIMAP, "multimap"),
    (stl::SET, "set"),
    (stl::MULTISET, "multiset"),
    (stl::UNORDERED_SET, "unordered_set"),
    (stl::UNORDERED_MULTISET, "unordered_multiset"),
    (stl::UNORDERED_MAP, "unordered_map"),
    (stl::UNORDERED_MULTIMAP, "unordered_multimap"),
];

/// Map an STL template name to its [`Container`] category, if supported.
fn stl_kind(name: &str) -> Option<i32> {
    let outer = &name[..name.find('<')?];
    Some(CONTAINERS.iter().find(|(_, name)| *name == outer)?.0)
}

fn is_map(kind: i32) -> bool {
    matches!(
        kind,
        stl::MAP | stl::MULTIMAP | stl::UNORDERED_MAP | stl::UNORDERED_MULTIMAP
    )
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

impl std::fmt::Display for Type {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Type::Basic(code) => {
                let mut names = BASIC_NAMES.iter().filter(|(c, _)| c == code);
                f.write_str(names.next().map_or("", |(_, names)| names[0]))
            }
            Type::StdString => f.write_str("string"),
            Type::TString => f.write_str("TString"),
            Type::Pointer(class) => write!(f, "{class}*"),
            Type::Class(class) => f.write_str(class),
            Type::Stl { kind, args } => {
                let mut names = CONTAINERS.iter().filter(|(k, _)| k == kind);
                write!(
                    f,
                    "{}<{}",
                    names.next().map_or("", |(_, name)| name),
                    args[0]
                )?;
                if let Some(second) = args.get(1) {
                    write!(f, ",{second}")?;
                }
                f.write_str(">")
            }
        }
    }
}

impl Type {
    /// Normalized value class name of this container (see [`value_class`]).
    fn item_class(&self) -> Option<String> {
        match self {
            Type::Stl { kind, args } => Some(normalise(&value_class(*kind, args)?)),
            _ => None,
        }
    }
}

/// Value class name of a container (element class for sequences, `pair<K,V>` for maps).
fn value_class(kind: i32, args: &[Type]) -> Option<String> {
    match args {
        [key, value] if is_map(kind) => Some(format!("pair<{key},{value}>")),
        [Type::Class(class)] => Some(class.clone()),
        _ => None,
    }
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
    infos: &'i StreamerTable,
    /// Objects read through object pointers, by index (`Value::Pointer`); `None` while one is being read.
    objects: Vec<Option<Object>>,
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

/// Function pointer signature for hand-written class `Streamer` readers (including version header).
pub(crate) type Streamer = fn(&mut Reader, &mut Cursor, &str) -> Result<Object>;

/// In-progress object being deserialized from its `StreamerInfo`, tracking integer counter members
/// in itself and its bases for counted-array sizing.
struct Partial {
    object: Object,
    counters: Vec<(Name, i64)>,
}

impl Partial {
    fn new(info: &Info) -> Partial {
        Partial {
            object: Object::new(info.class.clone(), info.version),
            counters: Vec::new(),
        }
    }

    fn base(&mut self, base: Object) {
        self.count(&base);
        self.object.bases.push(base);
    }

    /// Merge counter members read from a base class into this builder.
    fn count(&mut self, base: &Object) {
        for b in &base.bases {
            self.count(b);
        }
        for (name, value) in &base.members {
            if let Some(n) = counter_value(value) {
                self.counters.push((name.clone(), n));
            }
        }
    }

    fn member(&mut self, el: &Element, value: Value) {
        // `UInt_t` bitfields (`kBits`) are the only integer type ROOT never uses as an array counter.
        if el.e.type_code != types::BITS {
            if let Some(n) = counter_value(&value) {
                self.counters.push((el.name.clone(), n));
            }
        }
        self.object.members.push((el.name.clone(), value));
    }

    /// Look up the element count for counted array `el` from previously read integer counters.
    fn counter(&self, c: &Cursor, el: &Element) -> Result<usize> {
        let what = &el.what;
        let name = el.e.counter.as_ref().map_or("", |k| k.name.as_str());
        let read = self.counters.iter().rev().find(|(k, _)| k == name);
        let (_, n) =
            read.ok_or_else(|| c.error(format!("{what}: no counter {name} read before it")))?;
        usize::try_from(*n).map_err(|_| c.error(format!("{what}: count {n}")))
    }
}

/// The memory the reader's objects and values may take per byte of the buffer it reads, on top of `BUDGET_FLOOR`.
/// Every object, member and array value it makes is charged at its size in memory (`Object`, a member's name and
/// value, `Value`), whatever the streamer infos say; strings are not charged, being no longer than the bytes they
/// are read from. The 612 fit results, sets and workspaces of the real files this was checked on (written by ROOT
/// 5.22 to 6.38) took at most 24 bytes per byte (21 for the buffers above a kilobyte), so 64 leaves room; a vector's
/// spare capacity can at most double what is charged.
const BUDGET_PER_BYTE: usize = 64;
const BUDGET_FLOOR: usize = 1 << 20;

/// Compute the allocation budget (in bytes) permitted for a buffer of length `len`.
pub(crate) fn memory_budget(len: usize) -> usize {
    len.saturating_mul(BUDGET_PER_BYTE)
        .saturating_add(BUDGET_FLOOR)
}

/// The longest class name a class tag may give (a name is hashed and compared per object that refers to it).
const LONGEST_CLASS_NAME: usize = LONGEST_TYPE_NAME;

const OBJECT: usize = std::mem::size_of::<Object>();
const MEMBER: usize = std::mem::size_of::<(Name, Value)>();
const VALUE: usize = std::mem::size_of::<Value>();

/// Reject a declared count of `n` items (each at least `size` bytes on disk) when fewer bytes remain in `c`.
pub(crate) fn fits(c: &Cursor, n: usize, size: usize, what: impl std::fmt::Display) -> Result<()> {
    let left = c.remaining();
    if n > left / size {
        return Err(c.error(format!("{what}, {left} bytes remain")));
    }
    Ok(())
}

/// Reject a `class` version older than the earliest version whose wire layout matches its `StreamerInfo`.
fn check_layout(class: &str, version: i32) -> Result<()> {
    match CLASS_BUFFER_FROM.iter().find(|(name, _)| *name == class) {
        Some((_, from)) if version < *from => Err(Error::Unsupported(format!(
            "{class} version {version} (its layout before version {from} is not read)"
        ))),
        _ => Ok(()),
    }
}

fn no_info(class: &str, version: i32) -> Error {
    Error::Unsupported(format!(
        "{class} version {version}: no streamer info in the file"
    ))
}

fn unknown_base(info: &Info, el: &Element) -> Error {
    Error::Unsupported(format!(
        "{}: base class {} of type {}",
        info.class, el.name, el.e.type_code
    ))
}

impl<'i> Reader<'i> {
    /// A reader of a buffer of `len` bytes.
    fn new(infos: &'i StreamerTable, len: usize) -> Reader<'i> {
        Reader {
            infos,
            objects: Vec::new(),
            tags: HashMap::new(),
            classes: HashMap::new(),
            depth: 0,
            stack_depth: 0,
            stack_limit: INITIAL_STACK_HOP,
            value_depth: 0,
            budget: memory_budget(len),
        }
    }

    /// Charges `bytes` of memory to the buffer's budget: an error once it is spent.
    pub(crate) fn charge(&mut self, c: &Cursor, bytes: usize) -> Result<()> {
        self.budget = self.budget.checked_sub(bytes).ok_or_else(|| {
            c.error(format!(
                "the objects read would take more than {BUDGET_PER_BYTE} bytes of memory per byte of the buffer"
            ))
        })?;
        Ok(())
    }

    /// `n` things of `size` bytes each.
    fn charge_n(&mut self, c: &Cursor, n: usize, size: usize) -> Result<()> {
        self.charge(c, n.saturating_mul(size))
    }

    /// Reserve an object-table slot for buffer offset `position` so back-references resolve to it; returns the slot index.
    fn register(&mut self, position: u64) -> usize {
        let index = self.objects.len();
        self.objects.push(None);
        self.tags.insert(position, index);
        index
    }

    /// An unsplit `TBranchElement` (`fType == 0`, `fID == -1`) object whose members are streamed directly
    /// without an outer version header; the branch provides `version` and `checksum`.
    fn unsplit(
        &mut self,
        c: &mut Cursor,
        class: &str,
        version: i32,
        checksum: u32,
        end: usize,
    ) -> Result<Object> {
        if version > 0 {
            check_layout(class, version)?;
        }
        let infos = self.infos;
        let info = if checksum == 0 {
            infos
                .at_version(class, version)
                .ok_or_else(|| no_info(class, version))?
        } else {
            let of_version = || infos.at_version(class, version).filter(|_| version > 0);
            infos
                .at_checksum(class, checksum)
                .or_else(of_version)
                .ok_or_else(|| {
                    Error::Unsupported(format!(
                        "{class} version {version} (checksum {checksum:#x}): no streamer info in the file"
                    ))
                })?
        };
        self.charge(c, 2 * OBJECT + 4 * MEMBER)?;
        let object = self.elements(c, info)?;
        exact(c, end, class, info.version.max(0) as u16)?;
        Ok(object)
    }

    /// Whether the file has a streamer info of `class`.
    pub fn has_info(&self, class: &str) -> bool {
        self.infos.classes.contains_key(class)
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
        let outer_value_depth = self.value_depth;
        self.value_depth = if by_value { outer_value_depth + 1 } else { 0 };
        self.depth += 1;
        let result = if self.depth > DEEPEST {
            Err(c.error(format!("objects nested more than {DEEPEST} deep")))
        } else if self.value_depth > MAX_VALUE_DEPTH {
            Err(c.error(format!(
                "by-value objects nested more than {MAX_VALUE_DEPTH} deep"
            )))
        } else if self.stack_depth >= self.stack_limit {
            self.hop_stack(c, f)
        } else {
            self.stack_depth += 1;
            let out = f(self, c);
            self.stack_depth -= 1;
            out
        };
        self.depth -= 1;
        self.value_depth = outer_value_depth;
        result
    }

    #[cold]
    #[inline(never)]
    fn hop_stack<T: Send>(
        &mut self,
        c: &mut Cursor<'_>,
        f: impl FnOnce(&mut Self, &mut Cursor<'_>) -> Result<T> + Send,
    ) -> Result<T> {
        let outer = (self.stack_depth, self.stack_limit);
        (self.stack_depth, self.stack_limit) = (1, SUBSEQUENT_STACK_HOP);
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
        (self.stack_depth, self.stack_limit) = outer;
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
        let index = self.register(beginning.saturating_add(MAP_OFFSET));
        let object = self.object(c, &class, false)?;
        if c.pos() != end {
            return Err(c.error(format!(
                "{class} object ends {} bytes from its byte count",
                c.pos() as i64 - end as i64
            )));
        }
        self.objects[index] = Some(object);
        Ok(Value::Pointer(index))
    }

    /// Read an embedded object of `class` in place via its `Streamer` (including version header).
    pub fn class(&mut self, c: &mut Cursor, class: &str) -> Result<Object> {
        self.object(c, class, true)
    }

    /// Read an embedded object of `class` and wrap it in [`Value::Object`].
    pub fn class_value(&mut self, c: &mut Cursor, class: &str) -> Result<Value> {
        Ok(Value::Object(Box::new(self.class(c, class)?)))
    }

    pub fn object(&mut self, c: &mut Cursor, class: &str, by_value: bool) -> Result<Object> {
        // The object, boxed or kept, and the few members a hand-written `Streamer` gives it.
        self.charge(c, 2 * OBJECT + 4 * MEMBER)?;
        self.descend(c, by_value, |r, c| match handwritten(class) {
            Some(read) => read(r, c, class),
            None => crate::custom::read(r, c, class),
        })
    }

    /// `ReadClassBuffer`: the version header, then the members the streamer info of that version lists.
    pub fn class_buffer(&mut self, c: &mut Cursor, class: &str) -> Result<Object> {
        let (version, checksum, end) = self.version(c, class)?;
        self.members(c, class, version, checksum, end)
    }

    /// Read a ROOT version header with its byte count and optional checksum.
    pub fn version(&mut self, c: &mut Cursor, class: &str) -> Result<(i32, Option<u32>, usize)> {
        let (version, end) = counted_version(c, class)?;
        let version = version as i16 as i32;
        Ok((version, self.checksum(c, class, version)?, end))
    }

    /// Read the 4-byte checksum emitted after version `0` for classes without `ClassDef`
    /// (matching `TBufferFile::ReadVersion`, which checks whether any `StreamerInfo` has version != 0).
    fn checksum(&self, c: &mut Cursor, class: &str, version: i32) -> Result<Option<u32>> {
        if version > 0 {
            return Ok(None);
        }
        let layouts = self.infos.classes.get(class);
        let has_checksum = layouts.is_none_or(|l| l.versioned);
        has_checksum.then(|| c.u32()).transpose()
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
        check_layout(class, version)?;
        let info = self.infos.find(class, version, checksum);
        let info = info.ok_or_else(|| match checksum {
            Some(sum) => Error::Unsupported(format!(
                "{class}: no streamer info with checksum {sum:#x} in the file"
            )),
            None => no_info(class, version),
        })?;
        let object = self.elements(c, info)?;
        exact(c, end, class, version.max(0) as u16)?;
        Ok(object)
    }

    /// Read all base classes and member elements described by `info`.
    fn elements(&mut self, c: &mut Cursor, info: &Info) -> Result<Object> {
        let mut read = Partial::new(info);
        for el in &info.elements {
            if el.e.kind == ElementKind::Base {
                read.base(self.base(c, info, el)?);
            } else {
                self.charge(c, MEMBER)?;
                let value = self.member(c, el, el.e.type_code, &read)?;
                read.member(el, value);
            }
        }
        Ok(read.object)
    }

    fn base(&mut self, c: &mut Cursor, info: &Info, el: &Element) -> Result<Object> {
        match el.e.type_code {
            types::TOBJECT => self.tobject(c),
            types::TNAMED => self.tnamed(c),
            types::BASE => self.class(c, &el.class),
            _ => Err(unknown_base(info, el)),
        }
    }

    /// Read one member element of `of` with type code `t` (the element's own or the element type of an array),
    /// matching `TStreamerInfo::ReadBuffer`.
    fn member(&mut self, c: &mut Cursor, el: &Element, t: i32, of: &Partial) -> Result<Value> {
        use types::*;
        let e = &el.e;
        match t {
            CHAR..=FLOAT16 => self.basic(c, t, &el.name, &e.title),
            _ if is_fixed_array(t) => {
                self.basics(c, t - OFFSET_L, el.array_length()?, &el.name, &e.title)
            }
            _ if OFFSET_P < t && t < OFFSET_P + 20 => {
                let n = of.counter(c, el)?;
                if c.u8()? == 0 {
                    return Ok(Value::Null);
                }
                self.basics(c, t - OFFSET_P, n, &el.name, &e.title)
            }
            OBJECT | ANY | OBJECT_P_NOT_NULL | ANY_P_NOT_NULL => self.class_value(c, &el.class),
            OBJECT_POINTER | ANY_POINTER => self.pointer(c),
            TSTRING => Ok(Value::Str(c.string()?)),
            TOBJECT => Ok(Value::Object(Box::new(self.tobject(c)?))),
            TNAMED => Ok(Value::Object(Box::new(self.tnamed(c)?))),
            _ if t == e.type_code
                && ((OFFSET_L + OBJECT..=OFFSET_L + TNAMED).contains(&t)
                    || t == OFFSET_L + ANY_P_NOT_NULL
                    || t == OFFSET_L + ANY_POINTER) =>
            {
                let n = el.array_length()?;
                let mut out = Vec::new();
                for _ in 0..n {
                    // Each element takes at least a byte.
                    if c.at_end() {
                        return Err(c.error(format!("{}: {n} elements past the buffer", el.what)));
                    }
                    self.charge(c, VALUE)?;
                    out.push(self.member(c, el, t - OFFSET_L, of)?);
                }
                Ok(Value::Array(out))
            }
            STL | STL_POINTER if t == e.type_code => self.stl_member(c, el),
            STREAM_LOOP if t == e.type_code => self.stream_loop(c, el, of),
            _ => Err(Error::Unsupported(format!(
                "{} of type {t} ({})",
                el.what, e.type_name
            ))),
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
            DOUBLE32 | FLOAT16 => Value::Float(packed(c, float_pack(code, title)?, code)?),
            CHAR_STAR => {
                let n = usize::try_from(c.i32()?).unwrap_or(0);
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
        let pack = float_pack(code, title)?;
        let width = match code {
            CHAR | UCHAR | BOOL => 1,
            SHORT | USHORT => 2,
            INT | COUNTER | UINT | BITS => 4,
            FLOAT | DOUBLE32 | FLOAT16 => pack.wire_size(),
            LONG | LONG64 | ULONG | ULONG64 | DOUBLE => 8,
            _ => return Err(Error::Unsupported(format!("{name}: array of type {code}"))),
        };
        fits(
            c,
            n,
            width,
            format_args!("{name}: {n} values of {width} bytes"),
        )?;
        if !matches!(code, DOUBLE | FLOAT | DOUBLE32 | FLOAT16) {
            self.charge_n(c, n, VALUE)?;
            let values = (0..n).map(|_| self.basic(c, code, name, title));
            return values.collect::<Result<_>>().map(Value::Array);
        }
        self.charge_n(c, n, 8)?;
        let values = match code {
            DOUBLE => values(c, n, width, name, |c| c.f64()),
            FLOAT => values(c, n, width, name, |c| Ok(c.f32()? as f64)),
            _ => values(c, n, width, name, |c| packed(c, pack, code)),
        };
        values.map(Value::Doubles)
    }

    /// A container member (`kSTL`, `kSTLp`): a `std::string`, or a container's version header (with the member-wise
    /// bit when ROOT streamed it member-wise), its size and elements.
    fn stl_member(&mut self, c: &mut Cursor, el: &Element) -> Result<Value> {
        let what = &el.what;
        match &el.ty {
            // Re-parse the type name to produce the specific unsupported-type error.
            None => Err(parse_type(el.e.type_name.trim_end_matches('*'))
                .err()
                .unwrap_or_else(|| container_type(what, el))),
            Some(_) if el.is_string() => {
                let (_, end) = counted_version(c, &el.name)?;
                let s = c.string()?;
                exact(c, end, what, 0)?;
                Ok(Value::Str(s))
            }
            Some(Type::Stl { kind, args }) => self.container(c, *kind, args, what),
            Some(_) => Err(container_type(what, el)),
        }
    }

    /// A container with its version header: member-wise (the value class's version, then each member of every
    /// element in turn) or object-wise (each element in turn).
    fn container(&mut self, c: &mut Cursor, kind: i32, args: &[Type], what: &str) -> Result<Value> {
        self.descend(c, true, |r, c| {
            let (version, end) = counted_version(c, what)?;
            let value = if version & STREAMED_MEMBER_WISE != 0 {
                r.member_wise(c, kind, args, what, end)?
            } else {
                r.elements_of(c, kind, args, what)?
            };
            exact(c, end, what, version & !STREAMED_MEMBER_WISE)?;
            Ok(value)
        })
    }

    /// Read elements of a member-wise streamed container up to byte offset `end`.
    fn member_wise(
        &mut self,
        c: &mut Cursor,
        kind: i32,
        args: &[Type],
        what: &str,
        end: usize,
    ) -> Result<Value> {
        let class = value_class(kind, args).ok_or_else(|| {
            Error::Unsupported(format!("{what}: member-wise container of {args:?}"))
        })?;
        let class = normalise(&class);
        // Match `TBufferFile::ReadVersionForMemberWise`: optional `kByteCountVMask` byte count, then signed
        // 16-bit version. Reject negative versions rather than misinterpreting them as checksum-flagged.
        const BYTE_COUNT_VMASK: u16 = 0x4000;
        let mut version = c.u16()?;
        if version & 0xC000 == BYTE_COUNT_VMASK {
            let count = ((version & !BYTE_COUNT_VMASK) as u32) << 16 | c.u16()? as u32;
            if c.pos() + count as usize > end {
                return Err(c.error(format!(
                    "{what}: member-wise value-class byte count {count} runs past container"
                )));
            }
            version = c.u16()?;
        }
        let version = version as i16 as i32;
        if version < 0 {
            return Err(c.error(format!(
                "{what}: negative member-wise value-class version {version}"
            )));
        }
        let checksum = self.checksum(c, &class, version)?;
        let n = count(c, what)?;
        if n == 0 {
            // ROOT omits the value class's StreamerInfo for empty containers.
            return Ok(Value::Array(Vec::new()));
        }
        let made;
        let info = match self.infos.find(&class, version, checksum) {
            Some(info) => info,
            None => {
                made = pair_info(args).ok_or_else(|| {
                    let which = match checksum {
                        Some(sum) => format!("with checksum {sum:#x}"),
                        None => format!("version {version}"),
                    };
                    Error::Unsupported(format!("{what}: no streamer info of {class} {which}"))
                })?;
                &made
            }
        };
        let plan = self.member_wise_plan(c, info, what, 0, &mut HashMap::new())?;
        if !plan.reads_bytes {
            // Refuse zero-byte element layouts that would instantiate `n` objects without reading any input bytes.
            return Err(Error::Unsupported(format!(
                "{what}: member-wise container of {class}, which has no members"
            )));
        }
        fits(c, n, 1, format_args!("{what}: {n} elements"))?;
        self.charge_n(c, n, plan.memory.saturating_add(VALUE))?;
        let mut items: Vec<Partial> = (0..n).map(|_| Partial::new(info)).collect();
        self.descend(c, true, |r, c| {
            r.member_wise_elements(c, info, &mut items, what)
        })?;
        let objects = items.into_iter().map(|item| Box::new(item.object));
        Ok(Value::Array(objects.map(Value::Object).collect()))
    }

    /// Resolve the `StreamerInfo` for base class `el` when flattening a member-wise container element.
    fn base_info(&self, el: &Element) -> Result<&'i Info> {
        let class = el.class.as_str();
        let version = el.e.base_version.unwrap_or(0);
        if version > 0 {
            check_layout(class, version)?;
        }
        if let Some(info) = self.infos.at_version(class, version) {
            return Ok(info);
        }
        // Without a version, the only layout the file has.
        match self.infos.classes.get(class) {
            Some(layouts) if version <= 0 && layouts.by_version.len() == 1 => {
                let mut stored = layouts.by_version.values();
                stored.next().map(|&i| &self.infos.list[i])
            }
            _ => None,
        }
        .ok_or_else(|| no_info(class, version))
    }

    /// Validate a member-wise container element's class hierarchy (detecting cycles and excessive base depth)
    /// and precompute its per-element memory cost before allocating elements. `plans` memoizes visited
    /// `(class, version)` keys (`None` while actively on the recursion stack).
    fn member_wise_plan<'a>(
        &'a self,
        c: &Cursor,
        info: &'a Info,
        what: &str,
        depth: usize,
        plans: &mut HashMap<(&'a str, i32), Option<ItemPlan>>,
    ) -> Result<ItemPlan> {
        const MAX_BASE_DEPTH: usize = 128;
        let key = (info.class.as_str(), info.version);
        let known = plans.get(&key).copied();
        if known == Some(None) {
            return Err(c.error(format!(
                "{what}: cyclic base class hierarchy involving {}",
                info.class
            )));
        }
        let known = known.flatten();
        if depth + known.map_or(1, |plan| plan.levels) > MAX_BASE_DEPTH {
            return Err(c.error(format!(
                "{what}: base classes nested more than {MAX_BASE_DEPTH} deep"
            )));
        }
        if let Some(plan) = known {
            return Ok(plan);
        }
        plans.insert(key, None);
        let mut plan = ItemPlan {
            levels: 1,
            memory: OBJECT,
            reads_bytes: false,
        };
        for el in &info.elements {
            let part = match (el.e.kind, el.e.type_code) {
                (ElementKind::Base, types::TOBJECT) => ItemPlan::read(1, 2),
                (ElementKind::Base, types::TNAMED) => ItemPlan::read(2, 4),
                (ElementKind::Base, types::BASE) if handwritten(&el.class).is_some() => {
                    ItemPlan::read(1, 4)
                }
                (ElementKind::Base, types::BASE) => {
                    self.member_wise_plan(c, self.base_info(el)?, what, depth + 1, plans)?
                }
                (ElementKind::Base, _) => return Err(unknown_base(info, el)),
                (_, t) => {
                    if is_fixed_array(t) {
                        el.array_length()?;
                    }
                    ItemPlan::read(0, 1)
                }
            };
            plan.levels = plan.levels.max(part.levels + 1);
            plan.memory = plan.memory.saturating_add(part.memory);
            plan.reads_bytes |= part.reads_bytes;
        }
        plans.insert(key, Some(plan));
        Ok(plan)
    }

    /// Read the elements of `info` into `items`, each for every item before the next, recursively flattening
    /// `TStreamerBase` classes in the order ROOT streams them.
    fn member_wise_elements(
        &mut self,
        c: &mut Cursor,
        info: &Info,
        items: &mut [Partial],
        what: &str,
    ) -> Result<()> {
        for el in &info.elements {
            let t = el.e.type_code;
            if el.e.kind == ElementKind::Base {
                if t != types::BASE || handwritten(&el.class).is_some() {
                    for item in &mut *items {
                        item.base(self.base(c, info, el)?);
                    }
                    continue;
                }
                let base_info = self.base_info(el)?;
                let mut bases: Vec<Partial> = items
                    .iter_mut()
                    .map(|item| Partial {
                        counters: std::mem::take(&mut item.counters),
                        ..Partial::new(base_info)
                    })
                    .collect();
                self.descend(c, true, |r, c| {
                    r.member_wise_elements(c, base_info, &mut bases, what)
                })?;
                for (item, base) in items.iter_mut().zip(bases) {
                    item.counters = base.counters;
                    item.object.bases.push(base.object);
                }
            } else if t == types::STL {
                // A container or string member of the value class: one version header around that member of
                // every element, each without a header of its own.
                let (version, end) = counted_version(c, &el.what)?;
                if version & STREAMED_MEMBER_WISE != 0 {
                    return Err(Error::Unsupported(format!(
                        "{what}: {} streamed member-wise inside a member-wise container",
                        el.what
                    )));
                }
                for item in &mut *items {
                    let value = match &el.ty {
                        _ if el.is_string() => Value::Str(c.string()?),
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
                    item.member(el, value);
                }
                exact(c, end, &el.what, version)?;
            } else {
                for item in &mut *items {
                    let value = self.member(c, el, t, item)?;
                    item.member(el, value);
                }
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
        let n = count(c, what)?;
        match args {
            [key, value] => {
                fits(c, n, 2, format_args!("{what}: {n} pairs"))?;
                self.charge_n(c, n, OBJECT + VALUE + 2 * MEMBER)?;
                let class = Name::from(value_class(kind, args).unwrap_or_default());
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    let pair = Object::new(class.clone(), 0)
                        .with("first", self.element(c, key, what)?)
                        .with("second", self.element(c, value, what)?);
                    out.push(Value::Object(Box::new(pair)));
                }
                Ok(Value::Array(out))
            }
            // Verified against ROOT 6.38.04: `TGenCollectionProxy` always passes `ele = nullptr` for
            // `Double32_t` / `Float16_t` elements directly inside STL containers (ignoring member title ranges).
            [Type::Basic(code)] => self.basics(c, *code, n, what, ""),
            _ => {
                fits(c, n, 1, format_args!("{what}: {n} elements"))?;
                self.charge_n(c, n, VALUE)?;
                let elements = (0..n).map(|_| self.element(c, &args[0], what));
                elements.collect::<Result<_>>().map(Value::Array)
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
            Type::Class(class) => self.class_value(c, class),
            Type::Stl { kind, args } => {
                self.descend(c, true, |r, c| r.elements_of(c, *kind, args, what))
            }
        }
    }

    /// `TClass* fArr; //[n]` or `TClass** fArr; //[n]` (`kStreamLoop`): a version header, then the counted objects,
    /// each by its class's `Streamer` (or as an object pointer).
    fn stream_loop(&mut self, c: &mut Cursor, el: &Element, of: &Partial) -> Result<Value> {
        let what = &el.what;
        let (version, end) = counted_version(c, what)?;
        let n = of.counter(c, el)?;
        fits(c, n, 1, format_args!("{what}: {n} objects"))?;
        self.charge_n(c, n, VALUE)?;
        let pointers = el.e.type_name.contains("**");
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(if pointers {
                self.pointer(c)?
            } else {
                self.class_value(c, &el.class)?
            });
        }
        exact(c, end, what, version)?;
        Ok(Value::Array(out))
    }

    /// Read a hand-written `class` record: validate its version against `versions`, invoke `read`, and verify the byte count.
    pub fn record(
        &mut self,
        c: &mut Cursor,
        class: &str,
        versions: RangeInclusive<u16>,
        read: impl FnOnce(&mut Self, &mut Cursor, Object) -> Result<Object>,
    ) -> Result<Object> {
        let (version, end) = counted_version(c, class)?;
        if !versions.contains(&version) {
            return Err(Error::Unsupported(format!("{class} version {version}")));
        }
        let object = read(self, c, Object::new(class, version as i32))?;
        exact(c, end, class, version)?;
        Ok(object)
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
        self.record(c, "TNamed", 1..=1, |r, c, object| {
            Ok(object
                .with_base(r.tobject(c)?)
                .with("fName", Value::Str(c.string()?))
                .with("fTitle", Value::Str(c.string()?)))
        })
    }

    /// `TObjString::Streamer`: a version header (version 1), its `TObject` and `fString`.
    fn tobjstring(&mut self, c: &mut Cursor) -> Result<Object> {
        self.record(c, "TObjString", 1..=1, |r, c, object| {
            Ok(object
                .with_base(r.tobject(c)?)
                .with("fString", Value::Str(c.string()?)))
        })
    }

    /// Read a `TCollection` header (`TObject` for v3+, `fName` for v2+, and element count `fSize`).
    fn collection(&mut self, c: &mut Cursor, mut object: Object) -> Result<(Object, usize)> {
        if object.version > 2 {
            object = object.with_base(self.tobject(c)?);
        }
        let name = if object.version > 1 {
            c.string()?
        } else {
            String::new()
        };
        let n = count(c, &object.class)?;
        Ok((object.with("fName", Value::Str(name)), n))
    }

    /// `TList::Streamer` (version 1 to 5; also `THashList`): the start of a collection, then each object pointer
    /// and, from version 4, its option string (a length byte and the characters; in version 5 a length above 254 is
    /// the byte 255 and a 4-byte length). Members `fName`, `objects`, `options`.
    fn tlist(&mut self, c: &mut Cursor, class: &str) -> Result<Object> {
        self.record(c, class, 1..=5, |r, c, object| {
            let (object, n) = r.collection(c, object)?;
            fits(c, n, 1, format_args!("{class} of {n} objects"))?;
            r.charge_n(c, n, 2 * VALUE)?;
            let mut objects = Vec::with_capacity(n);
            let mut options = Vec::new();
            for _ in 0..n {
                objects.push(r.pointer(c)?);
                if object.version > 3 {
                    let mut len = c.u8()? as usize;
                    if len == 255 && object.version > 4 {
                        len = c.u32()? as usize;
                    }
                    let option = String::from_utf8_lossy(c.bytes(len)?).into_owned();
                    options.push(Value::Str(option));
                }
            }
            Ok(object
                .with("objects", Value::Array(objects))
                .with("options", Value::Array(options)))
        })
    }

    /// `TObjArray::Streamer` (version 1 to 3): the start of a collection, `fLowerBound` and each object pointer.
    /// Members `fName`, `fLowerBound`, `objects`.
    fn tobjarray(&mut self, c: &mut Cursor) -> Result<Object> {
        self.record(c, "TObjArray", 1..=3, |r, c, object| {
            let (object, n) = r.collection(c, object)?;
            let lower_bound = c.i32()?;
            fits(c, n, 1, format_args!("TObjArray of {n} objects"))?;
            r.charge_n(c, n, VALUE)?;
            let objects = (0..n).map(|_| r.pointer(c)).collect::<Result<_>>()?;
            Ok(object
                .with("fLowerBound", Value::Int(lower_bound as i64))
                .with("objects", Value::Array(objects)))
        })
    }

    /// `TMap::Streamer` (version 1 to 3): the start of a collection, then `n` pairs of `(key, value)` object
    /// pointers. Members `fName`, `keys`, `values`.
    fn tmap(&mut self, c: &mut Cursor) -> Result<Object> {
        self.record(c, "TMap", 1..=3, |r, c, object| {
            let (object, n) = r.collection(c, object)?;
            fits(c, n, 8, format_args!("TMap of {n} entries"))?;
            r.charge_n(c, n, 2 * VALUE)?;
            let mut keys = Vec::with_capacity(n);
            let mut values = Vec::with_capacity(n);
            for _ in 0..n {
                keys.push(r.pointer(c)?);
                values.push(r.pointer(c)?);
            }
            Ok(object
                .with("keys", Value::Array(keys))
                .with("values", Value::Array(values)))
        })
    }

    /// `TPair`: `TObject`, `fKey` (object pointer), `fValue` (object pointer).
    fn tpair(&mut self, c: &mut Cursor) -> Result<Object> {
        Ok(Object::new("TPair", 0)
            .with_base(self.tobject(c)?)
            .with("fKey", self.pointer(c)?)
            .with("fValue", self.pointer(c)?))
    }

    /// `TExMap::Streamer` (version 3): `TObject`, `fSize`, `fTally`, then `fTally` entries of
    /// `(slot: i32, hash: u64, key: i64, value: i64)`. Members `fSize`, `fTally`, `keys`, `values`.
    fn texmap(&mut self, c: &mut Cursor) -> Result<Object> {
        self.record(c, "TExMap", 3..=3, |r, c, object| {
            let object = object
                .with_base(r.tobject(c)?)
                .with("fSize", Value::Int(c.i32()? as i64));
            let tally = count(c, "TExMap")?;
            fits(c, tally, 28, format_args!("TExMap of {tally} entries"))?;
            r.charge_n(c, tally, 2 * VALUE)?;
            let mut keys = Vec::with_capacity(tally);
            let mut values = Vec::with_capacity(tally);
            for _ in 0..tally {
                let _slot = c.i32()?;
                let _hash = c.u64()?;
                keys.push(Value::Int(c.i64()?));
                values.push(Value::Int(c.i64()?));
            }
            Ok(object
                .with("fTally", Value::Int(tally as i64))
                .with("keys", Value::Array(keys))
                .with("values", Value::Array(values)))
        })
    }

    /// `TRefArray::Streamer` (version 1): a version header, its `TObject`, `fName`, the size, `fLowerBound`, the
    /// process ID, then each referenced object's unique ID. Members `fName`, `fLowerBound`, `pid`, `uids`.
    pub fn trefarray(&mut self, c: &mut Cursor) -> Result<Object> {
        self.record(c, "TRefArray", 1..=1, |r, c, object| {
            let object = object
                .with_base(r.tobject(c)?)
                .with("fName", Value::Str(c.string()?));
            let n = count(c, "TRefArray")?;
            let object = object
                .with("fLowerBound", Value::Int(c.i32()? as i64))
                .with("pid", Value::UInt(c.u16()? as u64));
            fits(c, n, 4, format_args!("TRefArray of {n} objects"))?;
            r.charge_n(c, n, VALUE)?;
            let uids = (0..n).map(|_| Ok(Value::UInt(c.u32()? as u64)));
            let uids = uids.collect::<Result<_>>()?;
            Ok(object.with("uids", Value::Array(uids)))
        })
    }

    /// `TRef::Streamer`: its `TObject`, then the referenced object's process ID, or a UUID string when the `TObject`
    /// bits have `kHasUUID`. No version header of its own. Members `pid` or `uuid`.
    fn tref(&mut self, c: &mut Cursor) -> Result<Object> {
        // `TObject::kHasUUID = BIT(5)` (ROOT `TObject.h`).
        const HAS_UUID: u64 = 1 << 5;
        let base = self.tobject(c)?;
        let has_uuid = base.get_u64("fBits").is_some_and(|b| b & HAS_UUID != 0);
        let object = Object::new("TRef", 1).with_base(base);
        Ok(if has_uuid {
            object.with("uuid", Value::Str(c.string()?))
        } else {
            object.with("pid", Value::UInt(c.u16()? as u64))
        })
    }

    /// `TArrayC` ... `TArrayD` as their `Streamer` writes them: `fN`, then `fN` values, no version header. Member
    /// `fArray`.
    fn tarray(&mut self, c: &mut Cursor, class: &str) -> Result<Object> {
        let n = count(c, class)?;
        fits(c, n, 1, format_args!("{class} of {n} values"))?;
        self.charge_n(c, n, VALUE)?;
        let ints = |c: &mut Cursor, width, read: fn(&mut Cursor) -> Result<i64>| {
            values(c, n, width, class, |c| Ok(Value::Int(read(c)?))).map(Value::Array)
        };
        let array = match class {
            "TArrayD" => Value::Doubles(values(c, n, 8, class, |c| c.f64())?),
            "TArrayF" => Value::Doubles(values(c, n, 4, class, |c| Ok(c.f32()? as f64))?),
            "TArrayC" => ints(c, 1, |c| Ok(c.u8()? as i8 as i64))?,
            "TArrayS" => ints(c, 2, |c| Ok(c.i16()? as i64))?,
            "TArrayI" => ints(c, 4, |c| Ok(c.i32()? as i64))?,
            _ => ints(c, 8, |c| c.i64())?,
        };
        Ok(Object::new(class, 1)
            .with("fN", Value::Int(n as i64))
            .with("fArray", array))
    }

    /// `TMatrixTSym<double>::Streamer` / `TMatrixTSym<float>::Streamer`: a `TMatrixTBase<T>` record (its version
    /// header and members), then, after that record's byte count, the upper triangle row by row (`fNcols - i`
    /// values of row `i`). Member `fElements` holds the whole matrix, row by row, widened to `f64`.
    fn matrix_sym(&mut self, c: &mut Cursor, is_float: bool) -> Result<Object> {
        let (item, width) = if is_float {
            ("float", 4)
        } else {
            ("double", 8)
        };
        let class = format!("TMatrixTSym<{item}>");
        let base = self.class_buffer(c, &format!("TMatrixTBase<{item}>"))?;
        let int = |name| base.get_i64(name).and_then(|n| usize::try_from(n).ok());
        let (Some(rows), Some(cols)) = (int("fNrows"), int("fNcols")) else {
            return Err(c.error(format!("{class} without a size")));
        };
        let Some(n) = rows.checked_mul(cols) else {
            return Err(c.error(format!(
                "{class} of {rows} x {cols} overflows element count"
            )));
        };
        if rows != cols || int("fNelems") != Some(n) {
            return Err(c.error(format!(
                "{class} of {rows} x {cols} with {:?} elements",
                int("fNelems")
            )));
        }
        // Does not overflow: the square of `rows` does not.
        let triangle = rows * (rows + 1) / 2;
        fits(c, triangle, width, format_args!("{class} of {rows} rows"))?;
        self.charge_n(c, n, 8)?;
        let mut elements = vec![0.0; n];
        for i in 0..rows {
            for j in i..cols {
                let v = if is_float { c.f32()? as f64 } else { c.f64()? };
                elements[i * cols + j] = v;
                elements[j * cols + i] = v;
            }
        }
        Ok(Object::new(class, base.version)
            .with_base(base)
            .with("fElements", Value::Doubles(elements)))
    }
}

/// Look up the custom reader for a core ROOT class that always uses a hand-written `Streamer`.
fn handwritten(class: &str) -> Option<Streamer> {
    Some(match class {
        "TObject" => |r, c, _| r.tobject(c),
        "TNamed" => |r, c, _| r.tnamed(c),
        "TObjString" => |r, c, _| r.tobjstring(c),
        "TString" => |_, c, _| {
            let string = Value::Str(c.string()?);
            Ok(Object::new("TString", 0).with("fString", string))
        },
        "TList" | "THashList" => |r, c, class| r.tlist(c, class),
        "TObjArray" => |r, c, _| r.tobjarray(c),
        "TMap" => |r, c, _| r.tmap(c),
        "TPair" => |r, c, _| r.tpair(c),
        "TRefArray" => |r, c, _| r.trefarray(c),
        "TRef" => |r, c, _| r.tref(c),
        "TExMap" => |r, c, _| r.texmap(c),
        "TArrayC" | "TArrayS" | "TArrayI" | "TArrayL" | "TArrayL64" | "TArrayF" | "TArrayD" => {
            |r, c, class| r.tarray(c, class)
        }
        "TMatrixTSym<double>" | "TMatrixDSym" => |r, c, _| r.matrix_sym(c, false),
        "TMatrixTSym<float>" | "TMatrixFSym" => |r, c, _| r.matrix_sym(c, true),
        _ => return crate::custom::handwritten(class),
    })
}

/// Precomputed layout cost for one element of a member-wise container (including flattened bases).
#[derive(Clone, Copy, PartialEq)]
struct ItemPlan {
    /// Total base-class nesting depth, including this class.
    levels: usize,
    /// Estimated heap memory in bytes for objects and members of one element.
    memory: usize,
    /// Whether deserializing one element consumes at least one byte from the buffer.
    reads_bytes: bool,
}

impl ItemPlan {
    /// Create a leaf plan representing a part read directly into `objects` objects and `members` members.
    fn read(objects: usize, members: usize) -> ItemPlan {
        ItemPlan {
            levels: 0,
            memory: objects * OBJECT + members * MEMBER,
            reads_bytes: true,
        }
    }
}

fn container_type(what: &str, el: &Element) -> Error {
    Error::Unsupported(format!("{what}: container of type {}", el.e.type_name))
}

/// Determine on-disk floating-point encoding for non-`double` type `code` (`title` may encode `[min, max, nbits]`).
fn float_pack(code: i32, title: &str) -> Result<FloatPack> {
    match code {
        types::DOUBLE32 | types::FLOAT16 => FloatPack::from_title(title, code == types::FLOAT16),
        _ => Ok(FloatPack::PlainF32),
    }
}

/// Decode one floating-point value of type `code` using `pack` (`Float16_t` decodes to `f32`, `Double32_t` to `f64`).
fn packed(c: &mut Cursor, pack: FloatPack, code: i32) -> Result<f64> {
    let value = pack.decode_f64(c.bytes(pack.wire_size())?)?;
    Ok(if code == types::FLOAT16 {
        value as f32 as f64
    } else {
        value
    })
}

/// The layout of a map's `pair<K,V>` of basic types or strings, which ROOT builds from the type name alone when the
/// file has no streamer info of it (it writes none for some pairs): `first`, then `second`.
fn pair_info(args: &[Type]) -> Option<Info> {
    let args = match args {
        [Type::Class(class)] => {
            let (outer, args) = template_args(class)?;
            if outer != "pair" {
                return None;
            }
            let args = args.into_iter().map(parse_normalised);
            args.collect::<Result<Vec<_>>>().ok()?
        }
        _ => args.to_vec(),
    };
    let [first, second] = args.as_slice() else {
        return None;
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
    Some(Info::new(StreamerInfo {
        class: value_class(stl::MAP, &args)?,
        version: 1,
        checksum: 0,
        elements: vec![element("first", first)?, element("second", second)?],
    }))
}

/// Return whether type code `t` represents a fixed-length array of a basic type (`kOffsetL + basic_code`).
fn is_fixed_array(t: i32) -> bool {
    types::OFFSET_L < t && t < types::OFFSET_P
}

/// Extract a non-negative array element count from an integer member [`Value`].
fn counter_value(value: &Value) -> Option<i64> {
    match value {
        Value::Int(n) => Some(*n),
        Value::UInt(n) => i64::try_from(*n).ok(),
        _ => None,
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
        let label = table
            .member_element("Outer", None, None, "evt.fInner.fLabel")
            .unwrap();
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
