//! The file's description of the classes it stores: the `TStreamerInfo` list ROOT writes at `fSeekInfo`, one entry
//! per class and version, each with the members ROOT streams in order (`RootFile::streamer_infos`).
//!
//! The list is a `TList` (version 4 or 5) of `TStreamerInfo` records (version 2 to 10: its `TNamed`, `fCheckSum`,
//! `fClassVersion` and an object pointer to the `TObjArray` of its elements), followed by ROOT's list of schema
//! rules, which is not read. Each element is a `TStreamerElement` subclass (`TStreamerBase`, `TStreamerBasicType`,
//! `TStreamerSTL`, ...) whose record is that class's version and byte count around a `TStreamerElement` record
//! (version 2 to 4) and the subclass's own members. What ROOT changes on reading is changed the same way, so the
//! table equals `TFile::GetStreamerInfoList()`: a `TStreamerSTL` stored with type 500 (`kStreamer`) is a container
//! (300, `kSTL`; 71, `kSTLp`, when its type name ends in `*`; plus 20 for a fixed array of them), a `TStreamerSTL`
//! of a `set` or `multimap` gets the container kind its type name says, a `bool` stored as type 11 is type 18, and
//! `long long` in a class name is `Long64_t`. `size` is `fSize` as written, except that of a basic type, which
//! ROOT sets on reading to the type's size in memory times the array length (ROOT later replaces every other
//! element's size by the size of the member in memory, which is not in the file).

use crate::cursor::Cursor;
use crate::error::{Error, Result};
use crate::file::{object_from_raw, parse_key, RootFile};
use crate::source::ByteSource;
use crate::streamed::{count, counted_version, exact, finish, pointer, tobject, Pointer};

/// `TStreamerElement::fType` codes (`TVirtualStreamerInfo::EReadWrite`).
pub mod types {
    pub const BASE: i32 = 0;
    pub const CHAR: i32 = 1;
    pub const SHORT: i32 = 2;
    pub const INT: i32 = 3;
    pub const LONG: i32 = 4;
    pub const FLOAT: i32 = 5;
    pub const COUNTER: i32 = 6;
    pub const CHAR_STAR: i32 = 7;
    pub const DOUBLE: i32 = 8;
    pub const DOUBLE32: i32 = 9;
    pub const LEGACY_CHAR: i32 = 10;
    pub const UCHAR: i32 = 11;
    pub const USHORT: i32 = 12;
    pub const UINT: i32 = 13;
    pub const ULONG: i32 = 14;
    pub const BITS: i32 = 15;
    pub const LONG64: i32 = 16;
    pub const ULONG64: i32 = 17;
    pub const BOOL: i32 = 18;
    pub const FLOAT16: i32 = 19;
    /// Added to a type for a fixed-size array of it.
    pub const OFFSET_L: i32 = 20;
    /// Added to a basic type for an array counted by an earlier member (`[fN]`).
    pub const OFFSET_P: i32 = 40;
    /// An object of a class deriving from `TObject`, embedded.
    pub const OBJECT: i32 = 61;
    /// An object of any other class, embedded.
    pub const ANY: i32 = 62;
    /// A pointer to a `TObject`-derived object that is never null (`//->`): the object is streamed in place.
    pub const OBJECT_P_NOT_NULL: i32 = 63;
    /// A pointer to a `TObject`-derived object: an object pointer with class tags and references.
    pub const OBJECT_POINTER: i32 = 64;
    pub const TSTRING: i32 = 65;
    pub const TOBJECT: i32 = 66;
    pub const TNAMED: i32 = 67;
    /// A pointer to an object of any class that is never null (`//->`).
    pub const ANY_P_NOT_NULL: i32 = 68;
    /// A pointer to an object of any class.
    pub const ANY_POINTER: i32 = 69;
    pub const ANY_POINTER_NO_VTABLE: i32 = 70;
    /// A pointer to an STL container.
    pub const STL_POINTER: i32 = 71;
    pub const STL: i32 = 300;
    /// `fSTLtype` of `std::string`.
    pub const STL_STRING: i32 = 365;
    pub const STREAMER: i32 = 500;
    pub const STREAM_LOOP: i32 = 501;
}

/// `ROOT::ESTLType`: the kind of an STL container (`TStreamerSTL::fSTLtype`).
pub mod stl {
    pub const VECTOR: i32 = 1;
    pub const LIST: i32 = 2;
    pub const DEQUE: i32 = 3;
    pub const MAP: i32 = 4;
    pub const MULTIMAP: i32 = 5;
    pub const SET: i32 = 6;
    pub const MULTISET: i32 = 7;
    pub const BITSET: i32 = 8;
    pub const FORWARD_LIST: i32 = 9;
    pub const UNORDERED_SET: i32 = 10;
    pub const UNORDERED_MULTISET: i32 = 11;
    pub const UNORDERED_MAP: i32 = 12;
    pub const UNORDERED_MULTIMAP: i32 = 13;
}

/// The `TStreamerElement` subclass describing a member.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ElementKind {
    Base,
    BasicType,
    BasicPointer,
    Loop,
    Object,
    ObjectPointer,
    ObjectAny,
    ObjectAnyPointer,
    String,
    Stl,
    StlString,
    Artificial,
}

impl ElementKind {
    fn of(class: &str) -> Option<ElementKind> {
        Some(match class {
            "TStreamerBase" => ElementKind::Base,
            "TStreamerBasicType" => ElementKind::BasicType,
            "TStreamerBasicPointer" => ElementKind::BasicPointer,
            "TStreamerLoop" => ElementKind::Loop,
            "TStreamerObject" => ElementKind::Object,
            "TStreamerObjectPointer" => ElementKind::ObjectPointer,
            "TStreamerObjectAny" => ElementKind::ObjectAny,
            "TStreamerObjectAnyPointer" => ElementKind::ObjectAnyPointer,
            "TStreamerString" => ElementKind::String,
            "TStreamerSTL" => ElementKind::Stl,
            "TStreamerSTLstring" => ElementKind::StlString,
            "TStreamerArtificial" => ElementKind::Artificial,
            _ => return None,
        })
    }

    /// ROOT's class name for the element kind (`TStreamerBase`, ...).
    pub fn class_name(self) -> &'static str {
        match self {
            ElementKind::Base => "TStreamerBase",
            ElementKind::BasicType => "TStreamerBasicType",
            ElementKind::BasicPointer => "TStreamerBasicPointer",
            ElementKind::Loop => "TStreamerLoop",
            ElementKind::Object => "TStreamerObject",
            ElementKind::ObjectPointer => "TStreamerObjectPointer",
            ElementKind::ObjectAny => "TStreamerObjectAny",
            ElementKind::ObjectAnyPointer => "TStreamerObjectAnyPointer",
            ElementKind::String => "TStreamerString",
            ElementKind::Stl => "TStreamerSTL",
            ElementKind::StlString => "TStreamerSTLstring",
            ElementKind::Artificial => "TStreamerArtificial",
        }
    }
}

/// The member that counts an array (`TStreamerBasicPointer`, `TStreamerLoop`): `fCountName`, `fCountClass`,
/// `fCountVersion`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Counter {
    pub name: String,
    pub class: String,
    pub version: i32,
}

/// One member (or base class) of a class as the file describes it.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamerElement {
    pub kind: ElementKind,
    /// The member's name; a base class's name for `ElementKind::Base`.
    pub name: String,
    /// The member's comment in the class header (ROOT keeps `[fN]`, `->` and ranges there).
    pub title: String,
    /// `fType`, one of `types`.
    pub type_code: i32,
    pub type_name: String,
    pub size: i32,
    pub array_length: i32,
    pub array_dim: i32,
    pub max_index: [i32; 5],
    /// The counter of a counted array.
    pub counter: Option<Counter>,
    /// `fBaseVersion` of a base class (`TStreamerBase` version 3 and later).
    pub base_version: Option<i32>,
    /// `fSTLtype` and `fCtype` of a container (`TStreamerSTL`, `TStreamerSTLstring`).
    pub stl: Option<(i32, i32)>,
}

/// One class at one version, as the file describes it (`TStreamerInfo`).
#[derive(Debug, Clone, PartialEq)]
pub struct StreamerInfo {
    pub class: String,
    pub version: i32,
    pub checksum: u32,
    pub elements: Vec<StreamerElement>,
}

/// `TClassEdit::GetLong64_Name`: `long long` as `Long64_t`, `unsigned long long` as `ULong64_t`.
fn long64_name(name: &str) -> String {
    name.replace("unsigned long long", "ULong64_t")
        .replace("long long", "Long64_t")
}

/// The size in memory of a basic type `code` (`OFFSET_L` removed), which `TStreamerBasicType::Streamer` sets as the
/// element's size (times its array length) on reading.
fn basic_size(code: i32) -> Option<i32> {
    use types::*;
    Some(match code {
        BOOL | CHAR | UCHAR => 1,
        SHORT | USHORT => 2,
        INT | FLOAT | FLOAT16 | UINT | BITS | COUNTER => 4,
        LONG | LONG64 | DOUBLE | DOUBLE32 | ULONG | ULONG64 | CHAR_STAR => 8,
        _ => return None,
    })
}

/// A `TStreamerElement` record (version 2 to 4) inside the record of its subclass.
fn element_base(c: &mut Cursor, kind: ElementKind) -> Result<StreamerElement> {
    let (version, end) = counted_version(c, "TStreamerElement")?;
    if !(2..=4).contains(&version) {
        return Err(Error::Unsupported(format!(
            "TStreamerElement version {version}"
        )));
    }
    let (name, title, _) = crate::streamed::tnamed(c)?;
    let mut type_code = c.i32()?;
    let size = c.i32()?;
    let array_length = c.i32()?;
    let array_dim = c.i32()?;
    let mut max_index = [0; 5];
    for m in &mut max_index {
        *m = c.i32()?;
    }
    let type_name = c.string()?;
    if type_code == types::UCHAR && (type_name == "Bool_t" || type_name == "bool") {
        type_code = types::BOOL;
    }
    if version == 3 {
        // fXmin, fXmax, fFactor of a member with a range.
        c.skip(24)?;
    }
    exact(c, end, "TStreamerElement", version)?;
    Ok(StreamerElement {
        kind,
        name,
        title,
        type_code,
        type_name,
        size,
        array_length,
        array_dim,
        max_index,
        counter: None,
        base_version: None,
        stl: None,
    })
}

/// The element record of class `class` at the cursor, ending at `end`.
fn element(c: &mut Cursor, class: &str, end: usize) -> Result<StreamerElement> {
    let kind = ElementKind::of(class)
        .ok_or_else(|| Error::Unsupported(format!("streamer element class {class}")))?;
    if kind == ElementKind::Artificial {
        return Err(Error::Unsupported("TStreamerArtificial element".into()));
    }
    let (version, record_end) = counted_version(c, class)?;
    if kind == ElementKind::StlString {
        // TStreamerSTLstring (version 2): a TStreamerSTL record and nothing else.
        if version != 2 {
            return Err(Error::Unsupported(format!(
                "TStreamerSTLstring version {version}"
            )));
        }
        let (stl_version, stl_end) = counted_version(c, "TStreamerSTL")?;
        let mut e = stl_element(c, stl_version, stl_end)?;
        e.kind = ElementKind::StlString;
        exact(c, record_end, class, version)?;
        finish(c, end, class)?;
        return Ok(e);
    }
    let e = match kind {
        ElementKind::Stl => stl_element(c, version, record_end)?,
        _ => {
            let mut e = element_base(c, kind)?;
            match kind {
                ElementKind::Base => {
                    if version < 3 {
                        return Err(Error::Unsupported(format!(
                            "TStreamerBase version {version} (without fBaseVersion)"
                        )));
                    }
                    e.base_version = Some(c.i32()?);
                }
                ElementKind::BasicType => {
                    let code = if types::OFFSET_L < e.type_code && e.type_code < types::OFFSET_P {
                        e.type_code - types::OFFSET_L
                    } else {
                        e.type_code
                    };
                    if let Some(size) = basic_size(code) {
                        // ROOT's `int` product, which wraps for a length no real member has.
                        e.size = if e.array_length != 0 {
                            size.wrapping_mul(e.array_length)
                        } else {
                            size
                        };
                    }
                }
                ElementKind::BasicPointer | ElementKind::Loop => {
                    if version < 2 {
                        return Err(Error::Unsupported(format!("{class} version {version}")));
                    }
                    let version = c.i32()?;
                    let name = c.string()?;
                    let class = c.string()?;
                    e.counter = Some(Counter {
                        name,
                        class,
                        version,
                    });
                }
                _ => {}
            }
            exact(c, record_end, class, version)?;
            e
        }
    };
    finish(c, end, class)?;
    Ok(e)
}

/// A `TStreamerSTL` record's body (version 2 or 3) after its version header, with ROOT's corrections on reading.
fn stl_element(c: &mut Cursor, version: u16, end: usize) -> Result<StreamerElement> {
    if !(2..=3).contains(&version) {
        return Err(Error::Unsupported(format!(
            "TStreamerSTL version {version}"
        )));
    }
    let mut e = element_base(c, ElementKind::Stl)?;
    let mut stl_type = c.i32()?;
    let ctype = c.i32()?;
    exact(c, end, "TStreamerSTL", version)?;
    if e.array_dim == 0 && e.array_length > 0 {
        while e.array_dim < 5 && e.max_index[e.array_dim as usize] != 0 {
            e.array_dim += 1;
        }
    }
    if stl_type == stl::MULTIMAP || stl_type == stl::SET {
        let t = e.type_name.as_str();
        if t.starts_with("std::set") || t.starts_with("set") {
            stl_type = stl::SET;
        } else if t.starts_with("std::multimap") || t.starts_with("multimap") {
            stl_type = stl::MULTIMAP;
        }
    }
    e.type_code = if e.type_name.ends_with('*') {
        types::STL_POINTER
    } else {
        types::STL
    };
    if e.array_length > 0 {
        e.type_code += types::OFFSET_L;
    }
    e.stl = Some((stl_type, ctype));
    Ok(e)
}

/// A `TStreamerInfo` record (version 2 to 10; its class's version and byte count already read; the body ends at `end`).
fn streamer_info(c: &mut Cursor, version: u16, end: usize) -> Result<StreamerInfo> {
    if !(2..=10).contains(&version) {
        return Err(Error::Unsupported(format!(
            "TStreamerInfo version {version}"
        )));
    }
    let (name, _, _) = crate::streamed::tnamed(c)?;
    let checksum = c.u32()?;
    let class_version = c.i32()?;
    let mut elements = Vec::new();
    match pointer(c)? {
        Pointer::Null => {}
        Pointer::Reference => {
            return Err(c.error(format!(
                "streamer info of {name}: its elements are a reference"
            )))
        }
        Pointer::Object { class, end } => {
            if class != "TObjArray" {
                return Err(c.error(format!("streamer info of {name}: elements in a {class}")));
            }
            let (array_version, array_end) = counted_version(c, "TObjArray")?;
            if array_version != 3 {
                return Err(Error::Unsupported(format!(
                    "TObjArray version {array_version}"
                )));
            }
            tobject(c)?;
            let _name = c.string()?;
            let n = count(c, "TObjArray size")?;
            let _lower_bound = c.i32()?;
            for _ in 0..n {
                match pointer(c)? {
                    Pointer::Null => {}
                    Pointer::Reference => {
                        return Err(c.error(format!(
                            "streamer info of {name}: an element is a reference"
                        )))
                    }
                    Pointer::Object { class, end } => elements.push(element(c, &class, end)?),
                }
            }
            exact(c, array_end, "TObjArray", array_version)?;
            finish(c, end, "TObjArray")?;
        }
    }
    exact(c, end, "TStreamerInfo", version)?;
    Ok(StreamerInfo {
        class: long64_name(&name),
        version: class_version,
        checksum,
        elements,
    })
}

/// The streamer infos in the `TList` of a streamer-info record's object bytes; other objects in the list (ROOT's
/// list of schema rules) are skipped by their byte counts.
pub fn parse_streamer_infos(object: &[u8], origin: u64) -> Result<Vec<StreamerInfo>> {
    let mut c = Cursor::new(object, origin);
    let c = &mut c;
    let (version, end) = counted_version(c, "TList")?;
    if !(4..=5).contains(&version) {
        return Err(Error::Unsupported(format!("TList version {version}")));
    }
    tobject(c)?;
    let _name = c.string()?;
    let n = count(c, "TList size")?;
    let mut out = Vec::new();
    for _ in 0..n {
        if let Pointer::Object { class, end } = pointer(c)? {
            if class == "TStreamerInfo" {
                let (version, info_end) = counted_version(c, "TStreamerInfo")?;
                out.push(streamer_info(c, version, info_end)?);
            }
            finish(c, end, &class)?;
        }
        let mut option = c.u8()? as usize;
        if option == 255 && version == 5 {
            option = c.u32()? as usize;
        }
        c.skip(option)?;
    }
    exact(c, end, "TList", version)?;
    Ok(out)
}

impl<S: ByteSource> RootFile<S> {
    /// The classes the file describes (its `TStreamerInfo` list at `fSeekInfo`), in the list's order; empty when the
    /// file has no such record.
    pub fn streamer_infos(&self) -> Result<Vec<StreamerInfo>> {
        let header = self.header();
        if header.seek_info == 0 || header.nbytes_info == 0 {
            return Ok(Vec::new());
        }
        let raw = self.read(header.seek_info, header.nbytes_info as usize)?;
        let key = parse_key(&mut Cursor::new(&raw, 0))
            .map_err(|e| Error::format(header.seek_info, format!("streamer info key: {e}")))?;
        let (object, origin) = object_from_raw(&key, &raw)?;
        parse_streamer_infos(&object, origin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record with a byte count and version around `body`.
    fn record(version: u16, body: &[u8]) -> Vec<u8> {
        let mut out = (0x4000_0000u32 | (body.len() as u32 + 2))
            .to_be_bytes()
            .to_vec();
        out.extend(version.to_be_bytes());
        out.extend(body);
        out
    }

    fn string(s: &str) -> Vec<u8> {
        let mut out = vec![s.len() as u8];
        out.extend(s.as_bytes());
        out
    }

    /// A `TStreamerBasicType` record of a `double[array_length]` member.
    fn basic_type(array_length: i32) -> Vec<u8> {
        let mut named = vec![0, 1, 0, 0, 0, 0, 3, 0, 0, 0];
        named.extend(string("fValues"));
        named.extend(string(""));
        let mut base = record(1, &named);
        base.extend((types::OFFSET_L + types::DOUBLE).to_be_bytes());
        base.extend(0i32.to_be_bytes());
        base.extend(array_length.to_be_bytes());
        base.extend(1i32.to_be_bytes());
        base.extend(array_length.to_be_bytes());
        base.extend([0u8; 16]);
        base.extend(string("double"));
        record(2, &record(2, &base))
    }

    #[test]
    fn a_basic_type_size_is_its_array_length_times_its_width() {
        let bytes = basic_type(3);
        let e = element(
            &mut Cursor::new(&bytes, 0),
            "TStreamerBasicType",
            bytes.len(),
        )
        .unwrap();
        assert_eq!(
            (e.name.as_str(), e.type_code, e.array_length, e.size),
            ("fValues", 28, 3, 24)
        );
        // A length no real member has wraps as ROOT's `int` product does, instead of overflowing.
        let bytes = basic_type(i32::MAX);
        let e = element(
            &mut Cursor::new(&bytes, 0),
            "TStreamerBasicType",
            bytes.len(),
        )
        .unwrap();
        assert_eq!(e.size, i32::MAX.wrapping_mul(8));
    }
}
