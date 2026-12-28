//! Values of leaf-level branches holding basic types: flat NanoAOD branches
//! (`TLeafF`, `TLeafI`, ... scalars or jagged arrays) and the member branches
//! of split CMSSW collections (`TLeafElement`, e.g.
//! `patJets_slimmedJets__PAT.obj.m_state.p4Polar_.fCoordinates.fPt`, or the
//! `mus.fE` of a split `TClonesArray` of `TLorentzVector`), whose entry is the
//! member of every element in turn, big-endian, no header; unsplit
//! `std::vector<T>` branches of a basic `T` (`vector_values`: a byte count, a
//! header version, the length, then the items), as analysis ntuples write
//! them; and the STL members of split collections (`stl_items`: a byte count,
//! then per element a u32 size and that many basic-type items, e.g. the
//! `GenStatusFlags` bitsets and `RefVector` keys of `reco::GenParticle`).
//! Anything else that needs a streamer (objects, strings, nested vectors) is
//! refused rather than guessed, with a reason naming the type. `inventory`
//! lists what every branch of a tree holds, readable or not.

use std::collections::HashMap;

use sha2::{Digest, Sha256};

use crate::bulk::NestedValues;
use crate::cursor::{Cursor, BYTE_COUNT_MASK, STREAMED_MEMBER_WISE};
use crate::error::{Error, Result};
use crate::file::RootFile;
use crate::float_pack::FloatPack;
use crate::source::ByteSource;
use crate::streamer_info::{stl, types, ElementKind, StreamerElement, StreamerInfo};
use crate::tree::{Branch, Leaf, Tree};

/// Maximum nesting depth supported for nested numeric `std::vector<...<T>...>` branches.
pub const MAX_VECTOR_DEPTH: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
}

impl Kind {
    pub fn size(self) -> usize {
        match self {
            Kind::Bool | Kind::I8 | Kind::U8 => 1,
            Kind::I16 | Kind::U16 => 2,
            Kind::I32 | Kind::U32 | Kind::F32 => 4,
            Kind::I64 | Kind::U64 | Kind::F64 => 8,
        }
    }

    /// The value type of a branch's values: its single basic-type leaf, the
    /// `T` of an unsplit `std::vector<T>` (see `layout`), or `I32` for the top
    /// branch of a split collection, which holds the element count.
    pub fn of(branch: &Branch) -> Result<Kind> {
        column(branch)
            .map(|(kind, _)| kind)
            .map_err(|why| refused(branch, why))
    }

    /// The type's name in inventories and signatures (`float`, `uint32`, ...).
    pub fn name(self) -> &'static str {
        match self {
            Kind::Bool => "bool",
            Kind::I8 => "int8",
            Kind::U8 => "uint8",
            Kind::I16 => "int16",
            Kind::U16 => "uint16",
            Kind::I32 => "int32",
            Kind::U32 => "uint32",
            Kind::I64 => "int64",
            Kind::U64 => "uint64",
            Kind::F32 => "float",
            Kind::F64 => "double",
        }
    }
}

/// How the values of one entry of a branch are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Layout {
    /// Back to back, big-endian, no header: scalars, fixed and counted arrays, members of split collections.
    Plain,
    /// An unsplit `std::vector<T>` of a basic numeric type: `vector_values`.
    Vector,
    /// An unsplit nested numeric `std::vector<...<T>...>` of depth `>= 2`.
    NestedVector { depth: usize },
    /// A scalar `std::string` or `TString` (top-level or split member).
    String,
    /// An unsplit `std::vector<std::string>` or `std::vector<TString>`.
    VectorString,
    /// A `TLeafC` C-string branch.
    CString,
    /// An unsplit object branch (`TBranchElement` holding a non-string, non-vector class).
    Object,
    /// An unsplit `std::vector<Class>` branch of objects.
    VectorObject,
}

/// How a branch's entries are laid out (whether or not its type is readable as a flat numeric column).
pub fn layout(branch: &Branch) -> Layout {
    if crate::strings::is_tleafc(branch) {
        return Layout::CString;
    }
    if crate::strings::is_scalar_string_object(branch) {
        return Layout::String;
    }
    if crate::strings::is_string_vector(branch) {
        return Layout::VectorString;
    }
    if let Some((_, depth)) = nested_vector_info(branch) {
        return Layout::NestedVector { depth };
    }
    if unsplit_object(branch) && branch.branches.is_empty() {
        let class = branch.class_name.trim();
        if let Some(element) = vector_element(class) {
            if basic(element).is_some() {
                return Layout::Vector;
            }
            if is_string_type_name(element) {
                return Layout::VectorString;
            }
            return Layout::VectorObject;
        }
        if is_string_type_name(class) {
            return Layout::String;
        }
        if !class.is_empty() {
            return Layout::Object;
        }
    }
    Layout::Plain
}

/// Why `branch` cannot be read, as an error naming it.
fn refused(branch: &Branch, why: String) -> Error {
    Error::Unsupported(format!("branch {}: {why}", branch.name))
}

/// A `TBranchElement` holding a whole object per entry (a `std::vector`, a `std::string`, a class), not one member.
fn unsplit_object(branch: &Branch) -> bool {
    branch.kind == "TBranchElement"
        && matches!(branch.element_type, 0 | -1)
        && branch.streamer_type == -1
}

fn is_string_type_name(name: &str) -> bool {
    matches!(
        name.trim().strip_prefix("std::").unwrap_or(name.trim()),
        "string" | "TString"
    )
}

/// The `T` of a `vector<T>` class name (`vector<float>`, `std::vector<unsigned int>`).
pub(crate) fn vector_element(class: &str) -> Option<&str> {
    let trimmed = class.trim();
    let bare = trimmed.strip_prefix("std::").unwrap_or(trimmed);
    let inner = bare.strip_prefix("vector<")?.strip_suffix('>')?;
    let mut depth = 0i32;
    let mut comma_at = None;
    for (i, ch) in inner.char_indices() {
        match ch {
            '<' => depth += 1,
            '>' => {
                depth -= 1;
                if depth < 0 {
                    return None;
                }
            }
            ',' if depth == 0 && comma_at.is_none() => comma_at = Some(i),
            _ => {}
        }
    }
    if depth != 0 {
        return None;
    }
    let element = if let Some(comma) = comma_at {
        let alloc = inner[comma + 1..].trim();
        let alloc_bare = alloc.strip_prefix("std::").unwrap_or(alloc);
        if !alloc_bare.starts_with("allocator<") {
            return None;
        }
        inner[..comma].trim()
    } else {
        inner.trim()
    };
    (!element.is_empty()).then_some(element)
}

/// Parse a nested numeric vector class name `std::vector<...<T>...>` of depth `2..=MAX_VECTOR_DEPTH`.
fn parse_nested_vector_class(class: &str) -> Option<(Kind, usize)> {
    let mut cur = class.trim();
    let mut depth = 0usize;
    while let Some(inner) = vector_element(cur) {
        depth += 1;
        if depth > MAX_VECTOR_DEPTH {
            return None;
        }
        cur = inner;
    }
    if depth >= 2 {
        basic(cur).map(|kind| (kind, depth))
    } else {
        None
    }
}

/// If `branch` is an unsplit nested numeric `std::vector<...<T>...>` (`2 <= depth <= MAX_VECTOR_DEPTH`),
/// returns its leaf [`Kind`] and nesting depth.
pub fn nested_vector_info(branch: &Branch) -> Option<(Kind, usize)> {
    if !unsplit_object(branch) || !branch.branches.is_empty() {
        return None;
    }
    parse_nested_vector_class(&branch.class_name)
}

/// Whether `branch` is an unsplit numeric `std::vector<...>` nested deeper than [`MAX_VECTOR_DEPTH`].
pub(crate) fn nested_vector_too_deep(branch: &Branch) -> bool {
    if !unsplit_object(branch) || !branch.branches.is_empty() {
        return false;
    }
    let mut cur = branch.class_name.trim();
    let mut depth = 0usize;
    while let Some(inner) = vector_element(cur) {
        depth += 1;
        cur = inner;
        if depth > MAX_VECTOR_DEPTH {
            return true;
        }
    }
    false
}

/// A basic C++ type by any of ROOT's spellings (the class names ROOT writes normalise `Int_t` to `int` but keep
/// `Long64_t`).
pub(crate) fn basic(name: &str) -> Option<Kind> {
    Some(match name.strip_prefix("std::").unwrap_or(name) {
        "bool" | "Bool_t" => Kind::Bool,
        "char" | "signed char" | "Char_t" | "int8_t" => Kind::I8,
        "unsigned char" | "UChar_t" | "uint8_t" => Kind::U8,
        "short" | "short int" | "Short_t" | "int16_t" => Kind::I16,
        "unsigned short" | "unsigned short int" | "UShort_t" | "uint16_t" => Kind::U16,
        "int" | "Int_t" | "int32_t" => Kind::I32,
        "unsigned int" | "unsigned" | "UInt_t" | "uint32_t" => Kind::U32,
        // ROOT writes `long` as 8 bytes whatever the platform.
        "long" | "long int" | "long long" | "Long_t" | "Long64_t" | "int64_t" => Kind::I64,
        "unsigned long" | "unsigned long int" | "unsigned long long" | "ULong_t" | "ULong64_t"
        | "uint64_t" => Kind::U64,
        "float" | "Float_t" => Kind::F32,
        "double" | "Double_t" => Kind::F64,
        _ => return None,
    })
}

/// A branch's value type and layout, or why it cannot be read (naming the type).
fn column(branch: &Branch) -> std::result::Result<(Kind, Layout), String> {
    if branch.kind == "TBranchElement" {
        // The top branch of a split TClonesArray (3) or STL collection (4): an Int_t element count per entry.
        if matches!(branch.element_type, 3 | 4) {
            return Ok((Kind::I32, Layout::Plain));
        }
        if unsplit_object(branch) {
            let class = branch.class_name.trim();
            let Some(element) = vector_element(class) else {
                return Err(match class.strip_prefix("std::").unwrap_or(class) {
                    "string" | "TString" => format!("{class}: strings are not read"),
                    _ => format!("{class}: objects are not read, only numbers"),
                });
            };
            return match basic(element) {
                Some(kind) => Ok((kind, Layout::Vector)),
                None if vector_element(element).is_some() => {
                    Err(format!("{class}: nested vectors are not read"))
                }
                None if matches!(
                    element.strip_prefix("std::").unwrap_or(element),
                    "string" | "TString"
                ) =>
                {
                    Err(format!("{class}: strings are not read"))
                }
                None => Err(format!("{class}: vectors of objects are not read")),
            };
        }
    }
    let [leaf] = branch.leaves.as_slice() else {
        return Err(format!("{} leaves, expected one", branch.leaves.len()));
    };
    let u = leaf.unsigned;
    let kind = match leaf.class.as_str() {
        "TLeafO" => Kind::Bool,
        "TLeafB" => {
            if u {
                Kind::U8
            } else {
                Kind::I8
            }
        }
        "TLeafS" => {
            if u {
                Kind::U16
            } else {
                Kind::I16
            }
        }
        "TLeafI" => {
            if u {
                Kind::U32
            } else {
                Kind::I32
            }
        }
        "TLeafG" | "TLeafL" => {
            if u {
                Kind::U64
            } else {
                Kind::I64
            }
        }
        "TLeafF" => Kind::F32,
        "TLeafF16" => Kind::F32,
        "TLeafD" => Kind::F64,
        "TLeafD32" => Kind::F64,
        "TLeafC" => return Err("TLeafC: C strings are not read".into()),
        "TLeafElement" => {
            // TStreamerInfo codes; +20 marks a fixed-size array member.
            let code = if (21..40).contains(&leaf.element_type) {
                leaf.element_type - 20
            } else {
                leaf.element_type
            };
            match code {
                1 => Kind::I8,
                2 => Kind::I16,
                3 | 6 => Kind::I32,
                4 | 16 => Kind::I64,
                5 | 19 => Kind::F32,
                8 | 9 => Kind::F64,
                11 => Kind::U8,
                12 => Kind::U16,
                13 => Kind::U32,
                14 | 17 => Kind::U64,
                15 => {
                    return Err("streamer type 15 (TObject::fBits: variable-width when kIsReferenced is set) is not a fixed-width basic type".into());
                }
                18 => Kind::Bool,
                other => {
                    let what = match other {
                        41..=59 => " (a counted basic pointer with 1-byte isPresent prefix)",
                        61..=64 => " (an object)",
                        65 => " (a TString)",
                        66 | 67 => " (a TObject)",
                        300..=399 => " (an STL container)",
                        500 => " (a streamed member)",
                        _ => "",
                    };
                    return Err(format!("streamer type {other}{what} is not a basic type"));
                }
            }
        }
        other => return Err(format!("leaf class {other} is not a basic type")),
    };
    Ok((kind, Layout::Plain))
}

/// Wire layout of one leaf inside a fixed-stride branch (single-leaf or multi-leaf leaf-list such as
/// `tree->Branch("p", &p, "x/F:y/D:n/I:ok/O")`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeafLayout {
    pub kind: Kind,
    /// Number of elements of `kind` per entry (`leaf.len as usize`, always `>= 1`).
    pub len: usize,
    /// Byte offset of this leaf from the start of one serialized entry in the basket.
    pub byte_offset: usize,
    /// Byte width of this leaf in one serialized entry (`len * kind.size()`).
    pub byte_len: usize,
    /// Total serialized entry stride in bytes across all leaves of the branch.
    pub entry_stride: usize,
}

/// Basic fixed-width numeric [`Kind`] for a plain `TLeaf*` (excluding variable-width strings and
/// packed floats whose wire width differs from `Kind::size()`).
pub fn basic_leaf_kind(leaf: &Leaf) -> Result<Kind> {
    let u = leaf.unsigned;
    match leaf.class.as_str() {
        "TLeafO" => Ok(Kind::Bool),
        "TLeafB" => Ok(if u { Kind::U8 } else { Kind::I8 }),
        "TLeafS" => Ok(if u { Kind::U16 } else { Kind::I16 }),
        "TLeafI" => Ok(if u { Kind::U32 } else { Kind::I32 }),
        "TLeafG" | "TLeafL" => Ok(if u { Kind::U64 } else { Kind::I64 }),
        "TLeafF" => Ok(Kind::F32),
        "TLeafD" => Ok(Kind::F64),
        other => Err(Error::Unsupported(format!(
            "leaf {}: class {other} is not a fixed-width basic numeric leaf",
            leaf.name
        ))),
    }
}

/// Resolve the serialized byte offset, byte width, and entry stride of `leaf` inside a fixed-stride
/// `TBranch` (including multi-leaf leaf-list branches like `"x/F:y/D:n/I:ok/O"`).
///
/// Refuses branches that are not fixed-stride basic numeric `TBranch`es (e.g. branches with any
/// counted/variable-length leaf, `TLeafC`, `TLeafElement`, `TLeafF16`/`TLeafD32`, sub-branches, or
/// non-positive `fLen`).
pub fn fixed_leaf_layout(branch: &Branch, leaf: &Leaf) -> Result<LeafLayout> {
    if branch.kind != "TBranch" || !branch.branches.is_empty() {
        return Err(refused(
            branch,
            format!(
                "leaf-list reading requires a flat TBranch, found {} with {} sub-branches",
                branch.kind,
                branch.branches.len()
            ),
        ));
    }
    if branch.leaves.is_empty() {
        return Err(refused(branch, "branch has no leaves".into()));
    }
    let mut stride = 0usize;
    let mut target: Option<(Kind, usize, usize, usize)> = None;
    let mut target_by_name: Option<(Kind, usize, usize, usize)> = None;
    let mut name_matches = 0usize;

    for l in &branch.leaves {
        if l.count.is_some() {
            return Err(refused(
                branch,
                format!("leaf {} has a variable counter leaf; only fixed-stride leaf-lists are supported", l.name),
            ));
        }
        let len = usize::try_from(l.len)
            .ok()
            .filter(|&n| n >= 1)
            .ok_or_else(|| {
                refused(
                    branch,
                    format!("leaf {} has non-positive fixed length {}", l.name, l.len),
                )
            })?;
        if l.offset < 0 {
            return Err(Error::format(
                0,
                format!(
                    "branch {}: leaf {} has negative fOffset {}",
                    branch.name, l.name, l.offset
                ),
            ));
        }
        let kind = basic_leaf_kind(l).map_err(|_| {
            refused(
                branch,
                format!(
                    "leaf {} ({}) is not a fixed-width basic numeric leaf",
                    l.name, l.class
                ),
            )
        })?;
        let byte_len = len.checked_mul(kind.size()).ok_or_else(|| {
            Error::format(
                0,
                format!(
                    "branch {}: leaf {} byte width overflows",
                    branch.name, l.name
                ),
            )
        })?;
        let byte_offset = stride;
        stride = stride.checked_add(byte_len).ok_or_else(|| {
            Error::format(
                0,
                format!("branch {}: leaf-list entry stride overflows", branch.name),
            )
        })?;

        let exact = std::ptr::eq(l, leaf)
            || (l.name == leaf.name
                && l.offset == leaf.offset
                && l.class == leaf.class
                && l.len == leaf.len
                && l.unsigned == leaf.unsigned);
        if exact && target.is_none() {
            target = Some((kind, len, byte_offset, byte_len));
        }
        if l.name == leaf.name {
            name_matches += 1;
            if target_by_name.is_none() {
                target_by_name = Some((kind, len, byte_offset, byte_len));
            }
        }
    }

    let chosen = target
        .or_else(|| (name_matches == 1).then_some(target_by_name).flatten())
        .ok_or_else(|| Error::BranchNotFound(format!("{}/{}", branch.name, leaf.name)))?;

    Ok(LeafLayout {
        kind: chosen.0,
        len: chosen.1,
        byte_offset: chosen.2,
        byte_len: chosen.3,
        entry_stride: stride,
    })
}

fn decode<T>(bytes: &[u8], size: usize, f: impl Fn(&[u8]) -> T) -> Vec<T> {
    bytes.chunks_exact(size).map(f).collect()
}

/// Decode the serialized bytes of one entry as numbers.
pub fn values(kind: Kind, bytes: &[u8]) -> Result<Vec<f64>> {
    let size = kind.size();
    if !bytes.len().is_multiple_of(size) {
        return Err(Error::format(
            0,
            format!(
                "{} bytes are not a whole number of {size}-byte values",
                bytes.len()
            ),
        ));
    }
    let b = |c: &[u8], n: usize| -> [u8; 8] {
        let mut a = [0u8; 8];
        a[..n].copy_from_slice(c);
        a
    };
    Ok(match kind {
        Kind::Bool | Kind::U8 => decode(bytes, 1, |c| c[0] as f64),
        Kind::I8 => decode(bytes, 1, |c| c[0] as i8 as f64),
        Kind::I16 => decode(bytes, 2, |c| i16::from_be_bytes([c[0], c[1]]) as f64),
        Kind::U16 => decode(bytes, 2, |c| u16::from_be_bytes([c[0], c[1]]) as f64),
        Kind::I32 => decode(bytes, 4, |c| {
            i32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f64
        }),
        Kind::U32 => decode(bytes, 4, |c| {
            u32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f64
        }),
        Kind::F32 => decode(bytes, 4, |c| {
            f32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f64
        }),
        Kind::I64 => decode(bytes, 8, |c| i64::from_be_bytes(b(c, 8)) as f64),
        Kind::U64 => decode(bytes, 8, |c| u64::from_be_bytes(b(c, 8)) as f64),
        Kind::F64 => decode(bytes, 8, |c| f64::from_be_bytes(b(c, 8))),
    })
}

/// The values of one entry of an unsplit `std::vector<T>` branch: `u32` byte count (`0x40000000 | n`), `u16` header
/// version (9 from ROOT 6.14 to 6.3x, 10 from 6.38: not needed), `i32` length, then the items big-endian (a `bool` is
/// one byte). The byte count must be exactly the header plus the items and fill the entry.
pub fn vector_values(kind: Kind, bytes: &[u8]) -> Result<Vec<f64>> {
    let mut c = Cursor::new(bytes, 0);
    let count = c.u32()?;
    if count & BYTE_COUNT_MASK == 0 {
        return Err(c.error("std::vector entry without a byte count"));
    }
    let count = (count & !BYTE_COUNT_MASK) as usize;
    let _version = c.u16()?;
    let n = c.i32()?;
    let items = usize::try_from(n)
        .ok()
        .and_then(|n| n.checked_mul(kind.size()));
    if items.and_then(|items| items.checked_add(6)) != Some(count)
        || 4usize.checked_add(count) != Some(bytes.len())
    {
        return Err(c.error(format!(
            "std::vector entry of {} bytes: byte count {count} does not hold {n} {} values",
            bytes.len(),
            kind.name()
        )));
    }
    values(kind, c.bytes(count - 6)?)
}

/// Decode one entry of an unsplit nested numeric `std::vector<...<T>...>` (`depth` in `2..=MAX_VECTOR_DEPTH`).
///
/// The wire layout has a 10-byte outer STL header (`u32` byte count with `BYTE_COUNT_MASK`, `u16` version,
/// `i32` outer length) followed recursively by `i32` inner counts and big-endian leaf values at the innermost
/// level. Leaf values are stored little-endian in the returned [`NestedValues`].
pub fn nested_vector_values(kind: Kind, depth: usize, bytes: &[u8]) -> Result<NestedValues> {
    if !(2..=MAX_VECTOR_DEPTH).contains(&depth) {
        return Err(Error::Unsupported(format!(
            "nested std::vector depth {depth} outside 2..={MAX_VECTOR_DEPTH}"
        )));
    }
    let mut out = NestedValues::empty(kind, depth);
    append_nested_vector_entry(kind, depth, bytes, &mut out)?;
    Ok(out)
}

/// Append one serialized entry of a nested numeric `std::vector<...<T>...>` into `out`.
pub(crate) fn append_nested_vector_entry(
    kind: Kind,
    depth: usize,
    bytes: &[u8],
    out: &mut NestedValues,
) -> Result<()> {
    if !(2..=MAX_VECTOR_DEPTH).contains(&depth) {
        return Err(Error::Unsupported(format!(
            "nested std::vector depth {depth} outside 2..={MAX_VECTOR_DEPTH}"
        )));
    }
    let mut c = Cursor::new(bytes, 0);
    let count = c.u32()?;
    if count & BYTE_COUNT_MASK == 0 {
        return Err(c.error("nested std::vector entry without a byte count"));
    }
    let byte_count = (count & !BYTE_COUNT_MASK) as usize;
    if 4usize.checked_add(byte_count) != Some(bytes.len()) {
        return Err(c.error(format!(
            "nested std::vector entry of {} bytes disagrees with byte count {byte_count}",
            bytes.len()
        )));
    }
    let version = c.u16()?;
    if version & STREAMED_MEMBER_WISE != 0 {
        return Err(Error::Unsupported(format!(
            "member-wise nested std::vector (version {version:#x}) is not supported"
        )));
    }
    decode_nested_level(&mut c, kind, 0, depth, out)?;
    if !c.at_end() {
        return Err(c.error(format!(
            "nested std::vector entry has {} trailing bytes",
            c.remaining()
        )));
    }
    Ok(())
}

fn decode_nested_level(
    c: &mut Cursor,
    kind: Kind,
    level: usize,
    depth: usize,
    out: &mut NestedValues,
) -> Result<()> {
    let n = c.i32()?;
    let n = usize::try_from(n).map_err(|_| {
        c.error(format!(
            "negative nested std::vector length {n} at level {level}"
        ))
    })?;
    let width = kind.size();
    if level + 1 == depth {
        let need = n
            .checked_mul(width)
            .ok_or_else(|| c.error("nested std::vector byte length overflow"))?;
        if need > c.remaining() {
            return Err(c.error(format!(
                "nested std::vector claims {n} {} values ({need} bytes) in {} remaining bytes",
                kind.name(),
                c.remaining()
            )));
        }
        let raw = c.bytes(need)?;
        let at = out.bytes.len();
        out.bytes.extend_from_slice(raw);
        if width > 1 {
            out.bytes[at..]
                .chunks_exact_mut(width)
                .for_each(<[u8]>::reverse);
        }
        let prev = *out.offsets[level].last().unwrap_or(&0);
        let next = prev
            .checked_add(n)
            .ok_or_else(|| c.error("nested std::vector offset overflow"))?;
        out.offsets[level].push(next);
    } else {
        // Every child vector begins with at least a 4-byte i32 count.
        let min_bytes = n
            .checked_mul(4)
            .ok_or_else(|| c.error("nested std::vector child count overflow"))?;
        if min_bytes > c.remaining() {
            return Err(c.error(format!(
                "nested std::vector claims {n} sub-vectors at level {level} in {} remaining bytes",
                c.remaining()
            )));
        }
        let prev = *out.offsets[level].last().unwrap_or(&0);
        let next = prev
            .checked_add(n)
            .ok_or_else(|| c.error("nested std::vector offset overflow"))?;
        out.offsets[level].push(next);
        for _ in 0..n {
            decode_nested_level(c, kind, level + 1, depth, out)?;
        }
    }
    Ok(())
}

/// If `branch` is a ROOT compressed float leaf (`Float16_t` or `Double32_t`), returns
/// `Some(true)` for `Float16_t` and `Some(false)` for `Double32_t`.
pub(crate) fn packed_float_kind(branch: &Branch) -> Option<bool> {
    if branch.kind == "TBranchElement"
        && (matches!(branch.element_type, 3 | 4) || unsplit_object(branch))
    {
        return None;
    }
    let [leaf] = branch.leaves.as_slice() else {
        return None;
    };
    match leaf.class.as_str() {
        "TLeafF16" => Some(true),
        "TLeafD32" => Some(false),
        "TLeafElement" => {
            let code = if (21..40).contains(&leaf.element_type) {
                leaf.element_type - 20
            } else {
                leaf.element_type
            };
            match code {
                19 => Some(true),
                9 => Some(false),
                _ => None,
            }
        }
        _ => None,
    }
}

fn strip_array_dims(name: &str) -> &str {
    name.split('[').next().unwrap_or(name)
}

fn leaf_range_title(title: &str, is_float16: bool) -> Option<&str> {
    let tag = if is_float16 { 'f' } else { 'd' };
    let candidate = title
        .split_once('/')
        .and_then(|(_, rest)| rest.strip_prefix(tag))
        .unwrap_or(title);
    candidate.contains('[').then_some(candidate)
}

/// Find the `StreamerInfo` for `class` (normalised) preferring an exact checksum, then an exact
/// class version, then the first record for that class.
fn lookup_streamer_info<'a>(
    infos: &'a [StreamerInfo],
    class: &str,
    version: Option<i32>,
    checksum: Option<u32>,
) -> Option<&'a StreamerInfo> {
    let norm = crate::members::normalise(class);
    if let Some(sum) = checksum.filter(|&s| s != 0) {
        if let Some(info) = infos
            .iter()
            .find(|i| i.checksum == sum && crate::members::normalise(&i.class) == norm)
        {
            return Some(info);
        }
    }
    if let Some(ver) = version {
        if let Some(info) = infos
            .iter()
            .find(|i| i.version == ver && crate::members::normalise(&i.class) == norm)
        {
            return Some(info);
        }
    }
    infos
        .iter()
        .find(|i| crate::members::normalise(&i.class) == norm)
}

/// Recursively resolve a member's `StreamerElement` across base classes and embedded structs
/// (bounded to 32 levels to guard against cyclic `StreamerInfo` graphs).
pub(crate) fn find_member_element<'a>(
    infos: &'a [StreamerInfo],
    class: &str,
    version: Option<i32>,
    checksum: Option<u32>,
    member: &str,
) -> Option<&'a StreamerElement> {
    fn walk<'a>(
        infos: &'a [StreamerInfo],
        class: &str,
        version: Option<i32>,
        checksum: Option<u32>,
        member: &str,
        depth: usize,
    ) -> Option<&'a StreamerElement> {
        if depth > 32 || member.is_empty() {
            return None;
        }
        let info = lookup_streamer_info(infos, class, version, checksum)?;
        // 1. Direct member match.
        if let Some(el) = info.elements.iter().find(|el| el.name == member) {
            return Some(el);
        }
        // 2. Dotted path `head.tail` into an embedded object/base member.
        if let Some((head, tail)) = member.split_once('.') {
            for el in &info.elements {
                if el.name == head {
                    match el.kind {
                        ElementKind::Base => {
                            if let Some(found) =
                                walk(infos, &el.name, el.base_version, None, tail, depth + 1)
                            {
                                return Some(found);
                            }
                        }
                        ElementKind::Object | ElementKind::ObjectAny => {
                            let sub_cls = el.type_name.trim_end_matches('*').trim();
                            if let Some(found) = walk(infos, sub_cls, None, None, tail, depth + 1) {
                                return Some(found);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        // 3. Recurse into base classes.
        for el in &info.elements {
            if el.kind == ElementKind::Base {
                if let Some(found) = walk(infos, &el.name, el.base_version, None, member, depth + 1)
                {
                    return Some(found);
                }
            }
        }
        None
    }

    if let Some(found) = walk(infos, class, version, checksum, member, 0) {
        return Some(found);
    }
    // Strip leading parent-branch prefixes (e.g. `items.pt` -> `pt`, `parent.sub.x` -> `sub.x` -> `x`).
    let mut rest = member;
    while let Some((_, tail)) = rest.split_once('.') {
        if let Some(found) = walk(infos, class, version, checksum, tail, 0) {
            return Some(found);
        }
        rest = tail;
    }
    None
}

/// Whether `branch` is a scalar split STL member (`TBranchElement` with `fType == 0`,
/// `fStreamerType == 300`, no sub-branches, single `TLeafElement` with `element_type == 300`,
/// `len == 1`, `count.is_none()`).
pub(crate) fn is_split_stl_candidate(branch: &Branch) -> bool {
    if branch.kind != "TBranchElement"
        || branch.element_type != 0
        || branch.streamer_type != types::STL
        || !branch.branches.is_empty()
        || branch.class_name.is_empty()
    {
        return false;
    }
    let [leaf] = branch.leaves.as_slice() else {
        return false;
    };
    leaf.class == "TLeafElement"
        && leaf.element_type == types::STL
        && leaf.len == 1
        && leaf.count.is_none()
}

/// Resolve the `StreamerElement` describing a split `TBranchElement` member.
pub(crate) fn resolve_branch_element<'a>(
    infos: &'a [StreamerInfo],
    branch: &Branch,
) -> Option<&'a StreamerElement> {
    if branch.class_name.is_empty() {
        return None;
    }
    let ver = Some(branch.class_version);
    let sum = (branch.checksum != 0).then_some(branch.checksum);
    let bname = strip_array_dims(&branch.name);
    find_member_element(infos, &branch.class_name, ver, sum, bname).or_else(|| {
        branch.leaves.first().and_then(|l| {
            find_member_element(
                infos,
                &branch.class_name,
                ver,
                sum,
                strip_array_dims(&l.name),
            )
        })
    })
}

/// If `branch` is a split `std::string` member (`fStreamerType == 300` whose `StreamerElement` is
/// `TStreamerSTLstring` / `stl_type == 365`), returns `true`.
pub(crate) fn split_stl_is_string(branch: &Branch, infos: &[StreamerInfo]) -> bool {
    if !is_split_stl_candidate(branch) {
        return false;
    }
    let Some(el) = resolve_branch_element(infos, branch) else {
        return false;
    };
    el.kind == ElementKind::StlString || el.stl.is_some_and(|(st, _)| st == types::STL_STRING)
}

/// If `branch` is a split `std::vector<T>` member of a basic numeric type `T`, returns `Some(Kind)`.
pub(crate) fn split_stl_vector_kind(branch: &Branch, infos: &[StreamerInfo]) -> Option<Kind> {
    if !is_split_stl_candidate(branch) {
        return None;
    }
    let el = resolve_branch_element(infos, branch)?;
    if el.kind != ElementKind::Stl || el.stl.is_none_or(|(st, _)| st != stl::VECTOR) {
        return None;
    }
    let inner = vector_element(&el.type_name)?;
    basic(inner)
}

/// If `branch` is a split `std::vector<std::string>` / `std::vector<TString>` member, returns `Some(&type_name)`.
pub(crate) fn split_stl_string_vector<'a>(
    branch: &Branch,
    infos: &'a [StreamerInfo],
) -> Option<&'a str> {
    if !is_split_stl_candidate(branch) {
        return None;
    }
    let el = resolve_branch_element(infos, branch)?;
    if el.kind != ElementKind::Stl || el.stl.is_none_or(|(st, _)| st != stl::VECTOR) {
        return None;
    }
    let inner = vector_element(&el.type_name)?;
    is_string_type_name(inner).then_some(el.type_name.as_str())
}

/// Resolve the [`FloatPack`] wire encoding for a `Float16_t` or `Double32_t` branch, consulting
/// the leaf/branch title (for `TLeafF16`/`TLeafD32`) or the file's `TStreamerInfo` table (for
/// split `TLeafElement` members). Returns `Ok(None)` for ordinary non-packed branches.
pub(crate) fn resolve_float_pack<S: ByteSource>(
    file: &RootFile<S>,
    branch: &Branch,
) -> Result<Option<FloatPack>> {
    let Some(is_float16) = packed_float_kind(branch) else {
        return Ok(None);
    };
    let leaf = &branch.leaves[0];
    if leaf.class == "TLeafF16" || leaf.class == "TLeafD32" {
        let title = leaf_range_title(&leaf.title, is_float16)
            .or_else(|| leaf_range_title(&branch.title, is_float16))
            .unwrap_or("");
        return Ok(Some(FloatPack::from_title(title, is_float16)?));
    }
    let mut found: Option<String> = None;
    if !branch.class_name.is_empty() {
        let table = file.streamer_table()?;
        let ver = Some(branch.class_version);
        let sum = (branch.checksum != 0).then_some(branch.checksum);
        let bname = strip_array_dims(&branch.name);
        let lname = strip_array_dims(&leaf.name);
        if let Some(t) = table
            .member_title(&branch.class_name, ver, sum, bname)
            .or_else(|| table.member_title(&branch.class_name, ver, sum, lname))
        {
            found = Some(t.to_string());
        } else if let Ok(infos) = file.streamer_infos() {
            if let Some(el) = resolve_branch_element(&infos, branch) {
                found = Some(el.title.clone());
            }
        }
    }
    let Some(title) = found.as_deref() else {
        return Err(Error::Unsupported(format!(
            "branch {}: compressed float streamer element not found for class {:?}",
            branch.name, branch.class_name
        )));
    };
    Ok(Some(FloatPack::from_title(title, is_float16)?))
}

/// One integer scalar entry of a branch of type `kind`: any integer width and signedness, or an integral float or
/// double (an event number stored as a double is read as that number, never as its bit pattern). A fraction, a
/// negative value, or an entry that is not exactly one value is an error, saying why.
fn integer_value(kind: Kind, bytes: &[u8]) -> std::result::Result<u64, String> {
    if bytes.len() != kind.size() {
        return Err(format!(
            "an entry of {} bytes is not one number per entry",
            bytes.len()
        ));
    }
    let mut a = [0u8; 8];
    a[8 - bytes.len()..].copy_from_slice(bytes);
    let unsigned = u64::from_be_bytes(a);
    let signed = |bits: u32| -> std::result::Result<u64, String> {
        let value = (unsigned << (64 - bits)) as i64 >> (64 - bits);
        u64::try_from(value).map_err(|_| format!("{value} is not an integer of 0 or more"))
    };
    let float = |value: f64| -> std::result::Result<u64, String> {
        if value.fract() != 0.0 || !value.is_finite() {
            Err(format!("{value} is not an integer"))
        } else if !(0.0..18_446_744_073_709_551_616.0).contains(&value) {
            Err(format!(
                "{value} is not an integer of 0 or more that fits 64 bits"
            ))
        } else {
            Ok(value as u64)
        }
    };
    match kind {
        Kind::Bool | Kind::U8 | Kind::U16 | Kind::U32 | Kind::U64 => Ok(unsigned),
        Kind::I8 => signed(8),
        Kind::I16 => signed(16),
        Kind::I32 => signed(32),
        Kind::I64 => signed(64),
        Kind::F32 => float(f32::from_bits(unsigned as u32) as f64),
        Kind::F64 => float(f64::from_bits(unsigned)),
    }
}

/// One integer scalar entry of `branch` (`integer_value`), read as the branch's type says.
pub fn integer(branch: &Branch, bytes: &[u8]) -> Result<u64> {
    if layout(branch) == Layout::Vector {
        return Err(refused(branch, "a vector, not one number per entry".into()));
    }
    if packed_float_kind(branch).is_some() {
        return Err(refused(
            branch,
            "compressed float leaf cannot be decoded as an integer".into(),
        ));
    }
    integer_value(Kind::of(branch)?, bytes).map_err(|why| refused(branch, why))
}

/// A custom ntuple's event number: as `integer`, except that an `Int_t` that wrapped negative (an event number above
/// 2^31 in a signed 32-bit column) is its unsigned 32-bit value. Other types keep `integer`'s refusal of a negative
/// value: a 64-bit column does not wrap, so -1 there is a placeholder, not an event number.
pub fn event_number(branch: &Branch, bytes: &[u8]) -> Result<u64> {
    if layout(branch) == Layout::Vector
        || packed_float_kind(branch).is_some()
        || Kind::of(branch)? != Kind::I32
    {
        return integer(branch, bytes);
    }
    integer_value(Kind::U32, bytes).map_err(|why| refused(branch, why))
}

/// What one branch holds, for choosing branches (the ntuple mapping editor).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchInfo {
    /// The name `Tree::branch` finds it by: its own name, or its `parent/.../name` path when that name finds another
    /// branch (a member `x` of a split object `a` beside a top-level `x` is `a/x`).
    pub path: String,
    /// `float`, `uint32`, `float[3]`, `float[nJet]`, `float[n][3]`, `vector<double>`; for an unreadable branch its
    /// class (`vector<vector<float> >`, `string`) or `<class> member`.
    pub type_name: String,
    pub shape: Shape,
}

/// The shape of a branch's values per entry.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Shape {
    /// One value.
    Scalar,
    /// A variable number of values, `counter` giving the count: a counted leaf (`Jet_pt[nJet]`) or a member of a
    /// split collection (`mus.fE`, counted by the collection's top branch `mus`). `counter` is the counter's branch.
    Jagged { counter: String },
    /// `len` values per counted element, `counter` × `len` values in all: `xy[n][3]/F`, or a fixed-array member of a
    /// split collection (`coll.arr[3]`).
    JaggedFixed { counter: String, len: usize },
    /// A fixed number of values (`pv[3]/F`).
    Fixed(usize),
    /// An unsplit `std::vector` of this type (as many values as the vector holds).
    Vector(Kind),
    /// An unsplit nested `std::vector<...<T>...>` of depth `>= 2`.
    NestedVector { kind: Kind, depth: usize },
    /// A scalar string (`std::string`, `TString`, scalar split string member, or `TLeafC`).
    String,
    /// An unsplit `std::vector<std::string>` or `std::vector<TString>`.
    VectorString,
    /// An unsplit object of class `class`.
    Object { class: String },
    /// An unsplit `std::vector<class>` of objects.
    VectorObject { class: String },
    /// Not read, and why (naming the type).
    Unreadable { reason: String },
}

/// Every branch of `tree` (depth first, as `Tree::walk`) with its type and shape. Each `path` finds its own branch
/// through `Tree::branch`; a branch that no path can single out (a sibling of the same name comes first) is
/// `Unreadable`.
pub fn inventory(tree: &Tree) -> Vec<BranchInfo> {
    inventory_inner(tree, None)
}

/// Like [`inventory`], additionally consulting `infos` (`RootFile::streamer_infos`) to classify
/// split STL struct members (`std::string`, `std::vector<T>`, `std::vector<std::string>`).
pub fn inventory_with_streamers(tree: &Tree, infos: &[StreamerInfo]) -> Vec<BranchInfo> {
    inventory_inner(tree, Some(infos))
}

fn inventory_inner(tree: &Tree, infos: Option<&[StreamerInfo]>) -> Vec<BranchInfo> {
    let walk = tree.walk();
    // What `Tree::branch` finds for a bare name: a top-level branch of that name, else the first one depth first.
    let mut named = HashMap::new();
    for (i, &(depth, branch)) in walk.iter().enumerate() {
        if depth == 0 {
            named.entry(branch.name.as_str()).or_insert(i);
        }
    }
    for (i, (_, branch)) in walk.iter().enumerate() {
        named.entry(branch.name.as_str()).or_insert(i);
    }
    // Each branch's path and parent; a full path finds the first branch of that path in walk order.
    let mut paths = Vec::with_capacity(walk.len());
    let mut parent = Vec::with_capacity(walk.len());
    let mut first = HashMap::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut names: Vec<&str> = Vec::new();
    for (i, &(depth, branch)) in walk.iter().enumerate() {
        stack.truncate(depth);
        names.truncate(depth);
        parent.push(stack.last().copied());
        stack.push(i);
        names.push(&branch.name);
        let full = names.join("/");
        let found = *first.entry(full.clone()).or_insert(i);
        paths.push(if named.get(branch.name.as_str()) == Some(&i) {
            (branch.name.clone(), true)
        } else {
            (full, found == i)
        });
    }
    // Map each counter leaf to its owning branch: by exact buffer displacement `at` first (so sibling
    // split structs with identical counter leaf names never collide), falling back to leaf name.
    let mut counters_by_at = HashMap::new();
    let mut counters_by_name = HashMap::new();
    for (i, (_, branch)) in walk.iter().enumerate() {
        for leaf in &branch.leaves {
            if leaf.at != 0 {
                counters_by_at.entry(leaf.at).or_insert(i);
            }
            counters_by_name.entry(leaf.name.as_str()).or_insert(i);
        }
    }
    let mut out = Vec::with_capacity(walk.len());
    for (i, &(_, branch)) in walk.iter().enumerate() {
        let (path, unique) = paths[i].clone();
        // A member of a split TClonesArray (31) or STL collection (41): one value per element.
        let split_member =
            branch.kind == "TBranchElement" && matches!(branch.element_type, 31 | 41);
        let (type_name, shape) = match column(branch) {
            Err(reason) => {
                if let Some((kind, depth)) = nested_vector_info(branch) {
                    let type_name = format!(
                        "{}{}{}",
                        "vector<".repeat(depth),
                        kind.name(),
                        ">".repeat(depth)
                    );
                    (type_name, Shape::NestedVector { kind, depth })
                } else if crate::strings::is_tleafc(branch) {
                    ("TLeafC".to_string(), Shape::String)
                } else if crate::strings::is_scalar_string_object(branch) {
                    let type_name = if branch.streamer_type == -1 {
                        branch.class_name.clone()
                    } else if branch.streamer_type == 65 {
                        "TString".to_string()
                    } else {
                        "string".to_string()
                    };
                    (type_name, Shape::String)
                } else if crate::strings::is_string_vector(branch) {
                    (branch.class_name.clone(), Shape::VectorString)
                } else if infos.is_some_and(|st| split_stl_is_string(branch, st)) {
                    ("string".to_string(), Shape::String)
                } else if let Some(kind) = infos.and_then(|st| split_stl_vector_kind(branch, st)) {
                    (format!("vector<{}>", kind.name()), Shape::Vector(kind))
                } else if let Some(tname) = infos.and_then(|st| split_stl_string_vector(branch, st))
                {
                    (tname.to_string(), Shape::VectorString)
                } else if unsplit_object(branch)
                    && branch.branches.is_empty()
                    && !branch.class_name.trim().is_empty()
                {
                    let class = branch.class_name.trim();
                    if let Some(element) = vector_element(class) {
                        if vector_element(element).is_none() {
                            (
                                branch.class_name.clone(),
                                Shape::VectorObject {
                                    class: element.to_string(),
                                },
                            )
                        } else {
                            (branch.class_name.clone(), Shape::Unreadable { reason })
                        }
                    } else {
                        (
                            branch.class_name.clone(),
                            Shape::Object {
                                class: class.to_string(),
                            },
                        )
                    }
                } else {
                    // A member of a split object or collection (a basic or streamed member, not a whole object).
                    let type_name = if split_member
                        || (branch.kind == "TBranchElement" && branch.streamer_type != -1)
                    {
                        format!("{} member", branch.class_name)
                    } else if !branch.class_name.is_empty() {
                        branch.class_name.clone()
                    } else {
                        branch
                            .leaves
                            .iter()
                            .map(|l| l.class.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    };
                    (type_name, Shape::Unreadable { reason })
                }
            }
            Ok((kind, Layout::Vector)) => (format!("vector<{}>", kind.name()), Shape::Vector(kind)),
            Ok((kind, Layout::Plain)) => {
                let leaf = branch.leaves.first();
                // The path of the branch holding the counter leaf (`nJet` for uproot and NanoAOD, where leaf and branch
                // share the name; `mus` for the leaf `mus_` of a split TClonesArray), matched by exact leaf offset
                // first so sibling split structs with identical counter leaf names never collide; a split member
                // without one is counted by its collection.
                let counter = leaf
                    .and_then(|l| {
                        let idx = l
                            .leaf_count_at
                            .and_then(|at| counters_by_at.get(&at).copied())
                            .or_else(|| {
                                l.count
                                    .as_deref()
                                    .and_then(|name| counters_by_name.get(name).copied())
                            });
                        idx.map(|c| paths[c].0.clone()).or_else(|| l.count.clone())
                    })
                    .or_else(|| {
                        split_member
                            .then(|| parent[i].map(|p| paths[p].0.clone()))
                            .flatten()
                    });
                match (counter, leaf.map_or(1, |l| l.len.max(1) as usize)) {
                    (Some(counter), 1) => (
                        format!("{}[{counter}]", kind.name()),
                        Shape::Jagged { counter },
                    ),
                    (Some(counter), len) => (
                        format!("{}[{counter}][{len}]", kind.name()),
                        Shape::JaggedFixed { counter, len },
                    ),
                    (None, 1) => (kind.name().to_string(), Shape::Scalar),
                    (None, len) => (format!("{}[{len}]", kind.name()), Shape::Fixed(len)),
                }
            }
            Ok((_, _)) => (
                branch.class_name.clone(),
                Shape::Unreadable {
                    reason: "unexpected column layout".into(),
                },
            ),
        };
        let shape = if unique {
            shape
        } else {
            Shape::Unreadable {
                reason: format!("another branch comes first with the path {path}"),
            }
        };
        out.push(BranchInfo {
            path,
            type_name,
            shape,
        });
    }
    out
}

/// The signature of a tree's layout, identical for every file of one ntuple production: the lowercase hex sha256 of
/// the tree path, a newline, then the sorted `path:type` of its branches, each followed by a newline.
pub fn signature(tree_path: &str, inventory: &[BranchInfo]) -> String {
    let mut lines: Vec<String> = inventory
        .iter()
        .map(|b| format!("{}:{}\n", b.path, b.type_name))
        .collect();
    lines.sort();
    let mut hash = Sha256::new();
    hash.update(format!("{tree_path}\n"));
    for line in lines {
        hash.update(line);
    }
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// The elements of one entry of an STL member of a split collection (a `std::bitset<N>` or a `std::vector` of a
/// basic type inside, e.g., `std::vector<reco::GenParticle>`): a byte count and version, then for every element a
/// `u32` size and that many `item_bytes`-byte items, big-endian. One slice of items per element; an empty entry has
/// none. `reco::GenStatusFlags::flags_` (bitset<15>, one byte per bit) and `edm::RefVector` keys
/// (`mom.refVector_.keys_`, u32) are stored this way.
pub fn stl_items(bytes: &[u8], item_bytes: usize) -> Result<Vec<&[u8]>> {
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let mut c = Cursor::new(bytes, 0);
    let header = c.version()?;
    if header.end != Some(bytes.len()) {
        return Err(c.error(format!(
            "STL member entry of {} bytes has byte count ending at {:?}",
            bytes.len(),
            header.end
        )));
    }
    let mut out = Vec::new();
    while !c.at_end() {
        let n = c.u32()? as usize;
        if n.saturating_mul(item_bytes) > c.remaining() {
            return Err(c.error(format!(
                "STL member element claims {n} items in {} bytes",
                c.remaining()
            )));
        }
        out.push(c.bytes(n * item_bytes)?);
    }
    Ok(out)
}

/// A `std::bitset` element of `stl_items` (one byte per bit, bit 0 first) as a number.
pub fn bitset(item: &[u8]) -> u32 {
    item.iter()
        .take(32)
        .enumerate()
        .filter(|(_, b)| **b != 0)
        .fold(0, |bits, (i, _)| bits | 1 << i)
}

/// A `std::vector<unsigned int>` element of `stl_items`.
pub fn u32_items(item: &[u8]) -> Vec<u32> {
    item.chunks_exact(4)
        .map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

impl<S: ByteSource> RootFile<S> {
    /// Every value of one entry of a basic-type branch, compressed float (`Float16_t` / `Double32_t`),
    /// or `std::vector` of a basic type (unsplit or split struct member), as `f64` (exact for every
    /// type but 64-bit integers above 2^53; use `read_u64` for those).
    pub fn read_values(&self, branch: &Branch, entry: i64) -> Result<Vec<f64>> {
        let (kind, layout) = match column(branch) {
            Ok(col) => col,
            Err(why) => {
                if is_split_stl_candidate(branch) {
                    let infos = self.streamer_infos()?;
                    if let Some(kind) = split_stl_vector_kind(branch, &infos) {
                        let bytes = self.read_entry(branch, entry)?;
                        return vector_values(kind, &bytes);
                    }
                }
                return Err(refused(branch, why));
            }
        };
        let bytes = self.read_entry(branch, entry)?;
        if let Some(pack) = resolve_float_pack(self, branch)? {
            let width = pack.wire_size();
            if !bytes.len().is_multiple_of(width) {
                return Err(Error::format(
                    0,
                    format!(
                        "{} bytes are not a whole number of {width}-byte packed floats",
                        bytes.len()
                    ),
                ));
            }
            return bytes
                .chunks_exact(width)
                .map(|chunk| {
                    if kind == Kind::F32 {
                        pack.decode_f32(chunk).map(f64::from)
                    } else {
                        pack.decode_f64(chunk)
                    }
                })
                .collect();
        }
        match layout {
            Layout::Plain => values(kind, &bytes),
            Layout::Vector => vector_values(kind, &bytes),
            _ => Err(refused(
                branch,
                "not a flat or 1D vector numeric column".into(),
            )),
        }
    }

    /// One integer scalar entry (`run`, `luminosityBlock`, `event`), exactly: any integer type, or an integral float
    /// or double (`integer`).
    pub fn read_u64(&self, branch: &Branch, entry: i64) -> Result<u64> {
        integer(branch, &self.read_entry(branch, entry)?)
    }

    /// The event number of one entry of a custom ntuple, an `Int_t` that wrapped negative read unsigned
    /// (`event_number`).
    pub fn read_event_number(&self, branch: &Branch, entry: i64) -> Result<u64> {
        event_number(branch, &self.read_entry(branch, entry)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_big_endian_values() {
        assert_eq!(
            values(Kind::F32, &[0x3f, 0x80, 0, 0, 0xc0, 0, 0, 0]).unwrap(),
            vec![1.0, -2.0]
        );
        assert_eq!(
            values(Kind::I32, &[0xff, 0xff, 0xff, 0xfd]).unwrap(),
            vec![-3.0]
        );
        assert_eq!(values(Kind::U8, &[200, 1]).unwrap(), vec![200.0, 1.0]);
        assert_eq!(values(Kind::I8, &[0xff]).unwrap(), vec![-1.0]);
        assert_eq!(values(Kind::F64, &1.5f64.to_be_bytes()).unwrap(), vec![1.5]);
        assert!(values(Kind::F32, &[0, 0, 0]).is_err());
    }

    fn counted(body: &[u8]) -> Vec<u8> {
        let mut out = (0x4000_0000u32 | (body.len() as u32 + 2))
            .to_be_bytes()
            .to_vec();
        out.extend(9u16.to_be_bytes());
        out.extend(body);
        out
    }

    #[test]
    fn decodes_stl_members_of_split_collections() {
        // Two `reco::GenStatusFlags::flags_` (std::bitset<15>, one byte per bit): bits 0, 7, 13, then bit 12 only.
        let mut body = Vec::new();
        for bits in [&[0usize, 7, 13][..], &[12]] {
            body.extend(15u32.to_be_bytes());
            body.extend((0..15).map(|i| bits.contains(&i) as u8));
        }
        let entry = counted(&body);
        let items = stl_items(&entry, 1).unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(bitset(items[0]), (1 << 0) | (1 << 7) | (1 << 13));
        assert_eq!(bitset(items[1]), 1 << 12);
        // `edm::RefVector` keys (std::vector<unsigned int>): none, then [2, 3].
        let mut body = 0u32.to_be_bytes().to_vec();
        body.extend(2u32.to_be_bytes());
        body.extend([0, 0, 0, 2, 0, 0, 0, 3]);
        let entry = counted(&body);
        let items = stl_items(&entry, 4).unwrap();
        assert_eq!(
            items.iter().map(|i| u32_items(i)).collect::<Vec<_>>(),
            vec![vec![], vec![2, 3]]
        );
        // An empty entry holds no element; a byte count that disagrees with the entry, or a size past its end, fails.
        assert!(stl_items(&[], 4).unwrap().is_empty());
        let mut bad = counted(&body);
        bad.push(0);
        assert!(stl_items(&bad, 4).is_err());
        let mut short = counted(&body);
        short.truncate(short.len() - 4);
        assert!(stl_items(&short, 4).is_err());
    }

    /// One entry of an unsplit `std::vector<T>` branch: byte count, header version, length, items.
    fn vector_entry(version: u16, n: i32, items: &[u8]) -> Vec<u8> {
        let mut out = (0x4000_0000u32 | (6 + items.len()) as u32)
            .to_be_bytes()
            .to_vec();
        out.extend(version.to_be_bytes());
        out.extend(n.to_be_bytes());
        out.extend(items);
        out
    }

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn decodes_unsplit_vectors_of_every_basic_type() {
        fn be<const N: usize>(values: &[[u8; N]]) -> Vec<u8> {
            values.concat()
        }
        // ROOT 6.14 and 6.26 write header version 9, ROOT 6.38 version 10: both decode the same.
        for version in [9u16, 10] {
            let cases: Vec<(Kind, i32, Vec<u8>, Vec<f64>)> = vec![
                (
                    Kind::F64,
                    2,
                    be(&[
                        140.5397969876622f64.to_be_bytes(),
                        20.002166309670425f64.to_be_bytes(),
                    ]),
                    vec![140.5397969876622, 20.002166309670425],
                ),
                (
                    Kind::F32,
                    2,
                    be(&[30.5f32.to_be_bytes(), (-1.25f32).to_be_bytes()]),
                    vec![30.5, -1.25],
                ),
                (
                    Kind::I32,
                    2,
                    be(&[(-1i32).to_be_bytes(), 1i32.to_be_bytes()]),
                    vec![-1.0, 1.0],
                ),
                (
                    Kind::U32,
                    1,
                    be(&[4_000_000_001u32.to_be_bytes()]),
                    vec![4_000_000_001.0],
                ),
                (
                    Kind::I16,
                    2,
                    be(&[(-301i16).to_be_bytes(), 7i16.to_be_bytes()]),
                    vec![-301.0, 7.0],
                ),
                (Kind::U16, 1, be(&[65001u16.to_be_bytes()]), vec![65001.0]),
                (
                    Kind::I64,
                    1,
                    be(&[(-5_000_000_001i64).to_be_bytes()]),
                    vec![-5_000_000_001.0],
                ),
                (
                    Kind::U64,
                    1,
                    be(&[((1u64 << 40) + 1).to_be_bytes()]),
                    vec![1_099_511_627_777.0],
                ),
                (Kind::I8, 2, vec![0xfb, b'A'], vec![-5.0, 65.0]),
                (Kind::U8, 2, vec![200, 1], vec![200.0, 1.0]),
                // std::vector<bool>: one byte per element.
                (Kind::Bool, 3, vec![1, 0, 1], vec![1.0, 0.0, 1.0]),
            ];
            for (kind, n, items, expected) in cases {
                assert_eq!(
                    vector_values(kind, &vector_entry(version, n, &items)).unwrap(),
                    expected,
                    "{kind:?} v{version}"
                );
                // An empty vector is a header and a zero length.
                assert_eq!(
                    vector_values(kind, &vector_entry(version, 0, &[])).unwrap(),
                    Vec::<f64>::new(),
                    "{kind:?} v{version}"
                );
            }
        }
        // Real entries: vector-style.root (ROOT 6.14) JetPt and MuonTight entry 0, tests/vectors/stl_vectors.root
        // (ROOT 6.38) jet_pt entry 3.
        assert_eq!(
            vector_values(
                Kind::F32,
                &hex("400000120009000000034282a000419fc00041836000")
            )
            .unwrap(),
            vec![65.3125, 19.96875, 16.421875]
        );
        assert_eq!(
            vector_values(Kind::Bool, &hex("400000080009000000020100")).unwrap(),
            vec![1.0, 0.0]
        );
        assert_eq!(
            vector_values(
                Kind::F32,
                &hex("40000012000a0000000341f4000041fc000042020000")
            )
            .unwrap(),
            vec![30.5, 31.5, 32.5]
        );
    }

    #[test]
    fn refuses_a_vector_whose_byte_count_disagrees() {
        let items = [0, 0, 0, 1, 0, 0, 0, 2];
        let good = vector_entry(9, 2, &items);
        assert_eq!(vector_values(Kind::I32, &good).unwrap(), vec![1.0, 2.0]);
        // The byte count one too large or too small for the entry.
        for delta in [1i32, -1] {
            let mut bad = good.clone();
            let count = (u32::from_be_bytes(bad[..4].try_into().unwrap()) as i32 + delta) as u32;
            bad[..4].copy_from_slice(&count.to_be_bytes());
            let error = vector_values(Kind::I32, &bad).unwrap_err().to_string();
            assert!(error.contains("byte count"), "{error}");
        }
        // A length that the byte count does not hold, a trailing byte, a truncated entry, a negative length.
        assert!(vector_values(Kind::I32, &vector_entry(9, 3, &items)).is_err());
        assert!(vector_values(Kind::I32, &vector_entry(9, 1, &items)).is_err());
        let mut trailing = good.clone();
        trailing.push(0);
        assert!(vector_values(Kind::I32, &trailing).is_err());
        assert!(vector_values(Kind::I32, &good[..good.len() - 1]).is_err());
        assert!(vector_values(Kind::I32, &vector_entry(9, -1, &[])).is_err());
        // The item size decides: two i32 are not two f64.
        assert!(vector_values(Kind::F64, &good).is_err());
        // No byte-count flag, or no header at all.
        let mut unflagged = good.clone();
        unflagged[0] &= !0x40;
        assert!(vector_values(Kind::I32, &unflagged).is_err());
        assert!(vector_values(Kind::I32, &[]).is_err());
    }

    /// A branch as the tree parser returns it: `kind` TBranch or TBranchElement, the element's class, `fType`,
    /// `fStreamerType`, and one leaf `(class, TLeafElement type)`.
    fn branch(
        kind: &str,
        class: &str,
        element_type: i32,
        streamer_type: i32,
        leaf: (&str, i32),
    ) -> Branch {
        let mut b = crate::tree::Tree::with_branches("t", &["b"])
            .branches
            .remove(0);
        b.kind = kind.into();
        b.class_name = class.into();
        b.element_type = element_type;
        b.streamer_type = streamer_type;
        b.leaves = vec![crate::tree::Leaf {
            name: "b".into(),
            title: String::new(),
            class: leaf.0.into(),
            len: 1,
            offset: 0,
            unsigned: false,
            element_type: leaf.1,
            count: None,
            at: 0,
            leaf_count_at: None,
        }];
        b
    }

    fn vector(class: &str) -> Branch {
        branch("TBranchElement", class, 0, -1, ("TLeafElement", -1))
    }

    #[test]
    fn vectors_are_classified_by_their_class_name() {
        let kinds = [
            ("vector<float>", Kind::F32),
            ("vector<double>", Kind::F64),
            ("vector<int>", Kind::I32),
            ("vector<unsigned int>", Kind::U32),
            ("vector<bool>", Kind::Bool),
            ("vector<short>", Kind::I16),
            ("vector<unsigned short>", Kind::U16),
            ("vector<Long64_t>", Kind::I64),
            ("vector<long long>", Kind::I64),
            ("vector<long>", Kind::I64),
            ("vector<ULong64_t>", Kind::U64),
            ("vector<unsigned long>", Kind::U64),
            ("vector<char>", Kind::I8),
            ("vector<unsigned char>", Kind::U8),
            ("std::vector<float>", Kind::F32),
            ("vector<Float_t>", Kind::F32),
        ];
        for (class, kind) in kinds {
            let b = vector(class);
            assert_eq!(Kind::of(&b).unwrap(), kind, "{class}");
            assert_eq!(layout(&b), Layout::Vector, "{class}");
        }
        // Everything else that needs a streamer stays refused, naming its type.
        for (class, why) in [
            (
                "vector<vector<float> >",
                "vector<vector<float> >: nested vectors are not read",
            ),
            ("vector<string>", "vector<string>: strings are not read"),
            (
                "vector<TLorentzVector>",
                "vector<TLorentzVector>: vectors of objects are not read",
            ),
            (
                "TLorentzVector",
                "TLorentzVector: objects are not read, only numbers",
            ),
        ] {
            assert_eq!(
                Kind::of(&vector(class)).unwrap_err().to_string(),
                format!("unsupported ROOT layout: branch b: {why}"),
                "{class}"
            );
        }
        let string = branch("TBranchElement", "string", -1, -1, ("TLeafElement", -1));
        assert_eq!(
            Kind::of(&string).unwrap_err().to_string(),
            "unsupported ROOT layout: branch b: string: strings are not read"
        );
        // The top branch of a split TClonesArray (fType 3) or STL collection (4) holds the element count.
        for element_type in [3, 4] {
            let top = branch(
                "TBranchElement",
                "TClonesArray",
                element_type,
                -1,
                ("TLeafElement", -1),
            );
            assert_eq!(
                (Kind::of(&top).unwrap(), layout(&top)),
                (Kind::I32, Layout::Plain)
            );
        }
        // Flat leaves and members of split collections are unchanged.
        assert_eq!(
            Kind::of(&branch("TBranch", "", 0, -1, ("TLeafF", -1))).unwrap(),
            Kind::F32
        );
        let member = branch(
            "TBranchElement",
            "TLorentzVector",
            31,
            8,
            ("TLeafElement", 8),
        );
        assert_eq!(
            (Kind::of(&member).unwrap(), layout(&member)),
            (Kind::F64, Layout::Plain)
        );
        let object_member = branch(
            "TBranchElement",
            "TLorentzVector",
            31,
            61,
            ("TLeafElement", 61),
        );
        assert_eq!(
            Kind::of(&object_member).unwrap_err().to_string(),
            "unsupported ROOT layout: branch b: streamer type 61 (an object) is not a basic type"
        );
        // Layout & Shape classification for non-flat branches
        assert_eq!(
            layout(&vector("vector<vector<float> >")),
            Layout::NestedVector { depth: 2 }
        );
        assert_eq!(layout(&vector("vector<string>")), Layout::VectorString);
        assert_eq!(layout(&vector("vector<TString>")), Layout::VectorString);
        assert_eq!(
            layout(&vector("vector<TLorentzVector>")),
            Layout::VectorObject
        );
        assert_eq!(layout(&vector("TLorentzVector")), Layout::Object);
        assert_eq!(layout(&string), Layout::String);
        assert_eq!(
            layout(&branch("TBranch", "", 0, -1, ("TLeafC", -1))),
            Layout::CString
        );
        // Float16_t and Double32_t leaves
        assert_eq!(
            Kind::of(&branch("TBranch", "", 0, -1, ("TLeafF16", -1))).unwrap(),
            Kind::F32
        );
        assert_eq!(
            Kind::of(&branch("TBranch", "", 0, -1, ("TLeafD32", -1))).unwrap(),
            Kind::F64
        );
        assert_eq!(
            Kind::of(&branch("TBranchElement", "S", 0, 19, ("TLeafElement", 19))).unwrap(),
            Kind::F32
        );
        assert_eq!(
            Kind::of(&branch("TBranchElement", "S", 0, 39, ("TLeafElement", 39))).unwrap(),
            Kind::F32
        );
        assert_eq!(
            Kind::of(&branch("TBranchElement", "S", 0, 9, ("TLeafElement", 9))).unwrap(),
            Kind::F64
        );
        assert_eq!(
            Kind::of(&branch("TBranchElement", "S", 0, 29, ("TLeafElement", 29))).unwrap(),
            Kind::F64
        );
        // Inventory Shape variants for objects, strings, and nested vectors
        let mut tree = crate::tree::Tree::with_branches("t", &[]);
        let mut obj = vector("TLorentzVector");
        obj.name = "p4".into();
        let mut vobj = vector("vector<TLorentzVector>");
        vobj.name = "jets".into();
        let mut vv = vector("vector<vector<double> >");
        vv.name = "mat".into();
        tree.branches = vec![obj, vobj, vv];
        let inv = inventory(&tree);
        assert_eq!(
            inv[0].shape,
            Shape::Object {
                class: "TLorentzVector".into()
            }
        );
        assert_eq!(
            inv[1].shape,
            Shape::VectorObject {
                class: "TLorentzVector".into()
            }
        );
        assert_eq!(
            inv[2].shape,
            Shape::NestedVector {
                kind: Kind::F64,
                depth: 2
            }
        );
    }

    #[test]
    fn integers_of_any_width_and_integral_floats() {
        assert_eq!(
            integer_value(Kind::U32, &316877u32.to_be_bytes()),
            Ok(316877)
        );
        assert_eq!(
            integer_value(Kind::I32, &315322i32.to_be_bytes()),
            Ok(315322)
        );
        assert_eq!(integer_value(Kind::I16, &30i16.to_be_bytes()), Ok(30));
        assert_eq!(integer_value(Kind::U16, &65001u16.to_be_bytes()), Ok(65001));
        assert_eq!(integer_value(Kind::I8, &[127]), Ok(127));
        assert_eq!(integer_value(Kind::U8, &[200]), Ok(200));
        assert_eq!(integer_value(Kind::Bool, &[1]), Ok(1));
        assert_eq!(
            integer_value(Kind::I64, &102439165i64.to_be_bytes()),
            Ok(102439165)
        );
        assert_eq!(
            integer_value(Kind::U64, &u64::MAX.to_be_bytes()),
            Ok(u64::MAX)
        );
        // An event number stored as a double or float is read as that number, not as its bit pattern.
        assert_eq!(
            integer_value(Kind::F64, &553313218.0f64.to_be_bytes()),
            Ok(553313218)
        );
        assert_eq!(integer_value(Kind::F32, &368.0f32.to_be_bytes()), Ok(368));
        // Not an integer: a fraction, a negative value, NaN, too large; or not one value.
        for (kind, bytes) in [
            (Kind::F64, 0.5f64.to_be_bytes().to_vec()),
            (Kind::F32, 2.25f32.to_be_bytes().to_vec()),
            (Kind::I32, (-1i32).to_be_bytes().to_vec()),
            (Kind::I8, vec![0x80]),
            (Kind::F64, f64::NAN.to_be_bytes().to_vec()),
            (Kind::F64, 1e20f64.to_be_bytes().to_vec()),
            (Kind::F64, 7u32.to_be_bytes().to_vec()),
            (Kind::U32, vec![0, 0, 0, 1, 0, 0, 0, 2]),
        ] {
            assert!(integer_value(kind, &bytes).is_err(), "{kind:?} {bytes:?}");
        }
        assert!(integer_value(Kind::F64, &0.5f64.to_be_bytes())
            .unwrap_err()
            .contains("0.5 is not an integer"));
        // A vector is not a scalar, whatever its length.
        let mut b = vector("vector<int>");
        b.name = "PDGID_lep".into();
        assert_eq!(
            integer(&b, &vector_entry(9, 1, &11i32.to_be_bytes()))
                .unwrap_err()
                .to_string(),
            "unsupported ROOT layout: branch PDGID_lep: a vector, not one number per entry"
        );
    }

    /// A custom ntuple's event number above 2^31 in an `Int_t` column wrapped negative: it is read as its unsigned
    /// 32-bit value; everything else as `integer` reads it (a negative value of another type is refused).
    #[test]
    fn wrapped_event_numbers_are_read_unsigned() {
        let leaf = |class: &str| branch("TBranch", "", 0, -1, (class, -1));
        let int = leaf("TLeafI");
        let wrapped = (3_000_000_000u32 as i32).to_be_bytes();
        assert_eq!(event_number(&int, &wrapped).unwrap(), 3_000_000_000);
        assert!(integer(&int, &wrapped).is_err());
        assert_eq!(
            event_number(&int, &553313218i32.to_be_bytes()).unwrap(),
            553313218
        );
        assert_eq!(
            event_number(&leaf("TLeafL"), &3_000_000_000i64.to_be_bytes()).unwrap(),
            3_000_000_000
        );
        assert_eq!(
            event_number(&leaf("TLeafL"), &(-1i64).to_be_bytes())
                .unwrap_err()
                .to_string(),
            "unsupported ROOT layout: branch b: -1 is not an integer of 0 or more"
        );
        assert!(
            event_number(&leaf("TLeafS"), &(-1i16).to_be_bytes()).is_err(),
            "only Int_t wraps"
        );
        assert_eq!(
            event_number(&leaf("TLeafD"), &368.0f64.to_be_bytes()).unwrap(),
            368
        );
        assert!(
            event_number(&leaf("TLeafD"), &(-1.0f64).to_be_bytes()).is_err(),
            "a negative double is no event number"
        );
        assert!(
            event_number(&int, &[0, 0, 0, 1, 0, 0, 0, 2]).is_err(),
            "not one number"
        );
        assert!(event_number(
            &vector("vector<int>"),
            &vector_entry(9, 1, &11i32.to_be_bytes())
        )
        .is_err());
    }

    #[test]
    fn signatures_are_stable_and_ignore_order() {
        let rows = vec![
            BranchInfo {
                path: "PT_jet".into(),
                type_name: "vector<double>".into(),
                shape: Shape::Vector(Kind::F64),
            },
            BranchInfo {
                path: "MET".into(),
                type_name: "double".into(),
                shape: Shape::Scalar,
            },
        ];
        let reversed: Vec<BranchInfo> = rows.iter().rev().cloned().collect();
        let a = signature("KUAnalysis", &rows);
        assert_eq!(a, signature("KUAnalysis", &reversed));
        assert_eq!(a.len(), 64);
        assert!(a
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        // sha256("KUAnalysis\nMET:double\nPT_jet:vector<double>\n")
        assert_eq!(
            a,
            "fc48d62e393727ceb030f736e52c60ba91683ebbc332f55dc9619f7aec7d2a56"
        );
        assert_ne!(a, signature("dir/KUAnalysis", &rows));
        let mut retyped = rows.clone();
        retyped[1].type_name = "float".into();
        assert_ne!(a, signature("KUAnalysis", &retyped));
    }

    #[test]
    fn tleafg_supports_signed_and_unsigned_64bit_integers() {
        let mut signed = branch("TBranch", "", 0, -1, ("TLeafG", -1));
        assert_eq!(
            (Kind::of(&signed).unwrap(), layout(&signed)),
            (Kind::I64, Layout::Plain)
        );
        assert_eq!(
            values(
                Kind::of(&signed).unwrap(),
                &(-5_000_000_000i64).to_be_bytes()
            )
            .unwrap(),
            vec![-5_000_000_000.0]
        );
        assert!(integer(&signed, &(-5_000_000_000i64).to_be_bytes()).is_err());
        assert_eq!(
            integer(&signed, &5_000_000_000i64.to_be_bytes()).unwrap(),
            5_000_000_000
        );

        signed.leaves[0].unsigned = true;
        assert_eq!(
            (Kind::of(&signed).unwrap(), layout(&signed)),
            (Kind::U64, Layout::Plain)
        );
        assert_eq!(integer(&signed, &u64::MAX.to_be_bytes()).unwrap(), u64::MAX);
    }

    #[test]
    fn kbits_and_koffsetp_are_refused_safely() {
        // fType == 15 (kBits) and 35 (kOffsetL + kBits) can append a 2-byte pidf when kIsReferenced is set.
        for code in [15, 35] {
            let b = branch("TBranchElement", "TObject", 0, code, ("TLeafElement", code));
            let err = Kind::of(&b).unwrap_err().to_string();
            assert!(err.contains("TObject::fBits"), "code {code}: {err}");
        }
        // kOffsetP + kFloat (45): T* //[n] has a 1-byte isPresent prefix before elements.
        let ptr = branch("TBranchElement", "S", 0, 45, ("TLeafElement", 45));
        let err = Kind::of(&ptr).unwrap_err().to_string();
        assert!(err.contains("isPresent"), "{err}");
    }

    #[test]
    fn sibling_split_structs_with_same_counter_leaf_name_do_not_collide() {
        // Two sibling split structs `a` and `b`, each holding counter leaf `n` (at distinct buffer
        // displacements 1000 and 2000) and counted leaf `vals` referencing its own struct's `n`.
        let make_struct = |parent_name: &str, n_at: u64, v_at: u64| -> Branch {
            let mut parent = branch("TBranchElement", "S", 0, -1, ("TLeafElement", -1));
            parent.name = parent_name.into();
            let mut b_n = branch("TBranchElement", "S", 0, 6, ("TLeafElement", 6));
            b_n.name = "n".into();
            b_n.leaves[0].name = "n".into();
            b_n.leaves[0].at = n_at;
            let mut b_v = branch("TBranchElement", "S", 0, 5, ("TLeafElement", 5));
            b_v.name = "vals".into();
            b_v.leaves[0].name = "vals".into();
            b_v.leaves[0].at = v_at;
            b_v.leaves[0].count = Some("n".into());
            b_v.leaves[0].leaf_count_at = Some(n_at);
            parent.branches = vec![b_n, b_v];
            parent
        };
        let mut tree = crate::tree::Tree::with_branches("T", &[]);
        tree.branches = vec![make_struct("a", 1000, 1100), make_struct("b", 2000, 2100)];
        let inv = inventory(&tree);
        // `a/n` gets bare path `"n"`, `b/n` gets disambiguated `"b/n"`.
        // `a/vals` (bare `"vals"`) must point to `"n"`, while `b/vals` MUST point to `"b/n"` (not `"n"`!).
        let a_vals = inv.iter().find(|b| b.path == "vals").unwrap();
        let b_vals = inv.iter().find(|b| b.path == "b/vals").unwrap();
        assert_eq!(
            a_vals.shape,
            Shape::Jagged {
                counter: "n".into()
            }
        );
        assert_eq!(
            b_vals.shape,
            Shape::Jagged {
                counter: "b/n".into()
            }
        );
    }

    #[test]
    fn inventory_with_streamers_and_recursive_member_element_lookup() {
        let mk_el = |kind, name: &str, code, tname: &str, title: &str, stl_info| StreamerElement {
            kind,
            name: name.into(),
            title: title.into(),
            type_code: code,
            type_name: tname.into(),
            size: 0,
            array_length: 0,
            array_dim: 0,
            max_index: [0; 5],
            counter: None,
            base_version: Some(1),
            stl: stl_info,
        };
        let infos = vec![
            StreamerInfo {
                class: "Base".into(),
                version: 1,
                checksum: 11,
                elements: vec![mk_el(
                    ElementKind::BasicType,
                    "base_d32",
                    types::DOUBLE32,
                    "Double32_t",
                    "[-5, 5, 16]",
                    None,
                )],
            },
            StreamerInfo {
                class: "Inner".into(),
                version: 1,
                checksum: 22,
                elements: vec![mk_el(
                    ElementKind::BasicType,
                    "inner_f16",
                    types::FLOAT16,
                    "Float16_t",
                    "[0, 100, 12]",
                    None,
                )],
            },
            StreamerInfo {
                class: "Derived".into(),
                version: 1,
                checksum: 33,
                elements: vec![
                    mk_el(ElementKind::Base, "Base", types::BASE, "BASE", "", None),
                    mk_el(ElementKind::ObjectAny, "sub", types::ANY, "Inner", "", None),
                    mk_el(
                        ElementKind::StlString,
                        "s",
                        types::STL,
                        "string",
                        "",
                        Some((types::STL_STRING, types::STL_STRING)),
                    ),
                    mk_el(
                        ElementKind::Stl,
                        "vf",
                        types::STL,
                        "vector<float>",
                        "",
                        Some((stl::VECTOR, types::FLOAT)),
                    ),
                    mk_el(
                        ElementKind::Stl,
                        "vs",
                        types::STL,
                        "vector<string>",
                        "",
                        Some((stl::VECTOR, types::STL_STRING)),
                    ),
                    mk_el(
                        ElementKind::Stl,
                        "mp",
                        types::STL,
                        "map<int,int>",
                        "",
                        Some((stl::MAP, types::INT)),
                    ),
                ],
            },
            // Cyclic StreamerInfo to verify recursion depth cap never overflows the stack
            StreamerInfo {
                class: "Cycle".into(),
                version: 1,
                checksum: 44,
                elements: vec![mk_el(
                    ElementKind::Base,
                    "Cycle",
                    types::BASE,
                    "BASE",
                    "",
                    None,
                )],
            },
        ];

        // Recursive lookup finds base-class member, embedded-struct member, and terminates on cycles
        assert_eq!(
            find_member_element(&infos, "Derived", Some(1), Some(33), "base_d32")
                .unwrap()
                .title,
            "[-5, 5, 16]"
        );
        assert_eq!(
            find_member_element(&infos, "Derived", Some(1), Some(33), "sub.inner_f16")
                .unwrap()
                .title,
            "[0, 100, 12]"
        );
        assert_eq!(
            find_member_element(&infos, "Derived", Some(1), Some(33), "parent.sub.inner_f16")
                .unwrap()
                .title,
            "[0, 100, 12]"
        );
        assert!(find_member_element(&infos, "Cycle", Some(1), Some(44), "missing").is_none());

        // Inventory with streamers classifies split STL members cleanly while bare inventory stays conservative
        let mk_stl = |name: &str| {
            let mut b = branch(
                "TBranchElement",
                "Derived",
                0,
                types::STL,
                ("TLeafElement", types::STL),
            );
            b.name = name.into();
            b.leaves[0].name = name.into();
            b.class_version = 1;
            b.checksum = 33;
            b
        };
        let mut tree = crate::tree::Tree::with_branches("T", &[]);
        tree.branches = vec![mk_stl("s"), mk_stl("vf"), mk_stl("vs"), mk_stl("mp")];

        let bare = inventory(&tree);
        assert!(bare
            .iter()
            .all(|b| matches!(b.shape, Shape::Unreadable { .. })));

        let rich = inventory_with_streamers(&tree, &infos);
        assert_eq!(rich[0].shape, Shape::String);
        assert_eq!(rich[1].shape, Shape::Vector(Kind::F32));
        assert_eq!(rich[2].shape, Shape::VectorString);
        assert!(matches!(rich[3].shape, Shape::Unreadable { .. }));
    }

    #[test]
    fn resolve_float_pack_refuses_split_tleaf_element_missing_from_streamer_table() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/tree_v05.root");
        let file = RootFile::open(crate::source::LocalFile::open(path).unwrap()).unwrap();
        let mut missing = branch(
            "TBranchElement",
            "NonExistentClass",
            0,
            types::DOUBLE32,
            ("TLeafElement", types::DOUBLE32),
        );
        missing.name = "x".into();
        missing.leaves[0].name = "x".into();
        let err = resolve_float_pack(&file, &missing).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref m) if m.contains("NonExistentClass")),
            "{err:?}"
        );
    }
}
