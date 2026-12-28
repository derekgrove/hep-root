//! One field (or several fields) over a range of entries. Each cluster is read on its own, in
//! cluster-local element indices (index and switch columns count from the start of their cluster).
//! Pages are discovered level by level within each cluster, fetched in one coalesced read per
//! nesting level (two when pages span chunked multi-key blobs), decompressed in parallel, and
//! decoded directly to native element width without 8-byte widening.
//!
//! One-shot reads ([`RootFile::read_field`], [`RootFile::read_fields`]) process clusters one at a
//! time and drop each cluster's decoded pages immediately after appending to the output, bounding
//! peak working memory to the output plus a single cluster. Persistent sequential batch reads
//! ([`FieldReader`], [`RNTupleBatches`]) retain the active cluster's decoded pages across batch
//! calls so every page is fetched, verified, inflated, and decoded once.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::iter::FusedIterator;
use std::sync::Arc;

use super::column::{
    append_decoded_slice, compatible, decode_page, packed_len, ColumnType, DecodedPage,
};
use super::format::xxh3;
use super::{
    inflate, read_blobs, representations, BlobBytes, Field, RNTuple, Structure, MAX_ZEROS_PER_READ,
};
use crate::bulk::Values;
use crate::columns::Kind;
use crate::error::{Error, Result};
use crate::file::RootFile;
use crate::members::{parse_object, StreamedObject, StreamerTable};
use crate::source::ByteSource;
use crate::streamer_info::StreamerInfo;

/// The values of a field over a range of entries (`RootFile::read_field`). Offsets start at 0 and hold one more
/// element than there are values: value `i` holds items `offsets[i]..offsets[i + 1]`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum FieldData {
    /// One number per value, little-endian: `bool` (one byte, 0 or 1), the integers, `float`, `double`, `char` (as
    /// `int8`), `std::byte` (as `uint8`), and the collection sizes of a `ROOT::RNTupleCardinality` field (`uint32` or
    /// `uint64`). `counts` is `None`.
    Values(Values),
    /// `std::string`: value `i` is `bytes[offsets[i]..offsets[i + 1]]`, as written (UTF-8 for ROOT).
    Strings { offsets: Vec<u64>, bytes: Vec<u8> },
    /// A collection (`std::vector`, `ROOT::RVec`, sets, maps as collections of pairs, untyped collections): value `i`
    /// holds `items` `offsets[i]..offsets[i + 1]`.
    Collection {
        offsets: Vec<u64>,
        items: Box<FieldData>,
    },
    /// `std::optional` or `std::unique_ptr` (or a single alternative read by sub-path from a `std::variant`, e.g.
    /// `var._1`): whether each value holds one; `items` holds those held, in order.
    Optional {
        valid: Vec<bool>,
        items: Box<FieldData>,
    },
    /// A fixed-size array (`std::array<T, N>`, a C array; `std::bitset<N>`, as `N` booleans from the least
    /// significant bit): `items` holds `size` per value.
    Array { size: usize, items: Box<FieldData> },
    /// A record (a class or struct, `std::pair`, `std::tuple`, an untyped record): its members (base classes as
    /// `:_0`, `:_1`, ...) in field order, each over the same `len` values.
    Record {
        len: usize,
        fields: Vec<(String, FieldData)>,
    },
    /// `std::variant`: `tags[i]` is 0 when value `i` holds nothing, else 1 plus the alternative it holds;
    /// `alternatives[k]` holds the values of alternative `k`, in order.
    Variant {
        tags: Vec<u8>,
        alternatives: Vec<FieldData>,
    },
    /// An object stored by the ROOT streamer (`Structure::Streamer`), parsed via the RNTuple's (and file's)
    /// `TStreamerInfo` records into one [`StreamedObject`] per value.
    Streamed(Vec<StreamedObject>),
}

impl FieldData {
    /// The number of values.
    pub fn len(&self) -> usize {
        match self {
            FieldData::Values(v) => v.bytes.len() / v.kind.size(),
            FieldData::Strings { offsets, .. } | FieldData::Collection { offsets, .. } => {
                offsets.len().saturating_sub(1)
            }
            FieldData::Optional { valid, .. } => valid.len(),
            FieldData::Array { size, items } => items.len() / (*size).max(1),
            FieldData::Record { len, .. } => *len,
            FieldData::Variant { tags, .. } => tags.len(),
            FieldData::Streamed(objects) => objects.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Numbers as the tree reader returns them (`RootFile::read_range`): `Values` as they are, and a collection of
    /// numbers (a NanoAOD `ROOT::RVec<float>`) as its items with each value's count. `None` for anything else.
    pub fn into_values(self) -> Option<Values> {
        match self {
            FieldData::Values(values) => Some(values),
            FieldData::Collection { offsets, items } => match *items {
                FieldData::Values(values) => Some(Values {
                    counts: Some(offsets.windows(2).map(|w| (w[1] - w[0]) as usize).collect()),
                    ..values
                }),
                _ => None,
            },
            _ => None,
        }
    }

    /// Append the values of `other`, read from the same field, validating matching shapes across files.
    pub(crate) fn extend_checked(&mut self, other: FieldData) -> Result<()> {
        fn offsets(a: &mut Vec<u64>, b: Vec<u64>) {
            let base = *a.last().unwrap_or(&0);
            a.extend(b.into_iter().skip(1).map(|o| o + base));
        }
        match (self, other) {
            (FieldData::Values(a), FieldData::Values(b)) => {
                if a.kind != b.kind {
                    return Err(Error::Unsupported(format!(
                        "RNTuple field type mismatch across files: {:?} vs {:?}",
                        a.kind, b.kind
                    )));
                }
                a.bytes.extend(b.bytes);
                Ok(())
            }
            (
                FieldData::Strings {
                    offsets: ao,
                    bytes: ab,
                },
                FieldData::Strings {
                    offsets: bo,
                    bytes: bb,
                },
            ) => {
                offsets(ao, bo);
                ab.extend(bb);
                Ok(())
            }
            (
                FieldData::Collection {
                    offsets: ao,
                    items: ai,
                },
                FieldData::Collection {
                    offsets: bo,
                    items: bi,
                },
            ) => {
                offsets(ao, bo);
                ai.extend_checked(*bi)
            }
            (
                FieldData::Optional {
                    valid: av,
                    items: ai,
                },
                FieldData::Optional {
                    valid: bv,
                    items: bi,
                },
            ) => {
                av.extend(bv);
                ai.extend_checked(*bi)
            }
            (
                FieldData::Array {
                    size: asz,
                    items: ai,
                },
                FieldData::Array {
                    size: bsz,
                    items: bi,
                },
            ) => {
                if *asz != bsz {
                    return Err(Error::Unsupported(format!(
                        "RNTuple fixed-array size mismatch across files: {asz} vs {bsz}"
                    )));
                }
                ai.extend_checked(*bi)
            }
            (
                FieldData::Record {
                    len: al,
                    fields: af,
                },
                FieldData::Record {
                    len: bl,
                    fields: bf,
                },
            ) => {
                if af.len() != bf.len() || af.iter().zip(&bf).any(|((an, _), (bn, _))| an != bn) {
                    return Err(Error::Unsupported(
                        "RNTuple record fields differ across files".into(),
                    ));
                }
                *al += bl;
                for ((_, a), (_, b)) in af.iter_mut().zip(bf) {
                    a.extend_checked(b)?;
                }
                Ok(())
            }
            (
                FieldData::Variant {
                    tags: at,
                    alternatives: aa,
                },
                FieldData::Variant {
                    tags: bt,
                    alternatives: ba,
                },
            ) => {
                if aa.len() != ba.len() {
                    return Err(Error::Unsupported(
                        "RNTuple variant alternatives differ across files".into(),
                    ));
                }
                at.extend(bt);
                for (a, b) in aa.iter_mut().zip(ba) {
                    a.extend_checked(b)?;
                }
                Ok(())
            }
            (FieldData::Streamed(a), FieldData::Streamed(b)) => {
                a.extend(b);
                Ok(())
            }
            _ => Err(Error::Unsupported(
                "RNTuple field structure differs across files".into(),
            )),
        }
    }

    /// Append the values of `other`, read from the same field.
    fn extend(&mut self, other: FieldData) {
        self.extend_checked(other)
            .expect("one field reads to one shape");
    }
}

/// How a field's values are laid out in its columns and subfields.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Shape {
    /// A number: one column.
    Leaf(Kind),
    /// `std::bitset<N>`: `N` elements of its one column per value.
    Bits(usize),
    /// `std::string`: an index column and a `Char` column.
    String,
    /// `ROOT::RNTupleCardinality<SizeT>`: an index column, read as sizes.
    Cardinality(Kind),
    /// An index column and one subfield of items.
    Collection,
    Optional,
    /// A repetitive field of `N` elements of its one subfield per value.
    Array(usize),
    Record,
    /// A switch column and one subfield per alternative.
    Variant,
    /// No columns and one subfield (an enum, `std::atomic`): the subfield's values.
    Wrapper,
    /// An object stored by the ROOT streamer: an index column and a `Byte` column.
    Streamer,
}

/// A number type by its normalized C++ name.
fn kind_of(type_name: &str) -> Option<(Kind, bool)> {
    Some(match type_name {
        "bool" => (Kind::Bool, false),
        "std::byte" => (Kind::U8, true),
        "char" | "std::int8_t" | "int8_t" => (Kind::I8, false),
        "std::uint8_t" | "uint8_t" => (Kind::U8, false),
        "std::int16_t" | "int16_t" => (Kind::I16, false),
        "std::uint16_t" | "uint16_t" => (Kind::U16, false),
        "std::int32_t" | "int32_t" => (Kind::I32, false),
        "std::uint32_t" | "uint32_t" => (Kind::U32, false),
        "std::int64_t" | "int64_t" => (Kind::I64, false),
        "std::uint64_t" | "uint64_t" => (Kind::U64, false),
        "float" => (Kind::F32, false),
        "double" => (Kind::F64, false),
        _ => return None,
    })
}

/// A field's shape, from its structural role, type, columns and subfields; a combination not checked against ROOT
/// is refused.
fn shape(nt: &RNTuple, f: &Field) -> Result<Shape> {
    let name = || {
        format!(
            "RNTuple {}, field {} ({})",
            nt.name,
            nt.path(f.id),
            if f.type_name.is_empty() {
                "untyped"
            } else {
                &f.type_name
            }
        )
    };
    let refuse = |why: String| Err(Error::Unsupported(format!("{}: {why}", name())));
    let malformed = |why: String| {
        Err(Error::format(
            nt.anchor.seek_header,
            format!("{}: {why}", name()),
        ))
    };
    let reps = representations(nt, f);
    if reps.keys().enumerate().any(|(i, r)| i != *r as usize) {
        return malformed(format!(
            "column representations {:?} are not numbered from 0",
            reps.keys().collect::<Vec<_>>()
        ));
    }
    let width = reps.values().next().map_or(0, Vec::len);
    if reps.values().any(|r| r.len() != width) {
        return malformed("its column representations hold different numbers of columns".into());
    }
    for &c in &f.columns {
        let column = &nt.columns[c];
        match column.column_type.bit_range() {
            None => {
                return refuse(format!(
                    "column {c} is of type {:?}, which this format version does not define",
                    column.column_type
                ))
            }
            Some((lo, hi)) if column.bits < lo || column.bits > hi => {
                return malformed(format!(
                    "column {c} of type {:?} has {} bits per element",
                    column.column_type, column.bits
                ))
            }
            _ => {}
        }
        if column.column_type == ColumnType::Real32Quant
            && !column
                .value_range
                .is_some_and(|(min, max)| min.is_finite() && max.is_finite() && min < max)
        {
            return malformed(format!(
                "quantized column {c} has the value range {:?}",
                column.value_range
            ));
        }
    }
    // The type of the `i`-th column of every representation.
    let types = |i: usize| reps.values().map(move |r| nt.columns[r[i]].column_type);
    let index = || width == 1 && types(0).all(ColumnType::is_index);
    let children = f.children.len();
    match f.structure {
        Structure::Streamer => {
            if width == 2
                && children == 0
                && types(0).all(ColumnType::is_index)
                && types(1).all(|t| t == ColumnType::Byte)
            {
                Ok(Shape::Streamer)
            } else {
                refuse(format!(
                    "a streamer field with {children} subfields and columns {:?}",
                    f.columns
                        .iter()
                        .map(|&c| nt.columns[c].column_type)
                        .collect::<Vec<_>>()
                ))
            }
        }
        Structure::Unknown(code) => refuse(format!(
            "structural role {code:#x}, which this format version does not define"
        )),
        Structure::Collection if index() && children == 1 => {
            let optional = f.type_name.starts_with("std::optional<")
                || f.type_name.starts_with("std::unique_ptr<");
            Ok(if optional {
                Shape::Optional
            } else {
                Shape::Collection
            })
        }
        Structure::Record if width == 0 => Ok(Shape::Record),
        Structure::Variant
            if width == 1
                && types(0).all(|t| t == ColumnType::Switch)
                && (1..=125).contains(&children) =>
        {
            Ok(Shape::Variant)
        }
        Structure::Plain if f.repetitions > 0 => {
            let size = usize::try_from(f.repetitions).map_err(|_| {
                Error::Unsupported(format!("{}: {} repetitions", name(), f.repetitions))
            })?;
            if width == 0 && children == 1 {
                Ok(Shape::Array(size))
            } else if width == 1
                && children == 0
                && f.type_name.starts_with("std::bitset<")
                && types(0).all(|t| compatible(Kind::Bool, false, t))
            {
                Ok(Shape::Bits(size))
            } else {
                refuse(format!(
                    "a repetitive field with {width} columns and {children} subfields"
                ))
            }
        }
        Structure::Plain if f.type_name == "std::string" => {
            if width == 2
                && children == 0
                && types(0).all(ColumnType::is_index)
                && types(1).all(|t| t == ColumnType::Char)
            {
                Ok(Shape::String)
            } else {
                refuse(format!(
                    "a string with columns {:?}",
                    f.columns
                        .iter()
                        .map(|&c| nt.columns[c].column_type)
                        .collect::<Vec<_>>()
                ))
            }
        }
        Structure::Plain if f.type_name.starts_with("ROOT::RNTupleCardinality<") => {
            match f.type_name.as_str() {
                "ROOT::RNTupleCardinality<std::uint32_t>" if index() => {
                    Ok(Shape::Cardinality(Kind::U32))
                }
                "ROOT::RNTupleCardinality<std::uint64_t>" if index() => {
                    Ok(Shape::Cardinality(Kind::U64))
                }
                _ => refuse(format!("a cardinality of {width} columns")),
            }
        }
        Structure::Plain if width == 0 && children == 1 => Ok(Shape::Wrapper),
        Structure::Plain if width == 1 && children == 0 => match kind_of(&f.type_name) {
            Some((kind, byte)) if types(0).all(|t| compatible(kind, byte, t)) => {
                Ok(Shape::Leaf(kind))
            }
            Some((kind, byte)) => refuse(format!(
                "a number stored in a {:?} column",
                types(0).find(|&t| !compatible(kind, byte, t)).unwrap()
            )),
            None => refuse("a type this reader does not interpret".into()),
        },
        _ => refuse(format!(
            "a {:?} field with {width} columns and {children} subfields",
            f.structure
        )),
    }
}

/// `(physical_column_id, page_index)` within the currently active cluster.
type ClusterPageKey = (usize, usize);

/// Decoded `(index, tag)` switch entries paired with the first page's on-disk offset.
type SwitchSlice = (Vec<(u64, u32)>, u64);

/// Deduplication key for identical on-disk pages decoded identically (within or across clusters).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct DecodeKey {
    offset: u64,
    size: u64,
    checksum: bool,
    elements: u32,
    column_type: ColumnType,
    bits: u16,
    value_range: Option<(u64, u64)>,
}

/// Cached file-level `StreamerTable` / `StreamerInfo` loaders passed from `RootFile`.
pub(crate) struct FileStreamerFallback<'a> {
    pub(crate) table: &'a dyn Fn() -> Result<Arc<StreamerTable>>,
    pub(crate) infos: &'a dyn Fn() -> Result<Arc<Vec<StreamerInfo>>>,
}

/// Persistent single-cluster decoded-page cache & lazily initialized schema/streamer state.
#[derive(Default)]
struct CachedState {
    /// Cluster index whose decoded pages live in `pages`.
    cluster: Option<usize>,
    /// Decoded native-width pages for `cluster`.
    pages: HashMap<ClusterPageKey, Arc<DecodedPage>>,
    /// Cached field shapes (`field_id -> Shape`).
    shapes: HashMap<usize, Shape>,
    /// Streamer table built lazily from `nt.streamer_infos` (only when non-empty).
    nt_streamer_table: Option<StreamerTable>,
    /// Cached file-level streamer table fetched via `RootFile::streamer_table` on fallback.
    file_streamer_table: Option<Arc<StreamerTable>>,
    /// Combined table of `nt.streamer_infos` + cached file-level infos, built only when needed.
    merged_streamer_table: Option<StreamerTable>,
}

/// Per-cluster reading state borrowing `CachedState` and cross-cluster shared-page map.
struct ClusterPass<'a, B: ByteSource + ?Sized> {
    source: &'a B,
    nt: &'a RNTuple,
    state: &'a mut CachedState,
    /// Cross-cluster shared pages (populated ONLY when distinct clusters reuse identical page locators).
    shared_pages: &'a mut HashMap<DecodeKey, Arc<DecodedPage>>,
    /// Set of `(offset, size)` page spans appearing in >= 2 clusters of this read.
    duplicated_spans: &'a HashSet<(u64, u64)>,
    /// Pages found missing on the current discovery pass (within the active cluster).
    wanted: BTreeSet<ClusterPageKey>,
    /// Whether this pass builds `FieldData` values or only discovers missing pages.
    building: bool,
    /// Cumulative deferred-column zero elements across the current read call (<= `MAX_ZEROS_PER_READ`).
    zeros: u64,
    file_fallback: Option<&'a FileStreamerFallback<'a>>,
    threads: usize,
}

impl<B: ByteSource + ?Sized> ClusterPass<'_, B> {
    fn name(&self, field: usize) -> String {
        format!("RNTuple {}, field {}", self.nt.name, self.nt.path(field))
    }

    fn shape(&mut self, field: usize) -> Result<Shape> {
        if let Some(&s) = self.state.shapes.get(&field) {
            return Ok(s);
        }
        let s = shape(self.nt, &self.nt.fields[field])?;
        self.state.shapes.insert(field, s);
        Ok(s)
    }

    /// The columns of the representation of `field` that holds `cluster` (exactly one does).
    fn columns(&self, field: usize, cluster: usize) -> Result<Vec<usize>> {
        let (nt, c) = (self.nt, &self.nt.clusters[cluster]);
        let mut primary = Vec::new();
        for (r, columns) in representations(nt, &nt.fields[field]) {
            let suppressed = columns
                .iter()
                .map(|&id| c.range(nt, id).map(|r| r.suppressed as usize))
                .sum::<Result<usize>>()?;
            if suppressed == 0 {
                primary.push(columns);
            } else if suppressed < columns.len() {
                return Err(Error::format(
                    self.nt.anchor.seek_footer,
                    format!(
                        "{}: representation {r} is suppressed in part in cluster {cluster}",
                        self.name(field)
                    ),
                ));
            }
        }
        match primary.len() {
            1 => Ok(primary.pop().unwrap()),
            n => Err(Error::format(
                self.nt.anchor.seek_footer,
                format!(
                    "{}: {n} column representations hold cluster {cluster}, one should",
                    self.name(field)
                ),
            )),
        }
    }

    /// Validate a column slice `from..to` in `cluster`, account for deferred zeros, and collect any
    /// missing page keys into `self.wanted`. Returns `Ok(Some((col_id, at, n_zeros, first_page)))`
    /// when all required pages are present in `self.state.pages`, or `Ok(None)` when pages were missing.
    fn prepare_column(
        &mut self,
        field: usize,
        cluster: usize,
        index: usize,
        from: u64,
        to: u64,
    ) -> Result<Option<(usize, u64, u64, usize)>> {
        let nt = self.nt;
        let id = self.columns(field, cluster)?[index];
        let range = nt.clusters[cluster].range(nt, id)?;
        let at = range
            .pages
            .first()
            .map_or(nt.anchor.seek_footer, |p| p.locator.offset);
        if range.unknown_zeros {
            return Err(Error::Unsupported(format!(
                "{}: column {id} is deferred inside a collection or variant (format 1.1's nested deferred columns)",
                self.name(field)
            )));
        }
        if to > range.elements() {
            let c = &nt.clusters[cluster];
            let (held, name) = (range.elements(), self.name(field));
            let entries = format!("entries {} to {}", c.first_entry, c.first_entry + c.entries);
            return Err(Error::format(
                at,
                format!("{name}: column {id} holds {held} elements in cluster {cluster} ({entries}), elements {from} to {to} are asked for"),
            ));
        }
        let n_zeros = if from < range.zeros {
            let n = to.min(range.zeros) - from;
            self.zeros = self.zeros.saturating_add(n);
            if self.zeros > MAX_ZEROS_PER_READ {
                let c = &nt.clusters[cluster];
                let entries = format!("entries {} to {}", c.first_entry, c.first_entry + c.entries);
                return Err(Error::Unsupported(format!(
                    "{}: the entries asked for hold more than {MAX_ZEROS_PER_READ} elements of columns added while writing, before their first (they read as zeros; cluster {cluster}, {entries}): ask for fewer entries per call",
                    self.name(field)
                )));
            }
            n
        } else {
            0
        };
        let low = from.max(range.zeros);
        let mut missing = false;
        let mut first_page = 0usize;
        if low < to {
            first_page = range.starts.partition_point(|&s| s <= low) - 1;
            for page in first_page..range.pages.len() {
                if range.starts[page] >= to {
                    break;
                }
                if !self.state.pages.contains_key(&(id, page)) {
                    missing = true;
                    self.wanted.insert((id, page));
                }
            }
        }
        if missing {
            Ok(None)
        } else {
            Ok(Some((id, at, n_zeros, first_page)))
        }
    }

    /// Read numeric/bool leaf values `from..to` directly at native width into `Values` (zero 8-byte widening).
    fn read_values(
        &mut self,
        field: usize,
        cluster: Option<usize>,
        index: usize,
        from: u64,
        to: u64,
        kind: Kind,
    ) -> Result<Option<Values>> {
        let (Some(cluster), true) = (cluster, from < to) else {
            return Ok(Some(Values {
                kind,
                bytes: Vec::new(),
                counts: None,
            }));
        };
        let Some((id, at, n_zeros, first_page)) =
            self.prepare_column(field, cluster, index, from, to)?
        else {
            return Ok(None);
        };
        if !self.building {
            return Ok(None);
        }
        let nt = self.nt;
        let column = &nt.columns[id];
        let range = nt.clusters[cluster].range(nt, id)?;
        let total = usize::try_from(to - from).map_err(|_| {
            Error::Unsupported(format!("{}: {} values", self.name(field), to - from))
        })?;
        let byte_cap = total.checked_mul(kind.size()).ok_or_else(|| {
            Error::Unsupported(format!("{}: byte size overflows", self.name(field)))
        })?;
        let mut bytes = Vec::with_capacity(byte_cap);
        if n_zeros > 0 {
            // Logical zeros (0, 0.0, false) are all-zero bytes in little-endian for every Kind,
            // including Real32Quant (which reads as logical 0.0 before its first element).
            bytes.resize(n_zeros as usize * kind.size(), 0);
        }
        let low = from.max(range.zeros);
        if low < to {
            for page in first_page..range.pages.len() {
                let (start, end) = (range.starts[page], range.starts[page + 1]);
                if start >= to {
                    break;
                }
                let decoded = self.state.pages.get(&(id, page)).expect("page prepared");
                let lo = (low.max(start) - start) as usize;
                let hi = (to.min(end) - start) as usize;
                append_decoded_slice(decoded, column.column_type, kind, lo, hi, &mut bytes)
                    .map_err(|m| Error::format(at, format!("{}: {m}", self.name(field))))?;
            }
        }
        Ok(Some(Values {
            kind,
            bytes,
            counts: None,
        }))
    }

    /// Read raw byte elements `from..to` of a `Char` (string) or `Byte` (streamer) column directly
    /// without 8-byte widening.
    fn read_raw_bytes(
        &mut self,
        field: usize,
        cluster: Option<usize>,
        index: usize,
        from: u64,
        to: u64,
    ) -> Result<Option<(Vec<u8>, u64)>> {
        let (Some(cluster), true) = (cluster, from < to) else {
            return Ok(Some((Vec::new(), 0)));
        };
        let Some((id, at, n_zeros, first_page)) =
            self.prepare_column(field, cluster, index, from, to)?
        else {
            return Ok(None);
        };
        if !self.building {
            return Ok(None);
        }
        let nt = self.nt;
        let range = nt.clusters[cluster].range(nt, id)?;
        let total = usize::try_from(to - from).map_err(|_| {
            Error::Unsupported(format!("{}: {} bytes", self.name(field), to - from))
        })?;
        let mut bytes = Vec::with_capacity(total);
        if n_zeros > 0 {
            bytes.resize(n_zeros as usize, 0);
        }
        let low = from.max(range.zeros);
        if low < to {
            for page in first_page..range.pages.len() {
                let (start, end) = (range.starts[page], range.starts[page + 1]);
                if start >= to {
                    break;
                }
                let raw = self
                    .state
                    .pages
                    .get(&(id, page))
                    .expect("page prepared")
                    .raw_bytes()
                    .expect("Char/Byte columns decode to 1-byte Native pages");
                let lo = (low.max(start) - start) as usize;
                let hi = (to.min(end) - start) as usize;
                bytes.extend_from_slice(&raw[lo..hi]);
            }
        }
        Ok(Some((bytes, at)))
    }

    /// The offsets of an index column for values `from..to`: where the first value's items start and
    /// where each value's end; `None` when a page is not read yet.
    fn offsets(
        &mut self,
        field: usize,
        cluster: Option<usize>,
        from: u64,
        to: u64,
    ) -> Result<Option<(u64, Vec<u64>, u64)>> {
        let (Some(cluster), true) = (cluster, from < to) else {
            return Ok(Some((0, Vec::new(), 0)));
        };
        let req_from = from.saturating_sub(1);
        let Some((id, at, n_zeros, first_page)) =
            self.prepare_column(field, cluster, 0, req_from, to)?
        else {
            return Ok(None);
        };
        let nt = self.nt;
        let range = nt.clusters[cluster].range(nt, id)?;
        let n = usize::try_from(to - from).map_err(|_| {
            Error::Unsupported(format!("{}: {} offsets", self.name(field), to - from))
        })?;
        let mut ends = Vec::with_capacity(n);
        let mut have_start = from == 0;
        let mut start_off = 0u64;
        let mut last = 0u64;
        let field_name = || self.name(field);
        let mut push_val = |v: u64| -> Result<()> {
            if !have_start {
                start_off = v;
                last = v;
                have_start = true;
                return Ok(());
            }
            if v < last {
                return Err(Error::format(
                    at,
                    format!(
                        "{}: collection offsets decrease ({last} then {v}) in cluster {cluster}",
                        field_name()
                    ),
                ));
            }
            last = v;
            ends.push(v);
            Ok(())
        };
        for _ in 0..n_zeros {
            push_val(0)?;
        }
        let low = req_from.max(range.zeros);
        if low < to {
            for page in first_page..range.pages.len() {
                let (start, end) = (range.starts[page], range.starts[page + 1]);
                if start >= to {
                    break;
                }
                let slice = self
                    .state
                    .pages
                    .get(&(id, page))
                    .expect("page prepared")
                    .index_values()
                    .expect("index columns decode to Index pages");
                let lo = (low.max(start) - start) as usize;
                let hi = (to.min(end) - start) as usize;
                for &v in &slice[lo..hi] {
                    push_val(v)?;
                }
            }
        }
        Ok(Some((start_off, ends, at)))
    }

    /// Read `(index, tag)` switch entries `from..to` for a `std::variant` field.
    fn read_switch(
        &mut self,
        field: usize,
        cluster: Option<usize>,
        from: u64,
        to: u64,
    ) -> Result<Option<SwitchSlice>> {
        let (Some(cluster), true) = (cluster, from < to) else {
            return Ok(Some((Vec::new(), 0)));
        };
        let Some((id, at, n_zeros, first_page)) =
            self.prepare_column(field, cluster, 0, from, to)?
        else {
            return Ok(None);
        };
        let nt = self.nt;
        let range = nt.clusters[cluster].range(nt, id)?;
        let n = usize::try_from(to - from).map_err(|_| {
            Error::Unsupported(format!("{}: {} switches", self.name(field), to - from))
        })?;
        let mut switch = Vec::with_capacity(n);
        if n_zeros > 0 {
            switch.resize(n_zeros as usize, (0u64, 0u32));
        }
        let low = from.max(range.zeros);
        if low < to {
            for page in first_page..range.pages.len() {
                let (start, end) = (range.starts[page], range.starts[page + 1]);
                if start >= to {
                    break;
                }
                let slice = self
                    .state
                    .pages
                    .get(&(id, page))
                    .expect("page prepared")
                    .switch_values()
                    .expect("Switch columns decode to Switch pages");
                let lo = (low.max(start) - start) as usize;
                let hi = (to.min(end) - start) as usize;
                switch.extend_from_slice(&slice[lo..hi]);
            }
        }
        Ok(Some((switch, at)))
    }

    /// Fetch every page wanted in `cluster`, reusing any cross-cluster shared pages and
    /// deduplicating identical locators/decode specs before coalesced I/O & parallel decode.
    fn fetch(&mut self, cluster: usize) -> Result<()> {
        let nt = self.nt;
        let keys: Vec<ClusterPageKey> = std::mem::take(&mut self.wanted).into_iter().collect();
        let mut unique_spans: Vec<(u64, u64)> = Vec::new();
        let mut span_map: HashMap<(u64, u64), usize> = HashMap::new();
        let mut unique_decodes: Vec<(ClusterPageKey, usize, DecodeKey, (u64, u64))> = Vec::new();
        let mut decode_map: HashMap<DecodeKey, usize> = HashMap::new();
        let mut pending_keys: Vec<(ClusterPageKey, usize)> = Vec::with_capacity(keys.len());

        for (column, page_idx) in keys {
            let page = &nt.clusters[cluster].columns[column].pages[page_idx];
            let col = &nt.columns[column];
            let size = page
                .locator
                .size
                .checked_add(if page.checksum { 8 } else { 0 })
                .ok_or_else(|| {
                    Error::format(
                        page.locator.offset,
                        format!("{}: page size overflows", self.name(col.field)),
                    )
                })?;
            let dkey = DecodeKey {
                offset: page.locator.offset,
                size,
                checksum: page.checksum,
                elements: page.elements,
                column_type: col.column_type,
                bits: col.bits,
                value_range: col.value_range.map(|(a, b)| (a.to_bits(), b.to_bits())),
            };
            if let Some(cached) = self.shared_pages.get(&dkey) {
                self.state
                    .pages
                    .insert((column, page_idx), Arc::clone(cached));
                continue;
            }
            let span = (page.locator.offset, size);
            let raw_span = (page.locator.offset, page.locator.size);
            let span_idx = match span_map.get(&span) {
                Some(&idx) => idx,
                None => {
                    let idx = unique_spans.len();
                    span_map.insert(span, idx);
                    unique_spans.push(span);
                    idx
                }
            };
            let decode_idx = match decode_map.get(&dkey) {
                Some(&idx) => idx,
                None => {
                    let idx = unique_decodes.len();
                    decode_map.insert(dkey, idx);
                    unique_decodes.push(((column, page_idx), span_idx, dkey, raw_span));
                    idx
                }
            };
            pending_keys.push(((column, page_idx), decode_idx));
        }

        if unique_decodes.is_empty() {
            return Ok(());
        }

        let raws = read_blobs(
            self.source,
            &unique_spans,
            nt.anchor.max_key_size,
            "an RNTuple page",
        )?;
        let total_bytes: usize = unique_decodes
            .iter()
            .map(|&(_, span_idx, _, _)| raws[span_idx].len())
            .fold(0usize, usize::saturating_add);
        let items: Vec<(ClusterPageKey, BlobBytes)> = unique_decodes
            .iter()
            .map(|&(pk, span_idx, _, _)| (pk, raws[span_idx].clone()))
            .collect();
        let decoded: Vec<Arc<DecodedPage>> = crate::parallel::try_map_indexed(
            self.threads,
            total_bytes,
            items,
            |_, ((id, index), raw)| {
                let page = nt.clusters[cluster].columns[id].pages[index];
                let column = &nt.columns[id];
                let what = format!(
                    "RNTuple {}, field {}, page {index} of column {id} in cluster {cluster}",
                    nt.name,
                    nt.path(column.field)
                );
                let at = page.locator.offset;
                let (body, tail) = raw.split_at(page.locator.size as usize);
                if page.checksum {
                    let stored = u64::from_le_bytes(tail.try_into().unwrap());
                    let actual = xxh3(body);
                    if actual != stored {
                        return Err(Error::format(at, format!("{what}: checksum {stored:016x} does not match the page ({actual:016x})")));
                    }
                }
                let len = packed_len(page.elements as u64, column.bits).ok_or_else(|| {
                    Error::format(at, format!("{what}: {} elements", page.elements))
                })?;
                let data = inflate(body, len, &what, at)?;
                let page_data = decode_page(
                    column.column_type,
                    column.bits,
                    column.value_range,
                    data,
                    page.elements as usize,
                )
                .map_err(|m| Error::format(at, format!("{what}: {m}")))?;
                Ok(Arc::new(page_data))
            },
        )?;
        for (&(_, _, dkey, raw_span), page_arc) in unique_decodes.iter().zip(&decoded) {
            if self.duplicated_spans.contains(&raw_span) {
                self.shared_pages.insert(dkey, Arc::clone(page_arc));
            }
        }
        for (key, decode_idx) in pending_keys {
            self.state
                .pages
                .insert(key, Arc::clone(&decoded[decode_idx]));
        }
        Ok(())
    }

    /// Values `from..to` (cluster-local) of `field` in `cluster`, of `below` only when it is given (the IDs from
    /// one of the field's subfields down to the one asked for). `None` on a pass that only finds pages.
    fn walk(
        &mut self,
        field: usize,
        below: &[usize],
        cluster: Option<usize>,
        from: u64,
        to: u64,
    ) -> Result<Option<FieldData>> {
        let shape = self.shape(field)?;
        let nt = self.nt;
        let f = &nt.fields[field];
        let n = usize::try_from(to - from).map_err(|_| {
            Error::Unsupported(format!("{}: {} values", self.name(field), to - from))
        })?;
        let times = |value: u64, size: usize| {
            value.checked_mul(size as u64).ok_or_else(|| {
                Error::format(
                    0,
                    format!("{}: {value} values of {size} overflow", self.name(field)),
                )
            })
        };
        let child = |k: usize| -> (usize, &[usize]) {
            match below.split_first() {
                Some((&next, rest)) => (next, rest),
                None => (f.children[k], &[]),
            }
        };
        Ok(match shape {
            Shape::Leaf(kind) => {
                let Some(vals) = self.read_values(field, cluster, 0, from, to, kind)? else {
                    return Ok(None);
                };
                self.building.then_some(FieldData::Values(vals))
            }
            Shape::Bits(size) => {
                let Some(vals) = self.read_values(
                    field,
                    cluster,
                    0,
                    times(from, size)?,
                    times(to, size)?,
                    Kind::Bool,
                )?
                else {
                    return Ok(None);
                };
                self.building.then_some(FieldData::Array {
                    size,
                    items: Box::new(FieldData::Values(vals)),
                })
            }
            Shape::String => {
                let Some((start, ends, _)) = self.offsets(field, cluster, from, to)? else {
                    return Ok(None);
                };
                let end = *ends.last().unwrap_or(&start);
                let Some((bytes, _)) = self.read_raw_bytes(field, cluster, 1, start, end)? else {
                    return Ok(None);
                };
                self.building.then(|| FieldData::Strings {
                    offsets: rebase(start, &ends),
                    bytes,
                })
            }
            Shape::Cardinality(kind) => {
                let Some((start, ends, at)) = self.offsets(field, cluster, from, to)? else {
                    return Ok(None);
                };
                if !self.building {
                    return Ok(None);
                }
                let mut bytes = Vec::with_capacity(n * kind.size());
                let mut last = start;
                for end in ends {
                    let size = end - last;
                    last = end;
                    match kind {
                        Kind::U32 => {
                            let wrong = || {
                                Error::format(
                                    at,
                                    format!(
                                        "{}: a collection of {size} items is not a 32-bit size",
                                        self.name(field)
                                    ),
                                )
                            };
                            bytes.extend(u32::try_from(size).map_err(|_| wrong())?.to_le_bytes())
                        }
                        _ => bytes.extend(size.to_le_bytes()),
                    }
                }
                Some(FieldData::Values(Values {
                    kind,
                    bytes,
                    counts: None,
                }))
            }
            Shape::Collection | Shape::Optional => {
                let Some((start, ends, at)) = self.offsets(field, cluster, from, to)? else {
                    return Ok(None);
                };
                let end = *ends.last().unwrap_or(&start);
                let (id, rest) = child(0);
                let Some(items) = self.walk(id, rest, cluster, start, end)? else {
                    return Ok(None);
                };
                if !self.building {
                    return Ok(None);
                }
                let offsets = rebase(start, &ends);
                if shape == Shape::Collection {
                    Some(FieldData::Collection {
                        offsets,
                        items: Box::new(items),
                    })
                } else {
                    let counts = offsets.windows(2).map(|w| w[1] - w[0]);
                    let valid = counts
                        .map(|c| {
                            if c <= 1 {
                                Ok(c == 1)
                            } else {
                                Err(Error::format(
                                    at,
                                    format!(
                                        "{}: an optional value holds {c} items",
                                        self.name(field)
                                    ),
                                ))
                            }
                        })
                        .collect::<Result<_>>()?;
                    Some(FieldData::Optional {
                        valid,
                        items: Box::new(items),
                    })
                }
            }
            Shape::Array(size) => {
                let (id, rest) = child(0);
                let Some(items) =
                    self.walk(id, rest, cluster, times(from, size)?, times(to, size)?)?
                else {
                    return Ok(None);
                };
                self.building.then_some(FieldData::Array {
                    size,
                    items: Box::new(items),
                })
            }
            Shape::Wrapper => {
                let (id, rest) = child(0);
                self.walk(id, rest, cluster, from, to)?
            }
            Shape::Record => {
                let members: Vec<(usize, &[usize])> = match below.split_first() {
                    Some((&next, rest)) => vec![(next, rest)],
                    None => f.children.iter().map(|&c| (c, &[][..])).collect(),
                };
                let mut fields = Vec::with_capacity(members.len());
                let mut pending = false;
                for (id, rest) in members {
                    match self.walk(id, rest, cluster, from, to)? {
                        Some(data) => fields.push((nt.fields[id].name.clone(), data)),
                        None => pending = true,
                    }
                }
                (!pending && self.building).then_some(FieldData::Record { len: n, fields })
            }
            Shape::Variant => {
                let Some((switch, at)) = self.read_switch(field, cluster, from, to)? else {
                    return Ok(None);
                };
                if let Some((&next_id, rest)) = below.split_first() {
                    // Single alternative selected by sub-path (e.g. `var._1` or `vvar._0._1`):
                    // read only the switch column and the chosen alternative, returning
                    // `FieldData::Optional { valid, items }` without touching other alternatives.
                    let alt_idx =
                        f.children
                            .iter()
                            .position(|&c| c == next_id)
                            .ok_or_else(|| {
                                Error::KeyNotFound(format!(
                                    "{}: no variant alternative field {next_id}",
                                    self.name(field)
                                ))
                            })?;
                    let want_tag = (alt_idx + 1) as u32;
                    let mut valid = if self.building {
                        Vec::with_capacity(n)
                    } else {
                        Vec::new()
                    };
                    let mut range: Option<(u64, u64)> = None;
                    for (index, tag) in switch {
                        if tag as usize > f.children.len() {
                            return Err(Error::format(
                                at,
                                format!(
                                    "{}: variant tag {tag} of {} alternatives",
                                    self.name(field),
                                    f.children.len()
                                ),
                            ));
                        }
                        if tag == want_tag {
                            let next = index.checked_add(1).ok_or_else(|| {
                                Error::format(
                                    at,
                                    format!("{}: variant item index {index}", self.name(field)),
                                )
                            })?;
                            match &mut range {
                                Some((_, end)) if *end == index => *end = next,
                                Some((start, end)) => {
                                    return Err(Error::Unsupported(format!(
                                        "{}: alternative {alt_idx} holds items {start} to {end} then {index}, not one run",
                                        self.name(field)
                                    )));
                                }
                                None => range = Some((index, next)),
                            }
                            if self.building {
                                valid.push(true);
                            }
                        } else if self.building {
                            valid.push(false);
                        }
                    }
                    let (start, end) = range.unwrap_or((0, 0));
                    let Some(items) = self.walk(next_id, rest, cluster, start, end)? else {
                        return Ok(None);
                    };
                    return Ok(self.building.then_some(FieldData::Optional {
                        valid,
                        items: Box::new(items),
                    }));
                }
                let mut tags = Vec::with_capacity(n);
                let mut ranges: Vec<Option<(u64, u64)>> = vec![None; f.children.len()];
                for (index, tag) in switch {
                    if tag as usize > f.children.len() {
                        return Err(Error::format(
                            at,
                            format!(
                                "{}: variant tag {tag} of {} alternatives",
                                self.name(field),
                                f.children.len()
                            ),
                        ));
                    }
                    tags.push(tag as u8);
                    if tag == 0 {
                        continue;
                    }
                    let next = index.checked_add(1).ok_or_else(|| {
                        Error::format(
                            at,
                            format!("{}: variant item index {index}", self.name(field)),
                        )
                    })?;
                    // The items of one alternative follow each other within the cluster, as ROOT writes them.
                    let range = &mut ranges[tag as usize - 1];
                    match range {
                        Some((_, end)) if *end == index => *end = next,
                        Some((start, end)) => return Err(Error::Unsupported(format!("{}: alternative {} holds items {start} to {end} then {index}, not one run", self.name(field), tag - 1))),
                        None => *range = Some((index, next)),
                    }
                }
                let mut alternatives = Vec::with_capacity(f.children.len());
                let mut pending = false;
                for (k, range) in ranges.into_iter().enumerate() {
                    let (start, end) = range.unwrap_or((0, 0));
                    match self.walk(f.children[k], &[], cluster, start, end)? {
                        Some(data) => alternatives.push(data),
                        None => pending = true,
                    }
                }
                (!pending && self.building).then_some(FieldData::Variant { tags, alternatives })
            }
            Shape::Streamer => {
                let Some((start, ends, _)) = self.offsets(field, cluster, from, to)? else {
                    return Ok(None);
                };
                let end = *ends.last().unwrap_or(&start);
                let Some((bytes, at)) = self.read_raw_bytes(field, cluster, 1, start, end)? else {
                    return Ok(None);
                };
                if !self.building {
                    return Ok(None);
                }
                let offsets = rebase(start, &ends);
                let mut objects = Vec::new();
                for w in offsets.windows(2) {
                    let slice = &bytes[w[0] as usize..w[1] as usize];
                    objects.push(self.parse_streamed(field, &f.type_name, slice, at)?);
                }
                Some(FieldData::Streamed(objects))
            }
        })
    }

    /// Decode one streamed object of `class` from `slice`, lazily building a [`StreamerTable`] from
    /// `nt.streamer_infos` and falling back to the file's cached [`StreamerTable`] if a referenced
    /// class is missing. Deferred `extra_type_info` streamer-info parse errors are surfaced only
    /// when no table holds the needed class.
    fn parse_streamed(
        &mut self,
        field: usize,
        class: &str,
        slice: &[u8],
        at: u64,
    ) -> Result<StreamedObject> {
        let nt = self.nt;
        let is_missing = |res: &Result<StreamedObject>| matches!(res, Err(Error::Unsupported(msg)) if msg.contains("no streamer info"));
        let map_err = |e: Error| match e {
            Error::Format { message, .. } => Error::format(
                at,
                format!("RNTuple {}, field {}: {message}", nt.name, nt.path(field)),
            ),
            other => other,
        };

        let mut last_err: Option<Error> = None;

        // 1. If a merged table was already built on an earlier entry, try it directly.
        if let Some(table) = self.state.merged_streamer_table.as_ref() {
            let res = parse_object(table, class, slice, 0);
            if !is_missing(&res) {
                return res.map_err(map_err);
            }
            last_err = res.err();
        } else if !self.nt.streamer_infos.is_empty() {
            // 2. Try the RNTuple's own extra_type_info StreamerInfos first.
            if self.state.nt_streamer_table.is_none() {
                self.state.nt_streamer_table = Some(StreamerTable::new(&self.nt.streamer_infos));
            }
            let res = parse_object(
                self.state.nt_streamer_table.as_ref().unwrap(),
                class,
                slice,
                0,
            );
            if !is_missing(&res) {
                return res.map_err(map_err);
            }
            last_err = res.err();
        }

        // 3. Fall back to the file's cached StreamerTable (zero disk re-reads after first load).
        if let Some(fb) = self.file_fallback {
            if self.state.file_streamer_table.is_none() {
                self.state.file_streamer_table = Some((fb.table)()?);
            }
            let res = parse_object(
                self.state.file_streamer_table.as_ref().unwrap(),
                class,
                slice,
                0,
            );
            if !is_missing(&res) {
                return res.map_err(map_err);
            }
            last_err = res.err();

            // 4. If both tables had partial definitions (e.g. outer class in RNTuple, inner in TFile), merge once.
            if !self.nt.streamer_infos.is_empty() && self.state.merged_streamer_table.is_none() {
                let file_infos = (fb.infos)()?;
                let mut merged = self.nt.streamer_infos.clone();
                merged.extend(file_infos.iter().cloned());
                self.state.merged_streamer_table = Some(StreamerTable::new(&merged));
                let res = parse_object(
                    self.state.merged_streamer_table.as_ref().unwrap(),
                    class,
                    slice,
                    0,
                );
                if !is_missing(&res) {
                    return res.map_err(map_err);
                }
                last_err = res.err();
            }
        } else if last_err.is_none() {
            let empty = StreamerTable::new(&[]);
            let res = parse_object(&empty, class, slice, 0);
            if !is_missing(&res) {
                return res.map_err(map_err);
            }
            last_err = res.err();
        }

        // 5. If no table had the class and RNTuple extra_type_info had a deferred parse error, surface it now.
        if let Some(ref extra_err) = self.nt.extra_streamer_info_error {
            return Err(Error::format(
                at,
                format!("{}: {extra_err}", self.name(field)),
            ));
        }
        Err(map_err(last_err.unwrap_or_else(|| {
            Error::Unsupported(format!("no streamer info for {class}"))
        })))
    }
}

/// Offsets from 0: `start` and each end, less `start`.
fn rebase(start: u64, ends: &[u64]) -> Vec<u64> {
    std::iter::once(0)
        .chain(ends.iter().map(|e| e - start))
        .collect()
}

/// Identify any `(locator.offset, locator.size)` page spans referenced by >= 2 clusters in `parts`
/// across the columns reachable from `chains`.
///
/// For normal RNTuples whose clusters occupy monotonically disjoint byte intervals on disk, returns
/// an empty set with zero hash-table allocations.
fn find_cross_cluster_duplicated_spans(
    nt: &RNTuple,
    chains: &[Vec<usize>],
    parts: &[(usize, u64, u64)],
) -> HashSet<(u64, u64)> {
    if parts.len() <= 1 {
        return HashSet::new();
    }
    let mut cols: Vec<usize> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    for chain in chains {
        if let Some((&leaf, ancestors)) = chain.split_last() {
            for &anc in ancestors {
                cols.extend_from_slice(&nt.fields[anc].columns);
            }
            stack.push(leaf);
            while let Some(fid) = stack.pop() {
                cols.extend_from_slice(&nt.fields[fid].columns);
                stack.extend_from_slice(&nt.fields[fid].children);
            }
        }
    }
    cols.sort_unstable();
    cols.dedup();
    if cols.is_empty() {
        return HashSet::new();
    }

    // Fast path: check if cluster byte intervals are monotonically non-overlapping.
    let mut prev_max_end = 0u64;
    let mut any_overlap = false;
    for &(cluster, _, _) in parts {
        let mut c_min = u64::MAX;
        let mut c_max = 0u64;
        for &col_id in &cols {
            for page in nt.clusters[cluster].pages(col_id) {
                let end = page.locator.offset.saturating_add(page.locator.size);
                c_min = c_min.min(page.locator.offset);
                c_max = c_max.max(end);
            }
        }
        if c_min < prev_max_end {
            any_overlap = true;
            break;
        }
        if c_max > prev_max_end {
            prev_max_end = c_max;
        }
    }
    if !any_overlap {
        return HashSet::new();
    }

    // Slow path (overlapping or shared cluster locators): find spans shared across >= 2 clusters.
    let mut seen: HashSet<(u64, u64)> = HashSet::new();
    let mut duplicated: HashSet<(u64, u64)> = HashSet::new();
    let mut in_cluster: HashSet<(u64, u64)> = HashSet::new();
    for &(cluster, _, _) in parts {
        in_cluster.clear();
        for &col_id in &cols {
            for page in nt.clusters[cluster].pages(col_id) {
                in_cluster.insert((page.locator.offset, page.locator.size));
            }
        }
        for &span in &in_cluster {
            if !seen.insert(span) {
                duplicated.insert(span);
            }
        }
    }
    duplicated
}

/// Core cluster-by-cluster multi-field reader shared by one-shot `read_field(s)` and persistent
/// [`FieldReader`] / [`RNTupleBatches`].
#[allow(clippy::too_many_arguments)]
fn read_chains<B: ByteSource + ?Sized>(
    source: &B,
    nt: &RNTuple,
    state: &mut CachedState,
    chains: &[Vec<usize>],
    first: u64,
    last: u64,
    file_fallback: Option<&FileStreamerFallback<'_>>,
    threads: usize,
    retain_last_cluster: bool,
) -> Result<Vec<FieldData>> {
    if first > last || last > nt.entries {
        let entry = if first > last { first } else { last };
        return Err(Error::EntryOutOfRange {
            entry: entry.min(i64::MAX as u64) as i64,
            entries: nt.entries.min(i64::MAX as u64) as i64,
        });
    }
    if chains.is_empty() {
        return Ok(Vec::new());
    }
    let at = nt
        .clusters
        .partition_point(|c| c.first_entry + c.entries <= first);
    let parts: Vec<(usize, u64, u64)> = nt.clusters[at..]
        .iter()
        .enumerate()
        .take_while(|(_, c)| c.first_entry < last)
        .filter(|(_, c)| c.entries > 0)
        .map(|(i, c)| {
            (
                at + i,
                first.max(c.first_entry) - c.first_entry,
                last.min(c.first_entry + c.entries) - c.first_entry,
            )
        })
        .collect();

    if parts.is_empty() {
        let mut shared_pages = HashMap::new();
        let duplicated_spans = HashSet::new();
        let mut pass = ClusterPass {
            source,
            nt,
            state,
            shared_pages: &mut shared_pages,
            duplicated_spans: &duplicated_spans,
            wanted: BTreeSet::new(),
            building: true,
            zeros: 0,
            file_fallback,
            threads,
        };
        let mut out = Vec::with_capacity(chains.len());
        for chain in chains {
            let (top, below) = (chain[0], &chain[1..]);
            out.push(
                pass.walk(top, below, None, 0, 0)?
                    .expect("an empty range reads no page"),
            );
        }
        return Ok(out);
    }

    let duplicated_spans = find_cross_cluster_duplicated_spans(nt, chains, &parts);
    let mut shared_pages: HashMap<DecodeKey, Arc<DecodedPage>> = HashMap::new();
    let mut results: Vec<Option<FieldData>> = (0..chains.len()).map(|_| None).collect();
    let mut total_zeros = 0u64;

    for (part_idx, &(cluster, from, to)) in parts.iter().enumerate() {
        if state.cluster != Some(cluster) {
            state.pages.clear();
            state.cluster = Some(cluster);
        }
        let mut pass = ClusterPass {
            source,
            nt,
            state,
            shared_pages: &mut shared_pages,
            duplicated_spans: &duplicated_spans,
            wanted: BTreeSet::new(),
            building: false,
            zeros: total_zeros,
            file_fallback,
            threads,
        };
        loop {
            pass.zeros = total_zeros;
            for chain in chains {
                let (top, below) = (chain[0], &chain[1..]);
                pass.walk(top, below, Some(cluster), from, to)?;
            }
            if pass.wanted.is_empty() {
                break;
            }
            pass.fetch(cluster)?;
        }
        pass.building = true;
        pass.zeros = total_zeros;
        for (i, chain) in chains.iter().enumerate() {
            let (top, below) = (chain[0], &chain[1..]);
            let data = pass
                .walk(top, below, Some(cluster), from, to)?
                .expect("every page wanted is read");
            match &mut results[i] {
                Some(out) => out.extend(data),
                None => results[i] = Some(data),
            }
        }
        total_zeros = pass.zeros;
        if !retain_last_cluster || part_idx + 1 < parts.len() {
            state.pages.clear();
            state.cluster = None;
        }
    }

    Ok(results
        .into_iter()
        .map(|r| r.expect("non-empty parts"))
        .collect())
}

pub(crate) fn read_field<B: ByteSource + ?Sized>(
    source: &B,
    nt: &RNTuple,
    path: &str,
    first: u64,
    last: u64,
) -> Result<FieldData> {
    read_field_with_options(source, nt, path, first, last, None, 1)
}

pub(crate) fn read_field_with_options<B: ByteSource + ?Sized>(
    source: &B,
    nt: &RNTuple,
    path: &str,
    first: u64,
    last: u64,
    file_fallback: Option<&FileStreamerFallback<'_>>,
    threads: usize,
) -> Result<FieldData> {
    let mut out =
        read_fields_with_options(source, nt, &[path], first, last, file_fallback, threads)?;
    Ok(out.pop().expect("one field requested"))
}

pub(crate) fn read_fields_with_options<B: ByteSource + ?Sized>(
    source: &B,
    nt: &RNTuple,
    paths: &[&str],
    first: u64,
    last: u64,
    file_fallback: Option<&FileStreamerFallback<'_>>,
    threads: usize,
) -> Result<Vec<FieldData>> {
    let mut chains = Vec::with_capacity(paths.len());
    for &path in paths {
        let chain = nt.chain(path).ok_or_else(|| {
            Error::KeyNotFound(format!("RNTuple {} has no field {path}", nt.name))
        })?;
        chains.push(chain);
    }
    let mut state = CachedState::default();
    read_chains(
        source,
        nt,
        &mut state,
        &chains,
        first,
        last,
        file_fallback,
        threads,
        false,
    )
}

/// Persistent single-cluster-cached reader for an [`RNTuple`].
///
/// Retains the decoded native-width pages of the most recently accessed cluster across sequential
/// [`read_field`](Self::read_field) / [`read_fields`](Self::read_fields) calls, automatically
/// evicting the previous cluster when advancing into a new cluster. Reading an RNTuple sequentially
/// in small entry batches (for example 1,000 entries per batch) fetches, verifies, decompresses,
/// and decodes every page **once** while bounding cache memory to a single cluster.
pub struct FieldReader<'a, S: ByteSource> {
    file: &'a RootFile<S>,
    nt: &'a RNTuple,
    state: CachedState,
}

impl<'a, S: ByteSource> FieldReader<'a, S> {
    /// Create a persistent cluster-cached reader over `ntuple` backed by `file`.
    pub fn new(file: &'a RootFile<S>, ntuple: &'a RNTuple) -> Self {
        FieldReader {
            file,
            nt: ntuple,
            state: CachedState::default(),
        }
    }

    /// Read one field at `path` over entries `first..last`, reusing any cached decoded pages of the
    /// active cluster.
    pub fn read_field(&mut self, path: &str, first: u64, last: u64) -> Result<FieldData> {
        let mut out = self.read_fields(&[path], first, last)?;
        Ok(out.pop().expect("one field requested"))
    }

    /// Read multiple fields at `paths` over entries `first..last`, reusing any cached decoded pages
    /// of the active cluster.
    pub fn read_fields(&mut self, paths: &[&str], first: u64, last: u64) -> Result<Vec<FieldData>> {
        let mut chains = Vec::with_capacity(paths.len());
        for &path in paths {
            let chain = self.nt.chain(path).ok_or_else(|| {
                Error::KeyNotFound(format!("RNTuple {} has no field {path}", self.nt.name))
            })?;
            chains.push(chain);
        }
        self.read_chains(&chains, first, last)
    }

    /// Read pre-resolved field chains over entries `first..last`.
    fn read_chains(
        &mut self,
        chains: &[Vec<usize>],
        first: u64,
        last: u64,
    ) -> Result<Vec<FieldData>> {
        let table = || self.file.streamer_table();
        let infos = || self.file.cached_streamer_infos();
        let fallback = FileStreamerFallback {
            table: &table,
            infos: &infos,
        };
        read_chains(
            self.file.source(),
            self.nt,
            &mut self.state,
            chains,
            first,
            last,
            Some(&fallback),
            self.file.decompression_threads(),
            true,
        )
    }

    /// Drop all currently cached decoded pages.
    pub fn clear_cache(&mut self) {
        self.state.pages.clear();
        self.state.cluster = None;
    }

    /// The cluster index whose pages are currently cached (`None` when the cache is empty).
    pub fn cached_cluster(&self) -> Option<usize> {
        self.state.cluster
    }

    /// Number of decoded pages currently retained in the active cluster cache.
    pub fn cached_pages(&self) -> usize {
        self.state.pages.len()
    }
}

/// Streaming batch iterator over one or more fields of an [`RNTuple`], backed by a persistent
/// cluster-cached [`FieldReader`] so every on-disk page is fetched and inflated once across
/// sequential batches.
pub struct RNTupleBatches<'a, S: ByteSource> {
    reader: FieldReader<'a, S>,
    chains: Vec<Vec<usize>>,
    cursor: u64,
    end: u64,
    batch_size: u64,
}

impl<'a, S: ByteSource> RNTupleBatches<'a, S> {
    /// Iterate `paths` across all entries `0..ntuple.entries` in batches of `batch_size` entries.
    pub fn new(
        file: &'a RootFile<S>,
        ntuple: &'a RNTuple,
        paths: &[&str],
        batch_size: u64,
    ) -> Result<Self> {
        Self::new_range(file, ntuple, paths, 0, ntuple.entries, batch_size)
    }

    /// Iterate `paths` across entries `first..last` in batches of `batch_size` entries.
    pub fn new_range(
        file: &'a RootFile<S>,
        ntuple: &'a RNTuple,
        paths: &[&str],
        first: u64,
        last: u64,
        batch_size: u64,
    ) -> Result<Self> {
        if first > last || last > ntuple.entries {
            let entry = if first > last { first } else { last };
            return Err(Error::EntryOutOfRange {
                entry: entry.min(i64::MAX as u64) as i64,
                entries: ntuple.entries.min(i64::MAX as u64) as i64,
            });
        }
        let mut chains = Vec::with_capacity(paths.len());
        for &path in paths {
            let chain = ntuple.chain(path).ok_or_else(|| {
                Error::KeyNotFound(format!("RNTuple {} has no field {path}", ntuple.name))
            })?;
            chains.push(chain);
        }
        Ok(RNTupleBatches {
            reader: FieldReader::new(file, ntuple),
            chains,
            cursor: first,
            end: last,
            batch_size: batch_size.max(1),
        })
    }

    /// Entries not yet yielded by this iterator.
    pub fn remaining_entries(&self) -> u64 {
        self.end.saturating_sub(self.cursor)
    }

    /// Access the underlying persistent [`FieldReader`].
    pub fn reader(&self) -> &FieldReader<'a, S> {
        &self.reader
    }

    /// Mutably access the underlying persistent [`FieldReader`].
    pub fn reader_mut(&mut self) -> &mut FieldReader<'a, S> {
        &mut self.reader
    }
}

impl<S: ByteSource> Iterator for RNTupleBatches<'_, S> {
    type Item = Result<Vec<FieldData>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cursor >= self.end {
            return None;
        }
        let first = self.cursor;
        let last = first.saturating_add(self.batch_size).min(self.end);
        self.cursor = last;
        Some(self.reader.read_chains(&self.chains, first, last))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.remaining_entries().div_ceil(self.batch_size);
        let lo = usize::try_from(rem).unwrap_or(usize::MAX);
        let hi = usize::try_from(rem).ok();
        (lo, hi)
    }
}

impl<S: ByteSource> FusedIterator for RNTupleBatches<'_, S> {}
