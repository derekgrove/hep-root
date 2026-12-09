//! One field over a range of entries. Each cluster is read on its own, in cluster-local element indices (index and
//! switch columns count from the start of their cluster). The pages wanted are found level by level: those of the
//! field's own columns and of the index columns of its collections first, then, from the offsets they hold, those
//! of the items, and so on down; each level's pages are fetched in one coalesced read.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use super::column::{append, compatible, decode, packed_len, ColumnType, Elements};
use super::format::xxh3;
use super::{inflate, read_blobs, representations, BlobBytes, Field, RNTuple, Structure, MAX_ZEROS_PER_READ};
use crate::bulk::Values;
use crate::columns::Kind;
use crate::error::{Error, Result};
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
    Collection { offsets: Vec<u64>, items: Box<FieldData> },
    /// `std::optional` or `std::unique_ptr`: whether each value holds one; `items` holds those held, in order.
    Optional { valid: Vec<bool>, items: Box<FieldData> },
    /// A fixed-size array (`std::array<T, N>`, a C array; `std::bitset<N>`, as `N` booleans from the least
    /// significant bit): `items` holds `size` per value.
    Array { size: usize, items: Box<FieldData> },
    /// A record (a class or struct, `std::pair`, `std::tuple`, an untyped record): its members (base classes as
    /// `:_0`, `:_1`, ...) in field order, each over the same `len` values.
    Record { len: usize, fields: Vec<(String, FieldData)> },
    /// `std::variant`: `tags[i]` is 0 when value `i` holds nothing, else 1 plus the alternative it holds;
    /// `alternatives[k]` holds the values of alternative `k`, in order.
    Variant { tags: Vec<u8>, alternatives: Vec<FieldData> },
    /// An object stored by the ROOT streamer (`Structure::Streamer`), parsed via the RNTuple's (and file's)
    /// `TStreamerInfo` records into one [`StreamedObject`] per value.
    Streamed(Vec<StreamedObject>),
}

impl FieldData {
    /// The number of values.
    pub fn len(&self) -> usize {
        match self {
            FieldData::Values(v) => v.bytes.len() / v.kind.size(),
            FieldData::Strings { offsets, .. } | FieldData::Collection { offsets, .. } => offsets.len().saturating_sub(1),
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
                FieldData::Values(values) => Some(Values { counts: Some(offsets.windows(2).map(|w| (w[1] - w[0]) as usize).collect()), ..values }),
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
            (FieldData::Strings { offsets: ao, bytes: ab }, FieldData::Strings { offsets: bo, bytes: bb }) => {
                offsets(ao, bo);
                ab.extend(bb);
                Ok(())
            }
            (FieldData::Collection { offsets: ao, items: ai }, FieldData::Collection { offsets: bo, items: bi }) => {
                offsets(ao, bo);
                ai.extend_checked(*bi)
            }
            (FieldData::Optional { valid: av, items: ai }, FieldData::Optional { valid: bv, items: bi }) => {
                av.extend(bv);
                ai.extend_checked(*bi)
            }
            (FieldData::Array { size: asz, items: ai }, FieldData::Array { size: bsz, items: bi }) => {
                if *asz != bsz {
                    return Err(Error::Unsupported(format!(
                        "RNTuple fixed-array size mismatch across files: {asz} vs {bsz}"
                    )));
                }
                ai.extend_checked(*bi)
            }
            (FieldData::Record { len: al, fields: af }, FieldData::Record { len: bl, fields: bf }) => {
                if af.len() != bf.len() || af.iter().zip(&bf).any(|((an, _), (bn, _))| an != bn) {
                    return Err(Error::Unsupported("RNTuple record fields differ across files".into()));
                }
                *al += bl;
                for ((_, a), (_, b)) in af.iter_mut().zip(bf) {
                    a.extend_checked(b)?;
                }
                Ok(())
            }
            (FieldData::Variant { tags: at, alternatives: aa }, FieldData::Variant { tags: bt, alternatives: ba }) => {
                if aa.len() != ba.len() {
                    return Err(Error::Unsupported("RNTuple variant alternatives differ across files".into()));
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
            _ => Err(Error::Unsupported("RNTuple field structure differs across files".into())),
        }
    }

    /// Append the values of `other`, read from the same field.
    fn extend(&mut self, other: FieldData) {
        self.extend_checked(other).expect("one field reads to one shape");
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
    let name = || format!("RNTuple {}, field {} ({})", nt.name, nt.path(f.id), if f.type_name.is_empty() { "untyped" } else { &f.type_name });
    let refuse = |why: String| Err(Error::Unsupported(format!("{}: {why}", name())));
    let malformed = |why: String| Err(Error::format(nt.anchor.seek_header, format!("{}: {why}", name())));
    let reps = representations(nt, f);
    if reps.keys().enumerate().any(|(i, r)| i != *r as usize) {
        return malformed(format!("column representations {:?} are not numbered from 0", reps.keys().collect::<Vec<_>>()));
    }
    let width = reps.values().next().map_or(0, Vec::len);
    if reps.values().any(|r| r.len() != width) {
        return malformed("its column representations hold different numbers of columns".into());
    }
    for &c in &f.columns {
        let column = &nt.columns[c];
        match column.column_type.bit_range() {
            None => return refuse(format!("column {c} is of type {:?}, which this format version does not define", column.column_type)),
            Some((lo, hi)) if column.bits < lo || column.bits > hi => return malformed(format!("column {c} of type {:?} has {} bits per element", column.column_type, column.bits)),
            _ => {}
        }
        if column.column_type == ColumnType::Real32Quant && !column.value_range.is_some_and(|(min, max)| min.is_finite() && max.is_finite() && min < max) {
            return malformed(format!("quantized column {c} has the value range {:?}", column.value_range));
        }
    }
    // The type of the `i`-th column of every representation.
    let types = |i: usize| reps.values().map(move |r| nt.columns[r[i]].column_type);
    let index = || width == 1 && types(0).all(ColumnType::is_index);
    let children = f.children.len();
    match f.structure {
        Structure::Streamer => {
            if width == 2 && children == 0 && types(0).all(ColumnType::is_index) && types(1).all(|t| t == ColumnType::Byte) {
                Ok(Shape::Streamer)
            } else {
                refuse(format!(
                    "a streamer field with {children} subfields and columns {:?}",
                    f.columns.iter().map(|&c| nt.columns[c].column_type).collect::<Vec<_>>()
                ))
            }
        }
        Structure::Unknown(code) => refuse(format!("structural role {code:#x}, which this format version does not define")),
        Structure::Collection if index() && children == 1 => {
            let optional = f.type_name.starts_with("std::optional<") || f.type_name.starts_with("std::unique_ptr<");
            Ok(if optional { Shape::Optional } else { Shape::Collection })
        }
        Structure::Record if width == 0 => Ok(Shape::Record),
        Structure::Variant if width == 1 && types(0).all(|t| t == ColumnType::Switch) && (1..=125).contains(&children) => Ok(Shape::Variant),
        Structure::Plain if f.repetitions > 0 => {
            let size = usize::try_from(f.repetitions).map_err(|_| Error::Unsupported(format!("{}: {} repetitions", name(), f.repetitions)))?;
            if width == 0 && children == 1 {
                Ok(Shape::Array(size))
            } else if width == 1 && children == 0 && f.type_name.starts_with("std::bitset<") && types(0).all(|t| compatible(Kind::Bool, false, t)) {
                Ok(Shape::Bits(size))
            } else {
                refuse(format!("a repetitive field with {width} columns and {children} subfields"))
            }
        }
        Structure::Plain if f.type_name == "std::string" => {
            if width == 2 && children == 0 && types(0).all(ColumnType::is_index) && types(1).all(|t| t == ColumnType::Char) {
                Ok(Shape::String)
            } else {
                refuse(format!("a string with columns {:?}", f.columns.iter().map(|&c| nt.columns[c].column_type).collect::<Vec<_>>()))
            }
        }
        Structure::Plain if f.type_name.starts_with("ROOT::RNTupleCardinality<") => match f.type_name.as_str() {
            "ROOT::RNTupleCardinality<std::uint32_t>" if index() => Ok(Shape::Cardinality(Kind::U32)),
            "ROOT::RNTupleCardinality<std::uint64_t>" if index() => Ok(Shape::Cardinality(Kind::U64)),
            _ => refuse(format!("a cardinality of {width} columns")),
        },
        Structure::Plain if width == 0 && children == 1 => Ok(Shape::Wrapper),
        Structure::Plain if width == 1 && children == 0 => match kind_of(&f.type_name) {
            Some((kind, byte)) if types(0).all(|t| compatible(kind, byte, t)) => Ok(Shape::Leaf(kind)),
            Some((kind, byte)) => refuse(format!("a number stored in a {:?} column", types(0).find(|&t| !compatible(kind, byte, t)).unwrap())),
            None => refuse("a type this reader does not interpret".into()),
        },
        _ => refuse(format!("a {:?} field with {width} columns and {children} subfields", f.structure)),
    }
}

/// Elements of one column as read: its type in the cluster, the elements and where its first page lies.
struct Got {
    column_type: ColumnType,
    elements: Elements,
    at: u64,
}

/// (cluster, physical column, page).
type PageKey = (usize, usize, usize);

/// Cached file-level `StreamerTable` / `StreamerInfo` loaders passed from `RootFile`.
pub(crate) struct FileStreamerFallback<'a> {
    pub(crate) table: &'a dyn Fn() -> Result<Arc<StreamerTable>>,
    pub(crate) infos: &'a dyn Fn() -> Result<Arc<Vec<StreamerInfo>>>,
}

struct Reader<'a, B: ByteSource + ?Sized> {
    source: &'a B,
    nt: &'a RNTuple,
    /// Pages read, decoded (shared via `Arc` when multiple page entries share an identical locator/spec).
    pages: HashMap<PageKey, Arc<Elements>>,
    /// Pages found missing on this pass.
    wanted: BTreeSet<PageKey>,
    /// Whether this pass builds the values (all pages are read) or only finds the pages wanted.
    building: bool,
    shapes: HashMap<usize, Shape>,
    /// Elements made up of zeros across this pass (deferred columns), cumulatively at most `MAX_ZEROS_PER_READ`.
    zeros: u64,
    /// Streamer table built lazily from `nt.streamer_infos` (only when non-empty).
    nt_streamer_table: Option<StreamerTable>,
    /// Cached file-level streamer table fetched via `RootFile::streamer_table` on fallback.
    file_streamer_table: Option<Arc<StreamerTable>>,
    /// Combined table of `nt.streamer_infos` + cached file-level infos, built only when a class
    /// requires definitions from both tables simultaneously.
    merged_streamer_table: Option<StreamerTable>,
    /// Optional provider of cached file-level `StreamerTable`/`StreamerInfo`s.
    file_fallback: Option<&'a FileStreamerFallback<'a>>,
    /// Configured decompression thread count (`0` = auto, `1` = single-threaded).
    threads: usize,
}

impl<B: ByteSource + ?Sized> Reader<'_, B> {
    fn name(&self, field: usize) -> String {
        format!("RNTuple {}, field {}", self.nt.name, self.nt.path(field))
    }

    fn shape(&mut self, field: usize) -> Result<Shape> {
        if let Some(shape) = self.shapes.get(&field) {
            return Ok(*shape);
        }
        let shape = shape(self.nt, &self.nt.fields[field])?;
        self.shapes.insert(field, shape);
        Ok(shape)
    }

    /// The columns of the representation of `field` that holds `cluster` (exactly one does).
    fn columns(&self, field: usize, cluster: usize) -> Result<Vec<usize>> {
        let (nt, c) = (self.nt, &self.nt.clusters[cluster]);
        let mut primary = Vec::new();
        for (r, columns) in representations(nt, &nt.fields[field]) {
            let suppressed = columns.iter().map(|&id| c.range(nt, id).map(|r| r.suppressed as usize)).sum::<Result<usize>>()?;
            if suppressed == 0 {
                primary.push(columns);
            } else if suppressed < columns.len() {
                return Err(Error::format(self.nt.anchor.seek_footer, format!("{}: representation {r} is suppressed in part in cluster {cluster}", self.name(field))));
            }
        }
        match primary.len() {
            1 => Ok(primary.pop().unwrap()),
            n => Err(Error::format(self.nt.anchor.seek_footer, format!("{}: {n} column representations hold cluster {cluster}, one should", self.name(field)))),
        }
    }

    /// Elements `from..to` (cluster-local) of the `index`-th column of `field` in `cluster`; `None` when a page is
    /// not read yet (it is then wanted). With `collect` false the pages are only looked up (a pass finding pages).
    fn column(&mut self, field: usize, cluster: Option<usize>, index: usize, from: u64, to: u64, collect: bool) -> Result<Option<Got>> {
        let nt = self.nt;
        let (Some(cluster), true) = (cluster, from < to) else {
            let c = &nt.columns[representations(nt, &nt.fields[field])[&0][index]];
            let elements = Elements::zeros(c.column_type, 0).map_err(|m| Error::Unsupported(format!("{}: {m}", self.name(field))))?;
            return Ok(Some(Got { column_type: c.column_type, elements, at: 0 }));
        };
        let id = self.columns(field, cluster)?[index];
        let column = &nt.columns[id];
        let range = nt.clusters[cluster].range(nt, id)?;
        let at = range.pages.first().map_or(nt.anchor.seek_footer, |p| p.locator.offset);
        if range.unknown_zeros {
            return Err(Error::Unsupported(format!("{}: column {id} is deferred inside a collection or variant (format 1.1's nested deferred columns)", self.name(field))));
        }
        if to > range.elements() {
            let c = &nt.clusters[cluster];
            let (held, name) = (range.elements(), self.name(field));
            let entries = format!("entries {} to {}", c.first_entry, c.first_entry + c.entries);
            return Err(Error::format(at, format!("{name}: column {id} holds {held} elements in cluster {cluster} ({entries}), elements {from} to {to} are asked for")));
        }
        let mut out: Option<Elements> = None;
        if from < range.zeros {
            // The elements before a deferred column's first read as logical zeros directly in decoded
            // space (0, 0.0, false, (0, 0)), matching ROOT 6.38.04 even for Real32Quant.
            let n = to.min(range.zeros) - from;
            self.zeros = self.zeros.saturating_add(n);
            if self.zeros > MAX_ZEROS_PER_READ {
                let c = &nt.clusters[cluster];
                let entries = format!("entries {} to {}", c.first_entry, c.first_entry + c.entries);
                return Err(Error::Unsupported(format!("{}: the entries asked for hold more than {MAX_ZEROS_PER_READ} elements of columns added while writing, before their first (they read as zeros; cluster {cluster}, {entries}): ask for fewer entries per call", self.name(field))));
            }
            if collect {
                out = Some(Elements::zeros(column.column_type, n as usize).map_err(|m| Error::format(at, format!("{}: {m}", self.name(field))))?);
            }
        }
        let low = from.max(range.zeros);
        let mut missing = false;
        if low < to {
            let first = range.starts.partition_point(|&s| s <= low) - 1;
            for page in first..range.pages.len() {
                let (start, end) = (range.starts[page], range.starts[page + 1]);
                if start >= to {
                    break;
                }
                match self.pages.get(&(cluster, id, page)) {
                    Some(elements) if collect && !missing => {
                        let part = elements.slice((low.max(start) - start) as usize, (to.min(end) - start) as usize);
                        match &mut out {
                            Some(out) => out.extend(part),
                            None => out = Some(part),
                        }
                    }
                    Some(_) => {}
                    None => {
                        missing = true;
                        self.wanted.insert((cluster, id, page));
                    }
                }
            }
        }
        Ok(match (missing, out) {
            (false, Some(elements)) => Some(Got { column_type: column.column_type, elements, at }),
            _ => None,
        })
    }

    /// The offsets of an index column for values `from..to`: where the first value's items start and where each
    /// value's end; `None` when a page is not read yet.
    fn offsets(&mut self, field: usize, cluster: Option<usize>, from: u64, to: u64) -> Result<Option<(u64, Vec<u64>, u64)>> {
        if from == to {
            return Ok(Some((0, Vec::new(), 0)));
        }
        let Some(got) = self.column(field, cluster, 0, from.saturating_sub(1), to, true)? else { return Ok(None) };
        let values = got.elements.unsigned().expect("index columns decode to unsigned integers");
        let (start, ends) = if from > 0 { (values[0], &values[1..]) } else { (0, values) };
        let mut last = start;
        for &end in ends {
            if end < last {
                return Err(Error::format(got.at, format!("{}: collection offsets decrease ({last} then {end}) in cluster {}", self.name(field), cluster.unwrap_or(0))));
            }
            last = end;
        }
        Ok(Some((start, ends.to_vec(), got.at)))
    }

    /// Read every page wanted, deduplicating identical page locators (and identical decode specs)
    /// before fetching, verifying, decompressing, and decoding them.
    fn fetch(&mut self) -> Result<()> {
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

        let nt = self.nt;
        let keys: Vec<PageKey> = std::mem::take(&mut self.wanted).into_iter().collect();
        let mut unique_spans: Vec<(u64, u64)> = Vec::new();
        let mut span_map: HashMap<(u64, u64), usize> = HashMap::new();
        let mut unique_decodes: Vec<(PageKey, usize)> = Vec::new();
        let mut decode_map: HashMap<DecodeKey, usize> = HashMap::new();
        let mut key_to_decode: Vec<usize> = Vec::with_capacity(keys.len());

        for &(cluster, column, page_idx) in &keys {
            let page = &nt.clusters[cluster].columns[column].pages[page_idx];
            let col = &nt.columns[column];
            let size = page
                .locator
                .size
                .checked_add(if page.checksum { 8 } else { 0 })
                .ok_or_else(|| Error::format(page.locator.offset, format!("{}: page size overflows", self.name(col.field))))?;
            let span = (page.locator.offset, size);
            let span_idx = match span_map.get(&span) {
                Some(&idx) => idx,
                None => {
                    let idx = unique_spans.len();
                    span_map.insert(span, idx);
                    unique_spans.push(span);
                    idx
                }
            };
            let dkey = DecodeKey {
                offset: page.locator.offset,
                size,
                checksum: page.checksum,
                elements: page.elements,
                column_type: col.column_type,
                bits: col.bits,
                value_range: col.value_range.map(|(a, b)| (a.to_bits(), b.to_bits())),
            };
            let decode_idx = match decode_map.get(&dkey) {
                Some(&idx) => idx,
                None => {
                    let idx = unique_decodes.len();
                    decode_map.insert(dkey, idx);
                    unique_decodes.push(((cluster, column, page_idx), span_idx));
                    idx
                }
            };
            key_to_decode.push(decode_idx);
        }

        let raws = read_blobs(self.source, &unique_spans, nt.anchor.max_key_size, "an RNTuple page")?;
        let total_bytes: usize = unique_decodes
            .iter()
            .map(|&(_, span_idx)| raws[span_idx].len())
            .fold(0usize, usize::saturating_add);
        let items: Vec<(PageKey, BlobBytes)> = unique_decodes
            .into_iter()
            .map(|(pk, span_idx)| (pk, raws[span_idx].clone()))
            .collect();
        let decoded: Vec<Arc<Elements>> = crate::parallel::try_map_indexed(self.threads, total_bytes, items, |_, ((cluster, id, index), raw)| {
            let page = nt.clusters[cluster].columns[id].pages[index];
            let column = &nt.columns[id];
            let what = format!("RNTuple {}, field {}, page {index} of column {id} in cluster {cluster}", nt.name, nt.path(column.field));
            let at = page.locator.offset;
            let (body, tail) = raw.split_at(page.locator.size as usize);
            if page.checksum {
                let stored = u64::from_le_bytes(tail.try_into().unwrap());
                let actual = xxh3(body);
                if actual != stored {
                    return Err(Error::format(at, format!("{what}: checksum {stored:016x} does not match the page ({actual:016x})")));
                }
            }
            let len = packed_len(page.elements as u64, column.bits).ok_or_else(|| Error::format(at, format!("{what}: {} elements", page.elements)))?;
            let data = inflate(body, len, &what, at)?;
            let elements = decode(column.column_type, column.bits, column.value_range, &data, page.elements as usize)
                .map_err(|m| Error::format(at, format!("{what}: {m}")))?;
            Ok(Arc::new(elements))
        })?;
        for (key, decode_idx) in keys.into_iter().zip(key_to_decode) {
            self.pages.insert(key, Arc::clone(&decoded[decode_idx]));
        }
        Ok(())
    }

    /// Values `from..to` (cluster-local) of `field` in `cluster`, of `below` only when it is given (the IDs from
    /// one of the field's subfields down to the one asked for). `None` on a pass that only finds pages.
    fn walk(&mut self, field: usize, below: &[usize], cluster: Option<usize>, from: u64, to: u64) -> Result<Option<FieldData>> {
        let shape = self.shape(field)?;
        let nt = self.nt;
        let f = &nt.fields[field];
        let n = usize::try_from(to - from).map_err(|_| Error::Unsupported(format!("{}: {} values", self.name(field), to - from)))?;
        let times = |value: u64, size: usize| value.checked_mul(size as u64).ok_or_else(|| Error::format(0, format!("{}: {value} values of {size} overflow", self.name(field))));
        let child = |k: usize| -> (usize, &[usize]) {
            match below.split_first() {
                Some((&next, rest)) => (next, rest),
                None => (f.children[k], &[]),
            }
        };
        Ok(match shape {
            Shape::Leaf(kind) => {
                let Some(got) = self.column(field, cluster, 0, from, to, self.building)? else { return Ok(None) };
                Some(FieldData::Values(self.values(field, kind, got)?))
            }
            Shape::Bits(size) => {
                let Some(got) = self.column(field, cluster, 0, times(from, size)?, times(to, size)?, self.building)? else { return Ok(None) };
                Some(FieldData::Array { size, items: Box::new(FieldData::Values(self.values(field, Kind::Bool, got)?)) })
            }
            Shape::String => {
                let Some((start, ends, _)) = self.offsets(field, cluster, from, to)? else { return Ok(None) };
                let end = *ends.last().unwrap_or(&start);
                let Some(got) = self.column(field, cluster, 1, start, end, self.building)? else { return Ok(None) };
                let Elements::Signed(chars) = got.elements else { unreachable!("Char columns decode to signed integers") };
                Some(FieldData::Strings { offsets: rebase(start, &ends), bytes: chars.into_iter().map(|c| c as u8).collect() })
            }
            Shape::Cardinality(kind) => {
                let Some((start, ends, at)) = self.offsets(field, cluster, from, to)? else { return Ok(None) };
                let mut bytes = Vec::with_capacity(n * kind.size());
                let mut last = start;
                for end in ends {
                    let size = end - last;
                    last = end;
                    match kind {
                        Kind::U32 => {
                            let wrong = || Error::format(at, format!("{}: a collection of {size} items is not a 32-bit size", self.name(field)));
                            bytes.extend(u32::try_from(size).map_err(|_| wrong())?.to_le_bytes())
                        }
                        _ => bytes.extend(size.to_le_bytes()),
                    }
                }
                Some(FieldData::Values(Values { kind, bytes, counts: None }))
            }
            Shape::Collection | Shape::Optional => {
                let Some((start, ends, at)) = self.offsets(field, cluster, from, to)? else { return Ok(None) };
                let end = *ends.last().unwrap_or(&start);
                let (id, rest) = child(0);
                let Some(items) = self.walk(id, rest, cluster, start, end)? else { return Ok(None) };
                let offsets = rebase(start, &ends);
                if shape == Shape::Collection {
                    Some(FieldData::Collection { offsets, items: Box::new(items) })
                } else {
                    let counts = offsets.windows(2).map(|w| w[1] - w[0]);
                    let valid = counts.map(|c| if c <= 1 { Ok(c == 1) } else { Err(Error::format(at, format!("{}: an optional value holds {c} items", self.name(field)))) }).collect::<Result<_>>()?;
                    Some(FieldData::Optional { valid, items: Box::new(items) })
                }
            }
            Shape::Array(size) => {
                let (id, rest) = child(0);
                let Some(items) = self.walk(id, rest, cluster, times(from, size)?, times(to, size)?)? else { return Ok(None) };
                Some(FieldData::Array { size, items: Box::new(items) })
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
                (!pending).then_some(FieldData::Record { len: n, fields })
            }
            Shape::Variant => {
                if !below.is_empty() {
                    return Err(Error::Unsupported(format!("{}: an alternative of a variant is read with the variant, not on its own", self.name(field))));
                }
                let Some(got) = self.column(field, cluster, 0, from, to, true)? else { return Ok(None) };
                let Elements::Switch(switch) = got.elements else { unreachable!("Switch columns decode to switches") };
                let mut tags = Vec::with_capacity(n);
                let mut ranges: Vec<Option<(u64, u64)>> = vec![None; f.children.len()];
                for (index, tag) in switch {
                    if tag as usize > f.children.len() {
                        return Err(Error::format(got.at, format!("{}: variant tag {tag} of {} alternatives", self.name(field), f.children.len())));
                    }
                    tags.push(tag as u8);
                    if tag == 0 {
                        continue;
                    }
                    let next = index.checked_add(1).ok_or_else(|| Error::format(got.at, format!("{}: variant item index {index}", self.name(field))))?;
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
                let Some((start, ends, _)) = self.offsets(field, cluster, from, to)? else { return Ok(None) };
                let end = *ends.last().unwrap_or(&start);
                let Some(got) = self.column(field, cluster, 1, start, end, self.building)? else { return Ok(None) };
                if !self.building {
                    return Ok(None);
                }
                let Elements::Unsigned(raw_bytes) = got.elements else { unreachable!("Byte columns decode to unsigned integers") };
                let bytes: Vec<u8> = raw_bytes.into_iter().map(|b| b as u8).collect();
                let offsets = rebase(start, &ends);
                let mut objects = Vec::new();
                for w in offsets.windows(2) {
                    let slice = &bytes[w[0] as usize..w[1] as usize];
                    objects.push(self.parse_streamed(field, &f.type_name, slice, got.at)?);
                }
                Some(FieldData::Streamed(objects))
            }
        })
    }

    /// Decode one streamed object of `class` from `slice`, lazily building a [`StreamerTable`] from
    /// `nt.streamer_infos` and falling back to the file's cached [`StreamerTable`] if a referenced
    /// class is missing. Deferred `extra_type_info` streamer-info parse errors are surfaced only
    /// when no table holds the needed class.
    fn parse_streamed(&mut self, field: usize, class: &str, slice: &[u8], at: u64) -> Result<StreamedObject> {
        let nt = self.nt;
        let is_missing = |res: &Result<StreamedObject>| matches!(res, Err(Error::Unsupported(msg)) if msg.contains("no streamer info"));
        let map_err = |e: Error| match e {
            Error::Format { message, .. } => Error::format(at, format!("RNTuple {}, field {}: {message}", nt.name, nt.path(field))),
            other => other,
        };

        let mut last_err: Option<Error> = None;

        // 1. If a merged table was already built on an earlier entry, try it directly.
        if let Some(table) = self.merged_streamer_table.as_ref() {
            let res = parse_object(table, class, slice, 0);
            if !is_missing(&res) {
                return res.map_err(map_err);
            }
            last_err = res.err();
        } else if !self.nt.streamer_infos.is_empty() {
            // 2. Try the RNTuple's own extra_type_info StreamerInfos first.
            if self.nt_streamer_table.is_none() {
                self.nt_streamer_table = Some(StreamerTable::new(&self.nt.streamer_infos));
            }
            let res = parse_object(self.nt_streamer_table.as_ref().unwrap(), class, slice, 0);
            if !is_missing(&res) {
                return res.map_err(map_err);
            }
            last_err = res.err();
        }

        // 3. Fall back to the file's cached StreamerTable (zero disk re-reads after first load).
        if let Some(fb) = self.file_fallback {
            if self.file_streamer_table.is_none() {
                self.file_streamer_table = Some((fb.table)()?);
            }
            let res = parse_object(self.file_streamer_table.as_ref().unwrap(), class, slice, 0);
            if !is_missing(&res) {
                return res.map_err(map_err);
            }
            last_err = res.err();

            // 4. If both tables had partial definitions (e.g. outer class in RNTuple, inner in TFile), merge once.
            if !self.nt.streamer_infos.is_empty() && self.merged_streamer_table.is_none() {
                let file_infos = (fb.infos)()?;
                let mut merged = self.nt.streamer_infos.clone();
                merged.extend(file_infos.iter().cloned());
                self.merged_streamer_table = Some(StreamerTable::new(&merged));
                let res = parse_object(self.merged_streamer_table.as_ref().unwrap(), class, slice, 0);
                if !is_missing(&res) {
                    return res.map_err(map_err);
                }
                last_err = res.err();
            }
        } else if last_err.is_none() {
            // Neither nt.streamer_infos nor file_fallback is available; let parse_object produce the standard error
            // (which also handles built-in hand-written streamers like TObject, TNamed, TList, TExMap, etc.).
            let empty = StreamerTable::new(&[]);
            let res = parse_object(&empty, class, slice, 0);
            if !is_missing(&res) {
                return res.map_err(map_err);
            }
            last_err = res.err();
        }

        // 5. If no table had the class and RNTuple extra_type_info had a deferred parse error, surface it now.
        if let Some(ref extra_err) = self.nt.extra_streamer_info_error {
            return Err(Error::format(at, format!("{}: {extra_err}", self.name(field))));
        }
        Err(map_err(last_err.unwrap_or_else(|| Error::Unsupported(format!("no streamer info for {class}")))))
    }

    /// The elements of a number column as `kind`, little-endian.
    fn values(&self, field: usize, kind: Kind, got: Got) -> Result<Values> {
        let mut bytes = Vec::with_capacity(got.elements.len() * kind.size());
        append(&got.elements, got.column_type, kind, &mut bytes).map_err(|m| Error::format(got.at, format!("{}: {m}", self.name(field))))?;
        Ok(Values { kind, bytes, counts: None })
    }
}

/// Offsets from 0: `start` and each end, less `start`.
fn rebase(start: u64, ends: &[u64]) -> Vec<u64> {
    std::iter::once(0).chain(ends.iter().map(|e| e - start)).collect()
}

pub(crate) fn read_field<B: ByteSource + ?Sized>(source: &B, nt: &RNTuple, path: &str, first: u64, last: u64) -> Result<FieldData> {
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
    let mut out = read_fields_with_options(source, nt, &[path], first, last, file_fallback, threads)?;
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
        let chain = nt.chain(path).ok_or_else(|| Error::KeyNotFound(format!("RNTuple {} has no field {path}", nt.name)))?;
        chains.push(chain);
    }
    if first > last || last > nt.entries {
        let entry = if first > last { first } else { last };
        return Err(Error::EntryOutOfRange { entry: entry.min(i64::MAX as u64) as i64, entries: nt.entries.min(i64::MAX as u64) as i64 });
    }
    if chains.is_empty() {
        return Ok(Vec::new());
    }
    let at = nt.clusters.partition_point(|c| c.first_entry + c.entries <= first);
    let parts: Vec<(usize, u64, u64)> = nt.clusters[at..]
        .iter()
        .enumerate()
        .take_while(|(_, c)| c.first_entry < last)
        .filter(|(_, c)| c.entries > 0)
        .map(|(i, c)| (at + i, first.max(c.first_entry) - c.first_entry, last.min(c.first_entry + c.entries) - c.first_entry))
        .collect();
    let mut reader = Reader {
        source,
        nt,
        pages: HashMap::new(),
        wanted: BTreeSet::new(),
        building: false,
        shapes: HashMap::new(),
        zeros: 0,
        nt_streamer_table: None,
        file_streamer_table: None,
        merged_streamer_table: None,
        file_fallback,
        threads,
    };
    loop {
        reader.zeros = 0;
        for chain in &chains {
            let (top, below) = (chain[0], &chain[1..]);
            for &(cluster, from, to) in &parts {
                reader.walk(top, below, Some(cluster), from, to)?;
            }
        }
        if reader.wanted.is_empty() {
            break;
        }
        reader.fetch()?;
    }
    reader.building = true;
    reader.zeros = 0;
    let mut results = Vec::with_capacity(chains.len());
    for chain in &chains {
        let (top, below) = (chain[0], &chain[1..]);
        let mut out: Option<FieldData> = None;
        for &(cluster, from, to) in &parts {
            let data = reader.walk(top, below, Some(cluster), from, to)?.expect("every page wanted is read");
            match &mut out {
                Some(out) => out.extend(data),
                None => out = Some(data),
            }
        }
        results.push(match out {
            Some(out) => out,
            None => reader.walk(top, below, None, 0, 0)?.expect("an empty range reads no page"),
        });
    }
    Ok(results)
}
