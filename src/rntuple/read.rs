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
use std::ops::Range;
use std::sync::Arc;

use super::column::{
    append_decoded_slice, compatible, decode_page, packed_len, ColumnType, DecodedPage,
};
use super::format::{xxh3, Locator};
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
        use FieldData::*;
        fn append_offsets(own: &mut Vec<u64>, more: Vec<u64>) {
            let base = *own.last().unwrap_or(&0);
            own.extend(more.into_iter().skip(1).map(|offset| offset + base));
        }
        let differ = |what: String| Err(Error::Unsupported(format!("RNTuple {what}")));
        match (self, other) {
            (Values(own), Values(more)) => {
                if own.kind != more.kind {
                    let (own, more) = (own.kind, more.kind);
                    return differ(format!(
                        "field type mismatch across files: {own:?} vs {more:?}"
                    ));
                }
                own.bytes.extend(more.bytes);
            }
            (
                Strings { offsets, bytes },
                Strings {
                    offsets: more,
                    bytes: more_bytes,
                },
            ) => {
                append_offsets(offsets, more);
                bytes.extend(more_bytes);
            }
            (
                Collection { offsets, items },
                Collection {
                    offsets: more,
                    items: more_items,
                },
            ) => {
                append_offsets(offsets, more);
                items.extend_checked(*more_items)?;
            }
            (
                Optional { valid, items },
                Optional {
                    valid: more,
                    items: more_items,
                },
            ) => {
                valid.extend(more);
                items.extend_checked(*more_items)?;
            }
            (
                Array { size, items },
                Array {
                    size: other,
                    items: more,
                },
            ) => {
                if *size != other {
                    return differ(format!(
                        "fixed-array size mismatch across files: {size} vs {other}"
                    ));
                }
                items.extend_checked(*more)?;
            }
            (
                Record { len, fields },
                Record {
                    len: more,
                    fields: others,
                },
            ) => {
                let names = |(own, other): (&(String, _), &(String, _))| own.0 == other.0;
                if fields.len() != others.len() || !fields.iter().zip(&others).all(names) {
                    return differ("record fields differ across files".into());
                }
                *len += more;
                for ((_, own), (_, more)) in fields.iter_mut().zip(others) {
                    own.extend_checked(more)?;
                }
            }
            (
                Variant { tags, alternatives },
                Variant {
                    tags: more,
                    alternatives: others,
                },
            ) => {
                if alternatives.len() != others.len() {
                    return differ("variant alternatives differ across files".into());
                }
                tags.extend(more);
                for (own, more) in alternatives.iter_mut().zip(others) {
                    own.extend_checked(more)?;
                }
            }
            (Streamed(own), Streamed(more)) => own.extend(more),
            _ => return differ("field structure differs across files".into()),
        }
        Ok(())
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
    let type_name = f.type_name.as_str();
    let name = || {
        let type_name = if type_name.is_empty() {
            "untyped"
        } else {
            type_name
        };
        format!("{} ({type_name})", nt.describe(f.id))
    };
    let refuse = |why: String| Err(Error::Unsupported(format!("{}: {why}", name())));
    let malformed = |why: String| {
        let why = format!("{}: {why}", name());
        Err(Error::format(nt.anchor.seek_header, why))
    };
    let reps = representations(nt, f);
    if reps.keys().enumerate().any(|(i, r)| i != *r as usize) {
        let numbers: Vec<_> = reps.keys().collect();
        return malformed(format!(
            "column representations {numbers:?} are not numbered from 0"
        ));
    }
    let width = reps.values().next().map_or(0, Vec::len);
    if reps.values().any(|r| r.len() != width) {
        return malformed("its column representations hold different numbers of columns".into());
    }
    for &c in &f.columns {
        let column = &nt.columns[c];
        let column_type = column.column_type;
        let Some((lo, hi)) = column_type.bit_range() else {
            let why = "which this format version does not define";
            return refuse(format!("column {c} is of type {column_type:?}, {why}"));
        };
        if !(lo..=hi).contains(&column.bits) {
            return malformed(format!(
                "column {c} of type {column_type:?} has {} bits per element",
                column.bits
            ));
        }
        if column_type == ColumnType::Real32Quant && !super::is_range(column.value_range) {
            return malformed(format!(
                "quantized column {c} has the value range {:?}",
                column.value_range
            ));
        }
    }
    // The type of the `i`-th column of every representation.
    let types = |i: usize| reps.values().map(move |r| nt.columns[r[i]].column_type);
    // Check whether the field has an index column plus a payload column matching `held`.
    let indexed = |held: Option<ColumnType>| {
        width == 1 + usize::from(held.is_some())
            && types(0).all(ColumnType::is_index)
            && held.is_none_or(|held| types(1).all(|t| t == held))
    };
    let column_types = || -> Vec<_> {
        let columns = f.columns.iter();
        columns.map(|&c| nt.columns[c].column_type).collect()
    };
    let children = f.children.len();
    Ok(match f.structure {
        Structure::Streamer if children == 0 && indexed(Some(ColumnType::Byte)) => Shape::Streamer,
        Structure::Streamer => {
            return refuse(format!(
                "a streamer field with {children} subfields and columns {:?}",
                column_types()
            ))
        }
        Structure::Unknown(code) => {
            return refuse(format!(
                "structural role {code:#x}, which this format version does not define"
            ))
        }
        Structure::Collection if children == 1 && indexed(None) => {
            let optional = ["std::optional<", "std::unique_ptr<"];
            if optional.iter().any(|name| type_name.starts_with(name)) {
                Shape::Optional
            } else {
                Shape::Collection
            }
        }
        Structure::Record if width == 0 => Shape::Record,
        Structure::Variant
            if width == 1
                && types(0).all(|t| t == ColumnType::Switch)
                && (1..=125).contains(&children) =>
        {
            Shape::Variant
        }
        Structure::Plain if f.repetitions > 0 => {
            let Ok(size) = usize::try_from(f.repetitions) else {
                return refuse(format!("{} repetitions", f.repetitions));
            };
            if width == 0 && children == 1 {
                Shape::Array(size)
            } else if width == 1
                && children == 0
                && type_name.starts_with("std::bitset<")
                && types(0).all(|t| compatible(Kind::Bool, false, t))
            {
                Shape::Bits(size)
            } else {
                return refuse(format!(
                    "a repetitive field with {width} columns and {children} subfields"
                ));
            }
        }
        Structure::Plain if type_name == "std::string" => {
            if children > 0 || !indexed(Some(ColumnType::Char)) {
                return refuse(format!("a string with columns {:?}", column_types()));
            }
            Shape::String
        }
        Structure::Plain if type_name.starts_with("ROOT::RNTupleCardinality<") => match type_name {
            "ROOT::RNTupleCardinality<std::uint32_t>" if indexed(None) => {
                Shape::Cardinality(Kind::U32)
            }
            "ROOT::RNTupleCardinality<std::uint64_t>" if indexed(None) => {
                Shape::Cardinality(Kind::U64)
            }
            _ => return refuse(format!("a cardinality of {width} columns")),
        },
        Structure::Plain if width == 0 && children == 1 => Shape::Wrapper,
        Structure::Plain if width == 1 && children == 0 => {
            let Some((kind, byte)) = kind_of(type_name) else {
                return refuse("a type this reader does not interpret".into());
            };
            if let Some(other) = types(0).find(|&t| !compatible(kind, byte, t)) {
                return refuse(format!("a number stored in a {other:?} column"));
            }
            Shape::Leaf(kind)
        }
        other => {
            return refuse(format!(
                "a {other:?} field with {width} columns and {children} subfields"
            ))
        }
    })
}

/// `(physical_column_id, page_index)` within the currently active cluster.
type ClusterPageKey = (usize, usize);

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

/// The `TStreamerInfo`s of the file around an RNTuple, for streamed objects of classes that the RNTuple itself does
/// not describe.
pub(crate) trait FileStreamers {
    fn table(&self) -> Result<Arc<StreamerTable>>;
    fn infos(&self) -> Result<Arc<Vec<StreamerInfo>>>;
}

impl<S: ByteSource> FileStreamers for RootFile<S> {
    fn table(&self) -> Result<Arc<StreamerTable>> {
        self.streamer_table()
    }

    fn infos(&self) -> Result<Arc<Vec<StreamerInfo>>> {
        self.cached_streamer_infos()
    }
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
    /// Lazily constructed [`StreamerTable`] caches for the RNTuple's own streamer infos, the enclosing
    /// file's streamer infos, and their union (built on demand only when a streamed object needs them).
    own_table: Option<StreamerTable>,
    file_table: Option<Arc<StreamerTable>>,
    merged_table: Option<StreamerTable>,
}

impl CachedState {
    fn drop_pages(&mut self) {
        self.pages.clear();
        self.cluster = None;
    }
}

/// Reason a cluster read pass did not yield values: either missing pages were queued for fetching, or an error occurred.
enum Halt {
    Pending,
    Failed(Error),
}

impl From<Error> for Halt {
    fn from(error: Error) -> Self {
        Halt::Failed(error)
    }
}

type Step<T> = std::result::Result<T, Halt>;

/// Convert a pass step into `Ok(Some(v))`, `Ok(None)` when pages are pending, or `Err(e)` on error.
fn if_read<T>(step: Step<T>) -> Result<Option<T>> {
    match step {
        Ok(read) => Ok(Some(read)),
        Err(Halt::Pending) => Ok(None),
        Err(Halt::Failed(error)) => Err(error),
    }
}

/// Contiguous element slice of one column within a cluster: leading implicit zeros (for late-added columns)
/// followed by decoded page slices.
#[derive(Default)]
struct Run {
    column: usize,
    /// File offset of the column's first page, for error reporting.
    at: u64,
    zeros: usize,
    pages: Vec<(Arc<DecodedPage>, Range<usize>)>,
}

/// Collection or string element ranges resolved from a field's index column.
struct Items {
    /// File offset of the index column's first page, for error reporting.
    at: u64,
    /// Cluster-local element range covering all selected parent items.
    start: u64,
    end: u64,
    /// Cumulative item offsets relative to `start` (length `n + 1`).
    offsets: Vec<u64>,
}

/// Stateful range reader for RNTuple fields across one or more clusters.
/// Each cluster runs discovery passes (one per nesting level) to collect missing pages, fetches and decodes
/// them in one coalesced batch, and then materializes the final [`FieldData`] values.
struct RangeReader<'a, B: ByteSource + ?Sized> {
    source: &'a B,
    nt: &'a RNTuple,
    file: Option<&'a dyn FileStreamers>,
    threads: usize,
    state: &'a mut CachedState,
    /// Cross-cluster shared page spans `(offset, size)` and their decoded caches.
    repeated_spans: HashSet<(u64, u64)>,
    shared_pages: HashMap<DecodeKey, Arc<DecodedPage>>,
    /// Index of the cluster currently being read.
    cluster: usize,
    /// Pages discovered as missing during the current pass.
    wanted: BTreeSet<ClusterPageKey>,
    /// Whether this pass builds `FieldData` values or only discovers missing pages.
    building: bool,
    /// Cumulative deferred-column zero elements across the current read call (<= `MAX_ZEROS_PER_READ`).
    zeros: u64,
}

impl<'a, B: ByteSource + ?Sized> RangeReader<'a, B> {
    fn new(
        source: &'a B,
        nt: &'a RNTuple,
        file: Option<&'a dyn FileStreamers>,
        threads: usize,
        state: &'a mut CachedState,
    ) -> Self {
        RangeReader {
            source,
            nt,
            file,
            threads,
            state,
            repeated_spans: HashSet::new(),
            shared_pages: HashMap::new(),
            cluster: 0,
            wanted: BTreeSet::new(),
            building: false,
            zeros: 0,
        }
    }

    /// Read entries `first..last` for each field chain in `chains`, retaining the last cluster's decoded pages.
    fn read(mut self, chains: &[Vec<usize>], first: u64, last: u64) -> Result<Vec<FieldData>> {
        let nt = self.nt;
        nt.check_entries(first, last)?;
        if chains.is_empty() {
            return Ok(Vec::new());
        }
        let clusters = &nt.clusters;
        let from = clusters.partition_point(|c| c.first_entry + c.entries <= first);
        let to = from + clusters[from..].partition_point(|c| c.first_entry < last);
        let parts: Vec<usize> = (from..to).filter(|&c| clusters[c].entries > 0).collect();
        if parts.is_empty() {
            self.building = true;
            return self.walk_all(chains, 0, 0);
        }
        self.repeated_spans = repeated_spans(nt, chains, &parts);
        let mut out = Vec::new();
        for &part in &parts {
            if self.state.cluster != Some(part) {
                self.state.drop_pages();
                self.state.cluster = Some(part);
            }
            self.cluster = part;
            let c = &clusters[part];
            let from = first.saturating_sub(c.first_entry);
            let to = c.entries.min(last - c.first_entry);
            let zeros = self.zeros;
            loop {
                self.walk_all(chains, from, to)?;
                self.zeros = zeros;
                if self.wanted.is_empty() {
                    break;
                }
                self.fetch()?;
            }
            self.building = true;
            let values = self.walk_all(chains, from, to)?;
            self.building = false;
            if out.is_empty() {
                out = values;
                continue;
            }
            for (own, more) in out.iter_mut().zip(values) {
                own.extend_checked(more)
                    .expect("one field reads to one shape");
            }
        }
        Ok(out)
    }

    fn shape(&mut self, field: usize) -> Result<Shape> {
        if let Some(&shape) = self.state.shapes.get(&field) {
            return Ok(shape);
        }
        let shape = shape(self.nt, &self.nt.fields[field])?;
        self.state.shapes.insert(field, shape);
        Ok(shape)
    }

    /// Return the columns of the unique active representation of `field` in the current cluster.
    fn columns(&self, field: usize) -> Result<Vec<usize>> {
        let (nt, cluster) = (self.nt, self.cluster);
        let malformed = |why: String| {
            let why = format!("{}: {why}", nt.describe(field));
            Err(Error::format(nt.anchor.seek_footer, why))
        };
        let mut primary = Vec::new();
        for (r, columns) in representations(nt, &nt.fields[field]) {
            let mut suppressed = 0;
            for &column in &columns {
                let range = nt.clusters[cluster].range(nt, column)?;
                suppressed += usize::from(range.suppressed);
            }
            if suppressed == 0 {
                primary.push(columns);
            } else if suppressed < columns.len() {
                return malformed(format!(
                    "representation {r} is suppressed in part in cluster {cluster}"
                ));
            }
        }
        if primary.len() != 1 {
            return malformed(format!(
                "{} column representations hold cluster {cluster}, one should",
                primary.len()
            ));
        }
        Ok(primary.remove(0))
    }

    /// Abort a discovery-only pass with `Halt::Pending` once a field's missing pages have been recorded.
    fn check_building(&self) -> Step<()> {
        if self.building {
            Ok(())
        } else {
            Err(Halt::Pending)
        }
    }

    /// Resolve cluster-local elements `from..to` of column `index` of `field`, or queue missing pages and return `Halt::Pending`.
    fn run(&mut self, field: usize, index: usize, from: u64, to: u64) -> Step<Run> {
        if from == to {
            return Ok(Run::default());
        }
        let (nt, cluster) = (self.nt, self.cluster);
        let column = self.columns(field)?[index];
        let c = &nt.clusters[cluster];
        let range = c.range(nt, column)?;
        let at = range
            .pages
            .first()
            .map_or(nt.anchor.seek_footer, |p| p.locator.offset);
        let refuse = |why: String| {
            let why = format!("{}: {why}", nt.describe(field));
            Err(Halt::Failed(Error::Unsupported(why)))
        };
        let entries = || format!("entries {} to {}", c.first_entry, c.first_entry + c.entries);
        if range.unknown_zeros {
            return refuse(format!("column {column} is deferred inside a collection or variant (format 1.1's nested deferred columns)"));
        }
        if to > range.elements() {
            let (name, held, entries) = (nt.describe(field), range.elements(), entries());
            let why = format!("{name}: column {column} holds {held} elements in cluster {cluster} ({entries}), elements {from} to {to} are asked for");
            return Err(Error::format(at, why).into());
        }
        let zeros = to.min(range.zeros).saturating_sub(from);
        self.zeros = self.zeros.saturating_add(zeros);
        if self.zeros > MAX_ZEROS_PER_READ {
            return refuse(format!("the entries asked for hold more than {MAX_ZEROS_PER_READ} elements of columns added while writing, before their first (they read as zeros; cluster {cluster}, {}): ask for fewer entries per call", entries()));
        }
        let mut run = Run {
            column,
            at,
            zeros: zeros as usize,
            pages: Vec::new(),
        };
        let from = from.max(range.zeros);
        if from >= to {
            return Ok(run);
        }
        let mut missing = false;
        let first = range.starts.partition_point(|&start| start <= from) - 1;
        for (page, bounds) in range.starts.windows(2).enumerate().skip(first) {
            let (start, end) = (bounds[0], bounds[1]);
            if start >= to {
                break;
            }
            if let Some(decoded) = self.state.pages.get(&(column, page)) {
                let part = from.max(start) - start..to.min(end) - start;
                let part = part.start as usize..part.end as usize;
                run.pages.push((Arc::clone(decoded), part));
            } else {
                missing = true;
                self.wanted.insert((column, page));
            }
        }
        if missing {
            return Err(Halt::Pending);
        }
        Ok(run)
    }

    /// Read cluster-local numeric elements `from..to` of `field` as little-endian bytes of `kind`.
    fn numbers(&mut self, field: usize, from: u64, to: u64, kind: Kind) -> Step<FieldData> {
        let run = self.run(field, 0, from, to)?;
        self.check_building()?;
        let nt = self.nt;
        let len = usize::try_from(to - from)
            .ok()
            .and_then(|n| n.checked_mul(kind.size()))
            .ok_or_else(|| {
                Error::Unsupported(format!("{}: byte size overflows", nt.describe(field)))
            })?;
        let mut bytes = Vec::with_capacity(len);
        // All numeric and boolean kinds represent zero as all-zero bytes.
        bytes.resize(run.zeros * kind.size(), 0);
        for (page, part) in run.pages {
            let column_type = nt.columns[run.column].column_type;
            append_decoded_slice(&page, column_type, kind, part.start, part.end, &mut bytes)
                .map_err(|m| Error::format(run.at, format!("{}: {m}", nt.describe(field))))?;
        }
        Ok(FieldData::Values(Values {
            kind,
            bytes,
            counts: None,
        }))
    }

    /// Read raw character or streamed-object bytes for `items` and return `(bytes, first_page_origin)`.
    fn item_bytes(&mut self, field: usize, items: &Items) -> Step<(Vec<u8>, u64)> {
        let run = self.run(field, 1, items.start, items.end)?;
        self.check_building()?;
        let mut bytes = Vec::with_capacity((items.end - items.start) as usize);
        bytes.resize(run.zeros, 0);
        for (page, part) in run.pages {
            let held = page.raw_bytes();
            let held = held.expect("Char and Byte columns decode to 1-byte Native pages");
            bytes.extend_from_slice(&held[part]);
        }
        Ok((bytes, run.at))
    }

    /// Resolve child element bounds for parent entries `from..to` from `field`'s index column.
    fn items(&mut self, field: usize, from: u64, to: u64) -> Step<Items> {
        // Entry `from`'s slice starts where entry `from - 1`'s slice ended.
        let before = from.saturating_sub(u64::from(from < to));
        let run = self.run(field, 0, before, to)?;
        let mut offsets = Vec::with_capacity((to - before) as usize + 1);
        if before == from {
            offsets.push(0);
        }
        offsets.resize(offsets.len() + run.zeros, 0);
        for (page, part) in run.pages {
            let ends = page.index_values();
            offsets.extend_from_slice(&ends.expect("index columns decode to Index pages")[part]);
        }
        let start = offsets[0];
        let mut last = start;
        for offset in &mut offsets {
            if *offset < last {
                let (name, cluster) = (self.nt.describe(field), self.cluster);
                let why = format!("{name}: collection offsets decrease ({last} then {offset}) in cluster {cluster}");
                return Err(Error::format(run.at, why).into());
            }
            last = *offset;
            *offset -= start;
        }
        Ok(Items {
            at: run.at,
            start,
            end: last,
            offsets,
        })
    }

    /// Read variant `(index, tag)` switch entries for `from..to`, returning `(entries, first_page_origin)`.
    fn switches(&mut self, field: usize, from: u64, to: u64) -> Step<(Vec<(u64, u32)>, u64)> {
        let run = self.run(field, 0, from, to)?;
        let mut switches = Vec::with_capacity((to - from) as usize);
        switches.resize(run.zeros, (0, 0));
        for (page, part) in run.pages {
            let held = page.switch_values();
            let held = held.expect("Switch columns decode to Switch pages");
            switches.extend_from_slice(&held[part]);
        }
        Ok((switches, run.at))
    }

    /// Fetch every page wanted, reusing any cross-cluster shared pages and deduplicating identical locators/decode
    /// specs before coalesced I/O & parallel decode.
    fn fetch(&mut self) -> Result<()> {
        let (nt, cluster) = (self.nt, self.cluster);
        let page_of =
            |(column, page): ClusterPageKey| &nt.clusters[cluster].columns[column].pages[page];
        // Deduplicate byte ranges to fetch and distinct `(span, decode_spec)` pages to decode, mapping each key back.
        let (mut spans, mut span_ids) = (Vec::new(), HashMap::new());
        let (mut pages, mut page_ids) = (Vec::new(), HashMap::new());
        let mut pending = Vec::with_capacity(self.wanted.len());
        for key in std::mem::take(&mut self.wanted) {
            let (page, column) = (page_of(key), &nt.columns[key.0]);
            let Locator { offset, size } = page.locator;
            let tail = if page.checksum { 8 } else { 0 };
            let size = size.checked_add(tail).ok_or_else(|| {
                let name = nt.describe(column.field);
                Error::format(offset, format!("{name}: page size overflows"))
            })?;
            let decode = DecodeKey {
                offset,
                size,
                checksum: page.checksum,
                elements: page.elements,
                column_type: column.column_type,
                bits: column.bits,
                value_range: column.value_range.map(|(a, b)| (a.to_bits(), b.to_bits())),
            };
            if let Some(shared) = self.shared_pages.get(&decode) {
                self.state.pages.insert(key, Arc::clone(shared));
                continue;
            }
            let span = *span_ids.entry((offset, size)).or_insert_with(|| {
                spans.push((offset, size));
                spans.len() - 1
            });
            let id = *page_ids.entry(decode).or_insert_with(|| {
                pages.push((key, span, decode));
                pages.len() - 1
            });
            pending.push((key, id));
        }
        if pages.is_empty() {
            return Ok(());
        }

        let raws = read_blobs(
            self.source,
            &spans,
            nt.anchor.max_key_size,
            "an RNTuple page",
        )?;
        let items: Vec<(ClusterPageKey, BlobBytes)> = pages
            .iter()
            .map(|&(key, span, _)| (key, raws[span].clone()))
            .collect();
        let lens = items.iter().map(|(_, raw)| raw.len());
        let total_bytes = lens.fold(0, usize::saturating_add);
        let decode = |_, (key, raw): (ClusterPageKey, BlobBytes)| {
            let (page, column) = (page_of(key), &nt.columns[key.0]);
            let what = format!(
                "{}, page {} of column {} in cluster {cluster}",
                nt.describe(column.field),
                key.1,
                key.0
            );
            let at = page.locator.offset;
            let malformed = |why: String| Error::format(at, format!("{what}: {why}"));
            let (body, tail) = raw.split_at(page.locator.size as usize);
            if page.checksum {
                let stored = u64::from_le_bytes(tail.try_into().expect("8 bytes"));
                let actual = xxh3(body);
                if actual != stored {
                    return Err(malformed(format!(
                        "checksum {stored:016x} does not match the page ({actual:016x})"
                    )));
                }
            }
            let len = packed_len(page.elements as u64, column.bits)
                .ok_or_else(|| malformed(format!("{} elements", page.elements)))?;
            let data = inflate(body, len, &what, at)?;
            let elements = page.elements as usize;
            decode_page(
                column.column_type,
                column.bits,
                column.value_range,
                data,
                elements,
            )
            .map(Arc::new)
            .map_err(malformed)
        };
        let decoded = crate::parallel::try_map_indexed(self.threads, total_bytes, items, decode)?;
        for ((key, _, decode), page) in pages.into_iter().zip(&decoded) {
            let Locator { offset, size } = page_of(key).locator;
            if self.repeated_spans.contains(&(offset, size)) {
                self.shared_pages.insert(decode, Arc::clone(page));
            }
        }
        let pending = pending.into_iter();
        let held = pending.map(|(key, id)| (key, Arc::clone(&decoded[id])));
        self.state.pages.extend(held);
        Ok(())
    }

    /// Materialize cluster-local values `from..to` for each field chain (returns an empty vec during discovery passes).
    fn walk_all(&mut self, chains: &[Vec<usize>], from: u64, to: u64) -> Result<Vec<FieldData>> {
        let mut out = Vec::with_capacity(chains.len());
        for chain in chains {
            out.extend(if_read(self.walk(chain[0], &chain[1..], from, to))?);
        }
        Ok(out)
    }

    /// Read cluster-local values `from..to` of `field`, descending into the subfield chain `below` when specified.
    fn walk(&mut self, field: usize, below: &[usize], from: u64, to: u64) -> Step<FieldData> {
        let nt = self.nt;
        let f = &nt.fields[field];
        let shape = self.shape(field)?;
        let len = usize::try_from(to - from).map_err(|_| {
            Error::Unsupported(format!("{}: {} values", nt.describe(field), to - from))
        })?;
        let malformed =
            |at: u64, why: String| Error::format(at, format!("{}: {why}", nt.describe(field)));
        let times = |value: u64, size: usize| {
            value
                .checked_mul(size as u64)
                .ok_or_else(|| malformed(0, format!("{value} values of {size} overflow")))
        };
        // Determine which subfields to read and the remaining descent chain below each.
        let (next, rest) = match below {
            [] => (&f.children[..], below),
            [_, rest @ ..] => (&below[..1], rest),
        };
        Ok(match shape {
            Shape::Leaf(kind) => self.numbers(field, from, to, kind)?,
            Shape::Wrapper => self.walk(next[0], rest, from, to)?,
            Shape::Bits(size) => {
                let bits = self.numbers(field, times(from, size)?, times(to, size)?, Kind::Bool)?;
                FieldData::Array {
                    size,
                    items: Box::new(bits),
                }
            }
            Shape::Array(size) => {
                let items = self.walk(next[0], rest, times(from, size)?, times(to, size)?)?;
                FieldData::Array {
                    size,
                    items: Box::new(items),
                }
            }
            Shape::String => {
                let items = self.items(field, from, to)?;
                let (bytes, _) = self.item_bytes(field, &items)?;
                FieldData::Strings {
                    offsets: items.offsets,
                    bytes,
                }
            }
            Shape::Streamer => {
                let items = self.items(field, from, to)?;
                let (bytes, at) = self.item_bytes(field, &items)?;
                let mut objects = Vec::new();
                for ends in items.offsets.windows(2) {
                    let object = &bytes[ends[0] as usize..ends[1] as usize];
                    objects.push(self.parse_streamed(field, object, at)?);
                }
                FieldData::Streamed(objects)
            }
            Shape::Cardinality(kind) => {
                let items = self.items(field, from, to)?;
                self.check_building()?;
                let mut bytes = Vec::with_capacity(len * kind.size());
                for ends in items.offsets.windows(2) {
                    let size = ends[1] - ends[0];
                    if kind == Kind::U64 {
                        bytes.extend(size.to_le_bytes());
                        continue;
                    }
                    let size = u32::try_from(size).map_err(|_| {
                        let why = format!("a collection of {size} items is not a 32-bit size");
                        malformed(items.at, why)
                    })?;
                    bytes.extend(size.to_le_bytes());
                }
                FieldData::Values(Values {
                    kind,
                    bytes,
                    counts: None,
                })
            }
            Shape::Collection => {
                let held = self.items(field, from, to)?;
                let items = self.walk(next[0], rest, held.start, held.end)?;
                FieldData::Collection {
                    offsets: held.offsets,
                    items: Box::new(items),
                }
            }
            Shape::Optional => {
                let held = self.items(field, from, to)?;
                let items = self.walk(next[0], rest, held.start, held.end)?;
                let mut valid = Vec::with_capacity(len);
                for ends in held.offsets.windows(2) {
                    let count = ends[1] - ends[0];
                    if count > 1 {
                        let why = format!("an optional value holds {count} items");
                        return Err(malformed(held.at, why).into());
                    }
                    valid.push(count == 1);
                }
                FieldData::Optional {
                    valid,
                    items: Box::new(items),
                }
            }
            Shape::Record => {
                let mut fields = Vec::with_capacity(next.len());
                for &id in next {
                    let member = if_read(self.walk(id, rest, from, to))?;
                    fields.extend(member.map(|data| (nt.fields[id].name.clone(), data)));
                }
                self.check_building()?;
                FieldData::Record { len, fields }
            }
            Shape::Variant => {
                let (switches, at) = self.switches(field, from, to)?;
                let count = f.children.len();
                // Read every variant alternative, or only the single requested subfield (`var._1`).
                let asked: Vec<bool> = f.children.iter().map(|id| next.contains(id)).collect();
                let mut ranges = vec![(0, 0); count];
                for &(index, tag) in &switches {
                    let Some(alternative) = (tag as usize).checked_sub(1) else {
                        continue;
                    };
                    if alternative >= count {
                        let why = format!("variant tag {tag} of {count} alternatives");
                        return Err(malformed(at, why).into());
                    }
                    if !asked[alternative] {
                        continue;
                    }
                    let after = index
                        .checked_add(1)
                        .ok_or_else(|| malformed(at, format!("variant item index {index}")))?;
                    // The items of one alternative follow each other within the cluster, as ROOT writes them.
                    let (start, end) = &mut ranges[alternative];
                    if start == end {
                        *start = index;
                    } else if *end != index {
                        let name = nt.describe(field);
                        let why = format!("{name}: alternative {alternative} holds items {start} to {end} then {index}, not one run");
                        return Err(Error::Unsupported(why).into());
                    }
                    *end = after;
                }
                let mut alternatives = Vec::with_capacity(next.len());
                for (alternative, (start, end)) in ranges.into_iter().enumerate() {
                    if asked[alternative] {
                        let id = f.children[alternative];
                        alternatives.extend(if_read(self.walk(id, rest, start, end))?);
                    }
                }
                self.check_building()?;
                let tags = switches.into_iter().map(|(_, tag)| tag as u8);
                if below.is_empty() {
                    FieldData::Variant {
                        tags: tags.collect(),
                        alternatives,
                    }
                } else {
                    let valid = tags.map(|tag| tag > 0 && asked[tag as usize - 1]);
                    FieldData::Optional {
                        valid: valid.collect(),
                        items: Box::new(alternatives.remove(0)),
                    }
                }
            }
        })
    }

    /// Decode one streamed object from `bytes`, consulting the RNTuple's streamer infos first, falling back to
    /// the enclosing file's streamer infos, and finally their union when classes span both. Errors from parsing
    /// the RNTuple's own streamer infos are surfaced only if no table contains the target class.
    fn parse_streamed(&mut self, field: usize, bytes: &[u8], at: u64) -> Result<StreamedObject> {
        let nt = self.nt;
        let own = &nt.streamer_infos;
        let malformed = |why: &str| Error::format(at, format!("{}: {why}", nt.describe(field)));
        let mut missing = String::new();
        let mut parse = |table: &StreamerTable| match parse_object(
            table,
            &nt.fields[field].type_name,
            bytes,
            0,
        ) {
            Err(Error::Unsupported(why)) if why.contains("no streamer info") => {
                missing = why;
                Ok(None)
            }
            Err(Error::Format { message, .. }) => Err(malformed(&message)),
            parsed => parsed.map(Some),
        };
        let CachedState {
            own_table,
            file_table,
            merged_table,
            ..
        } = &mut *self.state;
        let mut object = match merged_table {
            Some(table) => parse(table)?,
            None if own.is_empty() && self.file.is_some() => None,
            None => parse(own_table.get_or_insert_with(|| StreamerTable::new(own)))?,
        };
        if let (None, Some(file)) = (&object, self.file) {
            let table = match file_table {
                Some(table) => table,
                None => file_table.insert(file.table()?),
            };
            object = parse(table)?;
            if object.is_none() && !own.is_empty() && merged_table.is_none() {
                let mut infos = own.clone();
                infos.extend(file.infos()?.iter().cloned());
                object = parse(merged_table.insert(StreamerTable::new(&infos)))?;
            }
        }
        object.ok_or_else(|| match &nt.extra_streamer_info_error {
            Some(error) => malformed(error),
            None => Error::Unsupported(missing),
        })
    }
}

/// Identify page spans `(offset, size)` shared across two or more clusters in `clusters` for the columns
/// needed by `chains`. Skips hash-map allocation when cluster byte ranges are strictly non-overlapping on disk.
fn repeated_spans(nt: &RNTuple, chains: &[Vec<usize>], clusters: &[usize]) -> HashSet<(u64, u64)> {
    let mut repeated = HashSet::new();
    if clusters.len() <= 1 {
        return repeated;
    }
    let mut columns: BTreeSet<usize> = BTreeSet::new();
    for &field in chains.iter().flatten() {
        columns.extend(&nt.fields[field].columns);
    }
    let mut subtree: Vec<usize> = chains.iter().filter_map(|c| c.last().copied()).collect();
    while let Some(field) = subtree.pop() {
        columns.extend(&nt.fields[field].columns);
        subtree.extend(&nt.fields[field].children);
    }
    let spans = |cluster: usize| {
        let pages = columns
            .iter()
            .flat_map(move |&column| nt.clusters[cluster].pages(column));
        pages.map(|page| (page.locator.offset, page.locator.size))
    };
    let mut read = 0;
    let apart = clusters.iter().all(|&cluster| {
        let apart = spans(cluster).all(|(offset, _)| offset >= read);
        let ends = spans(cluster).map(|(offset, size)| offset.saturating_add(size));
        read = ends.fold(read, u64::max);
        apart
    });
    if apart {
        return repeated;
    }
    let mut seen = HashSet::new();
    for &cluster in clusters {
        let own: HashSet<_> = spans(cluster).collect();
        repeated.extend(own.into_iter().filter(|&span| !seen.insert(span)));
    }
    repeated
}

/// Read a single field over `first..last` without an enclosing file's streamer infos.
pub(crate) fn read_field<B: ByteSource + ?Sized>(
    source: &B,
    nt: &RNTuple,
    path: &str,
    first: u64,
    last: u64,
) -> Result<FieldData> {
    let mut out = read_fields_with_options(source, nt, &[path], first, last, None, 1)?;
    Ok(out.remove(0))
}

/// Read fields at `paths` over `first..last`, optionally using `file` for streamed-object class definitions.
pub(crate) fn read_fields_with_options<B: ByteSource + ?Sized>(
    source: &B,
    nt: &RNTuple,
    paths: &[&str],
    first: u64,
    last: u64,
    file: Option<&dyn FileStreamers>,
    threads: usize,
) -> Result<Vec<FieldData>> {
    let chains = nt.chains(paths)?;
    let mut state = CachedState::default();
    RangeReader::new(source, nt, file, threads, &mut state).read(&chains, first, last)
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
        Ok(out.remove(0))
    }

    /// Read multiple fields at `paths` over entries `first..last`, reusing any cached decoded pages
    /// of the active cluster.
    pub fn read_fields(&mut self, paths: &[&str], first: u64, last: u64) -> Result<Vec<FieldData>> {
        let chains = self.nt.chains(paths)?;
        self.read_chains(&chains, first, last)
    }

    /// Read pre-resolved field chains over entries `first..last`.
    fn read_chains(
        &mut self,
        chains: &[Vec<usize>],
        first: u64,
        last: u64,
    ) -> Result<Vec<FieldData>> {
        let threads = self.file.decompression_threads();
        let source = self.file.source();
        RangeReader::new(source, self.nt, Some(self.file), threads, &mut self.state)
            .read(chains, first, last)
    }

    /// Drop all currently cached decoded pages.
    pub fn clear_cache(&mut self) {
        self.state.drop_pages();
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
        ntuple.check_entries(first, last)?;
        let chains = ntuple.chains(paths)?;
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
