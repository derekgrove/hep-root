//! RNTuples (`ROOT::RNTuple`, format version 1, which ROOT writes since 6.34): the schema (`RootFile::rntuple`,
//! `rntuple_at`), the values of any field over a range of entries (`RootFile::read_field`), from a local file or
//! by byte range, and a pure-Rust Format 1.0 writer ([`RNTupleFileWriter`]).
//!
//! Opening an RNTuple reads its anchor, its header and footer envelopes and the page lists of its cluster groups
//! (three coalesced reads, plus a second coalesced read for any multi-key chunked blobs); every checksum the format
//! carries is verified (the anchor's, each envelope's, and each page's when the page list says it has one). Reading
//! a field fetches only the pages its columns need for the entries asked, all of them in one coalesced read per level
//! of nested collections (two when pages span multiple keys), and returns them as `FieldData`: numbers as `Values`,
//! strings, collections as offsets and items, records as their members, optionals with their validity, variants with
//! their tags, and ROOT-streamer-encoded objects as `Streamed`. The values of fields whose types this reader does not
//! interpret (unknown column types or field structures) are refused with `Error::Unsupported` naming the field and
//! its type; the rest of the RNTuple reads as usual.
//!
//! Refused when the RNTuple is opened: the pre-release format (`ROOT::Experimental::RNTuple`, format 0.x), a format
//! epoch above 1, any feature flag (format 1.0 defines none), sharded clusters, DAOS and other locators that are not
//! file ranges, and field trees deeper than [`MAX_FIELD_DEPTH`].

mod column;
mod format;
mod read;
#[cfg(test)]
mod tests;
pub(crate) mod write;

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::ops::Deref;
use std::sync::Arc;

pub use column::ColumnType;
#[doc(hidden)]
pub use format::xxh3;
pub use format::{parse_anchor, Anchor, Locator, Page};
pub use read::{FieldData, FieldReader, RNTupleBatches};
pub use write::{
    ColumnEncoding, EntryValue, FieldSpec, RNTupleFileWriter, RNTupleSchema, RNTupleWriteOptions,
    SealedColumn, SealedPage, DEFAULT_CLUSTER_BYTES, DEFAULT_PAGE_SIZE,
};

use crate::decompress::decompress;
use crate::error::{Error, Result};
use crate::file::{read_span_slices_from, Key, RootFile, SpanBytes};
use crate::source::ByteSource;
use crate::streamer_info::StreamerInfo;
use format::{
    parse_extra_streamer_infos, ColumnPages, ColumnRecord, FieldRecord, Schema,
    EXTRA_STREAMER_INFO_LIST,
};

/// The deepest field tree read: a top-level field is at depth 1, its subfields at 2, and so on. Deeper schemas are
/// refused when the RNTuple is opened, as reading a field takes stack in proportion to its depth. Real schemas nest
/// a few tens deep at most. A level takes about 11 kB of stack in a debug build (a chain of 191 records over a
/// leaf reads on a thread of 2 MiB, Rust's default for spawned threads, and one of 192 overflows it; 1709 read in a
/// release build), so a field at this depth takes a third of such a thread.
pub const MAX_FIELD_DEPTH: usize = 64;

/// The most elements one `RootFile::read_field` call makes up without pages behind them: the zeros a deferred
/// column (one added while writing) reads as in the entries before it was added. Asking for fewer entries per call
/// keeps a read under it.
pub const MAX_ZEROS_PER_READ: u64 = 1 << 26;

/// The structural role of a field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Structure {
    /// A leaf (a number, a string, the size of a collection) or a wrapper of one subfield (an enum, `std::atomic`),
    /// or a fixed-size array (`repetitions` set).
    Plain,
    /// A collection: `std::vector`, `ROOT::RVec`, sets, maps, `std::optional`, `std::unique_ptr`, untyped
    /// collections.
    Collection,
    /// A record: a class or struct (its base classes are subfields `:_0`, `:_1`, ...), `std::pair`, `std::tuple`,
    /// an untyped record.
    Record,
    /// A `std::variant`.
    Variant,
    /// An object stored by the ROOT streamer (`FieldData::Streamed`).
    Streamer,
    /// A structural role this format version does not define.
    Unknown(u16),
}

/// One field of the schema.
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    /// Its index in `RNTuple::fields` (the field ID on disk).
    pub id: usize,
    pub name: String,
    /// The normalized C++ type (`std::int32_t`, `std::vector<float>`, `ROOT::VecOps::RVec<float>`, `MyClass`); empty
    /// for an untyped collection or record.
    pub type_name: String,
    /// The type as the user spelled it, when it differs (`Double32_t`, `std::size_t`).
    pub type_alias: String,
    pub description: String,
    pub structure: Structure,
    /// Elements per value of a fixed-size array (`std::array<T, N>`, `std::bitset<N>`); 0 when not repetitive.
    pub repetitions: u64,
    /// The parent field; `None` for a top-level field.
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    /// For a projected field (another name or type for the values of a field, as `RNTupleCardinality` or the
    /// `Muon_pt` that RNTupleImporter projects out of `_collection0._0.Muon_pt`): the field it projects.
    pub projected_from: Option<usize>,
    pub field_version: u32,
    pub type_version: u32,
    pub type_checksum: Option<u32>,
    /// Whether the field was added while writing (the footer's schema extension).
    pub extension: bool,
    /// The columns holding the field's own values (not its subfields'), indices in `RNTuple::columns`, ordered by
    /// representation, then by their index in it. A projected field lists the columns its alias columns name.
    pub columns: Vec<usize>,
}

/// One physical column.
#[derive(Debug, Clone, PartialEq)]
pub struct Column {
    /// Its index in `RNTuple::columns` (the physical column ID on disk).
    pub id: usize,
    pub column_type: ColumnType,
    /// Bits per element on disk.
    pub bits: u16,
    pub field: usize,
    /// Which of the field's column representations it belongs to (0 unless the field has several).
    pub representation: u16,
    /// Its index among the columns of that representation (an index column is 0, a string's characters 1).
    pub index: u16,
    /// For a column added while writing (deferred): the index of its first element; the elements before it read as
    /// zero bytes. 0 otherwise.
    pub first_element: u64,
    /// A deferred column whose representation is suppressed up to and including the cluster of `first_element`.
    pub suppressed_until_first: bool,
    /// The values a `Real32Quant` column spans, `(min, max)`.
    pub value_range: Option<(f64, f64)>,
    /// Whether the column was added while writing (the footer's schema extension).
    pub extension: bool,
}

/// One cluster: a run of entries whose pages belong together.
#[derive(Debug, Clone, PartialEq)]
pub struct Cluster {
    pub first_entry: u64,
    pub entries: u64,
    /// Its cluster group (index of the page list it is described in).
    pub group: usize,
    /// The ranges of the columns the page list lists for this cluster, by column ID; the columns after them (added
    /// after the cluster was written) are answered by `range`.
    pub(crate) columns: Vec<ColumnRange>,
}

/// One column in one cluster.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ColumnRange {
    /// Another representation of the field holds the values in this cluster.
    pub suppressed: bool,
    /// Elements before the first page that read as zero bytes (a deferred column, in the clusters before and of its
    /// first element).
    pub zeros: u64,
    pub compression: u32,
    pub pages: Vec<Page>,
    /// The cluster-local index of each page's first element (`zeros` included), then of the end; empty without pages.
    pub starts: Vec<u64>,
    /// Set when the column is deferred under a collection or variant, where the elements before the first are not
    /// known (format 1.1's nested deferred columns).
    pub unknown_zeros: bool,
}

impl ColumnRange {
    /// Elements of the column in the cluster.
    pub(crate) fn elements(&self) -> u64 {
        *self.starts.last().unwrap_or(&self.zeros)
    }
}

impl Cluster {
    /// The range of column `id` in this cluster: as the page list lists it, or for a column it does not list (one
    /// added after the cluster was written) as `column_range` makes it.
    pub(crate) fn range<'a>(&'a self, ntuple: &RNTuple, id: usize) -> Result<Cow<'a, ColumnRange>> {
        match self.columns.get(id) {
            Some(range) => Ok(Cow::Borrowed(range)),
            None => Ok(Cow::Owned(column_range(
                &ntuple.fields,
                &ntuple.columns[id],
                self.entries,
                None,
                ntuple.anchor.seek_footer,
            )?)),
        }
    }

    /// The pages of physical column `column` in this cluster (none when suppressed or not written in it).
    pub fn pages(&self, column: usize) -> &[Page] {
        self.columns.get(column).map_or(&[][..], |c| &c.pages)
    }

    /// The compression settings of `column`'s pages in this cluster (`algorithm * 100 + level`; 0 uncompressed).
    pub fn compression(&self, column: usize) -> u32 {
        self.columns.get(column).map_or(0, |c| c.compression)
    }
}

/// An RNTuple's schema and clusters, as `RootFile::rntuple` reads them.
#[derive(Debug, Clone, PartialEq)]
pub struct RNTuple {
    pub name: String,
    pub description: String,
    /// The program that wrote it (`ROOT v6.38.04`).
    pub writer: String,
    pub anchor: Anchor,
    pub entries: u64,
    /// Every field, the header's then the footer's (schema extension), by ID.
    pub fields: Vec<Field>,
    /// Every physical column, by ID.
    pub columns: Vec<Column>,
    /// Every cluster, in entry order.
    pub clusters: Vec<Cluster>,
    /// `TStreamerInfo` records carried in header and footer extension `extra_type_info` records (for
    /// `Structure::Streamer` fields).
    pub streamer_infos: Vec<StreamerInfo>,
    /// First parse error encountered in `extra_type_info` `kStreamerInfoList` records; deferred so
    /// corrupt extra streamer info never aborts opening or reading non-streamed fields, and surfaced
    /// only when a `Structure::Streamer` field actually needs a missing class.
    pub(crate) extra_streamer_info_error: Option<String>,
}

impl RNTuple {
    /// The top-level fields, in ID order.
    pub fn top_fields(&self) -> Vec<&Field> {
        self.fields.iter().filter(|f| f.parent.is_none()).collect()
    }

    /// The field at `path`: a top-level name, or the names of its ancestors and its own joined by `.`
    /// (`jets._0.pt`, `pair._1`, `child.:_0.base_a1`), as ROOT qualifies field names.
    pub fn field(&self, path: &str) -> Option<&Field> {
        self.chain(path)
            .map(|chain| &self.fields[*chain.last().unwrap()])
    }

    /// The IDs of the fields from the top-level field of `path` down to its own.
    pub(crate) fn chain(&self, path: &str) -> Option<Vec<usize>> {
        let mut parts = path.split('.');
        let top = parts.next()?;
        let mut chain = vec![
            self.fields
                .iter()
                .find(|f| f.parent.is_none() && f.name == top)?
                .id,
        ];
        for part in parts {
            let at = *chain.last().unwrap();
            chain.push(
                *self.fields[at]
                    .children
                    .iter()
                    .find(|&&c| self.fields[c].name == part)?,
            );
        }
        Some(chain)
    }

    /// The qualified name of field `id` (what `field` takes).
    pub fn path(&self, id: usize) -> String {
        let mut names = vec![self.fields[id].name.as_str()];
        let mut at = id;
        while let Some(parent) = self.fields[at].parent {
            names.push(&self.fields[parent].name);
            at = parent;
        }
        names.reverse();
        names.join(".")
    }

    /// Every field depth first, each with its qualified name (what `field` and `RootFile::read_field` take).
    pub fn walk(&self) -> Vec<(String, &Field)> {
        let mut out = Vec::new();
        let mut stack: Vec<usize> = self.top_fields().iter().rev().map(|f| f.id).collect();
        while let Some(id) = stack.pop() {
            out.push((self.path(id), &self.fields[id]));
            stack.extend(self.fields[id].children.iter().rev());
        }
        out
    }

    /// Compute per-field and per-column on-disk compressed & uncompressed byte totals from the
    /// RNTuple's cluster page lists without reading any page payloads.
    ///
    /// Physical columns are credited solely to their owning field (and its ancestor fields), so
    /// projected/alias fields never double-count storage in totals.
    pub fn storage_report(&self) -> RNTupleStorageReport {
        let mut columns: Vec<ColumnStorageReport> = self
            .columns
            .iter()
            .map(|c| ColumnStorageReport {
                column_id: c.id,
                field_id: c.field,
                column_type: c.column_type,
                bits: c.bits,
                pages: 0,
                elements: 0,
                compressed_bytes: 0,
                checksum_bytes: 0,
                uncompressed_bytes: 0,
            })
            .collect();

        for cluster in &self.clusters {
            for (col_id, range) in cluster.columns.iter().enumerate() {
                let Some(col) = self.columns.get(col_id) else {
                    continue;
                };
                let rep = &mut columns[col_id];
                for page in &range.pages {
                    rep.pages = rep.pages.saturating_add(1);
                    rep.elements = rep.elements.saturating_add(page.elements as u64);
                    rep.compressed_bytes = rep.compressed_bytes.saturating_add(page.locator.size);
                    if page.checksum {
                        rep.checksum_bytes = rep.checksum_bytes.saturating_add(8);
                    }
                    let uncomp = column::packed_len(page.elements as u64, col.bits).unwrap_or(0);
                    rep.uncompressed_bytes = rep.uncompressed_bytes.saturating_add(uncomp);
                }
            }
        }

        let n_fields = self.fields.len();
        let mut own_pages = vec![0u64; n_fields];
        let mut own_comp = vec![0u64; n_fields];
        let mut own_cksum = vec![0u64; n_fields];
        let mut own_uncomp = vec![0u64; n_fields];
        let mut total_pages = 0u64;
        let mut total_compressed_bytes = 0u64;
        let mut total_checksum_bytes = 0u64;
        let mut total_uncompressed_bytes = 0u64;

        for rep in &columns {
            total_pages = total_pages.saturating_add(rep.pages);
            total_compressed_bytes = total_compressed_bytes.saturating_add(rep.compressed_bytes);
            total_checksum_bytes = total_checksum_bytes.saturating_add(rep.checksum_bytes);
            total_uncompressed_bytes =
                total_uncompressed_bytes.saturating_add(rep.uncompressed_bytes);
            if rep.field_id < n_fields {
                own_pages[rep.field_id] = own_pages[rep.field_id].saturating_add(rep.pages);
                own_comp[rep.field_id] =
                    own_comp[rep.field_id].saturating_add(rep.compressed_bytes);
                own_cksum[rep.field_id] =
                    own_cksum[rep.field_id].saturating_add(rep.checksum_bytes);
                own_uncomp[rep.field_id] =
                    own_uncomp[rep.field_id].saturating_add(rep.uncompressed_bytes);
            }
        }

        let mut sub_pages = own_pages.clone();
        let mut sub_comp = own_comp.clone();
        let mut sub_cksum = own_cksum.clone();
        let mut sub_uncomp = own_uncomp.clone();
        for id in (0..n_fields).rev() {
            if let Some(parent) = self.fields[id].parent {
                sub_pages[parent] = sub_pages[parent].saturating_add(sub_pages[id]);
                sub_comp[parent] = sub_comp[parent].saturating_add(sub_comp[id]);
                sub_cksum[parent] = sub_cksum[parent].saturating_add(sub_cksum[id]);
                sub_uncomp[parent] = sub_uncomp[parent].saturating_add(sub_uncomp[id]);
            }
        }

        let fields = self
            .walk()
            .into_iter()
            .map(|(path, f)| FieldStorageReport {
                field_id: f.id,
                path,
                type_name: f.type_name.clone(),
                is_top_level: f.parent.is_none(),
                is_projected: f.projected_from.is_some(),
                pages: sub_pages[f.id],
                compressed_bytes: sub_comp[f.id],
                checksum_bytes: sub_cksum[f.id],
                uncompressed_bytes: sub_uncomp[f.id],
                own_compressed_bytes: own_comp[f.id],
                own_uncompressed_bytes: own_uncomp[f.id],
            })
            .collect();

        RNTupleStorageReport {
            entries: self.entries,
            clusters: self.clusters.len(),
            total_pages,
            total_compressed_bytes,
            total_checksum_bytes,
            total_uncompressed_bytes,
            metadata_compressed_bytes: self
                .anchor
                .nbytes_header
                .saturating_add(self.anchor.nbytes_footer),
            metadata_uncompressed_bytes: self
                .anchor
                .len_header
                .saturating_add(self.anchor.len_footer),
            fields,
            columns,
        }
    }
}

/// Storage statistics for one physical column across all clusters of an [`RNTuple`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnStorageReport {
    pub column_id: usize,
    pub field_id: usize,
    pub column_type: ColumnType,
    pub bits: u16,
    pub pages: u64,
    pub elements: u64,
    /// On-disk compressed page payload bytes (`sum(page.locator.size)`).
    pub compressed_bytes: u64,
    /// On-disk trailing XXH3-64 checksum bytes (`8` per checksummed page).
    pub checksum_bytes: u64,
    /// Uncompressed column page bytes (`sum(packed_len(page.elements, bits))`).
    pub uncompressed_bytes: u64,
}

impl ColumnStorageReport {
    /// Compression ratio (`uncompressed_bytes / compressed_bytes`, or `1.0` when empty).
    pub fn compression_ratio(&self) -> f64 {
        if self.compressed_bytes == 0 {
            1.0
        } else {
            self.uncompressed_bytes as f64 / self.compressed_bytes as f64
        }
    }
}

/// Storage statistics for one field of an [`RNTuple`] (covering its own physical columns and, for
/// composite fields, its descendant subfields).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldStorageReport {
    pub field_id: usize,
    /// Qualified field path (e.g. `"x"`, `"points"`, `"points._0.pt"`).
    pub path: String,
    pub type_name: String,
    pub is_top_level: bool,
    pub is_projected: bool,
    /// Total pages across this field's own physical columns and all descendant subfields.
    pub pages: u64,
    /// Total on-disk compressed page payload bytes across this field and its descendant subfields.
    pub compressed_bytes: u64,
    /// Total on-disk trailing XXH3-64 checksum bytes across this field and its descendant subfields.
    pub checksum_bytes: u64,
    /// Total uncompressed page bytes across this field and its descendant subfields.
    pub uncompressed_bytes: u64,
    /// On-disk compressed page payload bytes for this field's own physical columns only.
    pub own_compressed_bytes: u64,
    /// Uncompressed page bytes for this field's own physical columns only.
    pub own_uncompressed_bytes: u64,
}

impl FieldStorageReport {
    /// Compression ratio (`uncompressed_bytes / compressed_bytes`, or `1.0` when empty).
    pub fn compression_ratio(&self) -> f64 {
        if self.compressed_bytes == 0 {
            1.0
        } else {
            self.uncompressed_bytes as f64 / self.compressed_bytes as f64
        }
    }
}

/// Per-field and per-column storage breakdown of an [`RNTuple`] ([`RNTuple::storage_report`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RNTupleStorageReport {
    pub entries: u64,
    pub clusters: usize,
    /// Total pages across all physical columns.
    pub total_pages: u64,
    /// Total on-disk compressed page payload bytes across all physical columns.
    pub total_compressed_bytes: u64,
    /// Total on-disk trailing XXH3-64 checksum bytes across all physical columns.
    pub total_checksum_bytes: u64,
    /// Total uncompressed page bytes across all physical columns.
    pub total_uncompressed_bytes: u64,
    /// Header + footer envelope bytes on disk (from [`Anchor`]).
    pub metadata_compressed_bytes: u64,
    /// Header + footer envelope bytes uncompressed (from [`Anchor`]).
    pub metadata_uncompressed_bytes: u64,
    /// Per-field storage breakdown in depth-first [`RNTuple::walk`] order.
    pub fields: Vec<FieldStorageReport>,
    /// Per-physical-column storage breakdown in physical column ID order.
    pub columns: Vec<ColumnStorageReport>,
}

impl RNTupleStorageReport {
    /// Overall column-page compression ratio (`total_uncompressed_bytes / total_compressed_bytes`,
    /// or `1.0` when no page payloads exist).
    pub fn compression_ratio(&self) -> f64 {
        if self.total_compressed_bytes == 0 {
            1.0
        } else {
            self.total_uncompressed_bytes as f64 / self.total_compressed_bytes as f64
        }
    }

    /// Look up one field's storage report by its qualified path.
    pub fn field(&self, path: &str) -> Option<&FieldStorageReport> {
        self.fields.iter().find(|f| f.path == path)
    }

    /// Storage reports for top-level fields only, in schema order.
    pub fn top_fields(&self) -> Vec<&FieldStorageReport> {
        self.fields.iter().filter(|f| f.is_top_level).collect()
    }
}

/// `body` (`nbytes` on disk) as the `len` bytes it holds: as it is when the two are equal, else the ROOT compression
/// blocks it holds, one at a time, so that memory grows with what the blocks produce and not with what a length
/// claims.
pub(crate) fn inflate(body: &[u8], len: u64, what: &str, at: u64) -> Result<Vec<u8>> {
    if body.len() as u64 == len {
        return Ok(body.to_vec());
    }
    let wrong = |message: String| Error::format(at, format!("{what}: {message}"));
    let map_comp = |e: Error| match e {
        Error::Compression { algorithm, message } => Error::Compression {
            algorithm,
            message: format!("{message}, in {what} at byte {at}"),
        },
        other => other,
    };
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < body.len() {
        let header_end = pos
            .checked_add(9)
            .filter(|&e| e <= body.len())
            .ok_or_else(|| {
                wrong(format!(
                    "a compression block header cut short at byte {pos} of {}",
                    body.len()
                ))
            })?;
        let header = &body[pos..header_end];
        let u24 = |b: &[u8]| b[0] as usize | (b[1] as usize) << 8 | (b[2] as usize) << 16;
        let (compressed, uncompressed) = (u24(&header[3..6]), u24(&header[6..9]));
        let block_end = header_end
            .checked_add(compressed)
            .filter(|&e| e <= body.len())
            .ok_or_else(|| wrong(format!("a compression block of {compressed} bytes at byte {pos} runs past the {} bytes", body.len())))?;
        let block = &body[pos..block_end];
        if (out.len() as u64).saturating_add(uncompressed as u64) > len {
            return Err(wrong(format!(
                "compression blocks hold more than the {len} bytes expected"
            )));
        }
        // Fast path: single-block compressed payload (the common case for RNTuple pages and envelopes)
        // avoids allocating a second buffer and copying `decompress`'s output.
        if pos == 0 && block_end == body.len() {
            if uncompressed as u64 != len {
                return Err(wrong(format!(
                    "compression blocks hold {uncompressed} bytes, {len} expected"
                )));
            }
            return decompress(block, uncompressed).map_err(map_comp);
        }
        out.extend(decompress(block, uncompressed).map_err(map_comp)?);
        pos = block_end;
    }
    if out.len() as u64 != len {
        return Err(wrong(format!(
            "compression blocks hold {} bytes, {len} expected",
            out.len()
        )));
    }
    Ok(out)
}

fn structure(code: u16) -> Structure {
    match code {
        0 => Structure::Plain,
        1 => Structure::Collection,
        2 => Structure::Record,
        3 => Structure::Variant,
        4 => Structure::Streamer,
        other => Structure::Unknown(other),
    }
}

/// Adds a schema description (the header's, or the footer's extension) to the fields and columns so far: field IDs
/// and physical column IDs continue from those before.
#[allow(clippy::too_many_arguments)]
fn add_schema(
    fields: &mut Vec<Field>,
    columns: &mut Vec<Column>,
    aliases: &mut Vec<(usize, usize)>,
    streamer_infos: &mut Vec<StreamerInfo>,
    extra_streamer_info_error: &mut Option<String>,
    schema: Schema,
    extension: bool,
    at: u64,
) -> Result<()> {
    let base = fields.len();
    for (i, record) in schema.fields.into_iter().enumerate() {
        let FieldRecord {
            field_version,
            type_version,
            parent,
            structure: code,
            name,
            type_name,
            type_alias,
            description,
            repetitions,
            source,
            checksum,
        } = record;
        let id = base + i;
        let parent = parent as usize;
        let parent = if parent == id {
            None
        } else if parent < id {
            Some(parent)
        } else {
            return Err(Error::Unsupported(format!(
                "RNTuple field {id} ({name}): its parent {parent} comes after it"
            )));
        };
        fields.push(Field {
            id,
            name,
            type_name,
            type_alias,
            description,
            structure: structure(code),
            repetitions,
            parent,
            children: Vec::new(),
            projected_from: source.map(|s| s as usize),
            field_version,
            type_version,
            type_checksum: checksum,
            extension,
            columns: Vec::new(),
        });
        if let Some(parent) = parent {
            fields[parent].children.push(id);
        }
    }
    for ColumnRecord {
        kind,
        bits,
        field,
        representation,
        first_element,
        range,
    } in schema.columns
    {
        let id = columns.len();
        columns.push(Column {
            id,
            column_type: ColumnType::from_code(kind),
            bits,
            field: field as usize,
            representation,
            index: 0,
            first_element: first_element.unsigned_abs(),
            suppressed_until_first: first_element < 0,
            value_range: range,
            extension,
        });
    }
    aliases.extend(
        schema
            .aliases
            .into_iter()
            .map(|(physical, field)| (physical as usize, field as usize)),
    );
    for extra in schema.extra_type_info {
        if extra.content_id == EXTRA_STREAMER_INFO_LIST {
            match parse_extra_streamer_infos(&extra.content, at) {
                Ok(infos) => streamer_infos.extend(infos),
                Err(e) => {
                    if extra_streamer_info_error.is_none() {
                        *extra_streamer_info_error = Some(e.to_string());
                    }
                }
            }
        }
    }
    Ok(())
}

/// The fields' columns (physical columns first, in ID order, then alias columns), each column's index within its
/// representation, and checks that every ID named exists. Maintains `Field::columns`'s documented ordering
/// invariant: ordered by representation, then by index within each representation.
fn attach_columns(
    fields: &mut [Field],
    columns: &mut [Column],
    aliases: &[(usize, usize)],
    at: u64,
) -> Result<()> {
    let n = fields.len();
    for field in fields.iter() {
        if let Some(source) = field.projected_from.filter(|s| *s >= n) {
            return Err(Error::format(
                at,
                format!(
                    "RNTuple field {} is projected from field {source}, of {n}",
                    field.name
                ),
            ));
        }
    }
    let mut rep_counts: HashMap<(usize, u16), usize> = HashMap::new();
    let mut attach =
        |fields: &mut [Field], columns: &mut [Column], field: usize, column: usize| -> Result<()> {
            let f = fields.get_mut(field).ok_or_else(|| {
                Error::format(
                    at,
                    format!("RNTuple column {column} belongs to field {field}, of {n}"),
                )
            })?;
            let representation = columns[column].representation;
            let count = rep_counts.entry((field, representation)).or_insert(0);
            let index = u16::try_from(*count).map_err(|_| {
                Error::format(
                    at,
                    format!(
                        "RNTuple field {} representation {representation} has more than {} columns",
                        f.name,
                        u16::MAX as usize + 1
                    ),
                )
            })?;
            *count += 1;
            if columns[column].field == field {
                columns[column].index = index;
            }
            f.columns.push(column);
            Ok(())
        };
    for column in 0..columns.len() {
        attach(fields, columns, columns[column].field, column)?;
    }
    for &(physical, field) in aliases {
        if physical >= columns.len() {
            return Err(Error::format(
                at,
                format!(
                    "RNTuple alias column names physical column {physical}, of {}",
                    columns.len()
                ),
            ));
        }
        attach(fields, columns, field, physical)?;
    }
    for f in fields.iter_mut() {
        if f.columns.len() > 1 {
            // Stable sort preserves per-representation declaration order (i.e. `index` order).
            f.columns.sort_by_key(|&c| columns[c].representation);
        }
    }
    Ok(())
}

/// Refuses a field tree deeper than `MAX_FIELD_DEPTH` (each field's parent comes before it).
fn check_depth(fields: &[Field], name: &str) -> Result<()> {
    let mut depth = vec![0usize; fields.len()];
    for f in fields {
        depth[f.id] = f.parent.map_or(0, |p| depth[p]) + 1;
        if depth[f.id] > MAX_FIELD_DEPTH {
            return Err(Error::Unsupported(format!("RNTuple {name}: field {} is nested {} deep, deeper than the {MAX_FIELD_DEPTH} levels read", f.id, depth[f.id])));
        }
    }
    Ok(())
}

/// Elements per entry of a field's columns, the repetitions of the field and its ancestors multiplied, and whether
/// a collection or variant is among its ancestors (then the count is per item, not per entry).
fn per_entry(fields: &[Field], id: usize) -> (Option<u64>, bool) {
    let mut product = Some(1u64);
    let mut nested = false;
    let mut at = Some(id);
    while let Some(f) = at {
        product = product.and_then(|p| p.checked_mul(fields[f].repetitions.max(1)));
        nested |= f != id
            && matches!(
                fields[f].structure,
                Structure::Collection | Structure::Variant
            );
        at = fields[f].parent;
    }
    (product, nested)
}

/// Validate that all envelope on-disk spans (header, footer, and page lists) fit within `file_size`,
/// are non-empty, and do not overlap one another.
fn check_non_overlapping_envelopes(
    spans: &[(u64, u64)],
    max_key_size: u64,
    file_size: u64,
) -> Result<()> {
    let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for &(offset, size) in spans {
        if size == 0 {
            return Err(Error::format(
                offset,
                "RNTuple envelope has zero on-disk size",
            ));
        }
        let on_disk = if max_key_size > 0 && size > max_key_size {
            max_key_size
        } else {
            size
        };
        let end = offset
            .checked_add(on_disk)
            .filter(|&e| e <= file_size)
            .ok_or_else(|| {
                Error::format(
                    offset,
                    format!("RNTuple envelope of {on_disk} bytes at byte {offset} runs past the end of the file ({file_size} bytes)"),
                )
            })?;
        intervals.push((offset, end));
    }
    intervals.sort_unstable();
    for w in intervals.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(Error::format(
                w[1].0,
                format!(
                    "RNTuple envelopes overlap on disk ([{}..{}) and [{}..{}))",
                    w[0].0, w[0].1, w[1].0, w[1].1
                ),
            ));
        }
    }
    Ok(())
}

/// Validate footer cluster-group entry continuity before fetching any page lists.
fn validate_groups_continuity(groups: &[format::GroupRecord]) -> Result<()> {
    let mut expected_entry = 0u64;
    for (g, group) in groups.iter().enumerate() {
        if group.clusters == 0 && group.entry_span != 0 {
            return Err(Error::format(
                group.page_list.offset,
                format!(
                    "RNTuple cluster group {g}: 0 clusters cannot span {} entries",
                    group.entry_span
                ),
            ));
        }
        if group.clusters > 0 && group.min_entry != expected_entry {
            return Err(Error::format(
                group.page_list.offset,
                format!(
                    "RNTuple cluster group {g}: starts at entry {}, expected {expected_entry}",
                    group.min_entry
                ),
            ));
        }
        expected_entry = expected_entry
            .checked_add(group.entry_span)
            .ok_or_else(|| {
                Error::format(
                    group.page_list.offset,
                    "RNTuple cluster group entries overflow",
                )
            })?;
    }
    Ok(())
}

/// Validate and append one cluster group's parsed page list directly into `clusters`, advancing `next`.
fn append_cluster_group(
    g: usize,
    group: &format::GroupRecord,
    list: Vec<format::ClusterRecord>,
    fields: &[Field],
    columns: &[Column],
    clusters: &mut Vec<Cluster>,
    next: &mut u64,
) -> Result<()> {
    if list.len() != group.clusters as usize {
        return Err(Error::format(
            group.page_list.offset,
            format!(
                "RNTuple cluster group {g}: the footer says {} clusters, the page list holds {}",
                group.clusters,
                list.len()
            ),
        ));
    }
    let span: u64 = list
        .iter()
        .try_fold(0u64, |s, c| s.checked_add(c.entries))
        .ok_or_else(|| Error::format(group.page_list.offset, "RNTuple cluster entries overflow"))?;
    if span != group.entry_span
        || list
            .first()
            .is_some_and(|c| c.first_entry != group.min_entry)
    {
        let footer = format!(
            "entries {} + {} in the footer",
            group.min_entry, group.entry_span
        );
        return Err(Error::format(
            group.page_list.offset,
            format!("RNTuple cluster group {g}: {footer}, the page list's clusters say otherwise"),
        ));
    }
    for record in list {
        if record.first_entry != *next {
            return Err(Error::format(
                group.page_list.offset,
                format!(
                    "RNTuple cluster of group {g} starts at entry {}, the one before ends at {}",
                    record.first_entry, *next
                ),
            ));
        }
        *next = record
            .first_entry
            .checked_add(record.entries)
            .ok_or_else(|| {
                Error::format(group.page_list.offset, "RNTuple cluster entries overflow")
            })?;
        if record.columns.len() > columns.len() {
            return Err(Error::format(
                group.page_list.offset,
                format!(
                    "RNTuple page list holds {} columns, the schema {}",
                    record.columns.len(),
                    columns.len()
                ),
            ));
        }
        let mut ranges = Vec::with_capacity(record.columns.len());
        for (column, found) in columns.iter().zip(record.columns) {
            ranges.push(column_range(
                fields,
                column,
                record.entries,
                Some(found),
                group.page_list.offset,
            )?);
        }
        clusters.push(Cluster {
            first_entry: record.first_entry,
            entries: record.entries,
            group: g,
            columns: ranges,
        });
    }
    Ok(())
}

/// The range of `column` in a cluster of `entries`, from its pages there (`found`; `None` when the page list does
/// not list it: the column was added after the cluster was written). `at` is where an error points.
fn column_range(
    fields: &[Field],
    column: &Column,
    entries: u64,
    found: Option<ColumnPages>,
    at: u64,
) -> Result<ColumnRange> {
    let (suppressed, compression, pages) = match found {
        Some(ColumnPages {
            first_element: None,
            ..
        }) => (true, 0, Vec::new()),
        Some(ColumnPages {
            first_element: Some(_),
            compression,
            pages,
        }) => (false, compression, pages),
        None => (column.suppressed_until_first, 0, Vec::new()),
    };
    let mut range = ColumnRange {
        suppressed,
        zeros: 0,
        compression,
        pages,
        starts: Vec::new(),
        unknown_zeros: false,
    };
    if column.first_element > 0 && !suppressed {
        // A deferred column: its elements in this cluster are those of the cluster's entries, the pages holding the
        // last of them and zero bytes the others.
        let (per_entry, nested) = per_entry(fields, column.field);
        let held: u64 = range
            .pages
            .iter()
            .try_fold(0u64, |acc, p| acc.checked_add(p.elements as u64))
            .ok_or_else(|| {
                Error::format(
                    at,
                    format!(
                        "RNTuple deferred column {} element count overflows",
                        column.id
                    ),
                )
            })?;
        match per_entry.and_then(|p| p.checked_mul(entries)) {
            _ if nested => range.unknown_zeros = true,
            Some(all) if all >= held => range.zeros = all - held,
            _ => return Err(Error::format(at, format!("RNTuple deferred column {} holds {held} elements in a cluster of {entries} entries", column.id))),
        }
    }
    if !range.pages.is_empty() {
        let mut start = range.zeros;
        range.starts.reserve_exact(range.pages.len() + 1);
        range.starts.push(start);
        for page in &range.pages {
            start = start.checked_add(page.elements as u64).ok_or_else(|| {
                Error::format(
                    at,
                    format!("RNTuple column {} page element count overflows", column.id),
                )
            })?;
            range.starts.push(start);
        }
    }
    Ok(range)
}

/// Bytes of one RNTuple blob: a zero-copy view into a shared coalesced buffer for single-key blobs,
/// or an `Arc`-shared reassembled buffer for multi-key chunked blobs.
#[derive(Clone)]
pub(crate) enum BlobBytes {
    Shared(SpanBytes),
    Owned(Arc<Vec<u8>>),
}

impl Deref for BlobBytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            BlobBytes::Shared(s) => s,
            BlobBytes::Owned(v) => v,
        }
    }
}

impl AsRef<[u8]> for BlobBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl std::fmt::Debug for BlobBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlobBytes")
            .field("len", &self.len())
            .finish()
    }
}

impl PartialEq<Vec<u8>> for BlobBytes {
    fn eq(&self, other: &Vec<u8>) -> bool {
        &**self == other.as_slice()
    }
}

/// Bytes `(offset, length)` of `source`, each checked to lie inside it before anything is read, read as
/// `RootFile::read_span_slices` reads them: joined where less than 8 kB apart, returned as zero-copy views
/// into shared `Arc<Vec<u8>>` buffers.
pub(crate) fn read_spans<B: ByteSource + ?Sized>(
    source: &B,
    spans: &[(u64, u64)],
    what: &str,
) -> Result<Vec<SpanBytes>> {
    read_span_slices_from(source, spans, what)
}

/// Blobs `(offset, size)` of `source`, reassembling any blob longer than `max_key_size` across its continuation
/// keys (`RMiniFileReader::ReadBuffer` / `RNTupleFileWriter::WriteBlob`): when `max_key_size > 0` and
/// `size > max_key_size`, the first key at `offset` holds `max_key_size` bytes whose tail carries `n` little-endian
/// `u64` offsets to the extra chunks (`n = ceil((size - m) / (m - 8))`, `8 * n <= m`), and the first `m - 8 * n`
/// bytes followed by the `n` extra chunks (each `min(m, remaining)` bytes) form the blob. All first chunks are read
/// in one coalesced `read_spans` call, and all extra chunks (when any blob is chunked) in a second coalesced call.
pub(crate) fn read_blobs<B: ByteSource + ?Sized>(
    source: &B,
    blobs: &[(u64, u64)],
    max_key_size: u64,
    what: &str,
) -> Result<Vec<BlobBytes>> {
    enum Plan {
        Single,
        Chunked {
            offset: u64,
            size: usize,
            first_data: usize,
            extra_chunks: usize,
        },
    }
    let file_size = source.len();
    let total_budget = file_size.saturating_mul(2);
    let mut total_bytes = 0u64;
    let mut total_chunked_bytes = 0u64;
    let mut plans = Vec::with_capacity(blobs.len());
    let mut first_spans = Vec::with_capacity(blobs.len());
    let mut any_chunked = false;
    for &(offset, size) in blobs {
        total_bytes = total_bytes.checked_add(size).ok_or_else(|| {
            Error::format(
                offset,
                format!("{what}: total requested blob size overflows"),
            )
        })?;
        if total_bytes > total_budget {
            return Err(Error::format(
                offset,
                format!("{what}: requested blobs total {total_bytes} bytes, exceeding budget of {total_budget} bytes for file of {file_size} bytes"),
            ));
        }
        if max_key_size == 0 || size <= max_key_size {
            plans.push(Plan::Single);
            first_spans.push((offset, size));
            continue;
        }
        let m = max_key_size;
        if m <= 8 {
            return Err(Error::format(offset, format!("{what}: chunked blob of {size} bytes with maximum key size {m} (must exceed 8)")));
        }
        if size > file_size {
            return Err(Error::format(offset, format!("{what} of {size} bytes at byte {offset} runs past the end of the file ({file_size} bytes)")));
        }
        total_chunked_bytes = total_chunked_bytes.checked_add(size).ok_or_else(|| {
            Error::format(offset, format!("{what}: total chunked blob size overflows"))
        })?;
        if total_chunked_bytes > file_size {
            return Err(Error::format(
                offset,
                format!("{what}: chunked blobs total {total_chunked_bytes} bytes, exceeding file size ({file_size} bytes)"),
            ));
        }
        let size_usize = usize::try_from(size).map_err(|_| {
            Error::format(
                offset,
                format!("{what} of {size} bytes overflows addressable memory"),
            )
        })?;
        let _ = usize::try_from(m).map_err(|_| {
            Error::format(
                offset,
                format!("{what}: maximum key size {m} overflows addressable memory"),
            )
        })?;
        let n = (size - m).div_ceil(m - 8);
        let offsets_bytes = n
            .checked_mul(8)
            .filter(|&t| t <= m)
            .ok_or_else(|| Error::format(offset, format!("{what} of {size} bytes requires {n} extra chunks, whose offsets do not fit in maximum key size {m}")))?;
        let first_data = (m - offsets_bytes) as usize;
        let extra_chunks = usize::try_from(n)
            .map_err(|_| Error::format(offset, format!("{what}: {n} extra chunks overflow")))?;
        plans.push(Plan::Chunked {
            offset,
            size: size_usize,
            first_data,
            extra_chunks,
        });
        first_spans.push((offset, m));
        any_chunked = true;
    }
    let first_raws = read_spans(source, &first_spans, what)?;
    if !any_chunked {
        return Ok(first_raws.into_iter().map(BlobBytes::Shared).collect());
    }
    let mut extra_spans = Vec::new();
    for (plan, first) in plans.iter().zip(&first_raws) {
        if let &Plan::Chunked {
            offset,
            size,
            first_data,
            extra_chunks,
        } = plan
        {
            let tail = first
                .get(first_data..)
                .filter(|t| t.len() == extra_chunks * 8)
                .ok_or_else(|| {
                    Error::format(offset, format!("{what}: first chunk shorter than expected"))
                })?;
            let mut remaining = (size - first_data) as u64;
            for raw_off in tail.chunks_exact(8) {
                let chunk_off = u64::from_le_bytes(raw_off.try_into().unwrap());
                let chunk_len = remaining.min(max_key_size);
                remaining -= chunk_len;
                extra_spans.push((chunk_off, chunk_len));
            }
            if remaining != 0 {
                return Err(Error::format(offset, format!("{what}: chunked blob of {size} bytes left {remaining} bytes unaccounted for")));
            }
        }
    }
    let extra_raws = read_spans(source, &extra_spans, what)?;
    let mut extras = extra_raws.into_iter();
    let mut out = Vec::with_capacity(plans.len());
    for (plan, first) in plans.into_iter().zip(first_raws) {
        match plan {
            Plan::Single => out.push(BlobBytes::Shared(first)),
            Plan::Chunked {
                size,
                first_data,
                extra_chunks,
                ..
            } => {
                let mut buf = Vec::with_capacity(size);
                buf.extend_from_slice(&first[..first_data]);
                for _ in 0..extra_chunks {
                    buf.extend_from_slice(&extras.next().expect("extra chunk present"));
                }
                debug_assert_eq!(buf.len(), size);
                out.push(BlobBytes::Owned(Arc::new(buf)));
            }
        }
    }
    Ok(out)
}

/// The RNTuple `name` whose anchor is `anchor`, its envelopes read from `source`: what `RootFile::rntuple` does once
/// it has the anchor. Public for the fuzz targets, which make the bytes of an RNTuple without a ROOT file around it.
#[doc(hidden)]
pub fn open_with_anchor<B: ByteSource + ?Sized>(
    source: &B,
    anchor: Anchor,
    name: &str,
) -> Result<RNTuple> {
    let max = anchor.max_key_size;
    let file_size = source.len();
    let header_footer = [
        (anchor.seek_header, anchor.nbytes_header),
        (anchor.seek_footer, anchor.nbytes_footer),
    ];
    check_non_overlapping_envelopes(&header_footer, max, file_size)?;
    let (header, footer) = {
        let raw = read_blobs(source, &header_footer, max, "an RNTuple envelope")?;
        let header = format::parse_header(
            &inflate(
                &raw[0],
                anchor.len_header,
                "RNTuple header envelope",
                anchor.seek_header,
            )?,
            anchor.seek_header,
        )?;
        let footer = format::parse_footer(
            &inflate(
                &raw[1],
                anchor.len_footer,
                "RNTuple footer envelope",
                anchor.seek_footer,
            )?,
            anchor.seek_footer,
            header.checksum,
        )?;
        (header, footer)
    };
    let (mut fields, mut columns, mut aliases, mut streamer_infos) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut extra_streamer_info_error = None;
    add_schema(
        &mut fields,
        &mut columns,
        &mut aliases,
        &mut streamer_infos,
        &mut extra_streamer_info_error,
        header.schema,
        false,
        anchor.seek_header,
    )?;
    add_schema(
        &mut fields,
        &mut columns,
        &mut aliases,
        &mut streamer_infos,
        &mut extra_streamer_info_error,
        footer.extension,
        true,
        anchor.seek_footer,
    )?;
    attach_columns(&mut fields, &mut columns, &aliases, anchor.seek_header)?;
    check_depth(&fields, name)?;
    validate_groups_continuity(&footer.groups)?;
    let mut all_envelopes = Vec::with_capacity(2 + footer.groups.len());
    all_envelopes.extend_from_slice(&header_footer);
    for group in &footer.groups {
        all_envelopes.push((group.page_list.offset, group.page_list.size));
    }
    check_non_overlapping_envelopes(&all_envelopes, max, file_size)?;
    // Stream page lists one group at a time so raw and inflated page-list buffers are dropped immediately.
    let mut clusters = Vec::new();
    let mut entries = 0u64;
    for (g, group) in footer.groups.iter().enumerate() {
        let list = {
            let raws = read_blobs(
                source,
                &[(group.page_list.offset, group.page_list.size)],
                max,
                "an RNTuple page list",
            )?;
            let data = inflate(
                &raws[0],
                group.page_list_length,
                "RNTuple page list envelope",
                group.page_list.offset,
            )?;
            format::parse_page_list(&data, group.page_list.offset, header.checksum)?
        };
        append_cluster_group(
            g,
            group,
            list,
            &fields,
            &columns,
            &mut clusters,
            &mut entries,
        )?;
    }
    Ok(RNTuple {
        name: header.name,
        description: header.description,
        writer: header.writer,
        anchor,
        entries,
        fields,
        columns,
        clusters,
        streamer_infos,
        extra_streamer_info_error,
    })
}

/// `RootFile::read_field` over any source holding the RNTuple's pages. Public for the fuzz targets.
#[doc(hidden)]
pub fn read_field_from<B: ByteSource + ?Sized>(
    source: &B,
    ntuple: &RNTuple,
    path: &str,
    first: u64,
    last: u64,
) -> Result<FieldData> {
    read::read_field(source, ntuple, path, first, last)
}

/// One page's bytes on disk (`body`, compressed unless it holds exactly the elements' bytes) decoded as a column of
/// `code` and `bits`, then converted to every field type the column can be read as; returns the number of elements.
/// Public for the fuzz targets.
#[doc(hidden)]
pub fn decode_page(
    code: u16,
    bits: u16,
    range: Option<(f64, f64)>,
    body: &[u8],
    elements: u32,
) -> Result<usize> {
    let column_type = ColumnType::from_code(code);
    match column_type.bit_range() {
        None => return Err(Error::Unsupported(format!("column type {code:#x}"))),
        Some((lo, hi)) if bits < lo || bits > hi => {
            return Err(Error::format(
                0,
                format!("{column_type:?} column of {bits} bits"),
            ))
        }
        _ => {}
    }
    if column_type == ColumnType::Real32Quant
        && !range.is_some_and(|(min, max)| min.is_finite() && max.is_finite() && min < max)
    {
        return Err(Error::format(
            0,
            format!("quantized column of value range {range:?}"),
        ));
    }
    let len = column::packed_len(elements as u64, bits)
        .ok_or_else(|| Error::format(0, "page length overflows"))?;
    let data = inflate(body, len, "page", 0)?;
    let n = elements as usize;
    let page =
        column::decode_page(column_type, bits, range, data, n).map_err(|m| Error::format(0, m))?;
    use crate::columns::Kind::*;
    for kind in [Bool, I8, U8, I16, U16, I32, U32, I64, U64, F32, F64] {
        if column::compatible(kind, false, column_type) {
            let mut out = Vec::new();
            if column::append_decoded_slice(&page, column_type, kind, 0, n, &mut out).is_ok() {
                assert_eq!(out.len(), n * kind.size());
            }
        }
    }
    Ok(n)
}

impl<S: ByteSource> RootFile<S> {
    /// The RNTuple behind `key` (class `ROOT::RNTuple`): its schema and clusters, from its anchor, header, footer
    /// and page lists.
    pub fn rntuple(&self, key: &Key) -> Result<RNTuple> {
        match key.class_name.as_str() {
            "ROOT::RNTuple" => {}
            "ROOT::Experimental::RNTuple" => {
                return Err(Error::Unsupported(format!(
                    "{}: a pre-release RNTuple (ROOT::Experimental::RNTuple, format 0.x)",
                    key.name
                )))
            }
            other => {
                return Err(Error::KeyNotFound(format!(
                    "{} is a {other} not an RNTuple",
                    key.name
                )))
            }
        }
        let (object, origin) = self.read_object(key)?;
        let anchor = parse_anchor(&object, key.seek_key + origin)?;
        open_with_anchor(self.source(), anchor, &key.name)
    }

    /// The RNTuple at `path` (`name` or `dir/sub/name`), found as `key_at` finds it.
    pub fn rntuple_at(&self, path: &str) -> Result<RNTuple> {
        self.rntuple(&self.key_at(path)?)
    }

    /// The values of the field at `path` (a top-level field, or a subfield by its qualified name, as
    /// `RNTuple::field` takes it) for entries `first..last`, reading only the pages that hold them. A subfield comes
    /// inside its ancestors, each holding only the branch that leads to it: `jets._0.pt` of a `std::vector<Jet>` is a
    /// `Collection` of `Record`s holding `pt` alone, and a single alternative of a `std::variant` (`var._1`) returns
    /// `FieldData::Optional` (fetching only the switch column and that alternative).
    ///
    /// Clusters are processed one at a time so peak working memory stays bounded to the output plus
    /// one cluster's decoded pages. Collection items and page elements have bytes in the file behind
    /// them; the zeros of a column added while writing, in the entries before it, do not, and one
    /// call makes at most [`MAX_ZEROS_PER_READ`] of them: past that it is refused with
    /// `Error::Unsupported`, and fewer entries per call read them.
    pub fn read_field(
        &self,
        ntuple: &RNTuple,
        path: &str,
        first: u64,
        last: u64,
    ) -> Result<FieldData> {
        let table = || self.streamer_table();
        let infos = || self.cached_streamer_infos();
        let fallback = read::FileStreamerFallback {
            table: &table,
            infos: &infos,
        };
        read::read_field_with_options(
            self.source(),
            ntuple,
            path,
            first,
            last,
            Some(&fallback),
            self.decompression_threads(),
        )
    }

    /// The values of multiple fields at `paths` for entries `first..last`, sharing one coalesced
    /// page-fetch and parallel decompression wave per nesting level within each cluster across all
    /// requested fields.
    ///
    /// Pages shared by multiple paths (for example, subfields of the same collection or repeated
    /// field paths) are fetched and decoded once. Output order matches `paths`.
    pub fn read_fields(
        &self,
        ntuple: &RNTuple,
        paths: &[&str],
        first: u64,
        last: u64,
    ) -> Result<Vec<FieldData>> {
        let table = || self.streamer_table();
        let infos = || self.cached_streamer_infos();
        let fallback = read::FileStreamerFallback {
            table: &table,
            infos: &infos,
        };
        read::read_fields_with_options(
            self.source(),
            ntuple,
            paths,
            first,
            last,
            Some(&fallback),
            self.decompression_threads(),
        )
    }

    /// Create a persistent single-cluster-cached [`FieldReader`] for sequential batch reads on
    /// `ntuple`, keeping the active cluster's decoded pages across calls so each page is fetched
    /// and inflated once.
    pub fn rntuple_reader<'a>(&'a self, ntuple: &'a RNTuple) -> FieldReader<'a, S> {
        FieldReader::new(self, ntuple)
    }

    /// Stream `paths` across all entries `0..ntuple.entries` in batches of `batch_size` entries,
    /// reusing the active cluster's decoded pages across sequential batches.
    pub fn rntuple_batches<'a>(
        &'a self,
        ntuple: &'a RNTuple,
        paths: &[&str],
        batch_size: u64,
    ) -> Result<RNTupleBatches<'a, S>> {
        RNTupleBatches::new(self, ntuple, paths, batch_size)
    }

    /// Stream `paths` across entries `first..last` in batches of `batch_size` entries, reusing the
    /// active cluster's decoded pages across sequential batches.
    pub fn rntuple_batches_range<'a>(
        &'a self,
        ntuple: &'a RNTuple,
        paths: &[&str],
        first: u64,
        last: u64,
        batch_size: u64,
    ) -> Result<RNTupleBatches<'a, S>> {
        RNTupleBatches::new_range(self, ntuple, paths, first, last, batch_size)
    }
}

/// The physical columns of each representation of a field, by representation index.
pub(crate) fn representations(ntuple: &RNTuple, field: &Field) -> BTreeMap<u16, Vec<usize>> {
    let mut out: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
    for &c in &field.columns {
        out.entry(ntuple.columns[c].representation)
            .or_default()
            .push(c);
    }
    out
}
