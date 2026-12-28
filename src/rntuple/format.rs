//! The RNTuple binary format, version 1 (`tree/ntuple/doc/BinaryFormatSpecification.md` of ROOT 6.34 to 6.38):
//! the big-endian anchor a `ROOT::RNTuple` key holds, and the little-endian header, footer and page list envelopes
//! with their frames and locators. Every envelope's XxHash-3 is verified, and so is the anchor's.

use crate::cursor::{Cursor, BYTE_COUNT_MASK, NEW_CLASS_TAG};
use crate::error::{Error, Result};
use crate::streamed::{pointer, Pointer};
use crate::streamer_info::{parse_streamer_infos, StreamerInfo};

/// The XxHash-3 (64 bits, seed 0) the format uses for every checksum.
pub fn xxh3(data: &[u8]) -> u64 {
    xxhash_rust::xxh3::xxh3_64(data)
}

/// What a `ROOT::RNTuple` key holds: the format version of the writer and where the header and footer envelopes are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Anchor {
    /// Epoch, major, minor and patch version of the format the writer supports (1.0.0.0 to 1.0.1.x for ROOT 6.34 to
    /// 6.38).
    pub version: [u16; 4],
    pub seek_header: u64,
    /// Bytes of the header envelope on disk (compressed).
    pub nbytes_header: u64,
    /// Bytes of the header envelope uncompressed.
    pub len_header: u64,
    pub seek_footer: u64,
    pub nbytes_footer: u64,
    pub len_footer: u64,
    /// The largest blob one key holds; a longer one continues in other keys (0: no limit).
    pub max_key_size: u64,
}

/// The anchor from the object bytes of its key: a byte count, the class version (2 since ROOT 6.34), the version
/// and envelope links, big-endian, then the XxHash-3 of everything after the class version. A later class version
/// may append members before the checksum; they are ignored. Format epoch 0 (the pre-release) and any epoch above 1
/// are refused.
pub fn parse_anchor(object: &[u8], at: u64) -> Result<Anchor> {
    const FIELDS: usize = 4 * 2 + 7 * 8;
    let mut c = Cursor::new(object, at);
    if object.len() < 6 + FIELDS + 8 {
        return Err(c.error(format!(
            "RNTuple anchor of {} bytes, at least {} expected",
            object.len(),
            6 + FIELDS + 8
        )));
    }
    // The byte count covers the class version and the members; the checksum of the members follows.
    let count = c.u32()?;
    let end = 4 + (count & !BYTE_COUNT_MASK) as usize;
    if count & BYTE_COUNT_MASK == 0 || end < 6 + FIELDS || end + 8 > object.len() {
        return Err(c.error(format!(
            "RNTuple anchor byte count {:#x} does not match its {} bytes",
            count,
            object.len()
        )));
    }
    let class_version = c.u16()?;
    if class_version < 2 {
        return Err(Error::Unsupported(format!(
            "RNTuple anchor class version {class_version} (ROOT 6.34 and later write 2)"
        )));
    }
    let checked = &object[6..end];
    let stored = u64::from_be_bytes(object[end..end + 8].try_into().unwrap());
    if xxh3(checked) != stored {
        return Err(Error::format(
            at,
            format!(
                "RNTuple anchor checksum {stored:016x} does not match its contents ({:016x})",
                xxh3(checked)
            ),
        ));
    }
    let version = [c.u16()?, c.u16()?, c.u16()?, c.u16()?];
    match version[0] {
        0 => {
            return Err(Error::Unsupported(format!(
                "pre-release RNTuple format {}.{}.{}.{} (epoch 0)",
                version[0], version[1], version[2], version[3]
            )))
        }
        1 => {}
        epoch => {
            return Err(Error::Unsupported(format!(
                "RNTuple format epoch {epoch} (version {}.{}.{}.{}); this reader knows epoch 1",
                version[0], version[1], version[2], version[3]
            )))
        }
    }
    Ok(Anchor {
        version,
        seek_header: c.u64()?,
        nbytes_header: c.u64()?,
        len_header: c.u64()?,
        seek_footer: c.u64()?,
        nbytes_footer: c.u64()?,
        len_footer: c.u64()?,
        max_key_size: c.u64()?,
    })
}

/// Little-endian reader over part of one envelope. Errors name the envelope, its position in the file and the byte
/// within the (uncompressed) envelope.
#[derive(Clone)]
pub(crate) struct Le<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
    what: &'static str,
    at: u64,
}

impl<'a> Le<'a> {
    pub(crate) fn new(data: &'a [u8], what: &'static str, at: u64) -> Self {
        Le {
            data,
            pos: 0,
            end: data.len(),
            what,
            at,
        }
    }

    pub(crate) fn error(&self, message: impl std::fmt::Display) -> Error {
        Error::format(
            self.at,
            format!(
                "{} (at byte {} of the file), byte {}: {message}",
                self.what, self.at, self.pos
            ),
        )
    }

    pub(crate) fn remaining(&self) -> usize {
        self.end - self.pos
    }

    pub(crate) fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.remaining() < n {
            return Err(self.error(format!(
                "need {n} bytes, {} remain in the frame",
                self.remaining()
            )));
        }
        self.pos += n;
        Ok(&self.data[self.pos - n..self.pos])
    }

    pub(crate) fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()))
    }

    pub(crate) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    pub(crate) fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }

    pub(crate) fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }

    pub(crate) fn i64(&mut self) -> Result<i64> {
        Ok(self.u64()? as i64)
    }

    /// A string: a 32-bit length and that many bytes of UTF-8.
    pub(crate) fn string(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        let at = self.pos;
        let bytes = self.bytes(n)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| {
            Le {
                pos: at,
                ..self.clone()
            }
            .error(format!("a string of {n} bytes is not UTF-8"))
        })
    }

    /// Raw length-prefixed bytes: a 32-bit length and that many bytes (not required to be UTF-8).
    pub(crate) fn bytes_prefixed(&mut self) -> Result<Vec<u8>> {
        let n = self.u32()? as usize;
        Ok(self.bytes(n)?.to_vec())
    }

    /// A frame at the reader: its body as a reader of its own and, for a list frame, its number of items (1 for a
    /// record frame). The reader moves past the whole frame, whatever of it the caller reads, so that a frame a later
    /// format version extends is still read.
    pub(crate) fn frame(&mut self) -> Result<(Le<'a>, u32)> {
        let start = self.pos;
        let size = self.i64()?;
        let (size, items, head) = if size >= 0 {
            (size as u64, 1, 8)
        } else {
            (size.unsigned_abs(), self.u32()?, 12)
        };
        if size < head || size > (self.end - start) as u64 {
            self.pos = start;
            return Err(self.error(format!(
                "a frame of {size} bytes does not fit the {} bytes left",
                self.end - start
            )));
        }
        let end = start + size as usize;
        let body = Le {
            data: self.data,
            pos: start + head as usize,
            end,
            what: self.what,
            at: self.at,
        };
        self.pos = end;
        Ok((body, items))
    }

    /// A list frame (an error for a record frame).
    pub(crate) fn list(&mut self) -> Result<(Le<'a>, u32)> {
        let start = self.pos;
        let first = self.i64()?;
        self.pos = start;
        if first >= 0 {
            return Err(self.error("a record frame where a list frame belongs"));
        }
        self.frame()
    }

    /// A record frame (an error for a list frame).
    pub(crate) fn record(&mut self) -> Result<Le<'a>> {
        let start = self.pos;
        let first = self.i64()?;
        self.pos = start;
        if first < 0 {
            return Err(self.error("a list frame where a record frame belongs"));
        }
        Ok(self.frame()?.0)
    }

    /// Feature flags: 64-bit words, each but the last with its top bit set. Every bit set is a feature this reader
    /// does not know (format 1.0 defines none; 1.1 defines bit 0, nested deferred columns), and refused.
    pub(crate) fn feature_flags(&mut self) -> Result<()> {
        let mut word = 0u64;
        loop {
            let flags = self.u64()?;
            if let Some(bit) = (0..63).find(|bit| flags & (1 << bit) != 0) {
                return Err(Error::Unsupported(format!(
                    "{}: RNTuple feature flag {} is set (format 1.0 defines none)",
                    self.what,
                    word * 64 + bit
                )));
            }
            if flags >> 63 == 0 {
                return Ok(());
            }
            word += 1;
        }
    }

    /// A locator: a standard one (a 32-bit size, then the 64-bit offset) or a large one (a 64-bit size and offset).
    /// Locators of other kinds (DAOS object stores, kinds this format version does not define) are refused.
    pub(crate) fn locator(&mut self) -> Result<Locator> {
        let start = self.pos;
        let head = self.i32()?;
        if head >= 0 {
            return Ok(Locator {
                size: head as u64,
                offset: self.u64()?,
            });
        }
        let head = head.unsigned_abs();
        let (kind, size) = (head >> 24, (head & 0xFFFF) as usize);
        let payload = size.checked_sub(4).ok_or_else(|| {
            Le {
                pos: start,
                ..self.clone()
            }
            .error(format!("a locator of {size} bytes"))
        })?;
        match kind {
            0x01 if payload == 16 => {
                let size = self.u64()?;
                Ok(Locator {
                    size,
                    offset: self.u64()?,
                })
            }
            0x01 => Err(Le {
                pos: start,
                ..self.clone()
            }
            .error(format!(
                "a large locator with a payload of {payload} bytes, not 16"
            ))),
            0x02 => Err(Error::Unsupported(format!(
                "{}: a DAOS locator (RNTuple in an object store, not a file)",
                self.what
            ))),
            other => Err(Error::Unsupported(format!(
                "{}: locator type {other:#x}",
                self.what
            ))),
        }
    }

    /// An envelope link: the uncompressed length of the envelope, then its locator.
    pub(crate) fn link(&mut self) -> Result<(u64, Locator)> {
        let length = self.u64()?;
        Ok((length, self.locator()?))
    }
}

/// A byte range of the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Locator {
    pub offset: u64,
    /// Bytes on disk (compressed).
    pub size: u64,
}

/// Envelope types.
pub(crate) const HEADER: u16 = 1;
pub(crate) const FOOTER: u16 = 2;
pub(crate) const PAGE_LIST: u16 = 3;

/// The payload of an uncompressed envelope of `kind`: its first 64-bit word holds the type (16 bits) and length (48
/// bits, the XxHash-3 included), and its last 8 bytes the XxHash-3 of all before them, which must match. Returns the
/// payload and the checksum (the footer and page lists repeat the header's).
pub(crate) fn envelope<'a>(
    data: &'a [u8],
    kind: u16,
    what: &'static str,
    at: u64,
) -> Result<(Le<'a>, u64)> {
    let mut le = Le::new(data, what, at);
    let word = le.u64()?;
    let (found, size) = ((word & 0xFFFF) as u16, word >> 16);
    if found != kind {
        return Err(Le { pos: 0, ..le }.error(format!("envelope type {found}, expected {kind}")));
    }
    if size < 16 || size > data.len() as u64 {
        return Err(Le { pos: 0, ..le }.error(format!(
            "envelope length {size} does not fit its {} bytes",
            data.len()
        )));
    }
    let size = size as usize;
    let stored = u64::from_le_bytes(data[size - 8..size].try_into().unwrap());
    let computed = xxh3(&data[..size - 8]);
    if stored != computed {
        return Err(Error::format(at, format!("{what} (at byte {at} of the file): checksum {stored:016x} does not match its contents ({computed:016x})")));
    }
    Ok((
        Le {
            end: size - 8,
            ..le
        },
        stored,
    ))
}

/// One field record of a schema description.
#[derive(Debug, Clone)]
pub(crate) struct FieldRecord {
    pub field_version: u32,
    pub type_version: u32,
    pub parent: u32,
    pub structure: u16,
    pub name: String,
    pub type_name: String,
    pub type_alias: String,
    pub description: String,
    pub repetitions: u64,
    pub source: Option<u32>,
    pub checksum: Option<u32>,
}

/// One column record of a schema description.
#[derive(Debug, Clone)]
pub(crate) struct ColumnRecord {
    pub kind: u16,
    pub bits: u16,
    pub field: u32,
    pub representation: u16,
    /// The first element index of a deferred column; negative when it is also suppressed until then.
    pub first_element: i64,
    pub range: Option<(f64, f64)>,
}

/// One extra type information record of a schema description.
#[derive(Debug, Clone)]
pub(crate) struct ExtraTypeInfo {
    /// Content identifier (`0` = `kStreamerInfoList`, serialized `TList` of `TStreamerInfo`).
    pub content_id: u32,
    #[allow(dead_code)]
    pub type_version: u32,
    #[allow(dead_code)]
    pub type_name: String,
    pub content: Vec<u8>,
}

/// Content ID of a ROOT `TStreamerInfo` list inside an `extra_type_info` record.
pub(crate) const EXTRA_STREAMER_INFO_LIST: u32 = 0;

/// Parse a `kStreamerInfoList` extra-type-info payload into [`StreamerInfo`] records.
///
/// ROOT serializes the list with `TBufferFile::WriteObjectAny(list, TList::Class())` (a byte-counted object
/// pointer header around the `TList`), whose internal class back-references count from byte 0 of `content`.
/// Bare `TList` payloads are also accepted.
pub(crate) fn parse_extra_streamer_infos(content: &[u8], at: u64) -> Result<Vec<StreamerInfo>> {
    if content.is_empty() || content == [0, 0, 0, 0] {
        return Ok(Vec::new());
    }
    let map_err = |e: Error| match e {
        Error::Format { message, .. } => Error::format(
            at,
            format!("RNTuple extra type info streamer list: {message}"),
        ),
        other => other,
    };
    let wrapped = content.len() >= 8
        && u32::from_be_bytes(content[..4].try_into().unwrap()) & BYTE_COUNT_MASK != 0
        && u32::from_be_bytes(content[4..8].try_into().unwrap()) == NEW_CLASS_TAG;
    if wrapped {
        let mut c = Cursor::new(content, 0);
        match pointer(&mut c).map_err(map_err)? {
            Pointer::Null => Ok(Vec::new()),
            Pointer::Reference => Err(Error::format(
                at,
                "RNTuple extra type info streamer list is a back-reference",
            )),
            Pointer::Object { class, end } => {
                if class != "TList" {
                    return Err(Error::format(
                        at,
                        format!(
                            "RNTuple extra type info streamer list holds a {class}, expected TList"
                        ),
                    ));
                }
                let start = c.pos();
                parse_streamer_infos(&content[start..end], start as u64).map_err(map_err)
            }
        }
    } else {
        parse_streamer_infos(content, 0).map_err(map_err)
    }
}

/// The four lists of a schema description (in the header, or the footer's schema extension).
#[derive(Debug, Clone, Default)]
pub(crate) struct Schema {
    pub fields: Vec<FieldRecord>,
    pub columns: Vec<ColumnRecord>,
    /// (physical column ID, field ID) of each alias column.
    pub aliases: Vec<(u32, u32)>,
    pub extra_type_info: Vec<ExtraTypeInfo>,
}

const REPETITIVE: u16 = 0x01;
const PROJECTED: u16 = 0x02;
const TYPE_CHECKSUM: u16 = 0x04;
const DEFERRED: u16 = 0x01;
const RANGE: u16 = 0x02;

/// A schema description: list frames of field, column, alias column and extra type information records.
pub(crate) fn schema(le: &mut Le) -> Result<Schema> {
    let mut schema = Schema::default();
    let (mut list, n) = le.list()?;
    for _ in 0..n {
        let mut r = list.record()?;
        let (field_version, type_version, parent, structure, flags) =
            (r.u32()?, r.u32()?, r.u32()?, r.u16()?, r.u16()?);
        let (name, type_name, type_alias, description) =
            (r.string()?, r.string()?, r.string()?, r.string()?);
        if flags & !(REPETITIVE | PROJECTED | TYPE_CHECKSUM) != 0 {
            return Err(Error::Unsupported(format!("RNTuple field {name} ({type_name}): field flags {flags:#x}, which format 1.0 does not define")));
        }
        let repetitions = if flags & REPETITIVE != 0 { r.u64()? } else { 0 };
        let source = if flags & PROJECTED != 0 {
            Some(r.u32()?)
        } else {
            None
        };
        let checksum = if flags & TYPE_CHECKSUM != 0 {
            Some(r.u32()?)
        } else {
            None
        };
        schema.fields.push(FieldRecord {
            field_version,
            type_version,
            parent,
            structure,
            name,
            type_name,
            type_alias,
            description,
            repetitions,
            source,
            checksum,
        });
    }
    let (mut list, n) = le.list()?;
    for _ in 0..n {
        let mut r = list.record()?;
        let (kind, bits, field, flags, representation) =
            (r.u16()?, r.u16()?, r.u32()?, r.u16()?, r.u16()?);
        if flags & !(DEFERRED | RANGE) != 0 {
            return Err(Error::Unsupported(format!("RNTuple column of field {field}: column flags {flags:#x}, which format 1.0 does not define")));
        }
        let first_element = if flags & DEFERRED != 0 { r.i64()? } else { 0 };
        let range = if flags & RANGE != 0 {
            Some((f64::from_bits(r.u64()?), f64::from_bits(r.u64()?)))
        } else {
            None
        };
        schema.columns.push(ColumnRecord {
            kind,
            bits,
            field,
            representation,
            first_element,
            range,
        });
    }
    let (mut list, n) = le.list()?;
    for _ in 0..n {
        let mut r = list.record()?;
        schema.aliases.push((r.u32()?, r.u32()?));
    }
    let (mut list, n) = le.list()?;
    for _ in 0..n {
        let mut r = list.record()?;
        let content_id = r.u32()?;
        let type_version = r.u32()?;
        let type_name = r.string()?;
        let content = r.bytes_prefixed()?;
        schema.extra_type_info.push(ExtraTypeInfo {
            content_id,
            type_version,
            type_name,
            content,
        });
    }
    Ok(schema)
}

/// The header envelope: feature flags, the ntuple's name, description and writer, then its schema.
#[derive(Debug, Clone)]
pub(crate) struct Header {
    pub name: String,
    pub description: String,
    pub writer: String,
    pub schema: Schema,
    pub checksum: u64,
}

pub(crate) fn parse_header(data: &[u8], at: u64) -> Result<Header> {
    let (mut le, checksum) = envelope(data, HEADER, "RNTuple header envelope", at)?;
    le.feature_flags()?;
    let (name, description, writer) = (le.string()?, le.string()?, le.string()?);
    let schema = schema(&mut le)?;
    Ok(Header {
        name,
        description,
        writer,
        schema,
        checksum,
    })
}

/// One cluster group of the footer: its entries and the link to its page list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GroupRecord {
    pub min_entry: u64,
    pub entry_span: u64,
    pub clusters: u32,
    pub page_list_length: u64,
    pub page_list: Locator,
}

/// The footer envelope: feature flags, the header's checksum, the schema extension (fields and columns added while
/// writing) and the cluster groups. Linked attribute sets (format 1.0.1) that may follow are not read.
#[derive(Debug, Clone)]
pub(crate) struct Footer {
    pub extension: Schema,
    pub groups: Vec<GroupRecord>,
}

pub(crate) fn parse_footer(data: &[u8], at: u64, header_checksum: u64) -> Result<Footer> {
    let (mut le, _) = envelope(data, FOOTER, "RNTuple footer envelope", at)?;
    le.feature_flags()?;
    let checksum = le.u64()?;
    if checksum != header_checksum {
        return Err(le.error(format!("the footer names header checksum {checksum:016x}, the header's is {header_checksum:016x}")));
    }
    let mut extension = le.record()?;
    let extension = if extension.remaining() > 0 {
        schema(&mut extension)?
    } else {
        Schema::default()
    };
    let (mut list, n) = le.list()?;
    let mut groups = Vec::new();
    for _ in 0..n {
        let mut r = list.record()?;
        let (min_entry, entry_span, clusters) = (r.u64()?, r.u64()?, r.u32()?);
        let (page_list_length, page_list) = r.link()?;
        groups.push(GroupRecord {
            min_entry,
            entry_span,
            clusters,
            page_list_length,
            page_list,
        });
    }
    Ok(Footer { extension, groups })
}

/// One page of a column in a cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Page {
    pub elements: u32,
    /// Whether the XxHash-3 of the page's bytes on disk follows them (not counted in the locator's size).
    pub checksum: bool,
    pub locator: Locator,
}

/// The pages of one column in one cluster, as the page list holds them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ColumnPages {
    /// Index of the column's first element in this cluster, counted over the whole ntuple; `None` for a column
    /// suppressed in this cluster (another representation of its field holds the data).
    pub first_element: Option<u64>,
    pub compression: u32,
    pub pages: Vec<Page>,
}

/// One cluster of a page list: its entries and the pages of each column (in column ID order; columns added after the
/// cluster was written are missing).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ClusterRecord {
    pub first_entry: u64,
    pub entries: u64,
    pub columns: Vec<ColumnPages>,
}

/// A page list envelope: the header's checksum, the cluster summaries, then for each cluster, for each column, its
/// pages, first element index and compression settings. A sharded cluster (summary flag 0x01, reserved for a later
/// format) is refused.
pub(crate) fn parse_page_list(
    data: &[u8],
    at: u64,
    header_checksum: u64,
) -> Result<Vec<ClusterRecord>> {
    let (mut le, _) = envelope(data, PAGE_LIST, "RNTuple page list envelope", at)?;
    let checksum = le.u64()?;
    if checksum != header_checksum {
        return Err(le.error(format!("the page list names header checksum {checksum:016x}, the header's is {header_checksum:016x}")));
    }
    let (mut list, n) = le.list()?;
    let mut clusters = Vec::new();
    for _ in 0..n {
        let mut r = list.record()?;
        let first_entry = r.u64()?;
        let word = r.u64()?;
        if word >> 56 & 0x01 != 0 {
            return Err(Error::Unsupported(
                "RNTuple page list: a sharded cluster (cluster summary flag 0x01)".into(),
            ));
        }
        clusters.push(ClusterRecord {
            first_entry,
            entries: word & ((1 << 56) - 1),
            columns: Vec::new(),
        });
    }
    let (mut top, n) = le.list()?;
    if n as usize != clusters.len() {
        return Err(top.error(format!(
            "page locations for {n} clusters, {} cluster summaries",
            clusters.len()
        )));
    }
    for cluster in &mut clusters {
        let (mut outer, columns) = top.list()?;
        for _ in 0..columns {
            let (mut inner, pages) = outer.list()?;
            let mut column = ColumnPages {
                first_element: None,
                compression: 0,
                pages: Vec::new(),
            };
            for _ in 0..pages {
                let elements = inner.i32()?;
                let locator = inner.locator()?;
                column.pages.push(Page {
                    elements: elements.unsigned_abs(),
                    checksum: elements < 0,
                    locator,
                });
            }
            let first = inner.i64()?;
            if first >= 0 {
                column.first_element = Some(first as u64);
                column.compression = inner.u32()?;
            } else if !column.pages.is_empty() {
                return Err(inner.error(format!(
                    "a suppressed column with {} pages",
                    column.pages.len()
                )));
            }
            cluster.columns.push(column);
        }
    }
    Ok(clusters)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Envelopes built by hand, as ROOT's `RNTupleSerializer` writes them.
    #[derive(Default)]
    pub(crate) struct Writer(pub Vec<u8>);

    impl Writer {
        pub(crate) fn u16(&mut self, v: u16) -> &mut Self {
            self.0.extend(v.to_le_bytes());
            self
        }
        pub(crate) fn u32(&mut self, v: u32) -> &mut Self {
            self.0.extend(v.to_le_bytes());
            self
        }
        pub(crate) fn u64(&mut self, v: u64) -> &mut Self {
            self.0.extend(v.to_le_bytes());
            self
        }
        pub(crate) fn string(&mut self, s: &str) -> &mut Self {
            self.u32(s.len() as u32);
            self.0.extend(s.as_bytes());
            self
        }
        pub(crate) fn bytes(&mut self, b: &[u8]) -> &mut Self {
            self.0.extend(b);
            self
        }
        /// A record frame around what `body` writes.
        pub(crate) fn record(&mut self, body: impl FnOnce(&mut Writer)) -> &mut Self {
            let mut inner = Writer::default();
            body(&mut inner);
            self.u64(8 + inner.0.len() as u64).bytes(&inner.0)
        }
        /// A list frame of `n` items around what `body` writes.
        pub(crate) fn list(&mut self, n: u32, body: impl FnOnce(&mut Writer)) -> &mut Self {
            let mut inner = Writer::default();
            body(&mut inner);
            self.u64((-(12 + inner.0.len() as i64)) as u64)
                .u32(n)
                .bytes(&inner.0)
        }
        /// The bytes as an envelope of `kind`, with its length and checksum.
        pub(crate) fn envelope(&self, kind: u16) -> Vec<u8> {
            let mut out = ((self.0.len() as u64 + 16) << 16 | kind as u64)
                .to_le_bytes()
                .to_vec();
            out.extend(&self.0);
            out.extend(xxh3(&out).to_le_bytes());
            out
        }
    }

    #[test]
    fn frames_are_read_by_their_size_and_bounded_by_their_parent() {
        let mut w = Writer::default();
        // A record frame with a trailing member a later version added, then a list frame of two strings.
        w.record(|w| {
            w.u32(7).u32(99);
        })
        .list(2, |w| {
            w.string("ab").string("");
        });
        let mut le = Le::new(&w.0, "test", 0);
        let mut record = le.record().unwrap();
        assert_eq!(record.u32().unwrap(), 7);
        let (mut list, n) = le.list().unwrap();
        assert_eq!(
            (n, list.string().unwrap(), list.string().unwrap()),
            (2, "ab".into(), "".into())
        );
        assert!(list.u32().is_err(), "a frame ends where its size says");
        assert_eq!(le.remaining(), 0);
        // A frame claiming more than its parent holds, and a size smaller than its own preamble.
        for size in [1000i64, 4, -10] {
            let mut bytes = size.to_le_bytes().to_vec();
            bytes.extend([0; 8]);
            assert!(
                matches!(
                    Le::new(&bytes, "test", 0).frame(),
                    Err(Error::Format { .. })
                ),
                "{size}"
            );
        }
        assert!(Le::new(&i64::MIN.to_le_bytes(), "test", 0).frame().is_err());
    }

    #[test]
    fn locators_standard_and_large_others_refused() {
        let mut w = Writer::default();
        w.u32(300).u64(1234);
        w.u32((-((4i32 + 16) | (0x01 << 24))) as u32)
            .u64(5_000_000_000)
            .u64(77);
        assert_eq!(
            Le::new(&w.0, "t", 0).locator().unwrap(),
            Locator {
                size: 300,
                offset: 1234
            }
        );
        let mut le = Le::new(&w.0, "t", 0);
        le.locator().unwrap();
        assert_eq!(
            le.locator().unwrap(),
            Locator {
                size: 5_000_000_000,
                offset: 77
            }
        );
        let refused = |head: i32, payload: usize| {
            let mut bytes = head.to_le_bytes().to_vec();
            bytes.extend(vec![0; payload]);
            Le::new(&bytes, "t", 0).locator()
        };
        assert!(
            matches!(refused(-((4 + 12) | (0x02 << 24)), 12), Err(Error::Unsupported(m)) if m.contains("DAOS"))
        );
        assert!(
            matches!(refused(-((4 + 12) | (0x7e << 24)), 12), Err(Error::Unsupported(m)) if m.contains("0x7e"))
        );
        assert!(matches!(
            refused(-((4 + 8) | (0x01 << 24)), 8),
            Err(Error::Format { .. })
        ));
        assert!(matches!(refused(-2, 0), Err(Error::Format { .. })));
        assert!(matches!(refused(i32::MIN, 0), Err(Error::Format { .. })));
    }

    #[test]
    fn envelopes_and_feature_flags_are_checked() {
        let mut w = Writer::default();
        w.u64(0).string("nt");
        let good = w.envelope(HEADER);
        let (mut le, checksum) = envelope(&good, HEADER, "test", 0).unwrap();
        assert_eq!(
            checksum,
            u64::from_le_bytes(good[good.len() - 8..].try_into().unwrap())
        );
        le.feature_flags().unwrap();
        assert_eq!(le.string().unwrap(), "nt");
        assert!(envelope(&good, FOOTER, "test", 0).is_err());
        let mut corrupt = good.clone();
        corrupt[10] ^= 1;
        assert!(
            matches!(envelope(&corrupt, HEADER, "test", 0), Err(Error::Format { message, .. }) if message.contains("checksum"))
        );
        assert!(envelope(&good[..good.len() - 1], HEADER, "test", 0).is_err());
        // Bit 0 (nested deferred columns, format 1.1) and a bit of the second word are refused; a continued word of
        // zero bits is not.
        for flags in [vec![1u64], vec![1 << 63, 4], vec![1 << 62]] {
            let bytes: Vec<u8> = flags.iter().flat_map(|f| f.to_le_bytes()).collect();
            assert!(
                matches!(
                    Le::new(&bytes, "t", 0).feature_flags(),
                    Err(Error::Unsupported(_))
                ),
                "{flags:?}"
            );
        }
        let bytes: Vec<u8> = [1u64 << 63, 0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        Le::new(&bytes, "t", 0).feature_flags().unwrap();
    }

    /// An anchor's object bytes as ROOT 6.38 writes them.
    pub(crate) fn anchor_bytes(version: [u16; 4], links: [u64; 7]) -> Vec<u8> {
        let mut out = (BYTE_COUNT_MASK | (2 + 8 + 56)).to_be_bytes().to_vec();
        out.extend(2u16.to_be_bytes());
        version.iter().for_each(|v| out.extend(v.to_be_bytes()));
        links.iter().for_each(|v| out.extend(v.to_be_bytes()));
        out.extend(xxh3(&out[6..]).to_be_bytes());
        out
    }

    #[test]
    fn anchors_of_epoch_1_are_read_and_others_refused() {
        let links = [100, 50, 80, 400, 60, 90, 1 << 30];
        let anchor = parse_anchor(&anchor_bytes([1, 0, 1, 0], links), 0).unwrap();
        assert_eq!(
            anchor,
            Anchor {
                version: [1, 0, 1, 0],
                seek_header: 100,
                nbytes_header: 50,
                len_header: 80,
                seek_footer: 400,
                nbytes_footer: 60,
                len_footer: 90,
                max_key_size: 1 << 30
            }
        );
        for epoch in [0, 2] {
            assert!(
                matches!(parse_anchor(&anchor_bytes([epoch, 2, 0, 0], links), 0), Err(Error::Unsupported(m)) if m.contains("epoch"))
            );
        }
        let mut corrupt = anchor_bytes([1, 0, 0, 0], links);
        corrupt[20] ^= 1;
        assert!(
            matches!(parse_anchor(&corrupt, 0), Err(Error::Format { message, .. }) if message.contains("checksum"))
        );
        assert!(parse_anchor(&anchor_bytes([1, 0, 0, 0], links)[..70], 0).is_err());
    }
}
