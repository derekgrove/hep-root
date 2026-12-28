//! Per-entry raw `StreamerInfo` representation supporting lossless rebasing to any `TKey` header
//! length (class tags are offset relative to key start) and deduplicated merging in `UPDATE` mode.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use super::buf::{Buf, Classes, BYTE_COUNT, CLASS_MASK, NEW_CLASS};
use super::{WriteError, STREAMER_INFO};
use crate::cursor::{Cursor, Version};
use crate::error::Result;

/// ROOT 6.38.04 `StreamerInfo` covering all baseline v0.4.1 classes plus `TProfile3D`, `TEfficiency`,
/// `TParameter<*>`, `TObjString`, `TBranchElement`, `TLeafElement`, and `ROOT::RNTuple`.
pub(crate) const STREAMER_INFO_EXT: &[u8] = include_bytes!("streamer_info_ext.bin");
/// Key header length (`fKeylen`) used as the origin for class tags in the built-in `StreamerInfo` blobs.
const BUILT_IN_ORIGIN: usize = 64;

/// Parsed `TList` / `TObjArray` header: class version plus raw `TObject` and `fName` bytes.
#[derive(Debug, Clone)]
struct CollectionHead {
    version: u16,
    object_and_name: Vec<u8>,
}

/// Elements of one `TStreamerInfo`: `(class_name, raw_body)` or `None` for null pointers.
#[derive(Debug, Clone)]
struct Elements {
    head: CollectionHead,
    lower_bound: i32,
    items: Vec<Option<(String, Vec<u8>)>>,
}

#[derive(Debug, Clone)]
struct RawStreamerInfo {
    class_name: String,
    class_version: i32,
    version: u16,
    /// The `TNamed`, checksum and class version.
    header: Vec<u8>,
    elements: Option<Elements>,
    option: Vec<u8>,
}

/// The `listOfRules`: the bytes and list option of each `TObjString`.
#[derive(Debug, Clone)]
struct Rules {
    head: CollectionHead,
    rules: Vec<(Vec<u8>, Vec<u8>)>,
    option: Vec<u8>,
}

/// A parsed `StreamerInfo` `TList` preserving exact entry bodies while allowing lossless re-basing to any
/// `key_len` (64 bytes for v4 keys, 72 bytes for v1004 keys) and deduplicated merging in `UPDATE` mode.
#[derive(Debug, Clone)]
pub(crate) struct RawStreamerList {
    head: CollectionHead,
    infos: Vec<RawStreamerInfo>,
    rules: Option<Rules>,
}

fn normalize_long64(name: &str) -> String {
    name.replace("unsigned long long", "ULong64_t")
        .replace("long long", "Long64_t")
}

/// Bounded parser for `StreamerInfo` `TList` payloads, validating all counts and spans against remaining bytes.
struct Reader<'a> {
    c: Cursor<'a>,
    data: &'a [u8],
    /// Class names indexed by the back-reference tag used by subsequent objects.
    classes: HashMap<u32, String>,
}

impl<'a> Reader<'a> {
    /// Return the raw byte slice from `start` to the current cursor position.
    fn since(&self, start: usize) -> Vec<u8> {
        self.data[start..self.c.pos()].to_vec()
    }

    /// Parse an object pointer header, returning `(class_name, end_offset)` or `None` for a null pointer.
    fn pointer(&mut self) -> Result<Option<(String, usize)>> {
        let first = self.c.u32()?;
        if first == 0 {
            return Ok(None);
        }
        if first & BYTE_COUNT == 0 || first == NEW_CLASS {
            return Err(self.c.error("object without a byte count"));
        }
        let end = self.c.pos() + (first & !BYTE_COUNT) as usize;
        if end > self.data.len() {
            return Err(self.c.error("byte count runs past the buffer"));
        }
        let tag_at = self.c.displacement() as u32;
        let class = match self.c.u32()? {
            0 => return Ok(None),
            NEW_CLASS => {
                let name = self.c.cstring()?;
                self.classes.insert(tag_at.wrapping_add(2), name.clone());
                name
            }
            tag if tag & CLASS_MASK == 0 => {
                return Err(self.c.error("unsupported object back-reference"))
            }
            tag => match self.classes.get(&(tag & !CLASS_MASK)) {
                Some(name) => name.clone(),
                None => return Err(self.c.error(format!("unknown class tag {tag:#x}"))),
            },
        };
        if self.c.pos() > end {
            return Err(self.c.error("class name runs past the byte count"));
        }
        Ok(Some((class, end)))
    }

    /// Advance the cursor to `end` and return the consumed slice.
    fn body(&mut self, end: usize) -> Result<Vec<u8>> {
        let start = self.c.pos();
        self.c.seek(end)?;
        Ok(self.data[start..end].to_vec())
    }

    /// Advance the cursor to block boundary `end`, rejecting any read that overran it.
    fn finish(&mut self, end: Option<usize>) -> Result<()> {
        match end {
            Some(end) if self.c.pos() > end => Err(self.c.error("runs past its byte count")),
            Some(end) => self.c.seek(end),
            None => Ok(()),
        }
    }

    /// Parse a `TList` or `TObjArray` header bounded by `limit`, returning `(end, header, count)` after
    /// verifying `count * item_size` fits in the remaining bytes.
    fn collection(
        &mut self,
        limit: usize,
        item_size: usize,
    ) -> Result<(Option<usize>, CollectionHead, usize)> {
        let Version { version, end } = self.c.version()?;
        let start = self.c.pos();
        self.c.tobject()?;
        self.c.string()?;
        let object_and_name = self.since(start);
        let count = self.c.i32()?;
        let left = end
            .map_or(limit, |end| end.min(limit))
            .saturating_sub(self.c.pos());
        let head = CollectionHead {
            version,
            object_and_name,
        };
        match usize::try_from(count) {
            Ok(n) if n <= left / item_size => Ok((end, head, n)),
            _ => Err(self
                .c
                .error(format!("{count} items claimed in {left} bytes"))),
        }
    }

    /// Parse the trailing per-item option string stored in `TList` version `version`.
    fn option(&mut self, list_version: u16) -> Result<Vec<u8>> {
        let len = match self.c.u8()? {
            255 if list_version == 5 => self.c.u32()? as usize,
            short => short as usize,
        };
        Ok(self.c.bytes(len)?.to_vec())
    }

    fn list(&mut self) -> Result<RawStreamerList> {
        let (list_end, head, count) = self.collection(self.data.len(), 5)?;
        if !(4..=5).contains(&head.version) {
            return Err(self
                .c
                .error(format!("unsupported TList version {}", head.version)));
        }
        let (mut infos, mut rules) = (Vec::new(), None);
        for _ in 0..count {
            let Some((class, end)) = self.pointer()? else {
                self.option(head.version)?;
                continue;
            };
            match class.as_str() {
                "TStreamerInfo" => {
                    let mut info = self.streamer_info(end)?;
                    info.option = self.option(head.version)?;
                    infos.push(info);
                }
                "TList" => {
                    let mut list = self.rules(end)?;
                    list.option = self.option(head.version)?;
                    rules = Some(list);
                }
                _ => {
                    self.c.seek(end)?;
                    self.option(head.version)?;
                }
            }
        }
        self.finish(list_end)?;
        Ok(RawStreamerList { head, infos, rules })
    }

    fn streamer_info(&mut self, end: usize) -> Result<RawStreamerInfo> {
        let version = self.c.version()?;
        let start = self.c.pos();
        let (name, _title) = self.c.tnamed()?;
        let _checksum = self.c.u32()?;
        let class_version = self.c.i32()?;
        let header = self.since(start);
        let elements = match self.pointer()? {
            None => None,
            Some((class, end)) if class == "TObjArray" => Some(self.elements(end)?),
            Some((class, _)) => {
                return Err(self.c.error(format!("elements held by a {class}")));
            }
        };
        self.finish(version.end)?;
        self.finish(Some(end))?;
        Ok(RawStreamerInfo {
            class_name: normalize_long64(&name),
            class_version,
            version: version.version,
            header,
            elements,
            option: Vec::new(),
        })
    }

    fn elements(&mut self, end: usize) -> Result<Elements> {
        let (counted_end, head, count) = self.collection(end, 4)?;
        let lower_bound = self.c.i32()?;
        let mut items = Vec::with_capacity(count);
        for _ in 0..count {
            items.push(match self.pointer()? {
                None => None,
                Some((class, end)) => Some((class, self.body(end)?)),
            });
        }
        self.finish(counted_end)?;
        self.finish(Some(end))?;
        Ok(Elements {
            head,
            lower_bound,
            items,
        })
    }

    fn rules(&mut self, end: usize) -> Result<Rules> {
        let (counted_end, head, count) = self.collection(end, 5)?;
        let mut rules = Vec::with_capacity(count);
        for _ in 0..count {
            match self.pointer()? {
                None => {
                    self.option(head.version)?;
                }
                Some((class, end)) if class == "TObjString" => {
                    rules.push((self.body(end)?, self.option(head.version)?));
                }
                Some((class, _)) => {
                    return Err(self.c.error(format!("a {class} in listOfRules")));
                }
            }
        }
        self.finish(counted_end)?;
        self.finish(Some(end))?;
        Ok(Rules {
            head,
            rules,
            option: Vec::new(),
        })
    }
}

/// Write a `TList` or `TObjArray` header and `count` items emitted by `body`.
fn put_collection(b: &mut Buf, head: &CollectionHead, count: usize, body: impl FnOnce(&mut Buf)) {
    b.versioned(head.version, |b| {
        b.bytes(&head.object_and_name).i32(count as i32);
        body(b);
    });
}

fn put_option(b: &mut Buf, option: &[u8]) {
    if option.len() < 255 {
        b.u8(option.len() as u8);
    } else {
        b.u8(255).i32(option.len() as i32);
    }
    b.bytes(option);
}

impl RawStreamerList {
    pub(crate) fn parse(data: &[u8], origin: usize) -> std::result::Result<Self, WriteError> {
        let mut reader = Reader {
            c: Cursor::new(data, origin as u64),
            data,
            classes: HashMap::new(),
        };
        reader
            .list()
            .map_err(|e| WriteError::Invalid(format!("malformed StreamerInfo: {e}")))
    }

    /// Parse the built-in `StreamerInfo` list (baseline or extended).
    pub(crate) fn built_in(extended: bool) -> Self {
        Self::parse(built_in_bytes(extended), BUILT_IN_ORIGIN).expect("the built-in list is valid")
    }

    pub(crate) fn has_class(&self, class: &str, version: i32) -> bool {
        let class = normalize_long64(class);
        self.infos
            .iter()
            .any(|info| info.class_name == class && info.class_version == version)
    }

    /// Append any `(class, version)` entries and schema rules from `other` not already present in `self`.
    pub(crate) fn merge_from(&mut self, other: &RawStreamerList) {
        let key = |info: &RawStreamerInfo| (info.class_name.clone(), info.class_version);
        let mut have: HashSet<_> = self.infos.iter().map(key).collect();
        let new_infos = other.infos.iter().filter(|info| have.insert(key(info)));
        self.infos.extend(new_infos.cloned());
        match (&mut self.rules, &other.rules) {
            (Some(own), Some(other)) => {
                let mut have: HashSet<_> = own.rules.iter().map(|rule| rule.0.clone()).collect();
                let new_rules = other
                    .rules
                    .iter()
                    .filter(|rule| have.insert(rule.0.clone()));
                own.rules.extend(new_rules.cloned());
            }
            (own @ None, Some(other)) => *own = Some(other.clone()),
            (_, None) => {}
        }
    }

    /// Encode this `StreamerInfo` `TList` with class tags computed relative to `origin` (`key_len`).
    pub(crate) fn encode(&self, origin: usize) -> Vec<u8> {
        let mut classes = Classes::new(origin);
        let mut b = Buf::default();
        let count = self.infos.len() + usize::from(self.rules.is_some());
        put_collection(&mut b, &self.head, count, |b| {
            for info in &self.infos {
                classes.object(b, "TStreamerInfo", |b, classes| {
                    b.versioned(info.version, |b| {
                        b.bytes(&info.header);
                        match &info.elements {
                            None => {
                                b.u32(0);
                            }
                            Some(elements) => put_elements(b, classes, elements),
                        }
                    });
                });
                put_option(b, &info.option);
            }
            if let Some(list) = &self.rules {
                classes.object(b, "TList", |b, classes| {
                    put_collection(b, &list.head, list.rules.len(), |b| {
                        for (body, option) in &list.rules {
                            classes.object(b, "TObjString", |b, _| {
                                b.bytes(body);
                            });
                            put_option(b, option);
                        }
                    });
                });
                put_option(b, &list.option);
            }
        });
        b.0
    }
}

fn put_elements(b: &mut Buf, classes: &mut Classes, elements: &Elements) {
    classes.object(b, "TObjArray", |b, classes| {
        put_collection(b, &elements.head, elements.items.len(), |b| {
            b.i32(elements.lower_bound);
            for item in &elements.items {
                match item {
                    None => {
                        b.u32(0);
                    }
                    Some((class, body)) => classes.object(b, class, |b, _| {
                        b.bytes(body);
                    }),
                }
            }
        });
    });
}

fn built_in_bytes(extended: bool) -> &'static [u8] {
    if extended {
        STREAMER_INFO_EXT
    } else {
        STREAMER_INFO
    }
}

/// Return the built-in `StreamerInfo` blob rebased to `key_len` (borrowing directly when `key_len == BUILT_IN_KEY_LEN`).
pub(crate) fn built_in_list(extended: bool, key_len: usize) -> Cow<'static, [u8]> {
    if key_len == BUILT_IN_ORIGIN {
        Cow::Borrowed(built_in_bytes(extended))
    } else {
        Cow::Owned(RawStreamerList::built_in(extended).encode(key_len))
    }
}

/// Return the minimal `ROOT::RNTuple`-only `StreamerInfo` blob rebased to `key_len`.
pub(crate) fn rntuple_streamer_info(key_len: usize) -> Vec<u8> {
    let mut list = RawStreamerList::built_in(true);
    list.infos.retain(|info| info.class_name == "ROOT::RNTuple");
    list.rules = None;
    list.encode(key_len)
}
