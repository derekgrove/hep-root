//! A big-endian output buffer with ROOT's framing helpers: byte-counted version headers, `TObject`, `TNamed`,
//! `TString` and `TArrayD`.

pub(crate) const BYTE_COUNT: u32 = 0x4000_0000;
pub(crate) const CLASS_MASK: u32 = 0x8000_0000;
pub(crate) const NEW_CLASS: u32 = 0xFFFF_FFFF;
/// `TObject::kMustCleanup`.
pub(crate) const MUST_CLEANUP: u32 = 1 << 3;

#[derive(Default)]
pub(crate) struct Buf(pub(crate) Vec<u8>);

impl Buf {
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }
    pub(crate) fn u8(&mut self, x: u8) -> &mut Self {
        self.0.push(x);
        self
    }
    pub(crate) fn i16(&mut self, x: i16) -> &mut Self {
        self.0.extend(x.to_be_bytes());
        self
    }
    pub(crate) fn u16(&mut self, x: u16) -> &mut Self {
        self.0.extend(x.to_be_bytes());
        self
    }
    pub(crate) fn i32(&mut self, x: i32) -> &mut Self {
        self.0.extend(x.to_be_bytes());
        self
    }
    pub(crate) fn u32(&mut self, x: u32) -> &mut Self {
        self.0.extend(x.to_be_bytes());
        self
    }
    pub(crate) fn i64(&mut self, x: i64) -> &mut Self {
        self.0.extend(x.to_be_bytes());
        self
    }
    pub(crate) fn f32(&mut self, x: f32) -> &mut Self {
        self.0.extend(x.to_be_bytes());
        self
    }
    pub(crate) fn f64(&mut self, x: f64) -> &mut Self {
        self.0.extend(x.to_be_bytes());
        self
    }
    pub(crate) fn bytes(&mut self, b: &[u8]) -> &mut Self {
        self.0.extend_from_slice(b);
        self
    }
    /// A `TString`: one length byte, or 255 and a 32-bit length from 255 bytes on, then the bytes.
    pub(crate) fn string(&mut self, s: &str) -> &mut Self {
        let b = s.as_bytes();
        if b.len() < 255 {
            self.u8(b.len() as u8);
        } else {
            self.u8(255).i32(b.len() as i32);
        }
        self.bytes(b)
    }
    /// A `TArrayD` member: its count, then the doubles.
    pub(crate) fn array_d(&mut self, v: &[f64]) -> &mut Self {
        self.i32(v.len() as i32);
        for x in v {
            self.f64(*x);
        }
        self
    }
    /// Overwrite the four bytes at `at` with the byte count of what follows them, up to the end.
    pub(crate) fn close_count(&mut self, at: usize) {
        let n = (self.0.len() - at - 4) as u32;
        self.0[at..at + 4].copy_from_slice(&(n | BYTE_COUNT).to_be_bytes());
    }
    /// A block: its byte count and version, then what `body` writes.
    pub(crate) fn versioned(&mut self, version: u16, body: impl FnOnce(&mut Buf)) -> &mut Self {
        let at = self.0.len();
        self.u32(0).u16(version);
        body(self);
        self.close_count(at);
        self
    }
    /// `TObject`: version 1, `fUniqueID` 0, `fBits`.
    pub(crate) fn tobject(&mut self, bits: u32) -> &mut Self {
        self.u16(1).u32(0).u32(bits)
    }
    /// `TNamed` version 1: `TObject`, then `fName` and `fTitle`.
    pub(crate) fn tnamed(&mut self, name: &str, title: &str, bits: u32) -> &mut Self {
        self.versioned(1, |b| {
            b.tobject(bits).string(name).string(title);
        })
    }
}

/// The classes of the objects one record holds behind pointers (`TBufferFile::WriteObjectAny`): an object's byte
/// count, then its class, as `0xFFFFFFFF` and the name the first time and as `0x80000000 |` the place of that first
/// tag after, counted from the start of the key (`origin`, the key's length) plus `kMapOffset` (2).
pub(crate) struct Classes {
    origin: usize,
    seen: Vec<(&'static str, u32)>,
}

impl Classes {
    pub(crate) fn new(origin: usize) -> Self {
        Classes {
            origin,
            seen: Vec::new(),
        }
    }

    /// An object of `class` behind a pointer: its byte count, its class tag, then what `body` writes.
    pub(crate) fn object(
        &mut self,
        b: &mut Buf,
        class: &'static str,
        body: impl FnOnce(&mut Buf, &mut Classes),
    ) {
        let at = b.len();
        b.u32(0);
        match self.seen.iter().find(|c| c.0 == class) {
            Some(&(_, tag)) => {
                b.u32(CLASS_MASK | tag);
            }
            None => {
                self.seen.push((class, (self.origin + b.len() + 2) as u32));
                b.u32(NEW_CLASS).bytes(class.as_bytes()).u8(0);
            }
        }
        body(b, self);
        b.close_count(at);
    }
}

/// Dynamic-class-name counterpart to [`Classes`], used when re-encoding `StreamerInfo` `TList`s with arbitrary
/// class names and key lengths.
pub(crate) struct DynClasses {
    origin: usize,
    seen: std::collections::HashMap<String, u32>,
}

impl DynClasses {
    pub(crate) fn new(origin: usize) -> Self {
        DynClasses {
            origin,
            seen: std::collections::HashMap::new(),
        }
    }

    /// An object of dynamic `class` behind a pointer: its byte count, its class tag, then what `body` writes.
    pub(crate) fn object(
        &mut self,
        b: &mut Buf,
        class: &str,
        body: impl FnOnce(&mut Buf, &mut DynClasses),
    ) {
        let at = b.len();
        b.u32(0);
        match self.seen.get(class).copied() {
            Some(tag) => {
                b.u32(CLASS_MASK | tag);
            }
            None => {
                let tag = (self.origin + b.len() + 2) as u32;
                self.seen.insert(class.to_string(), tag);
                b.u32(NEW_CLASS).bytes(class.as_bytes()).u8(0);
            }
        }
        body(b, self);
        b.close_count(at);
    }
}

/// The bytes a `TString` takes.
pub(crate) fn string_len(s: &str) -> usize {
    s.len() + if s.len() < 255 { 1 } else { 5 }
}
