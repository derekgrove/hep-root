//! Big-endian reader over one decompressed ROOT buffer.
//!
//! `origin` reproduces ROOT's buffer coordinates: objects written through a
//! `TKey` count positions from the start of the key header, and class/object
//! back-references inside `TObjArray`s are expressed in those coordinates.

use crate::error::{Error, Result};

pub const BYTE_COUNT_MASK: u32 = 0x4000_0000;
pub const NEW_CLASS_TAG: u32 = 0xFFFF_FFFF;
pub const CLASS_MASK: u32 = 0x8000_0000;
pub const MAP_OFFSET: u64 = 2;
pub const STREAMED_MEMBER_WISE: u16 = 0x4000;

#[derive(Clone)]
pub struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    origin: u64,
}

/// A class version header. `end` is the absolute position just past the
/// object when a byte count was present, which lets callers skip members
/// they do not interpret.
#[derive(Debug, Clone, Copy)]
pub struct Version {
    pub version: u16,
    pub end: Option<usize>,
}

impl<'a> Cursor<'a> {
    pub fn new(data: &'a [u8], origin: u64) -> Self {
        Cursor {
            data,
            pos: 0,
            origin,
        }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    pub fn at_end(&self) -> bool {
        self.pos >= self.data.len()
    }

    /// Position in ROOT buffer coordinates.
    pub fn displacement(&self) -> u64 {
        self.origin.saturating_add(self.pos as u64)
    }

    pub fn seek(&mut self, pos: usize) -> Result<()> {
        if pos > self.data.len() {
            return Err(self.error(format!(
                "seek to {pos} past end of {} bytes",
                self.data.len()
            )));
        }
        self.pos = pos;
        Ok(())
    }

    pub fn skip(&mut self, n: usize) -> Result<()> {
        let pos = self.pos.checked_add(n).ok_or_else(|| {
            self.error(format!("skip of {n} bytes overflows position {}", self.pos))
        })?;
        self.seek(pos)
    }

    pub fn error(&self, message: impl std::fmt::Display) -> Error {
        Error::format(self.displacement(), message)
    }

    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.remaining() < n {
            return Err(self.error(format!("need {n} bytes, {} remain", self.remaining())));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }

    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_be_bytes(self.bytes(2)?.try_into().unwrap()))
    }

    pub fn i16(&mut self) -> Result<i16> {
        Ok(self.u16()? as i16)
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    pub fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }

    pub fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_be_bytes(self.bytes(8)?.try_into().unwrap()))
    }

    pub fn i64(&mut self) -> Result<i64> {
        Ok(self.u64()? as i64)
    }

    pub fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    pub fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    pub fn peek_u32(&self) -> Result<u32> {
        self.clone().u32()
    }

    /// `TString`: one length byte, or 255 followed by a 32-bit length.
    pub fn string(&mut self) -> Result<String> {
        let mut n = self.u8()? as usize;
        if n == 255 {
            n = self.u32()? as usize;
        }
        Ok(String::from_utf8_lossy(self.bytes(n)?).into_owned())
    }

    /// NUL-terminated class name written by `TClass::Store`.
    pub fn cstring(&mut self) -> Result<String> {
        let rest = &self.data[self.pos..];
        let n = rest
            .iter()
            .position(|b| *b == 0)
            .ok_or_else(|| self.error("unterminated class name"))?;
        let name = String::from_utf8_lossy(&rest[..n]).into_owned();
        self.pos += n + 1;
        Ok(name)
    }

    /// `TBuffer::ReadVersion`: an optional byte count (bit 30 set) then the
    /// 16-bit class version.
    pub fn version(&mut self) -> Result<Version> {
        let first = self.peek_u32()?;
        if first & BYTE_COUNT_MASK != 0 && first != NEW_CLASS_TAG {
            self.skip(4)?;
            let count = (first & !BYTE_COUNT_MASK) as usize;
            let end = self
                .pos
                .checked_add(count)
                .filter(|&end| end <= self.data.len())
                .ok_or_else(|| self.error(format!("byte count {count} runs past buffer end")))?;
            let version = self.u16()?;
            Ok(Version {
                version,
                end: Some(end),
            })
        } else {
            let version = self.u16()?;
            Ok(Version { version, end: None })
        }
    }

    /// Read a version header and jump past the object.
    pub fn skip_versioned(&mut self, what: &str) -> Result<Version> {
        let header = self.version()?;
        match header.end {
            Some(end) => {
                self.seek(end)?;
                Ok(header)
            }
            None => Err(self.error(format!("{what} has no byte count; cannot skip"))),
        }
    }

    /// `TObject::Streamer` as embedded in derived classes: version, unique
    /// ID, bits and the optional process ID reference.
    pub fn tobject(&mut self) -> Result<()> {
        let _version = self.u16()?;
        let _unique_id = self.u32()?;
        let bits = self.u32()?;
        const IS_REFERENCED: u32 = 1 << 4;
        if bits & IS_REFERENCED != 0 {
            let _pidf = self.u16()?;
        }
        Ok(())
    }

    /// `TNamed`: returns (name, title).
    pub fn tnamed(&mut self) -> Result<(String, String)> {
        let header = self.version()?;
        self.tobject()?;
        let name = self.string()?;
        let title = self.string()?;
        if let Some(end) = header.end {
            self.seek(end)?;
        }
        Ok((name, title))
    }

    pub fn i32_array(&mut self, n: usize) -> Result<Vec<i32>> {
        if n.checked_mul(4).is_none_or(|need| need > self.remaining()) {
            return Err(self.error(format!(
                "need {n} i32 values, {} bytes remain",
                self.remaining()
            )));
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.i32()?);
        }
        Ok(out)
    }

    pub fn i64_array(&mut self, n: usize) -> Result<Vec<i64>> {
        if n.checked_mul(8).is_none_or(|need| need > self.remaining()) {
            return Err(self.error(format!(
                "need {n} i64 values, {} bytes remain",
                self.remaining()
            )));
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.i64()?);
        }
        Ok(out)
    }
}
