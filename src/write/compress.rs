//! Pure-Rust ROOT compression block encoding (`ZL`, `L4`, `ZS`) shared by TFile and RNTuple writers.

use std::borrow::Cow;
use std::io::Write as _;

use super::WriteError;

/// Objects of this size or smaller are never compressed by `TKey` (ROOT's rule in `TKey`).
pub const COMPRESS_ABOVE: usize = 256;
/// The largest block of ROOT's compression framing (24-bit sizes).
pub const BLOCK: usize = 0xff_ffff;

/// How objects, baskets, and RNTuple pages/envelopes are compressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Compression {
    /// Uncompressed (ROOT's compression setting 0).
    #[default]
    None,
    /// zlib at this level, 1 to 9 (ROOT's setting `100 + level`, header `ZL\x08`).
    Zlib(u32),
    /// LZ4 at this level, 1 to 9 (ROOT's setting `400 + level`, header `L4\x01` + 8-byte BE xxHash64).
    Lz4(u32),
    /// Zstandard at this level, 1 to 22 (ROOT's setting `500 + level`, header `ZS\x01`).
    ///
    /// Encoded with `ruzstd`'s pure-Rust fast encoder (zero C dependencies, zero `unsafe`).
    Zstd(u32),
}

impl Compression {
    /// Validate compression parameters and return ROOT's `fCompress` setting integer.
    pub fn setting(self) -> Result<i32, WriteError> {
        match self {
            Compression::None => Ok(0),
            Compression::Zlib(level @ 1..=9) => Ok(100 + level as i32),
            Compression::Zlib(level) => Err(WriteError::Invalid(format!("zlib level {level}; it is 1 to 9"))),
            Compression::Lz4(level @ 1..=9) => Ok(400 + level as i32),
            Compression::Lz4(level) => Err(WriteError::Invalid(format!("lz4 level {level}; it is 1 to 9"))),
            Compression::Zstd(level @ 1..=22) => Ok(500 + level as i32),
            Compression::Zstd(level) => Err(WriteError::Invalid(format!("zstd level {level}; it is 1 to 22"))),
        }
    }

    /// Whether compression is enabled.
    pub fn is_compressed(self) -> bool {
        !matches!(self, Compression::None)
    }
}

/// Compress `data` in ROOT's 9-byte block framing when `compression` is enabled, `data.len() > min_size`,
/// and the compressed output is strictly smaller than `data`; otherwise returns `data` unchanged.
pub(crate) fn pack<'a>(data: &'a [u8], compression: Compression, min_size: usize) -> Cow<'a, [u8]> {
    if !compression.is_compressed() || data.len() <= min_size {
        return data.into();
    }
    let mut packed = Vec::new();
    for block in data.chunks(BLOCK) {
        let (magic, payload) = match compression {
            Compression::None => return data.into(),
            Compression::Zlib(level) => {
                let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(level));
                z.write_all(block).expect("writing to memory");
                (b"ZL\x08", z.finish().expect("writing to memory"))
            }
            Compression::Lz4(_) => {
                let compressed = lz4_flex::block::compress(block);
                let hash = xxhash_rust::xxh64::xxh64(&compressed, 0);
                let mut payload = Vec::with_capacity(8 + compressed.len());
                payload.extend_from_slice(&hash.to_be_bytes());
                payload.extend_from_slice(&compressed);
                (b"L4\x01", payload)
            }
            Compression::Zstd(_) => {
                let compressed = ruzstd::encoding::compress_to_vec(block, ruzstd::encoding::CompressionLevel::Fastest);
                (b"ZS\x01", compressed)
            }
        };
        if payload.len() > BLOCK {
            return data.into();
        }
        packed.extend_from_slice(magic);
        packed.extend_from_slice(&(payload.len() as u32).to_le_bytes()[..3]);
        packed.extend_from_slice(&(block.len() as u32).to_le_bytes()[..3]);
        packed.extend_from_slice(&payload);
        if packed.len() >= data.len() {
            return data.into();
        }
    }
    packed.into()
}

/// Sink for writing opaque `RBlob` keys (42-byte v1004 `TKey` headers, class `"RBlob"`, name `""`, title `""`)
/// into a `TFile`, returning the file offset of the blob payload (`seek_key + 42`).
pub(crate) trait RBlobSink {
    fn write_rblob(&mut self, payload: &[u8], uncompressed_len: usize) -> Result<u64, WriteError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompress::decompress;

    #[test]
    fn all_codecs_roundtrip_through_root_decompressor() {
        let data: Vec<u8> = (0..10_000u32).map(|i| ((i / 7) % 31) as u8).collect();
        for codec in [Compression::Zlib(1), Compression::Zlib(6), Compression::Lz4(4), Compression::Zstd(1), Compression::Zstd(5)] {
            let packed = pack(&data, codec, COMPRESS_ABOVE);
            assert!(packed.len() < data.len(), "{codec:?} did not shrink compressible input");
            let unpacked = decompress(&packed, data.len()).unwrap();
            assert_eq!(unpacked, data, "{codec:?} round-trip mismatch");
        }
        assert_eq!(Compression::None.setting().unwrap(), 0);
        assert_eq!(Compression::Zlib(1).setting().unwrap(), 101);
        assert_eq!(Compression::Lz4(4).setting().unwrap(), 404);
        assert_eq!(Compression::Zstd(5).setting().unwrap(), 505);
        assert!(Compression::Zlib(0).setting().is_err());
        assert!(Compression::Zlib(10).setting().is_err());
        assert!(Compression::Lz4(0).setting().is_err());
        assert!(Compression::Lz4(10).setting().is_err());
        assert!(Compression::Zstd(0).setting().is_err());
        assert!(Compression::Zstd(23).setting().is_err());
    }
}
