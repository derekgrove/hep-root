//! ROOT compressed payloads: a sequence of blocks, each with a 9-byte header
//! (`algorithm[2] method[1] compressed[3] uncompressed[3]`, little-endian
//! 24-bit sizes), concatenated until the object length is reached.

use std::io::Read;

use crate::error::{Error, Result};

const HEADER: usize = 9;

fn u24(bytes: &[u8]) -> usize {
    bytes[0] as usize | (bytes[1] as usize) << 8 | (bytes[2] as usize) << 16
}

fn failure(algorithm: &str, message: impl std::fmt::Display) -> Error {
    Error::Compression { algorithm: algorithm.to_string(), message: message.to_string() }
}

/// Decompress `body` (the bytes following a `TKey` header) into exactly
/// `object_len` bytes.
pub fn decompress(body: &[u8], object_len: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(object_len);
    let mut pos = 0;
    while out.len() < object_len {
        if body.len() < pos + HEADER {
            return Err(failure("?", format!("block header truncated at {pos} ({} of {object_len} bytes produced)", out.len())));
        }
        let header = &body[pos..pos + HEADER];
        let algorithm = &header[0..2];
        let compressed = u24(&header[3..6]);
        let uncompressed = u24(&header[6..9]);
        let start = pos + HEADER;
        let end = start + compressed;
        if end > body.len() {
            return Err(failure(&String::from_utf8_lossy(algorithm), format!("block claims {compressed} bytes, {} available", body.len() - start)));
        }
        let block = &body[start..end];
        let produced = match algorithm {
            b"ZL" => zlib(block, uncompressed)?,
            b"L4" => lz4(block, uncompressed)?,
            b"ZS" => zstd(block, uncompressed)?,
            b"XZ" => xz(block, uncompressed)?,
            b"CS" => return Err(Error::Unsupported("legacy 'CS' (old zlib) compression".into())),
            other => return Err(Error::Unsupported(format!("compression algorithm {:?}", String::from_utf8_lossy(other)))),
        };
        if produced.len() != uncompressed {
            return Err(failure(&String::from_utf8_lossy(algorithm), format!("block produced {} bytes, header says {uncompressed}", produced.len())));
        }
        out.extend_from_slice(&produced);
        pos = end;
    }
    if out.len() != object_len {
        return Err(failure("?", format!("produced {} bytes, object length is {object_len}", out.len())));
    }
    Ok(out)
}

/// The first `want` bytes of a compressed object, from as much of its body as is given, for the
/// algorithms that decode as a stream (zlib, zstd); `None` for the others (lz4 and xz need their
/// whole block). Fewer bytes come back when the body given ends first.
pub fn decompress_prefix(body: &[u8], want: usize) -> Result<Option<Vec<u8>>> {
    if body.len() < HEADER {
        return Ok(None);
    }
    let (algorithm, compressed, uncompressed) = (&body[0..2], u24(&body[3..6]), u24(&body[6..9]));
    let block = &body[HEADER..(HEADER + compressed).min(body.len())];
    let want = want.min(uncompressed) as u64;
    let mut out = Vec::new();
    // A stream cut short ends in an error; what it produced before that is still the object's start.
    let _ = match algorithm {
        b"ZL" => flate2::read::ZlibDecoder::new(block).take(want).read_to_end(&mut out),
        b"ZS" => match ruzstd::decoding::StreamingDecoder::new(block) {
            Ok(decoder) => decoder.take(want).read_to_end(&mut out),
            Err(_) => return Ok(None),
        },
        _ => return Ok(None),
    };
    Ok(Some(out))
}

fn zlib(block: &[u8], uncompressed: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(uncompressed);
    flate2::read::ZlibDecoder::new(block)
        .take(uncompressed as u64 + 1)
        .read_to_end(&mut out)
        .map_err(|error| failure("zlib", error))?;
    Ok(out)
}

fn lz4(block: &[u8], uncompressed: usize) -> Result<Vec<u8>> {
    // ROOT prefixes each LZ4 block with the big-endian xxHash64 of the
    // compressed bytes.
    if block.len() < 8 {
        return Err(failure("lz4", "block shorter than its checksum"));
    }
    let (checksum, payload) = block.split_at(8);
    let expected = u64::from_be_bytes(checksum.try_into().unwrap());
    let actual = xxhash_rust::xxh64::xxh64(payload, 0);
    if expected != actual {
        return Err(failure("lz4", format!("xxhash64 mismatch: stored {expected:016x}, computed {actual:016x}")));
    }
    lz4_flex::block::decompress(payload, uncompressed).map_err(|error| failure("lz4", error))
}

fn zstd(block: &[u8], uncompressed: usize) -> Result<Vec<u8>> {
    let decoder = ruzstd::decoding::StreamingDecoder::new(block).map_err(|error| failure("zstd", error))?;
    let mut out = Vec::with_capacity(uncompressed);
    decoder
        .take(uncompressed as u64 + 1)
        .read_to_end(&mut out)
        .map_err(|error| failure("zstd", error))?;
    Ok(out)
}

fn xz(block: &[u8], uncompressed: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(uncompressed);
    let mut reader = std::io::BufReader::new(block);
    lzma_rs::xz_decompress(&mut reader, &mut out).map_err(|error| failure("xz", format!("{error:?}")))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn block(algorithm: &[u8; 2], compressed: &[u8], uncompressed: usize) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(algorithm);
        out.push(0);
        let c = compressed.len();
        out.extend_from_slice(&[c as u8, (c >> 8) as u8, (c >> 16) as u8]);
        out.extend_from_slice(&[uncompressed as u8, (uncompressed >> 8) as u8, (uncompressed >> 16) as u8]);
        out.extend_from_slice(compressed);
        out
    }

    #[test]
    fn zlib_round_trip() {
        let data: Vec<u8> = (0..5000u32).map(|i| (i % 251) as u8).collect();
        let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(&data).unwrap();
        let compressed = encoder.finish().unwrap();
        let body = block(b"ZL", &compressed, data.len());
        assert_eq!(decompress(&body, data.len()).unwrap(), data);
    }

    #[test]
    fn lz4_round_trip_with_checksum() {
        let data: Vec<u8> = (0..5000u32).map(|i| (i % 13) as u8).collect();
        let compressed = lz4_flex::block::compress(&data);
        let mut payload = xxhash_rust::xxh64::xxh64(&compressed, 0).to_be_bytes().to_vec();
        payload.extend_from_slice(&compressed);
        let body = block(b"L4", &payload, data.len());
        assert_eq!(decompress(&body, data.len()).unwrap(), data);
        let mut corrupt = body.clone();
        corrupt[HEADER + 3] ^= 1;
        assert!(matches!(decompress(&corrupt, data.len()), Err(Error::Compression { .. })));
    }

    #[test]
    fn multiple_blocks_concatenate() {
        let a: Vec<u8> = vec![1; 300];
        let b: Vec<u8> = vec![2; 200];
        let mut body = Vec::new();
        for part in [&a, &b] {
            let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
            encoder.write_all(part).unwrap();
            body.extend(block(b"ZL", &encoder.finish().unwrap(), part.len()));
        }
        let out = decompress(&body, 500).unwrap();
        assert_eq!(&out[..300], &a[..]);
        assert_eq!(&out[300..], &b[..]);
    }

    #[test]
    fn zstd_and_xz_vectors() {
        let plain = include_bytes!("../tests/vectors/block.bin");
        let zst = block(b"ZS", include_bytes!("../tests/vectors/block.zst"), plain.len());
        assert_eq!(decompress(&zst, plain.len()).unwrap(), plain);
        let xz = block(b"XZ", include_bytes!("../tests/vectors/block.xz"), plain.len());
        assert_eq!(decompress(&xz, plain.len()).unwrap(), plain);
    }

    #[test]
    fn wrong_length_is_an_error() {
        let data = vec![7u8; 100];
        let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(&data).unwrap();
        let body = block(b"ZL", &encoder.finish().unwrap(), 100);
        assert!(decompress(&body, 101).is_err());
    }
}
