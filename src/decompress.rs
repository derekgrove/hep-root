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
    Error::Compression {
        algorithm: algorithm.to_string(),
        message: message.to_string(),
    }
}

/// Decompress `body` (the bytes following a `TKey` header) into exactly
/// `object_len` bytes.
///
/// Memory follows what the blocks produce, not what `object_len` claims: each block is validated against the
/// remaining bytes of `object_len` before reserving space, and decoded directly into the output buffer (no
/// per-block temporary buffer and no `Vec` doubling past `object_len`), plus for XZ the dictionary its stream
/// declares (at most [`XZ_DICTIONARY_LIMIT`]).
pub fn decompress(body: &[u8], object_len: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos: usize = 0;
    while out.len() < object_len {
        let Some(header_end) = pos.checked_add(HEADER).filter(|&end| end <= body.len()) else {
            return Err(failure(
                "?",
                format!(
                    "block header truncated at {pos} ({} of {object_len} bytes produced)",
                    out.len()
                ),
            ));
        };
        let header = &body[pos..header_end];
        let algorithm = &header[0..2];
        let compressed = u24(&header[3..6]);
        let uncompressed = u24(&header[6..9]);
        let start = header_end;
        let Some(end) = start
            .checked_add(compressed)
            .filter(|&end| end <= body.len())
        else {
            return Err(failure(
                &String::from_utf8_lossy(algorithm),
                format!(
                    "block claims {compressed} bytes, {} available",
                    body.len() - start
                ),
            ));
        };
        let remaining = object_len - out.len();
        if uncompressed > remaining {
            return Err(failure(
                &String::from_utf8_lossy(algorithm),
                format!("block claims {uncompressed} uncompressed bytes, only {remaining} remain of {object_len}"),
            ));
        }
        match algorithm {
            b"ZL" | b"L4" | b"ZS" | b"XZ" => {}
            b"CS" => {
                return Err(Error::Unsupported(
                    "legacy 'CS' (old zlib) compression".into(),
                ))
            }
            other => {
                return Err(Error::Unsupported(format!(
                    "compression algorithm {:?}",
                    String::from_utf8_lossy(other)
                )))
            }
        }
        let block = &body[start..end];
        let lz4_payload = if algorithm == b"L4" {
            Some(verify_lz4_checksum(block)?)
        } else {
            None
        };
        let before = out.len();
        let target_len = before + uncompressed;
        if out.capacity() < target_len {
            // Single-block objects (and truncated single-block bombs) reserve the exact block size once;
            // multi-block objects grow amortized up to `object_len` without doubling past it.
            let grow = if before == 0 && (uncompressed == object_len || end == body.len()) {
                uncompressed
            } else {
                let doubled = out.capacity().saturating_mul(2).max(target_len);
                doubled.min(object_len) - before
            };
            out.reserve_exact(grow);
        }
        out.resize(target_len, 0);
        let dst = &mut out[before..target_len];
        match algorithm {
            b"ZL" => zlib_into(block, dst)?,
            b"L4" => lz4_into(lz4_payload.expect("verified above"), dst)?,
            b"ZS" => zstd_into(block, dst)?,
            b"XZ" => xz_into(block, dst)?,
            _ => unreachable!("algorithm validated above"),
        }
        pos = end;
    }
    if out.len() != object_len {
        return Err(failure(
            "?",
            format!(
                "produced {} bytes, object length is {object_len}",
                out.len()
            ),
        ));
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
        b"ZL" => flate2::read::ZlibDecoder::new(block)
            .take(want)
            .read_to_end(&mut out),
        b"ZS" => match ruzstd::decoding::StreamingDecoder::new(block) {
            Ok(decoder) => decoder.take(want).read_to_end(&mut out),
            Err(_) => return Ok(None),
        },
        _ => return Ok(None),
    };
    Ok(Some(out))
}

/// Read exactly `dst.len()` bytes from `reader`, then confirm EOF with a 1-byte stack probe.
/// Decoding directly into the pre-sized output slice avoids both a per-block temporary buffer and
/// `Read::read_to_end`'s 2x `Vec` doubling.
fn read_exact_eof(mut reader: impl Read, dst: &mut [u8], algorithm: &str) -> Result<()> {
    let mut filled = 0;
    while filled < dst.len() {
        match reader.read(&mut dst[filled..]) {
            Ok(0) => {
                return Err(failure(
                    algorithm,
                    format!("block produced {filled} bytes, header says {}", dst.len()),
                ));
            }
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(failure(algorithm, e)),
        }
    }
    let mut probe = [0u8; 1];
    loop {
        match reader.read(&mut probe) {
            Ok(0) => return Ok(()),
            Ok(n) => {
                return Err(failure(
                    algorithm,
                    format!(
                        "block produced at least {} bytes, header says {}",
                        dst.len() + n,
                        dst.len()
                    ),
                ));
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(failure(algorithm, e)),
        }
    }
}

fn zlib_into(block: &[u8], dst: &mut [u8]) -> Result<()> {
    read_exact_eof(flate2::read::ZlibDecoder::new(block), dst, "zlib")
}

fn verify_lz4_checksum(block: &[u8]) -> Result<&[u8]> {
    // ROOT prefixes each LZ4 block with the big-endian xxHash64 of the
    // compressed bytes.
    if block.len() < 8 {
        return Err(failure("lz4", "block shorter than its checksum"));
    }
    let (checksum, payload) = block.split_at(8);
    let expected = u64::from_be_bytes(checksum.try_into().unwrap());
    let actual = xxhash_rust::xxh64::xxh64(payload, 0);
    if expected != actual {
        return Err(failure(
            "lz4",
            format!("xxhash64 mismatch: stored {expected:016x}, computed {actual:016x}"),
        ));
    }
    Ok(payload)
}

fn lz4_into(payload: &[u8], dst: &mut [u8]) -> Result<()> {
    let n =
        lz4_flex::block::decompress_into(payload, dst).map_err(|error| failure("lz4", error))?;
    if n != dst.len() {
        return Err(failure(
            "lz4",
            format!("block produced {n} bytes, header says {}", dst.len()),
        ));
    }
    Ok(())
}

fn zstd_into(block: &[u8], dst: &mut [u8]) -> Result<()> {
    let decoder =
        ruzstd::decoding::StreamingDecoder::new(block).map_err(|error| failure("zstd", error))?;
    read_exact_eof(decoder, dst, "zstd")
}

/// The largest LZMA2 dictionary an XZ stream may declare: 64 MiB, what the highest xz preset declares and so the most
/// ROOT (compression levels 1 to 9) and Python's `lzma` write. A stream declaring more is refused before anything is
/// allocated for it.
pub const XZ_DICTIONARY_LIMIT: usize = 64 << 20;

fn xz_into(block: &[u8], dst: &mut [u8]) -> Result<()> {
    // Decoded directly into the pre-sized output slice of the exact length the block header gives (a 24-bit size,
    // bounded by the remaining bytes of `object_len`): a stream that would produce more stops there. The dictionary
    // is allocated once the stream's own header is read, as large as that header says and never above the limit.
    let mut decoder = xz4rust::XzDecoder::in_heap_with_alloc_dict_size(0, XZ_DICTIONARY_LIMIT);
    let (mut read, mut written) = (0, 0);
    loop {
        let step = decoder.decode(&block[read..], &mut dst[written..]).map_err(|error| match error {
            xz4rust::XzError::NeedsLargerInputBuffer => failure("xz", format!("the stream is cut short after {} bytes ({written} bytes produced)", block.len())),
            xz4rust::XzError::DictionaryTooLarge(size) => failure("xz", format!("the stream declares a dictionary of {size} bytes; at most {XZ_DICTIONARY_LIMIT} are allocated")),
            other => failure("xz", other),
        })?;
        read += step.input_consumed();
        written += step.output_produced();
        if step.is_end_of_stream() {
            break;
        }
        if !step.made_progress() {
            let why = if read == block.len() {
                "is cut short"
            } else {
                "holds more than the block header says"
            };
            return Err(failure(
                "xz",
                format!(
                    "the stream {why} ({read} of {} bytes read, {written} of {} produced)",
                    block.len(),
                    dst.len()
                ),
            ));
        }
    }
    if read != block.len() {
        return Err(failure(
            "xz",
            format!("{} bytes follow the end of the stream", block.len() - read),
        ));
    }
    if written != dst.len() {
        return Err(failure(
            "xz",
            format!("block produced {written} bytes, header says {}", dst.len()),
        ));
    }
    Ok(())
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
        out.extend_from_slice(&[
            uncompressed as u8,
            (uncompressed >> 8) as u8,
            (uncompressed >> 16) as u8,
        ]);
        out.extend_from_slice(compressed);
        out
    }

    #[test]
    fn zlib_round_trip() {
        let data: Vec<u8> = (0..5000u32).map(|i| (i % 251) as u8).collect();
        let mut encoder =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(&data).unwrap();
        let compressed = encoder.finish().unwrap();
        let body = block(b"ZL", &compressed, data.len());
        assert_eq!(decompress(&body, data.len()).unwrap(), data);
    }

    #[test]
    fn lz4_round_trip_with_checksum() {
        let data: Vec<u8> = (0..5000u32).map(|i| (i % 13) as u8).collect();
        let compressed = lz4_flex::block::compress(&data);
        let mut payload = xxhash_rust::xxh64::xxh64(&compressed, 0)
            .to_be_bytes()
            .to_vec();
        payload.extend_from_slice(&compressed);
        let body = block(b"L4", &payload, data.len());
        assert_eq!(decompress(&body, data.len()).unwrap(), data);
        let mut corrupt = body.clone();
        corrupt[HEADER + 3] ^= 1;
        assert!(matches!(
            decompress(&corrupt, data.len()),
            Err(Error::Compression { .. })
        ));
    }

    #[test]
    fn multiple_blocks_concatenate() {
        let a: Vec<u8> = vec![1; 300];
        let b: Vec<u8> = vec![2; 200];
        let mut body = Vec::new();
        for part in [&a, &b] {
            let mut encoder =
                flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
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
        let zst = block(
            b"ZS",
            include_bytes!("../tests/vectors/block.zst"),
            plain.len(),
        );
        assert_eq!(decompress(&zst, plain.len()).unwrap(), plain);
        let xz = block(
            b"XZ",
            include_bytes!("../tests/vectors/block.xz"),
            plain.len(),
        );
        assert_eq!(decompress(&xz, plain.len()).unwrap(), plain);
    }

    /// The message of the error decompressing an XZ `stream` in a block that says it holds `uncompressed` bytes.
    fn xz_error(stream: &[u8], uncompressed: usize) -> String {
        match decompress(&block(b"XZ", stream, uncompressed), uncompressed) {
            Err(Error::Compression { algorithm, message })
                if algorithm == "xz" || algorithm == "XZ" =>
            {
                message
            }
            other => panic!("an xz error expected, not {other:?}"),
        }
    }

    #[test]
    fn xz_with_each_integrity_check() {
        let plain = include_bytes!("../tests/vectors/block.bin");
        // CRC32 as ROOT writes, CRC64 as Python's lzma and the xz program write, and SHA-256.
        for stream in [
            &include_bytes!("../tests/vectors/block-crc32.xz")[..],
            include_bytes!("../tests/vectors/block.xz"),
            include_bytes!("../tests/vectors/block-sha256.xz"),
        ] {
            assert_eq!(
                decompress(&block(b"XZ", stream, plain.len()), plain.len()).unwrap(),
                plain
            );
            // A changed byte of the content fails the check.
            let mut changed = stream.to_vec();
            changed[40] ^= 1;
            xz_error(&changed, plain.len());
        }
    }

    #[test]
    fn xz_streams_that_are_not_what_their_block_says() {
        let plain = include_bytes!("../tests/vectors/block.bin");
        let stream = include_bytes!("../tests/vectors/block-crc32.xz");
        // Cut short anywhere, or followed by another byte.
        for len in 0..stream.len() {
            xz_error(&stream[..len], plain.len());
        }
        let mut longer = stream.to_vec();
        longer.push(0);
        assert!(xz_error(&longer, plain.len()).contains("1 bytes follow the end of the stream"));
        // More content than the block says, and less.
        assert!(xz_error(stream, plain.len() - 1).contains("holds more than the block header says"));
        assert!(matches!(
            decompress(&block(b"XZ", stream, plain.len() + 1), plain.len() + 1),
            Err(Error::Compression { .. })
        ));
        // 64 MiB of zeros in a block that says 100 bytes, and in one that says the most a block can.
        let zeros = include_bytes!("../tests/vectors/zeros.xz");
        assert!(xz_error(zeros, 100).contains("holds more than the block header says"));
        assert!(xz_error(zeros, 0xff_ffff).contains("holds more than the block header says"));
        // The stream footer's backward size at its largest (the decoder used before 0.4 overflowed adding one to it).
        let mut footer = stream.to_vec();
        let at = footer.len() - 8;
        footer[at..at + 4].copy_from_slice(&[0xff; 4]);
        xz_error(&footer, plain.len());
    }

    #[test]
    fn xz_dictionary_limit() {
        let plain = include_bytes!("../tests/vectors/block.bin");
        // block.xz declares 64 MiB, the limit, and is read (xz_with_each_integrity_check). The next size up, 96 MiB,
        // is refused: the dictionary byte of the block header (after the 12-byte stream header: its size, flags,
        // filter 0x21 with one byte of properties) is changed and the header's CRC32 set again.
        let mut stream = include_bytes!("../tests/vectors/block-crc32.xz").to_vec();
        assert_eq!(
            stream[12..17],
            [0x02, 0x00, 0x21, 0x01, 22],
            "an 8 MiB dictionary in a 12-byte block header"
        );
        // 28 is 64 MiB, 29 is 96 MiB, 39 is 3 GiB, and 40 (4 GiB less one byte) is a size the decoder does not know.
        for (byte, refusal) in [
            (28, None),
            (29, Some("declares a dictionary of 100663296 bytes")),
            (39, Some("declares a dictionary of 3221225472 bytes")),
            (40, Some("")),
        ] {
            stream[16] = byte;
            let mut crc = flate2::Crc::new();
            crc.update(&stream[12..20]);
            stream[20..24].copy_from_slice(&crc.sum().to_le_bytes());
            let read = decompress(&block(b"XZ", &stream, plain.len()), plain.len());
            match (refusal, read) {
                (None, Ok(read)) => assert_eq!(read, plain),
                (Some(why), Err(Error::Compression { message, .. })) => {
                    assert!(message.contains(why), "{message}")
                }
                (_, other) => panic!("dictionary byte {byte}: {other:?}"),
            }
        }
        assert_eq!(XZ_DICTIONARY_LIMIT, 64 << 20);
    }

    #[test]
    fn wrong_length_is_an_error() {
        let data = vec![7u8; 100];
        let mut encoder =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(&data).unwrap();
        let compressed = encoder.finish().unwrap();
        let body = block(b"ZL", &compressed, 100);
        assert!(decompress(&body, 101).is_err());
        // Block claims more uncompressed bytes than object_len allows.
        let oversized_hdr = block(b"ZL", &compressed, 0xff_ffff);
        assert!(matches!(
            decompress(&oversized_hdr, 100),
            Err(Error::Compression { message, .. }) if message.contains("only 100 remain")
        ));
        // Stream produces more bytes than block header says (and less).
        assert!(decompress(&block(b"ZL", &compressed, 99), 99).is_err());
        assert!(decompress(&block(b"ZL", &compressed, 101), 101).is_err());
        // Zstd stream with wrong declared uncompressed length (both shorter and longer).
        let plain = include_bytes!("../tests/vectors/block.bin");
        let zst_raw = include_bytes!("../tests/vectors/block.zst");
        assert!(decompress(&block(b"ZS", zst_raw, plain.len() - 1), plain.len() - 1).is_err());
        assert!(decompress(&block(b"ZS", zst_raw, plain.len() + 1), plain.len() + 1).is_err());
        assert!(decompress(&block(b"ZS", zst_raw, 0xff_ffff), 100).is_err());
        // LZ4 block with wrong declared uncompressed length.
        let lz4_comp = lz4_flex::block::compress(&data);
        let mut lz4_payload = xxhash_rust::xxh64::xxh64(&lz4_comp, 0)
            .to_be_bytes()
            .to_vec();
        lz4_payload.extend_from_slice(&lz4_comp);
        assert!(decompress(&block(b"L4", &lz4_payload, 99), 99).is_err());
        assert!(decompress(&block(b"L4", &lz4_payload, 101), 101).is_err());
        assert!(decompress(&block(b"L4", &lz4_payload, 0xff_ffff), 100).is_err());
    }
}
