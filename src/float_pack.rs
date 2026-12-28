//! ROOT's compressed floating-point encodings: `Float16_t` and `Double32_t`.
//!
//! ROOT encodes `Double32_t` and `Float16_t` members according to the `[xmin, xmax]` or
//! `[xmin, xmax, nbits]` range comment stored in their `TStreamerElement::fTitle` (or branch/leaf
//! title):
//! - **Plain** (`Double32_t` with no range, or `[0, 0, nbits]` with `nbits >= 15`): 4-byte
//!   big-endian IEEE-754 `f32`, widened to `f64` when read as `Double32_t`.
//! - **Range-quantized** (`xmax > xmin`, default `nbits = 32`, valid `2..=32`): 4-byte big-endian
//!   `u32` mapped linearly onto `[xmin, xmax]` as `xmin + raw * (xmax - xmin) / 2^nbits`.
//! - **Bit-truncated** (`xmin == 0 && xmax == 0`, `nbits` in `2..=14`; also the default for
//!   `Float16_t` with no range or `nbits >= 15`, using `nbits = 12`): 3 bytes per value — a 1-byte
//!   IEEE-754 biased exponent followed by a 2-byte big-endian sign+mantissa word.

use crate::error::{Error, Result};

/// Wire representation of a `Float16_t` or `Double32_t` value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FloatPack {
    /// 4-byte big-endian IEEE-754 `f32`.
    PlainF32,
    /// 4-byte big-endian `u32` quantized linearly over `[min, max]` with `bits` in `2..=32`.
    Range { min: f64, max: f64, bits: u32 },
    /// 3-byte truncated float (`u8` exponent + big-endian `u16` sign & `bits` mantissa bits, `bits` in `2..=14`).
    Truncated { bits: u32 },
}

impl FloatPack {
    /// Wire width of one packed value in bytes (3 for `Truncated`, 4 for `PlainF32` and `Range`).
    pub fn wire_size(self) -> usize {
        match self {
            FloatPack::Truncated { .. } => 3,
            FloatPack::PlainF32 | FloatPack::Range { .. } => 4,
        }
    }

    /// Resolve the wire encoding of a `Double32_t` (`is_float16 == false`) or `Float16_t`
    /// (`is_float16 == true`) from its ROOT comment/title string (e.g. `[-10, 10, 12]`, `[-pi, pi]`,
    /// `[GeV] [0, 100, 12]`, `[0, 0, 10]`, or empty), matching ROOT 6.38.04's
    /// `TStreamerElement::GetRange`.
    pub fn from_title(title: &str, is_float16: bool) -> Result<Self> {
        let default = if is_float16 {
            FloatPack::Truncated { bits: 12 }
        } else {
            FloatPack::PlainF32
        };
        let Some(spec) = find_range_spec(title) else {
            return Ok(default);
        };
        let (s_min, after_comma) = spec.split_once(',').expect("find_range_spec checked comma");
        let (s_max, s_nbits) = match after_comma.split_once(',') {
            Some((max_part, bits_part)) => (max_part, Some(bits_part)),
            None => (after_comma, None),
        };

        // Parse bit count matching C `sscanf("%d")`; default to 32 if absent or outside 2..=32 (matching ROOT's GetRange).
        let nbits = s_nbits
            .and_then(scan_c_int)
            .filter(|bits| (2..=32).contains(bits))
            .map_or(32, |bits| bits as u32);

        let xmin = parse_root_bound(s_min);
        let xmax = parse_root_bound(s_max);
        if !xmin.is_finite() || !xmax.is_finite() {
            return Err(Error::Unsupported(format!(
                "non-finite compressed float range [{spec}]"
            )));
        }

        if xmin < xmax {
            if !(xmax - xmin).is_finite() {
                return Err(Error::Unsupported(format!(
                    "compressed float range [{spec}] overflows f64 span"
                )));
            }
            return Ok(FloatPack::Range {
                min: xmin,
                max: xmax,
                bits: nbits,
            });
        }

        // xmin >= xmax: ROOT leaves fFactor = 0. When nbits < 15, ROOT sets fXmin = nbits + 0.1
        // so ReadDouble32/ReadFloat16 reads a 3-byte truncated float with `nbits` mantissa bits.
        if nbits < 15 {
            return Ok(FloatPack::Truncated { bits: nbits });
        }

        // Otherwise fXmin stays as parsed and ReadDouble32/ReadFloat16 casts (Int_t)fXmin as
        // the truncated mantissa bit count (0 selects the default encoding).
        let truncated = xmin.trunc();
        if truncated == 0.0 {
            return Ok(default);
        }
        if (2.0..=14.0).contains(&truncated) {
            return Ok(FloatPack::Truncated {
                bits: truncated as u32,
            });
        }
        Err(Error::Unsupported(format!(
            "compressed float range [{spec}] produces invalid truncated bit count {truncated} (expected 0 or 2..=14)"
        )))
    }

    fn validate_range(min: f64, max: f64, bits: u32) -> Result<f64> {
        if !(2..=32).contains(&bits) {
            return Err(Error::Unsupported(format!(
                "invalid quantized float bit count {bits} (expected 2..=32)"
            )));
        }
        if !min.is_finite() || !max.is_finite() || max <= min || !(max - min).is_finite() {
            return Err(Error::Unsupported(format!(
                "invalid quantized float range [{min}, {max}]"
            )));
        }
        // ROOT's TStreamerElement::GetRange uses 0xFFFF_FFFF for 32-bit ranges and 1 << nbits for 2..=31.
        let scale = if bits == 32 {
            u32::MAX as f64
        } else {
            (1u64 << bits) as f64
        };
        Ok(scale / (max - min))
    }

    fn validate_truncated(bits: u32) -> Result<()> {
        if !(2..=14).contains(&bits) {
            return Err(Error::Unsupported(format!(
                "invalid truncated float bit count {bits} (expected 2..=14)"
            )));
        }
        Ok(())
    }

    /// Decode one packed value from its big-endian wire bytes into `f64`.
    pub fn decode_f64(self, bytes: &[u8]) -> Result<f64> {
        let wrong_size = |what: &str| {
            let (expected, got) = (self.wire_size(), bytes.len());
            Error::format(
                0,
                format!("expected {expected} bytes for {what}, got {got}"),
            )
        };
        match self {
            FloatPack::PlainF32 => {
                let raw = bytes.try_into().map_err(|_| wrong_size("float"))?;
                Ok(f32::from_be_bytes(raw).into())
            }
            FloatPack::Range { min, max, bits } => {
                let factor = Self::validate_range(min, max, bits)?;
                let raw = bytes
                    .try_into()
                    .map_err(|_| wrong_size("quantized float"))?;
                Ok(min + f64::from(u32::from_be_bytes(raw)) / factor)
            }
            FloatPack::Truncated { bits } => {
                Self::validate_truncated(bits)?;
                let raw = bytes
                    .try_into()
                    .map_err(|_| wrong_size("truncated float"))?;
                Ok(decode_truncated(raw, bits).into())
            }
        }
    }

    /// Decode one packed value into `f32` (for `Float16_t`).
    pub fn decode_f32(self, bytes: &[u8]) -> Result<f32> {
        Ok(self.decode_f64(bytes)? as f32)
    }

    /// Decode a slice of packed values (big-endian) and append them as little-endian `f64` (`to_f64 == true`)
    /// or `f32` (`to_f64 == false`) bytes.
    pub fn decode_to_le(self, raw: &[u8], to_f64: bool, out: &mut Vec<u8>) -> Result<usize> {
        let width = self.wire_size();
        if !raw.len().is_multiple_of(width) {
            return Err(Error::format(
                0,
                format!(
                    "{} bytes are not a whole number of {width}-byte packed floats",
                    raw.len()
                ),
            ));
        }
        let n = raw.len() / width;
        if n.checked_mul(8).is_none() {
            return Err(Error::format(0, "packed float output size overflow"));
        }
        match (self, to_f64) {
            (FloatPack::PlainF32, true) => {
                decode_each(raw, out, |raw| {
                    f64::from(f32::from_be_bytes(raw)).to_le_bytes()
                });
            }
            (FloatPack::PlainF32, false) => {
                decode_each(raw, out, |raw| u32::from_be_bytes(raw).to_le_bytes());
            }
            (FloatPack::Range { min, max, bits }, _) => {
                let factor = Self::validate_range(min, max, bits)?;
                let value = |raw| min + f64::from(u32::from_be_bytes(raw)) / factor;
                if to_f64 {
                    decode_each(raw, out, |raw| value(raw).to_le_bytes());
                } else {
                    decode_each(raw, out, |raw| (value(raw) as f32).to_le_bytes());
                }
            }
            (FloatPack::Truncated { bits }, _) => {
                Self::validate_truncated(bits)?;
                let value = |raw| decode_truncated(raw, bits);
                if to_f64 {
                    decode_each(raw, out, |raw| f64::from(value(raw)).to_le_bytes());
                } else {
                    decode_each(raw, out, |raw| value(raw).to_le_bytes());
                }
            }
        }
        Ok(n)
    }
}

/// Decode each `WIDTH`-byte chunk of `raw` with `decode` and append the result as little-endian bytes.
fn decode_each<const WIDTH: usize, const SIZE: usize>(
    raw: &[u8],
    out: &mut Vec<u8>,
    decode: impl Fn([u8; WIDTH]) -> [u8; SIZE],
) {
    out.reserve(raw.len() / WIDTH * SIZE);
    for packed in raw.chunks_exact(WIDTH) {
        out.extend_from_slice(&decode(packed.try_into().expect("a whole chunk")));
    }
}

/// Decode ROOT's 3-byte truncated float (`TBufferFile::ReadWithNbits`). Caller guarantees `bits` in `2..=14`.
fn decode_truncated([exponent, high, low]: [u8; 3], bits: u32) -> f32 {
    let mantissa = u32::from(u16::from_be_bytes([high, low]));
    let sign_bit = 1 << (bits + 1);
    let magnitude = (mantissa & (sign_bit - 1)) << (23 - bits);
    let value = f32::from_bits(u32::from(exponent) << 23 | magnitude);
    if mantissa & sign_bit != 0 {
        -value
    } else {
        value
    }
}

/// Return whether `b` is ASCII whitespace matching C `isspace`.
fn is_c_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c')
}

/// Strip a single leading `'+'` or `'-'` sign from `s`, if present.
fn unsigned(s: &str) -> &str {
    s.strip_prefix(['+', '-']).unwrap_or(s)
}

/// Count leading ASCII decimal digits in `s`.
fn digits(s: &str) -> usize {
    s.bytes().take_while(u8::is_ascii_digit).count()
}

/// Locate the bracketed `[xmin, xmax]` / `[xmin, xmax, nbits]` specification inside `title`,
/// matching ROOT's `TStreamerElement::GetRange` (search for `[...]`; if it contains no comma,
/// try the next `[...]` once).
fn find_range_spec(title: &str) -> Option<&str> {
    let (_, after) = title.split_once('[')?;
    let (first, rest) = after.split_once(']')?;
    if first.contains(',') {
        return Some(first);
    }
    let (_, after) = rest.split_once('[')?;
    let (second, _) = after.split_once(']')?;
    second.contains(',').then_some(second)
}

/// `sscanf("%d")`-style signed decimal integer prefix scanner (non-panicking, saturating).
fn scan_c_int(s: &str) -> Option<i64> {
    let s = s.trim_start_matches(is_c_space);
    let number = unsigned(s);
    let number = &number[..digits(number)];
    if number.is_empty() {
        return None;
    }
    let magnitude = number.parse().unwrap_or(i64::MAX); // too many digits
    Some(if s.starts_with('-') {
        -magnitude
    } else {
        magnitude
    })
}

/// `sscanf("%lg")`-style floating-point prefix scanner (decimal floats plus `inf`/`nan`, zero recursion).
fn scan_c_float(s: &str) -> Option<f64> {
    let s = s.trim_start_matches(is_c_space);
    let number = unsigned(s);
    match number.get(..3).map(str::to_ascii_lowercase).as_deref() {
        Some("inf") if s.starts_with('-') => return Some(f64::NEG_INFINITY),
        Some("inf") => return Some(f64::INFINITY),
        Some("nan") => return Some(f64::NAN),
        _ => {}
    }
    let whole = digits(number);
    let fraction = number[whole..].strip_prefix('.').map(digits);
    if whole + fraction.unwrap_or(0) == 0 {
        return None;
    }
    let mut len = whole + fraction.map_or(0, |digits| 1 + digits);
    if let Some(exponent) = number[len..].strip_prefix(['e', 'E']) {
        let power = unsigned(exponent);
        if digits(power) > 0 {
            len += 1 + exponent.len() - power.len() + digits(power);
        }
    }
    s[..s.len() - number.len() + len].parse().ok()
}

/// Parse one numeric bound matching ROOT's `TStreamerElement::GetRange`: exact `pi` substring
/// rules (`2pi`/`2*pi`/`twopi`, `pi/2`, `pi/4`, `pi`, optional `-`), otherwise `sscanf("%lg")`
/// prefix scan defaulting to `0.0`.
fn parse_root_bound(raw: &str) -> f64 {
    let compact: String = raw
        .chars()
        .filter(|&c| !is_c_space(c))
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if compact.contains("pi") {
        let mag =
            if compact.contains("2pi") || compact.contains("2*pi") || compact.contains("twopi") {
                std::f64::consts::TAU
            } else if compact.contains("pi/2") {
                std::f64::consts::FRAC_PI_2
            } else if compact.contains("pi/4") {
                std::f64::consts::FRAC_PI_4
            } else {
                std::f64::consts::PI
            };
        return if compact.contains('-') { -mag } else { mag };
    }
    scan_c_float(raw).unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn parses_root_range_comments_and_decodes_exact_root638_vectors() {
        // Vectors captured directly from ROOT 6.38.04 ACLiC probe.
        // Float16_t plain (default 12 bits)
        let p = FloatPack::from_title("", true).unwrap();
        assert_eq!(p, FloatPack::Truncated { bits: 12 });
        let raw = hex("8028007e2ccd7f0333000000");
        let got: Vec<f32> = raw
            .chunks_exact(3)
            .map(|c| p.decode_f32(c).unwrap())
            .collect();
        assert_eq!(got, [-3.0, -0.9000244, 1.1999512, 0.0]);

        // Float16_t [-10, 10, 12]
        let p = FloatPack::from_title("[-10, 10, 12]", true).unwrap();
        assert_eq!(
            p,
            FloatPack::Range {
                min: -10.0,
                max: 10.0,
                bits: 12
            }
        );
        let raw = hex("0000059a00000748000008f600000800");
        let got: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| p.decode_f32(c).unwrap())
            .collect();
        assert_eq!(got, [-2.9980469, -0.8984375, 1.2011719, 0.0]);

        // Float16_t [-pi, pi] (32-bit range) — matches ROOT 6.38.04 bit-for-bit
        let p = FloatPack::from_title("[-pi, pi]", true).unwrap();
        let raw = hex("42e26eb66daa547298723a2d7fffffff");
        let got: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| p.decode_f32(c).unwrap())
            .collect();
        assert_eq!(got, [-1.5f32, -0.45f32, 0.6f32, -7.314589e-10f32]);

        // Double32_t [-100, 100] (32-bit range) — matches ROOT 6.38.04 to all 17 digits
        let pd32 = FloatPack::from_title("[-100, 100]", false).unwrap();
        let raw = hex("59999999747ae1478f5c28f580000000");
        let got: Vec<f64> = raw
            .chunks_exact(4)
            .map(|c| pd32.decode_f64(c).unwrap())
            .collect();
        assert_eq!(
            got,
            [
                -30.000000011641532,
                -9.000000010477379,
                11.99999999068676,
                2.3283064365386963e-08
            ]
        );

        // Double32_t [-5, 5, 16]
        let p = FloatPack::from_title("[-5, 5, 16]", false).unwrap();
        let raw = hex("00003333000068f600009eb800008000");
        let got: Vec<f64> = raw
            .chunks_exact(4)
            .map(|c| p.decode_f64(c).unwrap())
            .collect();
        assert_eq!(
            got,
            [-3.000030517578125, -0.89996337890625, 1.199951171875, 0.0]
        );

        // Double32_t [0, 0, 14] and [0, 0, 2]
        let p14 = FloatPack::from_title("[0, 0, 14]", false).unwrap();
        assert_eq!(p14.decode_f64(&hex("80b800")).unwrap(), -3.75);
        let p2 = FloatPack::from_title("[0, 0, 2]", false).unwrap();
        assert_eq!(p2.decode_f64(&hex("80000b")).unwrap(), -3.5);

        // Double32_t [0, 0, 15] -> plain f32; Float16_t [0, 0, 15] -> 12-bit truncated
        assert_eq!(
            FloatPack::from_title("[0, 0, 15]", false).unwrap(),
            FloatPack::PlainF32
        );
        assert_eq!(
            FloatPack::from_title("[0, 0, 15]", true).unwrap(),
            FloatPack::Truncated { bits: 12 }
        );
        assert_eq!(
            FloatPack::from_title("[0, 0, 15]", true)
                .unwrap()
                .decode_f32(&hex("802e00"))
                .unwrap(),
            -3.75
        );

        // Double32_t [-twopi, twopi, 20]
        let ppi = FloatPack::from_title("[-twopi, twopi, 20]", false).unwrap();
        let raw = hex("00042e270006daa50009872400080000");
        let got: Vec<f64> = raw
            .chunks_exact(4)
            .map(|c| ppi.decode_f64(c).unwrap())
            .collect();
        assert!((got[0] - (-2.9999990363330054)).abs() < 1e-12);
        assert_eq!(got[3], 0.0);
    }

    #[test]
    fn exact_root638_get_range_table() {
        // Every case empirically verified against ROOT 6.38.04's TStreamerBasicType + TBufferFile::WriteDouble32/WriteFloat16.
        let cases: &[(&str, FloatPack, FloatPack)] = &[
            // (title, expected Double32_t, expected Float16_t)
            ("", FloatPack::PlainF32, FloatPack::Truncated { bits: 12 }),
            (
                "plain comment",
                FloatPack::PlainF32,
                FloatPack::Truncated { bits: 12 },
            ),
            (
                "[fN] array size",
                FloatPack::PlainF32,
                FloatPack::Truncated { bits: 12 },
            ),
            (
                "[GeV] momentum [0, 100, 12]",
                FloatPack::Range {
                    min: 0.0,
                    max: 100.0,
                    bits: 12,
                },
                FloatPack::Range {
                    min: 0.0,
                    max: 100.0,
                    bits: 12,
                },
            ),
            (
                "[fN] [-10, 10, 12]",
                FloatPack::Range {
                    min: -10.0,
                    max: 10.0,
                    bits: 12,
                },
                FloatPack::Range {
                    min: -10.0,
                    max: 10.0,
                    bits: 12,
                },
            ),
            (
                "[a][b][-10, 10, 12]",
                FloatPack::PlainF32,
                FloatPack::Truncated { bits: 12 },
            ),
            (
                "momentum [-10, 10, 12] GeV",
                FloatPack::Range {
                    min: -10.0,
                    max: 10.0,
                    bits: 12,
                },
                FloatPack::Range {
                    min: -10.0,
                    max: 10.0,
                    bits: 12,
                },
            ),
            (
                "[5, 5]",
                FloatPack::Truncated { bits: 5 },
                FloatPack::Truncated { bits: 5 },
            ),
            (
                "[5, 5, 8]",
                FloatPack::Truncated { bits: 8 },
                FloatPack::Truncated { bits: 8 },
            ),
            (
                "[10, 5]",
                FloatPack::Truncated { bits: 10 },
                FloatPack::Truncated { bits: 10 },
            ),
            (
                "[0, 0]",
                FloatPack::PlainF32,
                FloatPack::Truncated { bits: 12 },
            ),
            (
                "[0, 0, 10]",
                FloatPack::Truncated { bits: 10 },
                FloatPack::Truncated { bits: 10 },
            ),
            (
                "[0, 0, 15]",
                FloatPack::PlainF32,
                FloatPack::Truncated { bits: 12 },
            ),
            (
                "[0, 0, 1]",
                FloatPack::PlainF32,
                FloatPack::Truncated { bits: 12 },
            ),
            (
                "[0, 0, 40]",
                FloatPack::PlainF32,
                FloatPack::Truncated { bits: 12 },
            ),
            (
                "[0, 1, 1]",
                FloatPack::Range {
                    min: 0.0,
                    max: 1.0,
                    bits: 32,
                },
                FloatPack::Range {
                    min: 0.0,
                    max: 1.0,
                    bits: 32,
                },
            ),
            (
                "[0, 1, 40]",
                FloatPack::Range {
                    min: 0.0,
                    max: 1.0,
                    bits: 32,
                },
                FloatPack::Range {
                    min: 0.0,
                    max: 1.0,
                    bits: 32,
                },
            ),
            (
                "[0, 1, -5]",
                FloatPack::Range {
                    min: 0.0,
                    max: 1.0,
                    bits: 32,
                },
                FloatPack::Range {
                    min: 0.0,
                    max: 1.0,
                    bits: 32,
                },
            ),
            (
                "[0, 1, 12xyz]",
                FloatPack::Range {
                    min: 0.0,
                    max: 1.0,
                    bits: 12,
                },
                FloatPack::Range {
                    min: 0.0,
                    max: 1.0,
                    bits: 12,
                },
            ),
            (
                "[0, 1, abc]",
                FloatPack::Range {
                    min: 0.0,
                    max: 1.0,
                    bits: 32,
                },
                FloatPack::Range {
                    min: 0.0,
                    max: 1.0,
                    bits: 32,
                },
            ),
            (
                "[-3*pi, 3*pi, 16]",
                FloatPack::Range {
                    min: -PI,
                    max: PI,
                    bits: 16,
                },
                FloatPack::Range {
                    min: -PI,
                    max: PI,
                    bits: 16,
                },
            ),
            (
                "[-2*pi, 2*pi, 16]",
                FloatPack::Range {
                    min: -TAU,
                    max: TAU,
                    bits: 16,
                },
                FloatPack::Range {
                    min: -TAU,
                    max: TAU,
                    bits: 16,
                },
            ),
            (
                "[-2pi, 2pi, 16]",
                FloatPack::Range {
                    min: -TAU,
                    max: TAU,
                    bits: 16,
                },
                FloatPack::Range {
                    min: -TAU,
                    max: TAU,
                    bits: 16,
                },
            ),
            (
                "[-pi/2, pi/2, 16]",
                FloatPack::Range {
                    min: -FRAC_PI_2,
                    max: FRAC_PI_2,
                    bits: 16,
                },
                FloatPack::Range {
                    min: -FRAC_PI_2,
                    max: FRAC_PI_2,
                    bits: 16,
                },
            ),
            (
                "[ - pi / 4 , pi / 4 , 12 ]",
                FloatPack::Range {
                    min: -FRAC_PI_4,
                    max: FRAC_PI_4,
                    bits: 12,
                },
                FloatPack::Range {
                    min: -FRAC_PI_4,
                    max: FRAC_PI_4,
                    bits: 12,
                },
            ),
            (
                "[pi/2/2, pi, 16]",
                FloatPack::Range {
                    min: FRAC_PI_2,
                    max: PI,
                    bits: 16,
                },
                FloatPack::Range {
                    min: FRAC_PI_2,
                    max: PI,
                    bits: 16,
                },
            ),
            (
                "[1.5foo, 2.5bar, 12]",
                FloatPack::Range {
                    min: 1.5,
                    max: 2.5,
                    bits: 12,
                },
                FloatPack::Range {
                    min: 1.5,
                    max: 2.5,
                    bits: 12,
                },
            ),
            (
                "[1.5e, 2.5e, 12]",
                FloatPack::Range {
                    min: 1.5,
                    max: 2.5,
                    bits: 12,
                },
                FloatPack::Range {
                    min: 1.5,
                    max: 2.5,
                    bits: 12,
                },
            ),
            (
                "[1, 2, 3, 4]",
                FloatPack::Range {
                    min: 1.0,
                    max: 2.0,
                    bits: 3,
                },
                FloatPack::Range {
                    min: 1.0,
                    max: 2.0,
                    bits: 3,
                },
            ),
            (
                "[unclosed",
                FloatPack::PlainF32,
                FloatPack::Truncated { bits: 12 },
            ),
            (
                "[1, 2",
                FloatPack::PlainF32,
                FloatPack::Truncated { bits: 12 },
            ),
            (
                "[,2]",
                FloatPack::Range {
                    min: 0.0,
                    max: 2.0,
                    bits: 32,
                },
                FloatPack::Range {
                    min: 0.0,
                    max: 2.0,
                    bits: 32,
                },
            ),
            (
                "[,]",
                FloatPack::PlainF32,
                FloatPack::Truncated { bits: 12 },
            ),
            (
                "[foo, bar, 12]",
                FloatPack::Truncated { bits: 12 },
                FloatPack::Truncated { bits: 12 },
            ),
        ];
        for &(title, want_d32, want_f16) in cases {
            assert_eq!(
                FloatPack::from_title(title, false).unwrap(),
                want_d32,
                "Double32_t {title:?}"
            );
            assert_eq!(
                FloatPack::from_title(title, true).unwrap(),
                want_f16,
                "Float16_t {title:?}"
            );
        }
        // Verify exact wire decode for [5, 5] (-3.75 -> 0x80005c from ROOT 6.38.04)
        let p5 = FloatPack::from_title("[5, 5]", false).unwrap();
        assert_eq!(p5.wire_size(), 3);
        assert_eq!(p5.decode_f64(&hex("80005c")).unwrap(), -3.75);
    }

    #[test]
    fn rejects_nonfinite_overflow_and_invalid_direct_pack_params() {
        for bad in [
            "[-1e308, 1e308, 16]",
            "[nan, 1, 8]",
            "[0, inf, 8]",
            "[-inf, inf, 12]",
            "[-5, -5]",
            "[15, 15]",
            "[23, 23]",
        ] {
            assert!(FloatPack::from_title(bad, false).is_err(), "{bad}");
            assert!(FloatPack::from_title(bad, true).is_err(), "{bad}");
        }
        // Deeply repeated arithmetic operators must never recurse or overflow stack
        let bomb = format!("[0, {}1, 12]", "1*".repeat(50_000));
        assert_eq!(
            FloatPack::from_title(&bomb, false).unwrap(),
            FloatPack::Range {
                min: 0.0,
                max: 1.0,
                bits: 12
            }
        );

        // Direct construction of invalid FloatPack variants must fail cleanly without shift panics
        let mut out = Vec::new();
        for bad_pack in [
            FloatPack::Truncated { bits: 0 },
            FloatPack::Truncated { bits: 1 },
            FloatPack::Truncated { bits: 15 },
            FloatPack::Truncated { bits: 23 },
            FloatPack::Truncated { bits: 32 },
            FloatPack::Truncated { bits: u32::MAX },
            FloatPack::Range {
                min: 0.0,
                max: 1.0,
                bits: 1,
            },
            FloatPack::Range {
                min: 0.0,
                max: 1.0,
                bits: 33,
            },
            FloatPack::Range {
                min: -1e308,
                max: 1e308,
                bits: 16,
            },
            FloatPack::Range {
                min: f64::NAN,
                max: 1.0,
                bits: 16,
            },
            FloatPack::Range {
                min: 5.0,
                max: 5.0,
                bits: 16,
            },
        ] {
            let bytes = vec![0u8; bad_pack.wire_size()];
            assert!(bad_pack.decode_f64(&bytes).is_err(), "{bad_pack:?}");
            assert!(
                bad_pack.decode_to_le(&bytes, true, &mut out).is_err(),
                "{bad_pack:?}"
            );
            assert!(
                bad_pack.decode_to_le(&bytes, false, &mut out).is_err(),
                "{bad_pack:?}"
            );
        }
    }

    #[test]
    fn decode_to_le_hoisted_matches_decode_f64_for_all_variants() {
        let cases: &[(FloatPack, Vec<u8>)] = &[
            (FloatPack::PlainF32, hex("c04000003fc0000000000000")),
            (
                FloatPack::Range {
                    min: -100.0,
                    max: 100.0,
                    bits: 32,
                },
                hex("59999999747ae1478f5c28f580000000"),
            ),
            (
                FloatPack::Range {
                    min: -5.0,
                    max: 5.0,
                    bits: 16,
                },
                hex("00003333000068f600009eb800008000"),
            ),
            (
                FloatPack::Truncated { bits: 12 },
                hex("8028007e2ccd7f0333000000"),
            ),
            (FloatPack::Truncated { bits: 5 }, hex("80005c000000")),
        ];
        for (pack, raw) in cases {
            let mut out64 = Vec::new();
            let n64 = pack.decode_to_le(raw, true, &mut out64).unwrap();
            let want64: Vec<u8> = raw
                .chunks_exact(pack.wire_size())
                .flat_map(|c| pack.decode_f64(c).unwrap().to_le_bytes())
                .collect();
            assert_eq!(n64, raw.len() / pack.wire_size());
            assert_eq!(out64, want64, "f64 {pack:?}");

            let mut out32 = Vec::new();
            let n32 = pack.decode_to_le(raw, false, &mut out32).unwrap();
            let want32: Vec<u8> = raw
                .chunks_exact(pack.wire_size())
                .flat_map(|c| pack.decode_f32(c).unwrap().to_le_bytes())
                .collect();
            assert_eq!(n32, raw.len() / pack.wire_size());
            assert_eq!(out32, want32, "f32 {pack:?}");
        }
    }
}
