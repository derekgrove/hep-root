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
    /// `[0, 0, 10]`, or empty).
    pub fn from_title(title: &str, is_float16: bool) -> Result<Self> {
        let trimmed = title.trim_start();
        let Some(rest) = trimmed.strip_prefix('[') else {
            return Ok(if is_float16 { FloatPack::Truncated { bits: 12 } } else { FloatPack::PlainF32 });
        };
        let Some(close) = rest.find(']') else {
            return Err(Error::Unsupported(format!("malformed compressed float range: {trimmed:?}")));
        };
        let spec = &rest[..close];
        let parts: Vec<&str> = spec.split(',').map(str::trim).collect();
        if !(2..=3).contains(&parts.len()) {
            return Err(Error::Unsupported(format!("compressed float range [{spec}] must have 2 or 3 fields")));
        }
        let min = parse_bound(parts[0]).ok_or_else(|| Error::Unsupported(format!("cannot parse compressed float bound {:?}", parts[0])))?;
        let max = parse_bound(parts[1]).ok_or_else(|| Error::Unsupported(format!("cannot parse compressed float bound {:?}", parts[1])))?;
        if !min.is_finite() || !max.is_finite() {
            return Err(Error::Unsupported(format!("non-finite compressed float range [{spec}]")));
        }
        let nbits: Option<u32> = if parts.len() == 3 {
            let b: i64 = parts[2]
                .parse()
                .map_err(|_| Error::Unsupported(format!("invalid compressed float bit count {:?}", parts[2])))?;
            if !(0..=32).contains(&b) {
                return Err(Error::Unsupported(format!("compressed float bit count {b} outside 0..=32")));
            }
            Some(b as u32)
        } else {
            None
        };

        if min == 0.0 && max == 0.0 {
            let bits = nbits.unwrap_or(0);
            if bits == 0 {
                return Ok(if is_float16 { FloatPack::Truncated { bits: 12 } } else { FloatPack::PlainF32 });
            }
            if bits == 1 {
                return Err(Error::Unsupported(format!("compressed float bit count {bits} must be at least 2")));
            }
            if bits >= 15 {
                // ROOT's TStreamerElement::GetRange: Double32_t with nbits >= 15 stores a plain f32;
                // Float16_t falls back to default 12 mantissa bits.
                return Ok(if is_float16 { FloatPack::Truncated { bits: 12 } } else { FloatPack::PlainF32 });
            }
            return Ok(FloatPack::Truncated { bits });
        }

        if max <= min {
            return Err(Error::Unsupported(format!("compressed float range [{min}, {max}] has max <= min")));
        }
        let bits = match nbits {
            None | Some(0) => 32,
            Some(b @ 2..=32) => b,
            Some(b) => return Err(Error::Unsupported(format!("compressed float range bit count {b} outside 2..=32"))),
        };
        Ok(FloatPack::Range { min, max, bits })
    }

    /// Decode one packed value from its big-endian wire bytes into `f64`.
    pub fn decode_f64(self, bytes: &[u8]) -> Result<f64> {
        match self {
            FloatPack::PlainF32 => {
                let raw: [u8; 4] = bytes.try_into().map_err(|_| Error::format(0, format!("expected 4 bytes for float, got {}", bytes.len())))?;
                Ok(f32::from_be_bytes(raw) as f64)
            }
            FloatPack::Range { min, max, bits } => {
                let raw: [u8; 4] = bytes.try_into().map_err(|_| Error::format(0, format!("expected 4 bytes for quantized float, got {}", bytes.len())))?;
                let q = u32::from_be_bytes(raw) as f64;
                // ROOT's TStreamerElement::GetRange uses 0xFFFF_FFFF for 32-bit ranges and 1 << nbits for 2..=31.
                let scale = if bits == 32 { u32::MAX as f64 } else { (1u64 << bits) as f64 };
                let factor = scale / (max - min);
                Ok(min + q / factor)
            }
            FloatPack::Truncated { bits } => {
                if bytes.len() != 3 {
                    return Err(Error::format(0, format!("expected 3 bytes for truncated float, got {}", bytes.len())));
                }
                Ok(decode_truncated(bytes[0], u16::from_be_bytes([bytes[1], bytes[2]]), bits) as f64)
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
            return Err(Error::format(0, format!("{} bytes are not a whole number of {width}-byte packed floats", raw.len())));
        }
        let n = raw.len() / width;
        out.reserve(n * if to_f64 { 8 } else { 4 });
        for chunk in raw.chunks_exact(width) {
            let v = self.decode_f64(chunk)?;
            if to_f64 {
                out.extend_from_slice(&v.to_le_bytes());
            } else {
                out.extend_from_slice(&(v as f32).to_le_bytes());
            }
        }
        Ok(n)
    }
}

/// Decode ROOT's 3-byte truncated float (`TBufferFile::ReadWithNbits`).
fn decode_truncated(exp: u8, mant: u16, bits: u32) -> f32 {
    let mant_u32 = mant as u32;
    let mask = (1u32 << (bits + 1)) - 1;
    let combined = ((exp as u32) << 23) | ((mant_u32 & mask) << (23 - bits));
    let val = f32::from_bits(combined);
    if (mant_u32 & (1u32 << (bits + 1))) != 0 {
        -val
    } else {
        val
    }
}

/// Parse one numeric bound from a ROOT range comment, including ROOT's `pi`, `twopi`, `pi/2`, `pi/4` expressions.
fn parse_bound(raw: &str) -> Option<f64> {
    let s = raw.trim();
    if let Ok(v) = s.parse::<f64>() {
        return Some(v);
    }
    let (sign, rest) = if let Some(r) = s.strip_prefix('-') {
        (-1.0, r.trim())
    } else if let Some(r) = s.strip_prefix('+') {
        (1.0, r.trim())
    } else {
        (1.0, s)
    };
    let val = match rest.to_ascii_lowercase().as_str() {
        "pi" => std::f64::consts::PI,
        "twopi" | "2*pi" | "2pi" => std::f64::consts::TAU,
        "pi/2" => std::f64::consts::FRAC_PI_2,
        "pi/4" => std::f64::consts::FRAC_PI_4,
        other => {
            if let Some((a, b)) = other.split_once('*') {
                parse_bound(a)? * parse_bound(b)?
            } else if let Some((a, b)) = other.split_once('/') {
                let denom = parse_bound(b)?;
                if denom == 0.0 {
                    return None;
                }
                parse_bound(a)? / denom
            } else {
                return None;
            }
        }
    };
    Some(sign * val)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }

    #[test]
    fn parses_root_range_comments_and_decodes_exact_root638_vectors() {
        // Vectors captured directly from ROOT 6.38.04 ACLiC probe.
        // Float16_t plain (default 12 bits)
        let p = FloatPack::from_title("", true).unwrap();
        assert_eq!(p, FloatPack::Truncated { bits: 12 });
        let raw = hex("8028007e2ccd7f0333000000");
        let got: Vec<f32> = raw.chunks_exact(3).map(|c| p.decode_f32(c).unwrap()).collect();
        assert_eq!(got, [-3.0, -0.9000244, 1.1999512, 0.0]);

        // Float16_t [-10, 10, 12]
        let p = FloatPack::from_title("[-10, 10, 12]", true).unwrap();
        assert_eq!(p, FloatPack::Range { min: -10.0, max: 10.0, bits: 12 });
        let raw = hex("0000059a00000748000008f600000800");
        let got: Vec<f32> = raw.chunks_exact(4).map(|c| p.decode_f32(c).unwrap()).collect();
        assert_eq!(got, [-2.9980469, -0.8984375, 1.2011719, 0.0]);

        // Float16_t [-pi, pi] (32-bit range) — matches ROOT 6.38.04 bit-for-bit
        let p = FloatPack::from_title("[-pi, pi]", true).unwrap();
        let raw = hex("42e26eb66daa547298723a2d7fffffff");
        let got: Vec<f32> = raw.chunks_exact(4).map(|c| p.decode_f32(c).unwrap()).collect();
        assert_eq!(got, [-1.5f32, -0.45f32, 0.6f32, -7.314589e-10f32]);

        // Double32_t [-100, 100] (32-bit range) — matches ROOT 6.38.04 to all 17 digits
        let pd32 = FloatPack::from_title("[-100, 100]", false).unwrap();
        let raw = hex("59999999747ae1478f5c28f580000000");
        let got: Vec<f64> = raw.chunks_exact(4).map(|c| pd32.decode_f64(c).unwrap()).collect();
        assert_eq!(got, [-30.000000011641532, -9.000000010477379, 11.99999999068676, 2.3283064365386963e-08]);

        // Double32_t [-5, 5, 16]
        let p = FloatPack::from_title("[-5, 5, 16]", false).unwrap();
        let raw = hex("00003333000068f600009eb800008000");
        let got: Vec<f64> = raw.chunks_exact(4).map(|c| p.decode_f64(c).unwrap()).collect();
        assert_eq!(got, [-3.000030517578125, -0.89996337890625, 1.199951171875, 0.0]);

        // Double32_t [0, 0, 14] and [0, 0, 2]
        let p14 = FloatPack::from_title("[0, 0, 14]", false).unwrap();
        assert_eq!(p14.decode_f64(&hex("80b800")).unwrap(), -3.75);
        let p2 = FloatPack::from_title("[0, 0, 2]", false).unwrap();
        assert_eq!(p2.decode_f64(&hex("80000b")).unwrap(), -3.5);

        // Double32_t [0, 0, 15] -> plain f32; Float16_t [0, 0, 15] -> 12-bit truncated
        assert_eq!(FloatPack::from_title("[0, 0, 15]", false).unwrap(), FloatPack::PlainF32);
        assert_eq!(FloatPack::from_title("[0, 0, 15]", true).unwrap(), FloatPack::Truncated { bits: 12 });
        assert_eq!(FloatPack::from_title("[0, 0, 15]", true).unwrap().decode_f32(&hex("802e00")).unwrap(), -3.75);

        // Double32_t [-twopi, twopi, 20]
        let ppi = FloatPack::from_title("[-twopi, twopi, 20]", false).unwrap();
        let raw = hex("00042e270006daa50009872400080000");
        let got: Vec<f64> = raw.chunks_exact(4).map(|c| ppi.decode_f64(c).unwrap()).collect();
        assert!((got[0] - (-2.9999990363330054)).abs() < 1e-12);
        assert_eq!(got[3], 0.0);
    }

    #[test]
    fn rejects_invalid_range_comments() {
        for bad in ["[10, 5, 8]", "[5, 5, 8]", "[0, 10, 1]", "[0, 10, 33]", "[0, 0, 1]", "[nan, 1, 8]", "[0, inf, 8]", "[1]", "[1,2,3,4]", "[unclosed"] {
            assert!(FloatPack::from_title(bad, false).is_err(), "{bad}");
            assert!(FloatPack::from_title(bad, true).is_err(), "{bad}");
        }
    }
}
