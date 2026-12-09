//! Column types and the decoding of one page's elements: little-endian, split (byte planes), zigzag, delta, bit
//! packed, half precision, truncated and quantized reals, as `RColumnElement.hxx` of ROOT 6.38 packs them.

use crate::columns::Kind;

/// The type of a column's elements on disk (the format's column type codes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ColumnType {
    Bit,
    Byte,
    Char,
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Real16,
    Real32,
    Real64,
    Index32,
    Index64,
    Switch,
    SplitInt16,
    SplitUInt16,
    SplitInt32,
    SplitUInt32,
    SplitInt64,
    SplitUInt64,
    SplitReal16,
    SplitReal32,
    SplitReal64,
    SplitIndex32,
    SplitIndex64,
    Real32Trunc,
    Real32Quant,
    /// A code this format version does not define; the fields that use it are not read.
    Unknown(u16),
}

impl ColumnType {
    pub fn from_code(code: u16) -> ColumnType {
        use ColumnType::*;
        match code {
            0x00 => Bit,
            0x01 => Byte,
            0x02 => Char,
            0x03 => Int8,
            0x04 => UInt8,
            0x05 => Int16,
            0x06 => UInt16,
            0x07 => Int32,
            0x08 => UInt32,
            0x09 => Int64,
            0x0A => UInt64,
            0x0B => Real16,
            0x0C => Real32,
            0x0D => Real64,
            0x0E => Index32,
            0x0F => Index64,
            0x10 => Switch,
            0x11 => SplitInt16,
            0x12 => SplitUInt16,
            0x13 => SplitInt32,
            0x14 => SplitUInt32,
            0x15 => SplitInt64,
            0x16 => SplitUInt64,
            0x17 => SplitReal16,
            0x18 => SplitReal32,
            0x19 => SplitReal64,
            0x1A => SplitIndex32,
            0x1B => SplitIndex64,
            0x1C => Real32Trunc,
            0x1D => Real32Quant,
            other => Unknown(other),
        }
    }

    /// Bits per element on disk: fixed by the type, or for `Real32Trunc` (10 to 31) and `Real32Quant` (1 to 32) the
    /// range allowed. `None` for an unknown type.
    pub fn bit_range(self) -> Option<(u16, u16)> {
        use ColumnType::*;
        let bits = match self {
            Bit => 1,
            Byte | Char | Int8 | UInt8 => 8,
            Int16 | UInt16 | Real16 | SplitInt16 | SplitUInt16 | SplitReal16 => 16,
            Int32 | UInt32 | Real32 | Index32 | SplitInt32 | SplitUInt32 | SplitReal32 | SplitIndex32 => 32,
            Int64 | UInt64 | Real64 | Index64 | SplitInt64 | SplitUInt64 | SplitReal64 | SplitIndex64 => 64,
            Switch => 96,
            Real32Trunc => return Some((10, 31)),
            Real32Quant => return Some((1, 32)),
            Unknown(_) => return None,
        };
        Some((bits, bits))
    }

    /// The on-disk column type code (inverse of [`ColumnType::from_code`]).
    pub fn code(self) -> u16 {
        use ColumnType::*;
        match self {
            Bit => 0x00,
            Byte => 0x01,
            Char => 0x02,
            Int8 => 0x03,
            UInt8 => 0x04,
            Int16 => 0x05,
            UInt16 => 0x06,
            Int32 => 0x07,
            UInt32 => 0x08,
            Int64 => 0x09,
            UInt64 => 0x0A,
            Real16 => 0x0B,
            Real32 => 0x0C,
            Real64 => 0x0D,
            Index32 => 0x0E,
            Index64 => 0x0F,
            Switch => 0x10,
            SplitInt16 => 0x11,
            SplitUInt16 => 0x12,
            SplitInt32 => 0x13,
            SplitUInt32 => 0x14,
            SplitInt64 => 0x15,
            SplitUInt64 => 0x16,
            SplitReal16 => 0x17,
            SplitReal32 => 0x18,
            SplitReal64 => 0x19,
            SplitIndex32 => 0x1A,
            SplitIndex64 => 0x1B,
            Real32Trunc => 0x1C,
            Real32Quant => 0x1D,
            Unknown(other) => other,
        }
    }

    /// Bits per element on disk for fixed-width column types (`None` for variable-width or unknown types).
    pub(crate) fn fixed_bits(self) -> Option<u16> {
        self.bit_range().and_then(|(lo, hi)| (lo == hi).then_some(lo))
    }

    /// Whether the column is the index (offset) column of a collection or string.
    pub fn is_index(self) -> bool {
        matches!(self, ColumnType::Index32 | ColumnType::Index64 | ColumnType::SplitIndex32 | ColumnType::SplitIndex64)
    }
}

/// Whether the Format 1.0 writer supports encoding pages of `column`.
pub(crate) fn is_writable(column: ColumnType) -> bool {
    use ColumnType::*;
    matches!(
        column,
        Bit | Byte
            | Char
            | Int8
            | UInt8
            | Int16
            | UInt16
            | Int32
            | UInt32
            | Int64
            | UInt64
            | Real32
            | Real64
            | Index32
            | Index64
            | SplitInt16
            | SplitUInt16
            | SplitInt32
            | SplitUInt32
            | SplitInt64
            | SplitUInt64
            | SplitReal32
            | SplitReal64
            | SplitIndex32
            | SplitIndex64
    )
}

/// Whether a field of `kind` is read from a column of `column`: the combinations of the specification's table of
/// fundamental types (written, `W`, or read only, `R`). `std::byte` reads only `Byte` columns (`byte` is true).
pub(crate) fn compatible(kind: Kind, byte: bool, column: ColumnType) -> bool {
    use ColumnType::*;
    let integer = matches!(column, Bit | Char | Int8 | UInt8 | Int16 | UInt16 | Int32 | UInt32 | Int64 | UInt64 | SplitInt16 | SplitUInt16 | SplitInt32 | SplitUInt32 | SplitInt64 | SplitUInt64);
    let real = matches!(column, Real16 | SplitReal16 | Real32 | SplitReal32 | Real64 | SplitReal64 | Real32Trunc | Real32Quant);
    match kind {
        _ if byte => column == Byte,
        Kind::F32 | Kind::F64 => real,
        _ => integer,
    }
}

/// One page's elements, decoded to the column's own type.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Elements {
    Bool(Vec<bool>),
    Signed(Vec<i64>),
    Unsigned(Vec<u64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    /// `(index, tag)` of a variant's switch column.
    Switch(Vec<(u64, u32)>),
}

impl Elements {
    pub(crate) fn len(&self) -> usize {
        match self {
            Elements::Bool(v) => v.len(),
            Elements::Signed(v) => v.len(),
            Elements::Unsigned(v) => v.len(),
            Elements::F32(v) => v.len(),
            Elements::F64(v) => v.len(),
            Elements::Switch(v) => v.len(),
        }
    }

    /// Elements `from..to`.
    pub(crate) fn slice(&self, from: usize, to: usize) -> Elements {
        match self {
            Elements::Bool(v) => Elements::Bool(v[from..to].to_vec()),
            Elements::Signed(v) => Elements::Signed(v[from..to].to_vec()),
            Elements::Unsigned(v) => Elements::Unsigned(v[from..to].to_vec()),
            Elements::F32(v) => Elements::F32(v[from..to].to_vec()),
            Elements::F64(v) => Elements::F64(v[from..to].to_vec()),
            Elements::Switch(v) => Elements::Switch(v[from..to].to_vec()),
        }
    }

    /// Append `other`, of the same variant.
    pub(crate) fn extend(&mut self, other: Elements) {
        match (self, other) {
            (Elements::Bool(a), Elements::Bool(b)) => a.extend(b),
            (Elements::Signed(a), Elements::Signed(b)) => a.extend(b),
            (Elements::Unsigned(a), Elements::Unsigned(b)) => a.extend(b),
            (Elements::F32(a), Elements::F32(b)) => a.extend(b),
            (Elements::F64(a), Elements::F64(b)) => a.extend(b),
            (Elements::Switch(a), Elements::Switch(b)) => a.extend(b),
            _ => unreachable!("pages of one column decode to one variant"),
        }
    }

    /// `n` logical zero elements of the variant `decode` produces for `column` (`false`, `0`, `0.0`,
    /// or `(0, 0)`), allocated directly in decoded space without a packed temporary buffer.
    ///
    /// Matches ROOT 6.38.04 semantics for deferred columns, including `Real32Quant` (which reads as
    /// logical `0.0` before its first element, rather than unquantizing zero bits to `min`).
    pub(crate) fn zeros(column: ColumnType, n: usize) -> std::result::Result<Elements, String> {
        use ColumnType::*;
        Ok(match column {
            Bit => Elements::Bool(vec![false; n]),
            Byte | UInt8 | UInt16 | UInt32 | UInt64 | Index32 | Index64 | SplitUInt16 | SplitUInt32 | SplitUInt64 | SplitIndex32 | SplitIndex64 => {
                Elements::Unsigned(vec![0; n])
            }
            Char | Int8 | Int16 | Int32 | Int64 | SplitInt16 | SplitInt32 | SplitInt64 => Elements::Signed(vec![0; n]),
            Real16 | SplitReal16 | Real32 | SplitReal32 | Real32Trunc => Elements::F32(vec![0.0; n]),
            Real64 | SplitReal64 | Real32Quant => Elements::F64(vec![0.0; n]),
            Switch => Elements::Switch(vec![(0, 0); n]),
            Unknown(code) => return Err(format!("column type {code:#x}")),
        })
    }

    /// The elements as unsigned integers (an index column's offsets).
    pub(crate) fn unsigned(&self) -> Option<&[u64]> {
        match self {
            Elements::Unsigned(v) => Some(v),
            _ => None,
        }
    }
}

/// Bytes `n` elements of `bits` take on disk.
pub(crate) fn packed_len(n: u64, bits: u16) -> Option<u64> {
    n.checked_mul(bits as u64)?.checked_add(7).map(|b| b / 8)
}

/// Element `i` of `n` of `width` bytes, after undoing the split encoding (all first bytes, then all second bytes, ...),
/// as a little-endian integer.
fn split(data: &[u8], n: usize, width: usize, i: usize) -> u64 {
    (0..width).fold(0u64, |v, b| v | (data[b * n + i] as u64) << (8 * b))
}

fn plain(data: &[u8], width: usize, i: usize) -> u64 {
    (0..width).fold(0u64, |v, b| v | (data[i * width + b] as u64) << (8 * b))
}

/// Sign-extend the low `width` bytes of `v`.
fn signed(v: u64, width: usize) -> i64 {
    let shift = 64 - 8 * width as u32;
    ((v << shift) as i64) >> shift
}

fn zigzag(v: u64) -> i64 {
    (v >> 1) as i64 ^ -((v & 1) as i64)
}

/// IEEE-754 half precision to single precision (exact).
pub(crate) fn half(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let (exponent, mantissa) = ((h >> 10) & 0x1F, (h & 0x3FF) as u32);
    match exponent {
        0 => sign * mantissa as f32 * (1.0 / 16_777_216.0),
        0x1F => f32::from_bits(((h as u32 & 0x8000) << 16) | 0x7F80_0000 | (mantissa << 13)),
        _ => f32::from_bits(((h as u32 & 0x8000) << 16) | ((exponent as u32 + 112) << 23) | (mantissa << 13)),
    }
}

/// Element `i` of a little-endian bit stream of `bits`-bit elements (ROOT's `BitPacking::PackBits`).
fn bit_packed(data: &[u8], bits: u32, i: usize) -> u32 {
    let start = i * bits as usize;
    let (first, last) = (start / 8, (start + bits as usize).div_ceil(8));
    let word = data[first..last].iter().rev().fold(0u64, |v, b| v << 8 | *b as u64);
    ((word >> (start % 8)) & ((1u64 << bits) - 1)) as u32
}

/// The `n` elements of one page of a column of type `column` and `bits` per element (`range` for `Real32Quant`)
/// from its uncompressed bytes, which hold exactly `packed_len(n, bits)` bytes. Split, zigzag and delta encodings are
/// undone within the page, as they were applied.
pub(crate) fn decode(column: ColumnType, bits: u16, range: Option<(f64, f64)>, data: &[u8], n: usize) -> std::result::Result<Elements, String> {
    use ColumnType::*;
    debug_assert_eq!(packed_len(n as u64, bits), Some(data.len() as u64));
    let width = bits as usize / 8;
    let unsplit = |i| split(data, n, width, i);
    let plain = |i| plain(data, width, i);
    Ok(match column {
        Bit => Elements::Bool((0..n).map(|i| data[i / 8] >> (i % 8) & 1 != 0).collect()),
        Byte | UInt8 | UInt16 | UInt32 | UInt64 | Index32 | Index64 => Elements::Unsigned((0..n).map(plain).collect()),
        Char | Int8 | Int16 | Int32 | Int64 => Elements::Signed((0..n).map(|i| signed(plain(i), width)).collect()),
        SplitUInt16 | SplitUInt32 | SplitUInt64 => Elements::Unsigned((0..n).map(unsplit).collect()),
        SplitInt16 | SplitInt32 | SplitInt64 => Elements::Signed((0..n).map(|i| zigzag(unsplit(i))).collect()),
        SplitIndex32 | SplitIndex64 => {
            // Delta encoded: the first element as it is, each other the difference to the one before, in the column's
            // width (wrapping as ROOT's unsigned arithmetic does).
            let mask = if width == 8 { u64::MAX } else { (1u64 << (8 * width)) - 1 };
            let mut sum = 0u64;
            Elements::Unsigned((0..n).map(|i| { sum = if i == 0 { unsplit(0) } else { sum.wrapping_add(unsplit(i)) & mask }; sum }).collect())
        }
        Real16 => Elements::F32((0..n).map(|i| half(plain(i) as u16)).collect()),
        SplitReal16 => Elements::F32((0..n).map(|i| half(unsplit(i) as u16)).collect()),
        Real32 => Elements::F32((0..n).map(|i| f32::from_bits(plain(i) as u32)).collect()),
        SplitReal32 => Elements::F32((0..n).map(|i| f32::from_bits(unsplit(i) as u32)).collect()),
        Real64 => Elements::F64((0..n).map(|i| f64::from_bits(plain(i))).collect()),
        SplitReal64 => Elements::F64((0..n).map(|i| f64::from_bits(unsplit(i))).collect()),
        Switch => Elements::Switch(data.chunks_exact(12).map(|c| (u64::from_le_bytes(c[..8].try_into().unwrap()), u32::from_le_bytes(c[8..].try_into().unwrap()))).collect()),
        Real32Trunc => {
            // The top `bits` bits of each float (sign, exponent, leading mantissa bits), bit packed.
            let shift = 32 - bits as u32;
            Elements::F32((0..n).map(|i| f32::from_bits(bit_packed(data, bits as u32, i) << shift)).collect())
        }
        Real32Quant => {
            // Integers of `bits` bits mapping 0 ..= 2^bits - 1 linearly onto min ..= max (ROOT's `UnquantizeReals`),
            // multiplied then added as the source writes it. A ROOT built to fuse the two (as clang does for arm64)
            // differs in the last bits (-2.8e-17 where this gives 0).
            let (min, max) = range.ok_or("a Real32Quant column without a value range")?;
            let scale = (max - min) / ((1u64 << bits) - 1) as f64;
            Elements::F64((0..n).map(|i| (bit_packed(data, bits as u32, i) as f64 * scale + min).min(max)).collect())
        }
        Unknown(code) => return Err(format!("column type {code:#x}")),
    })
}

/// Zigzag encode a signed integer (inverse of [`zigzag`]).
fn zigzag_encode(v: i64) -> u64 {
    ((v as u64) << 1) ^ ((v >> 63) as u64)
}

/// Pack little-endian fixed-width words (plain, element-major).
fn pack_plain(values: impl ExactSizeIterator<Item = u64>, width: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * width);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes()[..width]);
    }
    out
}

/// Pack byte-plane split fixed-width words (all byte 0s, then all byte 1s, ...).
fn pack_split(words: &[u64], width: usize) -> Vec<u8> {
    let n = words.len();
    let mut out = vec![0u8; n * width];
    for b in 0..width {
        let shift = 8 * b;
        let plane = &mut out[b * n..(b + 1) * n];
        for (dst, &w) in plane.iter_mut().zip(words) {
            *dst = (w >> shift) as u8;
        }
    }
    out
}

/// Bit-pack booleans LSB-first (inverse of `ColumnType::Bit` decoding).
pub(crate) fn encode_bits(values: &[bool]) -> Vec<u8> {
    let mut out = vec![0u8; values.len().div_ceil(8)];
    for (i, &b) in values.iter().enumerate() {
        if b {
            out[i / 8] |= 1 << (i % 8);
        }
    }
    out
}

/// Encode integer values (`i128` range checked) into any writable integer/bit/byte/char/index column type.
fn encode_integers(column: ColumnType, values: impl ExactSizeIterator<Item = i128>) -> std::result::Result<Vec<u8>, String> {
    use ColumnType::*;
    let check_range = |v: i128, lo: i128, hi: i128| -> std::result::Result<(), String> {
        if v < lo || v > hi {
            return Err(format!("value {v} is out of range for {column:?} column"));
        }
        Ok(())
    };
    let n = values.len();
    match column {
        Bit => {
            let mut out = vec![0u8; n.div_ceil(8)];
            for (i, v) in values.enumerate() {
                check_range(v, 0, 1)?;
                if v != 0 {
                    out[i / 8] |= 1 << (i % 8);
                }
            }
            Ok(out)
        }
        Byte | UInt8 => {
            let mut out = Vec::with_capacity(n);
            for v in values {
                check_range(v, 0, u8::MAX as i128)?;
                out.push(v as u8);
            }
            Ok(out)
        }
        Char | Int8 => {
            let mut out = Vec::with_capacity(n);
            for v in values {
                check_range(v, i8::MIN as i128, i8::MAX as i128)?;
                out.push(v as i8 as u8);
            }
            Ok(out)
        }
        Int16 | Int32 | Int64 => {
            let (width, lo, hi) = match column {
                Int16 => (2, i16::MIN as i128, i16::MAX as i128),
                Int32 => (4, i32::MIN as i128, i32::MAX as i128),
                _ => (8, i64::MIN as i128, i64::MAX as i128),
            };
            let mut out = Vec::with_capacity(n * width);
            for v in values {
                check_range(v, lo, hi)?;
                out.extend_from_slice(&(v as i64).to_le_bytes()[..width]);
            }
            Ok(out)
        }
        UInt16 | UInt32 | UInt64 | Index32 | Index64 => {
            let (width, hi) = match column {
                UInt16 => (2, u16::MAX as i128),
                UInt32 | Index32 => (4, u32::MAX as i128),
                _ => (8, u64::MAX as i128),
            };
            let mut out = Vec::with_capacity(n * width);
            for v in values {
                check_range(v, 0, hi)?;
                out.extend_from_slice(&(v as u64).to_le_bytes()[..width]);
            }
            Ok(out)
        }
        SplitInt16 | SplitInt32 | SplitInt64 => {
            let (width, lo, hi) = match column {
                SplitInt16 => (2, i16::MIN as i128, i16::MAX as i128),
                SplitInt32 => (4, i32::MIN as i128, i32::MAX as i128),
                _ => (8, i64::MIN as i128, i64::MAX as i128),
            };
            let mut words = Vec::with_capacity(n);
            for v in values {
                check_range(v, lo, hi)?;
                words.push(zigzag_encode(v as i64));
            }
            Ok(pack_split(&words, width))
        }
        SplitUInt16 | SplitUInt32 | SplitUInt64 => {
            let (width, hi) = match column {
                SplitUInt16 => (2, u16::MAX as i128),
                SplitUInt32 => (4, u32::MAX as i128),
                _ => (8, u64::MAX as i128),
            };
            let mut words = Vec::with_capacity(n);
            for v in values {
                check_range(v, 0, hi)?;
                words.push(v as u64);
            }
            Ok(pack_split(&words, width))
        }
        SplitIndex32 | SplitIndex64 => {
            let (width, hi) = if column == SplitIndex32 { (4, u32::MAX as i128) } else { (8, u64::MAX as i128) };
            let mut words = Vec::with_capacity(n);
            let mut prev = 0u64;
            for (i, v) in values.enumerate() {
                check_range(v, 0, hi)?;
                let cur = v as u64;
                let delta = if i == 0 { cur } else { cur.wrapping_sub(prev) };
                prev = cur;
                words.push(delta);
            }
            Ok(pack_split(&words, width))
        }
        other => Err(format!("column type {other:?} does not accept integer values")),
    }
}

/// Encode `Elements` into one uncompressed page of `column` (inverse of [`decode`] for all writable column types).
pub(crate) fn encode(column: ColumnType, elements: &Elements) -> std::result::Result<Vec<u8>, String> {
    use ColumnType::*;
    match elements {
        Elements::Bool(v) => {
            if column == Bit {
                Ok(encode_bits(v))
            } else {
                encode_integers(column, v.iter().map(|&b| b as i128))
            }
        }
        Elements::Signed(v) => encode_integers(column, v.iter().map(|&x| x as i128)),
        Elements::Unsigned(v) => encode_integers(column, v.iter().map(|&x| x as i128)),
        Elements::F32(v) => match column {
            Real32 => Ok(pack_plain(v.iter().map(|x| x.to_bits() as u64), 4)),
            SplitReal32 => {
                let words: Vec<u64> = v.iter().map(|x| x.to_bits() as u64).collect();
                Ok(pack_split(&words, 4))
            }
            Real64 => Ok(pack_plain(v.iter().map(|&x| (x as f64).to_bits()), 8)),
            SplitReal64 => {
                let words: Vec<u64> = v.iter().map(|&x| (x as f64).to_bits()).collect();
                Ok(pack_split(&words, 8))
            }
            other => Err(format!("column type {other:?} does not accept float values")),
        },
        Elements::F64(v) => match column {
            Real64 => Ok(pack_plain(v.iter().map(|x| x.to_bits()), 8)),
            SplitReal64 => {
                let words: Vec<u64> = v.iter().map(|x| x.to_bits()).collect();
                Ok(pack_split(&words, 8))
            }
            Real32 | SplitReal32 => {
                let mut words = Vec::with_capacity(v.len());
                for &x in v {
                    let narrow = x as f32;
                    if narrow.classify() != x.classify() {
                        return Err(format!("double {x:e} cannot be narrowed to float without changing its class ({narrow:e})"));
                    }
                    words.push(narrow.to_bits() as u64);
                }
                if column == Real32 {
                    Ok(pack_plain(words.into_iter(), 4))
                } else {
                    Ok(pack_split(&words, 4))
                }
            }
            other => Err(format!("column type {other:?} does not accept double values")),
        },
        Elements::Switch(_) => Err(format!("column type {column:?} encoding is not supported")),
    }
}

/// Append elements as little-endian values of `kind`: integers and booleans range checked (ROOT's
/// `EnsureValidRange`), a double narrowed to a float only when its class (normal, subnormal, zero, infinite, NaN) is
/// kept (ROOT's `EnsureValidConversion`; a quantized value, already in range, is narrowed as it is).
pub(crate) fn append(elements: &Elements, column: ColumnType, kind: Kind, out: &mut Vec<u8>) -> std::result::Result<(), String> {
    let range = |kind: Kind| -> (i128, i128) {
        match kind {
            Kind::Bool => (0, 1),
            Kind::I8 => (i8::MIN as i128, i8::MAX as i128),
            Kind::U8 => (0, u8::MAX as i128),
            Kind::I16 => (i16::MIN as i128, i16::MAX as i128),
            Kind::U16 => (0, u16::MAX as i128),
            Kind::I32 => (i32::MIN as i128, i32::MAX as i128),
            Kind::U32 => (0, u32::MAX as i128),
            Kind::I64 => (i64::MIN as i128, i64::MAX as i128),
            Kind::U64 | Kind::F32 | Kind::F64 => (0, u64::MAX as i128),
        }
    };
    let integer = |v: i128, out: &mut Vec<u8>| -> std::result::Result<(), String> {
        if kind == Kind::Bool {
            out.push((v != 0) as u8);
            return Ok(());
        }
        let (lo, hi) = range(kind);
        if v < lo || v > hi {
            return Err(format!("value {v} of the column is out of range for {}", kind.name()));
        }
        out.extend_from_slice(&(v as u64).to_le_bytes()[..kind.size()]);
        Ok(())
    };
    match (elements, kind) {
        (Elements::Switch(_), _) | (Elements::Bool(_), Kind::F32 | Kind::F64) => return Err(format!("a {column:?} column does not hold {} values", kind.name())),
        (Elements::Bool(v), _) => v.iter().try_for_each(|b| integer(*b as i128, out))?,
        (Elements::Signed(v), _) => v.iter().try_for_each(|x| integer(*x as i128, out))?,
        (Elements::Unsigned(v), _) => v.iter().try_for_each(|x| integer(*x as i128, out))?,
        (Elements::F32(v), Kind::F32) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        (Elements::F32(v), _) => v.iter().for_each(|x| out.extend((*x as f64).to_le_bytes())),
        (Elements::F64(v), Kind::F32) => {
            for x in v {
                let narrow = *x as f32;
                if column != ColumnType::Real32Quant && narrow.classify() != x.classify() {
                    return Err(format!("double {x:e} of the column is not a float of the same class ({narrow:e})"));
                }
                out.extend(narrow.to_le_bytes());
            }
        }
        (Elements::F64(v), _) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn le(values: &[u64], width: usize) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()[..width].to_vec()).collect()
    }

    fn split_bytes(values: &[u64], width: usize) -> Vec<u8> {
        (0..width).flat_map(|b| values.iter().map(move |v| (v >> (8 * b)) as u8)).collect()
    }

    #[test]
    fn integers_plain_split_zigzag_and_delta() {
        let d = |c, bits, data: &[u8], n| decode(c, bits, None, data, n).unwrap();
        assert_eq!(d(ColumnType::Int16, 16, &le(&[0xFFFE, 5], 2), 2), Elements::Signed(vec![-2, 5]));
        assert_eq!(d(ColumnType::UInt32, 32, &le(&[0xFFFF_FFFE, 5], 4), 2), Elements::Unsigned(vec![0xFFFF_FFFE, 5]));
        // Split: [0x0102, 0x0304] is stored as the low bytes 02 04 then the high bytes 01 03.
        assert_eq!(d(ColumnType::SplitUInt16, 16, &[0x02, 0x04, 0x01, 0x03], 2), Elements::Unsigned(vec![0x0102, 0x0304]));
        // Zigzag: 0, -1, 1, -2, 2 are 0, 1, 2, 3, 4.
        assert_eq!(d(ColumnType::SplitInt32, 32, &split_bytes(&[0, 1, 2, 3, 4], 4), 5), Elements::Signed(vec![0, -1, 1, -2, 2]));
        assert_eq!(d(ColumnType::SplitInt64, 64, &split_bytes(&[u64::MAX], 8), 1), Elements::Signed(vec![i64::MIN]));
        // Delta: offsets 3, 3, 10 are stored as 3, 0, 7; a 32-bit column wraps at 2^32.
        assert_eq!(d(ColumnType::SplitIndex64, 64, &split_bytes(&[3, 0, 7], 8), 3), Elements::Unsigned(vec![3, 3, 10]));
        assert_eq!(d(ColumnType::SplitIndex32, 32, &split_bytes(&[0xFFFF_FFFF, 2], 4), 2), Elements::Unsigned(vec![0xFFFF_FFFF, 1]));
        assert_eq!(d(ColumnType::Char, 8, &[0x41, 0xFF], 2), Elements::Signed(vec![65, -1]));
        // Bits, least significant first: 0b0000_0101, then 0b1 for the ninth.
        assert_eq!(d(ColumnType::Bit, 1, &[0x05, 0x01], 9), Elements::Bool(vec![true, false, true, false, false, false, false, false, true]));
        assert_eq!(d(ColumnType::Switch, 96, &[7, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0], 1), Elements::Switch(vec![(7, 2)]));
    }

    #[test]
    fn reals_half_truncated_and_quantized() {
        // Half precision: 1.0, -2.0, the smallest subnormal 2^-24, the largest 65504, infinity.
        let halves = [0x3C00u64, 0xC000, 0x0001, 0x7BFF, 0x7C00];
        let want = vec![1.0, -2.0, 2f32.powi(-24), 65504.0, f32::INFINITY];
        assert_eq!(decode(ColumnType::Real16, 16, None, &le(&halves, 2), 5).unwrap(), Elements::F32(want.clone()));
        assert_eq!(decode(ColumnType::SplitReal16, 16, None, &split_bytes(&halves, 2), 5).unwrap(), Elements::F32(want));
        assert!(half(0x7E00).is_nan());
        // Truncated to 12 bits: the sign, the exponent and the top 3 mantissa bits of each float, packed.
        let floats = [1.75f32, -3.0, 0.15625];
        let mut stream = 0u64;
        for (i, f) in floats.iter().enumerate() {
            stream |= ((f.to_bits() >> 20) as u64) << (12 * i);
        }
        let data = &stream.to_le_bytes()[..5];
        let expected: Vec<f32> = floats.iter().map(|f| f32::from_bits(f.to_bits() & 0xFFF0_0000)).collect();
        assert_eq!(decode(ColumnType::Real32Trunc, 12, None, data, 3).unwrap(), Elements::F32(expected));
        // Quantized to 3 bits over [-1, 6]: 0..7 are -1, 0, ..., 6; then to 1 bit: min and max.
        let q: u64 = (0..8).fold(0, |s, i| s | (i as u64) << (3 * i));
        let values = decode(ColumnType::Real32Quant, 3, Some((-1.0, 6.0)), &q.to_le_bytes()[..3], 8).unwrap();
        assert_eq!(values, Elements::F64((0..8).map(|i| i as f64 - 1.0).collect()));
        assert_eq!(decode(ColumnType::Real32Quant, 1, Some((0.5, 2.0)), &[0b10], 2).unwrap(), Elements::F64(vec![0.5, 2.0]));
        assert!(decode(ColumnType::Real32Quant, 1, None, &[0], 1).is_err());
    }

    #[test]
    fn values_are_range_checked_into_the_field_type() {
        let mut out = Vec::new();
        append(&Elements::Signed(vec![-1, 127]), ColumnType::Int64, Kind::I8, &mut out).unwrap();
        assert_eq!(out, [0xFF, 0x7F]);
        assert!(append(&Elements::Signed(vec![128]), ColumnType::Int64, Kind::I8, &mut out).is_err());
        assert!(append(&Elements::Signed(vec![-1]), ColumnType::Int8, Kind::U64, &mut out).is_err());
        assert!(append(&Elements::Unsigned(vec![u64::MAX]), ColumnType::UInt64, Kind::I64, &mut out).is_err());
        out.clear();
        append(&Elements::Signed(vec![0, -5]), ColumnType::Int32, Kind::Bool, &mut out).unwrap();
        assert_eq!(out, [0, 1]);
        out.clear();
        append(&Elements::F64(vec![0.5]), ColumnType::Real64, Kind::F32, &mut out).unwrap();
        assert_eq!(out, 0.5f32.to_le_bytes());
        for x in [1e300, 1e-300] {
            assert!(append(&Elements::F64(vec![x]), ColumnType::Real64, Kind::F32, &mut out).is_err(), "{x}");
        }
        assert!(compatible(Kind::F32, false, ColumnType::Real64) && !compatible(Kind::F32, false, ColumnType::Int32));
        assert!(compatible(Kind::I32, false, ColumnType::Bit) && !compatible(Kind::U8, true, ColumnType::UInt8));
    }

    #[test]
    fn every_writable_column_type_roundtrips_encode_decode() {
        use ColumnType::*;
        let check = |ct: ColumnType, elems: Elements| {
            assert!(is_writable(ct), "{ct:?} should be writable");
            assert_eq!(ColumnType::from_code(ct.code()), ct, "{ct:?} code roundtrip");
            let bits = ct.fixed_bits().unwrap();
            let encoded = encode(ct, &elems).unwrap_or_else(|e| panic!("{ct:?}: {e}"));
            assert_eq!(encoded.len() as u64, packed_len(elems.len() as u64, bits).unwrap());
            let decoded = decode(ct, bits, None, &encoded, elems.len()).unwrap();
            assert_eq!(decoded, elems, "{ct:?} roundtrip mismatch");
        };
        for n in [0usize, 1, 7, 8, 9, 17] {
            check(Bit, Elements::Bool((0..n).map(|i| i % 3 == 0 || i == n - 1).collect()));
        }
        check(Byte, Elements::Unsigned(vec![0, 1, 127, 128, 255]));
        check(Char, Elements::Signed(vec![-128, -1, 0, 65, 127]));
        check(Int8, Elements::Signed(vec![-128, -1, 0, 1, 127]));
        check(UInt8, Elements::Unsigned(vec![0, 1, 200, 255]));
        check(Int16, Elements::Signed(vec![i16::MIN as i64, -1, 0, 1, i16::MAX as i64]));
        check(SplitInt16, Elements::Signed(vec![i16::MIN as i64, -1, 0, 1, i16::MAX as i64]));
        check(UInt16, Elements::Unsigned(vec![0, 1, 0x1234, u16::MAX as u64]));
        check(SplitUInt16, Elements::Unsigned(vec![0, 1, 0x1234, u16::MAX as u64]));
        check(Int32, Elements::Signed(vec![i32::MIN as i64, -1000, 0, 1000, i32::MAX as i64]));
        check(SplitInt32, Elements::Signed(vec![i32::MIN as i64, -1000, 0, 1000, i32::MAX as i64]));
        check(UInt32, Elements::Unsigned(vec![0, 1, 0xDEAD_BEEF, u32::MAX as u64]));
        check(SplitUInt32, Elements::Unsigned(vec![0, 1, 0xDEAD_BEEF, u32::MAX as u64]));
        check(Int64, Elements::Signed(vec![i64::MIN, -(1 << 40), -1, 0, 1, 1 << 40, i64::MAX]));
        check(SplitInt64, Elements::Signed(vec![i64::MIN, -(1 << 40), -1, 0, 1, 1 << 40, i64::MAX]));
        check(UInt64, Elements::Unsigned(vec![0, 1, 1 << 63, u64::MAX]));
        check(SplitUInt64, Elements::Unsigned(vec![0, 1, 1 << 63, u64::MAX]));
        check(Index32, Elements::Unsigned(vec![0, 3, 3, 10, u32::MAX as u64]));
        check(SplitIndex32, Elements::Unsigned(vec![0, 3, 3, 10, u32::MAX as u64]));
        check(Index64, Elements::Unsigned(vec![0, 3, 3, 10, 1u64 << 40]));
        check(SplitIndex64, Elements::Unsigned(vec![0, 3, 3, 10, 1u64 << 40]));
        for ct in [Real32, SplitReal32] {
            let vals = vec![-0.0f32, 0.0, 1.5, -42.25, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
            let encoded = encode(ct, &Elements::F32(vals.clone())).unwrap();
            let Elements::F32(got) = decode(ct, 32, None, &encoded, vals.len()).unwrap() else { panic!("f32") };
            for (a, b) in vals.iter().zip(&got) {
                assert_eq!(a.to_bits(), b.to_bits(), "{ct:?}");
            }
        }
        for ct in [Real64, SplitReal64] {
            let vals = vec![-0.0f64, 0.0, std::f64::consts::PI, -1e100, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
            let encoded = encode(ct, &Elements::F64(vals.clone())).unwrap();
            let Elements::F64(got) = decode(ct, 64, None, &encoded, vals.len()).unwrap() else { panic!("f64") };
            for (a, b) in vals.iter().zip(&got) {
                assert_eq!(a.to_bits(), b.to_bits(), "{ct:?}");
            }
        }
        // Out-of-range checks.
        assert!(encode(Bit, &Elements::Signed(vec![0, 1])).is_ok());
        assert!(encode(Bit, &Elements::Signed(vec![5])).is_err());
        assert!(encode(Bit, &Elements::Signed(vec![-1])).is_err());
        assert!(encode(Bit, &Elements::Unsigned(vec![2])).is_err());
        assert!(encode(Index32, &Elements::Unsigned(vec![u32::MAX as u64 + 1])).is_err());
        assert!(encode(SplitIndex32, &Elements::Unsigned(vec![u32::MAX as u64 + 1])).is_err());
        assert!(encode(UInt16, &Elements::Signed(vec![-1])).is_err());
        assert!(encode(Int16, &Elements::Signed(vec![i16::MAX as i64 + 1])).is_err());
        assert!(encode(Real32, &Elements::F64(vec![1e300])).is_err());
    }
}
