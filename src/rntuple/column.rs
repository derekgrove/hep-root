//! Column types and the decoding of one page's elements: little-endian, split (byte planes), zigzag, delta, bit
//! packed, half precision, truncated and quantized reals, as `RColumnElement.hxx` of ROOT 6.38 packs them.

use std::borrow::Cow;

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
            Int32 | UInt32 | Real32 | Index32 | SplitInt32 | SplitUInt32 | SplitReal32
            | SplitIndex32 => 32,
            Int64 | UInt64 | Real64 | Index64 | SplitInt64 | SplitUInt64 | SplitReal64
            | SplitIndex64 => 64,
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
        self.bit_range()
            .and_then(|(lo, hi)| (lo == hi).then_some(lo))
    }

    /// Whether the column is the index (offset) column of a collection or string.
    pub fn is_index(self) -> bool {
        matches!(
            self,
            ColumnType::Index32
                | ColumnType::Index64
                | ColumnType::SplitIndex32
                | ColumnType::SplitIndex64
        )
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
    let integer = matches!(
        column,
        Bit | Char
            | Int8
            | UInt8
            | Int16
            | UInt16
            | Int32
            | UInt32
            | Int64
            | UInt64
            | SplitInt16
            | SplitUInt16
            | SplitInt32
            | SplitUInt32
            | SplitInt64
            | SplitUInt64
    );
    let real = matches!(
        column,
        Real16
            | SplitReal16
            | Real32
            | SplitReal32
            | Real64
            | SplitReal64
            | Real32Trunc
            | Real32Quant
    );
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
    #[cfg(test)]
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
        _ => f32::from_bits(
            ((h as u32 & 0x8000) << 16) | ((exponent as u32 + 112) << 23) | (mantissa << 13),
        ),
    }
}

/// Element `i` of a little-endian bit stream of `bits`-bit elements (ROOT's `BitPacking::PackBits`).
fn bit_packed(data: &[u8], bits: u32, i: usize) -> u32 {
    let start = i * bits as usize;
    let (first, last) = (start / 8, (start + bits as usize).div_ceil(8));
    let word = data[first..last]
        .iter()
        .rev()
        .fold(0u64, |v, b| v << 8 | *b as u64);
    ((word >> (start % 8)) & ((1u64 << bits) - 1)) as u32
}

/// The `n` elements of one page of a column of type `column` and `bits` per element (`range` for `Real32Quant`)
/// from its uncompressed bytes, which hold exactly `packed_len(n, bits)` bytes. Split, zigzag and delta encodings are
/// undone within the page, as they were applied.
pub(crate) fn decode(
    column: ColumnType,
    bits: u16,
    range: Option<(f64, f64)>,
    data: &[u8],
    n: usize,
) -> std::result::Result<Elements, String> {
    use ColumnType::*;
    debug_assert_eq!(packed_len(n as u64, bits), Some(data.len() as u64));
    let width = bits as usize / 8;
    let unsplit = |i| split(data, n, width, i);
    let plain = |i| plain(data, width, i);
    Ok(match column {
        Bit => Elements::Bool((0..n).map(|i| data[i / 8] >> (i % 8) & 1 != 0).collect()),
        Byte | UInt8 | UInt16 | UInt32 | UInt64 | Index32 | Index64 => {
            Elements::Unsigned((0..n).map(plain).collect())
        }
        Char | Int8 | Int16 | Int32 | Int64 => {
            Elements::Signed((0..n).map(|i| signed(plain(i), width)).collect())
        }
        SplitUInt16 | SplitUInt32 | SplitUInt64 => {
            Elements::Unsigned((0..n).map(unsplit).collect())
        }
        SplitInt16 | SplitInt32 | SplitInt64 => {
            Elements::Signed((0..n).map(|i| zigzag(unsplit(i))).collect())
        }
        SplitIndex32 | SplitIndex64 => {
            // Delta encoded: the first element as it is, each other the difference to the one before, in the column's
            // width (wrapping as ROOT's unsigned arithmetic does).
            let mask = if width == 8 {
                u64::MAX
            } else {
                (1u64 << (8 * width)) - 1
            };
            let mut sum = 0u64;
            Elements::Unsigned(
                (0..n)
                    .map(|i| {
                        sum = if i == 0 {
                            unsplit(0)
                        } else {
                            sum.wrapping_add(unsplit(i)) & mask
                        };
                        sum
                    })
                    .collect(),
            )
        }
        Real16 => Elements::F32((0..n).map(|i| half(plain(i) as u16)).collect()),
        SplitReal16 => Elements::F32((0..n).map(|i| half(unsplit(i) as u16)).collect()),
        Real32 => Elements::F32((0..n).map(|i| f32::from_bits(plain(i) as u32)).collect()),
        SplitReal32 => Elements::F32((0..n).map(|i| f32::from_bits(unsplit(i) as u32)).collect()),
        Real64 => Elements::F64((0..n).map(|i| f64::from_bits(plain(i))).collect()),
        SplitReal64 => Elements::F64((0..n).map(|i| f64::from_bits(unsplit(i))).collect()),
        Switch => Elements::Switch(
            data.chunks_exact(12)
                .map(|c| {
                    (
                        u64::from_le_bytes(c[..8].try_into().unwrap()),
                        u32::from_le_bytes(c[8..].try_into().unwrap()),
                    )
                })
                .collect(),
        ),
        Real32Trunc => {
            // The top `bits` bits of each float (sign, exponent, leading mantissa bits), bit packed.
            let shift = 32 - bits as u32;
            Elements::F32(
                (0..n)
                    .map(|i| f32::from_bits(bit_packed(data, bits as u32, i) << shift))
                    .collect(),
            )
        }
        Real32Quant => {
            // Integers of `bits` bits mapping 0 ..= 2^bits - 1 linearly onto min ..= max (ROOT's `UnquantizeReals`),
            // multiplied then added as the source writes it. A ROOT built to fuse the two (as clang does for arm64)
            // differs in the last bits (-2.8e-17 where this gives 0).
            let (min, max) = range.ok_or("a Real32Quant column without a value range")?;
            let scale = (max - min) / ((1u64 << bits) - 1) as f64;
            Elements::F64(
                (0..n)
                    .map(|i| (bit_packed(data, bits as u32, i) as f64 * scale + min).min(max))
                    .collect(),
            )
        }
        Unknown(code) => return Err(format!("column type {code:#x}")),
    })
}

/// Zigzag encode a signed integer (inverse of [`zigzag`]).
fn zigzag_encode(v: i64) -> u64 {
    ((v as u64) << 1) ^ ((v >> 63) as u64)
}

/// Pack little-endian fixed-width words (plain, element-major).
#[cfg(test)]
fn pack_plain(values: impl ExactSizeIterator<Item = u64>, width: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * width);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes()[..width]);
    }
    out
}

/// Pack byte-plane split fixed-width words (all byte 0s, then all byte 1s, ...).
#[cfg(test)]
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
#[cfg(test)]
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
#[cfg(test)]
fn encode_integers(
    column: ColumnType,
    values: impl ExactSizeIterator<Item = i128>,
) -> std::result::Result<Vec<u8>, String> {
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
            let (width, hi) = if column == SplitIndex32 {
                (4, u32::MAX as i128)
            } else {
                (8, u64::MAX as i128)
            };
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
        other => Err(format!(
            "column type {other:?} does not accept integer values"
        )),
    }
}

/// Encode `Elements` into one uncompressed page of `column` (inverse of [`decode`] for all writable column types).
#[cfg(test)]
pub(crate) fn encode(
    column: ColumnType,
    elements: &Elements,
) -> std::result::Result<Vec<u8>, String> {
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
            other => Err(format!(
                "column type {other:?} does not accept float values"
            )),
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
            other => Err(format!(
                "column type {other:?} does not accept double values"
            )),
        },
        Elements::Switch(_) => Err(format!("column type {column:?} encoding is not supported")),
    }
}

/// Append elements as little-endian values of `kind`: integers and booleans range checked (ROOT's
/// `EnsureValidRange`), a double narrowed to a float only when its class (normal, subnormal, zero, infinite, NaN) is
/// kept (ROOT's `EnsureValidConversion`; a quantized value, already in range, is narrowed as it is).
pub(crate) fn append(
    elements: &Elements,
    column: ColumnType,
    kind: Kind,
    out: &mut Vec<u8>,
) -> std::result::Result<(), String> {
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
            return Err(format!(
                "value {v} of the column is out of range for {}",
                kind.name()
            ));
        }
        out.extend_from_slice(&(v as u64).to_le_bytes()[..kind.size()]);
        Ok(())
    };
    match (elements, kind) {
        (Elements::Switch(_), _) | (Elements::Bool(_), Kind::F32 | Kind::F64) => {
            return Err(format!(
                "a {column:?} column does not hold {} values",
                kind.name()
            ))
        }
        (Elements::Bool(v), _) => v.iter().try_for_each(|b| integer(*b as i128, out))?,
        (Elements::Signed(v), _) => v.iter().try_for_each(|x| integer(*x as i128, out))?,
        (Elements::Unsigned(v), _) => v.iter().try_for_each(|x| integer(*x as i128, out))?,
        (Elements::F32(v), Kind::F32) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        (Elements::F32(v), _) => v.iter().for_each(|x| out.extend((*x as f64).to_le_bytes())),
        (Elements::F64(v), Kind::F32) => {
            for x in v {
                let narrow = *x as f32;
                if column != ColumnType::Real32Quant && narrow.classify() != x.classify() {
                    return Err(format!(
                        "double {x:e} of the column is not a float of the same class ({narrow:e})"
                    ));
                }
                out.extend(narrow.to_le_bytes());
            }
        }
        (Elements::F64(v), _) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
    }
    Ok(())
}

/// One decoded RNTuple page stored at native element width (eliminating 8-byte widening for 1-, 2-,
/// and 4-byte numeric, boolean, char, and byte columns).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum DecodedPage {
    /// Native little-endian elements matching `kind` (`kind.size()` bytes per element).
    Native { kind: Kind, bytes: Vec<u8> },
    /// Unsigned index offsets (`Index32`, `Index64`, `SplitIndex32`, `SplitIndex64`).
    Index(Vec<u64>),
    /// Variant switch entries `(index, tag)`.
    Switch(Vec<(u64, u32)>),
}

impl DecodedPage {
    /// The decoded byte slice of a `Char` or `Byte` column page (`kind` is `I8` or `U8`).
    #[inline]
    pub(crate) fn raw_bytes(&self) -> Option<&[u8]> {
        match self {
            DecodedPage::Native {
                kind: Kind::I8 | Kind::U8,
                bytes,
            } => Some(bytes),
            _ => None,
        }
    }

    /// The decoded unsigned offsets of an index column page.
    #[inline]
    pub(crate) fn index_values(&self) -> Option<&[u64]> {
        match self {
            DecodedPage::Index(v) => Some(v),
            _ => None,
        }
    }

    /// The decoded `(index, tag)` pairs of a switch column page.
    #[inline]
    pub(crate) fn switch_values(&self) -> Option<&[(u64, u32)]> {
        match self {
            DecodedPage::Switch(v) => Some(v),
            _ => None,
        }
    }
}

/// The native [`Kind`] a non-index, non-switch column decodes to without widening.
#[inline]
pub(crate) fn native_kind(column: ColumnType) -> Option<Kind> {
    use ColumnType::*;
    Some(match column {
        Bit => Kind::Bool,
        Byte | UInt8 => Kind::U8,
        Char | Int8 => Kind::I8,
        Int16 | SplitInt16 => Kind::I16,
        UInt16 | SplitUInt16 => Kind::U16,
        Int32 | SplitInt32 => Kind::I32,
        UInt32 | SplitUInt32 => Kind::U32,
        Int64 | SplitInt64 => Kind::I64,
        UInt64 | SplitUInt64 => Kind::U64,
        Real16 | SplitReal16 | Real32 | SplitReal32 | Real32Trunc => Kind::F32,
        Real64 | SplitReal64 | Real32Quant => Kind::F64,
        Index32 | Index64 | SplitIndex32 | SplitIndex64 | Switch | Unknown(_) => return None,
    })
}

/// Unpack `n` LSB-first bits into `n` bytes (`0` or `1`) appended to `out`.
fn unpack_bits_into(data: &[u8], n: usize, out: &mut Vec<u8>) {
    let base = out.len();
    out.resize(base + n, 0);
    let dst = &mut out[base..];
    let full = n / 8;
    for (chunk, &byte) in dst[..full * 8].chunks_exact_mut(8).zip(&data[..full]) {
        chunk[0] = byte & 1;
        chunk[1] = (byte >> 1) & 1;
        chunk[2] = (byte >> 2) & 1;
        chunk[3] = (byte >> 3) & 1;
        chunk[4] = (byte >> 4) & 1;
        chunk[5] = (byte >> 5) & 1;
        chunk[6] = (byte >> 6) & 1;
        chunk[7] = (byte >> 7) & 1;
    }
    let rem = n % 8;
    if rem > 0 {
        let byte = data[full];
        for bit in 0..rem {
            dst[full * 8 + bit] = (byte >> bit) & 1;
        }
    }
}

fn unsplit2_into(data: &[u8], n: usize, out: &mut Vec<u8>) {
    let (p0, p1) = data.split_at(n);
    let base = out.len();
    out.resize(base + n * 2, 0);
    for (chunk, (&b0, &b1)) in out[base..].chunks_exact_mut(2).zip(p0.iter().zip(p1)) {
        chunk[0] = b0;
        chunk[1] = b1;
    }
}

fn unsplit4_into(data: &[u8], n: usize, out: &mut Vec<u8>) {
    let (p0, rest) = data.split_at(n);
    let (p1, rest) = rest.split_at(n);
    let (p2, p3) = rest.split_at(n);
    let base = out.len();
    out.resize(base + n * 4, 0);
    for (chunk, (((&b0, &b1), &b2), &b3)) in out[base..]
        .chunks_exact_mut(4)
        .zip(p0.iter().zip(p1).zip(p2).zip(p3))
    {
        chunk[0] = b0;
        chunk[1] = b1;
        chunk[2] = b2;
        chunk[3] = b3;
    }
}

fn unsplit8_into(data: &[u8], n: usize, out: &mut Vec<u8>) {
    let (p0, rest) = data.split_at(n);
    let (p1, rest) = rest.split_at(n);
    let (p2, rest) = rest.split_at(n);
    let (p3, rest) = rest.split_at(n);
    let (p4, rest) = rest.split_at(n);
    let (p5, rest) = rest.split_at(n);
    let (p6, p7) = rest.split_at(n);
    let base = out.len();
    out.resize(base + n * 8, 0);
    for (chunk, (((((((&b0, &b1), &b2), &b3), &b4), &b5), &b6), &b7)) in
        out[base..].chunks_exact_mut(8).zip(
            p0.iter()
                .zip(p1)
                .zip(p2)
                .zip(p3)
                .zip(p4)
                .zip(p5)
                .zip(p6)
                .zip(p7),
        )
    {
        chunk[0] = b0;
        chunk[1] = b1;
        chunk[2] = b2;
        chunk[3] = b3;
        chunk[4] = b4;
        chunk[5] = b5;
        chunk[6] = b6;
        chunk[7] = b7;
    }
}

fn unsplit_zigzag2_into(data: &[u8], n: usize, out: &mut Vec<u8>) {
    let (p0, p1) = data.split_at(n);
    let base = out.len();
    out.resize(base + n * 2, 0);
    for (chunk, (&b0, &b1)) in out[base..].chunks_exact_mut(2).zip(p0.iter().zip(p1)) {
        let u = u16::from_le_bytes([b0, b1]);
        let z = (u >> 1) ^ 0u16.wrapping_sub(u & 1);
        chunk.copy_from_slice(&z.to_le_bytes());
    }
}

fn unsplit_zigzag4_into(data: &[u8], n: usize, out: &mut Vec<u8>) {
    let (p0, rest) = data.split_at(n);
    let (p1, rest) = rest.split_at(n);
    let (p2, p3) = rest.split_at(n);
    let base = out.len();
    out.resize(base + n * 4, 0);
    for (chunk, (((&b0, &b1), &b2), &b3)) in out[base..]
        .chunks_exact_mut(4)
        .zip(p0.iter().zip(p1).zip(p2).zip(p3))
    {
        let u = u32::from_le_bytes([b0, b1, b2, b3]);
        let z = (u >> 1) ^ 0u32.wrapping_sub(u & 1);
        chunk.copy_from_slice(&z.to_le_bytes());
    }
}

fn unsplit_zigzag8_into(data: &[u8], n: usize, out: &mut Vec<u8>) {
    let (p0, rest) = data.split_at(n);
    let (p1, rest) = rest.split_at(n);
    let (p2, rest) = rest.split_at(n);
    let (p3, rest) = rest.split_at(n);
    let (p4, rest) = rest.split_at(n);
    let (p5, rest) = rest.split_at(n);
    let (p6, p7) = rest.split_at(n);
    let base = out.len();
    out.resize(base + n * 8, 0);
    for (chunk, (((((((&b0, &b1), &b2), &b3), &b4), &b5), &b6), &b7)) in
        out[base..].chunks_exact_mut(8).zip(
            p0.iter()
                .zip(p1)
                .zip(p2)
                .zip(p3)
                .zip(p4)
                .zip(p5)
                .zip(p6)
                .zip(p7),
        )
    {
        let u = u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]);
        let z = (u >> 1) ^ 0u64.wrapping_sub(u & 1);
        chunk.copy_from_slice(&z.to_le_bytes());
    }
}

fn decode_real16_into(data: &[u8], out: &mut Vec<u8>) {
    let n = data.len() / 2;
    let base = out.len();
    out.resize(base + n * 4, 0);
    for (dst, src) in out[base..].chunks_exact_mut(4).zip(data.chunks_exact(2)) {
        let h = u16::from_le_bytes([src[0], src[1]]);
        dst.copy_from_slice(&half(h).to_le_bytes());
    }
}

fn unsplit_real16_into(data: &[u8], n: usize, out: &mut Vec<u8>) {
    let (p0, p1) = data.split_at(n);
    let base = out.len();
    out.resize(base + n * 4, 0);
    for (dst, (&b0, &b1)) in out[base..].chunks_exact_mut(4).zip(p0.iter().zip(p1)) {
        let h = u16::from_le_bytes([b0, b1]);
        dst.copy_from_slice(&half(h).to_le_bytes());
    }
}

fn unsplit_delta32(data: &[u8], n: usize) -> Vec<u64> {
    let (p0, rest) = data.split_at(n);
    let (p1, rest) = rest.split_at(n);
    let (p2, p3) = rest.split_at(n);
    let mut out = Vec::with_capacity(n);
    let mut sum = 0u32;
    for (((&b0, &b1), &b2), &b3) in p0.iter().zip(p1).zip(p2).zip(p3) {
        let d = u32::from_le_bytes([b0, b1, b2, b3]);
        sum = sum.wrapping_add(d);
        out.push(sum as u64);
    }
    out
}

fn unsplit_delta64(data: &[u8], n: usize) -> Vec<u64> {
    let (p0, rest) = data.split_at(n);
    let (p1, rest) = rest.split_at(n);
    let (p2, rest) = rest.split_at(n);
    let (p3, rest) = rest.split_at(n);
    let (p4, rest) = rest.split_at(n);
    let (p5, rest) = rest.split_at(n);
    let (p6, p7) = rest.split_at(n);
    let mut out = Vec::with_capacity(n);
    let mut sum = 0u64;
    for (((((((&b0, &b1), &b2), &b3), &b4), &b5), &b6), &b7) in p0
        .iter()
        .zip(p1)
        .zip(p2)
        .zip(p3)
        .zip(p4)
        .zip(p5)
        .zip(p6)
        .zip(p7)
    {
        let d = u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]);
        sum = sum.wrapping_add(d);
        out.push(sum);
    }
    out
}

/// Decode one uncompressed page directly into native-width [`DecodedPage`] storage.
///
/// Plain fixed-width columns (`Byte`, `Char`, `Int8..UInt64`, `Real32`, `Real64`) move `data`
/// directly into `DecodedPage::Native` with zero copying or widening. Split/zigzag/bit-packed
/// columns decode in one pass straight to native width.
pub(crate) fn decode_page(
    column: ColumnType,
    bits: u16,
    range: Option<(f64, f64)>,
    data: Vec<u8>,
    n: usize,
) -> std::result::Result<DecodedPage, String> {
    use ColumnType::*;
    debug_assert_eq!(packed_len(n as u64, bits), Some(data.len() as u64));
    Ok(match column {
        // Plain fixed-width columns are already little-endian native bytes on disk: zero copy!
        Byte | UInt8 => DecodedPage::Native {
            kind: Kind::U8,
            bytes: data,
        },
        Char | Int8 => DecodedPage::Native {
            kind: Kind::I8,
            bytes: data,
        },
        Int16 => DecodedPage::Native {
            kind: Kind::I16,
            bytes: data,
        },
        UInt16 => DecodedPage::Native {
            kind: Kind::U16,
            bytes: data,
        },
        Int32 => DecodedPage::Native {
            kind: Kind::I32,
            bytes: data,
        },
        UInt32 => DecodedPage::Native {
            kind: Kind::U32,
            bytes: data,
        },
        Int64 => DecodedPage::Native {
            kind: Kind::I64,
            bytes: data,
        },
        UInt64 => DecodedPage::Native {
            kind: Kind::U64,
            bytes: data,
        },
        Real32 => DecodedPage::Native {
            kind: Kind::F32,
            bytes: data,
        },
        Real64 => DecodedPage::Native {
            kind: Kind::F64,
            bytes: data,
        },
        Bit => {
            let mut bytes = Vec::with_capacity(n);
            unpack_bits_into(&data, n, &mut bytes);
            DecodedPage::Native {
                kind: Kind::Bool,
                bytes,
            }
        }
        SplitUInt16 => {
            let mut bytes = Vec::with_capacity(n * 2);
            unsplit2_into(&data, n, &mut bytes);
            DecodedPage::Native {
                kind: Kind::U16,
                bytes,
            }
        }
        SplitUInt32 => {
            let mut bytes = Vec::with_capacity(n * 4);
            unsplit4_into(&data, n, &mut bytes);
            DecodedPage::Native {
                kind: Kind::U32,
                bytes,
            }
        }
        SplitUInt64 => {
            let mut bytes = Vec::with_capacity(n * 8);
            unsplit8_into(&data, n, &mut bytes);
            DecodedPage::Native {
                kind: Kind::U64,
                bytes,
            }
        }
        SplitInt16 => {
            let mut bytes = Vec::with_capacity(n * 2);
            unsplit_zigzag2_into(&data, n, &mut bytes);
            DecodedPage::Native {
                kind: Kind::I16,
                bytes,
            }
        }
        SplitInt32 => {
            let mut bytes = Vec::with_capacity(n * 4);
            unsplit_zigzag4_into(&data, n, &mut bytes);
            DecodedPage::Native {
                kind: Kind::I32,
                bytes,
            }
        }
        SplitInt64 => {
            let mut bytes = Vec::with_capacity(n * 8);
            unsplit_zigzag8_into(&data, n, &mut bytes);
            DecodedPage::Native {
                kind: Kind::I64,
                bytes,
            }
        }
        Real16 => {
            let mut bytes = Vec::with_capacity(n * 4);
            decode_real16_into(&data, &mut bytes);
            DecodedPage::Native {
                kind: Kind::F32,
                bytes,
            }
        }
        SplitReal16 => {
            let mut bytes = Vec::with_capacity(n * 4);
            unsplit_real16_into(&data, n, &mut bytes);
            DecodedPage::Native {
                kind: Kind::F32,
                bytes,
            }
        }
        SplitReal32 => {
            let mut bytes = Vec::with_capacity(n * 4);
            unsplit4_into(&data, n, &mut bytes);
            DecodedPage::Native {
                kind: Kind::F32,
                bytes,
            }
        }
        SplitReal64 => {
            let mut bytes = Vec::with_capacity(n * 8);
            unsplit8_into(&data, n, &mut bytes);
            DecodedPage::Native {
                kind: Kind::F64,
                bytes,
            }
        }
        Real32Trunc => {
            let shift = 32 - bits as u32;
            let mut bytes = Vec::with_capacity(n * 4);
            for i in 0..n {
                let f = f32::from_bits(bit_packed(&data, bits as u32, i) << shift);
                bytes.extend_from_slice(&f.to_le_bytes());
            }
            DecodedPage::Native {
                kind: Kind::F32,
                bytes,
            }
        }
        Real32Quant => {
            let (min, max) = range.ok_or("a Real32Quant column without a value range")?;
            let scale = (max - min) / ((1u64 << bits) - 1) as f64;
            let mut bytes = Vec::with_capacity(n * 8);
            for i in 0..n {
                let v = (bit_packed(&data, bits as u32, i) as f64 * scale + min).min(max);
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            DecodedPage::Native {
                kind: Kind::F64,
                bytes,
            }
        }
        Index32 => DecodedPage::Index(
            data.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64)
                .collect(),
        ),
        Index64 => DecodedPage::Index(
            data.chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        SplitIndex32 => DecodedPage::Index(unsplit_delta32(&data, n)),
        SplitIndex64 => DecodedPage::Index(unsplit_delta64(&data, n)),
        Switch => DecodedPage::Switch(
            data.chunks_exact(12)
                .map(|c| {
                    (
                        u64::from_le_bytes(c[..8].try_into().unwrap()),
                        u32::from_le_bytes(c[8..].try_into().unwrap()),
                    )
                })
                .collect(),
        ),
        Unknown(code) => return Err(format!("column type {code:#x}")),
    })
}

/// Decode one uncompressed page directly into little-endian output bytes of `kind` without widening.
#[allow(dead_code)]
pub(crate) fn decode_into_bytes(
    column: ColumnType,
    bits: u16,
    range: Option<(f64, f64)>,
    data: &[u8],
    n: usize,
    kind: Kind,
    out: &mut Vec<u8>,
) -> std::result::Result<(), String> {
    use ColumnType::*;
    debug_assert_eq!(packed_len(n as u64, bits), Some(data.len() as u64));
    if native_kind(column) == Some(kind) {
        match column {
            Byte | UInt8 | Char | Int8 | Int16 | UInt16 | Int32 | UInt32 | Int64 | UInt64
            | Real32 | Real64 => {
                out.extend_from_slice(data);
            }
            Bit => unpack_bits_into(data, n, out),
            SplitUInt16 => unsplit2_into(data, n, out),
            SplitUInt32 | SplitReal32 => unsplit4_into(data, n, out),
            SplitUInt64 | SplitReal64 => unsplit8_into(data, n, out),
            SplitInt16 => unsplit_zigzag2_into(data, n, out),
            SplitInt32 => unsplit_zigzag4_into(data, n, out),
            SplitInt64 => unsplit_zigzag8_into(data, n, out),
            Real16 => decode_real16_into(data, out),
            SplitReal16 => unsplit_real16_into(data, n, out),
            Real32Trunc => {
                let shift = 32 - bits as u32;
                out.reserve(n * 4);
                for i in 0..n {
                    let f = f32::from_bits(bit_packed(data, bits as u32, i) << shift);
                    out.extend_from_slice(&f.to_le_bytes());
                }
            }
            Real32Quant => {
                let (min, max) = range.ok_or("a Real32Quant column without a value range")?;
                let scale = (max - min) / ((1u64 << bits) - 1) as f64;
                out.reserve(n * 8);
                for i in 0..n {
                    let v = (bit_packed(data, bits as u32, i) as f64 * scale + min).min(max);
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Index32 | Index64 | SplitIndex32 | SplitIndex64 | Switch | Unknown(_) => unreachable!(),
        }
        return Ok(());
    }
    let page = decode_page(column, bits, range, data.to_vec(), n)?;
    append_decoded_slice(&page, column, kind, 0, n, out)
}

/// Append elements `from..to` of a [`DecodedPage`] as little-endian values of `kind`.
///
/// When the page's native width/signedness matches `kind` (the common case), copies the slice
/// directly via `extend_from_slice` with zero widening or per-element loops. Cross-width
/// conversions apply ROOT's exact `EnsureValidRange` / `EnsureValidConversion` checks.
pub(crate) fn append_decoded_slice(
    page: &DecodedPage,
    column: ColumnType,
    kind: Kind,
    from: usize,
    to: usize,
    out: &mut Vec<u8>,
) -> std::result::Result<(), String> {
    if from == to {
        return Ok(());
    }
    let DecodedPage::Native {
        kind: page_kind,
        bytes,
    } = page
    else {
        return Err(format!(
            "a {column:?} column does not hold {} values",
            kind.name()
        ));
    };
    let page_kind = *page_kind;
    if page_kind == kind {
        let w = kind.size();
        out.extend_from_slice(&bytes[from * w..to * w]);
        return Ok(());
    }
    let pw = page_kind.size();
    let src = &bytes[from * pw..to * pw];
    match (page_kind, kind) {
        (Kind::F32, Kind::F64) => {
            out.reserve((to - from) * 8);
            for c in src.chunks_exact(4) {
                let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64;
                out.extend_from_slice(&x.to_le_bytes());
            }
            Ok(())
        }
        (Kind::F64, Kind::F32) => {
            out.reserve((to - from) * 4);
            for c in src.chunks_exact(8) {
                let x = f64::from_le_bytes(c.try_into().unwrap());
                let narrow = x as f32;
                if column != ColumnType::Real32Quant && narrow.classify() != x.classify() {
                    return Err(format!(
                        "double {x:e} of the column is not a float of the same class ({narrow:e})"
                    ));
                }
                out.extend_from_slice(&narrow.to_le_bytes());
            }
            Ok(())
        }
        (Kind::F32 | Kind::F64, _) | (_, Kind::F32 | Kind::F64) => Err(format!(
            "a {column:?} column does not hold {} values",
            kind.name()
        )),
        (_, Kind::Bool) => {
            out.reserve(to - from);
            match page_kind {
                Kind::Bool | Kind::I8 | Kind::U8 => {
                    for &b in src {
                        out.push((b != 0) as u8);
                    }
                }
                Kind::I16 | Kind::U16 => {
                    for c in src.chunks_exact(2) {
                        out.push(((c[0] | c[1]) != 0) as u8);
                    }
                }
                Kind::I32 | Kind::U32 => {
                    for c in src.chunks_exact(4) {
                        out.push(((c[0] | c[1] | c[2] | c[3]) != 0) as u8);
                    }
                }
                Kind::I64 | Kind::U64 => {
                    for c in src.chunks_exact(8) {
                        out.push((u64::from_le_bytes(c.try_into().unwrap()) != 0) as u8);
                    }
                }
                Kind::F32 | Kind::F64 => unreachable!(),
            }
            Ok(())
        }
        _ => {
            let (lo, hi): (i128, i128) = match kind {
                Kind::I8 => (i8::MIN as i128, i8::MAX as i128),
                Kind::U8 => (0, u8::MAX as i128),
                Kind::I16 => (i16::MIN as i128, i16::MAX as i128),
                Kind::U16 => (0, u16::MAX as i128),
                Kind::I32 => (i32::MIN as i128, i32::MAX as i128),
                Kind::U32 => (0, u32::MAX as i128),
                Kind::I64 => (i64::MIN as i128, i64::MAX as i128),
                Kind::U64 => (0, u64::MAX as i128),
                Kind::Bool | Kind::F32 | Kind::F64 => unreachable!(),
            };
            let dst_w = kind.size();
            out.reserve((to - from) * dst_w);
            let mut emit = |v: i128| -> std::result::Result<(), String> {
                if v < lo || v > hi {
                    return Err(format!(
                        "value {v} of the column is out of range for {}",
                        kind.name()
                    ));
                }
                out.extend_from_slice(&(v as u64).to_le_bytes()[..dst_w]);
                Ok(())
            };
            match page_kind {
                Kind::Bool | Kind::U8 => src.iter().try_for_each(|&b| emit(b as i128))?,
                Kind::I8 => src.iter().try_for_each(|&b| emit(b as i8 as i128))?,
                Kind::I16 => src
                    .chunks_exact(2)
                    .try_for_each(|c| emit(i16::from_le_bytes([c[0], c[1]]) as i128))?,
                Kind::U16 => src
                    .chunks_exact(2)
                    .try_for_each(|c| emit(u16::from_le_bytes([c[0], c[1]]) as i128))?,
                Kind::I32 => src
                    .chunks_exact(4)
                    .try_for_each(|c| emit(i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i128))?,
                Kind::U32 => src
                    .chunks_exact(4)
                    .try_for_each(|c| emit(u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i128))?,
                Kind::I64 => src
                    .chunks_exact(8)
                    .try_for_each(|c| emit(i64::from_le_bytes(c.try_into().unwrap()) as i128))?,
                Kind::U64 => src
                    .chunks_exact(8)
                    .try_for_each(|c| emit(u64::from_le_bytes(c.try_into().unwrap()) as i128))?,
                Kind::F32 | Kind::F64 => unreachable!(),
            }
            Ok(())
        }
    }
}

/// Bit-pack one-byte-per-bool values (`0` = false, non-zero = true) LSB-first.
fn encode_bits_bytes(native: &[u8]) -> Vec<u8> {
    let n = native.len();
    let mut out = vec![0u8; n.div_ceil(8)];
    let full = n / 8;
    for (dst, chunk) in out[..full]
        .iter_mut()
        .zip(native[..full * 8].chunks_exact(8))
    {
        *dst = ((chunk[0] != 0) as u8)
            | (((chunk[1] != 0) as u8) << 1)
            | (((chunk[2] != 0) as u8) << 2)
            | (((chunk[3] != 0) as u8) << 3)
            | (((chunk[4] != 0) as u8) << 4)
            | (((chunk[5] != 0) as u8) << 5)
            | (((chunk[6] != 0) as u8) << 6)
            | (((chunk[7] != 0) as u8) << 7);
    }
    let rem = n % 8;
    if rem > 0 {
        let mut byte = 0u8;
        for bit in 0..rem {
            if native[full * 8 + bit] != 0 {
                byte |= 1 << bit;
            }
        }
        out[full] = byte;
    }
    out
}

fn split2(native: &[u8]) -> Vec<u8> {
    let n = native.len() / 2;
    let mut out = vec![0u8; native.len()];
    let (p0, p1) = out.split_at_mut(n);
    for (chunk, (d0, d1)) in native.chunks_exact(2).zip(p0.iter_mut().zip(p1)) {
        *d0 = chunk[0];
        *d1 = chunk[1];
    }
    out
}

fn split4(native: &[u8]) -> Vec<u8> {
    let n = native.len() / 4;
    let mut out = vec![0u8; native.len()];
    let (p0, rest) = out.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, p3) = rest.split_at_mut(n);
    for (chunk, (((d0, d1), d2), d3)) in native
        .chunks_exact(4)
        .zip(p0.iter_mut().zip(p1).zip(p2).zip(p3))
    {
        *d0 = chunk[0];
        *d1 = chunk[1];
        *d2 = chunk[2];
        *d3 = chunk[3];
    }
    out
}

fn split8(native: &[u8]) -> Vec<u8> {
    let n = native.len() / 8;
    let mut out = vec![0u8; native.len()];
    let (p0, rest) = out.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, rest) = rest.split_at_mut(n);
    let (p3, rest) = rest.split_at_mut(n);
    let (p4, rest) = rest.split_at_mut(n);
    let (p5, rest) = rest.split_at_mut(n);
    let (p6, p7) = rest.split_at_mut(n);
    for (chunk, (((((((d0, d1), d2), d3), d4), d5), d6), d7)) in native.chunks_exact(8).zip(
        p0.iter_mut()
            .zip(p1)
            .zip(p2)
            .zip(p3)
            .zip(p4)
            .zip(p5)
            .zip(p6)
            .zip(p7),
    ) {
        *d0 = chunk[0];
        *d1 = chunk[1];
        *d2 = chunk[2];
        *d3 = chunk[3];
        *d4 = chunk[4];
        *d5 = chunk[5];
        *d6 = chunk[6];
        *d7 = chunk[7];
    }
    out
}

fn split_zigzag2(native: &[u8]) -> Vec<u8> {
    let n = native.len() / 2;
    let mut out = vec![0u8; native.len()];
    let (p0, p1) = out.split_at_mut(n);
    for (chunk, (d0, d1)) in native.chunks_exact(2).zip(p0.iter_mut().zip(p1)) {
        let v = i16::from_le_bytes([chunk[0], chunk[1]]);
        let z = (((v as u16) << 1) ^ ((v >> 15) as u16)).to_le_bytes();
        *d0 = z[0];
        *d1 = z[1];
    }
    out
}

fn split_zigzag4(native: &[u8]) -> Vec<u8> {
    let n = native.len() / 4;
    let mut out = vec![0u8; native.len()];
    let (p0, rest) = out.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, p3) = rest.split_at_mut(n);
    for (chunk, (((d0, d1), d2), d3)) in native
        .chunks_exact(4)
        .zip(p0.iter_mut().zip(p1).zip(p2).zip(p3))
    {
        let v = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let z = (((v as u32) << 1) ^ ((v >> 31) as u32)).to_le_bytes();
        *d0 = z[0];
        *d1 = z[1];
        *d2 = z[2];
        *d3 = z[3];
    }
    out
}

fn split_zigzag8(native: &[u8]) -> Vec<u8> {
    let n = native.len() / 8;
    let mut out = vec![0u8; native.len()];
    let (p0, rest) = out.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, rest) = rest.split_at_mut(n);
    let (p3, rest) = rest.split_at_mut(n);
    let (p4, rest) = rest.split_at_mut(n);
    let (p5, rest) = rest.split_at_mut(n);
    let (p6, p7) = rest.split_at_mut(n);
    for (chunk, (((((((d0, d1), d2), d3), d4), d5), d6), d7)) in native.chunks_exact(8).zip(
        p0.iter_mut()
            .zip(p1)
            .zip(p2)
            .zip(p3)
            .zip(p4)
            .zip(p5)
            .zip(p6)
            .zip(p7),
    ) {
        let v = i64::from_le_bytes(chunk.try_into().unwrap());
        let z = zigzag_encode(v).to_le_bytes();
        *d0 = z[0];
        *d1 = z[1];
        *d2 = z[2];
        *d3 = z[3];
        *d4 = z[4];
        *d5 = z[5];
        *d6 = z[6];
        *d7 = z[7];
    }
    out
}

fn split_delta32(native: &[u8]) -> Vec<u8> {
    let n = native.len() / 4;
    let mut out = vec![0u8; native.len()];
    let (p0, rest) = out.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, p3) = rest.split_at_mut(n);
    let mut prev = 0u32;
    for (chunk, (((d0, d1), d2), d3)) in native
        .chunks_exact(4)
        .zip(p0.iter_mut().zip(p1).zip(p2).zip(p3))
    {
        let cur = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let b = cur.wrapping_sub(prev).to_le_bytes();
        prev = cur;
        *d0 = b[0];
        *d1 = b[1];
        *d2 = b[2];
        *d3 = b[3];
    }
    out
}

fn split_delta64(native: &[u8]) -> Vec<u8> {
    let n = native.len() / 8;
    let mut out = vec![0u8; native.len()];
    let (p0, rest) = out.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, rest) = rest.split_at_mut(n);
    let (p3, rest) = rest.split_at_mut(n);
    let (p4, rest) = rest.split_at_mut(n);
    let (p5, rest) = rest.split_at_mut(n);
    let (p6, p7) = rest.split_at_mut(n);
    let mut prev = 0u64;
    for (chunk, (((((((d0, d1), d2), d3), d4), d5), d6), d7)) in native.chunks_exact(8).zip(
        p0.iter_mut()
            .zip(p1)
            .zip(p2)
            .zip(p3)
            .zip(p4)
            .zip(p5)
            .zip(p6)
            .zip(p7),
    ) {
        let cur = u64::from_le_bytes(chunk.try_into().unwrap());
        let b = cur.wrapping_sub(prev).to_le_bytes();
        prev = cur;
        *d0 = b[0];
        *d1 = b[1];
        *d2 = b[2];
        *d3 = b[3];
        *d4 = b[4];
        *d5 = b[5];
        *d6 = b[6];
        *d7 = b[7];
    }
    out
}

/// Encode native little-endian bytes of `column` into one uncompressed page without 8-byte widening.
///
/// For plain fixed-width columns (`Byte`, `Char`, `Int8..UInt64`, `Real32`, `Real64`, `Index32`,
/// `Index64`), returns `Cow::Borrowed(native)` with zero allocation or copying.
pub(crate) fn encode_native<'a>(
    column: ColumnType,
    native: &'a [u8],
    n: usize,
) -> std::result::Result<Cow<'a, [u8]>, String> {
    use ColumnType::*;
    match column {
        Bit => {
            debug_assert_eq!(native.len(), n);
            Ok(Cow::Owned(encode_bits_bytes(native)))
        }
        Byte | Char | Int8 | UInt8 | Int16 | UInt16 | Int32 | UInt32 | Int64 | UInt64 | Real32
        | Real64 | Index32 | Index64 => {
            debug_assert_eq!(
                native.len(),
                n * (column.fixed_bits().unwrap() as usize / 8)
            );
            Ok(Cow::Borrowed(native))
        }
        SplitUInt16 => {
            debug_assert_eq!(native.len(), n * 2);
            Ok(Cow::Owned(split2(native)))
        }
        SplitUInt32 | SplitReal32 => {
            debug_assert_eq!(native.len(), n * 4);
            Ok(Cow::Owned(split4(native)))
        }
        SplitUInt64 | SplitReal64 => {
            debug_assert_eq!(native.len(), n * 8);
            Ok(Cow::Owned(split8(native)))
        }
        SplitInt16 => {
            debug_assert_eq!(native.len(), n * 2);
            Ok(Cow::Owned(split_zigzag2(native)))
        }
        SplitInt32 => {
            debug_assert_eq!(native.len(), n * 4);
            Ok(Cow::Owned(split_zigzag4(native)))
        }
        SplitInt64 => {
            debug_assert_eq!(native.len(), n * 8);
            Ok(Cow::Owned(split_zigzag8(native)))
        }
        SplitIndex32 => {
            debug_assert_eq!(native.len(), n * 4);
            Ok(Cow::Owned(split_delta32(native)))
        }
        SplitIndex64 => {
            debug_assert_eq!(native.len(), n * 8);
            Ok(Cow::Owned(split_delta64(native)))
        }
        other => Err(format!(
            "column type {other:?} native encoding is not supported"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn le(values: &[u64], width: usize) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| v.to_le_bytes()[..width].to_vec())
            .collect()
    }

    fn split_bytes(values: &[u64], width: usize) -> Vec<u8> {
        (0..width)
            .flat_map(|b| values.iter().map(move |v| (v >> (8 * b)) as u8))
            .collect()
    }

    #[test]
    fn integers_plain_split_zigzag_and_delta() {
        let d = |c, bits, data: &[u8], n| decode(c, bits, None, data, n).unwrap();
        assert_eq!(
            d(ColumnType::Int16, 16, &le(&[0xFFFE, 5], 2), 2),
            Elements::Signed(vec![-2, 5])
        );
        assert_eq!(
            d(ColumnType::UInt32, 32, &le(&[0xFFFF_FFFE, 5], 4), 2),
            Elements::Unsigned(vec![0xFFFF_FFFE, 5])
        );
        // Split: [0x0102, 0x0304] is stored as the low bytes 02 04 then the high bytes 01 03.
        assert_eq!(
            d(ColumnType::SplitUInt16, 16, &[0x02, 0x04, 0x01, 0x03], 2),
            Elements::Unsigned(vec![0x0102, 0x0304])
        );
        // Zigzag: 0, -1, 1, -2, 2 are 0, 1, 2, 3, 4.
        assert_eq!(
            d(
                ColumnType::SplitInt32,
                32,
                &split_bytes(&[0, 1, 2, 3, 4], 4),
                5
            ),
            Elements::Signed(vec![0, -1, 1, -2, 2])
        );
        assert_eq!(
            d(ColumnType::SplitInt64, 64, &split_bytes(&[u64::MAX], 8), 1),
            Elements::Signed(vec![i64::MIN])
        );
        // Delta: offsets 3, 3, 10 are stored as 3, 0, 7; a 32-bit column wraps at 2^32.
        assert_eq!(
            d(ColumnType::SplitIndex64, 64, &split_bytes(&[3, 0, 7], 8), 3),
            Elements::Unsigned(vec![3, 3, 10])
        );
        assert_eq!(
            d(
                ColumnType::SplitIndex32,
                32,
                &split_bytes(&[0xFFFF_FFFF, 2], 4),
                2
            ),
            Elements::Unsigned(vec![0xFFFF_FFFF, 1])
        );
        assert_eq!(
            d(ColumnType::Char, 8, &[0x41, 0xFF], 2),
            Elements::Signed(vec![65, -1])
        );
        // Bits, least significant first: 0b0000_0101, then 0b1 for the ninth.
        assert_eq!(
            d(ColumnType::Bit, 1, &[0x05, 0x01], 9),
            Elements::Bool(vec![
                true, false, true, false, false, false, false, false, true
            ])
        );
        assert_eq!(
            d(
                ColumnType::Switch,
                96,
                &[7, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0],
                1
            ),
            Elements::Switch(vec![(7, 2)])
        );
    }

    #[test]
    fn reals_half_truncated_and_quantized() {
        // Half precision: 1.0, -2.0, the smallest subnormal 2^-24, the largest 65504, infinity.
        let halves = [0x3C00u64, 0xC000, 0x0001, 0x7BFF, 0x7C00];
        let want = vec![1.0, -2.0, 2f32.powi(-24), 65504.0, f32::INFINITY];
        assert_eq!(
            decode(ColumnType::Real16, 16, None, &le(&halves, 2), 5).unwrap(),
            Elements::F32(want.clone())
        );
        assert_eq!(
            decode(
                ColumnType::SplitReal16,
                16,
                None,
                &split_bytes(&halves, 2),
                5
            )
            .unwrap(),
            Elements::F32(want)
        );
        assert!(half(0x7E00).is_nan());
        // Truncated to 12 bits: the sign, the exponent and the top 3 mantissa bits of each float, packed.
        let floats = [1.75f32, -3.0, 0.15625];
        let mut stream = 0u64;
        for (i, f) in floats.iter().enumerate() {
            stream |= ((f.to_bits() >> 20) as u64) << (12 * i);
        }
        let data = &stream.to_le_bytes()[..5];
        let expected: Vec<f32> = floats
            .iter()
            .map(|f| f32::from_bits(f.to_bits() & 0xFFF0_0000))
            .collect();
        assert_eq!(
            decode(ColumnType::Real32Trunc, 12, None, data, 3).unwrap(),
            Elements::F32(expected)
        );
        // Quantized to 3 bits over [-1, 6]: 0..7 are -1, 0, ..., 6; then to 1 bit: min and max.
        let q: u64 = (0..8).fold(0, |s, i| s | (i as u64) << (3 * i));
        let values = decode(
            ColumnType::Real32Quant,
            3,
            Some((-1.0, 6.0)),
            &q.to_le_bytes()[..3],
            8,
        )
        .unwrap();
        assert_eq!(
            values,
            Elements::F64((0..8).map(|i| i as f64 - 1.0).collect())
        );
        assert_eq!(
            decode(ColumnType::Real32Quant, 1, Some((0.5, 2.0)), &[0b10], 2).unwrap(),
            Elements::F64(vec![0.5, 2.0])
        );
        assert!(decode(ColumnType::Real32Quant, 1, None, &[0], 1).is_err());
    }

    #[test]
    fn values_are_range_checked_into_the_field_type() {
        let mut out = Vec::new();
        append(
            &Elements::Signed(vec![-1, 127]),
            ColumnType::Int64,
            Kind::I8,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, [0xFF, 0x7F]);
        assert!(append(
            &Elements::Signed(vec![128]),
            ColumnType::Int64,
            Kind::I8,
            &mut out
        )
        .is_err());
        assert!(append(
            &Elements::Signed(vec![-1]),
            ColumnType::Int8,
            Kind::U64,
            &mut out
        )
        .is_err());
        assert!(append(
            &Elements::Unsigned(vec![u64::MAX]),
            ColumnType::UInt64,
            Kind::I64,
            &mut out
        )
        .is_err());
        out.clear();
        append(
            &Elements::Signed(vec![0, -5]),
            ColumnType::Int32,
            Kind::Bool,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, [0, 1]);
        out.clear();
        append(
            &Elements::F64(vec![0.5]),
            ColumnType::Real64,
            Kind::F32,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, 0.5f32.to_le_bytes());
        for x in [1e300, 1e-300] {
            assert!(
                append(
                    &Elements::F64(vec![x]),
                    ColumnType::Real64,
                    Kind::F32,
                    &mut out
                )
                .is_err(),
                "{x}"
            );
        }
        assert!(
            compatible(Kind::F32, false, ColumnType::Real64)
                && !compatible(Kind::F32, false, ColumnType::Int32)
        );
        assert!(
            compatible(Kind::I32, false, ColumnType::Bit)
                && !compatible(Kind::U8, true, ColumnType::UInt8)
        );
    }

    #[test]
    fn every_writable_column_type_roundtrips_encode_decode() {
        use ColumnType::*;
        let check = |ct: ColumnType, elems: Elements| {
            assert!(is_writable(ct), "{ct:?} should be writable");
            assert_eq!(
                ColumnType::from_code(ct.code()),
                ct,
                "{ct:?} code roundtrip"
            );
            let bits = ct.fixed_bits().unwrap();
            let encoded = encode(ct, &elems).unwrap_or_else(|e| panic!("{ct:?}: {e}"));
            assert_eq!(
                encoded.len() as u64,
                packed_len(elems.len() as u64, bits).unwrap()
            );
            let decoded = decode(ct, bits, None, &encoded, elems.len()).unwrap();
            assert_eq!(decoded, elems, "{ct:?} roundtrip mismatch");
        };
        for n in [0usize, 1, 7, 8, 9, 17] {
            check(
                Bit,
                Elements::Bool((0..n).map(|i| i % 3 == 0 || i == n - 1).collect()),
            );
        }
        check(Byte, Elements::Unsigned(vec![0, 1, 127, 128, 255]));
        check(Char, Elements::Signed(vec![-128, -1, 0, 65, 127]));
        check(Int8, Elements::Signed(vec![-128, -1, 0, 1, 127]));
        check(UInt8, Elements::Unsigned(vec![0, 1, 200, 255]));
        check(
            Int16,
            Elements::Signed(vec![i16::MIN as i64, -1, 0, 1, i16::MAX as i64]),
        );
        check(
            SplitInt16,
            Elements::Signed(vec![i16::MIN as i64, -1, 0, 1, i16::MAX as i64]),
        );
        check(
            UInt16,
            Elements::Unsigned(vec![0, 1, 0x1234, u16::MAX as u64]),
        );
        check(
            SplitUInt16,
            Elements::Unsigned(vec![0, 1, 0x1234, u16::MAX as u64]),
        );
        check(
            Int32,
            Elements::Signed(vec![i32::MIN as i64, -1000, 0, 1000, i32::MAX as i64]),
        );
        check(
            SplitInt32,
            Elements::Signed(vec![i32::MIN as i64, -1000, 0, 1000, i32::MAX as i64]),
        );
        check(
            UInt32,
            Elements::Unsigned(vec![0, 1, 0xDEAD_BEEF, u32::MAX as u64]),
        );
        check(
            SplitUInt32,
            Elements::Unsigned(vec![0, 1, 0xDEAD_BEEF, u32::MAX as u64]),
        );
        check(
            Int64,
            Elements::Signed(vec![i64::MIN, -(1 << 40), -1, 0, 1, 1 << 40, i64::MAX]),
        );
        check(
            SplitInt64,
            Elements::Signed(vec![i64::MIN, -(1 << 40), -1, 0, 1, 1 << 40, i64::MAX]),
        );
        check(UInt64, Elements::Unsigned(vec![0, 1, 1 << 63, u64::MAX]));
        check(
            SplitUInt64,
            Elements::Unsigned(vec![0, 1, 1 << 63, u64::MAX]),
        );
        check(
            Index32,
            Elements::Unsigned(vec![0, 3, 3, 10, u32::MAX as u64]),
        );
        check(
            SplitIndex32,
            Elements::Unsigned(vec![0, 3, 3, 10, u32::MAX as u64]),
        );
        check(Index64, Elements::Unsigned(vec![0, 3, 3, 10, 1u64 << 40]));
        check(
            SplitIndex64,
            Elements::Unsigned(vec![0, 3, 3, 10, 1u64 << 40]),
        );
        for ct in [Real32, SplitReal32] {
            let vals = vec![
                -0.0f32,
                0.0,
                1.5,
                -42.25,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
            ];
            let encoded = encode(ct, &Elements::F32(vals.clone())).unwrap();
            let Elements::F32(got) = decode(ct, 32, None, &encoded, vals.len()).unwrap() else {
                panic!("f32")
            };
            for (a, b) in vals.iter().zip(&got) {
                assert_eq!(a.to_bits(), b.to_bits(), "{ct:?}");
            }
        }
        for ct in [Real64, SplitReal64] {
            let vals = vec![
                -0.0f64,
                0.0,
                std::f64::consts::PI,
                -1e100,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ];
            let encoded = encode(ct, &Elements::F64(vals.clone())).unwrap();
            let Elements::F64(got) = decode(ct, 64, None, &encoded, vals.len()).unwrap() else {
                panic!("f64")
            };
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

    #[test]
    fn p5_native_decode_and_encode_match_elements_bit_for_bit() {
        use ColumnType::*;
        let all_kinds = [
            Kind::Bool,
            Kind::I8,
            Kind::U8,
            Kind::I16,
            Kind::U16,
            Kind::I32,
            Kind::U32,
            Kind::I64,
            Kind::U64,
            Kind::F32,
            Kind::F64,
        ];

        // Verify decode_page + append_decoded_slice + decode_into_bytes match decode + append
        // across every column type and every compatible target Kind (including partial slices & errors).
        let check_decode =
            |ct: ColumnType, bits: u16, range: Option<(f64, f64)>, raw: &[u8], n: usize| {
                let ref_elems = decode(ct, bits, range, raw, n).unwrap();
                let native_page = decode_page(ct, bits, range, raw.to_vec(), n).unwrap();
                match &ref_elems {
                    Elements::Switch(sw) => {
                        assert_eq!(native_page.switch_values(), Some(sw.as_slice()), "{ct:?}");
                        return;
                    }
                    Elements::Unsigned(idx) if ct.is_index() => {
                        assert_eq!(native_page.index_values(), Some(idx.as_slice()), "{ct:?}");
                        return;
                    }
                    _ => {}
                }
                for &kind in &all_kinds {
                    let is_byte = ct == Byte && kind == Kind::U8;
                    if !compatible(kind, is_byte, ct) {
                        continue;
                    }
                    let mut ref_bytes = Vec::new();
                    let ref_res = append(&ref_elems, ct, kind, &mut ref_bytes);

                    let mut fast_bytes = Vec::new();
                    let fast_res =
                        append_decoded_slice(&native_page, ct, kind, 0, n, &mut fast_bytes);

                    let mut direct_bytes = Vec::new();
                    let direct_res =
                        decode_into_bytes(ct, bits, range, raw, n, kind, &mut direct_bytes);

                    assert_eq!(
                        ref_res.is_ok(),
                        fast_res.is_ok(),
                        "{ct:?} -> {kind:?} ok mismatch"
                    );
                    assert_eq!(
                        ref_res.is_ok(),
                        direct_res.is_ok(),
                        "{ct:?} -> {kind:?} direct ok mismatch"
                    );
                    if ref_res.is_ok() {
                        assert_eq!(
                            fast_bytes, ref_bytes,
                            "{ct:?} -> {kind:?} fast bytes mismatch"
                        );
                        assert_eq!(
                            direct_bytes, ref_bytes,
                            "{ct:?} -> {kind:?} direct bytes mismatch"
                        );
                        // Also test partial slices.
                        if n >= 3 {
                            let (lo, hi) = (1, n - 1);
                            let mut part_ref = Vec::new();
                            append(&ref_elems.slice(lo, hi), ct, kind, &mut part_ref).unwrap();
                            let mut part_fast = Vec::new();
                            append_decoded_slice(&native_page, ct, kind, lo, hi, &mut part_fast)
                                .unwrap();
                            assert_eq!(part_fast, part_ref, "{ct:?} -> {kind:?} slice {lo}..{hi}");
                        }
                    }
                }
            };

        // Test every writable type (both encode_native == encode and decode_page == decode).
        let check_writable = |ct: ColumnType, elems: Elements, native_bytes: Vec<u8>| {
            let bits = ct.fixed_bits().unwrap();
            let n = elems.len();
            let enc_ref = encode(ct, &elems).unwrap();
            let enc_fast = encode_native(ct, &native_bytes, n).unwrap();
            assert_eq!(
                enc_fast.as_ref(),
                enc_ref.as_slice(),
                "{ct:?} encode_native != encode"
            );
            check_decode(ct, bits, None, &enc_ref, n);
        };

        for n in [0usize, 1, 7, 8, 9, 16, 17, 65] {
            let bools: Vec<bool> = (0..n)
                .map(|i| i % 3 == 0 || i == n.saturating_sub(1))
                .collect();
            let native: Vec<u8> = bools.iter().map(|&b| b as u8).collect();
            check_writable(Bit, Elements::Bool(bools), native);
        }
        check_writable(
            Byte,
            Elements::Unsigned(vec![0, 1, 127, 128, 255]),
            vec![0, 1, 127, 128, 255],
        );
        check_writable(
            Char,
            Elements::Signed(vec![-128, -1, 0, 65, 127]),
            vec![0x80, 0xFF, 0, 65, 127],
        );
        check_writable(
            Int8,
            Elements::Signed(vec![-128, -1, 0, 1, 127]),
            vec![0x80, 0xFF, 0, 1, 127],
        );
        check_writable(
            UInt8,
            Elements::Unsigned(vec![0, 1, 128, 255]),
            vec![0, 1, 128, 255],
        );
        for ct in [Int16, SplitInt16] {
            let vals = [i16::MIN, -1000, -1, 0, 1, 1000, i16::MAX];
            let native: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            check_writable(
                ct,
                Elements::Signed(vals.iter().map(|&v| v as i64).collect()),
                native,
            );
        }
        for ct in [UInt16, SplitUInt16] {
            let vals = [0u16, 1, 0x1234, 0x8000, u16::MAX];
            let native: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            check_writable(
                ct,
                Elements::Unsigned(vals.iter().map(|&v| v as u64).collect()),
                native,
            );
        }
        for ct in [Int32, SplitInt32] {
            let vals = [i32::MIN, -100_000, -1, 0, 1, 100_000, i32::MAX];
            let native: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            check_writable(
                ct,
                Elements::Signed(vals.iter().map(|&v| v as i64).collect()),
                native,
            );
        }
        for ct in [UInt32, SplitUInt32] {
            let vals = [0u32, 1, 0xDEAD_BEEF, 0x8000_0000, u32::MAX];
            let native: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            check_writable(
                ct,
                Elements::Unsigned(vals.iter().map(|&v| v as u64).collect()),
                native,
            );
        }
        for ct in [Int64, SplitInt64] {
            let vals = [i64::MIN, -(1i64 << 45), -1, 0, 1, 1i64 << 45, i64::MAX];
            let native: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            check_writable(ct, Elements::Signed(vals.to_vec()), native);
        }
        for ct in [UInt64, SplitUInt64] {
            let vals = [0u64, 1, 1u64 << 63, u64::MAX];
            let native: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            check_writable(ct, Elements::Unsigned(vals.to_vec()), native);
        }
        for ct in [Index32, SplitIndex32] {
            let vals = [0u32, 3, 3, 10, 100_000, u32::MAX];
            let native: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            check_writable(
                ct,
                Elements::Unsigned(vals.iter().map(|&v| v as u64).collect()),
                native,
            );
        }
        for ct in [Index64, SplitIndex64] {
            let vals = [0u64, 3, 3, 10, 1u64 << 40, u64::MAX];
            let native: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            check_writable(ct, Elements::Unsigned(vals.to_vec()), native);
        }
        for ct in [Real32, SplitReal32] {
            let vals = [
                -0.0f32,
                0.0,
                1.5,
                -42.25,
                f32::MIN_POSITIVE,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
            ];
            let native: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            check_writable(ct, Elements::F32(vals.to_vec()), native);
        }
        for ct in [Real64, SplitReal64] {
            let vals = [
                -0.0f64,
                0.0,
                std::f64::consts::PI,
                -1e100,
                1e300,
                1e-300,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ];
            let native: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            check_writable(ct, Elements::F64(vals.to_vec()), native);
        }

        // Read-only column types: Real16, SplitReal16, Real32Trunc, Real32Quant, Switch, SplitIndex32 wrap.
        let halves = [0x3C00u64, 0xC000, 0x0001, 0x7BFF, 0x7C00, 0x7E00];
        check_decode(Real16, 16, None, &le(&halves, 2), halves.len());
        check_decode(
            SplitReal16,
            16,
            None,
            &split_bytes(&halves, 2),
            halves.len(),
        );
        let floats = [1.75f32, -3.0, 0.15625, 42.5];
        let mut stream = 0u64;
        for (i, f) in floats.iter().enumerate() {
            stream |= ((f.to_bits() >> 20) as u64) << (12 * i);
        }
        check_decode(
            Real32Trunc,
            12,
            None,
            &stream.to_le_bytes()[..6],
            floats.len(),
        );
        let q: u64 = (0..8).fold(0, |s, i| s | (i as u64) << (3 * i));
        check_decode(Real32Quant, 3, Some((-1.0, 6.0)), &q.to_le_bytes()[..3], 8);
        check_decode(Switch, 96, None, &[7, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0], 1);
        check_decode(
            SplitIndex32,
            32,
            None,
            &split_bytes(&[0xFFFF_FFFF, 2], 4),
            2,
        );
    }
}
