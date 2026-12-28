//! An element at a time codec of every column type, which the tests hold the one of [`super`] against.

use super::*;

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

/// Decode one uncompressed page into little-endian output bytes of `kind`.
pub(crate) fn decode_into_bytes(
    column: ColumnType,
    bits: u16,
    range: Option<(f64, f64)>,
    data: &[u8],
    n: usize,
    kind: Kind,
    out: &mut Vec<u8>,
) -> std::result::Result<(), String> {
    let page = decode_page(column, bits, range, data.to_vec(), n)?;
    append_decoded_slice(&page, column, kind, 0, n, out)
}
