//! Column types and the packing of one page's elements: little-endian, split (byte planes), zigzag, delta, bit
//! packed, half precision, truncated and quantized reals, as `RColumnElement.hxx` of ROOT 6.38 packs them.

#[cfg(test)]
mod reference;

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

/// The column types this format version defines, by their code on disk.
const BY_CODE: [ColumnType; 30] = {
    use ColumnType::*;
    [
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
    ]
};

impl ColumnType {
    pub fn from_code(code: u16) -> ColumnType {
        let known = BY_CODE.get(code as usize).copied();
        known.unwrap_or(ColumnType::Unknown(code))
    }

    /// The on-disk column type code (inverse of [`ColumnType::from_code`]).
    pub fn code(self) -> u16 {
        match self {
            ColumnType::Unknown(code) => code,
            known => BY_CODE
                .iter()
                .position(|&column| column == known)
                .expect("every known type has a code") as u16,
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
    !matches!(
        column,
        Real16 | SplitReal16 | Real32Trunc | Real32Quant | Switch | Unknown(_)
    )
}

/// Whether a field of `kind` is read from a column of `column`: the combinations of the specification's table of
/// fundamental types (written, `W`, or read only, `R`). `std::byte` reads only `Byte` columns (`byte` is true).
pub(crate) fn compatible(kind: Kind, byte: bool, column: ColumnType) -> bool {
    let is_real = |kind| matches!(kind, Kind::F32 | Kind::F64);
    match native_kind(column) {
        _ if byte || column == ColumnType::Byte => byte && column == ColumnType::Byte,
        Some(native) => is_real(native) == is_real(kind),
        None => false,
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

/// The least and the greatest value of an integer or boolean `kind`; `None` for `float` and `double`.
pub(crate) fn integer_range(kind: Kind) -> Option<(i128, i128)> {
    Some(match kind {
        Kind::Bool => (0, 1),
        Kind::I8 => (i8::MIN.into(), i8::MAX.into()),
        Kind::U8 => (0, u8::MAX.into()),
        Kind::I16 => (i16::MIN.into(), i16::MAX.into()),
        Kind::U16 => (0, u16::MAX.into()),
        Kind::I32 => (i32::MIN.into(), i32::MAX.into()),
        Kind::U32 => (0, u32::MAX.into()),
        Kind::I64 => (i64::MIN.into(), i64::MAX.into()),
        Kind::U64 => (0, u64::MAX.into()),
        Kind::F32 | Kind::F64 => return None,
    })
}

/// Pass each of `bytes`' little-endian values of an integer or boolean `kind` to `visit`, up to the first error.
pub(crate) fn try_each_integer<E>(
    kind: Kind,
    bytes: &[u8],
    mut visit: impl FnMut(i128) -> Result<(), E>,
) -> Result<(), E> {
    macro_rules! each {
        ($integer:ty) => {
            bytes
                .chunks_exact(size_of::<$integer>())
                .map(|b| <$integer>::from_le_bytes(b.try_into().expect("a whole element")))
                .try_for_each(|value| visit(value.into()))
        };
    }
    match kind {
        Kind::Bool | Kind::U8 => each!(u8),
        Kind::I8 => each!(i8),
        Kind::I16 => each!(i16),
        Kind::U16 => each!(u16),
        Kind::I32 => each!(i32),
        Kind::U32 => each!(u32),
        Kind::I64 => each!(i64),
        Kind::U64 => each!(u64),
        Kind::F32 | Kind::F64 => unreachable!("{kind:?} is not an integer"),
    }
}

/// Bytes `n` elements of `bits` take on disk.
pub(crate) fn packed_len(n: u64, bits: u16) -> Option<u64> {
    n.checked_mul(bits as u64)?.checked_add(7).map(|b| b / 8)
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

/// Half precision numbers as single precision ones.
fn halves(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0; data.len() * 2];
    for (float, bits) in out.chunks_exact_mut(4).zip(data.chunks_exact(2)) {
        float.copy_from_slice(&half(u16::from_le_bytes([bits[0], bits[1]])).to_le_bytes());
    }
    out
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

/// Unpack `n` LSB-first bits into `n` bytes (`0` or `1`).
fn unpack_bits(data: &[u8], n: usize) -> Vec<u8> {
    let unpack = |byte: &u8| -> [u8; 8] {
        let byte = *byte;
        std::array::from_fn(|bit| byte >> bit & 1)
    };
    let mut out = Vec::with_capacity(data.len() * 8);
    out.extend(data.iter().flat_map(unpack));
    out.truncate(n);
    out
}

/// Bit-pack one-byte-per-bool values (`0` = false, non-zero = true) LSB-first.
fn pack_bits(native: &[u8]) -> Vec<u8> {
    let pack =
        |values: &[u8; 8]| (0..8).fold(0, |byte, bit| byte | u8::from(values[bit] != 0) << bit);
    let whole = native.chunks_exact(8);
    let rest = whole.remainder();
    let mut last = [0; 8];
    last[..rest.len()].copy_from_slice(rest);
    let mut out: Vec<u8> = whole
        .map(|values| pack(values.try_into().expect("8 values")))
        .collect();
    if !rest.is_empty() {
        out.push(pack(&last));
    }
    out
}

/// The elements of `WIDTH` bytes of a split page, which holds all their first bytes, then all their second bytes, and
/// so on.
fn unsplit<const WIDTH: usize>(data: &[u8]) -> Vec<u8> {
    let n = data.len() / WIDTH;
    let planes: [&[u8]; WIDTH] = std::array::from_fn(|byte| &data[byte * n..][..n]);
    let mut out = vec![0; n * WIDTH];
    for (i, element) in out.chunks_exact_mut(WIDTH).enumerate() {
        for (byte, plane) in element.iter_mut().zip(planes) {
            *byte = plane[i];
        }
    }
    out
}

/// Split elements of `WIDTH` bytes into byte planes (inverse of [`unsplit`]).
fn split<const WIDTH: usize>(native: &[u8]) -> Vec<u8> {
    let n = native.len() / WIDTH;
    let mut out = vec![0; n * WIDTH];
    let mut rest = &mut out[..];
    let mut planes: [&mut [u8]; WIDTH] = std::array::from_fn(|_| {
        let (plane, after) = std::mem::take(&mut rest).split_at_mut(n);
        rest = after;
        plane
    });
    for (i, element) in native.chunks_exact(WIDTH).enumerate() {
        for (plane, byte) in planes.iter_mut().zip(element) {
            plane[i] = *byte;
        }
    }
    out
}

/// Replace each element of `WIDTH` bytes by what `convert` makes of it.
fn convert<const WIDTH: usize>(
    mut elements: Vec<u8>,
    mut convert: impl FnMut([u8; WIDTH]) -> [u8; WIDTH],
) -> Vec<u8> {
    for element in elements.chunks_exact_mut(WIDTH) {
        let converted = convert((&*element).try_into().expect("a whole element"));
        element.copy_from_slice(&converted);
    }
    elements
}

/// Undo the zigzag encoding of a signed integer of `WIDTH` bytes.
fn unzigzag<const WIDTH: usize>(element: [u8; WIDTH]) -> [u8; WIDTH] {
    let mut word = [0; 8];
    word[..WIDTH].copy_from_slice(&element);
    let word = u64::from_le_bytes(word);
    let value = (word >> 1) ^ (word & 1).wrapping_neg();
    std::array::from_fn(|byte| value.to_le_bytes()[byte])
}

fn offsets32(data: &[u8]) -> Vec<u64> {
    let elements = data.chunks_exact(4);
    elements
        .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")).into())
        .collect()
}

fn offsets64(data: &[u8]) -> Vec<u64> {
    let elements = data.chunks_exact(8);
    elements
        .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
        .collect()
}

/// Undo the delta encoding of offsets: each is stored as its difference to the one before, wrapping at `max`.
fn undelta(mut offsets: Vec<u64>, max: u64) -> Vec<u64> {
    let mut last = 0u64;
    for offset in &mut offsets {
        last = last.wrapping_add(*offset) & max;
        *offset = last;
    }
    offsets
}

/// The `n` elements of one page of a column of type `column` and `bits` per element (`range` for `Real32Quant`) from
/// its uncompressed bytes, which hold exactly `packed_len(n, bits)` bytes, at their native width. Split, zigzag and
/// delta encodings are undone within the page, as they were applied; the bytes of a plain column are used as they are.
pub(crate) fn decode_page(
    column: ColumnType,
    bits: u16,
    range: Option<(f64, f64)>,
    data: Vec<u8>,
    n: usize,
) -> Result<DecodedPage, String> {
    use ColumnType::*;
    debug_assert_eq!(packed_len(n as u64, bits), Some(data.len() as u64));
    let bytes = match column {
        Byte | UInt8 | Char | Int8 | Int16 | UInt16 | Int32 | UInt32 | Int64 | UInt64 | Real32
        | Real64 => data,
        Bit => unpack_bits(&data, n),
        SplitUInt16 => unsplit::<2>(&data),
        SplitUInt32 | SplitReal32 => unsplit::<4>(&data),
        SplitUInt64 | SplitReal64 => unsplit::<8>(&data),
        SplitInt16 => convert(unsplit::<2>(&data), unzigzag::<2>),
        SplitInt32 => convert(unsplit::<4>(&data), unzigzag::<4>),
        SplitInt64 => convert(unsplit::<8>(&data), unzigzag::<8>),
        Real16 => halves(&data),
        SplitReal16 => halves(&unsplit::<2>(&data)),
        Real32Trunc => {
            // The top `bits` bits of each float (sign, exponent, leading mantissa bits), bit packed.
            let shift = 32 - bits as u32;
            let mut bytes = Vec::with_capacity(n * 4);
            for i in 0..n {
                let float = bit_packed(&data, bits as u32, i) << shift;
                bytes.extend_from_slice(&float.to_le_bytes());
            }
            bytes
        }
        Real32Quant => {
            // Integers of `bits` bits mapping 0 ..= 2^bits - 1 linearly onto min ..= max (ROOT's `UnquantizeReals`),
            // multiplied then added as the source writes it. A ROOT built to fuse the two (as clang does for arm64)
            // differs in the last bits (-2.8e-17 where this gives 0).
            let (min, max) = range.ok_or("a Real32Quant column without a value range")?;
            let scale = (max - min) / ((1u64 << bits) - 1) as f64;
            let mut bytes = Vec::with_capacity(n * 8);
            for i in 0..n {
                let value = (bit_packed(&data, bits as u32, i) as f64 * scale + min).min(max);
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            bytes
        }
        Index32 => return Ok(DecodedPage::Index(offsets32(&data))),
        Index64 => return Ok(DecodedPage::Index(offsets64(&data))),
        SplitIndex32 => {
            let deltas = offsets32(&unsplit::<4>(&data));
            return Ok(DecodedPage::Index(undelta(deltas, u32::MAX.into())));
        }
        SplitIndex64 => {
            let deltas = offsets64(&unsplit::<8>(&data));
            return Ok(DecodedPage::Index(undelta(deltas, u64::MAX)));
        }
        Switch => {
            let switch = data.chunks_exact(12).map(|c| {
                let (index, tag) = c.split_at(8);
                (
                    u64::from_le_bytes(index.try_into().expect("8 bytes")),
                    u32::from_le_bytes(tag.try_into().expect("4 bytes")),
                )
            });
            return Ok(DecodedPage::Switch(switch.collect()));
        }
        Unknown(code) => return Err(format!("column type {code:#x}")),
    };
    let kind = native_kind(column).expect("a column of numbers");
    Ok(DecodedPage::Native { kind, bytes })
}

/// Append elements `from..to` of a [`DecodedPage`] as little-endian values of `kind`: copied when the page holds
/// `kind`, else converted. Integers are range checked (ROOT's `EnsureValidRange`), and a double is narrowed to a float
/// only when its class (normal, subnormal, zero, infinite, NaN) is kept (ROOT's `EnsureValidConversion`; a quantized
/// value, already in range, is narrowed as it is).
pub(crate) fn append_decoded_slice(
    page: &DecodedPage,
    column: ColumnType,
    kind: Kind,
    from: usize,
    to: usize,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    if from == to {
        return Ok(());
    }
    let refused = || {
        Err(format!(
            "a {column:?} column does not hold {} values",
            kind.name()
        ))
    };
    let DecodedPage::Native { kind: held, bytes } = page else {
        return refused();
    };
    let elements = &bytes[from * held.size()..to * held.size()];
    if *held == kind {
        out.extend_from_slice(elements);
        return Ok(());
    }
    out.reserve((to - from) * kind.size());
    match (held, kind) {
        (Kind::F32, Kind::F64) => {
            for float in elements.chunks_exact(4) {
                let float = f32::from_le_bytes(float.try_into().expect("4 bytes"));
                out.extend_from_slice(&f64::from(float).to_le_bytes());
            }
            Ok(())
        }
        (Kind::F64, Kind::F32) => {
            for double in elements.chunks_exact(8) {
                let double = f64::from_le_bytes(double.try_into().expect("8 bytes"));
                let float = double as f32;
                if column != ColumnType::Real32Quant && float.classify() != double.classify() {
                    return Err(format!(
                        "double {double:e} of the column is not a float of the same class ({float:e})"
                    ));
                }
                out.extend_from_slice(&float.to_le_bytes());
            }
            Ok(())
        }
        (Kind::F32 | Kind::F64, _) => refused(),
        (_, Kind::Bool) => try_each_integer(*held, elements, |value| {
            out.push(u8::from(value != 0));
            Ok(())
        }),
        _ => {
            let Some((min, max)) = integer_range(kind) else {
                return refused();
            };
            try_each_integer(*held, elements, |value| {
                if value < min || value > max {
                    return Err(format!(
                        "value {value} of the column is out of range for {}",
                        kind.name()
                    ));
                }
                out.extend_from_slice(&value.to_le_bytes()[..kind.size()]);
                Ok(())
            })
        }
    }
}

/// Encode `n` native little-endian elements of `column` into one uncompressed page (inverse of [`decode_page`]). The
/// bytes of a plain column are borrowed.
pub(crate) fn encode_native(
    column: ColumnType,
    native: &[u8],
    n: usize,
) -> Result<Cow<'_, [u8]>, String> {
    use ColumnType::*;
    let width = column.fixed_bits().map_or(0, |bits| bits.div_ceil(8));
    debug_assert_eq!(native.len(), n * width as usize);
    Ok(Cow::Owned(match column {
        Byte | Char | Int8 | UInt8 | Int16 | UInt16 | Int32 | UInt32 | Int64 | UInt64 | Real32
        | Real64 | Index32 | Index64 => return Ok(Cow::Borrowed(native)),
        Bit => pack_bits(native),
        SplitUInt16 => split::<2>(native),
        SplitUInt32 | SplitReal32 => split::<4>(native),
        SplitUInt64 | SplitReal64 => split::<8>(native),
        SplitInt16 => split::<2>(&convert(native.to_vec(), |element| {
            let value = i16::from_le_bytes(element);
            ((value << 1) ^ (value >> 15)).to_le_bytes()
        })),
        SplitInt32 => split::<4>(&convert(native.to_vec(), |element| {
            let value = i32::from_le_bytes(element);
            ((value << 1) ^ (value >> 31)).to_le_bytes()
        })),
        SplitInt64 => split::<8>(&convert(native.to_vec(), |element| {
            let value = i64::from_le_bytes(element);
            ((value << 1) ^ (value >> 63)).to_le_bytes()
        })),
        SplitIndex32 => {
            let mut last = 0u32;
            split::<4>(&convert(native.to_vec(), |element| {
                let offset = u32::from_le_bytes(element);
                let delta = offset.wrapping_sub(last);
                last = offset;
                delta.to_le_bytes()
            }))
        }
        SplitIndex64 => {
            let mut last = 0u64;
            split::<8>(&convert(native.to_vec(), |element| {
                let offset = u64::from_le_bytes(element);
                let delta = offset.wrapping_sub(last);
                last = offset;
                delta.to_le_bytes()
            }))
        }
        other => {
            return Err(format!(
                "column type {other:?} native encoding is not supported"
            ))
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::reference::*;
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
