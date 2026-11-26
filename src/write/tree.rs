//! Flat `TTree` records: one `TBranch` (version 13) per column, each with one `TLeaf*` of one value per entry, and
//! the branch's values in one `TBasket` on file.

use super::buf::{Buf, CLASS_MASK, NEW_CLASS};
use super::{check_key, check_name, WriteError, MAX_OBJECT_SIZE};

/// `TIOFeatures` written as ROOT does: byte count 7, version 0, its class checksum, no bits set.
const IO_FEATURES_CHECKSUM: u32 = 0x1aa1_2f10;
/// `fMaxBaskets`: the length of the basket arrays ROOT allocates first.
const BASKET_ARRAY: usize = 10;
/// `fBasketSize`: ROOT's default basket buffer size.
const BASKET_SIZE: i32 = 32000;
/// The `TNamed` bits ROOT writes on branches (`kDoNotProcessProofEvent`).
const BRANCH_BITS: u32 = 0x0040_0000;

/// One column of a tree: one value per entry, of one type. Each is written as a branch with one leaf of that
/// type (`TLeafO`, `TLeafB`, `TLeafS`, `TLeafI`, `TLeafL`, `TLeafF`, `TLeafD`; unsigned integers with
/// `fIsUnsigned` set and a lower-case type code in the branch title, as ROOT's `x/i`).
#[derive(Debug, Clone, PartialEq)]
pub enum Column {
    /// `Bool_t`, `x/O`.
    Bool(Vec<bool>),
    /// `Char_t`, `x/B`.
    I8(Vec<i8>),
    /// `UChar_t`, `x/b`.
    U8(Vec<u8>),
    /// `Short_t`, `x/S`.
    I16(Vec<i16>),
    /// `UShort_t`, `x/s`.
    U16(Vec<u16>),
    /// `Int_t`, `x/I`.
    I32(Vec<i32>),
    /// `UInt_t`, `x/i`.
    U32(Vec<u32>),
    /// `Long64_t`, `x/L`.
    I64(Vec<i64>),
    /// `ULong64_t`, `x/l`.
    U64(Vec<u64>),
    /// `Float_t`, `x/F`.
    F32(Vec<f32>),
    /// `Double_t`, `x/D`.
    F64(Vec<f64>),
}

impl Column {
    /// The number of values (entries).
    pub fn len(&self) -> usize {
        match self {
            Column::Bool(v) => v.len(),
            Column::I8(v) => v.len(),
            Column::U8(v) => v.len(),
            Column::I16(v) => v.len(),
            Column::U16(v) => v.len(),
            Column::I32(v) => v.len(),
            Column::U32(v) => v.len(),
            Column::I64(v) => v.len(),
            Column::U64(v) => v.len(),
            Column::F32(v) => v.len(),
            Column::F64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The values, big-endian, as the basket stores them.
    pub(crate) fn bytes(&self) -> Vec<u8> {
        fn be<T: Copy, const N: usize>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
            let mut out = Vec::with_capacity(v.len() * N);
            for x in v {
                out.extend_from_slice(&f(*x));
            }
            out
        }
        match self {
            Column::Bool(v) => v.iter().map(|&x| x as u8).collect(),
            Column::I8(v) => be(v, i8::to_be_bytes),
            Column::U8(v) => v.clone(),
            Column::I16(v) => be(v, i16::to_be_bytes),
            Column::U16(v) => be(v, u16::to_be_bytes),
            Column::I32(v) => be(v, i32::to_be_bytes),
            Column::U32(v) => be(v, u32::to_be_bytes),
            Column::I64(v) => be(v, i64::to_be_bytes),
            Column::U64(v) => be(v, u64::to_be_bytes),
            Column::F32(v) => be(v, f32::to_be_bytes),
            Column::F64(v) => be(v, f64::to_be_bytes),
        }
    }

    /// (leaf class, type code, bytes per value, unsigned).
    pub(crate) fn leaf(&self) -> (&'static str, char, usize, bool) {
        match self {
            Column::Bool(_) => ("TLeafO", 'O', 1, false),
            Column::I8(_) => ("TLeafB", 'B', 1, false),
            Column::U8(_) => ("TLeafB", 'b', 1, true),
            Column::I16(_) => ("TLeafS", 'S', 2, false),
            Column::U16(_) => ("TLeafS", 's', 2, true),
            Column::I32(_) => ("TLeafI", 'I', 4, false),
            Column::U32(_) => ("TLeafI", 'i', 4, true),
            Column::I64(_) => ("TLeafL", 'L', 8, false),
            Column::U64(_) => ("TLeafL", 'l', 8, true),
            Column::F32(_) => ("TLeafF", 'F', 4, false),
            Column::F64(_) => ("TLeafD", 'D', 8, false),
        }
    }
}

/// A flat tree to write: named columns of equal length, one entry per row.
///
/// Each column is written as one branch holding one value per entry, in one uncompressed or compressed basket
/// (`TBasket`) whatever its length, which ROOT, uproot and `hadd` read. A column holds at most
/// [`super::MAX_OBJECT_SIZE`] bytes of values (134,217,727 doubles), and the whole file at most
/// [`super::MAX_FILE_SIZE`] bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct Tree {
    /// The key and object name: not empty, without `/`.
    pub name: String,
    pub title: String,
    /// The branches, in order: unique non-empty names without `/`, at least one, all of the same length.
    pub columns: Vec<(String, Column)>,
}

/// Where one branch's basket went: (position, bytes on file with its key, bytes inflated with its key).
pub(crate) type Placed = Option<(usize, usize, usize)>;

impl Tree {
    /// A tree titled with its name, as Combine's trees are.
    pub fn new(name: impl Into<String>, columns: Vec<(String, Column)>) -> Self {
        let name = name.into();
        Tree { title: name.clone(), name, columns }
    }

    /// The number of entries: the length of the first column (0 without columns).
    pub fn entries(&self) -> usize {
        self.columns.first().map_or(0, |c| c.1.len())
    }

    pub(crate) fn check(&self) -> Result<(), WriteError> {
        let what = format!("tree {:?}", self.name);
        check_name(&self.name, "tree")?;
        check_key("TTree", &self.name, &self.title)?;
        if self.columns.is_empty() {
            return Err(WriteError::Invalid(format!("{what} has no columns")));
        }
        let n = self.entries();
        if n > i32::MAX as usize {
            return Err(WriteError::Invalid(format!("{what}: {n} entries; a basket holds at most {}", i32::MAX)));
        }
        let mut seen = std::collections::HashSet::new();
        for (name, col) in &self.columns {
            check_name(name, &format!("{what}: branch"))?;
            if !seen.insert(name.as_str()) {
                return Err(WriteError::Invalid(format!("{what}: two columns are named {name:?}")));
            }
            if col.len() != n {
                return Err(WriteError::Invalid(format!("{what}: column {name:?} has {} values, column {:?} has {n}", col.len(), self.columns[0].0)));
            }
            let bytes = col.len() as u64 * col.leaf().2 as u64;
            if bytes > MAX_OBJECT_SIZE as u64 {
                return Err(WriteError::Invalid(format!(
                    "{what}: column {name:?} holds {bytes} bytes of values; a column is written as one basket, which holds at most {MAX_OBJECT_SIZE}"
                )));
            }
            // the TBasket key: 64-bit seeks, then the class, branch and tree names and the basket header
            if basket_key_len(name, &self.name) > i16::MAX as usize {
                return Err(WriteError::Invalid(format!("{what}: the branch and tree names of column {name:?} are too long for a basket key")));
            }
        }
        Ok(())
    }

    /// The `TTree` record (version 20), given where each branch's basket went and the tree key's length (object
    /// references count from the key's start).
    pub(crate) fn record(&self, baskets: &[Placed], keylen: usize, compress: i32) -> Vec<u8> {
        let entries = self.entries() as i64;
        let tot: i64 = baskets.iter().flatten().map(|b| b.2 as i64).sum();
        let zip: i64 = baskets.iter().flatten().map(|b| b.1 as i64).sum();
        let mut b = Buf::default();
        let mut class_at: Vec<(&'static str, usize)> = Vec::new();
        let mut leaf_at: Vec<usize> = Vec::new();
        let tag = |pos: usize| (pos + keylen + 2) as u32;
        // a class's first use writes its name; later ones refer to that place
        let class_tag = |b: &mut Buf, class_at: &mut Vec<(&'static str, usize)>, class: &'static str| match class_at.iter().find(|c| c.0 == class) {
            Some(c) => {
                b.u32(CLASS_MASK | tag(c.1));
            }
            None => {
                class_at.push((class, b.len()));
                b.u32(NEW_CLASS).bytes(class.as_bytes()).u8(0);
            }
        };
        b.versioned(20, |b| {
            b.tnamed(&self.name, &self.title, super::buf::MUST_CLEANUP);
            b.versioned(2, |b| {
                b.i16(602).i16(1).i16(1); // TAttLine
            });
            b.versioned(2, |b| {
                b.i16(0).i16(1001); // TAttFill
            });
            b.versioned(3, |b| {
                b.i16(1).i16(1).f32(1.0); // TAttMarker
            });
            // fEntries, fTotBytes, fZipBytes, fSavedBytes, fFlushedBytes, fWeight
            b.i64(entries).i64(tot).i64(zip).i64(0).i64(0).f64(1.0);
            // fTimerInterval, fScanField, fUpdate, fDefaultEntryOffsetLen, fNClusterRange
            b.i32(0).i32(25).i32(0).i32(1000).i32(0);
            // fMaxEntries, fMaxEntryLoop, fMaxVirtualSize, fAutoSave, fAutoFlush, fEstimate
            b.i64(1_000_000_000_000).i64(1_000_000_000_000).i64(0).i64(-300_000_000).i64(-30_000_000).i64(1_000_000);
            b.u8(0).u8(0); // fClusterRangeEnd, fClusterSize: no arrays
            io_features(b);
            // fBranches
            b.versioned(3, |b| {
                b.tobject(1 << 14).string("").i32(self.columns.len() as i32).i32(0);
                for ((bname, col), placed) in self.columns.iter().zip(baskets) {
                    let (leaf_class, code, size, unsigned) = col.leaf();
                    let obj_at = b.len();
                    b.u32(0);
                    class_tag(b, &mut class_at, "TBranch");
                    b.versioned(13, |b| {
                        b.tnamed(bname, &format!("{bname}/{code}"), BRANCH_BITS);
                        b.versioned(2, |b| {
                            b.i16(0).i16(1001);
                        });
                        let written = placed.is_some() as i32;
                        // fCompress, fBasketSize, fEntryOffsetLen, fWriteBasket, fEntryNumber
                        b.i32(compress).i32(BASKET_SIZE).i32(0).i32(written).i64(entries);
                        io_features(b);
                        // fOffset, fMaxBaskets, fSplitLevel, fEntries, fFirstEntry, fTotBytes, fZipBytes
                        let (_, nbytes, totbytes) = placed.unwrap_or((0, 0, 0));
                        b.i32(0).i32(BASKET_ARRAY as i32).i32(0).i64(entries).i64(0).i64(totbytes as i64).i64(nbytes as i64);
                        object_array(b, 0, |_| {}); // fBranches
                        object_array(b, 1, |b| {
                            // fLeaves: the one leaf
                            let at = b.len();
                            b.u32(0);
                            leaf_at.push(at);
                            class_tag(b, &mut class_at, leaf_class);
                            b.versioned(1, |b| {
                                b.versioned(2, |b| {
                                    b.tnamed(bname, bname, 0);
                                    // fLen, fLenType, fOffset, fIsRange, fIsUnsigned, fLeafCount
                                    b.i32(1).i32(size as i32).i32(0).u8(0).u8(unsigned as u8).u32(0);
                                });
                                // fMinimum, fMaximum
                                b.bytes(&[0; 16][..2 * size]);
                            });
                            b.close_count(at);
                        });
                        object_array(b, 2 * written, |b| {
                            // fBaskets: empty slots as ROOT leaves them (two once a basket is on file, none before)
                            for _ in 0..2 * written {
                                b.u32(0);
                            }
                        });
                        // fBasketBytes, fBasketEntry, fBasketSeek
                        b.u8(1);
                        b.i32(nbytes as i32);
                        for _ in 1..BASKET_ARRAY {
                            b.i32(0);
                        }
                        b.u8(1).i64(0).i64(entries);
                        for _ in 2..BASKET_ARRAY {
                            b.i64(0);
                        }
                        b.u8(1).i64(placed.map_or(0, |p| p.0 as i64));
                        for _ in 1..BASKET_ARRAY {
                            b.i64(0);
                        }
                        b.string(""); // fFileName
                    });
                    b.close_count(obj_at);
                }
            });
            // fLeaves: references to the branches' leaves
            object_array(b, self.columns.len() as i32, |b| {
                for &at in &leaf_at {
                    b.u32(tag(at));
                }
            });
            b.u32(0); // fAliases
            b.i32(0); // fIndexValues
            b.i32(0); // fIndex
            b.u32(0).u32(0).u32(0).u32(0); // fTreeIndex, fFriends, fUserInfo, fBranchRef
        });
        b.0
    }
}

fn io_features(b: &mut Buf) {
    b.u32(7 | super::buf::BYTE_COUNT).u16(0).u32(IO_FEATURES_CHECKSUM).u8(0);
}

/// A `TObjArray` (version 3) of `n` objects that `body` writes.
fn object_array(b: &mut Buf, n: i32, body: impl FnOnce(&mut Buf)) {
    b.versioned(3, |b| {
        b.tobject(0).string("").i32(n).i32(0);
        body(b);
    });
}

/// The length of a basket's key: the 64-bit key fields, `TBasket`, the branch and tree names, and the 19-byte
/// basket header (version, `fBufferSize`, `fNevBufSize`, `fNevBuf`, `fLast`, a flag).
pub(crate) fn basket_key_len(branch: &str, tree: &str) -> usize {
    34 + super::buf::string_len("TBasket") + super::buf::string_len(branch) + super::buf::string_len(tree) + 19
}
