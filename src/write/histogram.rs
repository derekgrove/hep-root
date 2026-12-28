//! Histogram records of one, two and three dimensions and every content kind, as ROOT 6 streams them: the class
//! (`TH1C`, `TH1S`, `TH1I`, `TH1F`, `TH1D` version 3, `TH2x` and `TH3x` version 4, and the `L` kinds version 0)
//! holding its base and then a `TArrayC`, `TArrayS`, `TArrayI`, `TArrayL64`, `TArrayF` or `TArrayD` of the `fNcells`
//! contents. The base is `TH1` (version 8) for one dimension, `TH2` (version 5: `TH1`, `fScalefactor`, `fTsumwy`,
//! `fTsumwy2`, `fTsumwxy`) for two, and `TH3` (version 6: `TH1`, `TAtt3D`, `fTsumwy`, `fTsumwy2`, `fTsumwxy`,
//! `fTsumwz`, `fTsumwz2`, `fTsumwxz`, `fTsumwyz`) for three. Bin labels are the `THashList` of `TObjString`s ROOT
//! keeps in `TAxis::fLabels`.

use super::buf::{Buf, Classes, MUST_CLEANUP};
use super::record::{Label, StoredObject};
use super::{check_key, check_name, WriteError, MAX_OBJECT_SIZE};
use crate::histogram::{BinErrorOption, Histogram1D, Histogram2D, Histogram3D};

/// Which class a histogram is written as: its dimension (1, 2 or 3) and the kind of its contents (`C` 8-bit, `S`
/// 16-bit, `I` 32-bit and `L` 64-bit integers, `F` 32-bit and `D` 64-bit floats). `fSumw2` is 64-bit in every kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::upper_case_acronyms)]
pub enum HistogramClass {
    TH1C,
    TH1S,
    TH1I,
    TH1L,
    TH1F,
    TH1D,
    TH2C,
    TH2S,
    TH2I,
    TH2L,
    TH2F,
    TH2D,
    TH3C,
    TH3S,
    TH3I,
    TH3L,
    TH3F,
    TH3D,
}

use HistogramClass::*;

const CLASSES: [(HistogramClass, &str); 18] = [
    (TH1C, "TH1C"),
    (TH1S, "TH1S"),
    (TH1I, "TH1I"),
    (TH1L, "TH1L"),
    (TH1F, "TH1F"),
    (TH1D, "TH1D"),
    (TH2C, "TH2C"),
    (TH2S, "TH2S"),
    (TH2I, "TH2I"),
    (TH2L, "TH2L"),
    (TH2F, "TH2F"),
    (TH2D, "TH2D"),
    (TH3C, "TH3C"),
    (TH3S, "TH3S"),
    (TH3I, "TH3I"),
    (TH3L, "TH3L"),
    (TH3F, "TH3F"),
    (TH3D, "TH3D"),
];

impl HistogramClass {
    /// The class name written in the key, `TH1C` to `TH3D`.
    pub fn name(self) -> &'static str {
        CLASSES[self as usize].1
    }

    /// The class of this name (`TH1C` to `TH3D`), or `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        CLASSES.iter().find(|c| c.1 == name).map(|c| c.0)
    }

    /// 1, 2 or 3.
    pub fn dimension(self) -> usize {
        self as usize / 6 + 1
    }

    /// The content kind: `C`, `S`, `I`, `L`, `F` or `D`.
    fn kind(self) -> u8 {
        self.name().as_bytes()[3]
    }

    /// The bytes one content takes.
    pub(crate) fn width(self) -> usize {
        match self.kind() {
            b'C' => 1,
            b'S' => 2,
            b'I' | b'F' => 4,
            _ => 8,
        }
    }

    /// The class version ROOT 6.38 writes.
    pub(crate) fn version(self) -> u16 {
        match (self.kind(), self.dimension()) {
            (b'L', _) => 0,
            (_, 1) => 3,
            _ => 4,
        }
    }
}

/// The binning of one axis of a histogram (`TAxis`).
#[derive(Debug, Clone, PartialEq)]
pub enum Axis {
    /// `bins` equal bins from `min` to `max` (`fXbins` written empty).
    Fixed { bins: usize, min: f64, max: f64 },
    /// Bins between consecutive edges, so `edges.len() - 1` bins (`fXbins` holds the edges, `fXmin` and `fXmax`
    /// the first and last).
    Variable(Vec<f64>),
}

/// The one bin from 0 to 1 that ROOT gives the axes a histogram does not bin (y and z of one dimension, z of two).
const UNBINNED: Axis = Axis::Fixed {
    bins: 1,
    min: 0.0,
    max: 1.0,
};

impl Axis {
    /// The number of bins between underflow and overflow (0 for a variable axis with fewer than two edges).
    pub fn bins(&self) -> usize {
        match self {
            Axis::Fixed { bins, .. } => *bins,
            Axis::Variable(edges) => edges.len().saturating_sub(1),
        }
    }

    fn range(&self) -> (f64, f64) {
        match self {
            Axis::Fixed { min, max, .. } => (*min, *max),
            Axis::Variable(edges) => (edges[0], edges[edges.len() - 1]),
        }
    }

    /// The centre of bin `bin` (1 to `bins`), in the arithmetic of ROOT 6.38's `TAxis::GetBinCenter`:
    /// `fXmin + (bin - 0.5) * width` for equal bins, `low + 0.5 * (high - low)` between two edges.
    pub(crate) fn center(&self, bin: usize) -> f64 {
        match self {
            Axis::Fixed { bins, min, max } => {
                let width = (max - min) / *bins as f64;
                min + (bin as f64 - 0.5) * width
            }
            Axis::Variable(edges) => edges[bin - 1] + 0.5 * (edges[bin] - edges[bin - 1]),
        }
    }

    /// The axis as the reader returns it, as a binning.
    fn of(axis: &crate::histogram::Axis) -> Self {
        if axis.edges.is_empty() {
            Axis::Fixed {
                bins: axis.bins,
                min: axis.min,
                max: axis.max,
            }
        } else {
            Axis::Variable(axis.edges.clone())
        }
    }

    fn check(&self, what: &str) -> Result<(), WriteError> {
        match self {
            Axis::Fixed { bins, min, max } => {
                if *bins < 1 {
                    return Err(WriteError::Invalid(format!(
                        "{what}: an axis needs at least one bin, not {bins}"
                    )));
                }
                if !(min.is_finite() && max.is_finite() && min < max) {
                    return Err(WriteError::Invalid(format!(
                        "{what}: the axis range [{min}, {max}] is not finite and increasing"
                    )));
                }
            }
            Axis::Variable(edges) => {
                if edges.len() < 2 {
                    return Err(WriteError::Invalid(format!(
                        "{what}: a variable axis needs at least two edges, not {}",
                        edges.len()
                    )));
                }
                if let Some(e) = edges.iter().find(|e| !e.is_finite()) {
                    return Err(WriteError::Invalid(format!(
                        "{what}: the axis edge {e} is not finite"
                    )));
                }
                if let Some(k) = edges.windows(2).position(|w| w[0] >= w[1]) {
                    return Err(WriteError::Invalid(format!(
                        "{what}: the axis edges must increase, but edge {} is {} and edge {} is {}",
                        k,
                        edges[k],
                        k + 1,
                        edges[k + 1]
                    )));
                }
            }
        }
        if self.bins() > i32::MAX as usize - 2 {
            return Err(WriteError::Invalid(format!(
                "{what}: {} bins do not fit a TH1",
                self.bins()
            )));
        }
        Ok(())
    }
}

const AXES: [&str; 3] = ["x", "y", "z"];

/// A histogram to write, laid out as the reader's [`Histogram1D`], [`Histogram2D`] and [`Histogram3D`]: `contents`
/// and `sumw2` hold every cell, underflow and overflow included, in ROOT's global-bin order (the cell of bins
/// `(ix, iy, iz)`, 0 being underflow and `bins + 1` overflow on each axis, is `ix + (nx + 2) * (iy + (ny + 2) * iz)`).
///
/// Non-finite contents and sums of squared weights (NaN, infinities) are written as given for the float kinds, as
/// ROOT allows; the axes must be finite. A `F` kind stores its contents as 32-bit floats: each is rounded to the
/// nearest `f32`, and a finite content beyond the `f32` range is refused rather than written as an infinity. The
/// integer kinds store integers: a content that is not an integer of the kind's range is refused.
///
/// An axis whose every bin is labelled is written as `TAxis::SetBinLabel` leaves it once the last bin is: alphanumeric
/// and extendable (`fBits2` = `kAlphanumeric | kCanExtend`); an axis with some bins labelled, or none, with no bits.
///
/// The statistics stored with the histogram (`fTsumw`, `fTsumw2`, `fTsumwx`, `fTsumwx2`, and for two and three
/// dimensions `fTsumwy`, `fTsumwy2`, `fTsumwxy`, and for three `fTsumwz`, `fTsumwz2`, `fTsumwxz`, `fTsumwyz`) are
/// `stats` when given, as for a histogram read from a file, whose sums ROOT accumulated fill by fill. Otherwise they
/// are those `TH1::ResetStats` computes from the bins, over the bins between underflow and overflow, with the
/// contents as stored (rounded to `f32` for the `F` kinds), as `TH1::GetStats`, `TH2::GetStats` and `TH3::GetStats`
/// of ROOT 6.38 compute them: the sum of the contents; of the squared errors (in one and three dimensions the square
/// of `TH1::GetBinError`, the root of `fSumw2` or of the absolute content without it; in two dimensions `fSumw2`, or
/// the content itself without it, as `TH1::GetBinErrorSqUnchecked` gives it); of content times bin centre, times
/// centre squared, and times the products of two centres. On an axis that is alphanumeric and extendable the centre
/// counts as 0 (in one dimension the x sums are left at 0). `fEntries` is `entries` when given; otherwise also as
/// `TH1::ResetStats` sets it: the effective number of entries `fTsumw² / fTsumw2` when the histogram keeps `fSumw2`
/// and both sums are positive, and `|fTsumw|` otherwise.
///
/// The computed sums are accumulated in ROOT's order, one rounding per operation. A ROOT compiled to fuse
/// multiplications into additions (as on arm64) rounds less often, so its own sums can differ from these in the last
/// digits.
///
/// Made with [`Histogram::new`], [`Histogram::new_2d`] or [`Histogram::new_3d`] (or from a histogram read), then
/// changed field by field: the type may gain fields.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Histogram {
    pub class: HistogramClass,
    /// The key and object name: not empty, without `/`.
    pub name: String,
    /// The title, written as given (ROOT's constructors split a title `"title;x;y;z"` into the axis titles; this
    /// writer does not: set `x_title`, `y_title` and `z_title`).
    pub title: String,
    /// The binning of x, then of y and z: one axis for each dimension of `class`.
    pub axes: Vec<Axis>,
    /// `fXaxis.fTitle`.
    pub x_title: String,
    /// `fYaxis.fTitle`.
    pub y_title: String,
    /// `fZaxis.fTitle`.
    pub z_title: String,
    /// The bin labels of the x, y and z axes (`TAxis::fLabels`): (bin, label) pairs, written in this order. Only the
    /// axes the histogram bins can be labelled, each bin (1 to `bins`) at most once.
    pub labels: [Vec<(usize, String)>; 3],
    /// Every cell, underflow and overflow included, in global-bin order.
    pub contents: Vec<f64>,
    /// `fSumw2`: one sum of squared weights per cell, or empty to write none (errors are then Poisson, the square
    /// root of the content).
    pub sumw2: Vec<f64>,
    /// `fEntries`; `None` to have it computed as described above.
    pub entries: Option<f64>,
    /// The sums `TH1::GetStats` returns, in its order (`fTsumw`, `fTsumw2`, `fTsumwx`, `fTsumwx2`, then `fTsumwy`,
    /// `fTsumwy2`, `fTsumwxy`, then `fTsumwz`, `fTsumwz2`, `fTsumwxz`, `fTsumwyz`): 4, 7 or 11 of them for one, two
    /// or three dimensions, stored as they are; `None` to have them computed from the bins as described above. Given
    /// sums describe the bins they were accumulated with: set this to `None` after changing `contents` or `sumw2` by
    /// hand (`with_values` and `with_variances` do).
    pub stats: Option<Vec<f64>>,
    /// `fBinStatErrOpt`: how ROOT computes the error of a bin when the histogram has no `fSumw2`.
    pub bin_error_option: BinErrorOption,
}

impl Histogram {
    /// An empty histogram of the axes given (every cell 0, no `fSumw2`, no axis titles or labels).
    fn with_axes(class: HistogramClass, name: String, title: String, axes: Vec<Axis>) -> Self {
        let cells = axes
            .iter()
            .fold(1usize, |n, a| n.saturating_mul(a.bins().saturating_add(2)));
        // more cells than a TH1 holds are refused when the histogram is added: none are made
        let cells = if cells <= i32::MAX as usize { cells } else { 0 };
        Histogram {
            class,
            name,
            title,
            axes,
            x_title: String::new(),
            y_title: String::new(),
            z_title: String::new(),
            labels: Default::default(),
            contents: vec![0.0; cells],
            sumw2: Vec::new(),
            entries: None,
            stats: None,
            bin_error_option: BinErrorOption::Normal,
        }
    }

    /// An empty one-dimensional histogram (every cell 0, no `fSumw2`, no axis titles or labels).
    pub fn new(
        class: HistogramClass,
        name: impl Into<String>,
        title: impl Into<String>,
        axis: Axis,
    ) -> Self {
        Self::with_axes(class, name.into(), title.into(), vec![axis])
    }

    /// An empty two-dimensional histogram.
    pub fn new_2d(
        class: HistogramClass,
        name: impl Into<String>,
        title: impl Into<String>,
        x: Axis,
        y: Axis,
    ) -> Self {
        Self::with_axes(class, name.into(), title.into(), vec![x, y])
    }

    /// An empty three-dimensional histogram.
    pub fn new_3d(
        class: HistogramClass,
        name: impl Into<String>,
        title: impl Into<String>,
        x: Axis,
        y: Axis,
        z: Axis,
    ) -> Self {
        Self::with_axes(class, name.into(), title.into(), vec![x, y, z])
    }

    /// The same histogram with these bin contents, without underflow and overflow (in global-bin order, x fastest),
    /// and every flow cell 0. Statistics given in `stats` described the old bins and are dropped, so they are
    /// computed from the new ones; `entries` stays as it is.
    pub fn with_values(mut self, values: &[f64]) -> Self {
        self.contents = self.flows(values);
        self.stats = None;
        self
    }

    /// The same histogram with `fSumw2` set from these squared errors of the bins, laid out as for `with_values`
    /// (the flow cells' sums are 0). Statistics given in `stats` are dropped, as by `with_values`.
    pub fn with_variances(mut self, variances: &[f64]) -> Self {
        self.sumw2 = self.flows(variances);
        self.stats = None;
        self
    }

    /// The axis `i` (0 to 2) as written: the binning given, or the one bin ROOT gives an axis not binned.
    pub(crate) fn axis(&self, i: usize) -> &Axis {
        if i < self.class.dimension() {
            self.axes.get(i).unwrap_or(&UNBINNED)
        } else {
            &UNBINNED
        }
    }

    /// The cells along each axis: `bins + 2` on the axes the histogram bins, 1 on the others.
    pub(crate) fn shape(&self) -> [usize; 3] {
        [0, 1, 2].map(|i| {
            if i < self.class.dimension() {
                self.axis(i).bins().saturating_add(2)
            } else {
                1
            }
        })
    }

    /// `values` between zero flow cells: in one dimension `[0, values..., 0]` whatever their number; in more, one
    /// value per bin in global-bin order, or `values` as given when they are not one per bin, for `check` to refuse.
    fn flows(&self, values: &[f64]) -> Vec<f64> {
        let [nx, ny, nz] = self.shape();
        if self.class.dimension() == 1 {
            let mut v = Vec::with_capacity(values.len() + 2);
            v.push(0.0);
            v.extend_from_slice(values);
            v.push(0.0);
            return v;
        }
        let inner = |n: usize| if n == 1 { 0..1 } else { 1..n - 1 };
        if values.len() != inner(nx).len() * inner(ny).len() * inner(nz).len() {
            return values.to_vec();
        }
        let mut cells = vec![0.0; nx * ny * nz];
        let mut next = values.iter();
        for iz in inner(nz) {
            for iy in inner(ny) {
                for ix in inner(nx) {
                    cells[ix + nx * (iy + ny * iz)] = *next.next().expect("one value per bin");
                }
            }
        }
        cells
    }

    /// Whether every bin of axis `i` is labelled, so that the axis is alphanumeric and extendable.
    pub(crate) fn extendable(&self, i: usize) -> bool {
        !self.labels[i].is_empty() && self.labels[i].len() == self.axis(i).bins()
    }

    /// The contents as stored: rounded to `f32` for the `F` kinds.
    fn stored(&self) -> Vec<f64> {
        match self.class.kind() {
            b'F' => self.contents.iter().map(|&c| c as f32 as f64).collect(),
            _ => self.contents.clone(),
        }
    }

    /// The number of cells the axes make (underflow and overflow included), when a `TH1` holds that many.
    pub(crate) fn cells(&self) -> Option<usize> {
        let [nx, ny, nz] = self.shape();
        nx.checked_mul(ny)?
            .checked_mul(nz)
            .filter(|&n| n <= i32::MAX as usize)
    }

    /// `fEntries` and the sums `TH1::GetStats` returns (4, 7 or 11), as documented on the type. Sums that are not
    /// given are all 0 for a histogram whose `contents` or `sumw2` are not one per cell (which `add_histogram`
    /// refuses).
    pub fn statistics(&self) -> (f64, Vec<f64>) {
        let s = self.stats.clone().unwrap_or_else(|| self.sums());
        let (s0, s1) = (
            s.first().copied().unwrap_or(0.0),
            s.get(1).copied().unwrap_or(0.0),
        );
        let entries = self
            .entries
            .unwrap_or(if !self.sumw2.is_empty() && s0 > 0.0 && s1 > 0.0 {
                s0 * s0 / s1
            } else {
                s0.abs()
            });
        (entries, s)
    }

    /// The sums from the bins, as `TH1::ResetStats` computes them (see the type).
    fn sums(&self) -> Vec<f64> {
        // a histogram not checked yet may not have its cells: nothing is summed (and nothing allocated for them)
        let consistent = self.cells() == Some(self.contents.len())
            && (self.sumw2.is_empty() || self.sumw2.len() == self.contents.len());
        if !consistent {
            return vec![0.0; [4, 7, 11][self.class.dimension() - 1]];
        }
        let w = self.stored();
        let sumw2 = |cell: usize| self.sumw2[cell];
        let [nx, ny, nz] = self.shape();
        let center = |i: usize, bin: usize| {
            if self.extendable(i) {
                0.0
            } else {
                self.axis(i).center(bin)
            }
        };
        // TH1::GetBinError squared again by TH1::GetStats and TH3::GetStats, so the sum is rounded as ROOT's is
        let err2 = |cell: usize| {
            let e = if self.sumw2.is_empty() {
                w[cell].abs().sqrt()
            } else {
                sumw2(cell).sqrt()
            };
            e * e
        };
        match self.class.dimension() {
            1 => {
                let mut s = vec![0.0; 4];
                for (bin, &c) in w.iter().enumerate().take(nx - 1).skip(1) {
                    s[0] += c;
                    s[1] += err2(bin);
                    if !self.extendable(0) {
                        let x = self.axis(0).center(bin);
                        s[2] += c * x;
                        s[3] += c * x * x;
                    }
                }
                s
            }
            2 => {
                let mut s = vec![0.0; 7];
                for iy in 1..ny - 1 {
                    let y = center(1, iy);
                    for ix in 1..nx - 1 {
                        let x = center(0, ix);
                        let cell = ix + nx * iy;
                        let (wx, wy) = (w[cell] * x, w[cell] * y);
                        s[0] += w[cell];
                        // TH1::GetBinErrorSqUnchecked: fSumw2, or the content itself
                        s[1] += if self.sumw2.is_empty() {
                            w[cell]
                        } else {
                            sumw2(cell)
                        };
                        s[2] += wx;
                        s[3] += wx * x;
                        s[4] += wy;
                        s[5] += wy * y;
                        s[6] += wx * y;
                    }
                }
                s
            }
            _ => {
                let mut s = vec![0.0; 11];
                for iz in 1..nz - 1 {
                    let z = center(2, iz);
                    for iy in 1..ny - 1 {
                        let y = center(1, iy);
                        for ix in 1..nx - 1 {
                            let x = center(0, ix);
                            let cell = ix + nx * (iy + ny * iz);
                            let c = w[cell];
                            s[0] += c;
                            s[1] += err2(cell);
                            s[2] += c * x;
                            s[3] += c * x * x;
                            s[4] += c * y;
                            s[5] += c * y * y;
                            s[6] += c * x * y;
                            s[7] += c * z;
                            s[8] += c * z * z;
                            s[9] += c * x * z;
                            s[10] += c * y * z;
                        }
                    }
                }
                s
            }
        }
    }

    /// `check`, for a histogram written as `class` (a profile's base is written as the profile), whose `stats`
    /// hold `sums` values when given.
    pub(crate) fn check_as(&self, class: &str, sums: usize) -> Result<(), WriteError> {
        let what = format!("histogram {:?}", self.name);
        check_name(&self.name, "histogram")?;
        check_key(class, &self.name, &self.title)?;
        let dimension = self.class.dimension();
        if self.axes.len() != dimension {
            return Err(WriteError::Invalid(format!(
                "{what}: a {} takes {dimension} axes, not {}",
                self.class.name(),
                self.axes.len()
            )));
        }
        for axis in &self.axes {
            axis.check(&what)?;
        }
        let bins = self
            .axes
            .iter()
            .map(|a| a.bins().to_string())
            .collect::<Vec<_>>()
            .join(" x ");
        let cells = self
            .axes
            .iter()
            .try_fold(1usize, |n, a| n.checked_mul(a.bins() + 2))
            .filter(|&n| n <= i32::MAX as usize);
        let Some(cells) = cells else {
            return Err(WriteError::Invalid(format!(
                "{what}: {bins} bins make more cells than a TH1 holds ({})",
                i32::MAX
            )));
        };
        if self.contents.len() != cells {
            return Err(WriteError::Invalid(format!(
                "{what}: {} contents for {bins} bins; contents hold {cells} cells, underflow and overflow included",
                self.contents.len()
            )));
        }
        if !self.sumw2.is_empty() && self.sumw2.len() != cells {
            return Err(WriteError::Invalid(format!(
                "{what}: {} sums of squared weights for {bins} bins; there are none or {cells}, underflow and overflow included",
                self.sumw2.len()
            )));
        }
        for (i, labels) in self.labels.iter().enumerate() {
            if i >= dimension && !labels.is_empty() {
                return Err(WriteError::Invalid(format!(
                    "{what}: labels on the {} axis, which a {} does not bin",
                    AXES[i],
                    self.class.name()
                )));
            }
            let n = self.axis(i).bins();
            let mut labelled = std::collections::HashSet::with_capacity(labels.len());
            for (bin, _) in labels {
                if !(1..=n).contains(bin) {
                    return Err(WriteError::Invalid(format!(
                        "{what}: a label for bin {bin} of the {} axis, whose bins are 1 to {n}",
                        AXES[i]
                    )));
                }
                if !labelled.insert(*bin) {
                    return Err(WriteError::Invalid(format!(
                        "{what}: two labels for bin {bin} of the {} axis",
                        AXES[i]
                    )));
                }
            }
        }
        if let Some(stats) = &self.stats {
            if stats.len() != sums {
                return Err(WriteError::Invalid(format!(
                    "{what}: {} statistics given; a {class} stores {sums}",
                    stats.len()
                )));
            }
        }
        // the record: the cells, the sums of squared weights, the edges, the strings, and under 2 kB of other fields
        let edges: usize = self
            .axes
            .iter()
            .map(|a| {
                if let Axis::Variable(e) = a {
                    e.len()
                } else {
                    0
                }
            })
            .sum();
        let labels: usize = self
            .labels
            .iter()
            .flatten()
            .map(|(_, l)| l.len() + 40)
            .sum();
        let strings = self.name.len()
            + self.title.len()
            + self.x_title.len()
            + self.y_title.len()
            + self.z_title.len()
            + labels;
        let size = cells as u64 * self.class.width() as u64
            + (self.sumw2.len() as u64 + edges as u64) * 8
            + strings as u64
            + 2048;
        if size > MAX_OBJECT_SIZE as u64 {
            return Err(WriteError::Invalid(format!("{what}: its record would take about {size} bytes; an object holds at most {MAX_OBJECT_SIZE}")));
        }
        let (min, max) = match self.class.kind() {
            b'C' => (i8::MIN as i64, i8::MAX as i64),
            b'S' => (i16::MIN as i64, i16::MAX as i64),
            b'I' => (i32::MIN as i64, i32::MAX as i64),
            b'L' => (i64::MIN, i64::MAX),
            b'F' => {
                if let Some(k) = self
                    .contents
                    .iter()
                    .position(|c| c.is_finite() && (*c as f32).is_infinite())
                {
                    return Err(WriteError::Invalid(format!(
                        "{what}: content {} of cell {k} does not fit a {} (32-bit floats)",
                        self.contents[k],
                        self.class.name()
                    )));
                }
                return Ok(());
            }
            _ => return Ok(()),
        };
        // i64::MAX as f64 is 2^63, the first double past it
        let fits = |c: f64| {
            c.fract() == 0.0
                && c >= min as f64
                && if max == i64::MAX {
                    c < max as f64
                } else {
                    c <= max as f64
                }
        };
        if let Some(k) = self.contents.iter().position(|&c| !fits(c)) {
            return Err(WriteError::Invalid(format!(
                "{what}: content {} of cell {k} is not an integer from {min} to {max}, which a {} holds",
                self.contents[k],
                self.class.name()
            )));
        }
        Ok(())
    }

    /// The histogram's class record with these statistics (the first 4, 7 or 11 of `s` are written).
    pub(crate) fn write(&self, b: &mut Buf, classes: &mut Classes, entries: f64, s: &[f64]) {
        let cells = self.contents.len();
        b.versioned(self.class.version(), |b| {
            match self.class.dimension() {
                1 => self.th1(b, classes, entries, s),
                2 => {
                    b.versioned(5, |b| {
                        self.th1(b, classes, entries, s);
                        b.f64(1.0).f64(s[4]).f64(s[5]).f64(s[6]); // fScalefactor, fTsumwy, fTsumwy2, fTsumwxy
                    });
                }
                _ => {
                    b.versioned(6, |b| {
                        self.th1(b, classes, entries, s);
                        b.versioned(1, |_| {}); // TAtt3D
                        for x in &s[4..11] {
                            b.f64(*x);
                        }
                    });
                }
            }
            b.i32(cells as i32);
            for &c in &self.contents {
                match self.class.kind() {
                    b'C' => b.u8(c as i8 as u8),
                    b'S' => b.i16(c as i16),
                    b'I' => b.i32(c as i32),
                    b'L' => b.i64(c as i64),
                    b'F' => b.f32(c as f32),
                    _ => b.f64(c),
                };
            }
        });
    }

    /// The `TH1` base, version 8.
    fn th1(&self, b: &mut Buf, classes: &mut Classes, entries: f64, s: &[f64]) {
        b.versioned(8, |b| {
            b.tnamed(&self.name, &self.title, MUST_CLEANUP);
            b.versioned(2, |b| {
                b.i16(602).i16(1).i16(1); // TAttLine: colour, style, width
            });
            b.versioned(2, |b| {
                b.i16(0).i16(1001); // TAttFill: colour, style
            });
            b.versioned(3, |b| {
                b.i16(1).i16(1).f32(1.0); // TAttMarker: colour, style, size
            });
            b.i32(self.contents.len() as i32);
            // ROOT's TH1 constructor sets the y axis title offset to 0, the others keep 1
            for (i, (name, title)) in [
                ("xaxis", &self.x_title),
                ("yaxis", &self.y_title),
                ("zaxis", &self.z_title),
            ]
            .into_iter()
            .enumerate()
            {
                let bits2 = if self.extendable(i) { 3 } else { 0 }; // kAlphanumeric | kCanExtend
                taxis(
                    b,
                    classes,
                    name,
                    title,
                    self.axis(i),
                    if i == 1 { 0.0 } else { 1.0 },
                    &self.labels[i],
                    bits2,
                );
            }
            b.i16(0).i16(1000); // fBarOffset, fBarWidth
            b.f64(entries).f64(s[0]).f64(s[1]).f64(s[2]).f64(s[3]);
            b.f64(-1111.0).f64(-1111.0).f64(0.0); // fMaximum, fMinimum, fNormFactor
            b.array_d(&[]); // fContour
            b.array_d(&self.sumw2);
            b.string(""); // fOption
            b.versioned(5, |b| {
                // fFunctions: an empty TList
                b.tobject(1 << 16).string("").i32(0);
            });
            b.i32(0).u8(0); // fBufferSize, fBuffer (none)
            let option = match self.bin_error_option {
                BinErrorOption::Normal => 0,
                BinErrorOption::Poisson => 1,
                BinErrorOption::Poisson2 => 2,
            };
            b.i32(option).i32(2); // fBinStatErrOpt, fStatOverflows (kNeutral)
        });
    }
}

/// `TAxis` version 10 with ROOT's default `TAttAxis` (version 4), its labels and `fBits2`.
#[allow(clippy::too_many_arguments)]
fn taxis(
    b: &mut Buf,
    classes: &mut Classes,
    name: &str,
    title: &str,
    axis: &Axis,
    title_offset: f32,
    labels: &[(usize, String)],
    bits2: u16,
) {
    let (min, max) = axis.range();
    b.versioned(10, |b| {
        b.tnamed(name, title, 0);
        b.versioned(4, |b| {
            // fNdivisions, fAxisColor, fLabelColor, fLabelFont, fLabelOffset, fLabelSize, fTickLength,
            // fTitleOffset, fTitleSize, fTitleColor, fTitleFont
            b.i32(510)
                .i16(1)
                .i16(1)
                .i16(42)
                .f32(0.005)
                .f32(0.035)
                .f32(0.03)
                .f32(title_offset)
                .f32(0.035)
                .i16(1)
                .i16(42);
        });
        b.i32(axis.bins() as i32).f64(min).f64(max);
        match axis {
            Axis::Fixed { .. } => b.array_d(&[]),
            Axis::Variable(edges) => b.array_d(edges),
        };
        b.i32(0).i32(0).u16(bits2).u8(0); // fFirst, fLast, fBits2, fTimeDisplay
        b.string(""); // fTimeFormat
        if labels.is_empty() {
            b.u32(0);
        } else {
            // a THashList (streamed as its TList) of TObjStrings, each with its bin as fUniqueID and an empty option
            classes.object(b, "THashList", |b, classes| {
                b.versioned(5, |b| {
                    b.tobject(0).string("").i32(labels.len() as i32);
                    for (bin, label) in labels {
                        classes.object(b, "TObjString", |b, _| {
                            b.versioned(1, |b| {
                                b.u16(1).u32(*bin as u32).u32(0).string(label);
                            });
                        });
                        b.u8(0);
                    }
                });
            });
        }
        b.u32(0); // fModLabs
    });
}

impl From<&Histogram1D> for Histogram {
    /// The histogram as read, to write back: its class (a `TProfile`'s base as a `TH1D`), name, title, binning,
    /// contents (an integer kind's as the reader widened them: a `TH1L` count above 2^53 is the double it was rounded
    /// to), `fSumw2`, `fEntries`, the stored statistics, the titles of its three axes, the bin labels of its x axis
    /// (bin and text, in the order of the list) and its bin error option. Read back, it equals the histogram read
    /// in every field the reader returns, given ROOT's default drawing attributes (`tests/write.rs` checks this on
    /// every histogram of `objects.root`).
    ///
    /// Not carried: the drawing attributes of the histogram and of its axes (`AxisAttributes`: ROOT's defaults are
    /// written), the axes' `fBits2` (set from the labels as `TAxis::SetBinLabel` sets it, see [`Histogram`]), an
    /// axis range (`fFirst`, `fLast`: none is written), labels on its y and z axes and the range of those axes (ROOT
    /// gives them one bin from 0 to 1), the `TObject` bits (written with `kMustCleanup`, as ROOT writes an object
    /// its directory holds), and what the reader does not keep: the functions attached to the histogram, its
    /// drawing option, contour levels, fixed minimum and maximum, normalisation factor, buffer and `fStatOverflows`.
    fn from(h: &Histogram1D) -> Self {
        let class = HistogramClass::from_name(&h.class_name)
            .filter(|c| c.dimension() == 1)
            .unwrap_or(TH1D);
        let mut w = Histogram::new(class, h.name.clone(), h.title.clone(), Axis::of(&h.x_axis));
        w.x_title = h.x_axis.title.clone();
        w.y_title = h.y_axis.title.clone();
        w.z_title = h.z_axis.title.clone();
        w.labels[0] = h.x_axis.labels.clone();
        w.contents = h.contents.clone();
        w.sumw2 = h.sumw2.clone();
        w.entries = Some(h.entries);
        w.stats = Some(h.stored_stats().to_vec());
        w.bin_error_option = h.bin_error_option;
        w
    }
}

impl From<&Histogram2D> for Histogram {
    /// The histogram as read, to write back: as for [`Histogram1D`], with the binning, title and labels of its x
    /// and y axes, the title of its z axis, and the seven stored sums (a `TProfile2D`'s base as a `TH2D`). Not
    /// carried: as for [`Histogram1D`], with `fScalefactor` (written as 1, what the `TH2` constructors set).
    fn from(h: &Histogram2D) -> Self {
        let class = HistogramClass::from_name(&h.class_name)
            .filter(|c| c.dimension() == 2)
            .unwrap_or(TH2D);
        let mut w = Histogram::new_2d(
            class,
            h.name.clone(),
            h.title.clone(),
            Axis::of(&h.x_axis),
            Axis::of(&h.y_axis),
        );
        w.x_title = h.x_axis.title.clone();
        w.y_title = h.y_axis.title.clone();
        w.z_title = h.z_axis.title.clone();
        w.labels = [h.x_axis.labels.clone(), h.y_axis.labels.clone(), Vec::new()];
        w.contents = h.contents.clone();
        w.sumw2 = h.sumw2.clone();
        w.entries = Some(h.entries);
        w.stats = Some(h.stored_stats().to_vec());
        w.bin_error_option = h.bin_error_option;
        w
    }
}

impl From<&Histogram3D> for Histogram {
    /// The histogram as read, to write back: as for [`Histogram1D`], with the binning, title and labels of its
    /// three axes and the eleven stored sums.
    fn from(h: &Histogram3D) -> Self {
        let class = HistogramClass::from_name(&h.class_name)
            .filter(|c| c.dimension() == 3)
            .unwrap_or(TH3D);
        let mut w = Histogram::new_3d(
            class,
            h.name.clone(),
            h.title.clone(),
            Axis::of(&h.x_axis),
            Axis::of(&h.y_axis),
            Axis::of(&h.z_axis),
        );
        w.x_title = h.x_axis.title.clone();
        w.y_title = h.y_axis.title.clone();
        w.z_title = h.z_axis.title.clone();
        w.labels = [
            h.x_axis.labels.clone(),
            h.y_axis.labels.clone(),
            h.z_axis.labels.clone(),
        ];
        w.contents = h.contents.clone();
        w.sumw2 = h.sumw2.clone();
        w.entries = Some(h.entries);
        w.stats = Some(h.stored_stats().to_vec());
        w.bin_error_option = h.bin_error_option;
        w
    }
}

impl StoredObject for Histogram {
    fn what(&self) -> &'static str {
        "histogram"
    }

    fn label(&self) -> Label<'_> {
        Label {
            class: self.class.name(),
            name: &self.name,
            title: &self.title,
        }
    }

    fn check(&self) -> Result<(), WriteError> {
        self.check_as(self.class.name(), [4, 7, 11][self.class.dimension() - 1])
    }

    fn record(&self, key_len: usize) -> Vec<u8> {
        let (entries, s) = self.statistics();
        let mut b = Buf::default();
        self.write(&mut b, &mut Classes::new(key_len), entries, &s);
        b.0
    }

    fn classes(&self) -> Vec<(&'static str, i32)> {
        let mut classes = vec![
            (self.class.name(), self.class.version() as i32),
            ("TH1", 8),
            ("TAxis", 10),
            ("TAttAxis", 4),
            ("TAttLine", 2),
            ("TAttFill", 2),
            ("TAttMarker", 3),
            ("TNamed", 1),
            ("TObject", 1),
            ("TList", 5),
        ];
        match self.class.dimension() {
            2 => classes.push(("TH2", 5)),
            3 => classes.extend([("TH3", 6), ("TAtt3D", 1)]),
            _ => {}
        }
        if self.labels.iter().any(|labels| !labels.is_empty()) {
            classes.extend([("THashList", 0), ("TObjString", 1)]);
        }
        classes
    }
}
