//! `TH1F` and `TH1D` records, as ROOT 6 streams them: `TH1F` version 3 (or `TH1D` version 3) holding its `TH1`
//! base (version 8) and then a `TArrayF` (or `TArrayD`) of the `fNcells` contents.

use super::buf::{Buf, MUST_CLEANUP};
use super::{check_key, check_name, WriteError, MAX_OBJECT_SIZE};
use crate::histogram::{BinErrorOption, Histogram1D};

/// Which class a histogram is written as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistogramClass {
    /// `TH1F`: contents stored as 32-bit floats (`fSumw2` stays 64-bit).
    TH1F,
    /// `TH1D`: contents stored as 64-bit floats.
    TH1D,
}

impl HistogramClass {
    /// The class name written in the key, `TH1F` or `TH1D`.
    pub fn name(self) -> &'static str {
        match self {
            HistogramClass::TH1F => "TH1F",
            HistogramClass::TH1D => "TH1D",
        }
    }
}

/// The x axis of a histogram (`TAxis`).
#[derive(Debug, Clone, PartialEq)]
pub enum Axis {
    /// `bins` equal bins from `min` to `max` (`fXbins` written empty).
    Fixed { bins: usize, min: f64, max: f64 },
    /// Bins between consecutive edges, so `edges.len() - 1` bins (`fXbins` holds the edges, `fXmin` and `fXmax`
    /// the first and last).
    Variable(Vec<f64>),
}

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
    fn center(&self, bin: usize) -> f64 {
        match self {
            Axis::Fixed { bins, min, max } => {
                let width = (max - min) / *bins as f64;
                min + (bin as f64 - 0.5) * width
            }
            Axis::Variable(edges) => edges[bin - 1] + 0.5 * (edges[bin] - edges[bin - 1]),
        }
    }

    fn check(&self, what: &str) -> Result<(), WriteError> {
        match self {
            Axis::Fixed { bins, min, max } => {
                if *bins < 1 {
                    return Err(WriteError::Invalid(format!("{what}: an axis needs at least one bin, not {bins}")));
                }
                if !(min.is_finite() && max.is_finite() && min < max) {
                    return Err(WriteError::Invalid(format!("{what}: the axis range [{min}, {max}] is not finite and increasing")));
                }
            }
            Axis::Variable(edges) => {
                if edges.len() < 2 {
                    return Err(WriteError::Invalid(format!("{what}: a variable axis needs at least two edges, not {}", edges.len())));
                }
                if let Some(e) = edges.iter().find(|e| !e.is_finite()) {
                    return Err(WriteError::Invalid(format!("{what}: the axis edge {e} is not finite")));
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
            return Err(WriteError::Invalid(format!("{what}: {} bins do not fit a TH1", self.bins())));
        }
        Ok(())
    }
}

/// A one-dimensional histogram to write, laid out as the reader's [`Histogram1D`]: `contents` and `sumw2` hold all
/// `bins + 2` cells, underflow first and overflow last.
///
/// Non-finite contents and sums of squared weights (NaN, infinities) are written as given, as ROOT allows; the axis
/// must be finite. A `TH1F` stores its contents as 32-bit floats: each is rounded to the nearest `f32`, and a finite
/// content beyond the `f32` range is refused rather than written as an infinity.
///
/// The statistics stored with the histogram (`fTsumw`, `fTsumw2`, `fTsumwx`, `fTsumwx2`) are `stats` when given,
/// as for a histogram read from a file, whose sums ROOT accumulated fill by fill. Otherwise they are those
/// `TH1::ResetStats` computes from the bins: over the bins between underflow and overflow, the sum of the contents
/// (as stored, so rounded to `f32` for a `TH1F`), of the squared errors (`fSumw2`, or the absolute content without
/// it), of content times bin centre, and of content times centre squared. `fEntries` is `entries` when given;
/// otherwise also as `TH1::ResetStats` sets it: the effective number of entries `fTsumw² / fTsumw2` when the
/// histogram keeps `fSumw2` and both sums are positive, and `|fTsumw|` otherwise.
///
/// The computed sums are accumulated in the order ROOT 6.38's `TH1::GetStats` and `TAxis::GetBinCenter` compute
/// them, one rounding per operation. A ROOT compiled to fuse multiplications into additions (as on arm64) rounds
/// less often, so its own sums can differ from these in the last digits.
#[derive(Debug, Clone, PartialEq)]
pub struct Histogram {
    pub class: HistogramClass,
    /// The key and object name: not empty, without `/`.
    pub name: String,
    pub title: String,
    pub axis: Axis,
    /// `fXaxis.fTitle`.
    pub x_title: String,
    /// `fYaxis.fTitle`.
    pub y_title: String,
    /// The `bins + 2` cell contents: underflow, the bins, overflow.
    pub contents: Vec<f64>,
    /// `fSumw2`: the `bins + 2` sums of squared weights, or empty to write none (errors are then Poisson, the square
    /// root of the content).
    pub sumw2: Vec<f64>,
    /// `fEntries`; `None` to have it computed as described above.
    pub entries: Option<f64>,
    /// `fTsumw`, `fTsumw2`, `fTsumwx` and `fTsumwx2` to store as they are; `None` to have them computed from the
    /// bins as described above. Given sums describe the bins they were accumulated with: set this to `None` after
    /// changing `contents` or `sumw2` by hand (`with_values` and `with_variances` do).
    pub stats: Option<[f64; 4]>,
    /// `fBinStatErrOpt`: how ROOT computes the error of a bin when the histogram has no `fSumw2`.
    pub bin_error_option: BinErrorOption,
}

impl Histogram {
    /// An empty histogram (every cell 0, no `fSumw2`, no axis titles).
    pub fn new(class: HistogramClass, name: impl Into<String>, title: impl Into<String>, axis: Axis) -> Self {
        let cells = axis.bins() + 2;
        Histogram {
            class,
            name: name.into(),
            title: title.into(),
            axis,
            x_title: String::new(),
            y_title: String::new(),
            contents: vec![0.0; cells],
            sumw2: Vec::new(),
            entries: None,
            stats: None,
            bin_error_option: BinErrorOption::Normal,
        }
    }

    /// The same histogram with these bin contents (without underflow and overflow, which are set to 0). Statistics
    /// given in `stats` described the old bins and are dropped, so they are computed from the new ones; `entries`
    /// stays as it is.
    pub fn with_values(mut self, values: &[f64]) -> Self {
        self.contents = flows(values);
        self.stats = None;
        self
    }

    /// The same histogram with `fSumw2` set from these squared errors of the bins (without underflow and overflow,
    /// whose sums are set to 0). Statistics given in `stats` are dropped, as by `with_values`.
    pub fn with_variances(mut self, variances: &[f64]) -> Self {
        self.sumw2 = flows(variances);
        self.stats = None;
        self
    }

    /// The contents as stored: rounded to `f32` for a `TH1F`.
    fn stored(&self) -> Vec<f64> {
        match self.class {
            HistogramClass::TH1F => self.contents.iter().map(|&c| c as f32 as f64).collect(),
            HistogramClass::TH1D => self.contents.clone(),
        }
    }

    /// `fEntries` and (`fTsumw`, `fTsumw2`, `fTsumwx`, `fTsumwx2`), as documented on the type.
    pub fn statistics(&self) -> (f64, [f64; 4]) {
        let s = self.stats.unwrap_or_else(|| self.sums());
        let entries = self.entries.unwrap_or(if !self.sumw2.is_empty() && s[0] > 0.0 && s[1] > 0.0 { s[0] * s[0] / s[1] } else { s[0].abs() });
        (entries, s)
    }

    /// (`fTsumw`, `fTsumw2`, `fTsumwx`, `fTsumwx2`) from the bins, as `TH1::ResetStats` computes them.
    fn sums(&self) -> [f64; 4] {
        let contents = self.stored();
        let mut s = [0.0; 4];
        for (bin, &w) in contents.iter().enumerate().take(self.axis.bins() + 1).skip(1) {
            let x = self.axis.center(bin);
            // TH1::GetBinError: the root of fSumw2, or of the absolute content without it. TH1::GetStats squares it
            // again, so the sum is rounded as ROOT's is.
            let err = if self.sumw2.is_empty() { w.abs().sqrt() } else { self.sumw2.get(bin).copied().unwrap_or(0.0).sqrt() };
            s[0] += w;
            s[1] += err * err;
            s[2] += w * x;
            s[3] += w * x * x;
        }
        s
    }

    pub(crate) fn check(&self) -> Result<(), WriteError> {
        let what = format!("histogram {:?}", self.name);
        check_name(&self.name, "histogram")?;
        check_key(self.class.name(), &self.name, &self.title)?;
        self.axis.check(&what)?;
        let cells = self.axis.bins() + 2;
        if self.contents.len() != cells {
            return Err(WriteError::Invalid(format!(
                "{what}: {} contents for {} bins; contents hold {cells} cells, underflow and overflow included",
                self.contents.len(),
                self.axis.bins()
            )));
        }
        if !self.sumw2.is_empty() && self.sumw2.len() != cells {
            return Err(WriteError::Invalid(format!(
                "{what}: {} sums of squared weights for {} bins; there are none or {cells}, underflow and overflow included",
                self.sumw2.len(),
                self.axis.bins()
            )));
        }
        // the record: the cells, the sums of squared weights, the edges, the strings, and under 1 kB of other fields
        let width: u64 = if self.class == HistogramClass::TH1F { 4 } else { 8 };
        let edges = if let Axis::Variable(edges) = &self.axis { edges.len() } else { 0 };
        let strings = self.name.len() + self.title.len() + self.x_title.len() + self.y_title.len();
        let size = cells as u64 * width + (self.sumw2.len() as u64 + edges as u64) * 8 + strings as u64 + 1024;
        if size > MAX_OBJECT_SIZE as u64 {
            return Err(WriteError::Invalid(format!("{what}: its record would take about {size} bytes; an object holds at most {MAX_OBJECT_SIZE}")));
        }
        if self.class == HistogramClass::TH1F {
            if let Some(k) = self.contents.iter().position(|c| c.is_finite() && (*c as f32).is_infinite()) {
                return Err(WriteError::Invalid(format!("{what}: content {} of cell {k} does not fit a TH1F (32-bit floats)", self.contents[k])));
            }
        }
        Ok(())
    }

    /// The object record (what follows the key header).
    pub(crate) fn record(&self) -> Vec<u8> {
        let (entries, s) = self.statistics();
        let bins = self.axis.bins();
        let mut b = Buf::default();
        b.versioned(3, |b| {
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
                b.i32(bins as i32 + 2);
                // ROOT's TH1 constructor sets the y axis title offset to 0, the others keep 1
                taxis(b, "xaxis", &self.x_title, &self.axis, 1.0);
                taxis(b, "yaxis", &self.y_title, &Axis::Fixed { bins: 1, min: 0.0, max: 1.0 }, 0.0);
                taxis(b, "zaxis", "", &Axis::Fixed { bins: 1, min: 0.0, max: 1.0 }, 1.0);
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
            b.i32(bins as i32 + 2);
            match self.class {
                HistogramClass::TH1F => {
                    for c in &self.contents {
                        b.f32(*c as f32);
                    }
                }
                HistogramClass::TH1D => {
                    for c in &self.contents {
                        b.f64(*c);
                    }
                }
            }
        });
        b.0
    }
}

/// `[0, values..., 0]`.
fn flows(values: &[f64]) -> Vec<f64> {
    let mut v = Vec::with_capacity(values.len() + 2);
    v.push(0.0);
    v.extend_from_slice(values);
    v.push(0.0);
    v
}

/// `TAxis` version 10 with ROOT's default `TAttAxis` (version 4).
fn taxis(b: &mut Buf, name: &str, title: &str, axis: &Axis, title_offset: f32) {
    let (min, max) = axis.range();
    b.versioned(10, |b| {
        b.tnamed(name, title, 0);
        b.versioned(4, |b| {
            // fNdivisions, fAxisColor, fLabelColor, fLabelFont, fLabelOffset, fLabelSize, fTickLength,
            // fTitleOffset, fTitleSize, fTitleColor, fTitleFont
            b.i32(510).i16(1).i16(1).i16(42).f32(0.005).f32(0.035).f32(0.03).f32(title_offset).f32(0.035).i16(1).i16(42);
        });
        b.i32(axis.bins() as i32).f64(min).f64(max);
        match axis {
            Axis::Fixed { .. } => b.array_d(&[]),
            Axis::Variable(edges) => b.array_d(edges),
        };
        b.i32(0).i32(0).u16(0).u8(0); // fFirst, fLast, fBits2, fTimeDisplay
        b.string(""); // fTimeFormat
        b.u32(0).u32(0); // fLabels, fModLabs
    });
}

impl From<&Histogram1D> for Histogram {
    /// The histogram as read, to write back: its name, title, binning, contents, `fSumw2`, `fEntries`, the stored
    /// statistics, the titles of its x and y axes and its bin error option. A `TH1F` is written as a `TH1F` and every
    /// other kind (`TH1D`, and the integer kinds `TH1C`, `TH1S`, `TH1I`, `TH1L`, whose counts a `TH1D` holds
    /// exactly as they were read) as a `TH1D`.
    ///
    /// Not carried, since this writer does not write them: bin labels, the drawing attributes of the histogram and
    /// its axes (ROOT's defaults are written), and what the reader does not keep either (the functions attached
    /// to the histogram, its drawing option, contour levels and fixed minimum and maximum).
    fn from(h: &Histogram1D) -> Self {
        Histogram {
            class: if h.class_name == "TH1F" { HistogramClass::TH1F } else { HistogramClass::TH1D },
            name: h.name.clone(),
            title: h.title.clone(),
            axis: if h.edges.is_empty() { Axis::Fixed { bins: h.bins, min: h.x_min, max: h.x_max } } else { Axis::Variable(h.edges.clone()) },
            x_title: h.x_axis.title.clone(),
            y_title: h.y_axis.title.clone(),
            contents: h.contents.clone(),
            sumw2: h.sumw2.clone(),
            entries: Some(h.entries),
            stats: Some([h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2]),
            bin_error_option: h.bin_error_option,
        }
    }
}
