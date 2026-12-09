//! Histograms of one, two and three dimensions (`TH1C`, `TH1S`, `TH1I`, `TH1L`, `TH1F`, `TH1D` and their `TH2` and
//! `TH3` counterparts): bin contents, sums of squared weights, axes with their titles and bin labels, and the
//! statistics ROOT keeps beside the bins.
//!
//! A `TH1D` is written as its `TH1` base (a byte-counted record) followed by a `TArrayD` of the `fNcells` contents
//! in ROOT's global-bin order; the other kinds likewise with a `TArrayC` (`i8`), `TArrayS` (`i16`), `TArrayI`
//! (`i32`), `TArrayL64` (`i64`) or `TArrayF` (`f32`). A `TH2x` puts a `TH2` record between (its `TH1` base,
//! `fScalefactor`, `fTsumwy`, `fTsumwy2`, `fTsumwxy`) and a `TH3x` a `TH3` record (its `TH1` and `TAtt3D` bases,
//! then `fTsumwy`, `fTsumwy2`, `fTsumwxy`, `fTsumwz`, `fTsumwz2`, `fTsumwxz`, `fTsumwyz`).
//!
//! Every record is read member by member and must end exactly at its byte count (a record with bytes left after its
//! last member is an error naming the class and version), except the `TAxis` versions read partially below.
//!
//! `TH1` is read whole: its `TNamed`, line, fill and marker attributes, `fNcells`, the three `TAxis` records,
//! `fBarOffset`, `fBarWidth`, `fEntries`, `fTsumw`, `fTsumw2`, `fTsumwx`, `fTsumwx2`, `fMaximum`, `fMinimum`,
//! `fNormFactor`, `fContour`, `fSumw2`, `fOption`, `fFunctions` (skipped by its byte count), `fBufferSize` and
//! `fBuffer`; from version 7 `fBinStatErrOpt`, and in version 8 `fStatOverflows`. `TAxis` versions 9 and 10 are read
//! whole: `TNamed`, `TAttAxis` (version 4), `fNbins`, `fXmin`, `fXmax`, `fXbins`, `fFirst`, `fLast`, `fBits2`,
//! `fTimeDisplay`, `fTimeFormat`, `fLabels` (a `THashList` of `TObjString`s whose `fUniqueID` is the bin) and, in
//! version 10, `fModLabs` (skipped). A histogram whose fills are still in its buffer (`fBuffer[0]`, the number of
//! buffered fills, is positive) is refused, since its bins do not hold them; once `TH1::BufferEmpty` has moved them
//! into the bins `fBuffer[0]` is negative and the histogram is read.
//!
//! The class versions read, by the ROOT release that writes them (from ROOT's headers at each release and the
//! streamer records of files those releases wrote; within each range the members are the same):
//!
//! | ROOT          | `TAxis` | `TH1` | `TH1x` | `TH2` | `TH2x` | `TH3` | `TH3x` | `TProfile` | `TProfile2D` |
//! |---------------|---------|-------|--------|-------|--------|-------|--------|------------|--------------|
//! | 5.22 to 5.28  | 9       | 6     | 1      | 4     | 3      | 5     | 3      | 6          | 7            |
//! | 5.34, 6.02    | 9       | 7     | 1      | 4     | 3      | 5     | 3      | 6          | 7            |
//! | 6.06          | 9       | 7     | 2      | 4     | 3      | 5     | 3      | 6          | 7            |
//! | 6.10          | 10      | 7     | 2      | 4     | 3      | 5     | 3      | 6          | 7            |
//! | 6.12          | 10      | 8     | 2      | 4     | 3      | 5     | 3      | 6          | 7            |
//! | 6.14 to 6.38  | 10      | 8     | 3      | 5     | 4      | 6     | 4      | 7          | 8            |
//!
//! (`TH1x` is `TH1C`, `TH1S`, `TH1I`, `TH1F` and `TH1D`, likewise `TH2x` and `TH3x`; the `L` kinds, from ROOT 6.32,
//! are version 0.) `TAxis` versions 6 to 8, which only histograms of `TH1` version 6 from before ROOT 5.22 hold, are
//! read as hep-root 0.2 read them, up to `fXbins` and without labels, the rest skipped by the byte count; that layout
//! is not verified against files. Any other version is refused with `Error::Unsupported` naming the class.
//!
//! Contents of integer histograms are widened to `f64`; a count above 2^53 in a `TH1L`, `TH2L` or `TH3L` is
//! rounded to the nearest `f64`.
//!
//! Geant4's analysis manager writes ROOT files with its own writer (`tools::wroot`, in Geant4's
//! `source/externals/g4tools/include/tools/wroot/streamers`), not with ROOT. Its histograms differ from ROOT's in two
//! ways: the records of the histogram classes themselves (`TH1F`, `TH1D`, `TH2F`, `TH2D`, `TH3F`, `TH3D`, `TH1`,
//! `TH2`, `TH3`, `TProfile`, `TProfile2D`) have a version but no byte count, and they are the class versions of ROOT 3
//! (described by the `StreamerInfo` the file carries): `TH1F` and `TH1D` 1, `TH2F`, `TH2D`, `TH3F` and `TH3D` 3, `TH1`
//! 3, `TH2` 3, `TH3` 4, and `TAxis` 6 (with a byte count). `TH1` version 3 ends with `fFunctions` (an empty `TList`):
//! it has no `fBufferSize`, `fBuffer`, `fBinStatErrOpt` or `fStatOverflows`. `TAxis` version 6 ends with `fFirst`,
//! `fLast`, `fTimeDisplay` and `fTimeFormat`: it has no `fBits2` and no labels. A histogram whose outer record has no
//! byte count is read in this layout, with exactly these versions and only the `F` and `D` kinds (the only ones
//! `tools::wroot` writes); since nothing in it says where a record ends, the histogram must end exactly at the end
//! of the key's object. Anything else without a byte count is refused.

use crate::cursor::Cursor;
use crate::error::{Error, Result};
use crate::streamed::{array_f64, count, counted_f64, counted_version, exact, finish, object_strings, pointer, skip_pointer, tnamed, values, Pointer};

/// Maximum uniform bin count accepted on an unused axis (e.g. `y`/`z` of a `TH1`/`TProfile` or
/// `z` of a `TH2`/`TProfile2D`) when `fXbins` is empty; ROOT defaults unused axes to 1 bin.
pub const MAX_UNUSED_AXIS_BINS: usize = 1_000_000;

/// `TAttAxis` (version 4): how an axis is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AxisAttributes {
    /// `fNdivisions` (`10000 * n3 + 100 * n2 + n1`).
    pub ndivisions: i32,
    pub axis_color: i16,
    pub label_color: i16,
    pub label_font: i16,
    pub label_offset: f32,
    pub label_size: f32,
    pub tick_length: f32,
    pub title_offset: f32,
    pub title_size: f32,
    pub title_color: i16,
    pub title_font: i16,
}

/// A `TAxis`, as written.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Axis {
    /// `fName`: `xaxis`, `yaxis` or `zaxis`.
    pub name: String,
    /// `fTitle`: the axis title.
    pub title: String,
    /// `fNbins`: the bins between underflow and overflow.
    pub bins: usize,
    /// `fXmin`: the low edge of the first bin.
    pub min: f64,
    /// `fXmax`: the high edge of the last bin.
    pub max: f64,
    /// `fXbins`: the `bins + 1` edges of a variable-width axis; empty for fixed-width bins.
    pub edges: Vec<f64>,
    /// `fLabels`: (bin, label) for each labelled bin, in the order of the list (the bin is the `TObjString`'s
    /// `fUniqueID`, as `TAxis::SetBinLabel` sets it). Empty when no bin is labelled.
    pub labels: Vec<(usize, String)>,
    pub attributes: AxisAttributes,
}

impl Axis {
    /// The label of `bin` (1 to `bins`), if it has one.
    pub fn label(&self, bin: usize) -> Option<&str> {
        self.labels.iter().find(|(b, _)| *b == bin).map(|(_, l)| l.as_str())
    }

    /// The `bins + 1` bin edges: `edges` for a variable-width axis, otherwise `min + i * (max - min) / bins`, as
    /// `TAxis::GetBinLowEdge` computes them. Returns an empty vector when `edges` is empty and `bins == 0`.
    pub fn bin_edges(&self) -> Vec<f64> {
        if !self.edges.is_empty() {
            return self.edges.clone();
        }
        if self.bins == 0 {
            return Vec::new();
        }
        let width = (self.max - self.min) / self.bins as f64;
        (0..=self.bins).map(|i| self.min + i as f64 * width).collect()
    }
}

/// `TH1::fBinStatErrOpt`: how ROOT computes the error of an unweighted bin (`Normal` for `TH1` version 6, which has
/// no such member).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BinErrorOption {
    /// `kNormal`: the square root of the content.
    #[default]
    Normal,
    /// `kPoisson`: a Poisson interval at 68.3%.
    Poisson,
    /// `kPoisson2`: a Poisson interval at 95%.
    Poisson2,
}

/// A one-dimensional histogram (`TH1C`, `TH1S`, `TH1I`, `TH1L`, `TH1F`, `TH1D`), as written.
#[derive(Debug, Clone, PartialEq)]
pub struct Histogram1D {
    /// `TH1C`, `TH1S`, `TH1I`, `TH1L`, `TH1F` or `TH1D` (`TProfile` for the base of a `Profile`).
    pub class_name: String,
    pub name: String,
    pub title: String,
    /// `fXaxis.fNbins`: the bins between underflow and overflow.
    pub bins: usize,
    pub x_min: f64,
    pub x_max: f64,
    /// `fXaxis.fXbins`: the `bins + 1` edges of a variable-width axis; empty for fixed-width bins.
    pub edges: Vec<f64>,
    /// `fEntries`.
    pub entries: f64,
    /// The `fNcells = bins + 2` contents: underflow, the bins, overflow (a `TH1F`'s float32 values widened exactly,
    /// integer contents widened to `f64`, rounded above 2^53).
    pub contents: Vec<f64>,
    /// `fSumw2`, one sum of squared weights per cell; empty when the histogram did not keep them (`TH1::Sumw2` off).
    pub sumw2: Vec<f64>,
    /// `fXaxis` whole: title, bin labels and drawing attributes besides the bins and range above.
    pub x_axis: Axis,
    /// `fYaxis` (one bin for a one-dimensional histogram; its title is the y axis title).
    pub y_axis: Axis,
    /// `fZaxis`.
    pub z_axis: Axis,
    /// `fTsumw`: the sum of weights of the fills inside the axis range.
    pub tsumw: f64,
    /// `fTsumw2`: the sum of squared weights.
    pub tsumw2: f64,
    /// `fTsumwx`: the sum of weight times x.
    pub tsumwx: f64,
    /// `fTsumwx2`: the sum of weight times x squared.
    pub tsumwx2: f64,
    /// `fBinStatErrOpt`.
    pub bin_error_option: BinErrorOption,
}

impl Histogram1D {
    /// The contents of the bins, without underflow and overflow.
    pub fn values(&self) -> &[f64] {
        &self.contents[1..=self.bins]
    }

    /// The squared error of each bin (without underflow and overflow), as `TH1::GetBinError` gives it with the
    /// `Normal` bin error option: the sum of squared weights when the histogram keeps `fSumw2`, otherwise the
    /// absolute content (Poisson).
    pub fn variances(&self) -> Vec<f64> {
        if self.sumw2.is_empty() {
            self.values().iter().map(|v| v.abs()).collect()
        } else {
            self.sumw2[1..=self.bins].to_vec()
        }
    }

    /// The error of each bin (without underflow and overflow): the square root of `variances`.
    pub fn errors(&self) -> Vec<f64> {
        self.variances().iter().map(|v| v.sqrt()).collect()
    }
}

/// A two-dimensional histogram (`TH2C`, `TH2S`, `TH2I`, `TH2L`, `TH2F`, `TH2D`), as written.
///
/// `contents` and `sumw2` hold `(nx + 2) * (ny + 2)` cells in ROOT's global-bin order: the cell of x bin `ix` and
/// y bin `iy` (0 is underflow, `bins + 1` overflow) is `ix + (nx + 2) * iy`.
#[derive(Debug, Clone, PartialEq)]
pub struct Histogram2D {
    /// `TH2C`, `TH2S`, `TH2I`, `TH2L`, `TH2F` or `TH2D` (`TProfile2D` for the base of a `Profile2D`).
    pub class_name: String,
    pub name: String,
    pub title: String,
    pub x_axis: Axis,
    pub y_axis: Axis,
    pub z_axis: Axis,
    /// `fEntries`.
    pub entries: f64,
    /// The cells, in global-bin order (integer contents widened to `f64`, rounded above 2^53).
    pub contents: Vec<f64>,
    /// `fSumw2`, one per cell; empty when the histogram did not keep them.
    pub sumw2: Vec<f64>,
    pub tsumw: f64,
    pub tsumw2: f64,
    pub tsumwx: f64,
    pub tsumwx2: f64,
    /// `fTsumwy`: the sum of weight times y.
    pub tsumwy: f64,
    /// `fTsumwy2`: the sum of weight times y squared.
    pub tsumwy2: f64,
    /// `fTsumwxy`: the sum of weight times x times y.
    pub tsumwxy: f64,
    /// `fBinStatErrOpt`.
    pub bin_error_option: BinErrorOption,
}

impl Histogram2D {
    /// The cell of x bin `ix` and y bin `iy` (0 to `bins + 1` on each axis): `ix + (nx + 2) * iy`.
    pub fn cell(&self, ix: usize, iy: usize) -> Option<usize> {
        let (nx, ny) = (self.x_axis.bins.saturating_add(2), self.y_axis.bins.saturating_add(2));
        (ix < nx && iy < ny).then(|| nx.checked_mul(iy)?.checked_add(ix))?
    }

    /// The squared error of a cell with the `Normal` bin error option: its sum of squared weights, or the
    /// absolute content without `fSumw2`.
    pub fn variance(&self, cell: usize) -> f64 {
        self.sumw2.get(cell).copied().unwrap_or_else(|| self.contents.get(cell).map_or(0.0, |v| v.abs()))
    }
}

/// A three-dimensional histogram (`TH3C`, `TH3S`, `TH3I`, `TH3L`, `TH3F`, `TH3D`), as written.
///
/// `contents` and `sumw2` hold `(nx + 2) * (ny + 2) * (nz + 2)` cells in ROOT's global-bin order: the cell of bins
/// `(ix, iy, iz)` is `ix + (nx + 2) * (iy + (ny + 2) * iz)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Histogram3D {
    /// `TH3C`, `TH3S`, `TH3I`, `TH3L`, `TH3F` or `TH3D`.
    pub class_name: String,
    pub name: String,
    pub title: String,
    pub x_axis: Axis,
    pub y_axis: Axis,
    pub z_axis: Axis,
    pub entries: f64,
    pub contents: Vec<f64>,
    pub sumw2: Vec<f64>,
    pub tsumw: f64,
    pub tsumw2: f64,
    pub tsumwx: f64,
    pub tsumwx2: f64,
    pub tsumwy: f64,
    pub tsumwy2: f64,
    pub tsumwxy: f64,
    /// `fTsumwz`: the sum of weight times z.
    pub tsumwz: f64,
    /// `fTsumwz2`: the sum of weight times z squared.
    pub tsumwz2: f64,
    /// `fTsumwxz`: the sum of weight times x times z.
    pub tsumwxz: f64,
    /// `fTsumwyz`: the sum of weight times y times z.
    pub tsumwyz: f64,
    pub bin_error_option: BinErrorOption,
}

impl Histogram3D {
    /// The cell of bins `(ix, iy, iz)` (0 to `bins + 1` on each axis): `ix + (nx + 2) * (iy + (ny + 2) * iz)`.
    pub fn cell(&self, ix: usize, iy: usize, iz: usize) -> Option<usize> {
        let (nx, ny, nz) = (self.x_axis.bins.saturating_add(2), self.y_axis.bins.saturating_add(2), self.z_axis.bins.saturating_add(2));
        (ix < nx && iy < ny && iz < nz).then(|| nx.checked_mul(ny.checked_mul(iz)?.checked_add(iy)?)?.checked_add(ix))?
    }

    /// The squared error of a cell with the `Normal` bin error option, as `Histogram2D::variance`.
    pub fn variance(&self, cell: usize) -> f64 {
        self.sumw2.get(cell).copied().unwrap_or_else(|| self.contents.get(cell).map_or(0.0, |v| v.abs()))
    }
}

/// A histogram of any dimension, as `parse_histogram` reads it.
#[derive(Debug, Clone, PartialEq)]
pub enum AnyHistogram {
    One(Histogram1D),
    Two(Histogram2D),
    Three(Histogram3D),
}

impl AnyHistogram {
    /// 1, 2 or 3.
    pub fn dimension(&self) -> usize {
        match self {
            AnyHistogram::One(_) => 1,
            AnyHistogram::Two(_) => 2,
            AnyHistogram::Three(_) => 3,
        }
    }

    pub fn class_name(&self) -> &str {
        match self {
            AnyHistogram::One(h) => &h.class_name,
            AnyHistogram::Two(h) => &h.class_name,
            AnyHistogram::Three(h) => &h.class_name,
        }
    }

    pub fn name(&self) -> &str {
        match self {
            AnyHistogram::One(h) => &h.name,
            AnyHistogram::Two(h) => &h.name,
            AnyHistogram::Three(h) => &h.name,
        }
    }

    /// All cells, with underflow and overflow, in global-bin order.
    pub fn contents(&self) -> &[f64] {
        match self {
            AnyHistogram::One(h) => &h.contents,
            AnyHistogram::Two(h) => &h.contents,
            AnyHistogram::Three(h) => &h.contents,
        }
    }

    /// `fSumw2`, one per cell, or empty.
    pub fn sumw2(&self) -> &[f64] {
        match self {
            AnyHistogram::One(h) => &h.sumw2,
            AnyHistogram::Two(h) => &h.sumw2,
            AnyHistogram::Three(h) => &h.sumw2,
        }
    }

    pub fn entries(&self) -> f64 {
        match self {
            AnyHistogram::One(h) => h.entries,
            AnyHistogram::Two(h) => h.entries,
            AnyHistogram::Three(h) => h.entries,
        }
    }

    /// The x, y and z axes.
    pub fn axes(&self) -> [&Axis; 3] {
        match self {
            AnyHistogram::One(h) => [&h.x_axis, &h.y_axis, &h.z_axis],
            AnyHistogram::Two(h) => [&h.x_axis, &h.y_axis, &h.z_axis],
            AnyHistogram::Three(h) => [&h.x_axis, &h.y_axis, &h.z_axis],
        }
    }
}

/// The dimension of a histogram class this module reads (`TH1C` ... `TH3D`), or `None`.
pub fn histogram_dimension(class: &str) -> Option<usize> {
    let rest = class.strip_prefix("TH")?;
    let (dimension, kind) = (rest.get(..1)?, rest.get(1..)?);
    if !matches!(kind, "C" | "S" | "I" | "L" | "F" | "D") {
        return None;
    }
    match dimension {
        "1" => Some(1),
        "2" => Some(2),
        "3" => Some(3),
        _ => None,
    }
}

/// Whether a key's class is a one-dimensional histogram this module reads (`TH1C`, `TH1S`, `TH1I`, `TH1L`, `TH1F`,
/// `TH1D`).
pub fn is_histogram1d(class: &str) -> bool {
    histogram_dimension(class) == Some(1)
}

/// Whether a key's class is a two-dimensional histogram this module reads (`TH2C` ... `TH2D`).
pub fn is_histogram2d(class: &str) -> bool {
    histogram_dimension(class) == Some(2)
}

/// Whether a key's class is a three-dimensional histogram this module reads (`TH3C` ... `TH3D`).
pub fn is_histogram3d(class: &str) -> bool {
    histogram_dimension(class) == Some(3)
}

/// How a histogram's records were written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layout {
    /// By ROOT: every record has a byte count.
    Root,
    /// By Geant4's `tools::wroot`: the histogram classes' records have none (see the module documentation).
    Geant4,
}

impl Layout {
    /// The layout of the record at the cursor: `Geant4` when its version has no byte count.
    pub(crate) fn of(c: &Cursor) -> Result<Layout> {
        Ok(if c.clone().version()?.end.is_some() { Layout::Root } else { Layout::Geant4 })
    }
}

/// The version header of a histogram class's record: in the ROOT layout with a byte count, returning (version,
/// end); in the Geant4 layout the version `geant4` without one, returning (version, `None`).
pub(crate) fn record(c: &mut Cursor, class: &str, layout: Layout, geant4: u16) -> Result<(u16, Option<usize>)> {
    if layout == Layout::Root {
        let (version, end) = counted_version(c, class)?;
        return Ok((version, Some(end)));
    }
    let header = c.version()?;
    if header.end.is_some() {
        return Err(c.error(format!("{class} with a byte count inside a histogram written without them (tools::wroot)")));
    }
    if header.version != geant4 {
        return Err(Error::Unsupported(format!("{class} class version {} without a byte count (tools::wroot writes version {geant4})", header.version)));
    }
    Ok((header.version, None))
}

/// The end of a histogram class's record: exactly at its byte count when it has one.
pub(crate) fn close(c: &mut Cursor, end: Option<usize>, class: &str, version: u16) -> Result<()> {
    match end {
        Some(end) => exact(c, end, class, version),
        None => Ok(()),
    }
}

/// `TAttAxis` version 4.
fn axis_attributes(c: &mut Cursor) -> Result<AxisAttributes> {
    let (version, end) = counted_version(c, "TAttAxis")?;
    if version != 4 {
        return Err(Error::Unsupported(format!("TAttAxis version {version}")));
    }
    let a = AxisAttributes {
        ndivisions: c.i32()?,
        axis_color: c.i16()?,
        label_color: c.i16()?,
        label_font: c.i16()?,
        label_offset: c.f32()?,
        label_size: c.f32()?,
        tick_length: c.f32()?,
        title_offset: c.f32()?,
        title_size: c.f32()?,
        title_color: c.i16()?,
        title_font: c.i16()?,
    };
    finish(c, end, "TAttAxis")?;
    Ok(a)
}

/// A `TAxis`: versions 9 and 10 whole (9 has no `fModLabs`); versions 6 to 8 up to `fXbins` only, without labels,
/// and the rest skipped by the byte count; in the Geant4 layout version 6 only, whole.
fn axis(c: &mut Cursor, layout: Layout) -> Result<Axis> {
    let (version, end) = counted_version(c, "TAxis")?;
    if !(6..=10).contains(&version) || (layout == Layout::Geant4 && version != 6) {
        return Err(Error::Unsupported(format!("TAxis version {version}")));
    }
    let (name, title, _) = tnamed(c)?;
    let attributes = axis_attributes(c)?;
    let bins = c.i32()?;
    if bins < 1 {
        return Err(c.error(format!("axis {name} with {bins} bins")));
    }
    let bins = bins as usize;
    let min = c.f64()?;
    let max = c.f64()?;
    let edges = array_f64(c, "TAxis::fXbins")?;
    if !edges.is_empty() && bins.checked_add(1) != Some(edges.len()) {
        return Err(c.error(format!("axis {name}: {} edges for {bins} bins", edges.len())));
    }
    let mut labels = Vec::new();
    if layout == Layout::Geant4 {
        let _first = c.i32()?;
        let _last = c.i32()?;
        let _time_display = c.u8()?;
        let _time_format = c.string()?;
        exact(c, end, "TAxis", version)?;
        return Ok(Axis { name, title, bins, min, max, edges, labels, attributes });
    }
    if version < 9 {
        finish(c, end, "TAxis")?;
        return Ok(Axis { name, title, bins, min, max, edges, labels, attributes });
    }
    let _first = c.i32()?;
    let _last = c.i32()?;
    let _bits2 = c.u16()?;
    let _time_display = c.u8()?;
    let _time_format = c.string()?;
    if let Pointer::Object { class, end } = pointer(c)? {
        if class != "THashList" && class != "TList" {
            return Err(c.error(format!("axis {name}: labels in a {class}")));
        }
        for (bin, label) in object_strings(c)? {
            labels.push((bin as usize, label));
        }
        finish(c, end, "TAxis::fLabels")?;
    }
    if version == 10 {
        skip_pointer(c)?;
    }
    exact(c, end, "TAxis", version)?;
    Ok(Axis { name, title, bins, min, max, edges, labels, attributes })
}

/// What the `TH1` base holds.
struct Th1 {
    name: String,
    title: String,
    cells: usize,
    axes: [Axis; 3],
    entries: f64,
    stats: [f64; 4],
    sumw2: Vec<f64>,
    bin_error_option: BinErrorOption,
}

/// The `TH1` base record at the cursor, read whole: versions 6 to 8, or 3 in the Geant4 layout.
fn th1(c: &mut Cursor, layout: Layout) -> Result<Th1> {
    let (version, end) = record(c, "TH1", layout, 3)?;
    if layout == Layout::Root && version < 6 {
        return Err(Error::Unsupported(format!("TH1 class version {version} (written before ROOT 5.10)")));
    }
    if version > 8 {
        return Err(Error::Unsupported(format!("TH1 class version {version}")));
    }
    let (name, title, _) = tnamed(c)?;
    c.skip_versioned("TAttLine")?;
    c.skip_versioned("TAttFill")?;
    c.skip_versioned("TAttMarker")?;
    let cells = count(c, "TH1::fNcells")?;
    let axes = [axis(c, layout)?, axis(c, layout)?, axis(c, layout)?];
    let _bar_offset = c.i16()?;
    let _bar_width = c.i16()?;
    let entries = c.f64()?;
    let stats = [c.f64()?, c.f64()?, c.f64()?, c.f64()?];
    let _maximum = c.f64()?;
    let _minimum = c.f64()?;
    let _norm_factor = c.f64()?;
    let _contour = array_f64(c, "TH1::fContour")?;
    let sumw2 = array_f64(c, "TH1::fSumw2")?;
    let _option = c.string()?;
    c.skip_versioned("TH1::fFunctions")?;
    // Version 3 ends with fFunctions.
    if layout == Layout::Geant4 {
        return Ok(Th1 { name, title, cells, axes, entries, stats, sumw2, bin_error_option: BinErrorOption::Normal });
    }
    let buffer_size = count(c, "TH1::fBufferSize")?;
    // fBuffer[0] is the number of fills held in the buffer: positive while they are not in the bins yet, minus that
    // number once TH1::BufferEmpty has filled them in and kept the buffer.
    if let Some(buffer) = counted_f64(c, buffer_size, "TH1::fBuffer")? {
        if buffer.first().is_some_and(|&n| n > 0.0) {
            return Err(Error::Unsupported(format!("histogram {name} written with {} fills still in its buffer (TH1::SetBuffer)", buffer[0])));
        }
    }
    // Version 6 ends with fBuffer, version 7 adds fBinStatErrOpt and version 8 fStatOverflows.
    let mut bin_error_option = BinErrorOption::Normal;
    if version >= 7 {
        bin_error_option = match c.i32()? {
            0 => BinErrorOption::Normal,
            1 => BinErrorOption::Poisson,
            2 => BinErrorOption::Poisson2,
            other => return Err(c.error(format!("histogram {name}: bin error option {other}"))),
        };
    }
    if version == 8 {
        let _stat_overflows = c.i32()?;
    }
    close(c, end, "TH1", version)?;
    Ok(Th1 { name, title, cells, axes, entries, stats, sumw2, bin_error_option })
}

/// The `TArrayX` base after the histogram record: `fN`, then the contents of the kind the class name ends in.
fn contents(c: &mut Cursor, class: &str, cells: usize) -> Result<Vec<f64>> {
    let n = count(c, "contents")?;
    if n != cells {
        return Err(c.error(format!("{n} contents for {cells} cells")));
    }
    let what = "contents";
    match class.as_bytes().last() {
        Some(b'C') => values(c, n, 1, what, |c| c.u8().map(|v| f64::from(v as i8))),
        Some(b'S') => values(c, n, 2, what, |c| c.i16().map(f64::from)),
        Some(b'I') => values(c, n, 4, what, |c| c.i32().map(f64::from)),
        Some(b'L') => values(c, n, 8, what, |c| c.i64().map(|v| v as f64)),
        Some(b'F') => values(c, n, 4, what, |c| c.f32().map(f64::from)),
        Some(b'D') => values(c, n, 8, what, |c| c.f64()),
        _ => Err(c.error(format!("{class} has no content kind"))),
    }
}

/// The outer record of a `THnX` class: versions 1 to 3 for one-dimensional `C`, `S`, `I`, `F`, `D` kinds, 3 to 4
/// for two and three dimensions (the same two bases in each), 0 for the `L` kinds; in the Geant4 layout 1 for `TH1F`
/// and `TH1D`, 3 for `TH2F`, `TH2D`, `TH3F` and `TH3D`. Returns (version, end).
pub(crate) fn outer(c: &mut Cursor, class: &str, dimension: usize, layout: Layout) -> Result<(u16, Option<usize>)> {
    if layout == Layout::Geant4 {
        if !class.ends_with(['F', 'D']) {
            return Err(Error::Unsupported(format!("{class} without a byte count (tools::wroot writes only F and D kinds)")));
        }
        return record(c, class, layout, if dimension == 1 { 1 } else { 3 });
    }
    let (version, end) = counted_version(c, class)?;
    let accepted = if class.ends_with('L') {
        0..=0
    } else if dimension == 1 {
        1..=3
    } else {
        3..=4
    };
    if !accepted.contains(&version) {
        return Err(Error::Unsupported(format!("{class} class version {version}")));
    }
    Ok((version, Some(end)))
}

fn check_cells(c: &Cursor, th1: &Th1, dimension: usize) -> Result<()> {
    for unused in th1.axes.iter().skip(dimension) {
        if unused.edges.is_empty() && unused.bins > MAX_UNUSED_AXIS_BINS {
            return Err(c.error(format!(
                "unused axis {} has {} uniform bins (maximum {MAX_UNUSED_AXIS_BINS})",
                unused.name, unused.bins
            )));
        }
    }
    let expected = th1.axes.iter().take(dimension).try_fold(1usize, |n, a| n.checked_mul(a.bins.checked_add(2)?));
    if expected != Some(th1.cells) {
        return Err(c.error(format!("{} cells for axes of {:?} bins: not a {dimension}-dimensional histogram", th1.cells, th1.axes.iter().map(|a| a.bins).collect::<Vec<_>>())));
    }
    if !th1.sumw2.is_empty() && th1.sumw2.len() != th1.cells {
        return Err(c.error(format!("{} sums of squared weights for {} cells", th1.sumw2.len(), th1.cells)));
    }
    Ok(())
}

/// The `TH1` record and contents of a one-dimensional histogram of `class` (also a `TProfile`'s `TH1D` base).
pub(crate) fn read_histogram1d(c: &mut Cursor, class: &str, content_class: &str, layout: Layout) -> Result<Histogram1D> {
    let th1 = th1(c, layout)?;
    check_cells(c, &th1, 1)?;
    let contents = contents(c, content_class, th1.cells)?;
    let [x_axis, y_axis, z_axis] = th1.axes;
    let [tsumw, tsumw2, tsumwx, tsumwx2] = th1.stats;
    Ok(Histogram1D {
        class_name: class.to_string(),
        name: th1.name,
        title: th1.title,
        bins: x_axis.bins,
        x_min: x_axis.min,
        x_max: x_axis.max,
        edges: x_axis.edges.clone(),
        entries: th1.entries,
        contents,
        sumw2: th1.sumw2,
        x_axis,
        y_axis,
        z_axis,
        tsumw,
        tsumw2,
        tsumwx,
        tsumwx2,
        bin_error_option: th1.bin_error_option,
    })
}

/// The `TH2` record (version 4 or 5, 3 in the Geant4 layout) and contents of a two-dimensional histogram (also a
/// `TProfile2D`'s `TH2D` base).
pub(crate) fn read_histogram2d(c: &mut Cursor, class: &str, content_class: &str, layout: Layout) -> Result<Histogram2D> {
    let (version, end) = record(c, "TH2", layout, 3)?;
    if layout == Layout::Root && !(4..=5).contains(&version) {
        return Err(Error::Unsupported(format!("TH2 class version {version}")));
    }
    let th1 = th1(c, layout)?;
    let _scale_factor = c.f64()?;
    let (tsumwy, tsumwy2, tsumwxy) = (c.f64()?, c.f64()?, c.f64()?);
    close(c, end, "TH2", version)?;
    check_cells(c, &th1, 2)?;
    let contents = contents(c, content_class, th1.cells)?;
    let [x_axis, y_axis, z_axis] = th1.axes;
    let [tsumw, tsumw2, tsumwx, tsumwx2] = th1.stats;
    Ok(Histogram2D {
        class_name: class.to_string(),
        name: th1.name,
        title: th1.title,
        x_axis,
        y_axis,
        z_axis,
        entries: th1.entries,
        contents,
        sumw2: th1.sumw2,
        tsumw,
        tsumw2,
        tsumwx,
        tsumwx2,
        tsumwy,
        tsumwy2,
        tsumwxy,
        bin_error_option: th1.bin_error_option,
    })
}

/// The `TH3` record (version 5 or 6, 4 in the Geant4 layout) and contents of a three-dimensional histogram.
fn read_histogram3d(c: &mut Cursor, class: &str, layout: Layout) -> Result<Histogram3D> {
    let (version, end) = record(c, "TH3", layout, 4)?;
    if layout == Layout::Root && !(5..=6).contains(&version) {
        return Err(Error::Unsupported(format!("TH3 class version {version}")));
    }
    let th1 = th1(c, layout)?;
    let att3d = c.skip_versioned("TAtt3D")?;
    if att3d.version != 1 {
        return Err(Error::Unsupported(format!("TAtt3D version {}", att3d.version)));
    }
    let s = [c.f64()?, c.f64()?, c.f64()?, c.f64()?, c.f64()?, c.f64()?, c.f64()?];
    close(c, end, "TH3", version)?;
    check_cells(c, &th1, 3)?;
    let contents = contents(c, class, th1.cells)?;
    let [x_axis, y_axis, z_axis] = th1.axes;
    let [tsumw, tsumw2, tsumwx, tsumwx2] = th1.stats;
    Ok(Histogram3D {
        class_name: class.to_string(),
        name: th1.name,
        title: th1.title,
        x_axis,
        y_axis,
        z_axis,
        entries: th1.entries,
        contents,
        sumw2: th1.sumw2,
        tsumw,
        tsumw2,
        tsumwx,
        tsumwx2,
        tsumwy: s[0],
        tsumwy2: s[1],
        tsumwxy: s[2],
        tsumwz: s[3],
        tsumwz2: s[4],
        tsumwxz: s[5],
        tsumwyz: s[6],
        bin_error_option: th1.bin_error_option,
    })
}

/// A histogram of `class` read from the cursor's outer record on, in the layout of that record.
pub(crate) fn read_histogram(c: &mut Cursor, class: &str) -> Result<(AnyHistogram, Layout)> {
    let dimension = histogram_dimension(class).ok_or_else(|| c.error(format!("{class} is not a histogram (TH1, TH2 or TH3 of kind C, S, I, L, F or D)")))?;
    let layout = Layout::of(c)?;
    let (version, end) = outer(c, class, dimension, layout)?;
    let h = match dimension {
        1 => AnyHistogram::One(read_histogram1d(c, class, class, layout)?),
        2 => AnyHistogram::Two(read_histogram2d(c, class, class, layout)?),
        _ => AnyHistogram::Three(read_histogram3d(c, class, layout)?),
    };
    close(c, end, class, version)?;
    Ok((h, layout))
}

/// In the Geant4 layout, where no record says where it ends, the object must end exactly at the end of the key's
/// bytes.
pub(crate) fn whole(c: &Cursor, layout: Layout, class: &str) -> Result<()> {
    if layout == Layout::Geant4 && !c.at_end() {
        return Err(c.error(format!("{class} written without byte counts (tools::wroot): {} bytes left after its last member", c.remaining())));
    }
    Ok(())
}

/// The histogram of any dimension in a key's object bytes (`RootFile::read_object`); `class` is the key's class.
pub fn parse_histogram(class: &str, object: &[u8], origin: u64) -> Result<AnyHistogram> {
    let mut c = Cursor::new(object, origin);
    let (h, layout) = read_histogram(&mut c, class)?;
    whole(&c, layout, class)?;
    Ok(h)
}

/// The one-dimensional histogram in a key's object bytes (`RootFile::read_object`); `class` is the key's class name.
pub fn parse_histogram1d(class: &str, object: &[u8], origin: u64) -> Result<Histogram1D> {
    let c = Cursor::new(object, origin);
    if !is_histogram1d(class) {
        return Err(c.error(format!("{class} is not a one-dimensional histogram (TH1C, TH1S, TH1I, TH1L, TH1F or TH1D)")));
    }
    match parse_histogram(class, object, origin)? {
        AnyHistogram::One(h) => Ok(h),
        _ => Err(c.error(format!("{class} did not read as one dimension"))),
    }
}

/// The two-dimensional histogram in a key's object bytes; `class` is the key's class name.
pub fn parse_histogram2d(class: &str, object: &[u8], origin: u64) -> Result<Histogram2D> {
    let c = Cursor::new(object, origin);
    if !is_histogram2d(class) {
        return Err(c.error(format!("{class} is not a two-dimensional histogram (TH2C, TH2S, TH2I, TH2L, TH2F or TH2D)")));
    }
    match parse_histogram(class, object, origin)? {
        AnyHistogram::Two(h) => Ok(h),
        _ => Err(c.error(format!("{class} did not read as two dimensions"))),
    }
}

/// The three-dimensional histogram in a key's object bytes; `class` is the key's class name.
pub fn parse_histogram3d(class: &str, object: &[u8], origin: u64) -> Result<Histogram3D> {
    let c = Cursor::new(object, origin);
    if !is_histogram3d(class) {
        return Err(c.error(format!("{class} is not a three-dimensional histogram (TH3C, TH3S, TH3I, TH3L, TH3F or TH3D)")));
    }
    match parse_histogram(class, object, origin)? {
        AnyHistogram::Three(h) => Ok(h),
        _ => Err(c.error(format!("{class} did not read as three dimensions"))),
    }
}
