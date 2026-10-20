//! One-dimensional histograms (`TH1F`, `TH1D`): bin contents, sums of squared weights and the x axis.
//!
//! A `TH1F` is written as its `TH1` base (a byte-counted record) followed by a `TArrayF` of the `fNcells` contents
//! (underflow, the bins, overflow); a `TH1D` likewise with a `TArrayD`. Inside `TH1` this reads the name and title,
//! `fNcells`, the x axis (bins, range, variable edges), `fEntries` and `fSumw2`, and skips the rest by its byte
//! counts (line, fill and marker attributes, the y and z axes, statistics, the contour levels, functions).

use crate::cursor::Cursor;
use crate::error::Result;

/// A `TH1F` or `TH1D`, as written.
#[derive(Debug, Clone, PartialEq)]
pub struct Histogram1D {
    /// `TH1F` or `TH1D`.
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
    /// The `fNcells = bins + 2` contents: underflow, the bins, overflow (a `TH1F`'s float32 values widened exactly).
    pub contents: Vec<f64>,
    /// `fSumw2`, one sum of squared weights per cell; empty when the histogram did not keep them (`TH1::Sumw2` off).
    pub sumw2: Vec<f64>,
}

impl Histogram1D {
    /// The contents of the bins, without underflow and overflow.
    pub fn values(&self) -> &[f64] {
        &self.contents[1..=self.bins]
    }

    /// The squared error of each bin (without underflow and overflow), as `TH1::GetBinError` gives it: the sum of
    /// squared weights when the histogram keeps `fSumw2`, otherwise the absolute content (Poisson).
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

/// Whether a key's class is a one-dimensional histogram this module reads.
pub fn is_histogram1d(class: &str) -> bool {
    matches!(class, "TH1F" | "TH1D")
}

/// `TArrayD` as a member or base: a count, then that many doubles (no version header).
fn array_f64(c: &mut Cursor) -> Result<Vec<f64>> {
    let n = c.i32()?;
    if n < 0 {
        return Err(c.error(format!("array of {n} values")));
    }
    (0..n).map(|_| c.f64()).collect()
}

/// `TAxis`: returns (bins, min, max, variable edges).
fn axis(c: &mut Cursor) -> Result<(usize, f64, f64, Vec<f64>)> {
    let header = c.version()?;
    let end = header.end.ok_or_else(|| c.error("TAxis without a byte count"))?;
    c.tnamed()?;
    c.skip_versioned("TAttAxis")?;
    let bins = c.i32()?;
    if bins < 1 {
        return Err(c.error(format!("axis with {bins} bins")));
    }
    let min = c.f64()?;
    let max = c.f64()?;
    let edges = array_f64(c)?;
    c.seek(end)?;
    Ok((bins as usize, min, max, edges))
}

/// The histogram in a key's object bytes (`RootFile::read_object`); `class` is the key's class name.
pub fn parse_histogram1d(class: &str, object: &[u8], origin: u64) -> Result<Histogram1D> {
    let mut c = Cursor::new(object, origin);
    if !is_histogram1d(class) {
        return Err(c.error(format!("{class} is not a TH1F or TH1D")));
    }
    c.version()?;
    let th1 = c.version()?;
    let th1_end = th1.end.ok_or_else(|| c.error("TH1 without a byte count"))?;
    if th1.version < 6 {
        return Err(crate::error::Error::Unsupported(format!("TH1 class version {} (written before ROOT 5.10)", th1.version)));
    }
    let (name, title) = c.tnamed()?;
    c.skip_versioned("TAttLine")?;
    c.skip_versioned("TAttFill")?;
    c.skip_versioned("TAttMarker")?;
    let cells = c.i32()?;
    let (bins, x_min, x_max, edges) = axis(&mut c)?;
    if cells as i64 != bins as i64 + 2 {
        return Err(c.error(format!("{cells} cells for {bins} bins: not a one-dimensional histogram")));
    }
    c.skip_versioned("y axis")?;
    c.skip_versioned("z axis")?;
    let _bar_offset = c.i16()?;
    let _bar_width = c.i16()?;
    let entries = c.f64()?;
    // fTsumw, fTsumw2, fTsumwx, fTsumwx2, fMaximum, fMinimum, fNormFactor
    c.skip(7 * 8)?;
    let _contour = array_f64(&mut c)?;
    let sumw2 = array_f64(&mut c)?;
    c.seek(th1_end)?;
    let n = c.i32()?;
    if n != cells {
        return Err(c.error(format!("{n} contents for {cells} cells")));
    }
    let contents = if class == "TH1F" { (0..n).map(|_| c.f32().map(f64::from)).collect::<Result<Vec<f64>>>()? } else { (0..n).map(|_| c.f64()).collect::<Result<Vec<f64>>>()? };
    if !sumw2.is_empty() && sumw2.len() != contents.len() {
        return Err(c.error(format!("{} sums of squared weights for {} cells", sumw2.len(), contents.len())));
    }
    Ok(Histogram1D { class_name: class.to_string(), name, title, bins, x_min, x_max, edges, entries, contents, sumw2 })
}
