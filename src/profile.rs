//! Profile histograms (`TProfile`, `TProfile2D`): per bin, the sum of weights, of weight times y and of weight
//! times y squared, from which ROOT derives the mean of y and its error.
//!
//! A `TProfile` (version 7, or 6 as ROOT wrote it before 6.14, the same members) is written as its `TH1D` base
//! (versions 1 to 3, read as `histogram` reads a `TH1D`), then `fBinEntries` (a `TArrayD`), `fErrorMode`, `fYmin`,
//! `fYmax`, `fTsumwy`, `fTsumwy2` and `fBinSumw2` (a `TArrayD`). A `TProfile2D` (version 8, or 7 before 6.14)
//! likewise after its `TH2D` base (version 4, or 3), with `fZmin`, `fZmax`, `fTsumwz`, `fTsumwz2`. In the base, the
//! cell contents (`fArray`) are the sums of weight times y (z for a `TProfile2D`), and `fSumw2` the sums of weight
//! times y squared; `fBinEntries` holds the sums of weights and `fBinSumw2` the sums of squared weights (empty when
//! the profile was never filled with weights other than 1 and `TProfile::Sumw2` was not called). Each record must
//! end exactly at its byte count. Other versions are refused with `Error::Unsupported`.
//!
//! Geant4's `tools::wroot` writes a `TProfile` as version 4 and a `TProfile2D` as version 5, without byte counts,
//! around a `TH1D` (`TH2D`) base in the layout `histogram` describes, and without `fBinSumw2` (those versions have
//! none; `bin_sumw2` is empty). The profile must then end exactly at the end of the key's object.
//!
//! `bin_content` and `bin_error` compute what `TProfile::GetBinContent` and `TProfile::GetBinError` return
//! (ROOT's `TProfileHelper::GetBinError`), without the `TProfile::Approximate` option.

use crate::cursor::Cursor;
use crate::error::{Error, Result};
use crate::histogram::{
    close, outer, read_histogram, read_histogram1d, read_histogram2d, record, whole, AnyHistogram,
    Histogram1D, Histogram2D, Histogram3D, Layout,
};
use crate::streamed::{array_f64, counted_version, exact};

/// `TProfile::fErrorMode`, set by the option of `TProfile::BuildOptions` / `SetErrorOption`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProfileErrorMode {
    /// `kERRORMEAN` (option `""`): the error of the mean, the standard deviation of y over the square root of the
    /// effective entries.
    #[default]
    Mean,
    /// `kERRORSPREAD` (option `"s"`): the standard deviation of y.
    Spread,
    /// `kERRORSPREADI` (option `"i"`): as `Mean`, but `1 / sqrt(12 * effective entries)` when the spread is 0
    /// (integer y values).
    SpreadI,
    /// `kERRORSPREADG` (option `"g"`): `1 / sqrt(sum of weights)` (each fill weighted by `1 / sigma^2`).
    SpreadG,
}

/// The bin statistics shared by `TProfile` and `TProfile2D`, by cell (global-bin order of the base histogram).
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileBins {
    /// The sum of weight times y per cell (the base histogram's contents).
    pub sum_wy: Vec<f64>,
    /// The sum of weight times y squared per cell (the base histogram's `fSumw2`).
    pub sum_wy2: Vec<f64>,
    /// `fBinEntries`: the sum of weights per cell.
    pub bin_entries: Vec<f64>,
    /// `fBinSumw2`: the sum of squared weights per cell; empty when not kept.
    pub bin_sumw2: Vec<f64>,
    pub error_mode: ProfileErrorMode,
}

impl ProfileBins {
    /// `TProfile::GetBinEntries`: the sum of weights in `cell`, or `0.0` if out of range.
    pub fn entries(&self, cell: usize) -> f64 {
        self.bin_entries.get(cell).copied().unwrap_or(0.0)
    }

    /// `TProfile::GetBinEffectiveEntries`: `(sum w)^2 / sum w^2`, or the sum of weights without `fBinSumw2`.
    pub fn effective_entries(&self, cell: usize) -> f64 {
        let Some(&sum) = self.bin_entries.get(cell) else {
            return 0.0;
        };
        if self.bin_sumw2.len() != self.bin_entries.len() {
            return sum;
        }
        let sum2 = self.bin_sumw2[cell];
        if sum == 0.0 || sum2 == 0.0 {
            return 0.0;
        }
        sum * sum / sum2
    }

    /// `TProfile::GetBinContent`: the mean of y, 0 for an empty cell.
    pub fn content(&self, cell: usize) -> f64 {
        match (self.sum_wy.get(cell), self.bin_entries.get(cell)) {
            (Some(&wy), Some(&w)) if w != 0.0 => wy / w,
            _ => 0.0,
        }
    }

    /// `TProfile::GetBinError` in the profile's error mode, 0 for an empty cell.
    pub fn error(&self, cell: usize) -> f64 {
        let (Some(&cont), Some(&sum), Some(&err2)) = (
            self.sum_wy.get(cell),
            self.bin_entries.get(cell),
            self.sum_wy2.get(cell),
        ) else {
            return 0.0;
        };
        if sum == 0.0 {
            return 0.0;
        }
        let neff = self.effective_entries(cell);
        if self.error_mode == ProfileErrorMode::SpreadG {
            return 1.0 / sum.sqrt();
        }
        let contsum = cont / sum;
        let eprim = (err2 / sum - contsum * contsum).abs().sqrt();
        match self.error_mode {
            ProfileErrorMode::Spread => eprim,
            ProfileErrorMode::SpreadI if eprim == 0.0 => 1.0 / (12.0 * neff).sqrt(),
            _ => eprim / neff.sqrt(),
        }
    }
}

/// A `TProfile`, as written.
#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    /// The `TH1D` base, with `class_name` `TProfile`: its contents are sums of weight times y, not means (use
    /// `values` and `errors`).
    pub histogram: Histogram1D,
    pub bins: ProfileBins,
    /// `fYmin`, `fYmax`: the y range fills were kept in (both 0 when unrestricted).
    pub y_min: f64,
    pub y_max: f64,
    /// `fTsumwy`, `fTsumwy2`.
    pub tsumwy: f64,
    pub tsumwy2: f64,
}

impl Profile {
    /// `TProfile::GetBinContent` of each bin, without underflow and overflow.
    pub fn values(&self) -> Vec<f64> {
        (1..=self.histogram.bins)
            .map(|cell| self.bins.content(cell))
            .collect()
    }

    /// `TProfile::GetBinError` of each bin, without underflow and overflow.
    pub fn errors(&self) -> Vec<f64> {
        (1..=self.histogram.bins)
            .map(|cell| self.bins.error(cell))
            .collect()
    }

    /// The 1-based bin index containing `x`, matching `Axis::find_bin`.
    pub fn find_bin(&self, x: f64) -> usize {
        self.histogram.find_bin(x)
    }

    /// `TProfile::GetBinContent` of bin `ix` (`0` is underflow, `bins + 1` overflow), or `0.0` if empty or out of range.
    pub fn bin_value(&self, ix: usize) -> f64 {
        self.bins.content(ix)
    }

    /// `TProfile::GetBinError` of bin `ix` in the profile's error mode, or `0.0` if empty or out of range.
    pub fn bin_error(&self, ix: usize) -> f64 {
        self.bins.error(ix)
    }

    /// `TProfile::GetBinEntries` of bin `ix`, or `0.0` if out of range.
    pub fn bin_entries(&self, ix: usize) -> f64 {
        self.bins.entries(ix)
    }

    /// `TProfile::GetBinEffectiveEntries` of bin `ix`, or `0.0` if empty or out of range.
    pub fn bin_effective_entries(&self, ix: usize) -> f64 {
        self.bins.effective_entries(ix)
    }
}

/// A `TProfile2D`, as written.
#[derive(Debug, Clone, PartialEq)]
pub struct Profile2D {
    /// The `TH2D` base, with `class_name` `TProfile2D`: its contents are sums of weight times z.
    pub histogram: Histogram2D,
    /// Per cell, in the base's global-bin order (`Histogram2D::cell`); `sum_wy` and `sum_wy2` hold z.
    pub bins: ProfileBins,
    /// `fZmin`, `fZmax`.
    pub z_min: f64,
    pub z_max: f64,
    /// `fTsumwz`, `fTsumwz2`.
    pub tsumwz: f64,
    pub tsumwz2: f64,
}

impl Profile2D {
    /// The global cell index of bins `(ix, iy)` (`0` to `bins + 1` on each axis), as `Histogram2D::cell`.
    pub fn cell(&self, ix: usize, iy: usize) -> Option<usize> {
        self.histogram.cell(ix, iy)
    }

    /// The 1-based `(ix, iy)` bin indices containing `(x, y)`, matching `Axis::find_bin` on each axis.
    pub fn find_bin(&self, x: f64, y: f64) -> (usize, usize) {
        self.histogram.find_bin(x, y)
    }

    /// `TProfile2D::GetBinContent` of bin `(ix, iy)`, or `0.0` if empty or out of range.
    pub fn bin_value(&self, ix: usize, iy: usize) -> f64 {
        self.cell(ix, iy).map_or(0.0, |c| self.bins.content(c))
    }

    /// `TProfile2D::GetBinError` of bin `(ix, iy)` in the profile's error mode, or `0.0` if empty or out of range.
    pub fn bin_error(&self, ix: usize, iy: usize) -> f64 {
        self.cell(ix, iy).map_or(0.0, |c| self.bins.error(c))
    }

    /// `TProfile2D::GetBinEntries` of bin `(ix, iy)`, or `0.0` if out of range.
    pub fn bin_entries(&self, ix: usize, iy: usize) -> f64 {
        self.cell(ix, iy).map_or(0.0, |c| self.bins.entries(c))
    }

    /// `TProfile2D::GetBinEffectiveEntries` of bin `(ix, iy)`, or `0.0` if empty or out of range.
    pub fn bin_effective_entries(&self, ix: usize, iy: usize) -> f64 {
        self.cell(ix, iy)
            .map_or(0.0, |c| self.bins.effective_entries(c))
    }
}

/// A `TProfile3D`, as written.
#[derive(Debug, Clone, PartialEq)]
pub struct Profile3D {
    /// The `TH3D` base, with `class_name` `TProfile3D`: its contents are sums of weight times t.
    pub histogram: Histogram3D,
    /// Per cell, in the base's global-bin order (`Histogram3D::cell`); `sum_wy` and `sum_wy2` hold t.
    pub bins: ProfileBins,
    /// `fTmin`, `fTmax`.
    pub t_min: f64,
    pub t_max: f64,
    /// `fTsumwt`, `fTsumwt2`.
    pub tsumwt: f64,
    pub tsumwt2: f64,
}

impl Profile3D {
    /// The global cell index of bins `(ix, iy, iz)` (`0` to `bins + 1` on each axis), as `Histogram3D::cell`.
    pub fn cell(&self, ix: usize, iy: usize, iz: usize) -> Option<usize> {
        self.histogram.cell(ix, iy, iz)
    }

    /// The 1-based `(ix, iy, iz)` bin indices containing `(x, y, z)`, matching `Axis::find_bin` on each axis.
    pub fn find_bin(&self, x: f64, y: f64, z: f64) -> (usize, usize, usize) {
        self.histogram.find_bin(x, y, z)
    }

    /// `TProfile3D::GetBinContent` of bin `(ix, iy, iz)`, or `0.0` if empty or out of range.
    pub fn bin_value(&self, ix: usize, iy: usize, iz: usize) -> f64 {
        self.cell(ix, iy, iz).map_or(0.0, |c| self.bins.content(c))
    }

    /// `TProfile3D::GetBinError` of bin `(ix, iy, iz)` in the profile's error mode, or `0.0` if empty or out of range.
    pub fn bin_error(&self, ix: usize, iy: usize, iz: usize) -> f64 {
        self.cell(ix, iy, iz).map_or(0.0, |c| self.bins.error(c))
    }

    /// `TProfile3D::GetBinEntries` of bin `(ix, iy, iz)`, or `0.0` if out of range.
    pub fn bin_entries(&self, ix: usize, iy: usize, iz: usize) -> f64 {
        self.cell(ix, iy, iz).map_or(0.0, |c| self.bins.entries(c))
    }

    /// `TProfile3D::GetBinEffectiveEntries` of bin `(ix, iy, iz)`, or `0.0` if empty or out of range.
    pub fn bin_effective_entries(&self, ix: usize, iy: usize, iz: usize) -> f64 {
        self.cell(ix, iy, iz)
            .map_or(0.0, |c| self.bins.effective_entries(c))
    }
}

fn error_mode(c: &Cursor, mode: i32) -> Result<ProfileErrorMode> {
    Ok(match mode {
        0 => ProfileErrorMode::Mean,
        1 => ProfileErrorMode::Spread,
        2 => ProfileErrorMode::SpreadI,
        3 => ProfileErrorMode::SpreadG,
        other => return Err(c.error(format!("profile error mode {other}"))),
    })
}

/// The members after the base: (bins, range low, range high, tsum, tsum2). `fBinSumw2` is not there in the Geant4
/// layout.
fn profile_members(
    c: &mut Cursor,
    sum_wy: &[f64],
    sum_wy2: &[f64],
    layout: Layout,
) -> Result<(ProfileBins, f64, f64, f64, f64)> {
    let bin_entries = array_f64(c, "fBinEntries")?;
    let mode = c.i32()?;
    let error_mode = error_mode(c, mode)?;
    let (low, high, tsum, tsum2) = (c.f64()?, c.f64()?, c.f64()?, c.f64()?);
    let bin_sumw2 = if layout == Layout::Root {
        array_f64(c, "fBinSumw2")?
    } else {
        Vec::new()
    };
    let cells = sum_wy.len();
    if bin_entries.len() != cells {
        return Err(c.error(format!(
            "{} bin entries for {cells} cells",
            bin_entries.len()
        )));
    }
    if sum_wy2.len() != cells {
        return Err(c.error(format!(
            "profile with {} sums of weight times y squared for {cells} cells",
            sum_wy2.len()
        )));
    }
    if !bin_sumw2.is_empty() && bin_sumw2.len() != cells {
        return Err(c.error(format!(
            "{} sums of squared weights for {cells} cells",
            bin_sumw2.len()
        )));
    }
    let bins = ProfileBins {
        sum_wy: sum_wy.to_vec(),
        sum_wy2: sum_wy2.to_vec(),
        bin_entries,
        bin_sumw2,
        error_mode,
    };
    Ok((bins, low, high, tsum, tsum2))
}

/// The `TProfile` in a key's object bytes (`RootFile::read_object`); `class` is the key's class name.
pub fn parse_profile(class: &str, object: &[u8], origin: u64) -> Result<Profile> {
    let mut c = Cursor::new(object, origin);
    if class != "TProfile" {
        return Err(c.error(format!("{class} is not a TProfile")));
    }
    let layout = Layout::of(&c)?;
    let (version, end) = record(&mut c, "TProfile", layout, 4)?;
    if layout == Layout::Root && !(6..=7).contains(&version) {
        return Err(Error::Unsupported(format!(
            "TProfile class version {version}"
        )));
    }
    let (base_version, base_end) = outer(&mut c, "TH1D", 1, layout)?;
    let histogram = read_histogram1d(&mut c, class, "TH1D", layout)?;
    close(&mut c, base_end, "TH1D", base_version)?;
    let (bins, y_min, y_max, tsumwy, tsumwy2) =
        profile_members(&mut c, &histogram.contents, &histogram.sumw2, layout)?;
    close(&mut c, end, "TProfile", version)?;
    whole(&c, layout, class)?;
    Ok(Profile {
        histogram,
        bins,
        y_min,
        y_max,
        tsumwy,
        tsumwy2,
    })
}

/// The `TProfile2D` in a key's object bytes (`RootFile::read_object`); `class` is the key's class name.
pub fn parse_profile2d(class: &str, object: &[u8], origin: u64) -> Result<Profile2D> {
    let mut c = Cursor::new(object, origin);
    if class != "TProfile2D" {
        return Err(c.error(format!("{class} is not a TProfile2D")));
    }
    let layout = Layout::of(&c)?;
    let (version, end) = record(&mut c, "TProfile2D", layout, 5)?;
    if layout == Layout::Root && !(7..=8).contains(&version) {
        return Err(Error::Unsupported(format!(
            "TProfile2D class version {version}"
        )));
    }
    let (base_version, base_end) = outer(&mut c, "TH2D", 2, layout)?;
    let histogram = read_histogram2d(&mut c, class, "TH2D", layout)?;
    close(&mut c, base_end, "TH2D", base_version)?;
    let (bins, z_min, z_max, tsumwz, tsumwz2) =
        profile_members(&mut c, &histogram.contents, &histogram.sumw2, layout)?;
    close(&mut c, end, "TProfile2D", version)?;
    whole(&c, layout, class)?;
    Ok(Profile2D {
        histogram,
        bins,
        z_min,
        z_max,
        tsumwz,
        tsumwz2,
    })
}

/// The `TProfile3D` in a key's object bytes (`RootFile::read_object`); `class` is the key's class name.
pub fn parse_profile3d(class: &str, object: &[u8], origin: u64) -> Result<Profile3D> {
    let mut c = Cursor::new(object, origin);
    if class != "TProfile3D" {
        return Err(c.error(format!("{class} is not a TProfile3D")));
    }
    let (version, end) = counted_version(&mut c, "TProfile3D")?;
    if !(7..=8).contains(&version) {
        return Err(Error::Unsupported(format!(
            "TProfile3D class version {version}"
        )));
    }
    let (AnyHistogram::Three(mut histogram), base_layout) = read_histogram(&mut c, "TH3D")? else {
        return Err(c.error("TProfile3D base TH3D did not read as three dimensions"));
    };
    if base_layout != Layout::Root {
        return Err(Error::Unsupported(
            "TProfile3D with non-ROOT base layout".into(),
        ));
    }
    histogram.class_name = class.to_string();
    let (bins, t_min, t_max, tsumwt, tsumwt2) =
        profile_members(&mut c, &histogram.contents, &histogram.sumw2, Layout::Root)?;
    exact(&mut c, end, "TProfile3D", version)?;
    Ok(Profile3D {
        histogram,
        bins,
        t_min,
        t_max,
        tsumwt,
        tsumwt2,
    })
}
