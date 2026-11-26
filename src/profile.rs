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
//! `bin_content` and `bin_error` compute what `TProfile::GetBinContent` and `TProfile::GetBinError` return
//! (ROOT's `TProfileHelper::GetBinError`), without the `TProfile::Approximate` option.

use crate::cursor::Cursor;
use crate::error::{Error, Result};
use crate::histogram::{outer, read_histogram1d, read_histogram2d, Histogram1D, Histogram2D};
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
    /// `TProfile::GetBinEffectiveEntries`: `(sum w)^2 / sum w^2`, or the sum of weights without `fBinSumw2`.
    pub fn effective_entries(&self, cell: usize) -> f64 {
        let Some(&sum) = self.bin_entries.get(cell) else { return 0.0 };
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
        let (Some(&cont), Some(&sum), Some(&err2)) = (self.sum_wy.get(cell), self.bin_entries.get(cell), self.sum_wy2.get(cell)) else {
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
        (1..=self.histogram.bins).map(|cell| self.bins.content(cell)).collect()
    }

    /// `TProfile::GetBinError` of each bin, without underflow and overflow.
    pub fn errors(&self) -> Vec<f64> {
        (1..=self.histogram.bins).map(|cell| self.bins.error(cell)).collect()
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

fn error_mode(c: &Cursor, mode: i32) -> Result<ProfileErrorMode> {
    Ok(match mode {
        0 => ProfileErrorMode::Mean,
        1 => ProfileErrorMode::Spread,
        2 => ProfileErrorMode::SpreadI,
        3 => ProfileErrorMode::SpreadG,
        other => return Err(c.error(format!("profile error mode {other}"))),
    })
}

/// The members after the base: (bins, range low, range high, tsum, tsum2).
fn profile_members(c: &mut Cursor, sum_wy: &[f64], sum_wy2: &[f64]) -> Result<(ProfileBins, f64, f64, f64, f64)> {
    let bin_entries = array_f64(c, "fBinEntries")?;
    let mode = c.i32()?;
    let error_mode = error_mode(c, mode)?;
    let (low, high, tsum, tsum2) = (c.f64()?, c.f64()?, c.f64()?, c.f64()?);
    let bin_sumw2 = array_f64(c, "fBinSumw2")?;
    let cells = sum_wy.len();
    if bin_entries.len() != cells {
        return Err(c.error(format!("{} bin entries for {cells} cells", bin_entries.len())));
    }
    if sum_wy2.len() != cells {
        return Err(c.error(format!("profile with {} sums of weight times y squared for {cells} cells", sum_wy2.len())));
    }
    if !bin_sumw2.is_empty() && bin_sumw2.len() != cells {
        return Err(c.error(format!("{} sums of squared weights for {cells} cells", bin_sumw2.len())));
    }
    let bins = ProfileBins { sum_wy: sum_wy.to_vec(), sum_wy2: sum_wy2.to_vec(), bin_entries, bin_sumw2, error_mode };
    Ok((bins, low, high, tsum, tsum2))
}

/// The `TProfile` in a key's object bytes (`RootFile::read_object`); `class` is the key's class name.
pub fn parse_profile(class: &str, object: &[u8], origin: u64) -> Result<Profile> {
    let mut c = Cursor::new(object, origin);
    if class != "TProfile" {
        return Err(c.error(format!("{class} is not a TProfile")));
    }
    let (version, end) = counted_version(&mut c, "TProfile")?;
    if !(6..=7).contains(&version) {
        return Err(Error::Unsupported(format!("TProfile class version {version}")));
    }
    let (base_version, base_end) = outer(&mut c, "TH1D", 1)?;
    let histogram = read_histogram1d(&mut c, class, "TH1D")?;
    exact(&mut c, base_end, "TH1D", base_version)?;
    let (bins, y_min, y_max, tsumwy, tsumwy2) = profile_members(&mut c, &histogram.contents, &histogram.sumw2)?;
    exact(&mut c, end, "TProfile", version)?;
    Ok(Profile { histogram, bins, y_min, y_max, tsumwy, tsumwy2 })
}

/// The `TProfile2D` in a key's object bytes (`RootFile::read_object`); `class` is the key's class name.
pub fn parse_profile2d(class: &str, object: &[u8], origin: u64) -> Result<Profile2D> {
    let mut c = Cursor::new(object, origin);
    if class != "TProfile2D" {
        return Err(c.error(format!("{class} is not a TProfile2D")));
    }
    let (version, end) = counted_version(&mut c, "TProfile2D")?;
    if !(7..=8).contains(&version) {
        return Err(Error::Unsupported(format!("TProfile2D class version {version}")));
    }
    let (base_version, base_end) = outer(&mut c, "TH2D", 2)?;
    let histogram = read_histogram2d(&mut c, class, "TH2D")?;
    exact(&mut c, base_end, "TH2D", base_version)?;
    let (bins, z_min, z_max, tsumwz, tsumwz2) = profile_members(&mut c, &histogram.contents, &histogram.sumw2)?;
    exact(&mut c, end, "TProfile2D", version)?;
    Ok(Profile2D { histogram, bins, z_min, z_max, tsumwz, tsumwz2 })
}
