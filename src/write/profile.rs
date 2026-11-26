//! `TProfile` and `TProfile2D` records, as ROOT 6 streams them: `TProfile` version 7 holding its `TH1D` base
//! (version 3), then `fBinEntries`, `fErrorMode`, `fYmin`, `fYmax`, `fTsumwy`, `fTsumwy2` and `fBinSumw2`;
//! `TProfile2D` version 8 likewise after its `TH2D` base (version 4), with `fZmin`, `fZmax`, `fTsumwz`, `fTsumwz2`.

use super::buf::{Buf, Classes};
use super::histogram::{Axis, Histogram, HistogramClass};
use super::WriteError;
use crate::profile::ProfileErrorMode;

/// A profile to write, laid out as the reader's [`crate::Profile`] and [`crate::Profile2D`]: a `TH1D` base for a
/// `TProfile`, a `TH2D` base for a `TProfile2D`, whose `contents` are the sums of weight times y (z for a
/// `TProfile2D`) per cell and whose `sumw2` (one per cell, always kept) the sums of weight times y squared; then
/// per cell the sums of weights (`bin_entries`) and of squared weights (`bin_sumw2`, empty when the profile was only
/// filled with weight 1).
///
/// The statistics stored are the base's `stats` when given: the sums `TProfile::GetStats` returns (`fTsumw`,
/// `fTsumw2`, `fTsumwx`, `fTsumwx2`, `fTsumwy`, `fTsumwy2`), or the nine of `TProfile2D::GetStats` (`fTsumw`,
/// `fTsumw2`, `fTsumwx`, `fTsumwx2`, `fTsumwy`, `fTsumwy2`, `fTsumwxy`, `fTsumwz`, `fTsumwz2`). Otherwise they are
/// those `TH1::ResetStats` computes through `TProfile::GetStats` and `TProfile2D::GetStats` of ROOT 6.38, over the
/// cells between underflow and overflow: the sums of `bin_entries`, of `bin_sumw2` (of `bin_entries` without it), of
/// the sum of weights times the bin centres, their squares and (in two dimensions) their product, of `contents` and
/// of `sumw2`; on an axis that is alphanumeric and extendable the centre counts as 0. `fEntries` is the base's
/// `entries`, or as `TH1::ResetStats` sets it: `fTsumw² / fTsumw2` when both are positive, `|fTsumw|` otherwise.
///
/// Made with [`Profile::new`] or [`Profile::new_2d`] (or from a profile read), then changed field by field: the
/// type may gain fields.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Profile {
    /// The base: class `TH1D` (a `TProfile`) or `TH2D` (a `TProfile2D`); its name, title, axes, titles, labels,
    /// `fEntries`, statistics and bin error option are the profile's.
    pub histogram: Histogram,
    /// `fBinEntries`: the sum of weights per cell.
    pub bin_entries: Vec<f64>,
    /// `fBinSumw2`: the sum of squared weights per cell, or empty.
    pub bin_sumw2: Vec<f64>,
    pub error_mode: ProfileErrorMode,
    /// `fYmin` and `fYmax` (`fZmin` and `fZmax` of a `TProfile2D`): the range fills were kept in, both 0 when
    /// unrestricted.
    pub min: f64,
    pub max: f64,
}

impl Profile {
    fn of(histogram: Histogram) -> Self {
        let cells = histogram.contents.len();
        let mut histogram = histogram;
        histogram.sumw2 = vec![0.0; cells];
        Profile { histogram, bin_entries: vec![0.0; cells], bin_sumw2: Vec::new(), error_mode: ProfileErrorMode::Mean, min: 0.0, max: 0.0 }
    }

    /// An empty `TProfile` (every cell 0).
    pub fn new(name: impl Into<String>, title: impl Into<String>, x: Axis) -> Self {
        Self::of(Histogram::new(HistogramClass::TH1D, name, title, x))
    }

    /// An empty `TProfile2D`.
    pub fn new_2d(name: impl Into<String>, title: impl Into<String>, x: Axis, y: Axis) -> Self {
        Self::of(Histogram::new_2d(HistogramClass::TH2D, name, title, x, y))
    }

    /// The class name written in the key: `TProfile` or `TProfile2D`.
    pub fn class_name(&self) -> &'static str {
        if self.histogram.class.dimension() == 2 {
            "TProfile2D"
        } else {
            "TProfile"
        }
    }

    /// `fEntries` and the 6 or 9 sums `TProfile::GetStats` or `TProfile2D::GetStats` returns, as documented on the
    /// type. Sums that are not given are all 0 for a profile whose base does not have one content per cell (which
    /// `add_profile` refuses).
    pub fn statistics(&self) -> (f64, Vec<f64>) {
        let h = &self.histogram;
        let s = h.stats.clone().unwrap_or_else(|| self.sums());
        let (s0, s1) = (s.first().copied().unwrap_or(0.0), s.get(1).copied().unwrap_or(0.0));
        (h.entries.unwrap_or(if s0 > 0.0 && s1 > 0.0 { s0 * s0 / s1 } else { s0.abs() }), s)
    }

    fn sums(&self) -> Vec<f64> {
        let h = &self.histogram;
        let [nx, ny, _] = h.shape();
        let at = |v: &[f64], cell: usize| v.get(cell).copied().unwrap_or(0.0);
        let center = |i: usize, bin: usize| if h.extendable(i) { 0.0 } else { h.axis(i).center(bin) };
        let mut s = vec![0.0; if h.class.dimension() == 2 { 9 } else { 6 }];
        if h.cells() != Some(h.contents.len()) {
            return s; // not checked yet, and without its cells: nothing is summed
        }
        let rows = if h.class.dimension() == 2 { 1..ny - 1 } else { 0..1 };
        for iy in rows {
            let y = if h.class.dimension() == 2 { center(1, iy) } else { 0.0 };
            for ix in 1..nx - 1 {
                let cell = ix + nx * iy;
                let w = at(&self.bin_entries, cell);
                let w2 = if self.bin_sumw2.is_empty() { w } else { at(&self.bin_sumw2, cell) };
                let x = center(0, ix);
                s[0] += w;
                s[1] += w2;
                s[2] += w * x;
                s[3] += w * x * x;
                if h.class.dimension() == 2 {
                    s[4] += w * y;
                    s[5] += w * y * y;
                    s[6] += w * x * y;
                    s[7] += at(&h.contents, cell);
                    s[8] += at(&h.sumw2, cell);
                } else {
                    s[4] += at(&h.contents, cell);
                    s[5] += at(&h.sumw2, cell);
                }
            }
        }
        s
    }

    pub(crate) fn check(&self) -> Result<(), WriteError> {
        let h = &self.histogram;
        let what = format!("profile {:?}", h.name);
        if h.class != HistogramClass::TH1D && h.class != HistogramClass::TH2D {
            return Err(WriteError::Invalid(format!("{what}: the base of a profile is a TH1D or a TH2D, not a {}", h.class.name())));
        }
        h.check_as(self.class_name(), if h.class.dimension() == 2 { 9 } else { 6 })?;
        let cells = h.contents.len();
        if h.sumw2.len() != cells {
            return Err(WriteError::Invalid(format!("{what}: {} sums of weight times y squared (the base's sumw2) for {cells} cells", h.sumw2.len())));
        }
        if self.bin_entries.len() != cells {
            return Err(WriteError::Invalid(format!("{what}: {} bin entries for {cells} cells", self.bin_entries.len())));
        }
        if !self.bin_sumw2.is_empty() && self.bin_sumw2.len() != cells {
            return Err(WriteError::Invalid(format!("{what}: {} sums of squared weights for {cells} cells; there are none or {cells}", self.bin_sumw2.len())));
        }
        Ok(())
    }

    /// The object record (what follows the key header); `keylen` is the length of its key.
    pub(crate) fn record(&self, keylen: usize) -> Vec<u8> {
        let (entries, s) = self.statistics();
        let mut classes = Classes::new(keylen);
        let mut b = Buf::default();
        let mode = match self.error_mode {
            ProfileErrorMode::Mean => 0,
            ProfileErrorMode::Spread => 1,
            ProfileErrorMode::SpreadI => 2,
            ProfileErrorMode::SpreadG => 3,
        };
        let (version, tail) = if self.histogram.class.dimension() == 2 { (8, &s[7..9]) } else { (7, &s[4..6]) };
        b.versioned(version, |b| {
            self.histogram.write(b, &mut classes, entries, &s);
            b.array_d(&self.bin_entries);
            b.i32(mode).f64(self.min).f64(self.max).f64(tail[0]).f64(tail[1]);
            b.array_d(&self.bin_sumw2);
        });
        b.0
    }
}

impl From<&crate::Profile> for Profile {
    /// The profile as read, to write back: its base as [`Histogram`] carries it from a [`crate::Histogram1D`] (as
    /// a `TH1D`), with the six stored sums, and its bin entries, sums of squared weights, error mode and y range.
    /// Read back, it equals the profile read (`tests/write.rs` checks this on every profile of `objects.root`).
    fn from(p: &crate::Profile) -> Self {
        let mut histogram = Histogram::from(&p.histogram);
        let h = &p.histogram;
        histogram.stats = Some(vec![h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, p.tsumwy, p.tsumwy2]);
        Profile { histogram, bin_entries: p.bins.bin_entries.clone(), bin_sumw2: p.bins.bin_sumw2.clone(), error_mode: p.bins.error_mode, min: p.y_min, max: p.y_max }
    }
}

impl From<&crate::Profile2D> for Profile {
    /// The profile as read, to write back: its base as [`Histogram`] carries it from a [`crate::Histogram2D`] (as
    /// a `TH2D`), with the nine stored sums, and its bin entries, sums of squared weights, error mode and z range.
    fn from(p: &crate::Profile2D) -> Self {
        let mut histogram = Histogram::from(&p.histogram);
        let h = &p.histogram;
        histogram.stats = Some(vec![h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy, p.tsumwz, p.tsumwz2]);
        Profile { histogram, bin_entries: p.bins.bin_entries.clone(), bin_sumw2: p.bins.bin_sumw2.clone(), error_mode: p.bins.error_mode, min: p.z_min, max: p.z_max }
    }
}
