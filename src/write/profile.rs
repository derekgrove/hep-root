//! `TProfile`, `TProfile2D` and `TProfile3D` records, as ROOT 6 streams them: `TProfile` version 7 holding its `TH1D`
//! base (version 3), then `fBinEntries`, `fErrorMode`, `fYmin`, `fYmax`, `fTsumwy`, `fTsumwy2` and `fBinSumw2`;
//! `TProfile2D` version 8 likewise after its `TH2D` base (version 4), with `fZmin`, `fZmax`, `fTsumwz`, `fTsumwz2`;
//! `TProfile3D` version 8 likewise after its `TH3D` base (version 4), with `fTmin`, `fTmax`, `fTsumwt`, `fTsumwt2`.

use super::buf::{Buf, Classes};
use super::histogram::{effective_entries, Axis, Histogram, HistogramClass};
use super::record::{Label, StoredObject};
use super::{require, WriteError, MAX_OBJECT_SIZE};
use crate::profile::ProfileErrorMode;

/// A profile to write, laid out as the reader's [`crate::Profile`], [`crate::Profile2D`] and [`crate::Profile3D`]: a
/// `TH1D` base for a `TProfile`, a `TH2D` base for a `TProfile2D`, or a `TH3D` base for a `TProfile3D`, whose
/// `contents` are the sums of weight times y (z for `TProfile2D`, t for `TProfile3D`) per cell and whose `sumw2`
/// (one per cell, always kept) the sums of weight times y/z/t squared; then per cell the sums of weights
/// (`bin_entries`) and of squared weights (`bin_sumw2`, empty when the profile was only filled with weight 1).
///
/// The statistics stored are the base's `stats` when given: the 6 sums `TProfile::GetStats` returns (`fTsumw`,
/// `fTsumw2`, `fTsumwx`, `fTsumwx2`, `fTsumwy`, `fTsumwy2`), the 9 of `TProfile2D::GetStats` (`fTsumw`, `fTsumw2`,
/// `fTsumwx`, `fTsumwx2`, `fTsumwy`, `fTsumwy2`, `fTsumwxy`, `fTsumwz`, `fTsumwz2`), or the 13 of
/// `TProfile3D::GetStats` (`fTsumw`, `fTsumw2`, `fTsumwx`, `fTsumwx2`, `fTsumwy`, `fTsumwy2`, `fTsumwxy`, `fTsumwz`,
/// `fTsumwz2`, `fTsumwxz`, `fTsumwyz`, `fTsumwt`, `fTsumwt2`). Otherwise they are those `TH1::ResetStats` computes
/// through `TProfile::GetStats`, `TProfile2D::GetStats`, and `TProfile3D::GetStats` of ROOT 6.38, over the cells
/// between underflow and overflow: the sums of `bin_entries`, of `bin_sumw2` (of `bin_entries` without it), of the
/// sum of weights times the bin centres, their squares and products, of `contents` and of `sumw2`; on an axis that
/// is alphanumeric and extendable the centre counts as 0. `fEntries` is the base's `entries`, or as
/// `TH1::ResetStats` sets it: `fTsumw² / fTsumw2` when both are positive, `|fTsumw|` otherwise.
///
/// Made with [`Profile::new`], [`Profile::new_2d`] or [`Profile::new_3d`] (or from a profile read), then changed
/// field by field: the type may gain fields.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Profile {
    /// The base: class `TH1D` (`TProfile`), `TH2D` (`TProfile2D`), or `TH3D` (`TProfile3D`); its name, title, axes,
    /// titles, labels, `fEntries`, statistics and bin error option are the profile's.
    pub histogram: Histogram,
    /// `fBinEntries`: the sum of weights per cell.
    pub bin_entries: Vec<f64>,
    /// `fBinSumw2`: the sum of squared weights per cell, or empty.
    pub bin_sumw2: Vec<f64>,
    pub error_mode: ProfileErrorMode,
    /// `fYmin` and `fYmax` (`fZmin`/`fZmax` of a `TProfile2D`, `fTmin`/`fTmax` of a `TProfile3D`): the range fills
    /// were kept in, both 0 when unrestricted.
    pub min: f64,
    pub max: f64,
}

impl Profile {
    /// A profile read, from its base, its bins, the stored sums of the profiled value, and that value's range.
    pub(crate) fn from_parts(
        mut histogram: Histogram,
        bins: &crate::profile::ProfileBins,
        value_sums: [f64; 2],
        (min, max): (f64, f64),
    ) -> Self {
        histogram
            .stats
            .get_or_insert_with(Vec::new)
            .extend(value_sums);
        Profile {
            histogram,
            bin_entries: bins.bin_entries.clone(),
            bin_sumw2: bins.bin_sumw2.clone(),
            error_mode: bins.error_mode,
            min,
            max,
        }
    }

    fn of(mut histogram: Histogram) -> Self {
        let cells = histogram.contents.len();
        histogram.sumw2 = vec![0.0; cells];
        Profile {
            histogram,
            bin_entries: vec![0.0; cells],
            bin_sumw2: Vec::new(),
            error_mode: ProfileErrorMode::Mean,
            min: 0.0,
            max: 0.0,
        }
    }

    /// An empty `TProfile` (every cell 0).
    pub fn new(name: impl Into<String>, title: impl Into<String>, x: Axis) -> Self {
        Self::of(Histogram::new(HistogramClass::TH1D, name, title, x))
    }

    /// An empty `TProfile2D`.
    pub fn new_2d(name: impl Into<String>, title: impl Into<String>, x: Axis, y: Axis) -> Self {
        Self::of(Histogram::new_2d(HistogramClass::TH2D, name, title, x, y))
    }

    /// An empty `TProfile3D`.
    pub fn new_3d(
        name: impl Into<String>,
        title: impl Into<String>,
        x: Axis,
        y: Axis,
        z: Axis,
    ) -> Self {
        Self::of(Histogram::new_3d(
            HistogramClass::TH3D,
            name,
            title,
            x,
            y,
            z,
        ))
    }

    /// The class name written in the key: `TProfile`, `TProfile2D`, or `TProfile3D`.
    pub fn class_name(&self) -> &'static str {
        match self.histogram.class.dimension() {
            3 => "TProfile3D",
            2 => "TProfile2D",
            _ => "TProfile",
        }
    }

    fn version(&self) -> u16 {
        match self.histogram.class.dimension() {
            1 => 7,
            _ => 8,
        }
    }

    /// `fEntries` and the 6, 9, or 13 sums `TProfile::GetStats`, `TProfile2D::GetStats`, or `TProfile3D::GetStats`
    /// returns, as documented on the type. Sums that are not given are all 0 for a profile whose base does not have
    /// one content per cell (which `add_profile` refuses).
    pub fn statistics(&self) -> (f64, Vec<f64>) {
        let h = &self.histogram;
        let s = h.stats.clone().unwrap_or_else(|| self.sums());
        let entries = h.entries.unwrap_or_else(|| effective_entries(&s, true));
        (entries, s)
    }

    fn sums(&self) -> Vec<f64> {
        let h = &self.histogram;
        if h.cells() != Some(h.contents.len()) {
            return vec![0.0; h.class.sums() + 2]; // not checked yet, and without its cells: nothing is summed
        }
        let at = |v: &[f64], cell: usize| v.get(cell).copied().unwrap_or(0.0);
        let mut s = h.moments(|cell| {
            let w = at(&self.bin_entries, cell);
            let unweighted = self.bin_sumw2.is_empty();
            (
                w,
                if unweighted {
                    w
                } else {
                    at(&self.bin_sumw2, cell)
                },
            )
        });
        for v in [&h.contents, &h.sumw2] {
            s.push(h.bins().fold(0.0, |sum, (cell, _)| sum + at(v, cell)));
        }
        s
    }
}

impl StoredObject for Profile {
    fn what(&self) -> &'static str {
        "profile"
    }

    fn label(&self) -> Label<'_> {
        Label {
            class: self.class_name(),
            ..self.histogram.label()
        }
    }

    fn check(&self) -> Result<(), WriteError> {
        let h = &self.histogram;
        let what = format!("profile {:?}", h.name);
        let base = h.class;
        let doubles = [
            HistogramClass::TH1D,
            HistogramClass::TH2D,
            HistogramClass::TH3D,
        ];
        require(doubles.contains(&base), || {
            let class = base.name();
            format!("{what}: the base of a profile is a TH1D, TH2D, or TH3D, not a {class}")
        })?;
        h.check_as(self.class_name(), base.sums() + 2)?;
        let cells = h.contents.len();
        let (sumw2, entries, bin_sumw2) =
            (h.sumw2.len(), self.bin_entries.len(), self.bin_sumw2.len());
        require(sumw2 == cells, || {
            format!("{what}: {sumw2} sums of weight times y squared (the base's sumw2) for {cells} cells")
        })?;
        require(entries == cells, || {
            format!("{what}: {entries} bin entries for {cells} cells")
        })?;
        require(bin_sumw2 == 0 || bin_sumw2 == cells, || {
            format!("{what}: {bin_sumw2} sums of squared weights for {cells} cells; there are none or {cells}")
        })?;
        let size = (3 * cells + bin_sumw2) as u64 * 8 + 2048;
        require(size <= MAX_OBJECT_SIZE as u64, || {
            format!(
                "{what}: its record would exceed the single-object limit ({MAX_OBJECT_SIZE} bytes)"
            )
        })
    }

    fn record(&self, key_len: usize) -> Vec<u8> {
        let (entries, s) = self.statistics();
        let mut classes = Classes::new(key_len);
        let mut b = Buf::default();
        let mode = match self.error_mode {
            ProfileErrorMode::Mean => 0,
            ProfileErrorMode::Spread => 1,
            ProfileErrorMode::SpreadI => 2,
            ProfileErrorMode::SpreadG => 3,
        };
        let (sums, value_sums) = s.split_at(self.histogram.class.sums());
        b.versioned(self.version(), |b| {
            self.histogram.write(b, &mut classes, entries, sums);
            b.array_d(&self.bin_entries);
            b.i32(mode).f64(self.min).f64(self.max);
            b.f64(value_sums[0]).f64(value_sums[1]);
            b.array_d(&self.bin_sumw2);
        });
        b.0
    }

    fn classes(&self) -> Vec<(&'static str, i32)> {
        let mut classes = self.histogram.classes();
        classes.push((self.class_name(), self.version().into()));
        classes
    }

    fn needs_extended_streamer_info(&self) -> bool {
        self.histogram.class.dimension() == 3
    }
}

impl From<&crate::Profile> for Profile {
    /// The profile as read, to write back: its base as [`Histogram`] carries it from a [`crate::Histogram1D`] (as
    /// a `TH1D`), with the six stored sums, and its bin entries, sums of squared weights, error mode and y range.
    /// Read back, it equals the profile read (`tests/write.rs` checks this on every profile of `objects.root`).
    fn from(p: &crate::Profile) -> Self {
        Profile::from_parts(
            Histogram::from(&p.histogram),
            &p.bins,
            [p.tsumwy, p.tsumwy2],
            (p.y_min, p.y_max),
        )
    }
}

impl From<&crate::Profile2D> for Profile {
    /// The profile as read, to write back: its base as [`Histogram`] carries it from a [`crate::Histogram2D`] (as
    /// a `TH2D`), with the nine stored sums, and its bin entries, sums of squared weights, error mode and z range.
    fn from(p: &crate::Profile2D) -> Self {
        Profile::from_parts(
            Histogram::from(&p.histogram),
            &p.bins,
            [p.tsumwz, p.tsumwz2],
            (p.z_min, p.z_max),
        )
    }
}

impl From<&crate::Profile3D> for Profile {
    /// The profile as read, to write back: its base as [`Histogram`] carries it from a [`crate::Histogram3D`] (as
    /// a `TH3D`), with the thirteen stored sums, and its bin entries, sums of squared weights, error mode and t range.
    fn from(p: &crate::Profile3D) -> Self {
        Profile::from_parts(
            Histogram::from(&p.histogram),
            &p.bins,
            [p.tsumwt, p.tsumwt2],
            (p.t_min, p.t_max),
        )
    }
}
