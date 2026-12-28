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

use std::ops::RangeInclusive;

use crate::cursor::Cursor;
use crate::error::{Error, Result};
use crate::special::{lgamma, normal_quantile};
use crate::streamed::{
    array_f64, count, counted_f64, counted_version, exact, finish, object_strings, pointer,
    skip_pointer, tnamed, values, Pointer,
};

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
        self.labels
            .iter()
            .find(|(b, _)| *b == bin)
            .map(|(_, l)| l.as_str())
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
        (0..=self.bins)
            .map(|i| self.min + i as f64 * width)
            .collect()
    }

    /// The 1-based bin index containing `x`, matching ROOT's `TAxis::FindFixBin`:
    /// `0` for underflow (`x < low_edge(1)`), `1..=bins` for in-range `[edge[i - 1], edge[i])`,
    /// and `bins + 1` for overflow (`x >= high_edge(bins)` or `x.is_nan()`).
    ///
    /// Uses binary search on variable-width `edges` and direct linear mapping on fixed-width axes.
    pub fn find_bin(&self, x: f64) -> usize {
        find_bin_raw(self.bins, self.min, self.max, &self.edges, x)
    }

    /// The low edge of 1-based in-range bin `bin` (`1..=bins`), or `None` if out of range.
    pub fn bin_low_edge(&self, bin: usize) -> Option<f64> {
        if bin == 0 || bin > self.bins || self.bins == 0 {
            return None;
        }
        if !self.edges.is_empty() {
            return self.edges.get(bin - 1).copied();
        }
        let width = (self.max - self.min) / self.bins as f64;
        Some(self.min + (bin - 1) as f64 * width)
    }

    /// The upper edge of 1-based in-range bin `bin` (`1..=bins`), or `None` if out of range.
    pub fn bin_up_edge(&self, bin: usize) -> Option<f64> {
        if bin == 0 || bin > self.bins || self.bins == 0 {
            return None;
        }
        if !self.edges.is_empty() {
            return self.edges.get(bin).copied();
        }
        if bin == self.bins {
            return Some(self.max);
        }
        let width = (self.max - self.min) / self.bins as f64;
        Some(self.min + bin as f64 * width)
    }

    /// The width of 1-based in-range bin `bin` (`1..=bins`), or `None` if out of range.
    pub fn bin_width(&self, bin: usize) -> Option<f64> {
        if bin == 0 || bin > self.bins || self.bins == 0 {
            return None;
        }
        if !self.edges.is_empty() {
            let lo = *self.edges.get(bin - 1)?;
            let hi = *self.edges.get(bin)?;
            return Some(hi - lo);
        }
        Some((self.max - self.min) / self.bins as f64)
    }

    /// The center of 1-based in-range bin `bin` (`1..=bins`), as `TAxis::GetBinCenter` computes it,
    /// or `None` if out of range.
    pub fn bin_center(&self, bin: usize) -> Option<f64> {
        if bin == 0 || bin > self.bins || self.bins == 0 {
            return None;
        }
        if !self.edges.is_empty() {
            let lo = *self.edges.get(bin - 1)?;
            let hi = *self.edges.get(bin)?;
            return Some(0.5 * (lo + hi));
        }
        let width = (self.max - self.min) / self.bins as f64;
        Some(self.min + (bin as f64 - 0.5) * width)
    }
}

/// Shared `TAxis::FindFixBin` implementation for both uniform and variable-edge axes.
fn find_bin_raw(bins: usize, min: f64, max: f64, edges: &[f64], x: f64) -> usize {
    if !edges.is_empty() {
        let Some(&low) = edges.first() else {
            return 0;
        };
        let Some(&high) = edges.last() else {
            return bins.saturating_add(1);
        };
        if x < low {
            return 0;
        }
        if x.is_nan() || high.is_nan() || x >= high || bins == 0 || edges.len() < 2 {
            return bins.saturating_add(1);
        }
        let idx = edges.partition_point(|&e| e <= x);
        return idx.clamp(1, bins);
    }
    if x < min {
        return 0;
    }
    if x.is_nan() || max.is_nan() || x >= max || bins == 0 {
        return bins.saturating_add(1);
    }
    let span = max - min;
    let num = bins as f64 * (x - min);
    let pos = if span.is_finite() && num.is_finite() {
        // Multiply `bins * (x - min)` before dividing by `max - min`, matching ROOT's
        // `TAxis::FindFixBin` so values immediately below an interior bin edge stay in the lower bin.
        num / span
    } else {
        // Avoid `inf / inf = NaN` when `max - min` or `bins * (x - min)` overflows `f64`.
        bins as f64 * ((x * 0.5 - min * 0.5) / (max * 0.5 - min * 0.5))
    };
    if !pos.is_finite() || pos < 0.0 {
        return 1;
    }
    let offset = pos as usize;
    offset.saturating_add(1).min(bins)
}

/// Clamp a bin range against `0..n_cells` (i.e. `0..=n_cells - 1`), returning `None` if empty or out of range.
fn clamp_bin_range(bins: RangeInclusive<usize>, n_cells: usize) -> Option<RangeInclusive<usize>> {
    if bins.is_empty() || n_cells == 0 {
        return None;
    }
    let start = *bins.start();
    let end = (*bins.end()).min(n_cells - 1);
    (start <= end).then_some(start..=end)
}

fn default_unused_axis(name: &str) -> Axis {
    Axis {
        name: name.to_string(),
        title: String::new(),
        bins: 1,
        min: 0.0,
        max: 1.0,
        edges: Vec::new(),
        labels: Vec::new(),
        attributes: AxisAttributes::default(),
    }
}

/// Recompute `[tsumw, tsumw2, tsumwx, tsumwx2]` from 1D in-range bin centers (`1..=axis.bins`),
/// matching ROOT's `TH1::GetStats` fallback.
fn stats_from_bins_1d(axis: &Axis, contents: &[f64], sumw2: &[f64]) -> [f64; 4] {
    let mut s = [0.0f64; 4];
    let n = axis.bins.min(contents.len().saturating_sub(1));
    let has_sumw2 = !sumw2.is_empty();
    for (bin, &w) in contents.iter().enumerate().take(n + 1).skip(1) {
        let Some(x) = axis.bin_center(bin) else {
            continue;
        };
        let err2 = if has_sumw2 {
            sumw2.get(bin).copied().unwrap_or_else(|| w.abs())
        } else {
            w.abs()
        };
        s[0] += w;
        s[1] += err2;
        s[2] += w * x;
        s[3] += w * x * x;
    }
    s
}

/// Recompute `[tsumw, tsumw2, tsumwx, tsumwx2, tsumwy, tsumwy2, tsumwxy]` from 2D in-range bin centers.
fn stats_from_bins_2d(x_axis: &Axis, y_axis: &Axis, contents: &[f64], sumw2: &[f64]) -> [f64; 7] {
    let mut s = [0.0f64; 7];
    let nx_stride = x_axis.bins.saturating_add(2);
    let has_sumw2 = !sumw2.is_empty();
    for iy in 1..=y_axis.bins {
        let Some(y) = y_axis.bin_center(iy) else {
            continue;
        };
        for ix in 1..=x_axis.bins {
            let Some(x) = x_axis.bin_center(ix) else {
                continue;
            };
            let Some(cell) = nx_stride.checked_mul(iy).and_then(|v| v.checked_add(ix)) else {
                continue;
            };
            let Some(&w) = contents.get(cell) else {
                continue;
            };
            let err2 = if has_sumw2 {
                sumw2.get(cell).copied().unwrap_or_else(|| w.abs())
            } else {
                w.abs()
            };
            s[0] += w;
            s[1] += err2;
            s[2] += w * x;
            s[3] += w * x * x;
            s[4] += w * y;
            s[5] += w * y * y;
            s[6] += w * x * y;
        }
    }
    s
}

fn build_projected_1d(
    name: String,
    title: String,
    mut out_axis: Axis,
    contents: Vec<f64>,
    sumw2: Vec<f64>,
    exact_stats: Option<[f64; 4]>,
    bin_error_option: BinErrorOption,
) -> Histogram1D {
    out_axis.name = "xaxis".to_string();
    if let (Some(&lo), Some(&hi)) = (out_axis.edges.first(), out_axis.edges.last()) {
        out_axis.min = lo;
        out_axis.max = hi;
    }
    let [tsumw, tsumw2, tsumwx, tsumwx2] =
        exact_stats.unwrap_or_else(|| stats_from_bins_1d(&out_axis, &contents, &sumw2));
    let entries = if !sumw2.is_empty() {
        if tsumw2 > 0.0 {
            tsumw * tsumw / tsumw2
        } else {
            0.0
        }
    } else {
        contents.iter().sum()
    };
    Histogram1D {
        class_name: "TH1D".to_string(),
        name,
        title,
        bins: out_axis.bins,
        x_min: out_axis.min,
        x_max: out_axis.max,
        edges: out_axis.edges.clone(),
        entries,
        contents,
        sumw2,
        x_axis: out_axis,
        y_axis: default_unused_axis("yaxis"),
        z_axis: default_unused_axis("zaxis"),
        tsumw,
        tsumw2,
        tsumwx,
        tsumwx2,
        bin_error_option,
    }
}

fn build_projected_2d(
    name: String,
    title: String,
    axes: (Axis, Axis),
    contents: Vec<f64>,
    sumw2: Vec<f64>,
    exact_stats: Option<[f64; 7]>,
    bin_error_option: BinErrorOption,
) -> Histogram2D {
    let (mut x_axis, mut y_axis) = axes;
    x_axis.name = "xaxis".to_string();
    y_axis.name = "yaxis".to_string();
    if let (Some(&lo), Some(&hi)) = (x_axis.edges.first(), x_axis.edges.last()) {
        x_axis.min = lo;
        x_axis.max = hi;
    }
    if let (Some(&lo), Some(&hi)) = (y_axis.edges.first(), y_axis.edges.last()) {
        y_axis.min = lo;
        y_axis.max = hi;
    }
    let [tsumw, tsumw2, tsumwx, tsumwx2, tsumwy, tsumwy2, tsumwxy] =
        exact_stats.unwrap_or_else(|| stats_from_bins_2d(&x_axis, &y_axis, &contents, &sumw2));
    let entries = if !sumw2.is_empty() {
        if tsumw2 > 0.0 {
            tsumw * tsumw / tsumw2
        } else {
            0.0
        }
    } else {
        contents.iter().sum()
    };
    Histogram2D {
        class_name: "TH2D".to_string(),
        name,
        title,
        x_axis,
        y_axis,
        z_axis: default_unused_axis("zaxis"),
        entries,
        contents,
        sumw2,
        tsumw,
        tsumw2,
        tsumwx,
        tsumwx2,
        tsumwy,
        tsumwy2,
        tsumwxy,
        bin_error_option,
    }
}

/// Regularized lower incomplete gamma `P(a, x)` by series expansion for `x < a + 1`.
fn inc_gamma_series(a: f64, x: f64) -> f64 {
    let log_prefix = a * x.ln() - x - lgamma(a);
    let mut ap = a;
    let mut term = 1.0 / a;
    let mut sum = term;
    for _ in 0..10_000 {
        ap += 1.0;
        term *= x / ap;
        sum += term;
        if term.abs() <= sum.abs() * 1e-16 {
            break;
        }
    }
    (log_prefix + sum.ln()).exp().clamp(0.0, 1.0)
}

/// Regularized upper incomplete gamma `Q(a, x)` by modified Lentz continued fraction for `x >= a + 1`.
fn inc_gamma_cf(a: f64, x: f64) -> f64 {
    const FPMIN: f64 = 1e-300;
    let log_prefix = a * x.ln() - x - lgamma(a);
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=10_000 {
        let fi = i as f64;
        let an = -fi * (fi - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            break;
        }
    }
    if !h.is_finite() || h <= 0.0 {
        return 0.0;
    }
    (log_prefix + h.ln()).exp().clamp(0.0, 1.0)
}

/// Regularized lower and upper incomplete gamma `(P(a, x), Q(a, x))`.
fn inc_gamma_pq(a: f64, x: f64) -> (f64, f64) {
    if x <= 0.0 {
        return (0.0, 1.0);
    }
    if x < a + 1.0 {
        let p = inc_gamma_series(a, x);
        (p, (1.0 - p).max(0.0))
    } else {
        let q = inc_gamma_cf(a, x);
        ((1.0 - q).max(0.0), q)
    }
}

/// Five-term Cornish-Fisher offset `x - a` for the Gamma(a, 1) quantile at standard-normal quantile `z`.
fn gamma_cornish_fisher_delta(a: f64, z: f64) -> f64 {
    let s = a.sqrt();
    let z2 = z * z;
    let z3 = z2 * z;
    let z4 = z2 * z2;
    let z5 = z4 * z;
    s * z + (z2 - 1.0) / 3.0 + (z3 - 7.0 * z) / (36.0 * s)
        - (3.0 * z4 + 7.0 * z2 - 16.0) / (810.0 * a)
        + (9.0 * z5 + 256.0 * z3 - 433.0 * z) / (38_880.0 * a * s)
}

/// Solve `P(a, x) = p` / `Q(a, x) = q` (`p + q = 1`, `a > 0`) for the Gamma(a, 1) quantile `x`.
/// Matches `ROOT::Math::gamma_quantile(p, a, 1.0)` and `ROOT::Math::gamma_quantile_c(q, a, 1.0)`.
fn gamma_quantile_pq(p: f64, q: f64, a: f64) -> f64 {
    if p.is_nan() || q.is_nan() || a.is_nan() || a <= 0.0 || !a.is_finite() {
        return f64::NAN;
    }
    if p <= 0.0 || q >= 1.0 {
        return 0.0;
    }
    if q <= 0.0 || p >= 1.0 {
        return f64::INFINITY;
    }
    if a == 1.0 {
        return if p <= 0.5 { -(-p).ln_1p() } else { -q.ln() };
    }
    let use_lower = p <= 0.5;
    let z = if use_lower {
        normal_quantile(p, 1.0)
    } else {
        -normal_quantile(q, 1.0)
    };
    if a >= 1e5 {
        if z.is_finite() && z.abs() <= 0.02 * a.sqrt() {
            return (a + gamma_cornish_fisher_delta(a, z)).max(0.0);
        }
        // Extreme tail at very large `a`: Wilson-Hilferty approximation.
        let d = 1.0 / (9.0 * a);
        let t = 1.0 - d + z * d.sqrt();
        return if t > 0.0 {
            a * t * t * t
        } else {
            ((p.ln() + lgamma(a + 1.0)) / a).exp().max(0.0)
        };
    }

    // Initial guess via Wilson-Hilferty (with small-x asymptotic fallback).
    let mut x = if a > 0.5 {
        let d = 1.0 / (9.0 * a);
        let t = 1.0 - d + z * d.sqrt();
        if t > 0.05 {
            a * t * t * t
        } else {
            ((p.ln() + lgamma(a + 1.0)) / a).exp().max(1e-300)
        }
    } else {
        let t = 1.0 - a * (0.253 + a * 0.12);
        if p < t {
            (p / t).powf(1.0 / a)
        } else {
            1.0 - (1.0 - (p - t) / (1.0 - t)).ln()
        }
    };
    if !x.is_finite() || x <= 0.0 {
        x = a;
    }

    // Safeguarded Halley iteration with dynamic bracket `[lo, hi]`.
    let log_gamma_a = lgamma(a);
    let (mut lo, mut hi) = (0.0f64, f64::INFINITY);
    for _ in 0..100 {
        let (px, qx) = inc_gamma_pq(a, x);
        let err = if use_lower { px - p } else { q - qx };
        if err == 0.0 {
            break;
        }
        if err < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }
        if hi.is_finite() && (hi - lo) <= 1e-15 * x.max(1e-300) {
            break;
        }
        let log_pdf = (a - 1.0) * x.ln() - x - log_gamma_a;
        let pdf = log_pdf.exp();
        if pdf > 0.0 && pdf.is_finite() {
            let delta = err / pdf;
            let r = (a - 1.0) / x - 1.0;
            let denom = 1.0 - 0.5 * delta * r;
            let step = if denom > 0.1 { delta / denom } else { delta };
            let x_new = x - step;
            if x_new.is_finite() && x_new > lo && x_new < hi {
                x = x_new;
                if step.abs() <= 1e-15 * x.max(1e-300) {
                    break;
                }
                continue;
            }
        }
        x = if hi.is_finite() {
            if lo > 0.0 && hi / lo > 16.0 {
                (lo * hi).sqrt()
            } else {
                0.5 * (lo + hi)
            }
        } else {
            (x * 2.0).max(a + 1.0)
        };
        if x == lo || x == hi {
            break;
        }
    }
    x
}

/// Garwood asymmetric Poisson confidence errors `(low_err, up_err)` for bin content `y` at confidence `level`,
/// matching ROOT's `TH1::GetBinErrorLow` / `TH1::GetBinErrorUp` under `TH1::kPoisson` (`level = 0.682689492`)
/// and `TH1::kPoisson2` (`level = 0.95`).
fn poisson_bin_error(y: f64, level: f64) -> (f64, f64) {
    if !level.is_finite() || !(0.0..=1.0).contains(&level) || !y.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if y < 0.0 {
        let e = y.abs().sqrt();
        return (e, e);
    }
    if level == 1.0 {
        return (y, f64::INFINITY);
    }
    let half_alpha = 0.5 * (1.0 - level);
    let n = y.floor();
    // For huge counts (`n >= 1e5`), use the Cornish-Fisher offset directly to avoid catastrophic cancellation
    // in `n - lower` and `upper - n` (even up to `TH1L` counts of `2^53`).
    if n >= 1e5 {
        let z = normal_quantile(half_alpha, 1.0);
        if z.is_finite() && z.abs() <= 0.02 * n.sqrt() {
            let delta_lo = gamma_cornish_fisher_delta(n, z);
            let delta_hi = gamma_cornish_fisher_delta(n + 1.0, -z);
            let frac = y - n;
            let low_err = (frac - delta_lo).max(0.0);
            let up_err = (1.0 - frac + delta_hi).max(0.0);
            return (low_err, up_err);
        }
    }
    let low_err = if n == 0.0 {
        0.0
    } else {
        let lower = gamma_quantile_pq(half_alpha, 1.0 - half_alpha, n);
        (y - lower).max(0.0)
    };
    let upper = gamma_quantile_pq(1.0 - half_alpha, half_alpha, n + 1.0);
    let up_err = (upper - y).max(0.0);
    (low_err, up_err)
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
    /// The stored sums, in the order `TH1::GetStats` returns them.
    pub(crate) fn stored_stats(&self) -> Vec<f64> {
        vec![self.tsumw, self.tsumw2, self.tsumwx, self.tsumwx2]
    }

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

    /// The 1-based bin index containing `x`, matching ROOT's `TAxis::FindFixBin`:
    /// `0` for underflow (`x < low_edge(1)`), `1..=bins` for in-range `[edge[i - 1], edge[i])`,
    /// and `bins + 1` for overflow (`x >= high_edge(bins)` or `x.is_nan()`).
    pub fn find_bin(&self, x: f64) -> usize {
        if self.x_axis.bins > 0 || !self.x_axis.edges.is_empty() {
            self.x_axis.find_bin(x)
        } else {
            find_bin_raw(self.bins, self.x_min, self.x_max, &self.edges, x)
        }
    }

    /// The sum of bin contents over `bins`, clamped safely to `0..=bins + 1` (returns `0.0` if empty
    /// or out of range). Pass `1..=h.bins` for in-range bins or `0..=h.bins + 1` to include flow bins.
    pub fn integral(&self, bins: RangeInclusive<usize>) -> f64 {
        let Some(range) = clamp_bin_range(bins, self.contents.len()) else {
            return 0.0;
        };
        range.map(|b| self.contents[b]).sum()
    }

    /// The sum of bin contents and its uncertainty `(integral, error)` over `bins`, clamped safely to
    /// `0..=bins + 1`, matching ROOT's `TH1::IntegralAndError` (summing `sumw2` per bin when present,
    /// otherwise `|content|`). Returns `(0.0, 0.0)` if `bins` is empty or out of range.
    pub fn integral_and_error(&self, bins: RangeInclusive<usize>) -> (f64, f64) {
        let Some(range) = clamp_bin_range(bins, self.contents.len()) else {
            return (0.0, 0.0);
        };
        let has_sumw2 = !self.sumw2.is_empty();
        let (mut sum, mut err2) = (0.0, 0.0);
        for b in range {
            let v = self.contents[b];
            sum += v;
            err2 += if has_sumw2 {
                self.sumw2.get(b).copied().unwrap_or_else(|| v.abs())
            } else {
                v.abs()
            };
        }
        let err = if err2 < 0.0 { 0.0 } else { err2.sqrt() };
        (sum, err)
    }

    /// Effective `[tsumw, tsumw2, tsumwx, tsumwx2]` matching ROOT's `TH1::GetStats`:
    /// uses stored statistics when `tsumw != 0.0` (or `entries <= 0.0`), and falls back to
    /// recomputing from in-range bin centers when `tsumw == 0.0 && entries > 0.0` (e.g. histograms
    /// filled via `TH1::SetBinContent`).
    fn effective_stats(&self) -> [f64; 4] {
        if self.tsumw == 0.0 && self.entries > 0.0 {
            if self.x_axis.bins > 0 || !self.x_axis.edges.is_empty() {
                stats_from_bins_1d(&self.x_axis, &self.contents, &self.sumw2)
            } else {
                let axis = Axis {
                    bins: self.bins,
                    min: self.x_min,
                    max: self.x_max,
                    edges: self.edges.clone(),
                    ..Axis::default()
                };
                stats_from_bins_1d(&axis, &self.contents, &self.sumw2)
            }
        } else {
            [self.tsumw, self.tsumw2, self.tsumwx, self.tsumwx2]
        }
    }

    /// The mean of the histogram, matching ROOT's `TH1::GetMean`.
    pub fn mean(&self) -> f64 {
        let [sumw, _, sumwx, _] = self.effective_stats();
        if sumw == 0.0 {
            0.0
        } else {
            sumwx / sumw
        }
    }

    /// The standard deviation of the histogram, matching ROOT's `TH1::GetStdDev`.
    pub fn std_dev(&self) -> f64 {
        let [sumw, _, sumwx, sumwx2] = self.effective_stats();
        if sumw == 0.0 {
            return 0.0;
        }
        let mean = sumwx / sumw;
        let rms2 = sumwx2 / sumw - mean * mean;
        if rms2 > 0.0 {
            rms2.sqrt()
        } else {
            0.0
        }
    }

    /// Merge consecutive groups of `group` in-range bins into a new histogram, matching ROOT's
    /// `TH1::Rebin(ngroup)`.
    ///
    /// When `group` does not evenly divide `self.bins`, the `self.bins % group` trailing in-range
    /// bins are folded into the overflow bin and the new x range ends at the last full group's
    /// upper edge, recomputing statistics from the new bin centers as ROOT does. When `group`
    /// divides `self.bins` evenly, the stored unbinned statistics are preserved verbatim.
    pub fn rebin(&self, group: usize) -> Result<Histogram1D> {
        if group == 0 || self.bins == 0 || group > self.bins {
            return Err(Error::Unsupported(format!(
                "cannot rebin histogram {} ({} bins) with group={group}",
                self.name, self.bins
            )));
        }
        let expected_cells = self.bins.checked_add(2).ok_or_else(|| {
            Error::format(
                0,
                format!("histogram {} bin count {} overflows", self.name, self.bins),
            )
        })?;
        if self.contents.len() != expected_cells {
            return Err(Error::format(
                0,
                format!(
                    "histogram {} has {} contents for {} bins (expected {expected_cells})",
                    self.name,
                    self.contents.len(),
                    self.bins
                ),
            ));
        }
        let has_sumw2 = !self.sumw2.is_empty();
        if has_sumw2 && self.sumw2.len() != expected_cells {
            return Err(Error::format(
                0,
                format!(
                    "histogram {} has {} sumw2 entries for {} cells",
                    self.name,
                    self.sumw2.len(),
                    expected_cells
                ),
            ));
        }
        let src_edges = if !self.x_axis.edges.is_empty() {
            &self.x_axis.edges
        } else {
            &self.edges
        };
        let is_variable = !src_edges.is_empty();
        if is_variable && src_edges.len() != self.bins + 1 {
            return Err(Error::format(
                0,
                format!(
                    "histogram {} has {} edges for {} bins",
                    self.name,
                    src_edges.len(),
                    self.bins
                ),
            ));
        }

        let new_bins = self.bins / group;
        let used_bins = new_bins * group;
        let (new_min, new_max, new_edges) = if is_variable {
            let edges: Vec<f64> = (0..=new_bins).map(|i| src_edges[i * group]).collect();
            (edges[0], edges[new_bins], edges)
        } else {
            let (min, max) = if self.x_axis.bins > 0 {
                (self.x_axis.min, self.x_axis.max)
            } else {
                (self.x_min, self.x_max)
            };
            let new_max = if used_bins == self.bins {
                max
            } else {
                min + used_bins as f64 * ((max - min) / self.bins as f64)
            };
            (min, new_max, Vec::new())
        };

        let mut new_contents = vec![0.0; new_bins + 2];
        let mut new_sumw2 = if has_sumw2 {
            vec![0.0; new_bins + 2]
        } else {
            Vec::new()
        };
        // Underflow is preserved.
        new_contents[0] = self.contents[0];
        if has_sumw2 {
            new_sumw2[0] = self.sumw2[0];
        }
        // In-range merged bins.
        for i in 0..new_bins {
            let start = i * group + 1;
            let end = start + group;
            let mut c_sum = 0.0;
            let mut w2_sum = 0.0;
            for b in start..end {
                c_sum += self.contents[b];
                if has_sumw2 {
                    w2_sum += self.sumw2[b];
                }
            }
            new_contents[i + 1] = c_sum;
            if has_sumw2 {
                new_sumw2[i + 1] = w2_sum;
            }
        }
        // Overflow: any trailing remainder bins plus the original overflow bin.
        let mut ov_c = self.contents[self.bins + 1];
        let mut ov_w2 = if has_sumw2 {
            self.sumw2[self.bins + 1]
        } else {
            0.0
        };
        for b in (used_bins + 1)..=self.bins {
            ov_c += self.contents[b];
            if has_sumw2 {
                ov_w2 += self.sumw2[b];
            }
        }
        new_contents[new_bins + 1] = ov_c;
        if has_sumw2 {
            new_sumw2[new_bins + 1] = ov_w2;
        }

        let mut new_x_axis = self.x_axis.clone();
        new_x_axis.bins = new_bins;
        new_x_axis.min = new_min;
        new_x_axis.max = new_max;
        new_x_axis.edges = new_edges.clone();
        if group > 1 {
            new_x_axis.labels.clear();
        }

        let [tsumw, tsumw2, tsumwx, tsumwx2] = if used_bins == self.bins {
            [self.tsumw, self.tsumw2, self.tsumwx, self.tsumwx2]
        } else {
            stats_from_bins_1d(&new_x_axis, &new_contents, &new_sumw2)
        };

        Ok(Histogram1D {
            class_name: self.class_name.clone(),
            name: self.name.clone(),
            title: self.title.clone(),
            bins: new_bins,
            x_min: new_min,
            x_max: new_max,
            edges: new_edges,
            entries: self.entries,
            contents: new_contents,
            sumw2: new_sumw2,
            x_axis: new_x_axis,
            y_axis: self.y_axis.clone(),
            z_axis: self.z_axis.clone(),
            tsumw,
            tsumw2,
            tsumwx,
            tsumwx2,
            bin_error_option: self.bin_error_option,
        })
    }

    /// Asymmetric Garwood Poisson confidence errors `(low_err, up_err)` for each in-range bin
    /// (`1..=bins`) at confidence `level` (e.g. `0.682689492` for ROOT's `TH1::kPoisson` or
    /// `0.95` for `TH1::kPoisson2`).
    ///
    /// Matches ROOT's `TH1::GetBinErrorLow` / `TH1::GetBinErrorUp`:
    /// `low_err = y - gamma_quantile((1 - level) / 2, floor(y), 1)` (0 when `floor(y) == 0`) and
    /// `up_err = gamma_quantile_c((1 - level) / 2, floor(y) + 1, 1) - y`.
    /// Negative bin contents fall back to symmetric `(sqrt(|y|), sqrt(|y|))`; out-of-domain
    /// `level` (outside `[0, 1]` or `NaN`) yields `(NaN, NaN)`.
    pub fn errors_poisson(&self, level: f64) -> Vec<(f64, f64)> {
        let Some(slice) = self.contents.get(1..=self.bins) else {
            return Vec::new();
        };
        slice.iter().map(|&y| poisson_bin_error(y, level)).collect()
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
    /// The stored sums, in the order `TH2::GetStats` returns them.
    pub(crate) fn stored_stats(&self) -> Vec<f64> {
        vec![
            self.tsumw,
            self.tsumw2,
            self.tsumwx,
            self.tsumwx2,
            self.tsumwy,
            self.tsumwy2,
            self.tsumwxy,
        ]
    }

    /// The cell of x bin `ix` and y bin `iy` (0 to `bins + 1` on each axis): `ix + (nx + 2) * iy`.
    pub fn cell(&self, ix: usize, iy: usize) -> Option<usize> {
        let (nx, ny) = (
            self.x_axis.bins.saturating_add(2),
            self.y_axis.bins.saturating_add(2),
        );
        (ix < nx && iy < ny).then(|| nx.checked_mul(iy)?.checked_add(ix))?
    }

    /// The squared error of a cell with the `Normal` bin error option: its sum of squared weights, or the
    /// absolute content without `fSumw2`.
    pub fn variance(&self, cell: usize) -> f64 {
        self.sumw2
            .get(cell)
            .copied()
            .unwrap_or_else(|| self.contents.get(cell).map_or(0.0, |v| v.abs()))
    }

    /// The 1-based `(ix, iy)` bin indices containing `(x, y)`, matching `Axis::find_bin` on each axis.
    pub fn find_bin(&self, x: f64, y: f64) -> (usize, usize) {
        (self.x_axis.find_bin(x), self.y_axis.find_bin(y))
    }

    /// The sum of cell contents over `x_bins` × `y_bins`, each clamped safely to `0..=bins + 1`
    /// (returns `0.0` if either range is empty or out of bounds).
    pub fn integral(&self, x_bins: RangeInclusive<usize>, y_bins: RangeInclusive<usize>) -> f64 {
        self.integral_and_error(x_bins, y_bins).0
    }

    /// The sum of cell contents and its uncertainty `(integral, error)` over `x_bins` × `y_bins`,
    /// clamped safely to `0..=bins + 1`, matching ROOT's `TH2::IntegralAndError`.
    pub fn integral_and_error(
        &self,
        x_bins: RangeInclusive<usize>,
        y_bins: RangeInclusive<usize>,
    ) -> (f64, f64) {
        let Some(xr) = clamp_bin_range(x_bins, self.x_axis.bins.saturating_add(2)) else {
            return (0.0, 0.0);
        };
        let Some(yr) = clamp_bin_range(y_bins, self.y_axis.bins.saturating_add(2)) else {
            return (0.0, 0.0);
        };
        let (mut sum, mut err2) = (0.0, 0.0);
        for iy in yr {
            for ix in xr.clone() {
                if let Some(cell) = self.cell(ix, iy) {
                    if let Some(&v) = self.contents.get(cell) {
                        sum += v;
                        err2 += self.variance(cell);
                    }
                }
            }
        }
        let err = if err2 < 0.0 { 0.0 } else { err2.sqrt() };
        (sum, err)
    }

    /// Project onto the x axis by summing over `y_bins` (clamped to `0..=y_axis.bins + 1`),
    /// matching ROOT's `TH2::ProjectionX`.
    ///
    /// Pass `1..=h.y_axis.bins` to integrate in-range y bins (preserving exact stored unbinned x
    /// statistics when `tsumw != 0`) or `0..=h.y_axis.bins + 1` to include y underflow and overflow.
    pub fn projection_x(&self, y_bins: RangeInclusive<usize>) -> Histogram1D {
        let nx = self.x_axis.bins;
        let n_cells = nx.checked_add(2).unwrap_or(0);
        let has_sumw2 = !self.sumw2.is_empty();
        let mut contents = vec![0.0; n_cells];
        let mut sumw2 = if has_sumw2 {
            vec![0.0; n_cells]
        } else {
            Vec::new()
        };
        let yr = clamp_bin_range(y_bins, self.y_axis.bins.saturating_add(2));
        if let Some(ref yr) = yr {
            for iy in yr.clone() {
                for ix in 0..n_cells {
                    if let Some(cell) = self.cell(ix, iy) {
                        if let Some(&v) = self.contents.get(cell) {
                            contents[ix] += v;
                        }
                        if has_sumw2 {
                            if let Some(&w2) = self.sumw2.get(cell) {
                                sumw2[ix] += w2;
                            }
                        }
                    }
                }
            }
        }
        let full_in_range =
            self.y_axis.bins > 0 && yr == Some(1..=self.y_axis.bins) && self.tsumw != 0.0;
        let exact_stats =
            full_in_range.then_some([self.tsumw, self.tsumw2, self.tsumwx, self.tsumwx2]);
        build_projected_1d(
            format!("{}_px", self.name),
            self.title.clone(),
            self.x_axis.clone(),
            contents,
            sumw2,
            exact_stats,
            self.bin_error_option,
        )
    }

    /// Project onto the y axis by summing over `x_bins` (clamped to `0..=x_axis.bins + 1`),
    /// matching ROOT's `TH2::ProjectionY`.
    ///
    /// Pass `1..=h.x_axis.bins` to integrate in-range x bins (preserving exact stored unbinned y
    /// statistics when `tsumw != 0`) or `0..=h.x_axis.bins + 1` to include x underflow and overflow.
    pub fn projection_y(&self, x_bins: RangeInclusive<usize>) -> Histogram1D {
        let ny = self.y_axis.bins;
        let n_cells = ny.checked_add(2).unwrap_or(0);
        let has_sumw2 = !self.sumw2.is_empty();
        let mut contents = vec![0.0; n_cells];
        let mut sumw2 = if has_sumw2 {
            vec![0.0; n_cells]
        } else {
            Vec::new()
        };
        let xr = clamp_bin_range(x_bins, self.x_axis.bins.saturating_add(2));
        if let Some(ref xr) = xr {
            for iy in 0..n_cells {
                for ix in xr.clone() {
                    if let Some(cell) = self.cell(ix, iy) {
                        if let Some(&v) = self.contents.get(cell) {
                            contents[iy] += v;
                        }
                        if has_sumw2 {
                            if let Some(&w2) = self.sumw2.get(cell) {
                                sumw2[iy] += w2;
                            }
                        }
                    }
                }
            }
        }
        let full_in_range =
            self.x_axis.bins > 0 && xr == Some(1..=self.x_axis.bins) && self.tsumw != 0.0;
        let exact_stats =
            full_in_range.then_some([self.tsumw, self.tsumw2, self.tsumwy, self.tsumwy2]);
        build_projected_1d(
            format!("{}_py", self.name),
            self.title.clone(),
            self.y_axis.clone(),
            contents,
            sumw2,
            exact_stats,
            self.bin_error_option,
        )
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
    /// The stored sums, in the order `TH3::GetStats` returns them.
    pub(crate) fn stored_stats(&self) -> Vec<f64> {
        vec![
            self.tsumw,
            self.tsumw2,
            self.tsumwx,
            self.tsumwx2,
            self.tsumwy,
            self.tsumwy2,
            self.tsumwxy,
            self.tsumwz,
            self.tsumwz2,
            self.tsumwxz,
            self.tsumwyz,
        ]
    }

    /// The cell of bins `(ix, iy, iz)` (0 to `bins + 1` on each axis): `ix + (nx + 2) * (iy + (ny + 2) * iz)`.
    pub fn cell(&self, ix: usize, iy: usize, iz: usize) -> Option<usize> {
        let (nx, ny, nz) = (
            self.x_axis.bins.saturating_add(2),
            self.y_axis.bins.saturating_add(2),
            self.z_axis.bins.saturating_add(2),
        );
        (ix < nx && iy < ny && iz < nz).then(|| {
            nx.checked_mul(ny.checked_mul(iz)?.checked_add(iy)?)?
                .checked_add(ix)
        })?
    }

    /// The squared error of a cell with the `Normal` bin error option, as `Histogram2D::variance`.
    pub fn variance(&self, cell: usize) -> f64 {
        self.sumw2
            .get(cell)
            .copied()
            .unwrap_or_else(|| self.contents.get(cell).map_or(0.0, |v| v.abs()))
    }

    /// The 1-based `(ix, iy, iz)` bin indices containing `(x, y, z)`, matching `Axis::find_bin` on each axis.
    pub fn find_bin(&self, x: f64, y: f64, z: f64) -> (usize, usize, usize) {
        (
            self.x_axis.find_bin(x),
            self.y_axis.find_bin(y),
            self.z_axis.find_bin(z),
        )
    }

    /// The sum of cell contents over `x_bins` × `y_bins` × `z_bins`, each clamped safely to `0..=bins + 1`.
    pub fn integral(
        &self,
        x_bins: RangeInclusive<usize>,
        y_bins: RangeInclusive<usize>,
        z_bins: RangeInclusive<usize>,
    ) -> f64 {
        self.integral_and_error(x_bins, y_bins, z_bins).0
    }

    /// The sum of cell contents and its uncertainty `(integral, error)` over `x_bins` × `y_bins` × `z_bins`,
    /// clamped safely to `0..=bins + 1`, matching ROOT's `TH3::IntegralAndError`.
    pub fn integral_and_error(
        &self,
        x_bins: RangeInclusive<usize>,
        y_bins: RangeInclusive<usize>,
        z_bins: RangeInclusive<usize>,
    ) -> (f64, f64) {
        let Some(xr) = clamp_bin_range(x_bins, self.x_axis.bins.saturating_add(2)) else {
            return (0.0, 0.0);
        };
        let Some(yr) = clamp_bin_range(y_bins, self.y_axis.bins.saturating_add(2)) else {
            return (0.0, 0.0);
        };
        let Some(zr) = clamp_bin_range(z_bins, self.z_axis.bins.saturating_add(2)) else {
            return (0.0, 0.0);
        };
        let (mut sum, mut err2) = (0.0, 0.0);
        for iz in zr {
            for iy in yr.clone() {
                for ix in xr.clone() {
                    if let Some(cell) = self.cell(ix, iy, iz) {
                        if let Some(&v) = self.contents.get(cell) {
                            sum += v;
                            err2 += self.variance(cell);
                        }
                    }
                }
            }
        }
        let err = if err2 < 0.0 { 0.0 } else { err2.sqrt() };
        (sum, err)
    }

    /// Project onto the x axis by summing over `y_bins` × `z_bins`, matching ROOT's `TH3::Project3D("x")`.
    pub fn projection_x(
        &self,
        y_bins: RangeInclusive<usize>,
        z_bins: RangeInclusive<usize>,
    ) -> Histogram1D {
        let n_cells = self.x_axis.bins.checked_add(2).unwrap_or(0);
        let has_sumw2 = !self.sumw2.is_empty();
        let mut contents = vec![0.0; n_cells];
        let mut sumw2 = if has_sumw2 {
            vec![0.0; n_cells]
        } else {
            Vec::new()
        };
        let yr = clamp_bin_range(y_bins, self.y_axis.bins.saturating_add(2));
        let zr = clamp_bin_range(z_bins, self.z_axis.bins.saturating_add(2));
        if let (Some(ref yr), Some(ref zr)) = (&yr, &zr) {
            for iz in zr.clone() {
                for iy in yr.clone() {
                    for ix in 0..n_cells {
                        if let Some(cell) = self.cell(ix, iy, iz) {
                            if let Some(&v) = self.contents.get(cell) {
                                contents[ix] += v;
                            }
                            if has_sumw2 {
                                if let Some(&w2) = self.sumw2.get(cell) {
                                    sumw2[ix] += w2;
                                }
                            }
                        }
                    }
                }
            }
        }
        let full_in_range = self.y_axis.bins > 0
            && self.z_axis.bins > 0
            && yr == Some(1..=self.y_axis.bins)
            && zr == Some(1..=self.z_axis.bins)
            && self.tsumw != 0.0;
        let exact_stats =
            full_in_range.then_some([self.tsumw, self.tsumw2, self.tsumwx, self.tsumwx2]);
        build_projected_1d(
            format!("{}_x", self.name),
            self.title.clone(),
            self.x_axis.clone(),
            contents,
            sumw2,
            exact_stats,
            self.bin_error_option,
        )
    }

    /// Project onto the y axis by summing over `x_bins` × `z_bins`, matching ROOT's `TH3::Project3D("y")`.
    pub fn projection_y(
        &self,
        x_bins: RangeInclusive<usize>,
        z_bins: RangeInclusive<usize>,
    ) -> Histogram1D {
        let n_cells = self.y_axis.bins.checked_add(2).unwrap_or(0);
        let has_sumw2 = !self.sumw2.is_empty();
        let mut contents = vec![0.0; n_cells];
        let mut sumw2 = if has_sumw2 {
            vec![0.0; n_cells]
        } else {
            Vec::new()
        };
        let xr = clamp_bin_range(x_bins, self.x_axis.bins.saturating_add(2));
        let zr = clamp_bin_range(z_bins, self.z_axis.bins.saturating_add(2));
        if let (Some(ref xr), Some(ref zr)) = (&xr, &zr) {
            for iz in zr.clone() {
                for iy in 0..n_cells {
                    for ix in xr.clone() {
                        if let Some(cell) = self.cell(ix, iy, iz) {
                            if let Some(&v) = self.contents.get(cell) {
                                contents[iy] += v;
                            }
                            if has_sumw2 {
                                if let Some(&w2) = self.sumw2.get(cell) {
                                    sumw2[iy] += w2;
                                }
                            }
                        }
                    }
                }
            }
        }
        let full_in_range = self.x_axis.bins > 0
            && self.z_axis.bins > 0
            && xr == Some(1..=self.x_axis.bins)
            && zr == Some(1..=self.z_axis.bins)
            && self.tsumw != 0.0;
        let exact_stats =
            full_in_range.then_some([self.tsumw, self.tsumw2, self.tsumwy, self.tsumwy2]);
        build_projected_1d(
            format!("{}_y", self.name),
            self.title.clone(),
            self.y_axis.clone(),
            contents,
            sumw2,
            exact_stats,
            self.bin_error_option,
        )
    }

    /// Project onto the z axis by summing over `x_bins` × `y_bins`, matching ROOT's `TH3::Project3D("z")`.
    pub fn projection_z(
        &self,
        x_bins: RangeInclusive<usize>,
        y_bins: RangeInclusive<usize>,
    ) -> Histogram1D {
        let n_cells = self.z_axis.bins.checked_add(2).unwrap_or(0);
        let has_sumw2 = !self.sumw2.is_empty();
        let mut contents = vec![0.0; n_cells];
        let mut sumw2 = if has_sumw2 {
            vec![0.0; n_cells]
        } else {
            Vec::new()
        };
        let xr = clamp_bin_range(x_bins, self.x_axis.bins.saturating_add(2));
        let yr = clamp_bin_range(y_bins, self.y_axis.bins.saturating_add(2));
        if let (Some(ref xr), Some(ref yr)) = (&xr, &yr) {
            for iz in 0..n_cells {
                for iy in yr.clone() {
                    for ix in xr.clone() {
                        if let Some(cell) = self.cell(ix, iy, iz) {
                            if let Some(&v) = self.contents.get(cell) {
                                contents[iz] += v;
                            }
                            if has_sumw2 {
                                if let Some(&w2) = self.sumw2.get(cell) {
                                    sumw2[iz] += w2;
                                }
                            }
                        }
                    }
                }
            }
        }
        let full_in_range = self.x_axis.bins > 0
            && self.y_axis.bins > 0
            && xr == Some(1..=self.x_axis.bins)
            && yr == Some(1..=self.y_axis.bins)
            && self.tsumw != 0.0;
        let exact_stats =
            full_in_range.then_some([self.tsumw, self.tsumw2, self.tsumwz, self.tsumwz2]);
        build_projected_1d(
            format!("{}_z", self.name),
            self.title.clone(),
            self.z_axis.clone(),
            contents,
            sumw2,
            exact_stats,
            self.bin_error_option,
        )
    }

    /// Project onto the `(x, y)` plane by summing over `z_bins`.
    ///
    /// The returned `Histogram2D` puts `self.x_axis` on its x axis and `self.y_axis` on its y axis
    /// (corresponding to ROOT's `TH3::Project3D("yx")`).
    pub fn project_xy(&self, z_bins: RangeInclusive<usize>) -> Histogram2D {
        let nx_cells = self.x_axis.bins.checked_add(2).unwrap_or(0);
        let ny_cells = self.y_axis.bins.checked_add(2).unwrap_or(0);
        let n_cells = nx_cells.checked_mul(ny_cells).unwrap_or(0);
        let has_sumw2 = !self.sumw2.is_empty();
        let mut contents = vec![0.0; n_cells];
        let mut sumw2 = if has_sumw2 {
            vec![0.0; n_cells]
        } else {
            Vec::new()
        };
        let zr = clamp_bin_range(z_bins, self.z_axis.bins.saturating_add(2));
        if let Some(ref zr) = zr {
            if n_cells > 0 {
                for iz in zr.clone() {
                    for iy in 0..ny_cells {
                        for ix in 0..nx_cells {
                            let dst = ix + nx_cells * iy;
                            if let Some(src) = self.cell(ix, iy, iz) {
                                if let Some(&v) = self.contents.get(src) {
                                    contents[dst] += v;
                                }
                                if has_sumw2 {
                                    if let Some(&w2) = self.sumw2.get(src) {
                                        sumw2[dst] += w2;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let full_in_range =
            self.z_axis.bins > 0 && zr == Some(1..=self.z_axis.bins) && self.tsumw != 0.0;
        let exact_stats = full_in_range.then_some([
            self.tsumw,
            self.tsumw2,
            self.tsumwx,
            self.tsumwx2,
            self.tsumwy,
            self.tsumwy2,
            self.tsumwxy,
        ]);
        build_projected_2d(
            format!("{}_xy", self.name),
            self.title.clone(),
            (self.x_axis.clone(), self.y_axis.clone()),
            contents,
            sumw2,
            exact_stats,
            self.bin_error_option,
        )
    }

    /// Project onto the `(x, z)` plane by summing over `y_bins`.
    ///
    /// The returned `Histogram2D` puts `self.x_axis` on its x axis and `self.z_axis` on its y axis
    /// (corresponding to ROOT's `TH3::Project3D("zx")`).
    pub fn project_xz(&self, y_bins: RangeInclusive<usize>) -> Histogram2D {
        let nx_cells = self.x_axis.bins.checked_add(2).unwrap_or(0);
        let nz_cells = self.z_axis.bins.checked_add(2).unwrap_or(0);
        let n_cells = nx_cells.checked_mul(nz_cells).unwrap_or(0);
        let has_sumw2 = !self.sumw2.is_empty();
        let mut contents = vec![0.0; n_cells];
        let mut sumw2 = if has_sumw2 {
            vec![0.0; n_cells]
        } else {
            Vec::new()
        };
        let yr = clamp_bin_range(y_bins, self.y_axis.bins.saturating_add(2));
        if let Some(ref yr) = yr {
            if n_cells > 0 {
                for iz in 0..nz_cells {
                    for iy in yr.clone() {
                        for ix in 0..nx_cells {
                            let dst = ix + nx_cells * iz;
                            if let Some(src) = self.cell(ix, iy, iz) {
                                if let Some(&v) = self.contents.get(src) {
                                    contents[dst] += v;
                                }
                                if has_sumw2 {
                                    if let Some(&w2) = self.sumw2.get(src) {
                                        sumw2[dst] += w2;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let full_in_range =
            self.y_axis.bins > 0 && yr == Some(1..=self.y_axis.bins) && self.tsumw != 0.0;
        let exact_stats = full_in_range.then_some([
            self.tsumw,
            self.tsumw2,
            self.tsumwx,
            self.tsumwx2,
            self.tsumwz,
            self.tsumwz2,
            self.tsumwxz,
        ]);
        build_projected_2d(
            format!("{}_xz", self.name),
            self.title.clone(),
            (self.x_axis.clone(), self.z_axis.clone()),
            contents,
            sumw2,
            exact_stats,
            self.bin_error_option,
        )
    }

    /// Project onto the `(y, z)` plane by summing over `x_bins`.
    ///
    /// The returned `Histogram2D` puts `self.y_axis` on its x axis and `self.z_axis` on its y axis
    /// (corresponding to ROOT's `TH3::Project3D("zy")`).
    pub fn project_yz(&self, x_bins: RangeInclusive<usize>) -> Histogram2D {
        let ny_cells = self.y_axis.bins.checked_add(2).unwrap_or(0);
        let nz_cells = self.z_axis.bins.checked_add(2).unwrap_or(0);
        let n_cells = ny_cells.checked_mul(nz_cells).unwrap_or(0);
        let has_sumw2 = !self.sumw2.is_empty();
        let mut contents = vec![0.0; n_cells];
        let mut sumw2 = if has_sumw2 {
            vec![0.0; n_cells]
        } else {
            Vec::new()
        };
        let xr = clamp_bin_range(x_bins, self.x_axis.bins.saturating_add(2));
        if let Some(ref xr) = xr {
            if n_cells > 0 {
                for iz in 0..nz_cells {
                    for iy in 0..ny_cells {
                        let dst = iy + ny_cells * iz;
                        for ix in xr.clone() {
                            if let Some(src) = self.cell(ix, iy, iz) {
                                if let Some(&v) = self.contents.get(src) {
                                    contents[dst] += v;
                                }
                                if has_sumw2 {
                                    if let Some(&w2) = self.sumw2.get(src) {
                                        sumw2[dst] += w2;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let full_in_range =
            self.x_axis.bins > 0 && xr == Some(1..=self.x_axis.bins) && self.tsumw != 0.0;
        let exact_stats = full_in_range.then_some([
            self.tsumw,
            self.tsumw2,
            self.tsumwy,
            self.tsumwy2,
            self.tsumwz,
            self.tsumwz2,
            self.tsumwyz,
        ]);
        build_projected_2d(
            format!("{}_yz", self.name),
            self.title.clone(),
            (self.y_axis.clone(), self.z_axis.clone()),
            contents,
            sumw2,
            exact_stats,
            self.bin_error_option,
        )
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

    /// The stored sums, in the order `GetStats` returns them.
    pub(crate) fn stored_stats(&self) -> Vec<f64> {
        match self {
            AnyHistogram::One(h) => h.stored_stats(),
            AnyHistogram::Two(h) => h.stored_stats(),
            AnyHistogram::Three(h) => h.stored_stats(),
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
        Ok(if c.clone().version()?.end.is_some() {
            Layout::Root
        } else {
            Layout::Geant4
        })
    }
}

/// The version header of a histogram class's record: in the ROOT layout with a byte count, returning (version,
/// end); in the Geant4 layout the version `geant4` without one, returning (version, `None`).
pub(crate) fn record(
    c: &mut Cursor,
    class: &str,
    layout: Layout,
    geant4: u16,
) -> Result<(u16, Option<usize>)> {
    if layout == Layout::Root {
        let (version, end) = counted_version(c, class)?;
        return Ok((version, Some(end)));
    }
    let header = c.version()?;
    if header.end.is_some() {
        return Err(c.error(format!(
            "{class} with a byte count inside a histogram written without them (tools::wroot)"
        )));
    }
    if header.version != geant4 {
        return Err(Error::Unsupported(format!(
            "{class} class version {} without a byte count (tools::wroot writes version {geant4})",
            header.version
        )));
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
        return Err(c.error(format!(
            "axis {name}: {} edges for {bins} bins",
            edges.len()
        )));
    }
    let mut labels = Vec::new();
    if layout == Layout::Geant4 {
        let _first = c.i32()?;
        let _last = c.i32()?;
        let _time_display = c.u8()?;
        let _time_format = c.string()?;
        exact(c, end, "TAxis", version)?;
        return Ok(Axis {
            name,
            title,
            bins,
            min,
            max,
            edges,
            labels,
            attributes,
        });
    }
    if version < 9 {
        finish(c, end, "TAxis")?;
        return Ok(Axis {
            name,
            title,
            bins,
            min,
            max,
            edges,
            labels,
            attributes,
        });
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
    Ok(Axis {
        name,
        title,
        bins,
        min,
        max,
        edges,
        labels,
        attributes,
    })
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
        return Err(Error::Unsupported(format!(
            "TH1 class version {version} (written before ROOT 5.10)"
        )));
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
        return Ok(Th1 {
            name,
            title,
            cells,
            axes,
            entries,
            stats,
            sumw2,
            bin_error_option: BinErrorOption::Normal,
        });
    }
    let buffer_size = count(c, "TH1::fBufferSize")?;
    // fBuffer[0] is the number of fills held in the buffer: positive while they are not in the bins yet, minus that
    // number once TH1::BufferEmpty has filled them in and kept the buffer.
    if let Some(buffer) = counted_f64(c, buffer_size, "TH1::fBuffer")? {
        if buffer.first().is_some_and(|&n| n > 0.0) {
            return Err(Error::Unsupported(format!(
                "histogram {name} written with {} fills still in its buffer (TH1::SetBuffer)",
                buffer[0]
            )));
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
    Ok(Th1 {
        name,
        title,
        cells,
        axes,
        entries,
        stats,
        sumw2,
        bin_error_option,
    })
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
pub(crate) fn outer(
    c: &mut Cursor,
    class: &str,
    dimension: usize,
    layout: Layout,
) -> Result<(u16, Option<usize>)> {
    if layout == Layout::Geant4 {
        if !class.ends_with(['F', 'D']) {
            return Err(Error::Unsupported(format!(
                "{class} without a byte count (tools::wroot writes only F and D kinds)"
            )));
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
        return Err(Error::Unsupported(format!(
            "{class} class version {version}"
        )));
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
    let expected = th1
        .axes
        .iter()
        .take(dimension)
        .try_fold(1usize, |n, a| n.checked_mul(a.bins.checked_add(2)?));
    if expected != Some(th1.cells) {
        return Err(c.error(format!(
            "{} cells for axes of {:?} bins: not a {dimension}-dimensional histogram",
            th1.cells,
            th1.axes.iter().map(|a| a.bins).collect::<Vec<_>>()
        )));
    }
    if !th1.sumw2.is_empty() && th1.sumw2.len() != th1.cells {
        return Err(c.error(format!(
            "{} sums of squared weights for {} cells",
            th1.sumw2.len(),
            th1.cells
        )));
    }
    Ok(())
}

/// The `TH1` record and contents of a one-dimensional histogram of `class` (also a `TProfile`'s `TH1D` base).
pub(crate) fn read_histogram1d(
    c: &mut Cursor,
    class: &str,
    content_class: &str,
    layout: Layout,
) -> Result<Histogram1D> {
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
pub(crate) fn read_histogram2d(
    c: &mut Cursor,
    class: &str,
    content_class: &str,
    layout: Layout,
) -> Result<Histogram2D> {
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
        return Err(Error::Unsupported(format!(
            "TAtt3D version {}",
            att3d.version
        )));
    }
    let s = [
        c.f64()?,
        c.f64()?,
        c.f64()?,
        c.f64()?,
        c.f64()?,
        c.f64()?,
        c.f64()?,
    ];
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
    let dimension = histogram_dimension(class).ok_or_else(|| {
        c.error(format!(
            "{class} is not a histogram (TH1, TH2 or TH3 of kind C, S, I, L, F or D)"
        ))
    })?;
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
        return Err(c.error(format!(
            "{class} is not a one-dimensional histogram (TH1C, TH1S, TH1I, TH1L, TH1F or TH1D)"
        )));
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
        return Err(c.error(format!(
            "{class} is not a two-dimensional histogram (TH2C, TH2S, TH2I, TH2L, TH2F or TH2D)"
        )));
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
        return Err(c.error(format!(
            "{class} is not a three-dimensional histogram (TH3C, TH3S, TH3I, TH3L, TH3F or TH3D)"
        )));
    }
    match parse_histogram(class, object, origin)? {
        AnyHistogram::Three(h) => Ok(h),
        _ => Err(c.error(format!("{class} did not read as three dimensions"))),
    }
}
