//! `TEfficiency`: the histograms of passed and total events (one, two or three dimensions), the settings ROOT
//! derives the efficiency and its interval from, and the efficiency and interval of each bin as ROOT computes them.
//!
//! A `TEfficiency` (version 2) is written as its `TNamed` (whose `fBits` hold the `kIsBayesian`, `kPosteriorMode`,
//! `kShortestInterval`, `kUseBinPrior` and `kUseWeights` bits), line, fill and marker attributes, then
//! `fBeta_alpha`, `fBeta_beta`, `fBeta_bin_params` (a `std::vector<std::pair<double, double>>`, written member-wise:
//! a byte count, a version with the member-wise bit, the pair's class version and checksum, the count, then every
//! `first`, then every `second`), `fConfLevel`, `fFunctions` (a `TList`, skipped by its byte count),
//! `fPassedHistogram` (an object pointer to a histogram), `fStatisticOption`, `fTotalHistogram` (another) and
//! `fWeight`. Other versions are refused with `Error::Unsupported`.
//!
//! `Efficiency::interval` gives, for a bin, what `TEfficiency::GetEfficiency`, `GetEfficiencyErrorLow` and
//! `GetEfficiencyErrorUp` return (ROOT 6.38, `hist/hist/src/TEfficiency.cxx`), from the stored bits, statistic option,
//! confidence level and priors:
//!
//! - with `kIsBayesian`, the posterior Beta(passed + alpha, total - passed + beta) (alpha and beta the bin's own
//!   prior with `kUseBinPrior` and a `fBeta_bin_params` entry for the bin, else the global one): its mean, or its mode
//!   with `kPosteriorMode`, and its central interval, or the shortest one with `kShortestInterval`;
//! - otherwise passed / total (0 when total is 0) and the interval of the statistic option: Clopper-Pearson, the
//!   normal approximation, Wilson, Agresti-Coull, Feldman-Cousins or mid-P. A Bayesian option without
//!   `kIsBayesian` (which `SetStatisticOption` never leaves) gets Clopper-Pearson, the one ROOT's constructor sets;
//! - with `kUseWeights`, the counts are the bins' sums of weights: a Bayesian posterior counts them in units of the
//!   total's sum of squared weights (`passed * total / tw2`, `(total - passed) * total / tw2`), and every
//!   frequentist option is the normal approximation with variance `(pw2 (1 - 2 eff) + tw2 eff^2) / total^2`, as ROOT
//!   switches it to `kFNormal`.
//!
//! These are the numbers ROOT returns for the `TEfficiency` before it was written. For a `TEfficiency` read from a
//! file, ROOT 6.38 returns Clopper-Pearson errors for every frequentist option instead: its interval function
//! (`fBoundary`) is not written and the default constructor's Clopper-Pearson is never replaced when the object is
//! read; calling `SetStatisticOption(GetStatisticOption())` on the object read (for a frequentist option) gives
//! these numbers again.

use crate::cursor::Cursor;
use crate::cursor::STREAMED_MEMBER_WISE;
use crate::error::{Error, Result};
use crate::histogram::{read_histogram, AnyHistogram, Layout};
use crate::special::{
    beta_cdf, beta_cdf_c, beta_pdf, beta_quantile, beta_quantile_c, binomial_pdf, brent_minimum,
    normal_quantile, normal_quantile_c,
};
use crate::streamed::{count, counted_version, exact, finish, pointer, tnamed, values, Pointer};

/// `TEfficiency::EStatOption`: how ROOT computes the confidence interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EfficiencyStatistic {
    /// `kFCP`: Clopper-Pearson (ROOT's default).
    ClopperPearson,
    /// `kFNormal`: the normal approximation.
    Normal,
    /// `kFWilson`: Wilson.
    Wilson,
    /// `kFAC`: Agresti-Coull.
    AgrestiCoull,
    /// `kFFC`: Feldman-Cousins.
    FeldmanCousins,
    /// `kBJeffrey`: Bayesian with a Jeffrey prior, Beta(0.5, 0.5).
    BayesianJeffrey,
    /// `kBUniform`: Bayesian with a uniform prior, Beta(1, 1).
    BayesianUniform,
    /// `kBBayesian`: Bayesian with the prior Beta(`beta_alpha`, `beta_beta`) (or the per-bin ones).
    Bayesian,
    /// `kMidP`: mid-P Lancaster.
    MidP,
}

/// A `TEfficiency`, as written.
#[derive(Debug, Clone, PartialEq)]
pub struct Efficiency {
    /// `TEfficiency`.
    pub class_name: String,
    pub name: String,
    pub title: String,
    /// `fPassedHistogram`.
    pub passed: AnyHistogram,
    /// `fTotalHistogram`.
    pub total: AnyHistogram,
    /// `fStatisticOption`.
    pub statistic: EfficiencyStatistic,
    /// `fConfLevel`.
    pub confidence_level: f64,
    /// `fBeta_alpha`, `fBeta_beta`: the global Beta prior.
    pub beta_alpha: f64,
    pub beta_beta: f64,
    /// `fBeta_bin_params`: (alpha, beta) per global bin of the histograms; empty unless
    /// `TEfficiency::SetBetaBinParameters` was called.
    pub beta_bin_parameters: Vec<(f64, f64)>,
    /// `fWeight`: the weight of the whole object when combining.
    pub weight: f64,
    /// The `kUseWeights` bit (`TEfficiency::UsesWeights`): the histograms were filled with weights.
    pub uses_weights: bool,
    /// The `kIsBayesian` bit.
    pub is_bayesian: bool,
    /// The `kPosteriorMode` bit (the mode of the posterior instead of its mean, Bayesian only).
    pub posterior_mode: bool,
    /// The `kShortestInterval` bit (the shortest interval instead of the central one, Bayesian only).
    pub shortest_interval: bool,
    /// The `kUseBinPrior` bit: `beta_bin_parameters` are used.
    pub uses_bin_prior: bool,
}

/// The efficiency of one bin and its errors, as `TEfficiency` computes them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EfficiencyInterval {
    /// `TEfficiency::GetEfficiency`.
    pub efficiency: f64,
    /// `TEfficiency::GetEfficiencyErrorLow`: the efficiency minus the interval's lower edge.
    pub error_low: f64,
    /// `TEfficiency::GetEfficiencyErrorUp`: the interval's upper edge minus the efficiency.
    pub error_up: f64,
}

impl Efficiency {
    /// The dimension of the histograms (1, 2 or 3).
    pub fn dimension(&self) -> usize {
        self.total.dimension()
    }

    /// The (alpha, beta) of the Beta prior of global bin `bin`, as `TEfficiency` takes it: the bin's own with
    /// `kUseBinPrior` and an entry of `fBeta_bin_params` for the bin, otherwise the global one.
    pub fn prior(&self, bin: usize) -> (f64, f64) {
        match self.beta_bin_parameters.get(bin) {
            Some(&prior) if self.uses_bin_prior => prior,
            _ => (self.beta_alpha, self.beta_beta),
        }
    }

    /// The efficiency and its errors in global bin `bin` (0 is the underflow; the histograms' global-bin order, as
    /// `Histogram2D::cell` and `Histogram3D::cell` give it), as ROOT computes them for this `TEfficiency` (see the
    /// module documentation). An error for a bin outside the histograms, and for a Feldman-Cousins interval of more
    /// than `MOST_FELDMAN_COUSINS` total events.
    pub fn interval(&self, bin: usize) -> Result<EfficiencyInterval> {
        let cells = self.total.contents().len();
        let (Some(&total), Some(&passed)) = (
            self.total.contents().get(bin),
            self.passed.contents().get(bin),
        ) else {
            return Err(Error::Interval(format!(
                "TEfficiency {}: bin {bin} outside its {cells} cells",
                self.name
            )));
        };
        // TArrayD::At outside the array (no fSumw2) is 0.
        let tw2 = self.total.sumw2().get(bin).copied().unwrap_or(0.0);
        let pw2 = self.passed.sumw2().get(bin).copied().unwrap_or(0.0);
        let level = self.confidence_level;
        let (alpha, beta) = self.prior(bin);
        let (efficiency, low, up) = if self.is_bayesian {
            // The posterior's parameters, or None for weighted bins without squared weights.
            let posterior = if !self.uses_weights {
                Some((passed + alpha, total - passed + beta))
            } else if tw2 <= 0.0 {
                None
            } else {
                let norm = total / tw2;
                Some((passed * norm + alpha, (total - passed) * norm + beta))
            };
            let Some((a, b)) = posterior else {
                return Ok(EfficiencyInterval {
                    efficiency: passed / total,
                    error_low: 0.0,
                    error_up: 0.0,
                });
            };
            let efficiency = if self.posterior_mode {
                beta_mode(a, b)
            } else {
                beta_mean(a, b)
            };
            let (low, up) = if self.shortest_interval {
                beta_shortest_interval(level, a, b)
            } else {
                beta_central_interval(level, a, b)
            };
            (efficiency, low, up)
        } else {
            let efficiency = if total != 0.0 { passed / total } else { 0.0 };
            if self.uses_weights {
                let variance = (pw2 * (1.0 - 2.0 * efficiency) + tw2 * efficiency * efficiency)
                    / (total * total);
                let delta = normal_quantile_c(0.5 * (1.0 - level), variance.sqrt());
                let error_low = if efficiency - delta < 0.0 {
                    efficiency
                } else {
                    delta
                };
                let error_up = if efficiency + delta > 1.0 {
                    1.0 - efficiency
                } else {
                    delta
                };
                return Ok(EfficiencyInterval {
                    efficiency,
                    error_low,
                    error_up,
                });
            }
            use EfficiencyStatistic::*;
            let (low, up) = match self.statistic {
                Normal => normal(total, passed, level),
                Wilson => wilson(total, passed, level),
                AgrestiCoull => agresti_coull(total, passed, level),
                FeldmanCousins => feldman_cousins(total, passed, level)?,
                MidP => mid_p(total, passed, level),
                ClopperPearson | BayesianJeffrey | BayesianUniform | Bayesian => {
                    clopper_pearson(total, passed, level)
                }
            };
            (efficiency, low, up)
        };
        Ok(EfficiencyInterval {
            efficiency,
            error_low: efficiency - low,
            error_up: up - efficiency,
        })
    }

    /// `interval` of every global bin, underflow and overflow included, in global-bin order.
    pub fn intervals(&self) -> Result<Vec<EfficiencyInterval>> {
        (0..self.total.contents().len())
            .map(|bin| self.interval(bin))
            .collect()
    }
}

/// `TEfficiency::ClopperPearson`: the (lower, upper) edges of the Clopper-Pearson interval of `passed` in `total` at
/// confidence `level`, from the Beta quantiles; 0 below when `passed` is 0, 1 above when `passed` equals `total`.
pub fn clopper_pearson(total: f64, passed: f64, level: f64) -> (f64, f64) {
    if !total.is_finite() || !passed.is_finite() || !level.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let alpha = (1.0 - level) / 2.0;
    let low = if passed == 0.0 {
        0.0
    } else {
        beta_quantile(alpha, passed, total - passed + 1.0)
    };
    let up = if passed == total {
        1.0
    } else {
        beta_quantile(1.0 - alpha, passed + 1.0, total - passed)
    };
    (low, up)
}

/// `TEfficiency::Normal`: `passed / total` plus or minus the normal quantile of width `sqrt(eff (1 - eff) / total)`,
/// clipped to [0, 1]; [0, 1] when `total` is 0.
pub fn normal(total: f64, passed: f64, level: f64) -> (f64, f64) {
    let alpha = (1.0 - level) / 2.0;
    if total == 0.0 {
        return (0.0, 1.0);
    }
    let average = passed / total;
    let sigma = (average * (1.0 - average) / total).sqrt();
    let delta = normal_quantile(1.0 - alpha, sigma);
    (
        if average - delta < 0.0 {
            0.0
        } else {
            average - delta
        },
        if average + delta > 1.0 {
            1.0
        } else {
            average + delta
        },
    )
}

/// `TEfficiency::Wilson`: the Wilson score interval, clipped to [0, 1]; [0, 1] when `total` is 0.
pub fn wilson(total: f64, passed: f64, level: f64) -> (f64, f64) {
    let alpha = (1.0 - level) / 2.0;
    if total == 0.0 {
        return (0.0, 1.0);
    }
    let average = passed / total;
    let kappa = normal_quantile(1.0 - alpha, 1.0);
    let mode = (passed + 0.5 * kappa * kappa) / (total + kappa * kappa);
    let delta = kappa / (total + kappa * kappa)
        * (total * average * (1.0 - average) + kappa * kappa / 4.0).sqrt();
    (
        if mode - delta < 0.0 {
            0.0
        } else {
            mode - delta
        },
        if mode + delta > 1.0 {
            1.0
        } else {
            mode + delta
        },
    )
}

/// `TEfficiency::AgrestiCoull`: the Agresti-Coull interval, clipped to [0, 1].
pub fn agresti_coull(total: f64, passed: f64, level: f64) -> (f64, f64) {
    let alpha = (1.0 - level) / 2.0;
    let kappa = normal_quantile(1.0 - alpha, 1.0);
    let mode = (passed + 0.5 * kappa * kappa) / (total + kappa * kappa);
    let delta = kappa * (mode * (1.0 - mode) / (total + kappa * kappa)).sqrt();
    (
        if mode - delta < 0.0 {
            0.0
        } else {
            mode - delta
        },
        if mode + delta > 1.0 {
            1.0
        } else {
            mode + delta
        },
    )
}

/// The most total events `feldman_cousins` computes an interval for: ROOT's Neyman construction sorts the `total + 1`
/// outcomes about 60 times, so its time grows with `total` (about a second at this bound).
pub const MOST_FELDMAN_COUSINS: f64 = 100_000.0;

/// One outcome `x` of `n` trials at efficiency `rho` (ROOT's `BinomialProbHelper`): (likelihood ratio
/// `L(rho) / L(x / n)`, binomial probability, x).
fn outcome(rho: f64, x: i32, n: i32) -> (f64, f64, i32) {
    let prob = binomial_pdf(x as u32, rho, n as u32);
    let ratio = if n == 0 {
        1.0
    } else if x == 0 {
        (1.0 - rho).powf(f64::from(n))
    } else if x == n {
        rho.powf(f64::from(n))
    } else if rho <= 0.0 || rho >= 1.0 {
        0.0
    } else {
        // Compute likelihood ratio in log-space so large `n` never overflows `(+INF) * subnormal = +INF`.
        let rho_hat = f64::from(x) / f64::from(n);
        let log_ratio = f64::from(x) * (rho / rho_hat).ln()
            + f64::from(n - x) * ((1.0 - rho) / (1.0 - rho_hat)).ln();
        log_ratio.exp()
    };
    (ratio, prob, x)
}

/// ROOT's `BinomialNeymanInterval::Find_rho_set` with the Feldman-Cousins ordering: the outcomes of `n` trials in
/// decreasing likelihood ratio, added until their probability reaches `1 - alpha`; returns the lowest and highest
/// outcome added. ROOT sorts with `std::sort`, which leaves the order of equal ratios to the implementation; this
/// sort keeps equal ratios in increasing `x`. Ratios are equal at an efficiency of exactly 0.5, the first one the
/// search tries: an edge that lies there (30 passed of 48 at 90%) can come out 2e-9 from ROOT's, on the other side
/// of 0.5.
fn acceptance(rho: f64, n: i32, alpha: f64) -> (i32, i32) {
    let mut outcomes: Vec<(f64, f64, i32)> = (0..=n).map(|x| outcome(rho, x, n)).collect();
    outcomes.sort_by(|l, r| r.0.total_cmp(&l.0));
    let target = 1.0 - alpha;
    let (mut low, mut high, mut sum) = (n, 0, 0.0);
    for &(_, prob, x) in &outcomes {
        if sum >= target {
            break;
        }
        sum += prob;
        low = low.min(x);
        high = high.max(x);
    }
    (low, high)
}

/// `TEfficiency::FeldmanCousinsInterval` (ROOT's `FeldmanCousinsBinomialInterval::Calculate`): the edges of the
/// Neyman construction ordered by likelihood ratio, each found by halving [0, 1] until it is narrower than 1e-9
/// (the edge is the last midpoint). `total` is truncated to an integer, as ROOT does. An error above
/// `MOST_FELDMAN_COUSINS` total events.
pub fn feldman_cousins(total: f64, passed: f64, level: f64) -> Result<(f64, f64)> {
    if !total.is_finite() || total < 0.0 {
        return Err(Error::Interval(format!(
            "Feldman-Cousins interval of {total} total events (must be finite and non-negative)"
        )));
    }
    if !passed.is_finite() || !level.is_finite() {
        return Err(Error::Interval(format!("Feldman-Cousins interval requires finite passed ({passed}) and confidence level ({level})")));
    }
    if total > MOST_FELDMAN_COUSINS {
        return Err(Error::Interval(format!(
            "Feldman-Cousins interval of {total} total events (at most {MOST_FELDMAN_COUSINS})"
        )));
    }
    let n = total as i32;
    let alpha = 1.0 - level;
    let tol = 1e-9;
    let (mut low, mut high, mut rho): (f64, f64, f64) = (0.0, 1.0, 0.0);
    while (high - low).abs() > tol {
        rho = (low + high) / 2.0;
        if f64::from(acceptance(rho, n, alpha).1) < passed {
            low = rho;
        } else {
            high = rho;
        }
    }
    let lower = rho;
    (low, high) = (0.0, 1.0);
    while (high - low).abs() > tol {
        rho = (low + high) / 2.0;
        if f64::from(acceptance(rho, n, alpha).0) > passed {
            high = rho;
        } else {
            low = rho;
        }
    }
    Ok((lower, rho))
}

/// One edge of `TEfficiency::MidPInterval`: halving [0, 1] to 1e-9 for the efficiency at which the mid-P tail
/// probability is `alpha / 2`; between 0 and 1 passed events, the line between the edges for 0 and 1.
fn mid_p_edge(total: f64, passed: f64, level: f64, upper: bool) -> f64 {
    if !total.is_finite() || !passed.is_finite() || !level.is_finite() {
        return f64::NAN;
    }
    let alpha_min = (1.0 - level) / 2.0;
    if passed > 0.0 && passed < 1.0 {
        let p0 = mid_p_edge(total, 0.0, level, upper);
        let p1 = mid_p_edge(total, 1.0, level, upper);
        return (p1 - p0) * passed + p0;
    }
    let (mut pmin, mut pmax, mut p): (f64, f64, f64) = (0.0, 1.0, 0.0);
    while (pmax - pmin).abs() > 1e-9 {
        p = (pmin + pmax) / 2.0;
        let mut v = 0.5 * beta_pdf(p, passed + 1.0, total - passed + 1.0) / (total + 1.0);
        if passed - 1.0 >= 0.0 {
            v += beta_cdf_c(p, passed, total - passed + 1.0);
        }
        if v.is_nan() {
            return f64::NAN;
        }
        let vmin = if upper { alpha_min } else { 1.0 - alpha_min };
        if v > vmin {
            pmin = p;
        } else {
            pmax = p;
        }
    }
    p
}

/// `TEfficiency::MidPInterval`: the mid-P Lancaster interval (equal-tailed).
pub fn mid_p(total: f64, passed: f64, level: f64) -> (f64, f64) {
    (
        mid_p_edge(total, passed, level, false),
        mid_p_edge(total, passed, level, true),
    )
}

/// `TEfficiency::BetaMean`: `a / (a + b)`, 0 unless both are positive, `NaN` on non-finite inputs.
pub fn beta_mean(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }
    if a <= 0.0 || b <= 0.0 {
        return 0.0;
    }
    a / (a + b)
}

/// `TEfficiency::BetaMode`: `(a - 1) / (a + b - 2)`; when `a` or `b` is at most 1, 0 or 1 towards the larger
/// parameter, 0.5 when they are equal; 0 unless both are positive, `NaN` on non-finite inputs.
pub fn beta_mode(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }
    if a <= 0.0 || b <= 0.0 {
        return 0.0;
    }
    if a <= 1.0 || b <= 1.0 {
        if a < b {
            return 0.0;
        }
        if a > b {
            return 1.0;
        }
        if a == b {
            return 0.5;
        }
    }
    (a - 1.0) / (a + b - 2.0)
}

/// `TEfficiency::BetaCentralInterval`: the `(1 - level) / 2` and `(1 + level) / 2` quantiles of Beta(a, b); [0, 1]
/// unless both are positive, `(NaN, NaN)` on non-finite inputs.
pub fn beta_central_interval(level: f64, a: f64, b: f64) -> (f64, f64) {
    if !level.is_finite() || !a.is_finite() || !b.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if a > 0.0 && b > 0.0 {
        (
            beta_quantile((1.0 - level) / 2.0, a, b),
            beta_quantile((1.0 + level) / 2.0, a, b),
        )
    } else {
        (0.0, 1.0)
    }
}

/// `TEfficiency::BetaShortestInterval`: the shortest interval of Beta(a, b) holding `level`: from 0 or to 1 when
/// the mode is there, the central interval when `a == b <= 1`, otherwise the lower edge in [0,
/// `beta_quantile_c(level)`] that minimises the length, found with ROOT's `BrentMinimizer1D` (2 grid points, 100
/// iterations, tolerances 1e-10). [0, 1] unless both are positive or when the minimisation fails, as in ROOT.
///
/// The length hardly changes around its minimum, so the last bits of the Beta functions decide where the minimum is
/// found: the edges agree with ROOT's to about 1e-7 (the same interval moved by that much), the length to rounding.
pub fn beta_shortest_interval(level: f64, a: f64, b: f64) -> (f64, f64) {
    if !level.is_finite() || !a.is_finite() || !b.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if a <= 0.0 || b <= 0.0 {
        return (0.0, 1.0);
    }
    if level >= 1.0 {
        return (0.0, 1.0);
    }
    let mode = beta_mode(a, b);
    if level <= 0.0 {
        return (mode, mode);
    }
    if mode == 0.0 {
        return (0.0, beta_quantile(level, a, b));
    }
    if mode == 1.0 {
        return (beta_quantile_c(level, a, b), 1.0);
    }
    if a == b && a <= 1.0 {
        return beta_central_interval(level, a, b);
    }
    let upper = beta_quantile_c(level, a, b);
    if !upper.is_finite() {
        return (0.0, 1.0);
    }
    let length = |lower: f64| beta_quantile(beta_cdf(lower, a, b) + level, a, b) - lower;
    match brent_minimum(length, 0.0, upper, 2, 100, 1e-10, 1e-10) {
        Some(lower) => (lower, lower + length(lower)),
        None => (0.0, 1.0),
    }
}

fn statistic(c: &Cursor, option: i32) -> Result<EfficiencyStatistic> {
    use EfficiencyStatistic::*;
    Ok(match option {
        0 => ClopperPearson,
        1 => Normal,
        2 => Wilson,
        3 => AgrestiCoull,
        4 => FeldmanCousins,
        5 => BayesianJeffrey,
        6 => BayesianUniform,
        7 => Bayesian,
        8 => MidP,
        other => return Err(c.error(format!("TEfficiency statistic option {other}"))),
    })
}

/// `std::vector<std::pair<double, double>>` written member-wise.
fn pairs(c: &mut Cursor) -> Result<Vec<(f64, f64)>> {
    let (version, end) = counted_version(c, "TEfficiency::fBeta_bin_params")?;
    if version & STREAMED_MEMBER_WISE == 0 {
        return Err(Error::Unsupported(format!(
            "TEfficiency::fBeta_bin_params written object-wise (version {version})"
        )));
    }
    // TBufferFile::ReadVersion / ReadVersionForMemberWise: optional 4-byte byte count
    // (`kByteCountVMask` = 0x4000 in the high 16 bits), then the pair's class version, and its
    // checksum when version <= 0.
    let pair_hdr = c.version()?;
    if let Some(inner_end) = pair_hdr.end {
        if inner_end > end {
            return Err(c.error(
                "TEfficiency::fBeta_bin_params element byte count runs past container end",
            ));
        }
    }
    if (pair_hdr.version as i16) <= 0 {
        let _checksum = c.u32()?;
    }
    let n = count(c, "fBeta_bin_params")?;
    let what = "fBeta_bin_params";
    let firsts = values(c, n, 8, what, |c| c.f64())?;
    let seconds = values(c, n, 8, what, |c| c.f64())?;
    finish(c, end, what)?;
    Ok(firsts.into_iter().zip(seconds).collect())
}

/// The histogram behind `fPassedHistogram` or `fTotalHistogram`.
fn histogram_pointer(c: &mut Cursor, what: &str) -> Result<AnyHistogram> {
    match pointer(c)? {
        Pointer::Object { class, end } => {
            let (h, layout) = read_histogram(c, &class)?;
            if layout != Layout::Root {
                return Err(Error::Unsupported(format!(
                    "TEfficiency {what}: a {class} without byte counts"
                )));
            }
            if c.pos() != end {
                return Err(c.error(format!("TEfficiency {what}: the {class} does not end where its pointer's byte count does")));
            }
            Ok(h)
        }
        Pointer::Null => Err(c.error(format!("TEfficiency without {what}"))),
        Pointer::Reference => Err(c.error(format!(
            "TEfficiency {what} is a reference to an earlier object"
        ))),
    }
}

/// The `TEfficiency` in a key's object bytes (`RootFile::read_object`); `class` is the key's class name.
pub fn parse_efficiency(class: &str, object: &[u8], origin: u64) -> Result<Efficiency> {
    let mut c = Cursor::new(object, origin);
    if class != "TEfficiency" {
        return Err(c.error(format!("{class} is not a TEfficiency")));
    }
    let (version, end) = counted_version(&mut c, "TEfficiency")?;
    if version != 2 {
        return Err(Error::Unsupported(format!(
            "TEfficiency class version {version}"
        )));
    }
    let (name, title, bits) = tnamed(&mut c)?;
    c.skip_versioned("TAttLine")?;
    c.skip_versioned("TAttFill")?;
    c.skip_versioned("TAttMarker")?;
    let beta_alpha = c.f64()?;
    let beta_beta = c.f64()?;
    let beta_bin_parameters = pairs(&mut c)?;
    let confidence_level = c.f64()?;
    c.skip_versioned("TEfficiency::fFunctions")?;
    let passed = histogram_pointer(&mut c, "fPassedHistogram")?;
    let option = c.i32()?;
    let statistic = statistic(&c, option)?;
    let total = histogram_pointer(&mut c, "fTotalHistogram")?;
    let weight = c.f64()?;
    exact(&mut c, end, "TEfficiency", version)?;
    if passed.dimension() != total.dimension() || passed.contents().len() != total.contents().len()
    {
        return Err(c.error(format!(
            "TEfficiency {name}: passed and total histograms of different binning"
        )));
    }
    let bit = |n: u32| bits & (1 << n) != 0;
    Ok(Efficiency {
        class_name: class.to_string(),
        name,
        title,
        passed,
        total,
        statistic,
        confidence_level,
        beta_alpha,
        beta_beta,
        beta_bin_parameters,
        weight,
        is_bayesian: bit(14),
        posterior_mode: bit(15),
        shortest_interval: bit(16),
        uses_bin_prior: bit(17),
        uses_weights: bit(18),
    })
}
