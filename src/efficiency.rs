//! `TEfficiency`: the histograms of passed and total events (one, two or three dimensions) and the settings ROOT
//! derives the efficiency and its interval from. No interval is computed here.
//!
//! A `TEfficiency` (version 2) is written as its `TNamed` (whose `fBits` hold the `kIsBayesian`, `kPosteriorMode`,
//! `kShortestInterval`, `kUseBinPrior` and `kUseWeights` bits), line, fill and marker attributes, then
//! `fBeta_alpha`, `fBeta_beta`, `fBeta_bin_params` (a `std::vector<std::pair<double, double>>`, written member-wise:
//! a byte count, a version with the member-wise bit, the pair's class version and checksum, the count, then every
//! `first`, then every `second`), `fConfLevel`, `fFunctions` (a `TList`, skipped by its byte count),
//! `fPassedHistogram` (an object pointer to a histogram), `fStatisticOption`, `fTotalHistogram` (another) and
//! `fWeight`. Other versions are refused with `Error::Unsupported`.

use crate::cursor::Cursor;
use crate::error::{Error, Result};
use crate::histogram::{read_histogram, AnyHistogram, Layout};
use crate::streamed::{count, counted_version, exact, finish, pointer, tnamed, values, Pointer};
use crate::cursor::STREAMED_MEMBER_WISE;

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

impl Efficiency {
    /// The dimension of the histograms (1, 2 or 3).
    pub fn dimension(&self) -> usize {
        self.total.dimension()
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
        return Err(Error::Unsupported(format!("TEfficiency::fBeta_bin_params written object-wise (version {version})")));
    }
    // TBufferFile::ReadVersionForMemberWise: the pair's class version, and its checksum when that is 0.
    let pair_version = c.i16()?;
    if pair_version <= 0 {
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
                return Err(Error::Unsupported(format!("TEfficiency {what}: a {class} without byte counts")));
            }
            if c.pos() != end {
                return Err(c.error(format!("TEfficiency {what}: the {class} does not end where its pointer's byte count does")));
            }
            Ok(h)
        }
        Pointer::Null => Err(c.error(format!("TEfficiency without {what}"))),
        Pointer::Reference => Err(c.error(format!("TEfficiency {what} is a reference to an earlier object"))),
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
        return Err(Error::Unsupported(format!("TEfficiency class version {version}")));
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
    if passed.dimension() != total.dimension() || passed.contents().len() != total.contents().len() {
        return Err(c.error(format!("TEfficiency {name}: passed and total histograms of different binning")));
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
