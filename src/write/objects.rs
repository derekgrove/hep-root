//! Additional ROOT object writers: `TEfficiency` (version 2), `TParameter<T>` (version 2), `TObjString`
//! (version 1), and `TNamed` (version 1), streamed as ROOT 6.38 writes them.

use super::buf::{string_len, Buf, Classes, MUST_CLEANUP};
use super::histogram::Histogram;
use super::record::{Label, StoredObject};
use super::{check_key, check_name, check_size, invalid, require, WriteError, MAX_OBJECT_SIZE};
use crate::cursor::STREAMED_MEMBER_WISE;
use crate::efficiency::EfficiencyStatistic;
use crate::histogram::AnyHistogram;

/// ROOT's default 1-sigma confidence level (`TMath::Erf(1 / sqrt(2))`), set by `TEfficiency::TEfficiency`.
const DEFAULT_CONFIDENCE_LEVEL: f64 = 0.6826894921370859;
/// ROOT's class checksum for `pair<double,double>`, written in the member-wise header of `fBeta_bin_params`.
const PAIR_DOUBLE_CHECKSUM: u32 = 0x00d7_bed2;
/// `TParameter::kIsConst` (`BIT(21)`), set by `TParameter<T>(name, val)`.
const PARAMETER_IS_CONST: u32 = 1 << 21;
/// The title `TObjString::GetTitle()` returns and ROOT writes in a `TObjString` key.
const OBJ_STRING_TITLE: &str = "Collectable string class";

/// A `TEfficiency` to write: passed and total histograms (1D, 2D or 3D, with matching binning), statistical
/// interval option, confidence level, Beta priors and flags.
///
/// Made with [`Efficiency::new`] or [`Efficiency::from`] a [`crate::Efficiency`], then adjusted field by field.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Efficiency {
    /// The key and object name: not empty, without `/`.
    pub name: String,
    pub title: String,
    /// `fPassedHistogram`: 1D, 2D or 3D histogram of passed events.
    pub passed: Histogram,
    /// `fTotalHistogram`: 1D, 2D or 3D histogram of total events (same dimension and axes as `passed`).
    pub total: Histogram,
    /// `fStatisticOption`.
    pub statistic: EfficiencyStatistic,
    /// `fConfLevel`, in `(0, 1)`.
    pub confidence_level: f64,
    /// `fBeta_alpha`, `fBeta_beta`: global Beta prior parameters.
    pub beta_alpha: f64,
    pub beta_beta: f64,
    /// `fBeta_bin_params`: optional per-global-bin `(alpha, beta)` priors.
    pub beta_bin_parameters: Vec<(f64, f64)>,
    /// `fWeight`: global weight when combining efficiencies.
    pub weight: f64,
    /// The `kUseWeights` bit (`TNamed::fBits` bit 18).
    pub uses_weights: bool,
    /// The `kIsBayesian` bit (`TNamed::fBits` bit 14).
    pub is_bayesian: bool,
    /// The `kPosteriorMode` bit (`TNamed::fBits` bit 15).
    pub posterior_mode: bool,
    /// The `kShortestInterval` bit (`TNamed::fBits` bit 16).
    pub shortest_interval: bool,
    /// The `kUseBinPrior` bit (`TNamed::fBits` bit 17).
    pub uses_bin_prior: bool,
}

impl Efficiency {
    /// A `TEfficiency` with ROOT's defaults (Clopper-Pearson, 1-sigma confidence level, uniform global Beta(1, 1)
    /// prior, weight 1.0, all option flags false).
    pub fn new(
        name: impl Into<String>,
        title: impl Into<String>,
        passed: Histogram,
        total: Histogram,
    ) -> Self {
        Efficiency {
            name: name.into(),
            title: title.into(),
            passed,
            total,
            statistic: EfficiencyStatistic::ClopperPearson,
            confidence_level: DEFAULT_CONFIDENCE_LEVEL,
            beta_alpha: 1.0,
            beta_beta: 1.0,
            beta_bin_parameters: Vec::new(),
            weight: 1.0,
            uses_weights: false,
            is_bayesian: false,
            posterior_mode: false,
            shortest_interval: false,
            uses_bin_prior: false,
        }
    }
}

impl StoredObject for Efficiency {
    fn what(&self) -> &'static str {
        "efficiency"
    }

    fn label(&self) -> Label<'_> {
        Label {
            class: "TEfficiency",
            name: &self.name,
            title: &self.title,
        }
    }

    fn check(&self) -> Result<(), WriteError> {
        let what = format!("efficiency {:?}", self.name);
        check_name(&self.name, "efficiency")?;
        check_key("TEfficiency", &self.name, &self.title)?;
        self.passed.check()?;
        self.total.check()?;
        let same_binning = self.passed.class.dimension() == self.total.class.dimension()
            && self.passed.axes == self.total.axes;
        require(same_binning, || {
            format!("{what}: passed and total histograms have different binning")
        })?;
        let (level, weight) = (self.confidence_level, self.weight);
        require(level > 0.0 && level < 1.0, || {
            format!("{what}: confidence level {level} must lie in (0, 1)")
        })?;
        let (alpha, beta) = (self.beta_alpha, self.beta_beta);
        require(alpha.is_finite() && beta.is_finite(), || {
            format!("{what}: Beta prior parameters ({alpha}, {beta}) must be finite")
        })?;
        require(weight.is_finite(), || {
            format!("{what}: weight {weight} must be finite")
        })?;
        let priors = self.beta_bin_parameters.len();
        require(priors <= i32::MAX as usize, || {
            format!("{what}: {priors} per-bin prior entries do not fit")
        })?;
        let hist_bytes = |h: &Histogram| {
            h.contents.len() as u64 * h.class.width() as u64 + h.sumw2.len() as u64 * 8
        };
        let histograms = hist_bytes(&self.passed) + hist_bytes(&self.total);
        check_size(&what, histograms + priors as u64 * 16 + 2048)
    }

    fn record(&self, key_len: usize) -> Vec<u8> {
        let mut classes = Classes::new(key_len);
        let mut b = Buf::default();
        let bits = MUST_CLEANUP
            | (self.is_bayesian as u32) << 14
            | (self.posterior_mode as u32) << 15
            | (self.shortest_interval as u32) << 16
            | (self.uses_bin_prior as u32) << 17
            | (self.uses_weights as u32) << 18;
        let stat_code = match self.statistic {
            EfficiencyStatistic::ClopperPearson => 0,
            EfficiencyStatistic::Normal => 1,
            EfficiencyStatistic::Wilson => 2,
            EfficiencyStatistic::AgrestiCoull => 3,
            EfficiencyStatistic::FeldmanCousins => 4,
            EfficiencyStatistic::BayesianJeffrey => 5,
            EfficiencyStatistic::BayesianUniform => 6,
            EfficiencyStatistic::Bayesian => 7,
            EfficiencyStatistic::MidP => 8,
        };
        let (p_entries, p_stats) = self.passed.statistics();
        let (t_entries, t_stats) = self.total.statistics();
        b.versioned(2, |b| {
            b.tnamed(&self.name, &self.title, bits);
            b.attributes([1, 1, 1], [19, 1001]);
            b.f64(self.beta_alpha).f64(self.beta_beta);
            // fBeta_bin_params: std::vector<std::pair<double, double>>, member-wise (version 10 | STREAMED_MEMBER_WISE)
            b.versioned(10 | STREAMED_MEMBER_WISE, |b| {
                b.i16(0)
                    .u32(PAIR_DOUBLE_CHECKSUM)
                    .i32(self.beta_bin_parameters.len() as i32);
                for &(a, _) in &self.beta_bin_parameters {
                    b.f64(a);
                }
                for &(_, beta) in &self.beta_bin_parameters {
                    b.f64(beta);
                }
            });
            b.f64(self.confidence_level);
            b.empty_list(0); // fFunctions
                             // fPassedHistogram
            classes.object(b, self.passed.class.name(), |b, classes| {
                self.passed.write(b, classes, p_entries, &p_stats);
            });
            b.i32(stat_code);
            // fTotalHistogram
            classes.object(b, self.total.class.name(), |b, classes| {
                self.total.write(b, classes, t_entries, &t_stats);
            });
            b.f64(self.weight);
        });
        b.0
    }

    fn classes(&self) -> Vec<(&'static str, i32)> {
        let mut classes = self.passed.classes();
        classes.extend(self.total.classes());
        classes.push(("TEfficiency", 2));
        classes
    }

    fn needs_extended_streamer_info(&self) -> bool {
        true
    }
}

pub(crate) fn histogram_from_any(h: &AnyHistogram) -> Histogram {
    match h {
        AnyHistogram::One(h) => Histogram::from(h),
        AnyHistogram::Two(h) => Histogram::from(h),
        AnyHistogram::Three(h) => Histogram::from(h),
    }
}

impl From<&crate::Efficiency> for Efficiency {
    /// Convert a read [`crate::Efficiency`] into a writable [`Efficiency`], preserving 1D/2D/3D passed and total
    /// histograms, statistic option, confidence level, global and per-bin Beta priors, weight, and all option flags.
    fn from(e: &crate::Efficiency) -> Self {
        Efficiency {
            name: e.name.clone(),
            title: e.title.clone(),
            passed: histogram_from_any(&e.passed),
            total: histogram_from_any(&e.total),
            statistic: e.statistic,
            confidence_level: e.confidence_level,
            beta_alpha: e.beta_alpha,
            beta_beta: e.beta_beta,
            beta_bin_parameters: e.beta_bin_parameters.clone(),
            weight: e.weight,
            uses_weights: e.uses_weights,
            is_bayesian: e.is_bayesian,
            posterior_mode: e.posterior_mode,
            shortest_interval: e.shortest_interval,
            uses_bin_prior: e.uses_bin_prior,
        }
    }
}

/// The typed payload of a `TParameter<T>` object.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ParameterValue {
    /// `TParameter<bool>`.
    Bool(bool),
    /// `TParameter<int>`.
    I32(i32),
    /// `TParameter<Long64_t>`.
    I64(i64),
    /// `TParameter<float>`.
    F32(f32),
    /// `TParameter<double>`.
    F64(f64),
}

impl ParameterValue {
    /// ROOT class name for this parameter type.
    pub fn class_name(self) -> &'static str {
        match self {
            ParameterValue::Bool(_) => "TParameter<bool>",
            ParameterValue::I32(_) => "TParameter<int>",
            ParameterValue::I64(_) => "TParameter<Long64_t>",
            ParameterValue::F32(_) => "TParameter<float>",
            ParameterValue::F64(_) => "TParameter<double>",
        }
    }
}

/// A named scalar metadata parameter (`TParameter<T>`, version 2).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Parameter {
    /// The key name and `TParameter::fName`: not empty, without `/`.
    pub name: String,
    /// The typed value (`TParameter::fVal`).
    pub value: ParameterValue,
    /// `TObject::fBits` (defaults to `TParameter::kIsConst = 1 << 21`).
    pub bits: u32,
}

impl Parameter {
    pub fn new(name: impl Into<String>, value: ParameterValue) -> Self {
        Parameter {
            name: name.into(),
            value,
            bits: PARAMETER_IS_CONST,
        }
    }

    /// Set `TObject::fBits` (for example to preserve merge-mode flags such as `kMultiply`, `kMax`, `kMin`,
    /// `kFirst`, `kLast`, or `kIsConst`).
    pub fn with_bits(mut self, bits: u32) -> Self {
        self.bits = bits;
        self
    }

    pub fn bool(name: impl Into<String>, value: bool) -> Self {
        Self::new(name, ParameterValue::Bool(value))
    }

    pub fn i32(name: impl Into<String>, value: i32) -> Self {
        Self::new(name, ParameterValue::I32(value))
    }

    pub fn i64(name: impl Into<String>, value: i64) -> Self {
        Self::new(name, ParameterValue::I64(value))
    }

    pub fn f32(name: impl Into<String>, value: f32) -> Self {
        Self::new(name, ParameterValue::F32(value))
    }

    pub fn f64(name: impl Into<String>, value: f64) -> Self {
        Self::new(name, ParameterValue::F64(value))
    }

    /// The ROOT class name written in the key (`TParameter<bool>`, `TParameter<int>`, `TParameter<Long64_t>`,
    /// `TParameter<float>`, or `TParameter<double>`).
    pub fn class_name(&self) -> &'static str {
        self.value.class_name()
    }
}

impl StoredObject for Parameter {
    fn what(&self) -> &'static str {
        "parameter"
    }

    fn label(&self) -> Label<'_> {
        Label {
            class: self.class_name(),
            name: &self.name,
            title: "",
        }
    }

    fn check(&self) -> Result<(), WriteError> {
        check_name(&self.name, "parameter")?;
        check_key(self.class_name(), &self.name, "")
    }

    fn record(&self, _key_len: usize) -> Vec<u8> {
        let mut b = Buf::default();
        b.versioned(2, |b| {
            b.tobject(self.bits).string(&self.name);
            match self.value {
                ParameterValue::Bool(v) => b.u8(v as u8),
                ParameterValue::I32(v) => b.i32(v),
                ParameterValue::I64(v) => b.i64(v),
                ParameterValue::F32(v) => b.f32(v),
                ParameterValue::F64(v) => b.f64(v),
            };
        });
        b.0
    }

    fn classes(&self) -> Vec<(&'static str, i32)> {
        vec![(self.class_name(), 2), ("TObject", 1)]
    }

    fn needs_extended_streamer_info(&self) -> bool {
        true
    }
}

/// A `TObjString` (version 1): `TObject` with `fUniqueID` and a `TString` payload.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ObjString {
    /// `TObjString::fString`.
    pub value: String,
    /// `TObject::fUniqueID`.
    pub unique_id: u32,
}

impl ObjString {
    pub fn new(value: impl Into<String>) -> Self {
        ObjString {
            value: value.into(),
            unique_id: 0,
        }
    }

    pub fn with_unique_id(value: impl Into<String>, unique_id: u32) -> Self {
        ObjString {
            value: value.into(),
            unique_id,
        }
    }
}

/// An object stored under a key named `name`, which need not be its own name.
pub(crate) struct Keyed<'a, T> {
    pub name: &'a str,
    pub object: &'a T,
}

impl<T> Keyed<'_, T>
where
    Self: StoredObject,
{
    fn check_exact_size(&self, size: usize) -> Result<(), WriteError> {
        require(size <= MAX_OBJECT_SIZE, || {
            let (what, name) = (self.what(), self.name);
            format!("{what} {name:?}: its record takes {size} bytes; an object holds at most {MAX_OBJECT_SIZE}")
        })
    }
}

impl StoredObject for Keyed<'_, ObjString> {
    fn what(&self) -> &'static str {
        "ObjString"
    }

    fn label(&self) -> Label<'_> {
        Label {
            class: "TObjString",
            name: self.name,
            title: OBJ_STRING_TITLE,
        }
    }

    fn check(&self) -> Result<(), WriteError> {
        let name = self.name;
        check_name(name, "ObjString")?;
        check_key("TObjString", name, OBJ_STRING_TITLE)?;
        self.check_exact_size(16 + string_len(&self.object.value))
    }

    /// The `TObjString` record (version 1).
    fn record(&self, _key_len: usize) -> Vec<u8> {
        let mut b = Buf::default();
        b.versioned(1, |b| {
            b.u16(1).u32(self.object.unique_id).u32(0);
            b.string(&self.object.value);
        });
        b.0
    }

    fn classes(&self) -> Vec<(&'static str, i32)> {
        vec![("TObjString", 1), ("TObject", 1)]
    }

    fn needs_extended_streamer_info(&self) -> bool {
        true
    }
}

impl From<&crate::analysis::ObjString> for ObjString {
    fn from(s: &crate::analysis::ObjString) -> Self {
        ObjString {
            value: s.value.clone(),
            unique_id: s.unique_id,
        }
    }
}

/// A `TNamed` (version 1): `TObject` followed by `fName` and `fTitle`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Named {
    /// Key name and `TNamed::fName`: not empty, without `/`.
    pub name: String,
    /// `TNamed::fTitle`.
    pub title: String,
}

impl Named {
    pub fn new(name: impl Into<String>, title: impl Into<String>) -> Self {
        Named {
            name: name.into(),
            title: title.into(),
        }
    }

    /// The object under a key of its own name.
    pub(crate) fn keyed(&self) -> Keyed<'_, Named> {
        Keyed {
            name: &self.name,
            object: self,
        }
    }
}

impl StoredObject for Keyed<'_, Named> {
    fn what(&self) -> &'static str {
        "Named"
    }

    fn label(&self) -> Label<'_> {
        Label {
            class: "TNamed",
            name: self.name,
            title: &self.object.title,
        }
    }

    fn check(&self) -> Result<(), WriteError> {
        let (key_name, Named { name, title }) = (self.name, self.object);
        check_name(key_name, "Named")?;
        check_key("TNamed", key_name, title)?;
        self.check_exact_size(16 + string_len(name) + string_len(title))
    }

    /// The `TNamed` record (version 1).
    fn record(&self, _key_len: usize) -> Vec<u8> {
        let mut b = Buf::default();
        b.tnamed(&self.object.name, &self.object.title, 0);
        b.0
    }

    fn classes(&self) -> Vec<(&'static str, i32)> {
        vec![("TNamed", 1), ("TObject", 1)]
    }
}

impl From<&crate::analysis::Named> for Named {
    fn from(n: &crate::analysis::Named) -> Self {
        Named {
            name: n.name.clone(),
            title: n.title.clone(),
        }
    }
}

impl TryFrom<&crate::analysis::Parameter> for Parameter {
    type Error = WriteError;

    /// Convert a read [`crate::analysis::Parameter`] into a writable `TParameter<T>`.
    ///
    /// Preserves `bool`, `int`, `Long64_t`, `float`, and `double` class instantiations; narrow signed integers
    /// widen to `i32`/`i64`, and unsigned integers fitting in `i64` convert to `I64` (values above `i64::MAX`
    /// return [`WriteError::Invalid`]).
    fn try_from(p: &crate::analysis::Parameter) -> Result<Self, Self::Error> {
        let norm = crate::members::normalise(&p.class_name);
        let value = match p.value {
            crate::analysis::ParameterValue::Bool(v) => ParameterValue::Bool(v),
            crate::analysis::ParameterValue::Float(v) => match norm.as_str() {
                "TParameter<float>" | "TParameter<Float_t>" => ParameterValue::F32(v as f32),
                _ => ParameterValue::F64(v),
            },
            crate::analysis::ParameterValue::Int(v) => match (norm.as_str(), i32::try_from(v)) {
                ("TParameter<int>" | "TParameter<Int_t>", Ok(v)) => ParameterValue::I32(v),
                _ => ParameterValue::I64(v),
            },
            crate::analysis::ParameterValue::UInt(v) => {
                ParameterValue::I64(i64::try_from(v).map_err(|_| {
                    let name = &p.name;
                    invalid(format!(
                        "parameter {name:?}: unsigned value {v} exceeds i64::MAX (TParameter<Long64_t>)"
                    ))
                })?)
            }
        };
        Ok(Parameter {
            name: p.name.clone(),
            value,
            bits: p.bits,
        })
    }
}
