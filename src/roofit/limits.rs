//! The observed and expected limits of a hypothesis-test scan, computed as `RooStats::HypoTestInverterResult` does in
//! ROOT 6.38, for asymptotic and toy calculators.

use super::{HypoTestInverterPoint, HypoTestResult, SamplingDistribution};
use crate::special::normal_quantile_c;

/// Upper bound on the limits made from toys for the expected bands.
const MAX_LIMIT_DIST_SAMPLES: usize = 100_000;

/// The points of a scan by increasing parameter value, and how its limits are read off them.
pub(super) struct Scan<'a> {
    points: Vec<&'a HypoTestInverterPoint>,
    use_cls: bool,
    is_two_sided: bool,
    use_spline: bool,
    /// The p-value at the limit. ROOT crosses at `1 - CL` for one-sided and two-sided scans (two-sided p-values are
    /// already two-sided).
    target: f64,
    /// The range of the parameter; without one the scan's own is used.
    poi_bounds: Option<(f64, f64)>,
}

impl<'a> Scan<'a> {
    pub(super) fn new(
        points: &'a [HypoTestInverterPoint],
        confidence_level: f64,
        use_cls: bool,
        is_two_sided: bool,
        use_spline: bool,
        poi_bounds: Option<(f64, f64)>,
    ) -> Scan<'a> {
        let mut points: Vec<_> = points.iter().collect();
        points.sort_by(|a, b| a.x.total_cmp(&b.x));
        Scan {
            points,
            use_cls,
            is_two_sided,
            use_spline,
            target: 1.0 - confidence_level,
            poi_bounds,
        }
    }

    pub(super) fn observed_upper_limit(&self) -> f64 {
        self.observed_limit(false)
    }

    pub(super) fn observed_lower_limit(&self) -> f64 {
        if self.is_two_sided {
            self.observed_limit(true)
        } else {
            self.poi_bounds.map_or(0.0, |(min, _)| min)
        }
    }

    fn observed_limit(&self, lower: bool) -> f64 {
        let p_value = |r: &HypoTestResult| if self.use_cls { r.cl_s() } else { r.cls_b() };
        let points = self.points.iter().map(|p| (p.x, p_value(&p.result)));
        self.crossing(points, lower)
    }

    /// `GetExpectedUpperLimit` at -2, -1, 0, 1 and 2 sigma.
    pub(super) fn expected_upper_limits(&self) -> [f64; 5] {
        let is_asymptotic = self.points.iter().all(|p| {
            let (_, background) = distributions(&p.result);
            background.is_none_or(|d| d.values.is_empty())
        });
        // The expected p-values of each point that has any.
        let mut expected = Vec::with_capacity(self.points.len());
        for point in &self.points {
            let mut p_values = self.expected_p_values(point);
            if !is_asymptotic {
                p_values.retain(|p| p.is_finite() && *p >= 0.0);
                p_values.sort_by(f64::total_cmp);
            }
            if !p_values.is_empty() {
                expected.push((point.x, p_values));
            }
        }
        if expected.is_empty() {
            return [f64::NAN; 5];
        }

        // The limit for each quantile of the p-values.
        let total: usize = expected.iter().map(|(_, p_values)| p_values.len()).sum();
        let n = (total / expected.len()).clamp(10, MAX_LIMIT_DIST_SAMPLES);
        let same_length = expected.iter().all(|(_, p_values)| p_values.len() == n);
        let p_value = |p_values: &[f64], i: usize| {
            if same_length {
                return p_values[i];
            }
            // As ROOT's `GetLimitDistribution`: `TMath::Quantiles` of type 1 at p = (i + 1) / n.
            let at = p_values.len() as f64 * ((i + 1) as f64 / n as f64).min(1.0);
            let eps = 4.0 * f64::EPSILON;
            let floor = (at + eps).floor();
            let place = if at - floor < eps {
                (floor as usize).saturating_sub(1)
            } else {
                floor as usize
            };
            p_values[place.min(p_values.len() - 1)]
        };
        let limits = (0..n).map(|i| {
            let points = expected
                .iter()
                .map(|(x, p_values)| (*x, p_value(p_values, i)));
            self.crossing(points, false)
        });
        let mut limits: Vec<f64> = limits.collect();

        let sigmas = [-2.0, -1.0, 0.0, 1.0, 2.0];
        if !is_asymptotic {
            limits.retain(|limit| limit.is_finite());
            limits.sort_by(f64::total_cmp);
            return sigmas.map(|sigma| quantile(&limits, normal_cdf(sigma)));
        }
        // The limits are those from -5 to 5 sigma (`fgAsymptoticMaxSigma`).
        sigmas.map(|sigma: f64| match n {
            11 => limits[(sigma + 5.0) as usize],
            _ => limits[(((sigma + 5.0) / 10.0 * n as f64).floor() as usize).min(n - 1)],
        })
    }

    /// The p-values of a point expected under the background hypothesis: those stored with it, else from its toys,
    /// else the asymptotic ones from -5 to 5 sigma (`AsymptoticCalculator`).
    fn expected_p_values(&self, point: &HypoTestInverterPoint) -> Vec<f64> {
        if let Some(stored) = &point.expected_pvalues {
            return stored.values.clone();
        }
        let result = &point.result;
        let (Some(signal), Some(background)) = distributions(result) else {
            let (p_signal, p_background) = (result.cls_b(), result.cl_b());
            let sigmas = (-5..=5).map(f64::from);
            return sigmas
                .map(|sigma| self.asymptotic_p_value(p_signal, p_background, sigma))
                .collect();
        };
        let right = result.pvalue_is_right_tail;
        let large = signal.values.len().max(background.values.len()) > 64;
        let signal_tail = Tail::new(signal, right, large);
        let background_tail = Tail::new(background, right, large);
        let mut p_values = Vec::with_capacity(background.values.len());
        for &toy in &background.values {
            let p_signal = signal_tail.share(toy);
            let p_background = background_tail.share(toy);
            if !self.use_cls {
                p_values.push(p_signal);
            } else if p_background > 0.0 {
                p_values.push(p_signal / p_background);
            }
        }
        p_values
    }

    /// `RooStats::AsymptoticCalculator::GetExpectedPValues(p_null, p_alt, sigma, usecls, oneSided)`.
    ///
    /// For one-sided scans, computes `Phi_c(Phi_c^{-1}(p_null) - Phi_c^{-1}(p_alt) - sigma)` (divided by `Phi(sigma)`
    /// for CLs). For two-sided scans, matches ROOT 6.38's non-central chi-square distribution, with the same value
    /// for CLs: solves `Phi_c(sq - b) + Phi_c(sq + b) = p_alt` for `b >= 0` (where `sq = Phi_c^{-1}(p_null / 2)`),
    /// then `Phi_c(x - b) + Phi_c(x + b) = Phi(sigma)` for `x >= 0`, and returns `2 * Phi_c(x)` (or `-1.0` when no
    /// root exists, e.g. `p_alt < p_null`).
    fn asymptotic_p_value(&self, p_null: f64, p_alt: f64, sigma: f64) -> f64 {
        let is_probability = |p| (0.0..=1.0).contains(&p);
        if !is_probability(p_null) || !is_probability(p_alt) {
            return -1.0;
        }
        if !self.is_two_sided {
            let d = normal_quantile_c(p_null, 1.0) - normal_quantile_c(p_alt, 1.0);
            if d.is_nan() {
                return -1.0;
            }
            let p_value = normal_cdf_c(d - sigma);
            return if self.use_cls {
                p_value / normal_cdf(sigma)
            } else {
                p_value
            };
        }
        if p_null == 0.0 || p_alt < p_null {
            return -1.0;
        }
        let sq = normal_quantile_c(0.5 * p_null, 1.0);
        if !sq.is_finite() {
            return -1.0;
        }
        // Falls with `x` and rises with `b`.
        let tails = |x: f64, b: f64| normal_cdf_c(x - b) + normal_cdf_c(x + b);
        let b = if p_alt == p_null {
            Some(0.0)
        } else if p_alt >= 1.0 {
            None
        } else {
            root(|b| tails(sq, b) - p_alt, 20.0)
        };
        let expected = normal_cdf(sigma);
        let x = b.and_then(|b| {
            root(
                |x| expected - tails(x, b),
                (b + sigma.abs() + 10.0).max(20.0),
            )
        });
        x.map_or(-1.0, |x| (2.0 * normal_cdf_c(x)).clamp(0.0, 1.0))
    }

    /// Where the p-values `points` gives by increasing parameter value cross the target, matching
    /// `HypoTestInverterResult::GetGraphX` and `FindInterpolatedLimit` in ROOT 6.38: for the `lower` limit where they
    /// rise to it, for the upper one where they fall to it.
    fn crossing(&self, points: impl Iterator<Item = (f64, f64)>, lower: bool) -> f64 {
        let target = self.target;
        if !target.is_finite() {
            return f64::NAN;
        }
        // Without invalid points (negative p-values such as CLs == -1 when CLb == 0, or non-finite values).
        let (xs, ys): (Vec<f64>, Vec<f64>) = points
            .filter(|(x, y)| x.is_finite() && y.is_finite() && *y >= 0.0)
            .unzip();
        let n = xs.len();
        if n < 2 {
            return xs.first().copied().unwrap_or(f64::NAN);
        }
        let (min, max) = self.poi_bounds.unwrap_or((xs[0], xs[n - 1]));
        let without_crossing = if lower { min } else { max };
        // Lower-limit crossings lie to the left of the largest p-value, upper-limit crossings to its right.
        let peak = (1..n).fold(0, |peak, i| if ys[i] > ys[peak] { i } else { peak });
        if ys.iter().all(|&y| y > target) {
            return without_crossing;
        }
        if ys[peak] < target {
            // All p-values are below the target: the same bound for both limits, as ROOT has it, so that the
            // interval is never inverted.
            return if peak < n / 2 { min } else { max };
        }
        let segment = if lower {
            (0..peak)
                .rev()
                .find(|&i| ys[i] <= target && ys[i + 1] >= target)
        } else {
            (peak..n - 1)
                .rev()
                .find(|&i| ys[i] >= target && ys[i + 1] <= target)
        };
        let Some(i) = segment else {
            return without_crossing;
        };
        let (x0, x1) = (xs[i], xs[i + 1]);
        let (y0, y1) = (ys[i], ys[i + 1]);
        if y0 == target {
            return x0;
        }
        if y1 == target {
            return x1;
        }
        let on_spline = || Spline::new(&xs, &ys)?.crossing(target, x0, x1);
        let on_line = || x0 + (x1 - x0) * (target - y0) / (y1 - y0);
        if self.use_spline && n > 2 {
            on_spline().unwrap_or_else(on_line)
        } else {
            on_line()
        }
    }
}

/// The signal and background distributions of a result.
fn distributions(
    result: &HypoTestResult,
) -> (Option<&SamplingDistribution>, Option<&SamplingDistribution>) {
    let null = result.null_distribution.as_ref();
    let alt = result.alt_distribution.as_ref();
    if result.background_is_alt {
        (null, alt)
    } else {
        (alt, null)
    }
}

/// The share of a sampling distribution's weight at a value or beyond it (`SamplingDistribution::Integral`, closed at
/// the value).
struct Tail {
    /// Each value and its weight, or, `cumulated`, by the values from the far end of the tail, with the weight of all
    /// up to it.
    samples: Vec<(f64, f64)>,
    cumulated: bool,
    total: f64,
    right: bool,
}

impl Tail {
    /// `cumulate` makes a lookup take `O(log n)` steps. It adds the weights in another order, so that the last bits
    /// of a share can differ from those of a plain sum.
    fn new(distribution: &SamplingDistribution, right: bool, cumulate: bool) -> Tail {
        let SamplingDistribution {
            values, weights, ..
        } = distribution;
        let is_weighted = weights.len() == values.len();
        let weight = |i| if is_weighted { weights[i] } else { 1.0 };
        let samples = values.iter().enumerate().map(|(i, &v)| (v, weight(i)));
        let mut samples: Vec<(f64, f64)> = samples.collect();
        let total = samples.iter().fold(0.0, |sum, (_, weight)| sum + weight);
        if cumulate {
            samples.retain(|(value, _)| !value.is_nan());
            samples.sort_by(|a, b| a.0.total_cmp(&b.0));
            if right {
                samples.reverse();
            }
            let mut sum = 0.0;
            for (_, weight) in &mut samples {
                sum += *weight;
                *weight = sum;
            }
        }
        Tail {
            samples,
            cumulated: cumulate,
            total,
            right,
        }
    }

    fn share(&self, x: f64) -> f64 {
        let is_in = |&(value, _): &(f64, f64)| if self.right { value >= x } else { value <= x };
        if self.total == 0.0 || (self.cumulated && x.is_nan()) {
            return 0.0;
        }
        let sum = if self.cumulated {
            let n = self.samples.partition_point(is_in);
            n.checked_sub(1).map_or(0.0, |last| self.samples[last].1)
        } else {
            let samples = self.samples.iter().filter(|sample| is_in(sample));
            samples.fold(0.0, |sum, (_, weight)| sum + weight)
        };
        sum / self.total
    }
}

/// `ROOT::TMath::Quantiles` (Hyndman & Fan type 7) of sorted values, for a probability between 0 and 1.
fn quantile(sorted: &[f64], probability: f64) -> f64 {
    let Some(&last) = sorted.last() else {
        return f64::NAN;
    };
    let at = (sorted.len() - 1) as f64 * probability;
    let i = at.floor() as usize;
    let fraction = at - i as f64;
    match sorted.get(i + 1) {
        Some(next) => (1.0 - fraction) * sorted[i] + fraction * next,
        None => last,
    }
}

/// The root of `f`, which rises, in `[0, high]`, with `high` doubled up to 200 and beyond where `f` is still negative
/// there; `None` when it stays so.
fn root(f: impl Fn(f64) -> f64, mut high: f64) -> Option<f64> {
    while f(high) < 0.0 && high < 200.0 {
        high *= 2.0;
    }
    if f(high) < 0.0 {
        return None;
    }
    let mut low = 0.0;
    for _ in 0..80 {
        let middle = 0.5 * (low + high);
        if f(middle) <= 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    Some(0.5 * (low + high))
}

/// `ROOT::Math::normal_cdf(x, 1.0)`.
fn normal_cdf(x: f64) -> f64 {
    normal_cdf_c(-x)
}

/// `ROOT::Math::normal_cdf_c(x, 1.0)`.
fn normal_cdf_c(x: f64) -> f64 {
    0.5 * erfc(x * std::f64::consts::FRAC_1_SQRT_2)
}

/// Complementary error function using W. J. Cody's rational Chebyshev approximations (matching IEEE 754 `erfc` to
/// ~1-2 ULPs across all `f64`).
#[allow(clippy::excessive_precision)]
fn erfc(x: f64) -> f64 {
    const A: [f64; 5] = [
        3.16112374387056560e00,
        1.13864154151050156e02,
        3.77485237685302021e02,
        3.20937758913846947e03,
        1.85777706184603153e-1,
    ];
    const B: [f64; 4] = [
        2.36012909523441209e01,
        2.44024637934444173e02,
        1.28261652607737228e03,
        2.84423683343917062e03,
    ];
    const C: [f64; 9] = [
        5.64188496988670089e-1,
        8.88314979438837594e00,
        6.61191906371416295e01,
        2.98635138197400131e02,
        8.81952221241769090e02,
        1.71204761263407058e03,
        2.05107837782607147e03,
        1.23033935479799725e03,
        2.15311535474403846e-8,
    ];
    const D: [f64; 8] = [
        1.57449261107098347e01,
        1.17693950891312499e02,
        5.37181101862009858e02,
        1.62138957456669019e03,
        3.29079923573345963e03,
        4.36261909014324716e03,
        3.43936767414372164e03,
        1.23033935480374942e03,
    ];
    const P: [f64; 6] = [
        3.05326634961232344e-1,
        3.60344899949804439e-1,
        1.25781726111229246e-1,
        1.60837851487422766e-2,
        6.58749161529837803e-4,
        1.63153871373020978e-2,
    ];
    const Q: [f64; 5] = [
        2.56852019228982242e00,
        1.87295284992346047e00,
        5.27905102951428412e-1,
        6.05183413124413191e-2,
        2.33520497626869185e-3,
    ];
    // Cody's numerator, whose leading coefficient is its last, and denominator, whose leading coefficient is 1.
    fn polynomials(y: f64, numerator: &[f64], denominator: &[f64]) -> (f64, f64) {
        let last = denominator.len() - 1;
        let (mut above, mut below) = (numerator[last + 1] * y, y);
        for i in 0..last {
            above = (above + numerator[i]) * y;
            below = (below + denominator[i]) * y;
        }
        (above + numerator[last], below + denominator[last])
    }

    let size = x.abs();
    if size < 0.46875 {
        let (above, below) = polynomials(x * x, &A, &B);
        return 1.0 - x * above / below;
    }
    let tail = if size >= 26.543 {
        0.0
    } else {
        let scaled = if size <= 4.0 {
            let (above, below) = polynomials(size, &C, &D);
            above / below
        } else {
            let y = 1.0 / (size * size);
            let (above, below) = polynomials(y, &P, &Q);
            (0.5 * std::f64::consts::FRAC_2_SQRT_PI - y * above / below) / size
        };
        // `exp(-size * size)` in two factors, the first of an exact square.
        let rounded = (size * 16.0).floor() / 16.0;
        let rest = (size - rounded) * (size + rounded);
        (-rounded * rounded).exp() * (-rest).exp() * scaled
    };
    if x < 0.0 {
        2.0 - tail
    } else {
        tail
    }
}

/// Not-a-knot cubic spline matching ROOT's default `TSpline3` (used for `kSpline`): in each interval
/// `y + b * dx + c * dx^2 + d * dx^3`.
struct Spline<'a> {
    xs: &'a [f64],
    ys: &'a [f64],
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
}

impl<'a> Spline<'a> {
    /// The spline through three points or more, `None` when it has no finite coefficients.
    fn new(xs: &'a [f64], ys: &'a [f64]) -> Option<Spline<'a>> {
        let n = xs.len();
        let h: Vec<f64> = xs.windows(2).map(|x| x[1] - x[0]).collect();
        if h.iter().any(|&h| !h.is_finite() || h <= 0.0) {
            return None;
        }
        let slopes: Vec<f64> = (0..n - 1).map(|i| (ys[i + 1] - ys[i]) / h[i]).collect();
        // `c` of the inner points, by the equations of continuous first and second derivatives there.
        let mut inner: Vec<f64> = slopes.windows(2).map(|s| 3.0 * (s[1] - s[0])).collect();
        let mut c = vec![0.0; n];
        if n == 3 {
            c.fill(inner[0] / (3.0 * (h[0] + h[1])));
        } else {
            // The not-a-knot conditions (`d` is the same in the first two intervals, and in the last two) take the
            // outer two unknowns out of the tridiagonal system.
            let m = n - 2;
            let mut below = h[..m].to_vec();
            let mut diagonal: Vec<f64> = (0..m).map(|k| 2.0 * (h[k] + h[k + 1])).collect();
            let mut above = h[1..].to_vec();
            diagonal[0] += h[0] * (h[0] + h[1]) / h[1];
            above[0] -= h[0] * h[0] / h[1];
            diagonal[m - 1] += h[m] * (h[m - 1] + h[m]) / h[m - 1];
            below[m - 1] -= h[m] * h[m] / h[m - 1];
            for k in 1..m {
                let factor = below[k] / diagonal[k - 1];
                diagonal[k] -= factor * above[k - 1];
                inner[k] -= factor * inner[k - 1];
            }
            if diagonal.iter().any(|&d| d == 0.0 || !d.is_finite()) {
                return None;
            }
            inner[m - 1] /= diagonal[m - 1];
            for k in (0..m - 1).rev() {
                inner[k] = (inner[k] - above[k] * inner[k + 1]) / diagonal[k];
            }
            c[1..n - 1].copy_from_slice(&inner);
            c[0] = ((h[0] + h[1]) * c[1] - h[0] * c[2]) / h[1];
            c[n - 1] = ((h[m - 1] + h[m]) * c[m] - h[m] * c[m - 1]) / h[m - 1];
        }
        let intervals = 0..n - 1;
        let b = intervals
            .clone()
            .map(|i| slopes[i] - h[i] * (c[i + 1] + 2.0 * c[i]) / 3.0);
        let d = intervals.map(|i| (c[i + 1] - c[i]) / (3.0 * h[i]));
        let (b, d): (Vec<f64>, Vec<f64>) = (b.collect(), d.collect());
        let is_finite = b.iter().chain(&c).chain(&d).all(|v| v.is_finite());
        is_finite.then_some(Spline { xs, ys, b, c, d })
    }

    fn value(&self, x: f64) -> f64 {
        let i = self.xs.partition_point(|&knot| knot <= x);
        let i = i.saturating_sub(1).min(self.xs.len() - 2);
        let dx = x - self.xs[i];
        self.ys[i] + self.b[i] * dx + self.c[i] * dx * dx + self.d[i] * dx * dx * dx
    }

    /// Where the spline has the value `target` between `x0` and `x1`; `None` when it does not cross it there or is
    /// not finite.
    fn crossing(&self, target: f64, mut x0: f64, mut x1: f64) -> Option<f64> {
        let distance = |x| Some(self.value(x) - target).filter(|d| d.is_finite());
        let starts_above = distance(x0)? > 0.0;
        if starts_above == (distance(x1)? > 0.0) {
            return None;
        }
        for _ in 0..80 {
            let middle = 0.5 * (x0 + x1);
            let d = distance(middle)?;
            if d == 0.0 || (x1 - x0).abs() <= 1e-12 * (1.0 + middle.abs()) {
                return Some(middle);
            }
            if starts_above == (d > 0.0) {
                x0 = middle;
            } else {
                x1 = middle;
            }
        }
        Some(0.5 * (x0 + x1))
    }
}
