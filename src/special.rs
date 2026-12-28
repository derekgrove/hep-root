//! The special functions of `ROOT::Math` that `TEfficiency`'s intervals use, computed as ROOT 6.38 computes them:
//! ROOT takes them from the Cephes library (Stephen L. Moshier, <http://www.netlib.org/cephes>) in
//! `math/mathcore/src/SpecFuncCephes.cxx` and `SpecFuncCephesInv.cxx`, and this module follows that code step by step,
//! with ROOT's own changes to it (`incbet` returns 1 above `x = 1` and uses its power series only after swapping `a`
//! and `b`). Each function is named after the `ROOT::Math` function it gives the value of.
//!
//! The steps are ROOT's, the last bits are not always: ROOT's C++ may be compiled with fused multiply-adds, which
//! Rust never uses, and for large parameters the Cephes formulas subtract logarithms of gamma functions that are
//! nearly equal, which makes a difference in a last bit a larger one in the result. Against ROOT 6.38.04 for arm64,
//! on parameters up to a million: `normal_quantile` and `lgamma` agree to their last digits (relative differences
//! up to 2e-14), `beta_cdf`, `beta_cdf_c` and `beta_pdf` to 3e-10 relative, `beta_quantile` and `beta_quantile_c`
//! to 5e-13 absolute. That is the accuracy of ROOT's own values there. `tests/special.rs` compares with ROOT on a
//! grid.

// The Cephes coefficients are kept as Cephes and ROOT write them (they read as the same doubles).
#![allow(clippy::excessive_precision)]

use std::f64::consts::PI;

const MACHEP: f64 = 1.11022302462515654042363166809e-16;
const MAXLOG: f64 = 709.782712893383973096206318587;
const MINLOG: f64 = -708.396418532264078748994506896;
const MAXSTIR: f64 = 108.116855767857671821730036754;
const MAXLGM: f64 = 2.556348e305;
const BIG: f64 = 4.503599627370496e15;
const BIGINV: f64 = 2.22044604925031308085e-16;
/// log(sqrt(2 pi)).
const LS2PI: f64 = 0.91893853320467274178;

/// Cephes `polevl`: `a[0] x^n + a[1] x^(n-1) + ... + a[n]`.
fn polynomial(x: f64, a: &[f64]) -> f64 {
    a[1..].iter().fold(a[0], |p, &c| p * x + c)
}

/// Cephes `p1evl`: `x^n + a[0] x^(n-1) + ... + a[n-1]`, the leading coefficient 1 left out of `a`.
fn polynomial1(x: f64, a: &[f64]) -> f64 {
    a[1..].iter().fold(x + a[0], |p, &c| p * x + c)
}

/// `std::max` and `std::min` as C++ defines them (the first argument when neither is less).
fn cmax(a: f64, b: f64) -> f64 {
    if a < b {
        b
    } else {
        a
    }
}

fn cmin(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

const LGAM_A: [f64; 5] = [
    8.11614167470508450300E-4,
    -5.95061904284301438324E-4,
    7.93650340457716943945E-4,
    -2.77777777730099687205E-3,
    8.33333333333331927722E-2,
];
const LGAM_B: [f64; 6] = [
    -1.37825152569120859100E3,
    -3.88016315134637840924E4,
    -3.31612992738871184744E5,
    -1.16237097492762307383E6,
    -1.72173700820839662146E6,
    -8.53555664245765465627E5,
];
const LGAM_C: [f64; 6] = [
    -3.51815701436523470549E2,
    -1.70642106651881159223E4,
    -2.20528590553854454839E5,
    -1.13933444367982507207E6,
    -2.53252307177582951285E6,
    -2.01889141433532773231E6,
];

/// `ROOT::Math::lgamma` (Cephes `lgam`): the logarithm of the absolute value of the gamma function.
pub fn lgamma(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x >= f64::INFINITY {
        return f64::INFINITY;
    }
    if x < -34.0 {
        let q = -x;
        let w = lgamma(q);
        let mut p = q.floor();
        if p == q {
            return f64::INFINITY;
        }
        let mut z = q - p;
        if z > 0.5 {
            p += 1.0;
            z = p - q;
        }
        z = q * (PI * z).sin();
        if z == 0.0 {
            return f64::INFINITY;
        }
        return PI.ln() - z.ln() - w;
    }
    if x < 13.0 {
        let (mut z, mut p, mut u) = (1.0, 0.0, x);
        while u >= 3.0 {
            p -= 1.0;
            u = x + p;
            z *= u;
        }
        while u < 2.0 {
            if u == 0.0 {
                return f64::INFINITY;
            }
            z /= u;
            p += 1.0;
            u = x + p;
        }
        if z < 0.0 {
            z = -z;
        }
        if u == 2.0 {
            return z.ln();
        }
        p -= 2.0;
        let x = x + p;
        let p = x * polynomial(x, &LGAM_B) / polynomial1(x, &LGAM_C);
        return z.ln() + p;
    }
    if x > MAXLGM {
        return f64::INFINITY;
    }
    let mut q = (x - 0.5) * x.ln() - x + LS2PI;
    if x > 1.0e8 {
        return q;
    }
    let p = 1.0 / (x * x);
    if x >= 1000.0 {
        q += ((7.9365079365079365079365e-4 * p - 2.7777777777777777777778e-3) * p
            + 0.0833333333333333333333)
            / x;
    } else {
        q += polynomial(p, &LGAM_A) / x;
    }
    q
}

const GAMMA_P: [f64; 7] = [
    1.60119522476751861407E-4,
    1.19135147006586384913E-3,
    1.04213797561761569935E-2,
    4.76367800457137231464E-2,
    2.07448227648435975150E-1,
    4.94214826801497100753E-1,
    9.99999999999999996796E-1,
];
const GAMMA_Q: [f64; 8] = [
    -2.31581873324120129819E-5,
    5.39605580493303397842E-4,
    -4.45641913851797240494E-3,
    1.18139785222060435552E-2,
    3.58236398605498653373E-2,
    -2.34591795718243348568E-1,
    7.14304917030273074085E-2,
    1.00000000000000000320E0,
];
const STIR: [f64; 5] = [
    7.87311395793093628397E-4,
    -2.29549961613378126380E-4,
    -2.68132617805781232825E-3,
    3.47222221605458667310E-3,
    8.33333333333482257126E-2,
];

/// Cephes `stirf`: Stirling's formula for the gamma function.
fn stirf(x: f64) -> f64 {
    let w = 1.0 / x;
    let w = 1.0 + w * polynomial(w, &STIR);
    let mut y = x.exp();
    if x > MAXSTIR {
        let v = x.powf(0.5 * x - 0.25);
        y = v * (v / y);
    } else {
        y = x.powf(x - 0.5) / y;
    }
    (2.0 * PI).sqrt() * y * w
}

/// `ROOT::Math::tgamma`'s Cephes `gamma`: the gamma function.
pub fn gamma(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x >= f64::INFINITY {
        return x;
    }
    let q = x.abs();
    if q > 33.0 {
        if x < 0.0 {
            let mut p = q.floor();
            if p == q {
                return f64::INFINITY;
            }
            let sign = if (p as i32) & 1 == 0 { -1.0 } else { 1.0 };
            let mut z = q - p;
            if z > 0.5 {
                p += 1.0;
                z = q - p;
            }
            z = q * (PI * z).sin();
            if z == 0.0 {
                return sign * f64::INFINITY;
            }
            return sign * (PI / (z.abs() * stirf(q)));
        }
        return stirf(x);
    }
    let small = |x: f64, z: f64| {
        if x == 0.0 {
            f64::INFINITY
        } else {
            z / ((1.0 + 0.5772156649015329 * x) * x)
        }
    };
    let (mut x, mut z) = (x, 1.0);
    while x >= 3.0 {
        x -= 1.0;
        z *= x;
    }
    while x < 0.0 {
        if x > -1.0e-9 {
            return small(x, z);
        }
        z /= x;
        x += 1.0;
    }
    while x < 2.0 {
        if x < 1.0e-9 {
            return small(x, z);
        }
        z /= x;
        x += 1.0;
    }
    if x == 2.0 {
        return z;
    }
    x -= 2.0;
    z * polynomial(x, &GAMMA_P) / polynomial(x, &GAMMA_Q)
}

/// Cephes `incbcf` (`continued == false`) and `incbd` (`true`): the two continued fractions of the incomplete beta
/// integral.
fn incbeta_fraction(a: f64, b: f64, x: f64, second: bool) -> f64 {
    let (mut k1, mut k2, mut k3, mut k4, mut k5, mut k6, mut k7, mut k8) = if second {
        (a, b - 1.0, a, a + 1.0, 1.0, a + b, a + 1.0, a + 2.0)
    } else {
        (a, a + b, a, a + 1.0, 1.0, b - 1.0, a + 1.0, a + 2.0)
    };
    let z = if second { x / (1.0 - x) } else { x };
    let (mut pkm2, mut qkm2, mut pkm1, mut qkm1) = (0.0, 1.0, 1.0, 1.0);
    let (mut ans, mut r) = (1.0, 1.0);
    let thresh = 3.0 * MACHEP;
    for _ in 0..300 {
        let xk = -(z * k1 * k2) / (k3 * k4);
        let pk = pkm1 + pkm2 * xk;
        let qk = qkm1 + qkm2 * xk;
        pkm2 = pkm1;
        pkm1 = pk;
        qkm2 = qkm1;
        qkm1 = qk;
        let xk = (z * k5 * k6) / (k7 * k8);
        let pk = pkm1 + pkm2 * xk;
        let qk = qkm1 + qkm2 * xk;
        pkm2 = pkm1;
        pkm1 = pk;
        qkm2 = qkm1;
        qkm1 = qk;
        if qk != 0.0 {
            r = pk / qk;
        }
        let t = if r != 0.0 {
            let t = ((ans - r) / r).abs();
            ans = r;
            t
        } else {
            1.0
        };
        if t < thresh {
            return ans;
        }
        k1 += 1.0;
        k3 += 2.0;
        k4 += 2.0;
        k5 += 1.0;
        k7 += 2.0;
        k8 += 2.0;
        if second {
            k2 -= 1.0;
            k6 += 1.0;
        } else {
            k2 += 1.0;
            k6 -= 1.0;
        }
        if qk.abs() + pk.abs() > BIG {
            pkm2 *= BIGINV;
            pkm1 *= BIGINV;
            qkm2 *= BIGINV;
            qkm1 *= BIGINV;
        }
        if qk.abs() < BIGINV || pk.abs() < BIGINV {
            pkm2 *= BIG;
            pkm1 *= BIG;
            qkm2 *= BIG;
            qkm1 *= BIG;
        }
    }
    ans
}

/// Cephes `pseries`: the power series of the incomplete beta integral, for small `b x` and `x` not close to 1.
fn pseries(a: f64, b: f64, x: f64) -> f64 {
    let ai = 1.0 / a;
    let mut u = (1.0 - b) * x;
    let mut v = u / (a + 1.0);
    let t1 = v;
    let mut t = u;
    let mut n = 2.0;
    let mut s = 0.0;
    let z = MACHEP * ai;
    while v.abs() > z {
        u = (n - b) * x / n;
        t *= u;
        v = t / (a + n);
        if !v.is_finite() {
            break;
        }
        s += v;
        n += 1.0;
    }
    s += t1;
    s += ai;
    let u = a * x.ln();
    if a + b < MAXSTIR && u.abs() < MAXLOG {
        let t = gamma(a + b) / (gamma(a) * gamma(b));
        s * t * x.powf(a)
    } else {
        let t = lgamma(a + b) - lgamma(a) - lgamma(b) + u + s.ln();
        if t < MINLOG {
            0.0
        } else {
            t.exp()
        }
    }
}

/// Cephes `incbet(a, b, x)`: the regularised incomplete beta function `I_x(a, b)`; 0 when `a` or `b` is not
/// positive or `x <= 0`, 1 when `x >= 1`, `NaN` on `NaN` or non-finite positive shape parameters.
fn incbet(aa: f64, bb: f64, xx: f64) -> f64 {
    if aa.is_nan() || bb.is_nan() || xx.is_nan() {
        return f64::NAN;
    }
    if aa <= 0.0 || bb <= 0.0 {
        return 0.0;
    }
    if xx <= 0.0 {
        return 0.0;
    }
    if xx >= 1.0 {
        return 1.0;
    }
    if !aa.is_finite() || !bb.is_finite() {
        return f64::NAN;
    }
    let w = 1.0 - xx;
    // Reverse a and b if x is greater than the mean.
    let flag = xx > aa / (aa + bb);
    let (a, b, xc, x) = if flag {
        (bb, aa, xx, w)
    } else {
        (aa, bb, w, xx)
    };
    let t = if flag && b * x <= 1.0 && x <= 0.95 {
        pseries(a, b, x)
    } else {
        let y = x * (a + b - 2.0) - (a - 1.0);
        let w = if y < 0.0 {
            incbeta_fraction(a, b, x, false)
        } else {
            incbeta_fraction(a, b, x, true) / xc
        };
        let y = a * x.ln();
        let t = b * xc.ln();
        if a + b < MAXSTIR && y.abs() < MAXLOG && t.abs() < MAXLOG {
            let mut t = xc.powf(b);
            t *= x.powf(a);
            t /= a;
            t *= w;
            t * (gamma(a + b) / (gamma(a) * gamma(b)))
        } else {
            let mut y = y + t + lgamma(a + b) - lgamma(a) - lgamma(b);
            y += (w / a).ln();
            if y < MINLOG {
                0.0
            } else {
                y.exp()
            }
        }
    };
    if flag {
        if t <= MACHEP {
            1.0 - MACHEP
        } else {
            1.0 - t
        }
    } else {
        t
    }
}

/// `ROOT::Math::inc_beta(x, a, b)`: the regularised incomplete beta function `I_x(a, b)`.
pub fn inc_beta(x: f64, a: f64, b: f64) -> f64 {
    incbet(a, b, x)
}

/// `ROOT::Math::beta_cdf(x, a, b)`: `I_x(a, b)`.
pub fn beta_cdf(x: f64, a: f64, b: f64) -> f64 {
    incbet(a, b, x)
}

/// `ROOT::Math::beta_cdf_c(x, a, b)`: `1 - I_x(a, b)`, computed as `I_{1-x}(b, a)`.
pub fn beta_cdf_c(x: f64, a: f64, b: f64) -> f64 {
    incbet(b, a, 1.0 - x)
}

/// `ROOT::Math::beta_pdf(x, a, b)`: the density of the beta distribution, 0 outside [0, 1].
pub fn beta_pdf(x: f64, a: f64, b: f64) -> f64 {
    if x.is_nan() || a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if !(0.0..=1.0).contains(&x) {
        return 0.0;
    }
    if x == 0.0 {
        if a < 1.0 {
            return f64::INFINITY;
        } else if a > 1.0 {
            return 0.0;
        } else if a == 1.0 {
            return b;
        }
    }
    if x == 1.0 {
        if b < 1.0 {
            return f64::INFINITY;
        } else if b > 1.0 {
            return 0.0;
        } else if b == 1.0 {
            return a;
        }
    }
    (lgamma(a + b) - lgamma(a) - lgamma(b) + x.ln() * (a - 1.0) + (-x).ln_1p() * (b - 1.0)).exp()
}

/// `ROOT::Math::binomial_pdf(k, p, n)`: the probability of `k` successes in `n` trials of probability `p`.
pub fn binomial_pdf(k: u32, p: f64, n: u32) -> f64 {
    if k > n {
        return 0.0;
    }
    let coeff =
        lgamma(f64::from(n) + 1.0) - lgamma(f64::from(k) + 1.0) - lgamma(f64::from(n - k) + 1.0);
    (coeff + f64::from(k) * p.ln() + f64::from(n - k) * (-p).ln_1p()).exp()
}

const NDTRI_P0: [f64; 5] = [
    -5.99633501014107895267E1,
    9.80010754185999661536E1,
    -5.66762857469070293439E1,
    1.39312609387279679503E1,
    -1.23916583867381258016E0,
];
const NDTRI_Q0: [f64; 8] = [
    1.95448858338141759834E0,
    4.67627912898881538453E0,
    8.63602421390890590575E1,
    -2.25462687854119370527E2,
    2.00260212380060660359E2,
    -8.20372256168333339912E1,
    1.59056225126211695515E1,
    -1.18331621121330003142E0,
];
const NDTRI_P1: [f64; 9] = [
    4.05544892305962419923E0,
    3.15251094599893866154E1,
    5.71628192246421288162E1,
    4.40805073893200834700E1,
    1.46849561928858024014E1,
    2.18663306850790267539E0,
    -1.40256079171354495875E-1,
    -3.50424626827848203418E-2,
    -8.57456785154685413611E-4,
];
const NDTRI_Q1: [f64; 8] = [
    1.57799883256466749731E1,
    4.53907635128879210584E1,
    4.13172038254672030440E1,
    1.50425385692907503408E1,
    2.50464946208309415979E0,
    -1.42182922854787788574E-1,
    -3.80806407691578277194E-2,
    -9.33259480895457427372E-4,
];
const NDTRI_P2: [f64; 9] = [
    3.23774891776946035970E0,
    6.91522889068984211695E0,
    3.93881025292474443415E0,
    1.33303460815807542389E0,
    2.01485389549179081538E-1,
    1.23716634817820021358E-2,
    3.01581553508235416007E-4,
    2.65806974686737550832E-6,
    6.23974539184983293730E-9,
];
const NDTRI_Q2: [f64; 8] = [
    6.02427039364742014255E0,
    3.67983563856160859403E0,
    1.37702099489081330271E0,
    2.16236993594496635890E-1,
    1.34204006088543189037E-2,
    3.28014464682127739104E-4,
    2.89247864745380683936E-6,
    6.79019408009981274425E-9,
];

/// Cephes `ndtri`: the quantile of the standard normal distribution; infinite at 0 and 1 and beyond.
fn ndtri(y0: f64) -> f64 {
    if y0.is_nan() {
        return f64::NAN;
    }
    if y0 <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if y0 >= 1.0 {
        return f64::INFINITY;
    }
    const EXP_M2: f64 = 0.13533528323661269189;
    let mut negate = true;
    let mut y = y0;
    if y > 1.0 - EXP_M2 {
        y = 1.0 - y;
        negate = false;
    }
    if y > EXP_M2 {
        let y = y - 0.5;
        let y2 = y * y;
        let x = y + y * (y2 * polynomial(y2, &NDTRI_P0) / polynomial1(y2, &NDTRI_Q0));
        return x * 2.50662827463100050242E0;
    }
    let x = (-2.0 * y.ln()).sqrt();
    let x0 = x - x.ln() / x;
    let z = 1.0 / x;
    let x1 = if x < 8.0 {
        z * polynomial(z, &NDTRI_P1) / polynomial1(z, &NDTRI_Q1)
    } else {
        z * polynomial(z, &NDTRI_P2) / polynomial1(z, &NDTRI_Q2)
    };
    let x = x0 - x1;
    if negate {
        -x
    } else {
        x
    }
}

/// `ROOT::Math::normal_quantile(z, sigma)`: the `z` quantile of a normal distribution of mean 0 and width `sigma`.
pub fn normal_quantile(z: f64, sigma: f64) -> f64 {
    sigma * ndtri(z)
}

/// `ROOT::Math::normal_quantile_c(z, sigma)`: the `1 - z` quantile, computed as `-sigma * ndtri(z)`.
pub fn normal_quantile_c(z: f64, sigma: f64) -> f64 {
    -sigma * ndtri(z)
}

/// The steps of Cephes `incbi`, whose C code jumps between them.
#[derive(Clone, Copy)]
enum Step {
    Halve,
    Newton,
    Under,
    Done,
}

/// The most times `incbi` starts its interval halving again: Cephes has no bound (it restarts when the solution
/// is found above 0.75 in the current orientation, which then flips), so this one keeps a NaN or a pathological
/// input from running forever. Finite inputs restart at most a few times.
const MOST_HALVINGS: usize = 64;

/// Cephes `incbi(a, b, y)`: the `x` for which `I_x(a, b) = y`; 0 when `a` or `b` is not positive or `y <= 0`, 1
/// when `y >= 1`, `NaN` immediately on `NaN` or non-finite positive shape parameters.
fn incbi(aa: f64, bb: f64, yy0: f64) -> f64 {
    if aa.is_nan() || bb.is_nan() || yy0.is_nan() {
        return f64::NAN;
    }
    if aa <= 0.0 || bb <= 0.0 || yy0 <= 0.0 {
        return 0.0;
    }
    if yy0 >= 1.0 {
        return 1.0;
    }
    if !aa.is_finite() || !bb.is_finite() {
        return f64::NAN;
    }
    let (mut x0, mut yl, mut x1, mut yh) = (0.0, 0.0, 1.0, 1.0);
    let mut newton_done = false;
    let (mut a, mut b, mut y0) = (aa, bb, yy0);
    let mut reversed = false;
    let (mut x, mut y, mut dithresh);
    let mut step;
    if aa <= 1.0 || bb <= 1.0 {
        dithresh = 1.0e-6;
        x = a / (a + b);
        y = incbet(a, b, x);
        step = Step::Halve;
    } else {
        dithresh = 1.0e-4;
        // An approximation to the inverse.
        let mut yp = -ndtri(yy0);
        if yy0 > 0.5 {
            reversed = true;
            a = bb;
            b = aa;
            y0 = 1.0 - yy0;
            yp = -yp;
        }
        let lgm = (yp * yp - 3.0) / 6.0;
        x = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
        let d = yp * (x + lgm).sqrt() / x
            - (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)) * (lgm + 5.0 / 6.0 - 2.0 / (3.0 * x));
        let d = 2.0 * d;
        if d < MINLOG {
            y = 0.0;
            step = Step::Under;
        } else {
            x = a / (a + b * d.exp());
            y = incbet(a, b, x);
            let yp = (y - y0) / y0;
            step = if yp.abs() < 0.2 {
                Step::Newton
            } else {
                Step::Halve
            };
        }
    }
    let mut halvings = 0;
    loop {
        match step {
            Step::Halve => {
                halvings += 1;
                if halvings > MOST_HALVINGS {
                    step = Step::Done;
                    continue;
                }
                let mut dir = 0i32;
                let mut di = 0.5;
                let mut next = None;
                for i in 0..100 {
                    if i != 0 {
                        x = x0 + di * (x1 - x0);
                        if x == 1.0 {
                            x = 1.0 - MACHEP;
                        }
                        if x == 0.0 {
                            di = 0.5;
                            x = x0 + di * (x1 - x0);
                            if x == 0.0 {
                                next = Some(Step::Under);
                                break;
                            }
                        }
                        y = incbet(a, b, x);
                        if ((x1 - x0) / (x1 + x0)).abs() < dithresh
                            || ((y - y0) / y0).abs() < dithresh
                        {
                            next = Some(Step::Newton);
                            break;
                        }
                    }
                    if y < y0 {
                        x0 = x;
                        yl = y;
                        if dir < 0 {
                            dir = 0;
                            di = 0.5;
                        } else if dir > 3 {
                            di = 1.0 - (1.0 - di) * (1.0 - di);
                        } else if dir > 1 {
                            di = 0.5 * di + 0.5;
                        } else {
                            di = (y0 - y) / (yh - yl);
                        }
                        dir += 1;
                        if x0 > 0.75 {
                            if reversed {
                                (reversed, a, b, y0) = (false, aa, bb, yy0);
                            } else {
                                (reversed, a, b, y0) = (true, bb, aa, 1.0 - yy0);
                            }
                            x = 1.0 - x;
                            y = incbet(a, b, x);
                            (x0, yl, x1, yh) = (0.0, 0.0, 1.0, 1.0);
                            next = Some(Step::Halve);
                            break;
                        }
                    } else {
                        x1 = x;
                        if reversed && x1 < MACHEP {
                            x = 0.0;
                            next = Some(Step::Done);
                            break;
                        }
                        yh = y;
                        if dir > 0 {
                            dir = 0;
                            di = 0.5;
                        } else if dir < -3 {
                            di *= di;
                        } else if dir < -1 {
                            di *= 0.5;
                        } else {
                            di = (y - y0) / (yh - yl);
                        }
                        dir -= 1;
                    }
                }
                step = match next {
                    Some(next) => next,
                    None if x0 >= 1.0 => {
                        x = 1.0 - MACHEP;
                        Step::Done
                    }
                    None if x <= 0.0 => Step::Under,
                    None => Step::Newton,
                };
            }
            Step::Under => {
                x = 0.0;
                step = Step::Done;
            }
            Step::Newton => {
                if newton_done {
                    step = Step::Done;
                    continue;
                }
                newton_done = true;
                let lgm = lgamma(a + b) - lgamma(a) - lgamma(b);
                let mut next = None;
                for i in 0..8 {
                    if i != 0 {
                        y = incbet(a, b, x);
                    }
                    if y < yl {
                        x = x0;
                        y = yl;
                    } else if y > yh {
                        x = x1;
                        y = yh;
                    } else if y < y0 {
                        x0 = x;
                        yl = y;
                    } else {
                        x1 = x;
                        yh = y;
                    }
                    if x == 1.0 || x == 0.0 {
                        break;
                    }
                    // The derivative of the function at this point.
                    let d = (a - 1.0) * x.ln() + (b - 1.0) * (1.0 - x).ln() + lgm;
                    if d < MINLOG {
                        next = Some(Step::Done);
                        break;
                    }
                    if d > MAXLOG {
                        break;
                    }
                    let d = (y - y0) / d.exp();
                    let mut xt = x - d;
                    if xt <= x0 {
                        y = (x - x0) / (x1 - x0);
                        xt = x0 + 0.5 * y * (x - x0);
                        if xt <= 0.0 {
                            break;
                        }
                    }
                    if xt >= x1 {
                        y = (x1 - x) / (x1 - x0);
                        xt = x1 - 0.5 * y * (x1 - x);
                        if xt >= 1.0 {
                            break;
                        }
                    }
                    x = xt;
                    if (d / x).abs() < 128.0 * MACHEP {
                        next = Some(Step::Done);
                        break;
                    }
                }
                // Did not converge: halve again, to a finer threshold.
                step = next.unwrap_or_else(|| {
                    dithresh = 256.0 * MACHEP;
                    Step::Halve
                });
            }
            Step::Done => {
                if reversed {
                    x = if x <= MACHEP { 1.0 - MACHEP } else { 1.0 - x };
                }
                return x;
            }
        }
    }
}

/// `ROOT::Math::beta_quantile(z, a, b)`: the `x` for which `I_x(a, b) = z` (Cephes `incbi`).
pub fn beta_quantile(z: f64, a: f64, b: f64) -> f64 {
    incbi(a, b, z)
}

/// `ROOT::Math::beta_quantile_c(z, a, b)`: the `x` for which `1 - I_x(a, b) = z`, computed as
/// `1 - incbi(b, a, z)` below `z = 0.5` and `incbi(a, b, 1 - z)` from it on.
pub fn beta_quantile_c(z: f64, a: f64, b: f64) -> f64 {
    if z < 0.5 {
        1.0 - incbi(b, a, z)
    } else {
        incbi(a, b, 1.0 - z)
    }
}

/// `ROOT::Math::BrentMinimizer1D` with `SetNpx(npx)` and `Minimize(max_iterations, absolute, relative)` on
/// `[low, high]`, as `TEfficiency::BetaShortestInterval` uses it: up to 10 rounds of a grid search of `npx` points
/// (`BrentMethods::MinimStep`) and Brent's method (`BrentMethods::MinimBrent`) on the bracket it leaves. Returns the
/// position of the minimum, or `None` when no round converged.
pub(crate) fn brent_minimum(
    f: impl Fn(f64) -> f64,
    low: f64,
    high: f64,
    npx: i32,
    max_iterations: usize,
    absolute: f64,
    relative: f64,
) -> Option<f64> {
    if !low.is_finite() || !high.is_finite() || !absolute.is_finite() || !relative.is_finite() {
        return None;
    }
    let (mut xmin, mut xmax) = if low >= high {
        (high, low)
    } else {
        (low, high)
    };
    let mut rounds = 0;
    loop {
        if rounds > 10 {
            return None;
        }
        // MinimStep, type 0, linear steps.
        let middle = if npx < 2 {
            0.5 * (xmax - xmin)
        } else {
            let dx = (xmax - xmin) / f64::from(npx - 1);
            let (mut xxmin, mut yymin) = (xmin, f(xmin));
            if yymin.is_nan() {
                return None;
            }
            for i in 1..npx {
                let x = xmin + f64::from(i) * dx;
                let y = f(x);
                if y.is_nan() {
                    return None;
                }
                if y < yymin {
                    xxmin = x;
                    yymin = y;
                }
            }
            xmin = cmax(xmin, xxmin - dx);
            xmax = cmin(xmax, xxmin + dx);
            cmin(xxmin, xmax)
        };
        let (x, converged) = brent(
            &f,
            &mut xmin,
            &mut xmax,
            middle,
            absolute,
            relative,
            max_iterations,
        )?;
        rounds += 1;
        if converged {
            return Some(x);
        }
    }
}

/// `BrentMethods::MinimBrent`, type 0: Brent's minimisation from `middle` in `[xmin, xmax]`, converged when
/// `|x - m| <= 2 tol - (b - a) / 2` with `tol = relative |x| + absolute`. Returns `Some((x, converged))`, or
/// `None` immediately if the objective yields `NaN` or non-finite values; when not converged the bracket is left
/// in `xmin`, `xmax`.
fn brent(
    f: &impl Fn(f64) -> f64,
    xmin: &mut f64,
    xmax: &mut f64,
    middle: f64,
    absolute: f64,
    relative: f64,
    max_iterations: usize,
) -> Option<(f64, bool)> {
    const C: f64 = 3.81966011250105097e-01;
    let (mut v, mut w, mut x) = (middle, middle, middle);
    let mut e: f64 = 0.0;
    let mut d: f64 = 0.0;
    let (mut a, mut b) = (*xmin, *xmax);
    let fx0 = f(x);
    if !fx0.is_finite() {
        return None;
    }
    let (mut fv, mut fw, mut fx) = (fx0, fx0, fx0);
    let sign = |tol: f64, s: f64| if s >= 0.0 { tol.abs() } else { -tol.abs() };
    for _ in 0..max_iterations {
        let m = 0.5 * (a + b);
        let tol = relative * x.abs() + absolute;
        let t2 = 2.0 * tol;
        if (x - m).abs() <= t2 - 0.5 * (b - a) {
            return Some((x, true));
        }
        if e.abs() > tol {
            // Fit a parabola.
            let mut r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            } else {
                q = -q;
            }
            r = e;
            e = d;
            if p.abs() >= (0.5 * q * r).abs() || p <= q * (a - x) || p >= q * (b - x) {
                e = if x >= m { a - x } else { b - x };
                d = C * e;
            } else {
                d = p / q;
                let u = x + d;
                if u - a < t2 || b - u < t2 {
                    d = sign(tol, m - x);
                }
            }
        } else {
            e = if x >= m { a - x } else { b - x };
            d = C * e;
        }
        let u = if d.abs() >= tol {
            x + d
        } else {
            x + sign(tol, d)
        };
        let fu = f(u);
        if !fu.is_finite() {
            return None;
        }
        if fu <= fx {
            if u < x {
                b = x;
            } else {
                a = x;
            }
            (v, fv, w, fw, x, fx) = (w, fw, x, fx, u, fu);
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                (v, fv, w, fw) = (w, fw, u, fu);
            } else if fu <= fv || v == x || v == w {
                (v, fv) = (u, fu);
            }
        }
    }
    *xmin = a;
    *xmax = b;
    Some((x, false))
}
