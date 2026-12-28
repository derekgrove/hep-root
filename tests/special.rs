//! `hep_root::special` against `ROOT::Math` (ROOT 6.38.04) on the grid of `tests/vectors/special_functions.txt`
//! (`make_efficiency_vectors.py`): the incomplete beta function and its complement, the beta density and quantiles,
//! the normal quantiles, the log-gamma and gamma functions and the binomial probability.

use hep_root::special::*;

/// The largest relative difference from ROOT allowed (absolute below 1e-300); the comparison prints the largest it
/// found.
const TOLERANCE: f64 = 1e-11;

#[test]
fn special_functions_equal_root_math() {
    let mut largest = (0.0f64, String::new());
    let mut different = 0;
    let mut counts = std::collections::BTreeMap::new();
    for line in include_str!("vectors/special_functions.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let w: Vec<&str> = line.split(' ').collect();
        let n: Vec<f64> = w[1..].iter().map(|v| v.parse().unwrap()).collect();
        let (ours, root) = match w[0] {
            "beta_quantile" => (beta_quantile(n[0], n[1], n[2]), n[3]),
            "beta_quantile_c" => (beta_quantile_c(n[0], n[1], n[2]), n[3]),
            "inc_beta" => (inc_beta(n[0], n[1], n[2]), n[3]),
            "beta_cdf_c" => (beta_cdf_c(n[0], n[1], n[2]), n[3]),
            "beta_pdf" => (beta_pdf(n[0], n[1], n[2]), n[3]),
            "normal_quantile" => (normal_quantile(n[0], n[1]), n[2]),
            "normal_quantile_c" => (normal_quantile_c(n[0], n[1]), n[2]),
            "lgamma" => (lgamma(n[0]), n[1]),
            "tgamma" => (gamma(n[0]), n[1]),
            "binomial_pdf" => (binomial_pdf(n[0] as u32, n[1], n[2] as u32), n[3]),
            other => panic!("{other}"),
        };
        *counts.entry(w[0]).or_insert(0) += 1;
        if ours == root || (ours.is_nan() && root.is_nan()) {
            continue;
        }
        different += 1;
        let d = (ours - root).abs() / root.abs().max(1e-300);
        let d = if d.is_nan() { f64::INFINITY } else { d };
        if d > largest.0 {
            largest = (d, format!("{line}: ours {ours}"));
        }
    }
    println!(
        "{counts:?}: {different} not identical, largest relative difference {:e} at {}",
        largest.0, largest.1
    );
    assert_eq!(counts.len(), 10);
    assert!(largest.0 <= TOLERANCE, "{}", largest.1);
}

#[test]
fn hand_checked_values() {
    assert_eq!(normal_quantile(0.5, 1.0), 0.0);
    assert!((normal_quantile(0.975, 1.0) - 1.959963984540054).abs() < 1e-15);
    assert_eq!(normal_quantile_c(0.975, 2.0), -normal_quantile(0.975, 2.0));
    // I_x(1, 1) = x; Beta(2, 1) has cdf x^2 and quantile sqrt(z).
    assert_eq!(inc_beta(0.3, 1.0, 1.0), 0.3);
    assert!((inc_beta(0.3, 2.0, 1.0) - 0.09).abs() < 1e-16);
    assert!((beta_quantile(0.25, 2.0, 1.0) - 0.5).abs() < 1e-15);
    assert_eq!(
        (
            inc_beta(0.0, 2.0, 3.0),
            inc_beta(1.0, 2.0, 3.0),
            inc_beta(0.5, 0.0, 3.0)
        ),
        (0.0, 1.0, 0.0)
    );
    assert_eq!(
        (
            beta_quantile(0.0, 2.0, 3.0),
            beta_quantile(1.0, 2.0, 3.0),
            beta_quantile(0.5, -1.0, 3.0)
        ),
        (0.0, 1.0, 0.0)
    );
    assert_eq!(beta_pdf(0.5, 1.0, 1.0), 1.0);
    assert_eq!(gamma(5.0), 24.0);
    assert!((lgamma(10.0) - 362880f64.ln()).abs() < 1e-14);
    assert!((binomial_pdf(2, 0.5, 4) - 0.375).abs() < 1e-15);
    assert_eq!(binomial_pdf(5, 0.5, 4), 0.0);
    // NaN in, NaN out, in O(1) time.
    assert!(beta_quantile(0.3, f64::NAN, 2.0).is_nan());
    assert!(beta_quantile(f64::NAN, 2.0, 2.0).is_nan());
}

#[test]
fn nan_and_inf_inputs_return_immediately_without_spinning() {
    let start = std::time::Instant::now();
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(inc_beta(0.5, bad, 2.0).is_nan());
        assert!(inc_beta(0.5, 2.0, bad).is_nan());
        assert!(beta_cdf(0.5, bad, 2.0).is_nan());
        assert!(beta_cdf_c(0.5, bad, 2.0).is_nan());
        assert!(beta_quantile(0.5, bad, 2.0).is_nan());
        assert!(beta_quantile(0.5, 2.0, bad).is_nan());
        assert!(beta_quantile_c(0.5, bad, 2.0).is_nan());
        assert!(beta_quantile_c(0.5, 2.0, bad).is_nan());
    }
    assert!(inc_beta(f64::NAN, 2.0, 2.0).is_nan());
    assert!(beta_cdf_c(f64::NAN, 2.0, 2.0).is_nan());
    assert!(beta_quantile(f64::NAN, 2.0, 2.0).is_nan());
    assert!(beta_quantile_c(f64::NAN, 2.0, 2.0).is_nan());
    assert!(beta_pdf(f64::NAN, 2.0, 2.0).is_nan());
    assert!(beta_pdf(0.5, f64::NAN, 2.0).is_nan());
    assert!(beta_pdf(0.5, 2.0, f64::NAN).is_nan());
    assert!(lgamma(f64::NAN).is_nan());
    assert!(gamma(f64::NAN).is_nan());
    assert!(normal_quantile(f64::NAN, 1.0).is_nan());
    assert!(normal_quantile_c(f64::NAN, 1.0).is_nan());
    // Boundary infinities preserve ROOT semantics
    assert_eq!(inc_beta(f64::NEG_INFINITY, 2.0, 2.0), 0.0);
    assert_eq!(inc_beta(f64::INFINITY, 2.0, 2.0), 1.0);
    assert_eq!(inc_beta(0.5, f64::NEG_INFINITY, 2.0), 0.0);
    assert_eq!(beta_quantile(f64::NEG_INFINITY, 2.0, 2.0), 0.0);
    assert_eq!(beta_quantile(f64::INFINITY, 2.0, 2.0), 1.0);
    assert_eq!(beta_quantile(0.5, f64::NEG_INFINITY, 2.0), 0.0);
    let elapsed = start.elapsed();
    assert!(
        elapsed < std::time::Duration::from_millis(10),
        "NaN/Inf special functions took {elapsed:?}"
    );
}
