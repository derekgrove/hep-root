//! `Efficiency::interval` against what ROOT 6.38.04's `TEfficiency::GetEfficiency`, `GetEfficiencyErrorLow` and
//! `GetEfficiencyErrorUp` return (`tests/vectors/make_efficiency_vectors.py`): on a grid of totals, passed counts,
//! confidence levels, statistic options, priors and bits, unweighted and weighted (`efficiency_intervals.txt`), and on
//! the one-, two- and three-dimensional efficiencies of `objects.root` (`efficiency_objects.txt`).

use hep_root::efficiency::{
    beta_central_interval, beta_mean, beta_mode, beta_shortest_interval, clopper_pearson,
    feldman_cousins, mid_p, normal, parse_efficiency, wilson, MOST_FELDMAN_COUSINS,
};
use hep_root::{AnyHistogram, Efficiency, EfficiencyStatistic, Error, LocalFile, RootFile};

/// The largest difference from ROOT allowed, absolute (the numbers are in [0, 1]); the comparisons print the largest
/// they found. Every special function agrees with ROOT's to about 1e-12 relative (ROOT's build fuses multiplications
/// and additions, which changes last bits), and so does every interval but the shortest Bayesian one.
const TOLERANCE: f64 = 1e-13;

/// The shortest Bayesian interval is the minimum of its length over its lower edge, which is flat there: a change of
/// the length in its last bits moves the minimum found by about 1e-8. Its edges are allowed `SHORTEST_EDGES`, and its
/// length (what is minimised) `TOLERANCE`.
const SHORTEST_EDGES: f64 = 2e-8;

fn open() -> RootFile<LocalFile> {
    RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/objects.root"
        ))
        .unwrap(),
    )
    .unwrap()
}

fn statistic(option: &str) -> EfficiencyStatistic {
    use EfficiencyStatistic::*;
    [
        ClopperPearson,
        Normal,
        Wilson,
        AgrestiCoull,
        FeldmanCousins,
        BayesianJeffrey,
        BayesianUniform,
        Bayesian,
        MidP,
    ][option.parse::<usize>().unwrap()]
}

/// `e` with one bin: the cells of both histograms replaced by `[value]` (and `[sumw2]`).
fn one_bin(e: &mut Efficiency, total: (f64, f64), passed: (f64, f64)) {
    for (h, (value, sumw2)) in [(&mut e.total, total), (&mut e.passed, passed)] {
        let AnyHistogram::One(h) = h else {
            panic!("not one-dimensional")
        };
        h.contents = vec![value];
        h.sumw2 = vec![sumw2];
    }
}

/// Differences of `ours` from `root`: NaN equals NaN, infinities equal themselves.
#[derive(Default)]
struct Differences {
    largest: f64,
    largest_relative: f64,
    worst: String,
    compared: usize,
    different: usize,
}

impl Differences {
    fn add(&mut self, ours: f64, root: f64, what: &str) {
        self.compared += 1;
        if ours == root || (ours.is_nan() && root.is_nan()) {
            return;
        }
        self.different += 1;
        let d = (ours - root).abs();
        let d = if d.is_nan() { f64::INFINITY } else { d };
        if d > self.largest {
            self.largest = d;
            self.worst = format!("{what}: {ours} against ROOT's {root}");
        }
        if root != 0.0 {
            self.largest_relative = self.largest_relative.max(d / root.abs());
        }
    }

    fn check(&self, what: &str, tolerance: f64) {
        println!(
            "{what}: {} values, {} not identical, largest difference {:e} (relative {:e}) at {}",
            self.compared, self.different, self.largest, self.largest_relative, self.worst
        );
        assert!(self.largest <= tolerance, "{what}: {}", self.worst);
    }
}

#[test]
fn intervals_on_a_grid_equal_root() {
    let template = open().efficiency_at("eff/e1").unwrap();
    let (mut differences, mut shortest, mut lengths) = (
        Differences::default(),
        Differences::default(),
        Differences::default(),
    );
    let mut lines = 0;
    for line in include_str!("vectors/efficiency_intervals.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let w: Vec<&str> = line.split(' ').collect();
        let n: Vec<f64> = w[5..].iter().map(|v| v.parse().unwrap()).collect();
        let mut e = template.clone();
        e.statistic = statistic(w[0]);
        e.confidence_level = w[1].parse().unwrap();
        let prior = (w[2].parse().unwrap(), w[3].parse().unwrap());
        let bits = w[4];
        (
            e.is_bayesian,
            e.posterior_mode,
            e.shortest_interval,
            e.uses_weights,
            e.uses_bin_prior,
        ) = (
            bits.contains('B'),
            bits.contains('M'),
            bits.contains('S'),
            bits.contains('W'),
            bits.contains('P'),
        );
        if e.uses_bin_prior {
            // The bin's own prior; the global one must not be used.
            (e.beta_alpha, e.beta_beta, e.beta_bin_parameters) = (99.0, 99.0, vec![prior]);
        } else {
            (e.beta_alpha, e.beta_beta, e.beta_bin_parameters) = (prior.0, prior.1, vec![]);
        }
        one_bin(&mut e, (n[0], n[2]), (n[1], n[3]));
        let interval = e
            .interval(0)
            .unwrap_or_else(|error| panic!("{line}: {error}"));
        differences.add(interval.efficiency, n[4], line);
        let edges = if e.is_bayesian && e.shortest_interval {
            &mut shortest
        } else {
            &mut differences
        };
        edges.add(interval.error_low, n[5], line);
        edges.add(interval.error_up, n[6], line);
        if e.is_bayesian && e.shortest_interval {
            lengths.add(interval.error_low + interval.error_up, n[5] + n[6], line);
        }
        lines += 1;
    }
    assert_eq!(lines, 979);
    differences.check("efficiency_intervals.txt", TOLERANCE);
    shortest.check(
        "efficiency_intervals.txt, shortest intervals' edges",
        SHORTEST_EDGES,
    );
    lengths.check(
        "efficiency_intervals.txt, shortest intervals' lengths",
        TOLERANCE,
    );
}

#[test]
fn intervals_of_the_stored_efficiencies_equal_root() {
    let file = open();
    let mut differences = Differences::default();
    let mut paths = std::collections::BTreeSet::new();
    for line in include_str!("vectors/efficiency_objects.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let w: Vec<&str> = line.split(' ').collect();
        let e = file.efficiency_at(w[0]).unwrap();
        let interval = e.interval(w[1].parse().unwrap()).unwrap();
        let root: Vec<f64> = w[2..].iter().map(|v| v.parse().unwrap()).collect();
        differences.add(interval.efficiency, root[0], line);
        differences.add(interval.error_low, root[1], line);
        differences.add(interval.error_up, root[2], line);
        paths.insert(w[0]);
    }
    // 1D Wilson, 1D weighted with per-bin priors, 2D Jeffrey (mode, shortest), 2D weighted, 3D and a deep one.
    assert_eq!(paths.len(), 6);
    differences.check("efficiency_objects.txt", SHORTEST_EDGES);
    let e = file.efficiency_at("eff/e3").unwrap();
    assert_eq!(e.intervals().unwrap().len(), 4 * 4 * 4);
}

#[test]
fn hand_checked_values() {
    // A uniform prior, 3 of 10: posterior Beta(4, 8), mean 1/3, mode 3/10.
    let mut e = open().efficiency_at("eff/e1").unwrap();
    one_bin(&mut e, (10.0, 0.0), (3.0, 0.0));
    (e.statistic, e.is_bayesian, e.beta_alpha, e.beta_beta) =
        (EfficiencyStatistic::BayesianUniform, true, 1.0, 1.0);
    assert_eq!(e.interval(0).unwrap().efficiency, 4.0 / 12.0);
    e.posterior_mode = true;
    assert_eq!(e.interval(0).unwrap().efficiency, 0.3);
    assert_eq!(beta_mode(4.0, 8.0), 0.3);
    // Clopper-Pearson at the edges: [0, 1 - 0.05^(1/n)] for none passed, at 90% (each tail 5%).
    let (low, up) = clopper_pearson(10.0, 0.0, 0.9);
    assert_eq!(low, 0.0);
    assert!((up - (1.0 - 0.05f64.powf(0.1))).abs() < 1e-15, "{up}");
    assert_eq!(clopper_pearson(10.0, 10.0, 0.9).1, 1.0);
    // Normal and Wilson are [0, 1] without events.
    assert_eq!(normal(0.0, 0.0, 0.683), (0.0, 1.0));
    assert_eq!(wilson(0.0, 0.0, 0.683), (0.0, 1.0));
    // The shortest interval of Beta(1, 1) (mode 0.5, a == b <= 1) is the central one: [0.25, 0.75] at 50%.
    assert_eq!(beta_shortest_interval(0.5, 1.0, 1.0), (0.25, 0.75));
    // Weighted, Bayesian, no squared weights: passed / total and no error.
    let mut w = e.clone();
    (w.uses_weights, w.posterior_mode) = (true, false);
    one_bin(&mut w, (4.0, 0.0), (1.0, 0.0));
    assert_eq!(
        (
            w.interval(0).unwrap().efficiency,
            w.interval(0).unwrap().error_low
        ),
        (0.25, 0.0)
    );
}

#[test]
fn bins_outside_and_too_many_events_for_feldman_cousins_are_errors() {
    let mut e = open().efficiency_at("eff/e1").unwrap();
    assert!(
        matches!(e.interval(7), Err(Error::Interval(m)) if m == "TEfficiency e1: bin 7 outside its 7 cells")
    );
    assert!(e.interval(6).is_ok());
    one_bin(&mut e, (1e6, 0.0), (5e5, 0.0));
    e.statistic = EfficiencyStatistic::FeldmanCousins;
    let error = e.interval(0).unwrap_err().to_string();
    assert_eq!(error, format!("efficiency interval not computed: Feldman-Cousins interval of 1000000 total events (at most {MOST_FELDMAN_COUSINS})"));
    assert!(feldman_cousins(MOST_FELDMAN_COUSINS + 1.0, 1.0, 0.683).is_err());
    // The other options are computed for any count.
    e.statistic = EfficiencyStatistic::MidP;
    assert!(e.interval(0).is_ok());
}

#[test]
fn nan_and_inf_efficiency_inputs_return_fast_and_preserve_edge_levels() {
    let start = std::time::Instant::now();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        // beta_shortest_interval
        let (lo, hi) = beta_shortest_interval(bad, 2.0, 2.0);
        assert!(
            lo.is_nan() && hi.is_nan(),
            "beta_shortest_interval({bad}, 2, 2) = ({lo}, {hi})"
        );
        let (lo, hi) = beta_shortest_interval(0.683, bad, 2.0);
        assert!(lo.is_nan() && hi.is_nan());
        let (lo, hi) = beta_shortest_interval(0.683, 2.0, bad);
        assert!(lo.is_nan() && hi.is_nan());

        // beta_central_interval
        let (lo, hi) = beta_central_interval(bad, 2.0, 2.0);
        assert!(lo.is_nan() && hi.is_nan());
        let (lo, hi) = beta_central_interval(0.683, bad, 2.0);
        assert!(lo.is_nan() && hi.is_nan());
        let (lo, hi) = beta_central_interval(0.683, 2.0, bad);
        assert!(lo.is_nan() && hi.is_nan());

        // clopper_pearson
        let (lo, hi) = clopper_pearson(bad, 5.0, 0.683);
        assert!(lo.is_nan() && hi.is_nan());
        let (lo, hi) = clopper_pearson(10.0, bad, 0.683);
        assert!(lo.is_nan() && hi.is_nan());
        let (lo, hi) = clopper_pearson(10.0, 5.0, bad);
        assert!(lo.is_nan() && hi.is_nan());

        // mid_p must return (NaN, NaN) — NEVER (0.0, 0.0)!
        let (lo, hi) = mid_p(bad, 5.0, 0.683);
        assert!(
            lo.is_nan() && hi.is_nan(),
            "mid_p({bad}, 5, 0.683) = ({lo}, {hi})"
        );
        let (lo, hi) = mid_p(10.0, bad, 0.683);
        assert!(
            lo.is_nan() && hi.is_nan(),
            "mid_p(10, {bad}, 0.683) = ({lo}, {hi})"
        );
        let (lo, hi) = mid_p(10.0, 5.0, bad);
        assert!(
            lo.is_nan() && hi.is_nan(),
            "mid_p(10, 5, {bad}) = ({lo}, {hi})"
        );

        // feldman_cousins must reject non-finite total/passed/level immediately even for large total
        assert!(feldman_cousins(bad, 5.0, 0.683).is_err());
        assert!(feldman_cousins(MOST_FELDMAN_COUSINS, bad, 0.683).is_err());
        assert!(feldman_cousins(MOST_FELDMAN_COUSINS, 5.0, bad).is_err());

        // beta_mean and beta_mode
        assert!(beta_mean(bad, 2.0).is_nan());
        assert!(beta_mean(2.0, bad).is_nan());
        assert!(beta_mode(bad, 2.0).is_nan());
        assert!(beta_mode(2.0, bad).is_nan());
    }
    let elapsed = start.elapsed();
    assert!(
        elapsed < std::time::Duration::from_millis(10),
        "NaN/Inf efficiency calls took {elapsed:?}"
    );

    // Valid edge confidence levels 0.0 and 1.0 stay intact
    assert_eq!(clopper_pearson(10.0, 5.0, 1.0), (0.0, 1.0));
    let (cp_lo, cp_hi) = clopper_pearson(10.0, 5.0, 0.0);
    assert!((cp_lo - 0.451694).abs() < 1e-5 && (cp_hi - 0.548306).abs() < 1e-5);
    assert_eq!(beta_central_interval(0.0, 2.0, 2.0), (0.5, 0.5));
    assert_eq!(beta_central_interval(1.0, 2.0, 2.0), (0.0, 1.0));
    assert_eq!(beta_shortest_interval(0.0, 2.0, 2.0), (0.5, 0.5));
    assert_eq!(beta_shortest_interval(1.0, 2.0, 2.0), (0.0, 1.0));
    let (mp_lo, mp_hi) = mid_p(10.0, 5.0, 0.0);
    assert!((mp_lo - 0.5).abs() < 1e-8 && (mp_hi - 0.5).abs() < 1e-8);
    let (mp_lo1, mp_hi1) = mid_p(10.0, 5.0, 1.0);
    assert!(mp_lo1 < 1e-8 && (mp_hi1 - 1.0).abs() < 1e-8);
}

#[test]
fn feldman_cousins_large_n_avoids_likelihood_ratio_overflow() {
    // ROOT 6.38.04 reference at n=2000, x=1000, level=0.683: [0.488748, 0.511252]
    let (lo, hi) = feldman_cousins(2000.0, 1000.0, 0.683).unwrap();
    assert!(
        (lo - 0.488748).abs() < 1e-4 && (hi - 0.511252).abs() < 1e-4,
        "n=2000: [{lo}, {hi}]"
    );
    // n=50_000, x=25_000, level=0.683: without log-space, (rho/rho_hat)^x overflows to +INF while
    // ((1-rho)/(1-rho_hat))^(n-x) is subnormal > 0, giving (+INF)*subnormal = +INF and corrupting the interval.
    // Analytic 1-sigma half-width for p=0.5, n=50000 is ~1.0006 * 0.5 / sqrt(50000) ≈ 0.002237.
    let (lo50, hi50) = feldman_cousins(50_000.0, 25_000.0, 0.683).unwrap();
    assert!(
        (lo50 - 0.49776).abs() < 1e-4 && (hi50 - 0.50224).abs() < 1e-4,
        "n=50000: [{lo50}, {hi50}]"
    );
    assert!(
        (lo50 + hi50 - 1.0).abs() < 1e-6,
        "symmetric at x=n/2: [{lo50}, {hi50}]"
    );
}

#[test]
fn efficiency_pairs_handles_kbytecountvmask_memberwise_header() {
    // Take real TEfficiency `eff/e1w` (which carries non-empty fBeta_bin_params) and wrap its
    // inner pair version header with a 4-byte byte count (kByteCountVMask = 0x4000 in high 16 bits).
    let file = open();
    let key = file.key_at("eff/e1w").unwrap();
    let (raw, origin) = file.read_object(&key).unwrap();
    let orig = parse_efficiency("TEfficiency", &raw, origin).unwrap();
    assert!(!orig.beta_bin_parameters.is_empty());

    // Locate the member-wise fBeta_bin_params header: 0x400a (10 | STREAMED_MEMBER_WISE) followed by 0x0000 0x00d7bed2.
    let needle = [0x40u8, 0x0a, 0x00, 0x00, 0x00, 0xd7, 0xbe, 0xd2];
    let at = raw
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("find fBeta_bin_params header");
    let vec_bcnt_pos = at - 4;
    let old_vec_bcnt =
        u32::from_be_bytes(raw[vec_bcnt_pos..vec_bcnt_pos + 4].try_into().unwrap()) & !0x4000_0000;
    let old_outer_bcnt = u32::from_be_bytes(raw[0..4].try_into().unwrap()) & !0x4000_0000;
    let inner_payload_len = old_vec_bcnt - 2; // bytes after 0x400a (pair_ver + checksum + count + data)

    // Case 1: 4-byte byte count (0x4000_0000 | inner_payload_len) before version 0 + checksum.
    // Inserting 4 bytes before fPassedHistogram shifts it forward by 4; passing `origin - 4` keeps
    // fTotalHistogram's class back-reference displacement identical to the original record.
    let mut patched = Vec::with_capacity(raw.len() + 4);
    patched.extend_from_slice(&raw[..at + 2]);
    patched.extend_from_slice(&(0x4000_0000u32 | inner_payload_len).to_be_bytes());
    patched.extend_from_slice(&raw[at + 2..]);
    patched[vec_bcnt_pos..vec_bcnt_pos + 4]
        .copy_from_slice(&(0x4000_0000u32 | (old_vec_bcnt + 4)).to_be_bytes());
    patched[0..4].copy_from_slice(&(0x4000_0000u32 | (old_outer_bcnt + 4)).to_be_bytes());

    let parsed = parse_efficiency("TEfficiency", &patched, origin - 4).unwrap();
    assert_eq!(parsed.beta_bin_parameters, orig.beta_bin_parameters);

    // Hostile kByteCountVMask claiming an inner byte count past the outer fBeta_bin_params end must fail.
    let mut bad_inner = patched.clone();
    bad_inner[at + 2..at + 6]
        .copy_from_slice(&(0x4000_0000u32 | (inner_payload_len + 100)).to_be_bytes());
    assert!(parse_efficiency("TEfficiency", &bad_inner, origin - 4).is_err());

    // Case 2: 4-byte byte count before version 1 (no checksum)
    let mut patched_v1 = Vec::with_capacity(raw.len());
    patched_v1.extend_from_slice(&raw[..at + 2]);
    patched_v1.extend_from_slice(&(0x4000_0000u32 | (inner_payload_len - 4)).to_be_bytes());
    patched_v1.extend_from_slice(&1u16.to_be_bytes());
    patched_v1.extend_from_slice(&raw[at + 8..]); // skip old 0000 + 4B checksum
                                                  // Total length unchanged (removed 6B, added 6B)
    let parsed_v1 = parse_efficiency("TEfficiency", &patched_v1, origin).unwrap();
    assert_eq!(parsed_v1.beta_bin_parameters, orig.beta_bin_parameters);
}
