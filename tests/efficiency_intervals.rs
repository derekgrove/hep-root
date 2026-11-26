//! `Efficiency::interval` against what ROOT 6.38.04's `TEfficiency::GetEfficiency`, `GetEfficiencyErrorLow` and
//! `GetEfficiencyErrorUp` return (`tests/vectors/make_efficiency_vectors.py`): on a grid of totals, passed counts,
//! confidence levels, statistic options, priors and bits, unweighted and weighted (`efficiency_intervals.txt`), and on
//! the one-, two- and three-dimensional efficiencies of `objects.root` (`efficiency_objects.txt`).

use hep_root::efficiency::{beta_mode, beta_shortest_interval, clopper_pearson, feldman_cousins, normal, wilson, MOST_FELDMAN_COUSINS};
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
    RootFile::open(LocalFile::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/objects.root")).unwrap()).unwrap()
}

fn statistic(option: &str) -> EfficiencyStatistic {
    use EfficiencyStatistic::*;
    [ClopperPearson, Normal, Wilson, AgrestiCoull, FeldmanCousins, BayesianJeffrey, BayesianUniform, Bayesian, MidP][option.parse::<usize>().unwrap()]
}

/// `e` with one bin: the cells of both histograms replaced by `[value]` (and `[sumw2]`).
fn one_bin(e: &mut Efficiency, total: (f64, f64), passed: (f64, f64)) {
    for (h, (value, sumw2)) in [(&mut e.total, total), (&mut e.passed, passed)] {
        let AnyHistogram::One(h) = h else { panic!("not one-dimensional") };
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
        println!("{what}: {} values, {} not identical, largest difference {:e} (relative {:e}) at {}", self.compared, self.different, self.largest, self.largest_relative, self.worst);
        assert!(self.largest <= tolerance, "{what}: {}", self.worst);
    }
}

#[test]
fn intervals_on_a_grid_equal_root() {
    let template = open().efficiency_at("eff/e1").unwrap();
    let (mut differences, mut shortest, mut lengths) = (Differences::default(), Differences::default(), Differences::default());
    let mut lines = 0;
    for line in include_str!("vectors/efficiency_intervals.txt").lines().filter(|l| !l.starts_with('#')) {
        let w: Vec<&str> = line.split(' ').collect();
        let n: Vec<f64> = w[5..].iter().map(|v| v.parse().unwrap()).collect();
        let mut e = template.clone();
        e.statistic = statistic(w[0]);
        e.confidence_level = w[1].parse().unwrap();
        let prior = (w[2].parse().unwrap(), w[3].parse().unwrap());
        let bits = w[4];
        (e.is_bayesian, e.posterior_mode, e.shortest_interval, e.uses_weights, e.uses_bin_prior) =
            (bits.contains('B'), bits.contains('M'), bits.contains('S'), bits.contains('W'), bits.contains('P'));
        if e.uses_bin_prior {
            // The bin's own prior; the global one must not be used.
            (e.beta_alpha, e.beta_beta, e.beta_bin_parameters) = (99.0, 99.0, vec![prior]);
        } else {
            (e.beta_alpha, e.beta_beta, e.beta_bin_parameters) = (prior.0, prior.1, vec![]);
        }
        one_bin(&mut e, (n[0], n[2]), (n[1], n[3]));
        let interval = e.interval(0).unwrap_or_else(|error| panic!("{line}: {error}"));
        differences.add(interval.efficiency, n[4], line);
        let edges = if e.is_bayesian && e.shortest_interval { &mut shortest } else { &mut differences };
        edges.add(interval.error_low, n[5], line);
        edges.add(interval.error_up, n[6], line);
        if e.is_bayesian && e.shortest_interval {
            lengths.add(interval.error_low + interval.error_up, n[5] + n[6], line);
        }
        lines += 1;
    }
    assert_eq!(lines, 979);
    differences.check("efficiency_intervals.txt", TOLERANCE);
    shortest.check("efficiency_intervals.txt, shortest intervals' edges", SHORTEST_EDGES);
    lengths.check("efficiency_intervals.txt, shortest intervals' lengths", TOLERANCE);
}

#[test]
fn intervals_of_the_stored_efficiencies_equal_root() {
    let file = open();
    let mut differences = Differences::default();
    let mut paths = std::collections::BTreeSet::new();
    for line in include_str!("vectors/efficiency_objects.txt").lines().filter(|l| !l.starts_with('#')) {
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
    (e.statistic, e.is_bayesian, e.beta_alpha, e.beta_beta) = (EfficiencyStatistic::BayesianUniform, true, 1.0, 1.0);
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
    assert_eq!((w.interval(0).unwrap().efficiency, w.interval(0).unwrap().error_low), (0.25, 0.0));
}

#[test]
fn bins_outside_and_too_many_events_for_feldman_cousins_are_errors() {
    let mut e = open().efficiency_at("eff/e1").unwrap();
    assert!(matches!(e.interval(7), Err(Error::Interval(m)) if m == "TEfficiency e1: bin 7 outside its 7 cells"));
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
