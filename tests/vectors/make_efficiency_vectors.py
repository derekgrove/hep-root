"""Print what ROOT returns for TEfficiency intervals and for the ROOT::Math functions behind them.

    python make_efficiency_vectors.py OUTPUT_DIR [--full] [--objects OBJECTS.root]

Writes OUTPUT_DIR/efficiency_intervals.txt and OUTPUT_DIR/special_functions.txt (with --full, a much larger grid,
for checks outside the repository), and with --objects OUTPUT_DIR/efficiency_objects.txt. Needs PyROOT; the
committed files were made with ROOT 6.38.04 (`--objects objects.root`).

efficiency_intervals.txt has one line per bin:

    option level alpha beta bits total passed tw2 pw2  efficiency error_low error_up

`option` is the stored EStatOption (0 kFCP, 1 kFNormal, 2 kFWilson, 3 kFAC, 4 kFFC, 5 kBJeffrey, 6 kBUniform,
7 kBBayesian, 8 kMidP), `alpha` and `beta` the Beta prior TEfficiency uses for the bin (GetBetaAlpha(bin) with
kUseBinPrior), `bits` a string of the bits set (B kIsBayesian, M kPosteriorMode, S kShortestInterval, W kUseWeights,
P kUseBinPrior, or -), `total`, `passed`, `tw2`, `pw2` the bin's contents and sums of squared weights, then what
GetEfficiency, GetEfficiencyErrorLow and GetEfficiencyErrorUp return. Each TEfficiency is built in memory (its
histograms set with SetTotalHistogram and SetPassedHistogram, option "f"), set with SetStatisticOption,
SetConfidenceLevel, SetBetaAlpha/SetBetaBeta, SetBetaBinParameters and SetBit, and asked before it is written: ROOT
6.38 gives a TEfficiency read from a file Clopper-Pearson errors for every frequentist option (fBoundary is not
restored), which `check_read` below shows on one object.

special_functions.txt has one line per value: a function name, its arguments, and ROOT::Math's value.

efficiency_objects.txt has, for every TEfficiency of OBJECTS.root and every global bin, `path bin efficiency
error_low error_up`, from the object as ROOT reads it, after SetStatisticOption(GetStatisticOption()) for a
frequentist option (which gives it back its interval function).

Numbers are printed with repr (the shortest text that reads back to the same double).
"""

import itertools
import math
import os
import sys

import ROOT

ROOT.gErrorIgnoreLevel = ROOT.kFatal

BITS = {"B": 14, "M": 15, "S": 16, "P": 17, "W": 18}


def efficiency(option, level, bins, weighted=False, alpha=None, beta=None, bits="", unset="", bin_priors=None):
    """A TEfficiency of one bin per (total, passed[, tw2, pw2]) in `bins`, with these settings; returns its lines."""
    n = len(bins)
    total = ROOT.TH1D("total", "", n, 0, n)
    passed = ROOT.TH1D("passed", "", n, 0, n)
    if weighted:
        total.Sumw2()
        passed.Sumw2()
    for i, b in enumerate(bins, 1):
        total.SetBinContent(i, b[0])
        passed.SetBinContent(i, b[1])
        if weighted:
            total.SetBinError(i, math.sqrt(b[2]))
            passed.SetBinError(i, math.sqrt(b[3]))
    e = ROOT.TEfficiency("e", "", n, 0, n)
    e.SetTotalHistogram(total, "f")
    e.SetPassedHistogram(passed, "f")
    e.SetUseWeightedEvents(weighted)
    e.SetStatisticOption(option)
    e.SetConfidenceLevel(level)
    if alpha is not None:
        e.SetBetaAlpha(alpha)
        e.SetBetaBeta(beta)
    for bit in bits:
        e.SetBit(1 << BITS[bit], True)
    for bit in unset:
        e.SetBit(1 << BITS[bit], False)
    if bin_priors:
        for i, (a, b) in enumerate(bin_priors, 1):
            e.SetBetaBinParameters(i, a, b)
    stored = int(e.GetStatisticOption())  # before the weighted frequentist errors switch it to kFNormal
    lines = []
    for i in range(1, n + 1):
        set_bits = "".join(k for k in "BMSWP" if e.TestBit(1 << BITS[k])) or "-"
        prior = (e.GetBetaAlpha(i), e.GetBetaBeta(i)) if e.TestBit(1 << BITS["P"]) else (e.GetBetaAlpha(), e.GetBetaBeta())
        inputs = [total.GetBinContent(i), passed.GetBinContent(i), total.GetSumw2().At(i) if weighted else 0.0, passed.GetSumw2().At(i) if weighted else 0.0]
        outputs = [e.GetEfficiency(i), e.GetEfficiencyErrorLow(i), e.GetEfficiencyErrorUp(i)]
        lines.append(" ".join([str(stored), repr(level), repr(prior[0]), repr(prior[1]), set_bits] + [repr(float(v)) for v in inputs + outputs]))
    return lines


def check_read(directory):
    """ROOT 6.38 reads back a kFWilson TEfficiency whose errors are Clopper-Pearson's."""
    total = ROOT.TH1D("t", "", 1, 0, 1)
    passed = ROOT.TH1D("p", "", 1, 0, 1)
    total.SetBinContent(1, 10)
    passed.SetBinContent(1, 3)
    e = ROOT.TEfficiency(passed, total)
    e.SetName("e")
    e.SetStatisticOption(ROOT.TEfficiency.kFWilson)
    before = e.GetEfficiencyErrorLow(1)
    path = os.path.join(directory, "check_read.root")
    f = ROOT.TFile(path, "RECREATE")
    e.Write()
    f.Close()
    f = ROOT.TFile(path)
    after = f.Get("e").GetEfficiencyErrorLow(1)
    f.Close()
    os.remove(path)
    wilson = 0.3 - ROOT.TEfficiency.Wilson(10, 3, e.GetConfidenceLevel(), False)
    cp = 0.3 - ROOT.TEfficiency.ClopperPearson(10, 3, e.GetConfidenceLevel(), False)
    assert before == wilson and after == cp and before != after, (before, after, wilson, cp)


def object_lines(path):
    f = ROOT.TFile(path)
    lines = []

    def walk(directory, prefix):
        for key in directory.GetListOfKeys():
            name = prefix + key.GetName()
            if key.GetClassName().startswith("TDirectory"):
                walk(directory.Get(key.GetName()), name + "/")
            elif key.GetClassName() == "TEfficiency" and key.GetCycle() == directory.GetKey(key.GetName()).GetCycle():
                e = directory.Get(key.GetName())
                if not e.UsesBayesianStat():
                    e.SetStatisticOption(e.GetStatisticOption())
                for b in range(e.GetTotalHistogram().GetNcells()):
                    lines.append(" ".join([name, str(b)] + [repr(v) for v in (e.GetEfficiency(b), e.GetEfficiencyErrorLow(b), e.GetEfficiencyErrorUp(b))]))

    walk(f, "")
    return lines


def interval_lines(full):
    lines = []
    if full:
        pairs = [(t, p) for t in range(0, 31) for p in range(0, t + 1)]
        pairs += [(t, p) for t in (50, 100, 500, 1000, 10000) for p in (0, 1, t // 3, t // 2, t - 1, t)]
        pairs += [(4.5, 2.25), (10.0, 0.5), (0.5, 0.5), (7.25, 0.0), (7.25, 7.25), (3.0, 0.3)]
        levels = [0.5, 0.683, 0.9, 0.95, 0.99, 0.9973]
        priors = [(2.5, 0.7), (0.3, 4.0), (1.0, 1.0), (0.5, 0.5), (10.0, 10.0)]
        weighted = [(0.0, 0.0, 0.0, 0.0), (5.0, 2.0, 0.0, 0.0)]
        weighted += [(t * s, t * s * f, t * s * s * q, t * s * f * s * q) for t in (1, 3, 10, 40, 200) for s in (0.25, 1.3) for f in (0.0, 0.3, 1.0) for q in (0.8, 1.7)]
    else:
        pairs = [(0, 0), (1, 0), (1, 1), (2, 1), (5, 0), (5, 2), (5, 5), (10, 3), (20, 19), (37, 12), (100, 1), (1000, 500), (1000, 1000)]
        pairs += [(4.5, 2.25), (10.0, 0.5), (3.0, 0.3)]
        levels = [0.683, 0.95]
        priors = [(2.5, 0.7), (0.3, 4.0)]
        weighted = [(0.0, 0.0, 0.0, 0.0), (5.0, 2.0, 0.0, 0.0), (12.5, 5.25, 8.3, 3.1), (3.7, 0.0, 1.9, 0.0), (3.7, 3.7, 1.9, 1.9), (100.2, 40.1, 55.0, 20.5), (2.0, 1.0, 4.0, 1.0)]
    E = ROOT.TEfficiency
    frequentist = [E.kFCP, E.kFNormal, E.kFWilson, E.kFAC, E.kFFC, E.kMidP]
    flags = ["", "M", "S", "MS"]
    for level in levels + ([0.9973] if not full else []):
        for option in frequentist if level in levels else [E.kFCP, E.kFFC, E.kMidP]:
            lines += efficiency(option, level, pairs)
    for level in levels:
        for option in (E.kBJeffrey, E.kBUniform):
            for bits in flags if full else ["", "MS"]:
                lines += efficiency(option, level, pairs, bits=bits)
        for (alpha, beta), bits in itertools.product(priors, flags):
            lines += efficiency(E.kBBayesian, level, pairs, alpha=alpha, beta=beta, bits=bits)
    # A prior per bin (kUseBinPrior), the global one different.
    bin_priors = [(0.5 + 0.37 * i, 3.0 - 0.17 * i) for i in range(len(pairs))]
    for bits in flags:
        lines += efficiency(E.kBBayesian, 0.683, pairs, alpha=7.0, beta=9.0, bits=bits, bin_priors=bin_priors)
    # The bits against the option: kIsBayesian set on a frequentist option (the global prior is used), and cleared
    # on a Bayesian one (the constructor's Clopper-Pearson is used).
    lines += efficiency(E.kFWilson, 0.683, pairs, alpha=1.5, beta=2.5, bits="B")
    lines += efficiency(E.kBJeffrey, 0.9, pairs, unset="B")
    # Weighted bins, every option.
    for level in levels:
        for option in frequentist:
            lines += efficiency(option, level, weighted, weighted=True)
        for (alpha, beta), bits in itertools.product(priors + [(0.5, 0.5)], flags):
            lines += efficiency(E.kBBayesian, level, weighted, weighted=True, alpha=alpha, beta=beta, bits=bits)
    lines += efficiency(E.kBBayesian, 0.683, weighted, weighted=True, alpha=7.0, beta=9.0, bin_priors=[(0.5 + 0.37 * i, 3.0 - 0.17 * i) for i in range(len(weighted))])
    return lines


def special_lines(full):
    M = ROOT.Math
    step = 1 if full else 3
    zs = [1e-12, 1e-6, 0.001, 0.0228, 0.1, 0.1587, 0.3, 0.5, 0.6, 0.8413, 0.95, 0.99, 0.999999, 1 - 1e-12][::1 if full else 2] + [0.0, 1.0]
    shapes = [0.05, 0.3, 0.5, 1.0, 1.5, 2.0, 3.5, 10.0, 41.0, 150.0, 1000.5, 20000.0][::step]
    xs = [0.0, 1e-9, 0.01, 0.2, 0.5, 0.73, 0.99, 1 - 1e-9, 1.0][:: 1 if full else 2] + [1.0]
    lines = []
    for z, a, b in itertools.product(zs, shapes, shapes):
        lines.append(f"beta_quantile {z!r} {a!r} {b!r} {M.beta_quantile(z, a, b)!r}")
        lines.append(f"beta_quantile_c {z!r} {a!r} {b!r} {M.beta_quantile_c(z, a, b)!r}")
    for x, a, b in itertools.product(xs, shapes, shapes):
        lines.append(f"inc_beta {x!r} {a!r} {b!r} {M.inc_beta(x, a, b)!r}")
        lines.append(f"beta_cdf_c {x!r} {a!r} {b!r} {M.beta_cdf_c(x, a, b)!r}")
        lines.append(f"beta_pdf {x!r} {a!r} {b!r} {M.beta_pdf(x, a, b)!r}")
    for z in zs + [1e-300, 0.135335, 0.864665, 0.4999]:
        for sigma in (1.0, 0.37):
            lines.append(f"normal_quantile {z!r} {sigma!r} {M.normal_quantile(z, sigma)!r}")
            lines.append(f"normal_quantile_c {z!r} {sigma!r} {M.normal_quantile_c(z, sigma)!r}")
    for x in [1e-300, 1e-10, 0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 7.3, 12.9, 13.0, 50.5, 171.0, 999.0, 1000.0, 1e5, 1e9, -0.5, -2.5, -35.5, -100.25]:
        lines.append(f"lgamma {x!r} {M.lgamma(x)!r}")
        lines.append(f"tgamma {x!r} {M.tgamma(x)!r}")
    for n in [0, 1, 2, 7, 30, 1000][::1 if full else 1]:
        for k in sorted({0, 1, n // 3, n // 2, n}):
            for p in (1e-9, 0.01, 0.3, 0.5, 0.97):
                lines.append(f"binomial_pdf {k} {p!r} {n} {M.binomial_pdf(k, p, n)!r}")
    return lines


def main():
    directory = sys.argv[1]
    full = "--full" in sys.argv[2:]
    objects = sys.argv[sys.argv.index("--objects") + 1] if "--objects" in sys.argv else None
    os.makedirs(directory, exist_ok=True)
    check_read(directory)
    with open(os.path.join(directory, "efficiency_intervals.txt"), "w") as out:
        out.write("# option level alpha beta bits total passed tw2 pw2 efficiency error_low error_up (ROOT %s)\n" % ROOT.gROOT.GetVersion())
        out.write("\n".join(interval_lines(full)) + "\n")
    with open(os.path.join(directory, "special_functions.txt"), "w") as out:
        out.write("# function arguments... value (ROOT %s)\n" % ROOT.gROOT.GetVersion())
        out.write("\n".join(special_lines(full)) + "\n")
    if objects:
        with open(os.path.join(directory, "efficiency_objects.txt"), "w") as out:
            out.write("# path bin efficiency error_low error_up (ROOT %s)\n" % ROOT.gROOT.GetVersion())
            out.write("\n".join(object_lines(objects)) + "\n")


if __name__ == "__main__":
    main()
