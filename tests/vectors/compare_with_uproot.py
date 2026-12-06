"""Compare hep-root's reading of a file's histograms, profiles, efficiencies and graphs with uproot's.

    python compare_with_uproot.py FILE.root [OBJECTS.jsonl] [--limit N]

OBJECTS.jsonl is what `cargo run --release --example objects_json -- FILE.root` prints; without it the script runs
that example itself (from the repository this script sits in). Every object of the classes below, at any depth and
every cycle, is read with uproot and compared with hep-root's line for the same `dir/name;cycle`:

  TH1/TH2/TH3 of kinds C, S, I, L, F, D  name, title, fEntries, every cell of the TArray (global-bin order),
                                         fSumw2, fTsumw..fTsumwyz, fBinStatErrOpt, and per axis fName, fTitle,
                                         fNbins, fXmin, fXmax, fXbins, the labels (fUniqueID, string) and TAttAxis
  TProfile, TProfile2D                   the above, fBinEntries, fBinSumw2, fErrorMode, fYmin/fYmax (fZmin/fZmax),
                                         fTsumwy/fTsumwy2 (z), and per cell the bin content, bin error in the
                                         profile's own error mode and effective entries as uproot computes them
  TEfficiency                            name, title, both histograms (as above), fStatisticOption, fConfLevel,
                                         fBeta_alpha, fBeta_beta, fBeta_bin_params, fWeight and five fBits bits
  TGraph, TGraphErrors, TGraphAsymmErrors name, title, fX, fY, the errors, fMinimum, fMaximum

Numbers stored in the file are compared exactly (NaN equals NaN; an integer content is compared after conversion
to float64, as hep-root widens it). Numbers both readers compute (profile contents, errors and effective entries)
are compared to a relative 1e-12. uproot 5.7 cannot deserialize a TEfficiency (its fBeta_bin_params is a
member-wise vector of pairs, with no streamer for the pair), so for a TEfficiency this script walks the record
itself and lets uproot read every piece but that vector, which it decodes directly.

With --limit N only the first N objects (in uproot's key order) are compared, for files of millions of histograms
(uproot reads about a thousand a second); the summary says so.

Prints one line per difference and a summary; exits 1 if anything differs, is missing, or was refused by hep-root
while uproot read it.
"""

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys

import numpy
import uproot
import uproot.behaviors.TProfile as uproot_profile
import uproot.deserialization

HISTOGRAM = re.compile(r"^TH[123][CSILFD]$")
GRAPHS = {"TGraph", "TGraphErrors", "TGraphAsymmErrors"}
GRAPHS2D = {"TGraph2D", "TGraph2DErrors", "TGraph2DAsymmErrors"}
PROFILES = {"TProfile", "TProfile2D", "TProfile3D"}
PARAMETER = re.compile(r"^TParameter<.+>$")
BIN_ERROR_OPTIONS = {0: "Normal", 1: "Poisson", 2: "Poisson2"}
ERROR_MODES = {0: "Mean", 1: "Spread", 2: "SpreadI", 3: "SpreadG"}
STATISTICS = ["ClopperPearson", "Normal", "Wilson", "AgrestiCoull", "FeldmanCousins", "BayesianJeffrey", "BayesianUniform", "Bayesian", "MidP"]


def wanted(classname):
    return (
        bool(HISTOGRAM.match(classname))
        or classname in GRAPHS
        or classname in GRAPHS2D
        or classname in PROFILES
        or classname == "TEfficiency"
        or bool(PARAMETER.match(classname))
        or classname in ("TObjString", "TNamed")
    )


def number(v):
    """A number as JSON holds it (non-finite ones are strings)."""
    if isinstance(v, str):
        return {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}[v]
    return float(v)


class Differences:
    def __init__(self):
        self.lines = []

    def add(self, path, field, message):
        self.lines.append(f"{path}: {field}: {message}")


def same(a, b, tolerance):
    if math.isnan(a) and math.isnan(b):
        return True
    if tolerance is None:
        return a == b and (a != 0 or math.copysign(1, a) == math.copysign(1, b))
    return a == b or abs(a - b) <= tolerance * max(abs(a), abs(b))


def compare_numbers(out, path, field, ours, theirs, tolerance=None):
    ours = [number(v) for v in ours]
    theirs = [float(v) for v in numpy.asarray(theirs, dtype=numpy.float64).ravel()] if theirs is not None else []
    if len(ours) != len(theirs):
        out.add(path, field, f"hep-root has {len(ours)} values, uproot {len(theirs)}")
        return
    bad = [i for i, (a, b) in enumerate(zip(ours, theirs)) if not same(a, b, tolerance)]
    for i in bad[:5]:
        out.add(path, f"{field}[{i}]", f"hep-root {ours[i]!r}, uproot {theirs[i]!r}")
    if len(bad) > 5:
        out.add(path, field, f"... {len(bad)} values differ in all")


def compare_value(out, path, field, ours, theirs):
    if ours != theirs:
        out.add(path, field, f"hep-root {ours!r}, uproot {theirs!r}")


def array(model):
    """The values of a TArray model (or None) as a float64 array."""
    if model is None:
        return numpy.zeros(0)
    return numpy.asarray(model, dtype=numpy.float64)


def compare_axis(out, path, ours, axis):
    compare_value(out, path, "name", ours["name"], axis.member("fName"))
    compare_value(out, path, "title", ours["title"], axis.member("fTitle"))
    compare_value(out, path, "bins", ours["bins"], axis.member("fNbins"))
    compare_numbers(out, path, "min/max", [ours["min"], ours["max"]], [axis.member("fXmin"), axis.member("fXmax")])
    compare_numbers(out, path, "edges", ours["edges"], array(axis.member("fXbins")))
    labels = axis.member("fLabels") if axis.has_member("fLabels") else None  # TAxis 6 (Geant4) has none
    theirs = [[int(s.member("@fUniqueID")), str(s)] for s in labels] if labels is not None else []
    compare_value(out, path, "labels", ours["labels"], theirs)
    names = ["fNdivisions", "fAxisColor", "fLabelColor", "fLabelFont", "fLabelOffset", "fLabelSize", "fTickLength", "fTitleOffset", "fTitleSize", "fTitleColor", "fTitleFont"]
    compare_numbers(out, path, "attributes", ours["attributes"], [axis.member(n) for n in names])


def compare_histogram(out, path, ours, h):
    dimension = int(h.classname[2]) if HISTOGRAM.match(h.classname) else (3 if h.classname == "TProfile3D" else (2 if h.classname == "TProfile2D" else 1))
    compare_value(out, path, "name", ours["name"], h.member("fName"))
    compare_value(out, path, "title", ours["title"], h.member("fTitle"))
    compare_value(out, path, "dimension", ours["dimension"], dimension)
    compare_numbers(out, path, "entries", [ours["entries"]], [h.member("fEntries")])
    (contents,) = h.base(uproot.models.TArray.Model_TArray)
    compare_numbers(out, path, "contents", ours["contents"], array(contents))
    compare_numbers(out, path, "sumw2", ours["sumw2"], array(h.member("fSumw2")))
    stats = ["fTsumw", "fTsumw2", "fTsumwx", "fTsumwx2"]
    if dimension >= 2:
        stats += ["fTsumwy", "fTsumwy2", "fTsumwxy"]
    if dimension == 3:
        stats += ["fTsumwz", "fTsumwz2", "fTsumwxz", "fTsumwyz"]
    compare_numbers(out, path, "stats", ours["stats"], [h.member(s) for s in stats])
    compare_value(out, path, "bin_error_option", ours["bin_error_option"], BIN_ERROR_OPTIONS.get(h.member("fBinStatErrOpt") if h.has_member("fBinStatErrOpt") else 0))  # TH1 6 has none
    for ours_axis, name in zip(ours["axes"], ["fXaxis", "fYaxis", "fZaxis"]):
        compare_axis(out, f"{path} {name}", ours_axis, h.member(name))


def compare_profile(out, path, ours, p):
    compare_histogram(out, path, ours, p)
    entries = array(p.member("fBinEntries"))
    sumw2 = array(p.member("fBinSumw2")) if p.has_member("fBinSumw2") else []  # TProfile 4, TProfile2D 5 (Geant4) have none
    compare_numbers(out, path, "bin_entries", ours["bin_entries"], entries)
    compare_numbers(out, path, "bin_sumw2", ours["bin_sumw2"], sumw2)
    mode = p.member("fErrorMode")
    compare_value(out, path, "error_mode", ours["error_mode"], ERROR_MODES.get(mode))
    z = "T" if p.classname == "TProfile3D" else ("Z" if p.classname == "TProfile2D" else "Y")
    compare_numbers(out, path, "range", ours["range"], [p.member(f"f{z}min"), p.member(f"f{z}max")])
    compare_numbers(out, path, "profile_stats", ours["profile_stats"], [p.member(f"fTsumw{z.lower()}"), p.member(f"fTsumw{z.lower()}2")])
    # uproot's own vectorised TProfile formulas, applied to the flat cells (global-bin order for TProfile2D too).
    (contents,) = p.base(uproot.models.TArray.Model_TArray)
    values, errors = uproot_profile._values_errors_1d(mode, entries, array(contents), array(p.member("fSumw2")), p.member("fNcells"), sumw2)
    compare_numbers(out, path, "values", ours["values"], values, 1e-12)
    compare_numbers(out, path, "errors", ours["errors"], errors, 1e-12)
    neff = uproot_profile._effective_counts_1d(entries, sumw2, p.member("fNcells"))
    compare_numbers(out, path, "effective_entries", ours["effective_entries"], neff, 1e-12)


def compare_graph(out, path, ours, g):
    compare_value(out, path, "name", ours["name"], g.member("fName"))
    compare_value(out, path, "title", ours["title"], g.member("fTitle"))
    n = g.member("fNpoints")
    compare_numbers(out, path, "x", ours["x"], g.member("fX")[:n])
    compare_numbers(out, path, "y", ours["y"], g.member("fY")[:n])
    if g.classname == "TGraphErrors":
        errors = [g.member("fEX"), g.member("fEX"), g.member("fEY"), g.member("fEY")]
    elif g.classname == "TGraphAsymmErrors":
        errors = [g.member(m) for m in ["fEXlow", "fEXhigh", "fEYlow", "fEYhigh"]]
    else:
        errors = [[], [], [], []]
    for field, theirs in zip(["ex_low", "ex_high", "ey_low", "ey_high"], errors):
        compare_numbers(out, path, field, ours[field], numpy.asarray(theirs)[:n])
    compare_numbers(out, path, "minimum/maximum", [ours["minimum"], ours["maximum"]], [g.member("fMinimum"), g.member("fMaximum")])


def compare_graph2d(out, path, ours, g):
    compare_value(out, path, "name", ours["name"], g.member("fName"))
    compare_value(out, path, "title", ours["title"], g.member("fTitle"))
    n = g.member("fNpoints")
    arr = lambda v: numpy.asarray(v)[:n] if (v is not None and n > 0) else []
    compare_numbers(out, path, "x", ours["x"], arr(g.member("fX")))
    compare_numbers(out, path, "y", ours["y"], arr(g.member("fY")))
    compare_numbers(out, path, "z", ours["z"], arr(g.member("fZ")))
    if g.classname == "TGraph2DErrors":
        errors = [g.member("fEX"), g.member("fEX"), g.member("fEY"), g.member("fEY"), g.member("fEZ"), g.member("fEZ")]
    elif g.classname == "TGraph2DAsymmErrors":
        errors = [g.member(m) for m in ["fEXlow", "fEXhigh", "fEYlow", "fEYhigh", "fEZlow", "fEZhigh"]]
    else:
        errors = [[], [], [], [], [], []]
    for field, theirs in zip(["ex_low", "ex_high", "ey_low", "ey_high", "ez_low", "ez_high"], errors):
        compare_numbers(out, path, field, ours[field], arr(theirs))
    compare_numbers(out, path, "minimum/maximum", [ours["minimum"], ours["maximum"]], [g.member("fMinimum"), g.member("fMaximum")])


def compare_parameter(out, path, ours, p):
    compare_value(out, path, "name", ours["name"], p.member("fName"))
    theirs = p.member("fVal")
    if isinstance(theirs, bool):
        compare_value(out, path, "value", ours["value"], theirs)
    elif isinstance(theirs, (int, numpy.integer)):
        compare_value(out, path, "value", ours["value"], int(theirs))
    else:
        compare_numbers(out, path, "value", [ours["value"]], [float(theirs)])


def compare_obj_string(out, path, ours, s):
    compare_value(out, path, "value", ours["value"], str(s))


def compare_named(out, path, ours, n):
    compare_value(out, path, "name", ours["name"], n.member("fName"))
    compare_value(out, path, "title", ours["title"], n.member("fTitle"))


DOUBLE = struct.Struct(">d")
INT = struct.Struct(">i")
SHORT = struct.Struct(">h")
UINT = struct.Struct(">I")


def read_efficiency(key):
    """A TEfficiency's members, read with uproot's models for every piece but fBeta_bin_params."""
    file = key.file
    chunk, cursor = key.get_uncompressed_chunk_cursor()
    context = {"breadcrumbs": (), "TKey": key}
    selffile = file.detached
    _, version, _ = uproot.deserialization.numbytes_version(chunk, cursor, context)
    if version != 2:
        raise ValueError(f"TEfficiency version {version}")
    out = {}
    named = file.class_named("TNamed").read(chunk, cursor, context, file, selffile, key)
    out["name"], out["title"], bits = named.member("fName"), named.member("fTitle"), named.member("@fBits")
    for base in ["TAttLine", "TAttFill", "TAttMarker"]:
        file.class_named(base).read(chunk, cursor, context, file, selffile, key)
    out["beta"] = [cursor.field(chunk, DOUBLE, context), cursor.field(chunk, DOUBLE, context)]
    # fBeta_bin_params: byte count and member-wise version, the pair's version (and checksum when 0), n, firsts, seconds.
    _, _, memberwise = uproot.deserialization.numbytes_version(chunk, cursor, context)
    if not memberwise:
        raise ValueError("fBeta_bin_params not member-wise")
    if cursor.field(chunk, SHORT, context) <= 0:
        cursor.field(chunk, UINT, context)
    n = cursor.field(chunk, INT, context)
    firsts = [cursor.field(chunk, DOUBLE, context) for _ in range(n)]
    seconds = [cursor.field(chunk, DOUBLE, context) for _ in range(n)]
    out["beta_bin_parameters"] = [[a, b] for a, b in zip(firsts, seconds)]
    out["confidence_level"] = cursor.field(chunk, DOUBLE, context)
    file.class_named("TList").read(chunk, cursor, context, file, selffile, key)
    out["passed"] = uproot.deserialization.read_object_any(chunk, cursor, context, file, selffile, key)
    out["statistic"] = STATISTICS[cursor.field(chunk, INT, context)]
    out["total"] = uproot.deserialization.read_object_any(chunk, cursor, context, file, selffile, key)
    out["weight"] = cursor.field(chunk, DOUBLE, context)
    out["bits"] = [bool(bits & (1 << b)) for b in (14, 15, 16, 17, 18)]
    return out


def compare_efficiency(out, path, ours, key):
    theirs = read_efficiency(key)
    for field in ["name", "title", "statistic", "bits"]:
        compare_value(out, path, field, ours[field], theirs[field])
    compare_numbers(out, path, "beta", ours["beta"], theirs["beta"])
    compare_numbers(out, path, "beta_bin_parameters", [v for pair in ours["beta_bin_parameters"] for v in pair], [v for pair in theirs["beta_bin_parameters"] for v in pair])
    compare_numbers(out, path, "confidence_level", [ours["confidence_level"]], [theirs["confidence_level"]])
    compare_numbers(out, path, "weight", [ours["weight"]], [theirs["weight"]])
    compare_histogram(out, f"{path} passed", ours["passed"], theirs["passed"])
    compare_histogram(out, f"{path} total", ours["total"], theirs["total"])


def hep_root_lines(root_file, binary=None):
    if binary:
        run = subprocess.run([binary, os.path.abspath(root_file)], capture_output=True, text=True)
    else:
        repository = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        run = subprocess.run(
            ["cargo", "run", "--quiet", "--release", "--example", "objects_json", "--", os.path.abspath(root_file)],
            cwd=repository, capture_output=True, text=True,
        )
    if run.returncode != 0:
        sys.exit(f"objects_json failed: {run.stderr}")
    return run.stdout.splitlines()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root_file")
    parser.add_argument("objects", nargs="?", help="objects_json output for the file (run here when not given)")
    parser.add_argument("--binary", default=None, help="path to a prebuilt objects_json binary (skips cargo)")
    parser.add_argument("--allow-refused", action="append", default=[], help="object path allowed to be refused by hep-root (repeatable)")
    parser.add_argument("--limit", type=int, default=None, help="compare at most this many objects")
    args = parser.parse_args()
    root_file = args.root_file
    allowed_refused = set(args.allow_refused)
    lines = open(args.objects).read().splitlines() if args.objects else hep_root_lines(root_file, args.binary)
    ours = {}
    for line in lines:
        record = json.loads(line)
        ours[record["path"]] = record
    file = uproot.open(root_file)
    out = Differences()
    compared = refused = unreadable = 0
    seen = set()
    limited = False
    for path, classname in file.iterclassnames(recursive=True, cycle=True):
        if not wanted(classname):
            continue
        if args.limit is not None and len(seen) >= args.limit:
            limited = True
            continue
        seen.add(path)
        mine = ours.get(path)
        if mine is None:
            out.add(path, "object", f"{classname} not printed by hep-root")
            continue
        compare_value(out, path, "class", mine["class"], classname)
        try:
            if classname == "TEfficiency":
                theirs = file.key(path)
            else:
                theirs = file[path]
        except Exception as e:  # uproot cannot read it: nothing to compare against
            unreadable += 1
            print(f"{path}: uproot cannot read this {classname}: {type(e).__name__}: {e}".splitlines()[0])
            continue
        if "error" in mine:
            try:
                if classname == "TEfficiency":
                    read_efficiency(theirs)
            except Exception as e:
                unreadable += 1
                print(f"{path}: neither reads this {classname} (hep-root: {mine['error']}; uproot: {e})")
                continue
            refused += 1
            if path in allowed_refused:
                print(f"{path}: expected refusal by hep-root: {mine['error']}")
            else:
                out.add(path, "object", f"hep-root refused it, uproot read it: {mine['error']}")
            continue
        compared += 1
        try:
            if HISTOGRAM.match(classname):
                compare_histogram(out, path, mine, theirs)
            elif classname in PROFILES:
                compare_profile(out, path, mine, theirs)
            elif classname in GRAPHS:
                compare_graph(out, path, mine, theirs)
            elif classname in GRAPHS2D:
                compare_graph2d(out, path, mine, theirs)
            elif PARAMETER.match(classname):
                compare_parameter(out, path, mine, theirs)
            elif classname == "TObjString":
                compare_obj_string(out, path, mine, theirs)
            elif classname == "TNamed":
                compare_named(out, path, mine, theirs)
            else:
                compare_efficiency(out, path, mine, theirs)
        except Exception as e:
            out.add(path, "uproot", f"reading failed while comparing: {type(e).__name__}: {e}")
    if not limited:
        for path in sorted(set(ours) - seen):
            out.add(path, "object", "printed by hep-root but not found by uproot")
    for line in out.lines:
        print(line)
    differing = len({line.split(": ")[0].split(" ")[0] for line in out.lines})
    if limited:
        print(f"stopped after the first {args.limit} objects (--limit)")
    print(f"{compared} objects compared, {refused} refused by hep-root, {unreadable} unreadable by uproot, {differing} with differences ({len(out.lines)} lines)")
    sys.exit(1 if out.lines else 0)


if __name__ == "__main__":
    main()
