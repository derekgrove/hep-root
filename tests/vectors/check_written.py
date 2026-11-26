"""Check the files hep_root::write wrote with independent readers: uproot, ROOT (PyROOT and RDataFrame, in a
subprocess whose stderr must stay empty), hadd, and TTree::Scan / TTree::Draw in a ROOT macro.

    cargo run --release --example write_vectors -- <dir>
    python tests/vectors/check_written.py <dir>        # in an environment with ROOT and uproot

Every value is compared with what examples/write_vectors.rs and tests/common/content.rs put in. The histograms of
copied.root, which hep-root read from objects.root (next to this script) and wrote back, are compared with the
originals, both files read by the same reader. Exits non-zero on the first mismatch, on any warning uproot raises,
and on any output ROOT or hadd writes to stderr.
"""

import math
import os
import subprocess
import sys
import warnings

import numpy as np

f32 = lambda x: float(np.float32(x))

# path: (class, title, edges or (bins, lo, hi), contents with flows, sumw2 with flows or None, entries, x title, y title)
HISTOGRAMS = {
    "th1f": ("TH1F", "a TH1F", (2, 0.0, 2.0), [0, 1, 2.5, 0], [0, 0.25, 0.0625, 0], 3.5**2 / 0.3125, "", ""),
    "th1f_plain": ("TH1F", "no sumw2", (3, -1.0, 2.0), [0, 4, f32(0.1), -2, 9], None, abs(4 + f32(0.1) - 2), "", ""),
    "th1d_var": ("TH1D", "variable bins", [0.0, 1.0, 3.0, 6.0], [math.nan, 1, 2, 3, math.inf], None, 42.0, "m [GeV]", "Events"),
    "shapes_fit_b/A/total": ("TH1F", "total", (2, 0.0, 2.0), [0, 1, 2.5, 0], [0, 0.25, 0.0625, 0], 3.5**2 / 0.3125, "", ""),
    "shapes_fit_b/A/th1d": ("TH1D", "a TH1D", (2, 0.0, 1.0), [0.5, 3, -1.25, 2], [0.25, 2.25, 0.5625, 1], 1.75**2 / 2.8125, "", ""),
}

N = 100_000
BLOCKS = 2_500_000
I = np.arange(N)
TREES = {
    "limit": {
        "limit": np.array([1.5, 2.5, 3.5]),
        "limitErr": np.zeros(3),
        "mh": np.full(3, 120.0),
        "syst": np.ones(3, np.int32),
        "iToy": np.zeros(3, np.int32),
        "iSeed": np.full(3, 123456, np.int32),
        "iChannel": np.zeros(3, np.int32),
        "t_cpu": np.zeros(3, np.float32),
        "t_real": np.zeros(3, np.float32),
        "quantileExpected": np.array([0.025, 0.16, -1], np.float32),
    },
    "types": {
        "o": np.array([True, False, True]),
        "i8": np.array([-128, 0, 127], np.int8),
        "u8": np.array([0, 200, 255], np.uint8),
        "i16": np.array([-32768, 1, 32767], np.int16),
        "u16": np.array([0, 1, 65535], np.uint16),
        "i32": np.array([-(2**31), 0, 2**31 - 1], np.int32),
        "u32": np.array([0, 1, 2**32 - 1], np.uint32),
        "i64": np.array([-(2**63), 0, 2**63 - 1], np.int64),
        "u64": np.array([0, 1, 2**64 - 1], np.uint64),
        "f32": np.array([-1.5, 0.0, 3.25e38], np.float32),
        "f64": np.array([-1e300, 0.5, 1e-300]),
    },
    "empty": {"x": np.zeros(0)},
    "big": {
        "x": I * 0.5,
        "n": (I - 50_000).astype(np.int32),
        "f": ((I % 100) * 0.25).astype(np.float32),
        "b": I % 3 == 0,
        "l": I.astype(np.uint64) * np.uint64(1_000_000_000_000),
    },
}

# copied.root: the one-dimensional histograms of objects.root (every content kind, labels, titles, weights, variable
# bins, the three bin error options), read with hep-root and written back
OBJECTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "objects.root")
COPIED = ["h1/c", "h1/s", "h1/i", "h1/l", "h1/f", "h1/d", "flushed"]

MERGED_HISTOGRAMS = {"bin1/sig": ([0, 3, 6, 0], [0, 3, 3, 0]), "bin1/bkg": ([0, 30, 0.75, 0], None)}
MERGED_LIMIT = {"limit": np.array([10.0, 11, 12, 20, 21, 22]), "iToy": np.array([1, 1, 1, 2, 2, 2], np.int32)}


def same(what, got, want):
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    if got.shape != want.shape or not np.array_equal(got, want, equal_nan=True):
        sys.exit(f"MISMATCH {what}: got {got.tolist()}, want {want.tolist()}")


def edges_of(spec):
    if isinstance(spec, tuple):
        n, lo, hi = spec
        return np.linspace(lo, hi, n + 1)
    return np.array(spec)


def check_uproot(directory):
    import uproot

    warnings.simplefilter("error")
    for name in ("written.root", "written_zlib.root"):
        f = uproot.open(os.path.join(directory, name))
        for path, (cls, title, axis, contents, sumw2, entries, xt, yt) in HISTOGRAMS.items():
            h = f[path]
            what = f"uproot {name}:{path}"
            if h.classname != cls or h.member("fTitle") != title:
                sys.exit(f"MISMATCH {what}: {h.classname} {h.member('fTitle')!r}")
            same(what + " contents", h.values(flow=True), contents)
            same(what + " sumw2", h.member("fSumw2"), sumw2 if sumw2 is not None else [])
            same(what + " edges", h.axis().edges(), edges_of(axis))
            same(what + " entries", h.member("fEntries"), entries)
            if h.member("fXaxis").member("fTitle") != xt or h.member("fYaxis").member("fTitle") != yt:
                sys.exit(f"MISMATCH {what} axis titles")
        for tree, columns in TREES.items():
            t = f[tree]
            if t.num_entries != len(next(iter(columns.values()))) or list(t.keys()) != list(columns):
                sys.exit(f"MISMATCH uproot {name}:{tree}: {t.num_entries} entries, branches {t.keys()}")
            arrays = t.arrays(library="np")
            for branch, want in columns.items():
                got = arrays[branch]
                if got.dtype != want.dtype or not np.array_equal(got, want):
                    sys.exit(f"MISMATCH uproot {name}:{tree}/{branch}: {got.dtype} {got[:5]} want {want.dtype} {want[:5]}")
        print(f"uproot {uproot.__version__}: {name}: {len(HISTOGRAMS)} histograms and {len(TREES)} trees, every value as written")

    x = uproot.open(os.path.join(directory, "blocks_zlib.root"))["t"]["x"].array(library="np")
    if x.dtype != np.float64 or not np.array_equal(x, np.arange(BLOCKS) % 1000):
        sys.exit("MISMATCH uproot blocks_zlib.root:t/x")
    print("uproot: blocks_zlib.root: 2500000 values in two compression blocks, as written")

    many = uproot.open(os.path.join(directory, "many.root"))["bins"]
    keys = many.keys(cycle=False)
    if len(keys) != 100_000:
        sys.exit(f"MISMATCH uproot many.root: {len(keys)} keys")
    for i in (0, 1, 54_321, 99_999):
        h = many[f"h{i}"]
        same(f"uproot many.root h{i}", h.values(flow=True), [0, i, 0])
        same(f"uproot many.root h{i} sumw2", h.member("fSumw2"), [0, 1, 0])
    print("uproot: many.root: 100000 histograms listed in bins, sampled values as written")

    original, copy = uproot.open(OBJECTS), uproot.open(os.path.join(directory, "copied.root"))
    for path in COPIED:
        o, c = original[path], copy[path]
        what = f"uproot copied.root:{path}"
        if c.classname != ("TH1F" if o.classname == "TH1F" else "TH1D") or c.member("fName") != o.member("fName") or c.member("fTitle") != o.member("fTitle"):
            sys.exit(f"MISMATCH {what}: {c.classname} {c.member('fName')!r} {c.member('fTitle')!r}")
        same(what + " contents", c.values(flow=True), o.values(flow=True))
        same(what + " sumw2", c.member("fSumw2"), o.member("fSumw2"))
        same(what + " edges", c.axis().edges(), o.axis().edges())
        for member in ("fEntries", "fTsumw", "fTsumw2", "fTsumwx", "fTsumwx2", "fBinStatErrOpt"):
            same(f"{what} {member}", c.member(member), o.member(member))
        for axis in ("fXaxis", "fYaxis"):
            if c.member(axis).member("fTitle") != o.member(axis).member("fTitle"):
                sys.exit(f"MISMATCH {what} {axis} title")
    print(f"uproot: copied.root: {len(COPIED)} histograms read from objects.root and written back, every value as in the original")

    merged = uproot.open(os.path.join(directory, "merged.root"))
    for path, (contents, sumw2) in MERGED_HISTOGRAMS.items():
        same(f"uproot merged.root:{path}", merged[path].values(flow=True), contents)
        if sumw2 is not None:
            same(f"uproot merged.root:{path} sumw2", merged[path].member("fSumw2"), sumw2)
    arrays = merged["limit"].arrays(library="np")
    for branch, want in MERGED_LIMIT.items():
        if not np.array_equal(arrays[branch], want) or arrays[branch].dtype != want.dtype:
            sys.exit(f"MISMATCH uproot merged.root:limit/{branch}: {arrays[branch]}")
    print("uproot: merged.root (hadd of part1 and part2): histograms summed, limit trees concatenated")


def check_pyroot(directory):
    """Run in a subprocess: everything ROOT says lands on stderr, which must stay empty."""
    import ROOT

    ROOT.gROOT.SetBatch(True)
    for name in ("written.root", "written_zlib.root"):
        f = ROOT.TFile.Open(os.path.join(directory, name))
        if not f or f.IsZombie():
            sys.exit(f"ROOT cannot open {name}")
        for path, (cls, title, axis, contents, sumw2, entries, xt, yt) in HISTOGRAMS.items():
            h = f.Get(path)
            what = f"ROOT {name}:{path}"
            if h.ClassName() != cls or h.GetTitle() != title:
                sys.exit(f"MISMATCH {what}: {h.ClassName()} {h.GetTitle()!r}")
            n = h.GetNbinsX()
            same(what + " contents", [h.GetBinContent(i) for i in range(n + 2)], contents)
            if sumw2 is None:
                if h.GetSumw2N() != 0:
                    sys.exit(f"MISMATCH {what}: fSumw2 kept")
            else:
                same(what + " errors", [h.GetBinError(i) ** 2 for i in range(n + 2)], [math.sqrt(s) ** 2 for s in sumw2])
            same(what + " edges", [h.GetXaxis().GetBinLowEdge(i) for i in range(1, n + 2)], edges_of(axis))
            same(what + " entries", h.GetEntries(), entries)
            if h.GetXaxis().GetTitle() != xt or h.GetYaxis().GetTitle() != yt:
                sys.exit(f"MISMATCH {what} axis titles")
            # the stored statistics are those TH1::ResetStats computes from the bins
            stored = np.zeros(4)
            h.GetStats(stored)
            c = h.Clone("reset")
            c.ResetStats()
            recomputed = np.zeros(4)
            c.GetStats(recomputed)
            same(what + " statistics", stored, recomputed)
        for tree, columns in TREES.items():
            t = f.Get(tree)
            if t.GetEntries() != len(next(iter(columns.values()))) or [b.GetName() for b in t.GetListOfBranches()] != list(columns):
                sys.exit(f"MISMATCH ROOT {name}:{tree}")
            if t.GetEntries() == 0:
                continue
            # PyROOT's AsNumpy cannot hand over a Char_t column: read it as an int
            df = ROOT.RDataFrame(t)
            read = {b: (b + "_as_int" if w.dtype == np.int8 else b) for b, w in columns.items()}
            for branch, as_int in read.items():
                if as_int != branch:
                    df = df.Define(as_int, f"(int){branch}")
            arrays = df.AsNumpy(list(read.values()))
            for branch, want in columns.items():
                got = np.asarray(arrays[read[branch]])
                if read[branch] != branch:
                    got = got.astype(np.int8)
                if not np.array_equal(got.astype(want.dtype), want) or got.dtype.itemsize != want.dtype.itemsize:
                    sys.exit(f"MISMATCH ROOT {name}:{tree}/{branch}: {got.dtype} {got[:5]} want {want[:5]}")
        print(f"ROOT {ROOT.gROOT.GetVersion()}: {name}: {len(HISTOGRAMS)} histograms and {len(TREES)} trees, every value as written; stored statistics equal TH1::ResetStats")

    x = ROOT.RDataFrame("t", os.path.join(directory, "blocks_zlib.root")).AsNumpy(["x"])["x"]
    same("ROOT blocks_zlib.root:t/x", x, np.arange(BLOCKS) % 1000)
    print("ROOT: blocks_zlib.root: 2500000 values in two compression blocks, as written")

    many_file = ROOT.TFile.Open(os.path.join(directory, "many.root"))  # kept: the directory lives as long as its file
    many = many_file.Get("bins")
    if many.GetListOfKeys().GetEntries() != 100_000:
        sys.exit("MISMATCH ROOT many.root key count")
    for i in (0, 1, 54_321, 99_999):
        h = many.Get(f"h{i}")
        same(f"ROOT many.root h{i}", [h.GetBinContent(1), h.GetBinError(1)], [i, 1])
    print("ROOT: many.root: 100000 keys in bins, sampled values as written")

    original, copy = ROOT.TFile.Open(OBJECTS), ROOT.TFile.Open(os.path.join(directory, "copied.root"))
    for path in COPIED:
        o, c = original.Get(path), copy.Get(path)
        what = f"ROOT copied.root:{path}"
        n = o.GetNbinsX()
        if c.ClassName() != ("TH1F" if o.ClassName() == "TH1F" else "TH1D") or c.GetName() != o.GetName() or c.GetTitle() != o.GetTitle() or c.GetNbinsX() != n:
            sys.exit(f"MISMATCH {what}: {c.ClassName()} {c.GetName()!r} {c.GetTitle()!r} {c.GetNbinsX()} bins")
        cells = range(n + 2)
        same(what + " contents", [c.GetBinContent(i) for i in cells], [o.GetBinContent(i) for i in cells])
        if c.GetSumw2N() != o.GetSumw2N() or int(c.GetBinErrorOption()) != int(o.GetBinErrorOption()):
            sys.exit(f"MISMATCH {what}: fSumw2 of {c.GetSumw2N()}, bin error option {int(c.GetBinErrorOption())}")
        # GetBinError and the Poisson intervals depend on fSumw2, the bin error option and the statistics (ROOT warns
        # about an interval for a negative content, and switches the histogram to normal errors: not asked for)
        same(what + " errors", [c.GetBinError(i) for i in cells], [o.GetBinError(i) for i in cells])
        counts = [i for i in cells if o.GetBinContent(i) >= 0]
        same(what + " error intervals", [(c.GetBinErrorLow(i), c.GetBinErrorUp(i)) for i in counts], [(o.GetBinErrorLow(i), o.GetBinErrorUp(i)) for i in counts])
        same(what + " edges", [c.GetXaxis().GetBinLowEdge(i) for i in range(1, n + 2)], [o.GetXaxis().GetBinLowEdge(i) for i in range(1, n + 2)])
        same(what + " entries", c.GetEntries(), o.GetEntries())
        stats = [np.zeros(4), np.zeros(4)]
        c.GetStats(stats[0])
        o.GetStats(stats[1])
        same(what + " statistics", stats[0], stats[1])
        same(what + " mean and deviation", [c.GetMean(), c.GetStdDev(), c.GetEffectiveEntries()], [o.GetMean(), o.GetStdDev(), o.GetEffectiveEntries()])
        if c.GetXaxis().GetTitle() != o.GetXaxis().GetTitle() or c.GetYaxis().GetTitle() != o.GetYaxis().GetTitle():
            sys.exit(f"MISMATCH {what} axis titles")
    print(f"ROOT: copied.root: {len(COPIED)} histograms read from objects.root and written back, every value, error, statistic and axis title as in the original")

    merged = ROOT.TFile.Open(os.path.join(directory, "merged.root"))
    for path, (contents, _) in MERGED_HISTOGRAMS.items():
        h = merged.Get(path)
        same(f"ROOT merged.root:{path}", [h.GetBinContent(i) for i in range(4)], contents)
    arrays = ROOT.RDataFrame("limit", os.path.join(directory, "merged.root")).AsNumpy(["limit", "iToy"])
    for branch, want in MERGED_LIMIT.items():
        same(f"ROOT merged.root:limit/{branch}", arrays[branch], want)
    print("ROOT: merged.root: histograms summed, limit trees concatenated")


SCAN_MACRO = r"""
void scan(const char *dir) {
  TFile f(TString::Format("%s/written.root", dir));
  auto limit = f.Get<TTree>("limit");
  limit->Scan("limit:quantileExpected:iSeed:mh");
  f.Get<TTree>("types")->Scan("o:i8:u8:i16:u16:i32:u32", "", "colsize=11");
  f.Get<TTree>("types")->Scan("i64:u64:f32:f64", "", "colsize=21");
  auto big = f.Get<TTree>("big");
  big->Draw("x>>hx(100, 0, 50000)", "b", "goff");
  auto hx = (TH1 *)gDirectory->Get("hx");
  printf("big: Draw(\"x\", \"b\") selected %.0f entries, mean %.4f\n", hx->GetEntries(), hx->GetMean());
  TFile z(TString::Format("%s/written_zlib.root", dir));
  z.Get<TTree>("limit")->Scan("limit:quantileExpected");
  TFile m(TString::Format("%s/merged.root", dir));
  m.Get<TTree>("limit")->Scan("limit:iToy");
  m.Get<TH1>("bin1/sig")->Print("all");
}
"""


def run(what, command, allowed=()):
    """Run a command; fail on a non-zero exit or on any stderr line not starting with one of `allowed`."""
    p = subprocess.run(command, capture_output=True, text=True)
    print(f"$ {' '.join(command)}\n{p.stdout}", end="")
    other = [line for line in p.stderr.splitlines() if line.strip() and not line.startswith(allowed)]
    if p.returncode != 0 or other:
        sys.exit(f"{what}: exit {p.returncode}, stderr:\n{p.stderr}")
    shown = "".join(f"  {line}\n" for line in p.stderr.splitlines())
    print(f"({what}: exit 0, stderr {'empty' if not shown else 'only:'}\n{shown})\n")


def main():
    if sys.argv[1] == "--pyroot":
        check_pyroot(sys.argv[2])
        return
    directory = os.path.abspath(sys.argv[1])
    merged = os.path.join(directory, "merged.root")
    # -fk keeps the sources' compression setting: with hadd's default (101) it warns that sources and target
    # differ, as it does for any uncompressed file ROOT writes too; its "Info in <hadd>" lines are allowed
    run("hadd", ["hadd", "-fk", merged, os.path.join(directory, "part1.root"), os.path.join(directory, "part2.root")], allowed=("Info in <hadd>",))
    macro = os.path.join(directory, "scan.C")
    with open(macro, "w") as out:
        out.write(SCAN_MACRO)
    run("TTree::Scan and Draw", ["root", "-l", "-b", "-q", f'{macro}("{directory}")'])
    run("PyROOT", [sys.executable, os.path.abspath(__file__), "--pyroot", directory])
    check_uproot(directory)
    print("all checks passed")


if __name__ == "__main__":
    main()
