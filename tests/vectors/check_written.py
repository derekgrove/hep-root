"""Check the files hep_root::write wrote with independent readers: uproot, ROOT (PyROOT and RDataFrame, in a
subprocess whose stderr must stay empty), hadd, TFile::Map, a file opened in update mode, and TTree::Scan /
TTree::Draw in a ROOT macro.

    cargo run --release --example write_vectors -- <dir>
    python tests/vectors/check_written.py <dir>                    # in an environment with ROOT and uproot
    python tests/vectors/check_written.py --without-uproot <dir>   # in an environment with ROOT alone

Every value is compared with what examples/write_vectors.rs and tests/common/content.rs put in: the trees and the
one-dimensional histograms of tests/common/content.rs value by value, and every histogram, profile and graph of
written.root with ROOT's own object of the same content in write_reference.root (next to this script), each file
read by the same reader. The objects of copied.root, which hep-root read from objects.root (next to this script)
and wrote back, are compared with the originals likewise. Exits non-zero on the first mismatch, on any warning
uproot raises, and on any output ROOT or hadd writes to stderr.
"""

import math
import os
import re
import shutil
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
HERE = os.path.dirname(os.path.abspath(__file__))
OBJECTS = os.path.join(HERE, "objects.root")
COPIED = ["h1/c", "h1/s", "h1/i", "h1/l", "h1/f", "h1/d", "flushed"]
# ROOT's file of the content tests/common/content.rs builds (tests/write.rs compares their records byte for byte)
REFERENCE = os.path.join(HERE, "write_reference.root")
# ROOT 6.38.04 on arm64 wrote the reference: its compiler fuses a multiplication into the addition that follows,
# so the sums it computed from the bins of these three histograms differ from this crate's (and from those of a
# ROOT that rounds every operation, as on x86-64) in the last digit; what ROOT derives from them (means, deviations,
# effective entries, correlations) is compared to 1e-14 relative there, everything else exactly
FUSED = {"kinds/th1s", "kinds/th3s", "th3d_var"}
# the histograms whose fEntries tests/common/content.rs sets (the other fEntries are TH1::ResetStats')
ENTRIES_SET = {"th1d_var", "th2d_var"}
# what the conversions do not carry from objects.root (see Histogram::from, Profile::from, Graph::from): the
# functions attached, a graph's histogram, a histogram's buffer, an axis's fFirst and fLast (the auto-binned
# "flushed" has 1 and 4 there, without TAxis::kAxisRange, so nothing ROOT computes depends on them), and the object's
# TObject::fBits (written with kMustCleanup, as ROOT writes an object held by a directory; objects.root's were not)
NOT_CARRIED = {"fFunctions", "fHistogram", "fBuffer", "fBufferSize", "fFirst", "fLast", "@fBits"}
# objects hep-root wrote that ROOT's merge and update are checked on
WRITTEN_KINDS = ("TH1", "TH2", "TH3", "TProfile", "TProfile2D", "TGraph", "TGraphErrors", "TGraphAsymmErrors")

MERGED_HISTOGRAMS = {"bin1/sig": ([0, 3, 6, 0], [0, 3, 3, 0]), "bin1/bkg": ([0, 30, 0.75, 0], None), "bin1/yields": ([0, 3, 9, 0], None)}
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


def uproot_paths(f, kinds):
    """Every key path of a file whose class starts with one of `kinds`, directories walked, sorted."""
    return sorted(k for k, c in f.classnames(recursive=True, cycle=False).items() if c.startswith(kinds))


def arrays(obj):
    """The `TArray` bases of an object (a histogram's contents), its bases' bases walked."""
    for base in getattr(obj, "bases", []):
        if type(base).__name__.startswith("Model_TArray"):
            yield np.asarray(base)
        else:
            yield from arrays(base)


def flat(obj, prefix, out, skip=()):
    """Every member uproot reads of an object, its bases' and its members' too, as (path, value)."""
    import uproot

    if isinstance(obj, uproot.model.Model) and hasattr(obj, "all_members"):
        for k, v in obj.all_members.items():
            if k not in skip:
                flat(v, f"{prefix}.{k}", out, skip)
        for i, array in enumerate(arrays(obj)):
            out[f"{prefix}.fArray{i}"] = array
        if isinstance(obj, (uproot.models.TList.Model_TList, uproot.models.THashList.Model_THashList)):
            for i, item in enumerate(obj):
                flat(item, f"{prefix}[{i}]", out, skip)
        if isinstance(obj, uproot.models.TObjString.Model_TObjString):
            out[prefix + ".fString"] = str(obj)
    elif obj is None or isinstance(obj, (str, bool, int, float, np.number)):
        out[prefix] = obj
    else:
        out[prefix] = np.asarray(obj)


def same_members(what, a, b, tolerant=False, skip=(), doubles=False):
    """Every member uproot reads equal: exactly, or the statistics to 1e-14 relative when `tolerant`; with
    `doubles`, 64-bit integer contents as the doubles hep-root reads them as."""
    x, y = {}, {}
    flat(a, "", x, skip)
    flat(b, "", y, skip)
    if sorted(x) != sorted(y):
        sys.exit(f"MISMATCH {what}: members {sorted(set(x) ^ set(y))}")
    for k in x:
        u, v = x[k], y[k]
        if isinstance(u, np.ndarray) or isinstance(v, np.ndarray):
            u, v = np.asarray(u), np.asarray(v)
            if doubles and u.dtype.kind == "i" and u.dtype.itemsize == 8:
                u, v = u.astype(np.float64), v.astype(np.float64)
            if u.shape != v.shape or not (np.array_equal(u, v, equal_nan=True) if u.dtype.kind != "O" else all(map(str.__eq__, map(str, u), map(str, v)))):
                sys.exit(f"MISMATCH {what}{k}: {u.tolist()} != {v.tolist()}")
        elif tolerant and k.split(".")[-1] in ("fEntries", "fTsumw", "fTsumw2", "fTsumwx", "fTsumwx2", "fTsumwy", "fTsumwy2", "fTsumwxy", "fTsumwz", "fTsumwz2", "fTsumwxz", "fTsumwyz"):
            if not math.isclose(u, v, rel_tol=1e-14, abs_tol=1e-300):
                sys.exit(f"MISMATCH {what}{k}: {u!r} != {v!r}")
        elif u != v and not (isinstance(u, float) and math.isnan(u) and math.isnan(v)):
            sys.exit(f"MISMATCH {what}{k}: {u!r} != {v!r}")
    return len(x)


def check_uproot(directory):
    import uproot

    warnings.simplefilter("error")
    for name in ("written.root", "written_zlib.root", "written_lz4.root", "written_zstd.root"):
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
        reference = uproot.open(REFERENCE)
        paths = uproot_paths(reference, WRITTEN_KINDS)
        members = sum(same_members(f"uproot {name}:{p}", f[p], reference[p], tolerant=p in FUSED) for p in paths)
        print(f"uproot: {name}: {len(paths)} histograms, profiles and graphs, {members} members, equal to ROOT's write_reference.root")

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
    paths = uproot_paths(copy, WRITTEN_KINDS)
    if paths != [p for p in uproot_paths(original, WRITTEN_KINDS) if p != "buffered"] or len(paths) != 45:
        sys.exit(f"MISMATCH uproot copied.root: {paths}")
    # the TH1L count of 2^53 + 1 was read (and written) as the double 2^53
    members = sum(same_members(f"uproot copied.root:{p}", copy[p], original[p], skip=NOT_CARRIED, doubles=True) for p in paths)
    print(f"uproot: copied.root: {len(paths)} histograms, profiles and graphs of objects.root, {members} members equal (all but {sorted(NOT_CARRIED)})")
    for path in COPIED:
        o, c = original[path], copy[path]
        what = f"uproot copied.root:{path}"
        if c.classname != o.classname or c.member("fName") != o.member("fName") or c.member("fTitle") != o.member("fTitle"):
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
    if [l for l in merged["bin1/yields"].axis().labels()] != ["ee", "mumu"]:
        sys.exit("MISMATCH uproot merged.root:bin1/yields labels")
    same("uproot merged.root:bin1/sig2d", merged["bin1/sig2d"].values(), [[3, 9], [6, 12]])
    same("uproot merged.root:bin1/prof", merged["bin1/prof"].values(), [1.5, 3])
    print("uproot: merged.root (hadd of part1 and part2): histograms and profiles summed, labels kept, limit trees concatenated")

    updated = uproot.open(os.path.join(directory, "updated.root"))
    reference = uproot.open(REFERENCE)
    paths = uproot_paths(reference, WRITTEN_KINDS)
    for p in paths:
        same_members(f"uproot updated.root:{p}", updated[p + ";1"], reference[p], tolerant=p in FUSED)
    same("uproot updated.root:added/h", updated["added/h"].values(), [[1, 0], [0, 0]])
    same("uproot updated.root:th2f;2", updated["th2f;2"].values(flow=True)[1, 1], 0.5 + 1 + 2)
    print(f"uproot: updated.root: the {len(paths)} objects as written, and what ROOT added in update mode")

    check_uproot_v05(directory)


def check_uproot_v05(directory):
    import awkward as ak
    import uproot

    # rich_v05.root: streaming multi-basket tree (11 rich branches), TParameter, TObjString, RNTuple
    rich = uproot.open(os.path.join(directory, "rich_v05.root"))
    ev = rich["events"]
    if ev.num_entries != 120:
        sys.exit(f"MISMATCH uproot rich_v05.root:events entries={ev.num_entries}")
    arrs = ev.arrays(library="ak")
    for i in range(120):
        assert int(arrs["run"][i]) == 1000 + i // 20
        assert int(arrs["nJet"][i]) == i % 5
        assert [float(x) for x in ak.to_list(arrs["Jet_pt"][i])] == [float(np.float32(10.0 + i + 0.5 * j)) for j in range(i % 5)]
        assert ak.to_list(arrs["vtx"][i]) == [i * 0.1, i * 0.2, i * 0.3]
        assert [float(x) for x in ak.to_list(arrs["vec_f32"][i])] == [float(np.float32(i + 0.25 * j)) for j in range(i % 4)]
        assert ak.to_list(arrs["vec_i32"][i]) == [-i + j for j in range(i % 3)]
        assert ak.to_list(arrs["vec_bool"][i]) == [(i + j) % 2 == 0 for j in range(i % 4)]
        assert ak.to_list(arrs["vec_u64"][i]) == [i * 1_000_000_000 + j for j in range(i % 3)]
        assert str(arrs["s_std"][i]) == ("" if i % 7 == 0 else f"evt_{i}")
        assert str(arrs["s_tstr"][i]) == ("T" * 300 if i == 5 else f"tag_{i}")
        assert ak.to_list(arrs["vs_std"][i]) == [f"s{i}_{j}" for j in range(i % 4)]
    assert float(rich["lumi"].member("fVal")) == 138.25
    assert int(rich["era"].member("fVal")) == 2024
    assert bool(rich["is_mc"].member("fVal")) is True
    assert str(rich["meta_str"]) == "hep-root v0.5.0"
    nt = rich["nt"].arrays(library="ak")
    assert len(nt) == 30
    for i in range(30):
        assert int(nt["id"][i]) == i - 15
        assert float(nt["pt"][i]) == float(np.float32(20.0 + i * 0.5))
        assert str(nt["label"][i]) == ("" if i % 5 == 0 else f"nt_{i}")
        assert ak.to_list(nt["weights"][i]) == [i + 0.5 * j for j in range(i % 4)]
        assert ak.to_list(nt["nested"][i]) == [[i * 10 + j * 3 + k for k in range(j + 1)] for j in range(i % 3)]
        assert ak.to_list(nt["opt"][i]) == (i * 1.25 if i % 2 == 1 else None)
        assert [float(x) for x in ak.to_list(nt["arr"][i])] == [float(np.float32(i)), float(np.float32(i + 0.25)), float(np.float32(-i))]
        rec = ak.to_list(nt["rec"][i])
        assert rec == {"x": i * 0.5, "tag": f"r_{i}"}
    print("uproot: rich_v05.root: 11-branch multi-basket TTree (120 entries), TParameter, TObjString, and 8-field RNTuple (30 entries) all match")

    # large64.root: 64-bit TFile
    l64 = uproot.open(os.path.join(directory, "large64.root"))
    same("uproot large64.root:h64", l64["h64"].values(), [1, 2, 3, 4])
    same("uproot large64.root:sub64/hs", l64["sub64/hs"].values(), [10, 20, 30, 40])
    t64 = l64["t64"].arrays(library="ak")
    assert ak.to_list(t64["i"]) == [i * 1_000_000_000 for i in range(100)]
    assert ak.to_list(t64["s"]) == [f"row_{i}" for i in range(100)]
    nt64 = l64["nt64"].arrays(library="ak")
    assert ak.to_list(nt64["x"]) == [i * 1.5 for i in range(20)]
    print("uproot: large64.root: 64-bit TFile histograms, subdir, TTree, and RNTuple all match")

    # updated_by_hep_root.root: FileUpdater UPDATE mode
    hupd = uproot.open(os.path.join(directory, "updated_by_hep_root.root"))
    reference = uproot.open(REFERENCE)
    paths = uproot_paths(reference, WRITTEN_KINDS)
    for p in paths:
        same_members(f"uproot updated_by_hep_root.root:{p}", hupd[p + ";1"], reference[p], tolerant=p in FUSED)
    same("uproot updated_by_hep_root.root:hep_added/h_new", hupd["hep_added/h_new"].values(), [7, 9])
    assert float(hupd["hep_added/scale"].member("fVal")) == 2.5
    same("uproot updated_by_hep_root.root:th2f;2", hupd["th2f;2"].values(), [[11, 13], [12, 14]])
    nt_added = hupd["nt_added"].arrays(library="ak")
    assert ak.to_list(nt_added["k"]) == [i * 10 for i in range(10)]
    assert ak.to_list(nt_added["s"]) == [f"u_{i}" for i in range(10)]
    print(f"uproot: updated_by_hep_root.root: all {len(paths)} original objects untouched plus FileUpdater subdir, cycle 2, TParameter, and RNTuple")


def root_paths(d, prefix=""):
    """Every key path of a ROOT directory (highest cycles), directories walked, with its class."""
    out = []
    for key in d.GetListOfKeys():
        path = prefix + key.GetName()
        if key.GetClassName().startswith("TDirectory"):
            out += root_paths(d.Get(key.GetName()), path + "/")
        elif not any(p == path for p, _ in out):
            out.append((path, key.GetClassName()))
    return out


def root_facts(o):
    """What ROOT says about a histogram, profile or graph: (fact, value, tolerant) triples, tolerant for what is
    derived from the stored statistics."""
    import ROOT

    facts = [("class", o.ClassName(), False), ("name", o.GetName(), False), ("title", o.GetTitle(), False)]
    if o.InheritsFrom("TGraph"):
        n = o.GetN()
        facts += [("points", n, False), ("minimum and maximum", (o.GetMinimum(), o.GetMaximum()), False)]
        for i in range(n):
            point = (o.GetPointX(i), o.GetPointY(i), o.GetErrorXlow(i), o.GetErrorXhigh(i), o.GetErrorYlow(i), o.GetErrorYhigh(i))
            facts.append((f"point {i}", point, False))
        return facts
    d = o.GetDimension()
    for k, a in enumerate([o.GetXaxis(), o.GetYaxis(), o.GetZaxis()]):
        n = a.GetNbins()
        labels = [(s.GetUniqueID(), s.GetName()) for s in a.GetLabels()] if a.GetLabels() else []
        facts.append((f"axis {k}", (n, a.GetTitle(), bool(a.IsAlphanumeric()), bool(a.CanExtend()), labels), False))
        facts.append((f"axis {k} edges", [a.GetBinLowEdge(i) for i in range(1, n + 2)], False))
    cells = range(o.GetNcells())
    facts += [("contents", [o.GetBinContent(i) for i in cells], False), ("errors", [o.GetBinError(i) for i in cells], False)]
    facts += [("fSumw2", o.GetSumw2N(), False), ("bin error option", int(o.GetBinErrorOption()), False), ("entries", o.GetEntries(), False)]
    profile = o.InheritsFrom("TProfile") or o.InheritsFrom("TProfile2D")
    if profile:
        facts += [("bin entries", [o.GetBinEntries(i) for i in cells], False), ("bin effective entries", [o.GetBinEffectiveEntries(i) for i in cells], False)]
        facts.append(("error option", o.GetErrorOption(), False))
    stats = np.zeros(13)
    o.GetStats(stats)
    facts.append(("statistics", stats.tolist(), True))
    facts.append(("effective entries", o.GetEffectiveEntries(), True))
    for axis in range(1, d + 1 + profile):
        facts.append((f"mean and deviation {axis}", (o.GetMean(axis), o.GetStdDev(axis), o.GetMeanError(axis)), True))
    for i, j in [(1, 2), (1, 3), (2, 3)][: {1: 0, 2: 1, 3: 3}[d]]:
        facts.append((f"correlation and covariance {i}{j}", (o.GetCorrelationFactor(i, j), o.GetCovariance(i, j)), True))
    return facts


def same_facts(what, a, b, tolerant=False):
    """The facts of two objects equal; those derived from statistics to 1e-14 relative when `tolerant`. Returns
    how many values were compared."""
    fa, fb = root_facts(a), root_facts(b)
    if [f[0] for f in fa] != [f[0] for f in fb]:
        sys.exit(f"MISMATCH {what}: facts {[f[0] for f in fa]} != {[f[0] for f in fb]}")
    n = 0
    for (fact, x, derived), (_, y, _) in zip(fa, fb):
        if isinstance(x, str) or (isinstance(x, tuple) and any(isinstance(v, (str, list)) for v in x)):
            if x != y:
                sys.exit(f"MISMATCH {what} {fact}: {x!r} != {y!r}")
            n += 1
            continue
        u, v = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        ok = np.allclose(u, v, rtol=1e-14, atol=0, equal_nan=True) if (derived and tolerant) else np.array_equal(u, v, equal_nan=True)
        if u.shape != v.shape or not ok:
            sys.exit(f"MISMATCH {what} {fact}: {u.tolist()} != {v.tolist()}")
        n += u.size
    return n


def reset_stats_equal(what, h, tolerant, entries=True):
    """The statistics stored with a histogram or profile equal those TH1::ResetStats computes from its bins, and
    so does fEntries unless it was set (`entries` false)."""
    stored, recomputed = np.zeros(13), np.zeros(13)
    h.GetStats(stored)
    c = h.Clone(h.GetName() + "_reset")
    c.ResetStats()
    c.GetStats(recomputed)
    if entries:
        stored, recomputed = np.append(stored, h.GetEntries()), np.append(recomputed, c.GetEntries())
    if not (np.allclose(stored, recomputed, rtol=1e-14, atol=0) if tolerant else np.array_equal(stored, recomputed)):
        sys.exit(f"MISMATCH {what}: stored statistics {stored.tolist()}, TH1::ResetStats {recomputed.tolist()}")


def check_pyroot(directory):
    """Run in a subprocess: everything ROOT says lands on stderr, which must stay empty."""
    import ROOT

    ROOT.gROOT.SetBatch(True)
    for name in ("written.root", "written_zlib.root", "written_lz4.root", "written_zstd.root"):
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
            # PyROOT's AsNumpy cannot hand over a Char_t column, and ROOT 6.34's hands a UChar_t column over as bools
            # (for ROOT's own files too): read them as ints
            df = ROOT.RDataFrame(t)
            read = {b: (b + "_as_int" if w.dtype in (np.int8, np.uint8) else b) for b, w in columns.items()}
            for branch, as_int in read.items():
                if as_int != branch:
                    df = df.Define(as_int, f"(int){branch}")
            arrays = df.AsNumpy(list(read.values()))
            for branch, want in columns.items():
                got = np.asarray(arrays[read[branch]])
                if got.dtype == object:
                    # ROOT 6.34's AsNumpy hands a bool column over as Python objects
                    got = got.astype(want.dtype)
                if read[branch] != branch:
                    got = got.astype(want.dtype)
                if not np.array_equal(got.astype(want.dtype), want) or got.dtype.itemsize != want.dtype.itemsize:
                    sys.exit(f"MISMATCH ROOT {name}:{tree}/{branch}: {got.dtype} {got[:5]} want {want[:5]}")
        print(f"ROOT {ROOT.gROOT.GetVersion()}: {name}: {len(HISTOGRAMS)} histograms and {len(TREES)} trees, every value as written; stored statistics equal TH1::ResetStats")
        reference = ROOT.TFile.Open(REFERENCE)
        objects = [(p, c) for p, c in root_paths(reference) if c.startswith(WRITTEN_KINDS)]
        values, reset = 0, 0
        for path, cls in objects:
            ours, theirs = f.Get(path), reference.Get(path)
            values += same_facts(f"ROOT {name}:{path}", ours, theirs, tolerant=path in FUSED)
            # ROOT 6.34's TH1::ResetStats of a TH1L, TH2L or TH3L whose counts reach 2^62 computes other sums than
            # 6.38's, for ROOT's own write_reference.root too (fTsumw -1 for -2^62 + 2^62 + 0): not compared there
            l_kind_on_634 = cls.endswith("L") and ROOT.gROOT.GetVersionInt() < 63600
            if not cls.startswith("TGraph") and not l_kind_on_634:
                reset_stats_equal(f"ROOT {name}:{path}", ours, tolerant=path in FUSED, entries=path not in ENTRIES_SET)
                reset += 1
        print(f"ROOT: {name}: {len(objects)} histograms, profiles and graphs, {values} values (contents, errors, labels, titles, points, entries, statistics, means, deviations, correlations, covariances) equal to ROOT's write_reference.root; the stored statistics of {reset} equal TH1::ResetStats")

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
    copied = sorted(root_paths(copy))
    if [p for p, _ in copied] != sorted(p for p, c in root_paths(original) if c.startswith(WRITTEN_KINDS) and p != "buffered") or len(copied) != 45:
        sys.exit(f"MISMATCH ROOT copied.root: {copied}")
    values = sum(same_facts(f"ROOT copied.root:{p}", copy.Get(p), original.Get(p)) for p, _ in copied)
    print(f"ROOT: copied.root: {len(copied)} histograms, profiles and graphs read from objects.root and written back, {values} values as in the original")
    for path in COPIED:
        o, c = original.Get(path), copy.Get(path)
        what = f"ROOT copied.root:{path}"
        n = o.GetNbinsX()
        if c.ClassName() != o.ClassName() or c.GetName() != o.GetName() or c.GetTitle() != o.GetTitle() or c.GetNbinsX() != n:
            sys.exit(f"MISMATCH {what}: {c.ClassName()} {c.GetName()!r} {c.GetTitle()!r} {c.GetNbinsX()} bins")
        cells = range(n + 2)
        same(what + " contents", [c.GetBinContent(i) for i in cells], [o.GetBinContent(i) for i in cells])
        if c.GetSumw2N() != o.GetSumw2N() or int(c.GetBinErrorOption()) != int(o.GetBinErrorOption()):
            sys.exit(f"MISMATCH {what}: fSumw2 of {c.GetSumw2N()}, bin error option {int(c.GetBinErrorOption())}")
        # GetBinError and the Poisson intervals depend on fSumw2, the bin error option and the statistics (ROOT warns
        # about an interval for a negative content, and switches the histogram to normal errors: not asked for; on
        # x86-64 TH1::GetBinErrorLow also casts content to 32-bit Int_t, turning h1/l's 2^53 bin into INT_MIN < 0)
        same(what + " errors", [c.GetBinError(i) for i in cells], [o.GetBinError(i) for i in cells])
        counts = [i for i in cells if 0 <= o.GetBinContent(i) < 2**31]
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
    yields = merged.Get("bin1/yields")
    if [yields.GetXaxis().GetBinLabel(i) for i in (1, 2)] != ["ee", "mumu"]:
        sys.exit("MISMATCH ROOT merged.root:bin1/yields labels")
    sig2d, prof, g = merged.Get("bin1/sig2d"), merged.Get("bin1/prof"), merged.Get("bin1/g")
    same("ROOT merged.root:bin1/sig2d", [sig2d.GetBinContent(i, j) for j in (1, 2) for i in (1, 2)], [3, 6, 9, 12])
    same("ROOT merged.root:bin1/prof", [prof.GetBinContent(i) for i in (1, 2)] + [prof.GetBinEntries(i) for i in (1, 2)], [1.5, 3, 2, 2])
    same("ROOT merged.root:bin1/g", [(g.GetPointX(i), g.GetPointY(i)) for i in range(g.GetN())], [(1, 10), (2, 20)])
    print("ROOT: merged.root: histograms, profiles and graphs merged, labels kept, limit trees concatenated")

    updated = ROOT.TFile.Open(os.path.join(directory, "updated.root"))
    reference = ROOT.TFile.Open(REFERENCE)
    objects = [(p, c) for p, c in root_paths(reference) if c.startswith(WRITTEN_KINDS)]
    for path, _ in objects:
        same_facts(f"ROOT updated.root:{path}", updated.Get(path + ";1"), reference.Get(path), tolerant=path in FUSED)
    same("ROOT updated.root:added/h", updated.Get("added/h").GetBinContent(1, 1), 1)
    same("ROOT updated.root:th2f;2", updated.Get("th2f;2").GetBinContent(1, 1), 0.5 + 1 + 2)
    print(f"ROOT: updated.root: the {len(objects)} objects as written, and what ROOT added in update mode")

    check_pyroot_v05(directory)


def check_pyroot_v05(directory):
    import ROOT

    has_rntuple_v1 = ROOT.gROOT.GetVersionInt() >= 63600

    # rich_v05.root
    rich_path = os.path.join(directory, "rich_v05.root")
    rich = ROOT.TFile.Open(rich_path)
    if not rich or rich.IsZombie():
        sys.exit("ROOT cannot open rich_v05.root")
    ev = rich.Get("events")
    if ev.GetEntries() != 120:
        sys.exit(f"MISMATCH ROOT rich_v05.root:events entries={ev.GetEntries()}")
    for i in range(120):
        ev.GetEntry(i)
        assert int(ev.run) == 1000 + i // 20
        assert int(ev.nJet) == i % 5
        assert [float(ev.Jet_pt[j]) for j in range(i % 5)] == [float(np.float32(10.0 + i + 0.5 * j)) for j in range(i % 5)]
        assert [float(ev.vtx[j]) for j in range(3)] == [i * 0.1, i * 0.2, i * 0.3]
        assert [float(x) for x in ev.vec_f32] == [float(np.float32(i + 0.25 * j)) for j in range(i % 4)]
        assert [int(x) for x in ev.vec_i32] == [-i + j for j in range(i % 3)]
        assert [bool(x) for x in ev.vec_bool] == [(i + j) % 2 == 0 for j in range(i % 4)]
        assert [int(x) for x in ev.vec_u64] == [i * 1_000_000_000 + j for j in range(i % 3)]
        assert str(ev.s_std) == ("" if i % 7 == 0 else f"evt_{i}")
        assert str(ev.s_tstr) == ("T" * 300 if i == 5 else f"tag_{i}")
        assert [str(x) for x in ev.vs_std] == [f"s{i}_{j}" for j in range(i % 4)]
    # TEfficiency round-trip vs objects.root + constructed TEfficiency
    orig_objs = ROOT.TFile.Open(OBJECTS)
    orig_eff = orig_objs.Get("eff/e1")
    copy_eff = rich.Get("eff_copy")
    for b in range(orig_eff.GetTotalHistogram().GetNbinsX() + 2):
        same(f"ROOT rich_v05:eff_copy bin {b}", [copy_eff.GetEfficiency(b), copy_eff.GetEfficiencyErrorLow(b), copy_eff.GetEfficiencyErrorUp(b)], [orig_eff.GetEfficiency(b), orig_eff.GetEfficiencyErrorLow(b), orig_eff.GetEfficiencyErrorUp(b)])
    made_eff = rich.Get("eff_made")
    same("ROOT rich_v05:eff_made", [made_eff.GetEfficiency(1), made_eff.GetEfficiency(2), made_eff.GetEfficiency(3)], [0.5, 0.8, 0.9])
    assert rich.Get("lumi").GetVal() == 138.25
    assert rich.Get("era").GetVal() == 2024
    assert bool(rich.Get("is_mc").GetVal()) is True
    assert str(rich.Get("meta_str").GetString()) == "hep-root v0.5.0"
    if has_rntuple_v1:
        reader = ROOT.RNTupleReader.Open("nt", rich_path)
        assert reader.GetNEntries() == 30
        v_id = reader.GetView["std::int32_t"]("id")
        v_pt = reader.GetView["float"]("pt")
        v_label = reader.GetView["std::string"]("label")
        v_w = reader.GetView["std::vector<double>"]("weights")
        v_n = reader.GetView["std::vector<std::vector<std::int32_t>>"]("nested")
        v_opt = reader.GetView["std::optional<double>"]("opt")
        v_arr = reader.GetView["std::array<float, 3>"]("arr")
        for i in range(30):
            assert int(v_id(i)) == i - 15
            assert float(v_pt(i)) == float(np.float32(20.0 + i * 0.5))
            assert str(v_label(i)) == ("" if i % 5 == 0 else f"nt_{i}")
            assert [float(x) for x in v_w(i)] == [i + 0.5 * j for j in range(i % 4)]
            assert [[int(y) for y in sub] for sub in v_n(i)] == [[i * 10 + j * 3 + k for k in range(j + 1)] for j in range(i % 3)]
            assert bool(v_opt(i)) == (i % 2 == 1)
            if i % 2 == 1:
                assert float(v_opt(i).value()) == i * 1.25
            assert [float(x) for x in v_arr(i)] == [float(np.float32(i)), float(np.float32(i + 0.25)), float(np.float32(-i))]
        del v_id, v_pt, v_label, v_w, v_n, v_opt, v_arr
        del reader
    print(f"ROOT: rich_v05.root: 11-branch multi-basket TTree (120 entries), TEfficiency (round-tripped + constructed), TParameter, TObjString{', and RNTuple (30 entries)' if has_rntuple_v1 else ''}")

    # large64.root
    l64_path = os.path.join(directory, "large64.root")
    l64 = ROOT.TFile.Open(l64_path)
    if not l64 or l64.IsZombie() or l64.GetVersion() < 1_000_000:
        sys.exit(f"ROOT large64.root invalid or not 64-bit: version={l64.GetVersion() if l64 else None}")
    same("ROOT large64:h64", [l64.Get("h64").GetBinContent(i) for i in range(1, 5)], [1, 2, 3, 4])
    same("ROOT large64:sub64/hs", [l64.Get("sub64/hs").GetBinContent(i) for i in range(1, 5)], [10, 20, 30, 40])
    t64 = l64.Get("t64")
    assert t64.GetEntries() == 100
    for i in (0, 50, 99):
        t64.GetEntry(i)
        assert int(t64.i) == i * 1_000_000_000 and str(t64.s) == f"row_{i}"
    if has_rntuple_v1:
        r64 = ROOT.RNTupleReader.Open("nt64", l64_path)
        assert r64.GetNEntries() == 20
        vx = r64.GetView["double"]("x")
        assert [float(vx(i)) for i in range(20)] == [i * 1.5 for i in range(20)]
        del vx, r64
    print(f"ROOT: large64.root: 64-bit TFile (version {l64.GetVersion()}) histograms, subdir, TTree{', and RNTuple' if has_rntuple_v1 else ''} all match")

    # updated_by_hep_root.root
    hupd_path = os.path.join(directory, "updated_by_hep_root.root")
    hupd = ROOT.TFile.Open(hupd_path)
    reference = ROOT.TFile.Open(REFERENCE)
    objects = [(p, c) for p, c in root_paths(reference) if c.startswith(WRITTEN_KINDS)]
    for path, _ in objects:
        same_facts(f"ROOT updated_by_hep_root.root:{path}", hupd.Get(path + ";1"), reference.Get(path), tolerant=path in FUSED)
    same("ROOT updated_by_hep_root:hep_added/h_new", [hupd.Get("hep_added/h_new").GetBinContent(1), hupd.Get("hep_added/h_new").GetBinContent(2)], [7, 9])
    assert hupd.Get("hep_added/scale").GetVal() == 2.5
    same("ROOT updated_by_hep_root:th2f;2", [hupd.Get("th2f;2").GetBinContent(1, 1), hupd.Get("th2f;2").GetBinContent(2, 2)], [11, 14])
    same("ROOT updated_by_hep_root:th2f (bare GetKey cycle)", hupd.GetKey("th2f").GetCycle(), 2)
    same("ROOT updated_by_hep_root:th2f (bare Get)", [hupd.Get("th2f").GetBinContent(1, 1), hupd.Get("th2f").GetBinContent(2, 2)], [11, 14])
    same("ROOT updated_by_hep_root:eff_added", [hupd.Get("eff_added").GetEfficiency(1), hupd.Get("eff_added").GetEfficiency(2)], [0.6, 0.5])
    if has_rntuple_v1:
        rupd = ROOT.RNTupleReader.Open("nt_added", hupd_path)
        assert rupd.GetNEntries() == 10
        vk, vs = rupd.GetView["std::int32_t"]("k"), rupd.GetView["std::string"]("s")
        for i in range(10):
            assert int(vk(i)) == i * 10 and str(vs(i)) == f"u_{i}"
        del vk, vs, rupd
    print(f"ROOT: updated_by_hep_root.root: all {len(objects)} original objects untouched plus FileUpdater subdir, cycle 2, TEfficiency, TParameter{', and RNTuple' if has_rntuple_v1 else ''}")


UPDATE_MACRO = r"""
void update(const char *path) {
  TH1::AddDirectory(false);
  TFile f(path, "UPDATE");
  TDirectory *added = f.mkdir("added");
  added->cd();
  TH2D h("h", "added in update mode", 2, 0, 2, 2, 0, 2);
  h.Fill(0.5, 0.5);
  h.Write();
  double x[2] = {1, 2}, y[2] = {3, 4};
  TGraph g(2, x, y);
  g.Write("g");
  f.cd();
  TH2F *th2f = f.Get<TH2F>("th2f");
  th2f->Fill(0.5, -0.5, 2);
  th2f->Write();
  f.Close();
}
"""

MAP_MACRO = r"""
void file_map(const char *path) {
  TFile f(path);
  f.Map();
}
"""


def check_map(directory, names, updated=()):
    """TFile::Map of each file: one record after another from byte 100 to the end, no gap, no overlap; in a file
    ROOT updated (`updated`), no overlap, and gaps only where ROOT freed the records it replaced."""
    macro = os.path.join(directory, "file_map.C")
    with open(macro, "w") as out:
        out.write(MAP_MACRO)
    for name in names + list(updated):
        p = subprocess.run(["root", "-l", "-b", "-q", f'{macro}("{os.path.join(directory, name)}")'], capture_output=True, text=True)
        if p.returncode != 0 or p.stderr.strip():
            sys.exit(f"TFile::Map {name}: exit {p.returncode}, stderr:\n{p.stderr}")
        records = [(int(a), int(n)) for a, n in re.findall(r"At:(\d+)\s+N=(\d+)", p.stdout)]
        gaps = [(int(a), -int(n)) for a, n in re.findall(r"Address = (\d+)\s+Nbytes = (-?\d+)\s+=+G A P", p.stdout)]
        if not records or records[0][0] != 100 or records[-1][1] != 1 or (gaps and name not in updated):
            sys.exit(f"MISMATCH TFile::Map {name}:\n{p.stdout[:2000]}")
        pieces = sorted(records + gaps)
        for (a, n), (b, _) in zip(pieces, pieces[1:]):
            if a + n != b:
                sys.exit(f"MISMATCH TFile::Map {name}: the record at {a} of {n} bytes is followed by one at {b}")
        print(f"TFile::Map {name}: {len(records) - 1} records from byte 100 to {records[-1][0]}, no overlap, {len(gaps)} gaps ({sum(n for _, n in gaps)} bytes)")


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
    with_uproot = sys.argv[1] != "--without-uproot"
    directory = os.path.abspath(sys.argv[-1])
    merged = os.path.join(directory, "merged.root")
    # -fk keeps the sources' compression setting: with hadd's default (101) it warns that sources and target
    # differ, as it does for any uncompressed file ROOT writes too; its "Info in <hadd>" lines are allowed
    run("hadd", ["hadd", "-fk", merged, os.path.join(directory, "part1.root"), os.path.join(directory, "part2.root")], allowed=("Info in <hadd>",))
    updated = os.path.join(directory, "updated.root")
    shutil.copyfile(os.path.join(directory, "written.root"), updated)
    update = os.path.join(directory, "update.C")
    with open(update, "w") as out:
        out.write(UPDATE_MACRO)
    run("update mode", ["root", "-l", "-b", "-q", f'{update}("{updated}")'])
    check_map(
        directory,
        [
            "written.root",
            "written_zlib.root",
            "written_lz4.root",
            "written_zstd.root",
            "blocks_zlib.root",
            "part1.root",
            "part2.root",
            "many.root",
            "copied.root",
            "merged.root",
            "rich_v05.root",
            "large64.root",
        ],
        updated=["updated.root", "updated_by_hep_root.root"],
    )
    macro = os.path.join(directory, "scan.C")
    with open(macro, "w") as out:
        out.write(SCAN_MACRO)
    run("TTree::Scan and Draw", ["root", "-l", "-b", "-q", f'{macro}("{directory}")'])
    run("PyROOT", [sys.executable, os.path.abspath(__file__), "--pyroot", directory])
    if with_uproot:
        check_uproot(directory)
    print("all checks passed" + ("" if with_uproot else " (uproot not run)"))


if __name__ == "__main__":
    main()
