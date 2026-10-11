"""Write the uproot-made ntuple fixtures of tests/ntuples.rs, then print, read back with uproot, the values, types,
counts and signatures those tests expect from every ntuple fixture (also the ROOT-made ones of make_root_fixtures.C and
make_split_objects.C) and from the local reference ntuples, the 2018A NANOAOD cut and the KUAnalysis files when they
are present.

    python3 make_ntuple_fixtures.py            # write uproot_flat.root, two_trees.root, rntuple.root, then print
    python3 make_ntuple_fixtures.py --print    # only print

Needs uproot 5.6 (it writes TTrees for `file[name] = ...`; 5.7 writes RNTuples there, so trees are made with
`mktree` here) and awkward.

- uproot_flat.root: `analysis` (5 entries: NanoAOD-style counters and jagged arrays, a bare jagged float64, scalars of
  several widths, an event number stored as double, a fixed `pv[3]`), `ntuple/Events` (4 entries in a TDirectory, run
  as int32 and luminosityBlock/event as integral doubles), `deep/a/b/t` (3 directories down: listed),
  `deep/a/b/c/hidden` (4 down: past the listing's depth) and `other`.
- two_trees.root: trees `a` and `b` that both hold `x` (a/x = 1, 2, 3; b/x = 100, 200, 300).
- rntuple.root: only an RNTuple `Events` (uproot's `mkrntuple`).
"""
import collections
import hashlib
import os
import re
import sys

import awkward as ak
import numpy as np
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.path.join(os.environ.get("SAGITTA_WORK", os.path.expanduser("~/sagitta-data")), "reference/custom-ntuples")
KU = os.path.expanduser("~/data/local_samples/MET_Run2018_v9/MET_Run2018A-UL2018_MiniAODv2_NanoAODv9-v2_Summer20UL18_106X_Data_Summer20UL18_106X.root")
KU_2018B = KU.replace("Run2018A", "Run2018B")
NANOAOD = os.path.join(os.environ.get("SAGITTA_WORK", os.path.expanduser("~/sagitta-data")), "reference/data-2018A-singlemuon-316877-368/NANOAOD.root")


def tree(directory, name, data):
    """A TTree (never an RNTuple) from a dict of arrays; records become a counter plus `<name>_<field>` branches."""
    directory.mktree(name, data)


def write():
    for name in ["uproot_flat.root", "two_trees.root", "rntuple.root"]:
        # uproot.recreate does not shrink an existing file.
        if os.path.exists(os.path.join(HERE, name)):
            os.remove(os.path.join(HERE, name))
    events = np.array([553334949, 553014481, 553578496, 553205951, 553313218], np.uint64)
    jets = ak.Array([[65.3125, 19.96875, 16.421875], [51.75, 49.3125, 31.90625, 21.078125], [37.03125, 34.03125, 33.40625], [], [120.5]])
    counts = ak.num(jets)
    with uproot.recreate(os.path.join(HERE, "uproot_flat.root")) as f:
        tree(f, "analysis", {
            "run": np.full(5, 316877, np.uint32),
            "luminosityBlock": np.full(5, 368, np.uint32),
            "event": events,
            "event_d": events.astype(np.float64),
            "weight": np.array([1.0, 0.5, 2.25, 1.0, 0.75]),
            "nPV": np.array([30, 25, 41, 0, 7], np.int16),
            "q8": np.array([-1, 0, 1, -128, 127], np.int8),
            "isGood": np.array([True, False, True, True, False]),
            "pv": np.array([[0.01, 0.02, 1.5]] * 5, np.float32),
            "Jet": ak.zip({"pt": ak.values_astype(jets, np.float32),
                           "eta": ak.values_astype(ak.unflatten(np.linspace(-2.0, 2.0, int(ak.sum(counts))), counts), np.float32)}),
            "Muon": ak.zip({"charge": ak.values_astype(ak.Array([[-1], [], [1, -1], [], [1]]), np.int32),
                            "tight": ak.Array([[True], [], [False, True], [], [False]])}),
            "mu_pt": ak.Array([[30.5], [], [25.25, 10.125], [], [7.0]]),
        })
        tree(f, "ntuple/Events", {
            "run": np.full(4, 316877, np.int32),
            "luminosityBlock": np.array([368.0, 368.0, 369.0, 369.0]),
            "event": np.array([10.0, 11.0, 12.0, 13.0]),
            "Jet": ak.zip({"pt": ak.values_astype(ak.Array([[40.0], [], [41.5, 20.25], [60.0]]), np.float32)}),
        })
        tree(f, "deep/a/b/t", {"y": np.array([1.0, 2.0])})
        tree(f, "deep/a/b/c/hidden", {"z": np.array([1.0])})
        tree(f, "other", {"x": np.arange(3.0)})
    with uproot.recreate(os.path.join(HERE, "two_trees.root")) as f:
        tree(f, "a", {"x": np.array([1.0, 2.0, 3.0])})
        tree(f, "b", {"x": np.array([100.0, 200.0, 300.0])})
    with uproot.recreate(os.path.join(HERE, "rntuple.root")) as f:
        f.mkrntuple("Events", ak.Array({"run": np.array([316877, 316877], np.int32), "Jet_pt": [[1.0, 2.0], [3.0]]}))
    for name in ["uproot_flat.root", "two_trees.root", "rntuple.root"]:
        print(name, os.path.getsize(os.path.join(HERE, name)), "bytes")


def show(path, tree_path, branches, stop=None):
    if not os.path.exists(path):
        print(f"{path}: absent")
        return
    t = uproot.open(path)[tree_path]
    print(f"{os.path.basename(path)} {tree_path}: {t.num_entries} entries, {len(t.branches)} top-level branches")
    for name in branches:
        print(f"  {name} ({t[name].typename}): {t[name].array(entry_stop=stop, library='ak').tolist()}")


# uproot's type names of basic types, as the Rust inventory spells them.
BASIC = {"bool": "bool", "int8_t": "int8", "uint8_t": "uint8", "int16_t": "int16", "uint16_t": "uint16", "int32_t": "int32",
         "uint32_t": "uint32", "int64_t": "int64", "uint64_t": "uint64", "float": "float", "double": "double"}


def inventory_type(branch):
    """A flat branch's type as `columns::inventory` names it: `float`, `float[3]`, `float[nJet]`, `vector<int32>`; a
    branch it cannot read by its ROOT class name (`vector<vector<float> >`, `string`)."""
    name = branch.typename
    vector = re.fullmatch(r"std::vector<(\w+)>", name)
    if vector and vector.group(1) in BASIC:
        return f"vector<{BASIC[vector.group(1)]}>"
    array = re.fullmatch(r"(\w+)\[(\d*)\]", name)
    if array:
        count = array.group(2) or branch.count_branch.name
        return f"{BASIC[array.group(1)]}[{count}]"
    return BASIC.get(name) or branch.member("fClassName")


def signature(path, tree_path):
    """`columns::signature` of a tree of top-level flat branches: sha256 of the tree path and the sorted path:type."""
    t = uproot.open(path)[tree_path]
    lines = sorted(f"{b.name}:{inventory_type(b)}\n" for b in t.branches)
    return hashlib.sha256((tree_path + "\n" + "".join(lines)).encode()).hexdigest()


def show_all():
    print(uproot.open(os.path.join(HERE, "uproot_flat.root")).classnames(recursive=True))
    show(os.path.join(HERE, "uproot_flat.root"), "analysis", ["event", "event_d", "weight", "nPV", "q8", "isGood", "pv", "nJet", "Jet_pt", "Muon_charge", "Muon_tight", "nmu_pt", "mu_pt"])
    print("  signature", signature(os.path.join(HERE, "uproot_flat.root"), "analysis"))
    show(os.path.join(HERE, "uproot_flat.root"), "ntuple/Events", ["run", "luminosityBlock", "event", "Jet_pt"])
    for a in ["a", "b"]:
        show(os.path.join(HERE, "two_trees.root"), a, ["x"])
    print(uproot.open(os.path.join(HERE, "rntuple.root")).classnames())
    stl = os.path.join(HERE, "stl_vectors.root")
    show(stl, "ntuple/Events", ["jet_pt", "jet_eta", "mu_charge", "mu_tight", "hits", "s16", "u16", "i64", "u64", "lng", "i8", "u8", "run", "evt", "pv", "c_pt"])
    print("  signature", signature(stl, "ntuple/Events"))
    show(os.path.join(HERE, "split_clones.root"), "t", ["mus", "mus/mus.fE", "mus/mus.fBits"])
    objects = os.path.join(HERE, "split_objects.root")
    print(uproot.open(objects).classnames())
    show(objects, "t", ["a/x", "a/y", "a/arr[3]", "b/x", "b/y", "b/arr[3]", "x", "coll/coll.x", "coll/coll.y", "coll/coll.arr[3]", "n", "xy"])
    show(objects, "nt", ["a", "b", "c"])
    show(objects, "ntd", ["u", "v"])
    show(os.path.join(REFERENCE, "vector-style.root"), "ntuple/Events", ["JetPt", "MuonCharge", "MuonTight", "EventNum"], 3)
    show(os.path.join(REFERENCE, "flat-renamed.root"), "analysis", ["n_jet", "jet_pt"], 3)
    show(NANOAOD, "Events", ["Jet_pt", "run"], 1)
    show(KU, "KUAnalysis", ["PT_jet", "MET", "PDGID_lep", "runnum", "eventnum"], 1)
    show(KU, "EventCount", [])
    for path in [KU, KU_2018B]:
        if os.path.exists(path):
            t = uproot.open(path)["KUAnalysis"]
            print(f"  {os.path.basename(path)[:14]} KUAnalysis types {dict(collections.Counter(b.typename for b in t.branches))}")
            print("  signature", signature(path, "KUAnalysis"))


if __name__ == "__main__":
    if "--print" not in sys.argv:
        write()
    show_all()
