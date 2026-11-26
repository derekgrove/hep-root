"""Compare hep-root's reading of RooFit objects with PyROOT's, object by object and number by number.

    cargo build --release --example roofit_json
    python tests/vectors/compare_roofit_with_root.py [--load LIBRARY] <path to target/release/examples/roofit_json> FILE.root...

`--load` loads a library of classes into ROOT first (CMS Combine's `libHiggsAnalysisCombinedLimit`, with which
Combine's own ROOT reads the workspaces it wrote).

For every `RooFitResult`, `RooArgSet`, `RooArgList` and `RooWorkspace` key of each file (at any depth, every
cycle), `roofit_json` prints what hep-root reads, and the same object is read with `TFile::Get` in PyROOT:

- a fit result's name, title, `status()`, `covQual()`, `minNll()`, `edm()`, `numInvalidNLL()`, status history, and its
  constant, initial and final parameters; its correlation and covariance matrices and global correlations (the
  members `_CM`, `_VM`, `_GC`, which may be null);
- every variable's name, title, `getVal()`, `getError()`, `hasError()`, `getAsymErrorLo()`, `getAsymErrorHi()`,
  `hasAsymError()`, `getMin()`, `getMax()`, `isConstant()`;
- a workspace's name and title, `components()` (class, name, title, in order), the variables and categories among
  them (states in their definition order, `getOrdinal`, and the current index), `allData()` and `allEmbeddedData()`
  (class, name, title, `numEntries()`, a `RooDataSet`'s `weightVar()`, and `sumEntries()` where hep-root gives it, counted as `sum_entries`; where
  it gives none, as `sum_entries_none`), `getSnapshots()` (name, members, the variables' values), `sets()` (name,
  members) and `allGenericObjects()` (class, name, title).

Numbers must be equal (both read the same bits; NaN equals NaN). An object hep-root refuses is counted as refused,
not as a difference. `values` counts the values compared. Prints one line per object with a difference (the first few differences), one per refused
object with hep-root's reason, and the counts at the end. PyROOT is ROOT 6.38 here: classes without a dictionary
(CMS Combine's, without `--load`) are emulated from the file's streamer infos.
"""

import json
import math
import subprocess
import sys

import ROOT

ROOT.gErrorIgnoreLevel = ROOT.kFatal
ROOT.gInterpreter.Declare(
    """
#include "RooFitResult.h"
#include "TMatrixDSym.h"
#include "TVectorD.h"
struct HepRootFit : RooFitResult {
  static const TMatrixDSym* cm(const RooFitResult* f) { return static_cast<const HepRootFit*>(f)->_CM; }
  static const TMatrixDSym* vm(const RooFitResult* f) { return static_cast<const HepRootFit*>(f)->_VM; }
  static const TVectorD* gc(const RooFitResult* f) { return static_cast<const HepRootFit*>(f)->_GC; }
};
"""
)


def num(v):
    v = float(v)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return v


def variable(v):
    return {
        "name": v.GetName(), "title": v.GetTitle(), "value": num(v.getVal()), "error": num(v.getError()),
        "has_error": bool(v.hasError()), "error_low": num(v.getAsymErrorLo()), "error_high": num(v.getAsymErrorHi()),
        "has_asym_error": bool(v.hasAsymError()), "min": num(v.getMin()), "max": num(v.getMax()), "constant": bool(v.isConstant()),
    }


def variables(collection):
    out = []
    for v in collection:
        if v.ClassName() != "RooRealVar":
            return {"refused": v.ClassName()}
        out.append(variable(v))
    return out


def matrix(m):
    if not m:
        return []
    n = m.GetNrows()
    return [num(m(i, j)) for i in range(n) for j in range(n)]


def fit_result(f):
    gc = ROOT.HepRootFit.gc(f)
    return {
        "name": f.GetName(), "title": f.GetTitle(), "status": f.status(), "covariance_quality": f.covQual(),
        "min_nll": num(f.minNll()), "edm": num(f.edm()), "invalid_nll": f.numInvalidNLL(),
        "status_history": [[f.statusLabelHistory(i), f.statusCodeHistory(i)] for i in range(f.numStatusHistory())],
        "constant_parameters": variables(f.constPars()), "initial_parameters": variables(f.floatParsInit()),
        "final_parameters": variables(f.floatParsFinal()), "correlation": matrix(ROOT.HepRootFit.cm(f)),
        "covariance": matrix(ROOT.HepRootFit.vm(f)), "global_correlations": [num(gc[i]) for i in range(gc.GetNrows())] if gc else [],
    }


def node(o):
    # The title of an object that is not a TNamed is its class's description, which is not in the file.
    return {"class": o.ClassName(), "name": o.GetName(), "title": o.GetTitle() if o.InheritsFrom("TNamed") else ""}


def dataset(d, ours):
    # sumEntries() is compared where hep-root gives it (it is None where it cannot be read with certainty); the
    # number of such datasets is counted.
    out = {"class": d.ClassName(), "name": d.GetName(), "title": d.GetTitle(), "entries": d.numEntries()}
    weight = d.weightVar() if d.ClassName() == "RooDataSet" else None
    out["weight_variable"] = weight.GetName() if weight else None
    if ours is not None and ours.get("sum_entries") is not None:
        out["sum_entries"] = num(d.sumEntries())
        COUNTS["sum_entries"] += 1
    elif ours is not None:
        out["sum_entries"] = None
        COUNTS["sum_entries_none"] += 1
    return out


COUNTS = {"sum_entries": 0, "sum_entries_none": 0}


def workspace(w, ours):
    nodes, real, cats = [], [], []
    for o in w.components():
        nodes.append(node(o))
        if o.ClassName() == "RooRealVar":
            real.append(variable(o))
        elif o.ClassName() == "RooCategory":
            states = []
            for i in range(o.size()):
                s = o.getOrdinal(i)
                states.append([str(s.first), int(s.second)])
            cats.append({"name": o.GetName(), "title": o.GetTitle(), "states": states, "index": o.getCurrentIndex()})
    snapshots = []
    for s in w.getSnapshots():
        snapshots.append({"name": s.GetName(), "members": [m.GetName() for m in s], "variables": [variable(m) for m in s if m.ClassName() == "RooRealVar"]})
    named = [{"name": str(k), "members": [m.GetName() for m in v], "variables": []} for k, v in w.sets()]
    return {
        "name": w.GetName(), "title": w.GetTitle(), "nodes": nodes, "variables": real, "categories": cats,
        "datasets": [dataset(d, mine(ours, "datasets", i)) for i, d in enumerate(w.allData())],
        "embedded_datasets": [dataset(d, mine(ours, "embedded_datasets", i)) for i, d in enumerate(w.allEmbeddedData())],
        "snapshots": snapshots, "named_sets": named, "generic_objects": [node(o) for o in w.allGenericObjects()],
    }


def mine(ours, what, i):
    """hep-root's dataset `i` of list `what`, if it has one."""
    items = ours.get(what, []) if isinstance(ours, dict) else []
    return items[i] if i < len(items) else None


def differences(ours, root, where, out):
    """Paths at which two JSON values differ, at most 20."""
    if len(out) >= 20:
        return
    if isinstance(root, dict):
        if not isinstance(ours, dict):
            out.append(f"{where}: {type(ours).__name__} vs object")
            return
        for k in root:
            if k not in ours:
                out.append(f"{where}.{k} missing")
            else:
                differences(ours[k], root[k], f"{where}.{k}", out)
        for k in ours:
            if k not in root:
                out.append(f"{where}.{k} extra")
    elif isinstance(root, list):
        if not isinstance(ours, list) or len(ours) != len(root):
            out.append(f"{where}: {len(ours) if isinstance(ours, list) else ours} vs {len(root)} items")
            return
        for i, (a, b) in enumerate(zip(ours, root)):
            differences(a, b, f"{where}[{i}]", out)
    elif ours != root:
        out.append(f"{where}: {ours!r} vs ROOT {root!r}")


def leaves(x):
    """The number of values (numbers, strings, flags) in a JSON value."""
    if isinstance(x, dict):
        return sum(leaves(v) for v in x.values())
    if isinstance(x, list):
        return sum(leaves(v) for v in x)
    return 1


def main():
    args = sys.argv[1:]
    if args[0] == "--load":
        if ROOT.gSystem.Load(args[1]) < 0:
            sys.exit(f"cannot load {args[1]}")
        args = args[2:]
    exe, paths = args[0], args[1:]
    counts = {"objects": 0, "same": 0, "different": 0, "refused": 0, "root_failed": 0, "values": 0}
    for path in paths:
        out = subprocess.run([exe, path], capture_output=True, text=True)
        if out.returncode != 0:
            print(f"FAILED {path}: {out.stderr.strip()[-300:]}")
            continue
        f = ROOT.TFile.Open(path)
        for line in out.stdout.splitlines():
            ours = json.loads(line)
            counts["objects"] += 1
            where = f"{path}:{ours['path']}"
            if "error" in ours:
                counts["refused"] += 1
                print(f"REFUSED {where} ({ours['class']}): {ours['error']}")
                continue
            name, cycle = ours["path"].rsplit(";", 1)
            obj = f.Get(f"{name};{cycle}")
            if obj is None or ROOT.addressof(obj) == 0:
                counts["root_failed"] += 1
                print(f"ROOT FAILED {where}")
                continue
            cls = ours["class"]
            root = fit_result(obj) if cls == "RooFitResult" else workspace(obj, ours["object"]) if cls == "RooWorkspace" else variables(obj)
            found = []
            differences(ours["object"], root, "", found)
            counts["values"] += leaves(root)
            if found:
                counts["different"] += 1
                print(f"DIFFERENT {where} ({cls}): " + " | ".join(found[:6]))
            else:
                counts["same"] += 1
    counts.update(COUNTS)
    print("TOTAL " + " ".join(f"{k} {v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
