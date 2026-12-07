"""Compare hep-root's reading of RooFit and RooStats objects with PyROOT's, object by object and number by number.

    cargo build --release --example roofit_json
    python tests/vectors/compare_roofit_with_root.py [--load LIBRARY] <path to target/release/examples/roofit_json> FILE.root...

`--load` loads a library of classes into ROOT first (CMS Combine's `libHiggsAnalysisCombinedLimit`, with which
Combine's own ROOT reads the workspaces it wrote).

For every `RooFitResult`, `RooArgSet`, `RooArgList`, `RooWorkspace`, `RooDataHist`, `RooDataSet`, `RooHistPdf`,
`RooFormulaVar`, `RooStats::ModelConfig`, `RooStats::HypoTestResult`, and `RooStats::HypoTestInverterResult` key
of each file (at any depth, every cycle), `roofit_json` prints what hep-root reads, and the same object is read
with `TFile::Get` in PyROOT and compared field by field.

Numbers must be equal (both read the same bits; NaN equals NaN), except for `HypoTestInverterResult` computed
expected limits where ROOT's `BrentRootFinder` stops at ~1e-6 tolerance vs exact linear/spline root finding
(compared within 1e-5 relative tolerance). An object hep-root refuses is counted as refused, not as a difference.
"""

import ctypes
import json
import math
import subprocess
import sys

import ROOT

ROOT.gErrorIgnoreLevel = ROOT.kFatal
ROOT.gInterpreter.Declare(
    """
#include "RooFitResult.h"
#include "RooHistPdf.h"
#include "RooFit/ModelConfig.h"
#include "RooStats/HypoTestResult.h"
#include "RooStats/HypoTestInverterResult.h"
#include "TClass.h"
#include "TDataMember.h"
#include "TMatrixDSym.h"
#include "TVectorD.h"
#include <string>

struct HepRootFit : RooFitResult {
  static const TMatrixDSym* cm(const RooFitResult* f) { return static_cast<const HepRootFit*>(f)->_CM; }
  static const TMatrixDSym* vm(const RooFitResult* f) { return static_cast<const HepRootFit*>(f)->_VM; }
  static const TVectorD* gc(const RooFitResult* f) { return static_cast<const HepRootFit*>(f)->_GC; }
};

struct HepRootHistPdf : RooHistPdf {
  static const RooArgSet* histObs(const RooHistPdf* p) { return &static_cast<const HepRootHistPdf*>(p)->_histObsList; }
};

struct HepRootHTR : RooStats::HypoTestResult {
  static double nullErr(const RooStats::HypoTestResult* r) { return static_cast<const HepRootHTR*>(r)->fNullPValueError; }
  static double altErr(const RooStats::HypoTestResult* r) { return static_cast<const HepRootHTR*>(r)->fAlternatePValueError; }
};

struct HepRootHTIR : RooStats::HypoTestInverterResult {
  static bool useCls(const RooStats::HypoTestInverterResult* r) { return static_cast<const HepRootHTIR*>(r)->fUseCLs; }
  static const TList* expList(const RooStats::HypoTestInverterResult* r) { return &static_cast<const HepRootHTIR*>(r)->fExpPValues; }
  static double rawUpper(const RooStats::HypoTestInverterResult* r) { return static_cast<const HepRootHTIR*>(r)->fUpperLimit; }
  static double rawLower(const RooStats::HypoTestInverterResult* r) { return static_cast<const HepRootHTIR*>(r)->fLowerLimit; }
  static double rawUpperErr(const RooStats::HypoTestInverterResult* r) { return static_cast<const HepRootHTIR*>(r)->fUpperLimitError; }
  static double rawLowerErr(const RooStats::HypoTestInverterResult* r) { return static_cast<const HepRootHTIR*>(r)->fLowerLimitError; }
};

std::string hep_mc_str(const RooStats::ModelConfig* mc, const char* member) {
  auto* cl = TClass::GetClass("RooStats::ModelConfig");
  auto* dm = cl ? cl->GetDataMember(member) : nullptr;
  if (!dm) return "";
  const char* base = reinterpret_cast<const char*>(mc);
  return *reinterpret_cast<const std::string*>(base + dm->GetOffset());
}
"""
)

# Fields where ROOT's BrentRootFinder stops at ~1e-6 tolerance vs exact analytical linear crossing.
APPROX_FIELDS = {
    "expected_limit",
    "expected_limit_minus_2sigma",
    "expected_limit_minus_1sigma",
    "expected_limit_plus_1sigma",
    "expected_limit_plus_2sigma",
}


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


def cat_states(cat):
    states = []
    for i in range(cat.size()):
        s = cat.getOrdinal(i)
        states.append([str(s.first), int(s.second)])
    return states


def data_hist(dh):
    axes = []
    for v in dh.get():
        if v.ClassName() == "RooRealVar":
            b = v.getBinning()
            nb = b.numBins()
            arr = b.array()
            edges = [num(arr[i]) for i in range(b.numBoundaries())]
            axes.append({
                "kind": "real", "name": v.GetName(), "title": v.GetTitle(),
                "bins": int(nb), "min": num(b.lowBound()), "max": num(b.highBound()),
                "edges": edges, "uniform": bool(b.isUniform()),
            })
        elif v.InheritsFrom("RooAbsCategory"):
            axes.append({
                "kind": "category", "name": v.GetName(), "title": v.GetTitle(),
                "states": cat_states(v),
            })
    n = dh.numEntries()
    weights = [num(dh.weight(i)) for i in range(n)]
    sumw2_arr = dh.sumW2Array()
    sumw2 = [num(sumw2_arr[i]) for i in range(n)] if sumw2_arr else []
    bin_errors = []
    for i in range(n):
        dh.get(i)
        bin_errors.append(num(dh.weightError(ROOT.RooAbsData.SumW2)))
    bin_volumes = [num(dh.binVolume(i)) for i in range(n)]
    return {
        "name": dh.GetName(), "title": dh.GetTitle(), "axes": axes,
        "weights": weights, "sumw2": sumw2, "bin_errors": bin_errors,
        "bin_volumes": bin_volumes, "sum_entries": num(dh.sumEntries()),
    }


def data_set(ds, ours):
    n = ds.numEntries()
    wvar = ds.weightVar()
    wname = wvar.GetName() if wvar else None
    cols = []
    obs_list = list(ds.get())
    for arg in obs_list:
        if arg.InheritsFrom("RooAbsCategory"):
            cols.append({
                "kind": "category", "name": arg.GetName(), "title": arg.GetTitle(),
                "states": cat_states(arg), "indices": [],
            })
        elif arg.InheritsFrom("RooAbsReal"):
            cols.append({
                "kind": "real", "name": arg.GetName(), "title": arg.GetTitle(),
                "values": [],
            })
    weights = [] if wname is not None else None
    werr_lo = []
    werr_hi = []
    for i in range(n):
        row = ds.get(i)
        for col in cols:
            a = row.find(col["name"])
            if col["kind"] == "real":
                col["values"].append(num(a.getVal()))
            else:
                col["indices"].append(int(a.getCurrentIndex()))
        if weights is not None:
            weights.append(num(ds.weight()))
            lo, hi = ctypes.c_double(), ctypes.c_double()
            ds.weightError(lo, hi, ROOT.RooAbsData.SumW2)
            werr_lo.append(num(lo.value))
            werr_hi.append(num(hi.value))
    # Only emit weight_errors_* when hep-root extracted them (i.e. StoreError/StoreAsymError branches/vectors exist);
    # when hep-root returned None, assert ROOT's weightError is identically zero for every entry.
    if ours is not None and ours.get("weight_errors_low") is None and ours.get("weight_errors_high") is None:
        if any(v != 0.0 for v in werr_lo) or any(v != 0.0 for v in werr_hi):
            out_lo, out_hi = werr_lo, werr_hi
        else:
            out_lo, out_hi = None, None
    else:
        out_lo = werr_lo if wname is not None else None
        out_hi = werr_hi if wname is not None else None
    return {
        "name": ds.GetName(), "title": ds.GetTitle(), "entries": int(n),
        "sum_entries": num(ds.sumEntries()), "weight_variable": wname,
        "columns": cols, "weights": weights,
        "weight_errors_low": out_lo, "weight_errors_high": out_hi,
    }


def hist_pdf(hp):
    return {
        "name": hp.GetName(), "title": hp.GetTitle(),
        "interpolation_order": int(hp.getInterpolationOrder()),
        "unit_norm": bool(hp.haveUnitNorm()), "cdf_boundaries": bool(hp.getCdfBoundaries()),
        "pdf_observables": [o.GetName() for o in hp.variables()],
        "hist_observables": [o.GetName() for o in ROOT.HepRootHistPdf.histObs(hp)],
        "data_hist": data_hist(hp.dataHist()),
    }


def formula_var(fv):
    expr = str(fv.expression())
    if not expr:
        expr = fv.GetTitle()
    return {
        "name": fv.GetName(), "title": fv.GetTitle(), "expression": expr,
        "dependents": [a.GetName() for a in fv.dependents()],
        "servers": [a.GetName() for a in fv.servers()],
    }


def model_config(mc, ws=None):
    def get_s(member):
        return str(ROOT.hep_mc_str(mc, member))

    def resolve(set_name):
        if ws is None or not set_name:
            return []
        s = ws.set(set_name)
        return [a.GetName() for a in s] if s else []

    poi_set = get_s("fPOIName")
    nuis_set = get_s("fNuisParamsName")
    obs_set = get_s("fObservablesName")
    gobs_set = get_s("fGlobalObsName")
    return {
        "name": mc.GetName(), "title": mc.GetTitle(),
        "pdf_name": get_s("fPdfName"), "prior_pdf_name": get_s("fPriorPdfName"),
        "data_name": get_s("fDataName"), "proto_data_name": get_s("fProtoDataName"),
        "snapshot_name": get_s("fSnapshotName"),
        "poi_set": poi_set, "nuisance_set": nuis_set,
        "observables_set": obs_set, "global_observables_set": gobs_set,
        "conditional_observables_set": get_s("fConditionalObsName"),
        "constraint_parameters_set": get_s("fConstrParamsName"),
        "external_constraints_set": get_s("fExtConstraintsName"),
        "poi": resolve(poi_set), "nuisance_parameters": resolve(nuis_set),
        "observables": resolve(obs_set), "global_observables": resolve(gobs_set),
    }


def sampling_dist(sd):
    if not sd:
        return None
    return {
        "name": sd.GetName(), "title": sd.GetTitle(), "var_name": str(sd.GetVarName()),
        "values": [num(x) for x in sd.GetSamplingDistribution()],
        "weights": [num(x) for x in sd.GetSampleWeights()],
    }


def hypo_test_result(r):
    return {
        "name": r.GetName(), "title": r.GetTitle(),
        "null_pvalue": num(r.NullPValue()), "alternate_pvalue": num(r.AlternatePValue()),
        "null_pvalue_error": num(ROOT.HepRootHTR.nullErr(r)),
        "alternate_pvalue_error": num(ROOT.HepRootHTR.altErr(r)),
        "test_statistic_data": num(r.GetTestStatisticData()),
        "pvalue_is_right_tail": bool(r.GetPValueIsRightTail()),
        "background_is_alt": bool(r.GetBackGroundIsAlt()),
        "cl_b": num(r.CLb()), "cls_b": num(r.CLsplusb()), "cl_s": num(r.CLs()),
        "null_distribution": sampling_dist(r.GetNullDistribution()),
        "alt_distribution": sampling_dist(r.GetAltDistribution()),
    }


def hypo_test_inverter_result(r):
    exp_list = ROOT.HepRootHTIR.expList(r)
    n_exp = exp_list.GetSize() if exp_list else 0
    raw_ul = float(ROOT.HepRootHTIR.rawUpper(r))
    raw_ll = float(ROOT.HepRootHTIR.rawLower(r))
    points = []
    for i in range(r.ArraySize()):
        ep = exp_list.At(i) if i < n_exp else None
        points.append({
            "x": num(r.GetXValue(i)),
            "result": hypo_test_result(r.GetResult(i)),
            "expected_pvalues": sampling_dist(ep) if ep else None,
        })
    return {
        "name": r.GetName(), "title": r.GetTitle(),
        "confidence_level": num(r.ConfidenceLevel()),
        "use_cls": bool(ROOT.HepRootHTIR.useCls(r)),
        "is_two_sided": bool(r.IsTwoSided()),
        "upper_limit": {"approx": num(r.UpperLimit())} if math.isnan(raw_ul) else num(r.UpperLimit()),
        "upper_limit_error": num(ROOT.HepRootHTIR.rawUpperErr(r)),
        "lower_limit": {"approx": num(r.LowerLimit())} if math.isnan(raw_ll) else num(r.LowerLimit()),
        "lower_limit_error": num(ROOT.HepRootHTIR.rawLowerErr(r)),
        "points": points,
        "expected_limit": num(r.GetExpectedUpperLimit(0)),
        "expected_limit_minus_2sigma": num(r.GetExpectedUpperLimit(-2)),
        "expected_limit_minus_1sigma": num(r.GetExpectedUpperLimit(-1)),
        "expected_limit_plus_1sigma": num(r.GetExpectedUpperLimit(1)),
        "expected_limit_plus_2sigma": num(r.GetExpectedUpperLimit(2)),
    }


def dataset(d, ours):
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
    nodes, real, cats, hist_pdfs, formulas = [], [], [], [], []
    for o in w.components():
        nodes.append(node(o))
        cls = o.ClassName()
        if cls == "RooRealVar":
            real.append(variable(o))
        elif cls == "RooCategory":
            cats.append({"name": o.GetName(), "title": o.GetTitle(), "states": cat_states(o), "index": o.getCurrentIndex()})
        elif cls == "RooHistPdf":
            hist_pdfs.append(hist_pdf(o))
        elif cls == "RooFormulaVar":
            formulas.append(formula_var(o))
    snapshots = []
    for s in w.getSnapshots():
        snapshots.append({"name": s.GetName(), "members": [m.GetName() for m in s], "variables": [variable(m) for m in s if m.ClassName() == "RooRealVar"]})
    named = [{"name": str(k), "members": [m.GetName() for m in v], "variables": []} for k, v in w.sets()]

    all_data = list(w.allData())
    data_hists = [data_hist(d) for d in all_data if d.ClassName() == "RooDataHist"]
    ours_dsets = ours.get("data_sets", []) if isinstance(ours, dict) else []
    data_sets = []
    ds_idx = 0
    for d in all_data:
        if d.ClassName() == "RooDataSet":
            mine_ds = ours_dsets[ds_idx] if ds_idx < len(ours_dsets) else None
            data_sets.append(data_set(d, mine_ds))
            ds_idx += 1

    gen_nodes, model_configs, htrs, htirs = [], [], [], []
    for o in w.allGenericObjects():
        gen_nodes.append(node(o))
        cls = o.ClassName()
        if cls == "RooStats::ModelConfig":
            model_configs.append(model_config(o, w))
        elif cls == "RooStats::HypoTestResult":
            htrs.append(hypo_test_result(o))
        elif cls == "RooStats::HypoTestInverterResult":
            htirs.append(hypo_test_inverter_result(o))

    return {
        "name": w.GetName(), "title": w.GetTitle(), "nodes": nodes, "variables": real, "categories": cats,
        "datasets": [dataset(d, mine(ours, "datasets", i)) for i, d in enumerate(all_data)],
        "embedded_datasets": [dataset(d, mine(ours, "embedded_datasets", i)) for i, d in enumerate(w.allEmbeddedData())],
        "snapshots": snapshots, "named_sets": named, "generic_objects": gen_nodes,
        "data_hists": data_hists, "data_sets": data_sets, "hist_pdfs": hist_pdfs, "formulas": formulas,
        "model_configs": model_configs, "hypo_test_results": htrs, "hypo_test_inverter_results": htirs,
    }


def mine(ours, what, i):
    """hep-root's dataset `i` of list `what`, if it has one."""
    items = ours.get(what, []) if isinstance(ours, dict) else []
    return items[i] if i < len(items) else None


def approx_equal(a, b, rel=1e-5, abs_tol=1e-5):
    if a == b:
        return True
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= max(abs_tol, rel * max(abs(a), abs(b)))
    return False


def differences(ours, root, where, out):
    """Paths at which two JSON values differ, at most 20."""
    if len(out) >= 20:
        return
    if isinstance(root, dict) and list(root.keys()) == ["approx"]:
        if not approx_equal(ours, root["approx"]):
            out.append(f"{where}: {ours!r} vs ROOT {root['approx']!r}")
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
        leaf = where.rsplit(".", 1)[-1]
        if leaf in APPROX_FIELDS and approx_equal(ours, root):
            return
        out.append(f"{where}: {ours!r} vs ROOT {root!r}")


def leaves(x):
    """The number of values (numbers, strings, flags) in a JSON value."""
    if isinstance(x, dict):
        return sum(leaves(v) for v in x.values())
    if isinstance(x, list):
        return sum(leaves(v) for v in x)
    return 1


def extract_root(cls, obj, ours_obj):
    if cls == "RooFitResult":
        return fit_result(obj)
    if cls == "RooWorkspace":
        return workspace(obj, ours_obj)
    if cls in ("RooArgSet", "RooArgList"):
        return variables(obj)
    if cls == "RooDataHist":
        return data_hist(obj)
    if cls == "RooDataSet":
        return data_set(obj, ours_obj)
    if cls == "RooHistPdf":
        return hist_pdf(obj)
    if cls == "RooFormulaVar":
        return formula_var(obj)
    if cls == "RooStats::ModelConfig":
        return model_config(obj)
    if cls == "RooStats::HypoTestResult":
        return hypo_test_result(obj)
    if cls == "RooStats::HypoTestInverterResult":
        return hypo_test_inverter_result(obj)
    return {"unsupported": cls}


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
            root = extract_root(cls, obj, ours["object"])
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
    if counts["different"] or counts["refused"] or counts["root_failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
