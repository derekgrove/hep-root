"""Reproducible benchmark comparing compiled CERN ROOT C++ / `hadd` vs pure-Rust `hep-root`.

Fairness & methodology:
- All `TTree` and Format 1.0 `ROOT::RNTuple` read benchmarks compare **compiled C++ ROOT**
  (ACLiC `-O2` shared library, warm in-process, zero Cling interpreter or JIT overhead inside the
  timed loop) directly against **compiled Rust (`hep-root --release`)** on the exact same files on
  disk.
- `hadd` vs `hep-root merge` benchmarks end-to-end CLI wall time (including process startup and
  output file write) on identical multi-basket LZ4 input files, comparing both `hadd -f` and
  `hadd -f -fk` (fast raw-basket copy) against `hep-root merge` (fast raw-basket copy).
- `RooWorkspace` + `RooStats` benchmarks both **warm in-process** loading (compiled C++ ROOT vs
  Rust) and **cold CLI startup + read** (`root -l -b -q` vs `hep-root fit`).
- Exact checksums (event sum, jet count, scalar/jagged sums, RooFit values, merged entries) are
  asserted equal between ROOT and `hep-root` before reporting timings.

Usage:
    python3 tests/vectors/bench_vs_root.py
    python3 tests/vectors/bench_vs_root.py --entries 100000 --repeats 3 --threads 4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT_MACRO = r"""
#include <ROOT/RDataFrame.hxx>
#include <ROOT/RNTupleReader.hxx>
#include <ROOT/RVec.hxx>
#include <RooDataHist.h>
#include <RooWorkspace.h>
#include <RooStats/HypoTestInverterResult.h>
#include <TFile.h>
#include <TROOT.h>
#include <TTree.h>
#include <TTreeReader.h>
#include <TTreeReaderArray.h>
#include <TTreeReaderValue.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

struct BenchResult {
    double median_ms;
    int64_t event_sum;
    int64_t jet_count;
    double scalar_sum;
    double jet_sum;
};

template <typename Fn>
BenchResult time_median(int repeats, Fn &&fn) {
    BenchResult res{};
    fn(res); // warm-up
    std::vector<double> samples;
    samples.reserve(repeats);
    for (int r = 0; r < repeats; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        fn(res);
        auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    res.median_ms = samples[samples.size() / 2];
    return res;
}

static void read_ttree_1t(const char *path, BenchResult &out) {
    std::unique_ptr<TFile> f(TFile::Open(path, "READ"));
    TTree *t = f->Get<TTree>("Events");
    Long64_t event = 0;
    Float_t pt = 0, eta = 0, phi = 0, met = 0;
    Double_t mass = 0, weight = 0;
    Int_t nJet = 0;
    Float_t Jet_pt[64];
    std::vector<float> *Jet_eta = nullptr;
    t->SetBranchAddress("event", &event);
    t->SetBranchAddress("pt", &pt);
    t->SetBranchAddress("eta", &eta);
    t->SetBranchAddress("phi", &phi);
    t->SetBranchAddress("mass", &mass);
    t->SetBranchAddress("met", &met);
    t->SetBranchAddress("weight", &weight);
    t->SetBranchAddress("nJet", &nJet);
    t->SetBranchAddress("Jet_pt", Jet_pt);
    t->SetBranchAddress("Jet_eta", &Jet_eta);

    int64_t ev_sum = 0, j_cnt = 0;
    double s_sum = 0.0, j_sum = 0.0;
    Long64_t n = t->GetEntries();
    for (Long64_t i = 0; i < n; ++i) {
        t->GetEntry(i);
        ev_sum += event;
        s_sum += static_cast<double>(pt) + static_cast<double>(eta) + static_cast<double>(phi)
               + mass + static_cast<double>(met) + weight;
        j_cnt += nJet;
        for (Int_t k = 0; k < nJet; ++k) j_sum += static_cast<double>(Jet_pt[k]);
        for (float v : *Jet_eta) j_sum += static_cast<double>(v);
    }
    delete Jet_eta;
    out.event_sum = ev_sum;
    out.jet_count = j_cnt;
    out.scalar_sum = s_sum;
    out.jet_sum = j_sum;
}

static void read_ttree_rdf_compiled(const char *path, BenchResult &out) {
    unsigned nslots = std::max(1u, ROOT::GetThreadPoolSize());
    std::vector<int64_t> ev_sums(nslots, 0), j_cnts(nslots, 0);
    std::vector<double> s_sums(nslots, 0.0), j_sums(nslots, 0.0);

    ROOT::RDataFrame df("Events", path);
    df.ForeachSlot(
        [&](unsigned slot, Long64_t event, Float_t pt, Float_t eta, Float_t phi,
            Double_t mass, Float_t met, Double_t weight, Int_t nJet,
            const ROOT::RVec<float> &jpt, const std::vector<float> &jeta) {
            ev_sums[slot] += event;
            s_sums[slot] += static_cast<double>(pt) + static_cast<double>(eta) + static_cast<double>(phi)
                          + mass + static_cast<double>(met) + weight;
            j_cnts[slot] += nJet;
            double js = 0.0;
            for (float v : jpt) js += static_cast<double>(v);
            for (float v : jeta) js += static_cast<double>(v);
            j_sums[slot] += js;
        },
        {"event", "pt", "eta", "phi", "mass", "met", "weight", "nJet", "Jet_pt", "Jet_eta"}
    );
    out.event_sum = 0; out.jet_count = 0; out.scalar_sum = 0.0; out.jet_sum = 0.0;
    for (unsigned s = 0; s < nslots; ++s) {
        out.event_sum += ev_sums[s];
        out.jet_count += j_cnts[s];
        out.scalar_sum += s_sums[s];
        out.jet_sum += j_sums[s];
    }
}

static void read_rntuple_1t(const char *path, BenchResult &out) {
    auto reader = ROOT::RNTupleReader::Open("Events", path);
    auto v_ev = reader->GetView<std::int64_t>("event");
    auto v_pt = reader->GetView<float>("pt");
    auto v_eta = reader->GetView<float>("eta");
    auto v_phi = reader->GetView<float>("phi");
    auto v_mass = reader->GetView<double>("mass");
    auto v_met = reader->GetView<float>("met");
    auto v_w = reader->GetView<double>("weight");
    auto v_jpt = reader->GetView<std::vector<float>>("Jet_pt");
    auto v_jeta = reader->GetView<std::vector<float>>("Jet_eta");

    int64_t ev_sum = 0, j_cnt = 0;
    double s_sum = 0.0, j_sum = 0.0;
    for (auto i : reader->GetEntryRange()) {
        ev_sum += v_ev(i);
        s_sum += static_cast<double>(v_pt(i)) + static_cast<double>(v_eta(i)) + static_cast<double>(v_phi(i))
               + v_mass(i) + static_cast<double>(v_met(i)) + v_w(i);
        const auto &jpt = v_jpt(i);
        const auto &jeta = v_jeta(i);
        j_cnt += static_cast<int64_t>(jpt.size());
        for (float v : jpt) j_sum += static_cast<double>(v);
        for (float v : jeta) j_sum += static_cast<double>(v);
    }
    out.event_sum = ev_sum;
    out.jet_count = j_cnt;
    out.scalar_sum = s_sum;
    out.jet_sum = j_sum;
}

static void read_rntuple_rdf_mt(const char *path, BenchResult &out) {
    unsigned nslots = std::max(1u, ROOT::GetThreadPoolSize());
    std::vector<int64_t> ev_sums(nslots, 0), j_cnts(nslots, 0);
    std::vector<double> s_sums(nslots, 0.0), j_sums(nslots, 0.0);

    ROOT::RDataFrame df("Events", path);
    df.ForeachSlot(
        [&](unsigned slot, std::int64_t event, float pt, float eta, float phi,
            double mass, float met, double weight,
            const std::vector<float> &jpt, const std::vector<float> &jeta) {
            ev_sums[slot] += event;
            s_sums[slot] += static_cast<double>(pt) + static_cast<double>(eta) + static_cast<double>(phi)
                          + mass + static_cast<double>(met) + weight;
            j_cnts[slot] += static_cast<int64_t>(jpt.size());
            double js = 0.0;
            for (float v : jpt) js += static_cast<double>(v);
            for (float v : jeta) js += static_cast<double>(v);
            j_sums[slot] += js;
        },
        {"event", "pt", "eta", "phi", "mass", "met", "weight", "Jet_pt", "Jet_eta"}
    );
    out.event_sum = 0; out.jet_count = 0; out.scalar_sum = 0.0; out.jet_sum = 0.0;
    for (unsigned s = 0; s < nslots; ++s) {
        out.event_sum += ev_sums[s];
        out.jet_count += j_cnts[s];
        out.scalar_sum += s_sums[s];
        out.jet_sum += j_sums[s];
    }
}

void run_root_bench(const char *dir, int repeats, int threads, const char *roofit_path, const char *out_json) {
    const char *codecs[3] = {"LZ4", "ZSTD", "ZLIB"};
    BenchResult t1[3], tm[3], r1[3], rm[3];

    // Phase 1: all single-threaded reads + RooFit/RooStats (IMT disabled)
    for (int ci = 0; ci < 3; ++ci) {
        std::string tpath = std::string(dir) + "/ttree_" + codecs[ci] + ".root";
        t1[ci] = time_median(repeats, [&](BenchResult &r) { read_ttree_1t(tpath.c_str(), r); });
        std::string rpath = std::string(dir) + "/rntuple_" + codecs[ci] + ".root";
        r1[ci] = time_median(repeats, [&](BenchResult &r) { read_rntuple_1t(rpath.c_str(), r); });
    }
    double data_obs_sum = 0.0, upper_limit = 0.0;
    BenchResult rf{};
    if (roofit_path && roofit_path[0] != '\0') {
        rf = time_median(repeats, [&](BenchResult &r) {
            std::unique_ptr<TFile> f(TFile::Open(roofit_path, "READ"));
            auto *ws = f->Get<RooWorkspace>("w");
            auto *dh = dynamic_cast<RooDataHist *>(ws->data("data_obs"));
            data_obs_sum = dh->sumEntries();
            auto *inv = f->Get<RooStats::HypoTestInverterResult>("standalone_htir_asym");
            upper_limit = inv->UpperLimit();
            r.scalar_sum = data_obs_sum;
            r.jet_sum = upper_limit;
        });
    }

    // Phase 2: enable ImplicitMT once for all multi-threaded RDataFrame runs
    if (threads > 1) {
        ROOT::EnableImplicitMT(threads);
    }
    for (int ci = 0; ci < 3; ++ci) {
        std::string tpath = std::string(dir) + "/ttree_" + codecs[ci] + ".root";
        tm[ci] = time_median(repeats, [&](BenchResult &r) { read_ttree_rdf_compiled(tpath.c_str(), r); });
        std::string rpath = std::string(dir) + "/rntuple_" + codecs[ci] + ".root";
        rm[ci] = time_median(repeats, [&](BenchResult &r) { read_rntuple_rdf_mt(rpath.c_str(), r); });
    }

    FILE *out = std::fopen(out_json, "w");
    std::fprintf(out, "{\n  \"root_version\": \"%s\",\n  \"reads\": [\n", gROOT->GetVersion());
    bool first = true;
    for (int ci = 0; ci < 3; ++ci) {
        if (!first) std::fprintf(out, ",\n");
        first = false;
        std::fprintf(out,
            "    {\"kind\":\"ttree\",\"codec\":\"%s\",\"ms_1t\":%.6f,\"ms_mt\":%.6f,"
            "\"event_sum\":%lld,\"jet_count\":%lld,\"scalar_sum\":%.17g,\"jet_sum\":%.17g,"
            "\"mt_event_sum\":%lld,\"mt_jet_count\":%lld,\"mt_scalar_sum\":%.17g,\"mt_jet_sum\":%.17g}",
            codecs[ci], t1[ci].median_ms, tm[ci].median_ms,
            (long long)t1[ci].event_sum, (long long)t1[ci].jet_count, t1[ci].scalar_sum, t1[ci].jet_sum,
            (long long)tm[ci].event_sum, (long long)tm[ci].jet_count, tm[ci].scalar_sum, tm[ci].jet_sum);
        std::fprintf(out,
            ",\n    {\"kind\":\"rntuple\",\"codec\":\"%s\",\"ms_1t\":%.6f,\"ms_mt\":%.6f,"
            "\"event_sum\":%lld,\"jet_count\":%lld,\"scalar_sum\":%.17g,\"jet_sum\":%.17g,"
            "\"mt_event_sum\":%lld,\"mt_jet_count\":%lld,\"mt_scalar_sum\":%.17g,\"mt_jet_sum\":%.17g}",
            codecs[ci], r1[ci].median_ms, rm[ci].median_ms,
            (long long)r1[ci].event_sum, (long long)r1[ci].jet_count, r1[ci].scalar_sum, r1[ci].jet_sum,
            (long long)rm[ci].event_sum, (long long)rm[ci].jet_count, rm[ci].scalar_sum, rm[ci].jet_sum);
    }
    std::fprintf(out, "\n  ]");
    if (roofit_path && roofit_path[0] != '\0') {
        std::fprintf(out,
            ",\n  \"roofit\": {\"ms\": %.6f, \"data_obs_sum\": %.17g, \"upper_limit\": %.17g}",
            rf.median_ms, data_obs_sum, upper_limit);
    }
    std::fprintf(out, "\n}\n");
    std::fclose(out);
}
"""


def cpu_brand() -> str:
    try:
        if sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            if out:
                return out
        elif sys.platform.startswith("linux") and os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def time_cmd_median(cmd: list[str], repeats: int) -> float:
    """Run 1 warm-up + `repeats` timed executions of a subprocess; return median ms."""
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        samples.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(samples)


def assert_close_checksum(label: str, rust_r: dict, root_r: dict) -> None:
    if rust_r["event_sum"] != root_r["event_sum"] or rust_r["jet_count"] != root_r["jet_count"]:
        raise AssertionError(f"{label} integer checksum mismatch: Rust={rust_r} vs ROOT={root_r}")
    if rust_r["event_sum"] != root_r["mt_event_sum"] or rust_r["jet_count"] != root_r["mt_jet_count"]:
        raise AssertionError(f"{label} MT integer checksum mismatch: Rust={rust_r} vs ROOT={root_r}")
    for key, mt_key in [("scalar_sum", "mt_scalar_sum"), ("jet_sum", "mt_jet_sum")]:
        if not math.isclose(rust_r[key], root_r[key], rel_tol=1e-9, abs_tol=1e-9):
            raise AssertionError(f"{label} {key} mismatch: Rust={rust_r[key]} vs ROOT={root_r[key]}")
        if not math.isclose(rust_r[key], root_r[mt_key], rel_tol=1e-9, abs_tol=1e-9):
            raise AssertionError(f"{label} {mt_key} mismatch: Rust={rust_r[key]} vs ROOT={root_r[mt_key]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entries", type=int, default=100_000, help="entries per file (default: 100000)")
    parser.add_argument("--repeats", type=int, default=3, help="timed repeats after 1 warm-up (default: 3)")
    parser.add_argument("--threads", type=int, default=4, help="multi-thread count (default: 4)")
    parser.add_argument("--basket-size", type=int, default=65_536, help="basket/page target bytes (default: 65536)")
    parser.add_argument("--root", default=None, help="path to `root` binary (default: auto-detect)")
    parser.add_argument("--hadd", default=None, help="path to `hadd` binary (default: auto-detect)")
    parser.add_argument("--skip-build", action="store_true", help="use already-built release binaries")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    root_bin = args.root or shutil.which("root")
    hadd_bin = args.hadd or shutil.which("hadd")
    if not root_bin or not hadd_bin:
        print("ROOT (`root` and `hadd`) must be on PATH or passed via --root / --hadd.", file=sys.stderr)
        return 1

    bench_bin = repo_root / "target" / "release" / "examples" / "bench_rust"
    cli_bin = repo_root / "target" / "release" / "hep-root"
    if not args.skip_build:
        subprocess.run(
            ["cargo", "build", "--release", "--example", "bench_rust", "--features", "cli", "--bin", "hep-root", "--locked"],
            cwd=repo_root,
            check=True,
            stdout=subprocess.DEVNULL,
        )
    if not bench_bin.is_file() or not cli_bin.is_file():
        print(f"missing release binaries: {bench_bin} / {cli_bin}", file=sys.stderr)
        return 1

    roofit_v06 = repo_root / "tests" / "vectors" / "roofit_v06.root"
    roofit_638 = repo_root / "tests" / "vectors" / "roofit-6.38.root"

    with tempfile.TemporaryDirectory(prefix="hep-root-vs-root-") as td:
        work = Path(td)
        # 1. Run compiled Rust benchmark & generate shared .root files
        rust_proc = subprocess.run(
            [
                str(bench_bin),
                "--work-dir",
                str(work),
                "--entries",
                str(args.entries),
                "--repeats",
                str(args.repeats),
                "--threads",
                str(args.threads),
                "--basket-size",
                str(args.basket_size),
                "--roofit",
                str(roofit_v06),
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        rust_data = json.loads(rust_proc.stdout)

        # 2. Compile ROOT C++ macro ONCE via ACLiC (-O2) and execute it on the exact same files
        macro_path = work / "root_bench_macro.C"
        macro_path.write_text(ROOT_MACRO)
        root_json_path = work / "root_results.json"
        aclic_cmd = (
            f'gSystem->SetBuildDir("{work}", true); '
            f'if (!gSystem->CompileMacro("{macro_path}", "kO")) gSystem->Exit(1); '
            f'run_root_bench("{work}", {args.repeats}, {args.threads}, "{roofit_v06}", "{root_json_path}");'
        )
        subprocess.run([root_bin, "-l", "-b", "-q", "-e", aclic_cmd], check=True, stdout=subprocess.DEVNULL)
        root_data = json.loads(root_json_path.read_text())

        # Verify exact checksums between ROOT C++ and hep-root Rust
        rust_by_key = {(r["kind"], r["codec"]): r for r in rust_data["reads"]}
        root_by_key = {(r["kind"], r["codec"]): r for r in root_data["reads"]}
        for key in rust_by_key:
            assert_close_checksum(f"{key[0]}-{key[1]}", rust_by_key[key], root_by_key[key])
        assert math.isclose(
            rust_data["roofit"]["data_obs_sum"], root_data["roofit"]["data_obs_sum"], rel_tol=1e-12
        )
        assert math.isclose(
            rust_data["roofit"]["upper_limit"], root_data["roofit"]["upper_limit"], rel_tol=1e-12
        )

        # 3. CLI-to-CLI benchmarks: hadd vs hep-root merge (4x LZ4 multi-basket TTree files)
        src_lz4 = work / "ttree_LZ4.root"
        merge_parts = []
        for idx in range(4):
            p = work / f"merge_in_{idx}.root"
            shutil.copy2(src_lz4, p)
            merge_parts.append(str(p))

        hadd_default_out = str(work / "hadd_default.root")
        hadd_fast_out = str(work / "hadd_fast.root")
        hep_merge_out = str(work / "hep_merge.root")

        ms_hadd_default = time_cmd_median([hadd_bin, "-f", hadd_default_out, *merge_parts], args.repeats)
        ms_hadd_fast = time_cmd_median([hadd_bin, "-f", "-fk", hadd_fast_out, *merge_parts], args.repeats)
        ms_hep_merge = time_cmd_median(
            [str(cli_bin), "merge", hep_merge_out, *merge_parts, "--compression", "lz4", "--level", "1"],
            args.repeats,
        )

        # Verify merged entry count matches (4 * entries)
        verify_expr = (
            f'TFile fa("{hadd_fast_out}"), fb("{hep_merge_out}"); '
            f'auto na = fa.Get<TTree>("Events")->GetEntries(); '
            f'auto nb = fb.Get<TTree>("Events")->GetEntries(); '
            f'if (na != nb || na != {args.entries * 4}) gSystem->Exit(1);'
        )
        subprocess.run([root_bin, "-l", "-b", "-q", "-e", verify_expr], check=True, stdout=subprocess.DEVNULL)

        # 4. Cold CLI inspection: ROOT vs hep-root fit
        fit_macro = work / "cold_fit.C"
        fit_macro.write_text(
            f'#include "RooFitResult.h"\n#include "TFile.h"\n#include <cstdio>\n'
            f'void cold_fit() {{\n'
            f'  TFile f("{roofit_638}");\n'
            f'  auto *r = f.Get<RooFitResult>("fit");\n'
            f'  std::printf("%d %.6f\\n", r->status(), r->minNll());\n'
            f'}}\n'
        )
        ms_root_cold_fit = time_cmd_median([root_bin, "-l", "-b", "-q", str(fit_macro)], args.repeats)
        ms_hep_cold_fit = time_cmd_median([str(cli_bin), "fit", str(roofit_638), "fit"], args.repeats)

        mt = rust_data["effective_threads"]
        print("# Compiled CERN ROOT vs Pure-Rust `hep-root` Benchmark")
        print()
        print(
            f"- **Hardware / OS**: {cpu_brand()} ({os.cpu_count()} logical cores), "
            f"{platform.system()} {platform.release()} ({platform.machine()})"
        )
        print(f"- **Versions**: CERN ROOT `{root_data['root_version']}` (compiled ACLiC `-O2` C++ / `hadd`) vs `hep-root` `{rust_data['version']}` (pure Rust `--release`)")
        print(
            f"- **Workload**: {args.entries:,} entries (8 flat + 2 jagged branches), {args.repeats} timed repeats (+1 warm-up), "
            f"{args.basket_size:,} B basket/page target, MT={mt} threads. All checksums verified equal."
        )
        print()
        print("## 1. Warm In-Process Reads (Compiled C++ ROOT vs Pure-Rust `hep-root`)")
        print()
        print(
            f"| Workload | ROOT 1T (ms / MB/s) | `hep-root` 1T (ms / MB/s) | ROOT {mt}T `RDataFrame` (ms / MB/s) | `hep-root` {mt}T (ms / MB/s) | Speedup (1T / {mt}T) |"
        )
        print("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for kind, label_prefix in [("ttree", "TTree"), ("rntuple", "RNTuple v1.0")]:
            for codec in ("LZ4", "ZSTD", "ZLIB"):
                rr = rust_by_key[(kind, codec)]
                cr = root_by_key[(kind, codec)]
                raw_mb = rr["raw_mb"]
                c1_ms, cm_ms = cr["ms_1t"], cr["ms_mt"]
                r1_ms, rm_ms = rr["ms_1t"], rr["ms_mt"]
                c1_mbs = raw_mb / (c1_ms / 1e3)
                cm_mbs = raw_mb / (cm_ms / 1e3)
                r1_mbs = raw_mb / (r1_ms / 1e3)
                rm_mbs = raw_mb / (rm_ms / 1e3)
                print(
                    f"| {label_prefix} ({codec}) | {c1_ms:.1f} ms ({c1_mbs:.0f} MB/s) | "
                    f"{r1_ms:.1f} ms ({r1_mbs:.0f} MB/s) | {cm_ms:.1f} ms ({cm_mbs:.0f} MB/s) | "
                    f"{rm_ms:.1f} ms ({rm_mbs:.0f} MB/s) | {c1_ms / r1_ms:.2f}x / {cm_ms / rm_ms:.2f}x |"
                )

        print()
        print("## 2. Merging & RooFit/RooStats Workflows")
        print()
        print("| Workflow | ROOT / `hadd` | `hep-root` (pure Rust) | Speedup |")
        print("| :--- | ---: | ---: | ---: |")
        print(
            f"| Merge 4× LZ4 TTree ({4 * rust_by_key[('ttree', 'LZ4')]['file_mb']:.1f} MB, CLI end-to-end vs `hadd -f`) | "
            f"{ms_hadd_default:.1f} ms | {ms_hep_merge:.1f} ms | {ms_hadd_default / ms_hep_merge:.2f}x |"
        )
        print(
            f"| Merge 4× LZ4 TTree ({4 * rust_by_key[('ttree', 'LZ4')]['file_mb']:.1f} MB, CLI end-to-end vs `hadd -f -fk` fast-copy) | "
            f"{ms_hadd_fast:.1f} ms | {ms_hep_merge:.1f} ms | {ms_hadd_fast / ms_hep_merge:.2f}x |"
        )
        rf_root_ms = root_data["roofit"]["ms"]
        rf_rust_ms = rust_data["roofit"]["ms"]
        print(
            f"| `RooWorkspace` + `HypoTestInverterResult` read (warm in-process) | "
            f"{rf_root_ms:.2f} ms | {rf_rust_ms:.2f} ms | {rf_root_ms / rf_rust_ms:.2f}x |"
        )
        print(
            f"| `RooFitResult` inspect (cold CLI startup + read) | "
            f"{ms_root_cold_fit:.1f} ms | {ms_hep_cold_fit:.1f} ms | {ms_root_cold_fit / ms_hep_cold_fit:.1f}x |"
        )
        print()
        print(
            "_Warm in-process reads compare compiled C++ ROOT (`TTree::GetEntry` / `RNTupleReader` for 1T; "
            "compiled `RDataFrame::ForeachSlot` for MT) against compiled Rust `hep-root` (`read_branches` / "
            "`read_fields`). Throughput is uncompressed decoded MB/s._"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
