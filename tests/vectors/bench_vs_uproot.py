"""Reproducible benchmark comparing `hep-root` (1 thread & multi-threaded) vs `uproot`.

`hep-root` is designed to complement — not replace — `uproot`, `awkward`, `hist`, and `coffea`.
This script benchmarks identical full-column decompression and decode workloads on freshly
generated, deterministic multi-basket compressed `TTree` files (LZ4, Zstd, Zlib) and Format 1.0
`ROOT::RNTuple` files, verifying bit-exact numerical equality between `hep-root` and `uproot`
BEFORE recording any timings.

Usage:
    python tests/vectors/bench_vs_uproot.py
    python tests/vectors/bench_vs_uproot.py --entries 300000 --repeats 5 --threads 4
    python tests/vectors/bench_vs_uproot.py --entries 500000 --keep-files /tmp/hep-bench
"""

from __future__ import annotations

import argparse
import gc
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

FLAT_BRANCHES = ["event", "pt", "eta", "phi", "mass", "met", "weight", "nJet"]
ALL_TTREE_BRANCHES = FLAT_BRANCHES + ["Jet_pt", "Jet_eta"]
ALL_RNTUPLE_FIELDS = ["event", "pt", "eta", "phi", "mass", "met", "weight", "Jet_pt", "Jet_eta"]

CODEC_LEVELS = {
    "lz4": 1,
    "zstd": 3,
    "zlib": 4,
}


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


def open_hep_root(hep_root: Any, path: Path, threads: int) -> Any:
    """Open a ROOT file with `hep_root`, setting `threads` cleanly across v0.6+ (and older fallback)."""
    try:
        return hep_root.open(path, threads=threads)
    except TypeError:
        rf = hep_root.open(path)
        if hasattr(rf, "decompression_threads"):
            rf.decompression_threads = threads
        return rf


def generate_batch(rng: np.random.Generator, start: int, count: int) -> dict[str, Any]:
    """Generate a deterministic, realistic HEP kinematics batch (flat + jagged)."""
    idx = np.arange(start, start + count, dtype=np.int64)
    # Realistic non-trivial distributions so compression ratios resemble actual physics data.
    pt = rng.exponential(scale=45.0, size=count).astype(np.float32) + np.float32(15.0)
    eta = rng.normal(loc=0.0, scale=1.4, size=count).astype(np.float32)
    phi = rng.uniform(-np.pi, np.pi, size=count).astype(np.float32)
    mass = rng.normal(loc=91.1876, scale=2.5, size=count).astype(np.float64)
    met = rng.exponential(scale=30.0, size=count).astype(np.float32)
    weight = rng.normal(loc=1.0, scale=0.05, size=count).astype(np.float64)
    njet = rng.poisson(lam=3.0, size=count).astype(np.int32)
    njet = np.clip(njet, 0, 12)

    total_jets = int(njet.sum())
    offsets = np.empty(count + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(njet, out=offsets[1:])
    jet_pt_flat = rng.exponential(scale=40.0, size=total_jets).astype(np.float32) + np.float32(20.0)
    jet_eta_flat = rng.normal(loc=0.0, scale=1.8, size=total_jets).astype(np.float32)

    return {
        "event": idx,
        "pt": pt,
        "eta": eta,
        "phi": phi,
        "mass": mass,
        "met": met,
        "weight": weight,
        "nJet": njet,
        "offsets": offsets,
        "jet_pt_flat": jet_pt_flat,
        "jet_eta_flat": jet_eta_flat,
    }


def generate_files(
    hep_root: Any,
    out_dir: Path,
    entries: int,
    codecs: list[str],
    basket_size: int,
    cluster_entries: int,
) -> tuple[dict[str, Path], dict[str, Path], int, int]:
    """Write deterministic multi-basket TTrees and multi-cluster Format 1.0 RNTuples."""
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_size = min(50_000, max(10_000, entries // 4))

    # Pre-generate deterministic batches once so every codec encodes identical physics payloads.
    rng = np.random.default_rng(20260600)
    batches: list[dict[str, Any]] = []
    pos = 0
    raw_ttree_bytes = 0
    raw_rntuple_bytes = 0
    while pos < entries:
        n = min(batch_size, entries - pos)
        b = generate_batch(rng, pos, n)
        batches.append(b)
        flat_b = sum(b[k].nbytes for k in ("event", "pt", "eta", "phi", "mass", "met", "weight"))
        jagged_b = b["jet_pt_flat"].nbytes + b["jet_eta_flat"].nbytes
        raw_ttree_bytes += flat_b + b["nJet"].nbytes + jagged_b
        raw_rntuple_bytes += flat_b + jagged_b + 2 * n * 8
        pos += n

    ttree_schema = [
        ("event", "i64"),
        ("pt", "f32"),
        ("eta", "f32"),
        ("phi", "f32"),
        ("mass", "f64"),
        ("met", "f32"),
        ("weight", "f64"),
        ("nJet", "i32"),
        ("Jet_pt", ("counted", "f32", "nJet")),
        ("Jet_eta", ("vector", "f32")),
    ]

    rnt_schema = [
        ("event", "i64"),
        ("pt", "f32"),
        ("eta", "f32"),
        ("phi", "f32"),
        ("mass", "f64"),
        ("met", "f32"),
        ("weight", "f64"),
        ("Jet_pt", ("vector", "f32")),
        ("Jet_eta", ("vector", "f32")),
    ]

    ttree_paths: dict[str, Path] = {}
    rnt_paths: dict[str, Path] = {}

    for codec in codecs:
        level = CODEC_LEVELS[codec]

        t_path = out_dir / f"bench_ttree_{codec}.root"
        with hep_root.FileWriter(
            t_path, compression=codec, level=level, basket_size=basket_size, time=1_795_700_600
        ) as fw:
            def _tree_batches():
                for b in batches:
                    yield {
                        "event": b["event"],
                        "pt": b["pt"],
                        "eta": b["eta"],
                        "phi": b["phi"],
                        "mass": b["mass"],
                        "met": b["met"],
                        "weight": b["weight"],
                        "nJet": b["nJet"],
                        "Jet_pt": hep_root.counted("nJet", hep_root.JaggedArray(b["offsets"], b["jet_pt_flat"])),
                        "Jet_eta": hep_root.vector(hep_root.JaggedArray(b["offsets"], b["jet_eta_flat"])),
                    }

            fw.write_tree_stream("", "Events", ttree_schema, _tree_batches(), title=f"benchmark TTree ({codec})")
        ttree_paths[codec] = t_path

        r_path = out_dir / f"bench_rntuple_{codec}.root"
        with hep_root.RNTupleWriter(
            r_path,
            "Events",
            rnt_schema,
            description=f"benchmark Format 1.0 RNTuple ({codec})",
            compression=codec,
            level=level,
            page_size=basket_size,
            cluster_entries=cluster_entries,
        ) as rw:
            for b in batches:
                rw.fill_batch(
                    {
                        "event": b["event"],
                        "pt": b["pt"],
                        "eta": b["eta"],
                        "phi": b["phi"],
                        "mass": b["mass"],
                        "met": b["met"],
                        "weight": b["weight"],
                        "Jet_pt": hep_root.JaggedArray(b["offsets"], b["jet_pt_flat"]),
                        "Jet_eta": hep_root.JaggedArray(b["offsets"], b["jet_eta_flat"]),
                    }
                )
        rnt_paths[codec] = r_path

    return ttree_paths, rnt_paths, raw_ttree_bytes, raw_rntuple_bytes


def assert_columns_bit_exact(
    label: str,
    names: list[str],
    hep_cols: dict[str, Any],
    uproot_cols: Any,
    hep_root: Any,
    ak: Any | None,
) -> None:
    """Assert strict bit-exact numerical equality between `hep-root` and `uproot` outputs."""
    for name in names:
        h = hep_cols[name]
        u = uproot_cols[name]
        if isinstance(h, hep_root.JaggedArray):
            if ak is None:
                # Compare against uproot object array of numpy arrays
                u_list = list(u)
                if len(u_list) != len(h):
                    raise AssertionError(f"{label}.{name}: len {len(h)} != {len(u_list)}")
                u_counts = np.array([len(row) for row in u_list], dtype=np.int64)
                h_counts = np.diff(h.offsets)
                if not np.array_equal(h_counts, u_counts):
                    raise AssertionError(f"{label}.{name}: jagged counts mismatch")
                u_flat = np.concatenate([np.asarray(row, dtype=h.values.dtype) for row in u_list if len(row) > 0])
                if not np.array_equal(h.values, u_flat, equal_nan=True):
                    raise AssertionError(f"{label}.{name}: jagged values mismatch")
            else:
                u_counts = np.asarray(ak.num(u, axis=1), dtype=np.int64)
                h_counts = np.diff(h.offsets)
                if not np.array_equal(h_counts, u_counts):
                    raise AssertionError(f"{label}.{name}: jagged counts mismatch")
                u_flat = np.asarray(ak.to_numpy(ak.flatten(u, axis=1)))
                if h.values.dtype != u_flat.dtype or not np.array_equal(h.values, u_flat, equal_nan=True):
                    raise AssertionError(f"{label}.{name}: jagged values mismatch ({h.values.dtype} vs {u_flat.dtype})")
        elif ak is not None and type(h).__module__.startswith("awkward"):
            if h.ndim == 1:
                ha, ua = np.asarray(ak.to_numpy(h)), np.asarray(ak.to_numpy(u))
                if ha.dtype != ua.dtype or not np.array_equal(ha, ua, equal_nan=True):
                    raise AssertionError(f"{label}.{name}: ak 1D mismatch")
            else:
                if not np.array_equal(np.asarray(ak.num(h, axis=1)), np.asarray(ak.num(u, axis=1))):
                    raise AssertionError(f"{label}.{name}: ak jagged counts mismatch")
                hf, uf = np.asarray(ak.to_numpy(ak.flatten(h, axis=1))), np.asarray(ak.to_numpy(ak.flatten(u, axis=1)))
                if hf.dtype != uf.dtype or not np.array_equal(hf, uf, equal_nan=True):
                    raise AssertionError(f"{label}.{name}: ak jagged values mismatch")
        else:
            ha = np.asarray(h)
            ua = np.asarray(ak.to_numpy(u)) if (ak is not None and type(u).__module__.startswith("awkward")) else np.asarray(u)
            if ha.dtype != ua.dtype or not np.array_equal(ha, ua, equal_nan=True):
                raise AssertionError(f"{label}.{name}: flat mismatch ({ha.dtype} vs {ua.dtype})")


def time_fn(fn, repeats: int) -> tuple[float, float]:
    """Run 1 warm-up + `repeats` timed runs; return (median_sec, min_sec)."""
    fn()
    samples = []
    for _ in range(repeats):
        gc.collect()
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples), min(samples)


def run_benchmark(args: argparse.Namespace) -> int:
    try:
        import hep_root
    except ImportError as exc:
        print(
            "hep_root is not installed in this Python environment.\n"
            "Install it from PyPI or build from source first, e.g.:\n"
            "  pip install hep-root\n"
            "  # or from a git checkout:\n"
            "  maturin develop --release -m python/Cargo.toml\n"
            f"(ImportError: {exc})",
            file=sys.stderr,
        )
        return 1

    try:
        import uproot
    except ImportError as exc:
        print(f"uproot is required to run this benchmark: pip install uproot awkward ({exc})", file=sys.stderr)
        return 1

    try:
        import awkward as ak
    except ImportError:
        ak = None

    codecs = [c.strip().lower() for c in args.codecs.split(",") if c.strip()]
    for c in codecs:
        if c not in CODEC_LEVELS:
            print(f"unsupported codec {c!r}; choose from {', '.join(CODEC_LEVELS)}", file=sys.stderr)
            return 2

    cpu_cnt = os.cpu_count() or 1
    mt_threads = args.threads if args.threads > 0 else min(cpu_cnt, 8)
    cluster_entries = min(50_000, max(10_000, args.entries // 4))

    print("# hep-root vs uproot Benchmark")
    print()
    print("> Positioning: `hep-root` is built to complement — not replace — `uproot` and `awkward`.")
    print("> Every workload verifies bit-exact numerical equality before recording timings.")
    print()
    print("## Environment")
    print(f"- **OS / Arch**: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"- **CPU**: {cpu_brand()} ({cpu_cnt} logical cores)")
    print(f"- **Python**: {platform.python_version()}")
    print(f"- **Versions**: `hep-root` {hep_root.__version__} | `uproot` {uproot.__version__} | `awkward` {ak.__version__ if ak else 'not installed'} | `numpy` {np.__version__}")
    print(f"- **Workload**: {args.entries:,} entries, {args.repeats} timed repeats (+ 1 warm-up), basket/page target {args.basket_size:,} B, multi-thread setting `{args.threads}` (effective {mt_threads}T)")
    print()

    tmp_ctx = None
    if args.keep_files:
        work_dir = Path(args.keep_files).resolve()
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="hep-root-bench-")
        work_dir = Path(tmp_ctx.name)

    try:
        t_gen = time.perf_counter()
        ttree_paths, rnt_paths, raw_ttree_bytes, raw_rnt_bytes = generate_files(
            hep_root, work_dir, args.entries, codecs, args.basket_size, cluster_entries
        )
        raw_flat_bytes = args.entries * (8 + 4 + 4 + 4 + 8 + 4 + 8 + 4)
        print(f"Generated {len(codecs) * 2} benchmark files in {time.perf_counter() - t_gen:.2f}s (dir: `{work_dir}`).")
        print()

        rows: list[tuple[str, float, float, float, float, float]] = []

        # 1. TTree flat numeric (8 branches, NumPy output for both)
        for codec in codecs:
            path = ttree_paths[codec]
            file_mb = path.stat().st_size / (1024 * 1024)
            raw_mb = raw_flat_bytes / (1024 * 1024)

            def read_up_flat(p=path):
                with uproot.open(p) as f:
                    return f["Events"].arrays(FLAT_BRANCHES, library="np")

            def read_hr_flat_1t(p=path):
                with open_hep_root(hep_root, p, 1) as f:
                    return f.tree("Events").arrays(FLAT_BRANCHES, library="np")

            def read_hr_flat_mt(p=path):
                with open_hep_root(hep_root, p, args.threads) as f:
                    return f.tree("Events").arrays(FLAT_BRANCHES, library="np")

            up_out = read_up_flat()
            hr1_out = read_hr_flat_1t()
            hrm_out = read_hr_flat_mt()
            assert_columns_bit_exact(f"TTree-flat-{codec}(1T)", FLAT_BRANCHES, hr1_out, up_out, hep_root, ak)
            assert_columns_bit_exact(f"TTree-flat-{codec}(MT)", FLAT_BRANCHES, hrm_out, up_out, hep_root, ak)
            del up_out, hr1_out, hrm_out

            t_up, _ = time_fn(read_up_flat, args.repeats)
            t_1t, _ = time_fn(read_hr_flat_1t, args.repeats)
            t_mt, _ = time_fn(read_hr_flat_mt, args.repeats)
            rows.append((f"TTree flat ({codec.upper()}, np)", file_mb, raw_mb, t_up, t_1t, t_mt))

        # 2. TTree flat + jagged (10 branches)
        if ak is not None:
            for codec in codecs:
                path = ttree_paths[codec]
                file_mb = path.stat().st_size / (1024 * 1024)
                raw_mb = raw_ttree_bytes / (1024 * 1024)

                def read_up_all(p=path):
                    with uproot.open(p) as f:
                        return f["Events"].arrays(ALL_TTREE_BRANCHES, library="ak")

                def read_hr_all_1t(p=path):
                    with open_hep_root(hep_root, p, 1) as f:
                        return f.tree("Events").arrays(ALL_TTREE_BRANCHES, library="ak")

                def read_hr_all_mt(p=path):
                    with open_hep_root(hep_root, p, args.threads) as f:
                        return f.tree("Events").arrays(ALL_TTREE_BRANCHES, library="ak")

                up_out = read_up_all()
                hr1_out = read_hr_all_1t()
                hrm_out = read_hr_all_mt()
                assert_columns_bit_exact(f"TTree-all-{codec}(1T)", ALL_TTREE_BRANCHES, hr1_out, up_out, hep_root, ak)
                assert_columns_bit_exact(f"TTree-all-{codec}(MT)", ALL_TTREE_BRANCHES, hrm_out, up_out, hep_root, ak)
                del up_out, hr1_out, hrm_out

                t_up, _ = time_fn(read_up_all, args.repeats)
                t_1t, _ = time_fn(read_hr_all_1t, args.repeats)
                t_mt, _ = time_fn(read_hr_all_mt, args.repeats)
                rows.append((f"TTree flat+jagged ({codec.upper()}, ak)", file_mb, raw_mb, t_up, t_1t, t_mt))

        # 3. Format 1.0 RNTuple flat + jagged (9 fields)
        if ak is not None:
            for codec in codecs:
                path = rnt_paths[codec]
                file_mb = path.stat().st_size / (1024 * 1024)
                raw_mb = raw_rnt_bytes / (1024 * 1024)

                def read_up_rnt(p=path):
                    with uproot.open(p) as f:
                        return f["Events"].arrays(ALL_RNTUPLE_FIELDS, library="ak")

                def read_hr_rnt_1t(p=path):
                    with open_hep_root(hep_root, p, 1) as f:
                        return f.rntuple("Events").arrays(ALL_RNTUPLE_FIELDS, library="ak")

                def read_hr_rnt_mt(p=path):
                    with open_hep_root(hep_root, p, args.threads) as f:
                        return f.rntuple("Events").arrays(ALL_RNTUPLE_FIELDS, library="ak")

                up_out = read_up_rnt()
                hr1_out = read_hr_rnt_1t()
                hrm_out = read_hr_rnt_mt()
                assert_columns_bit_exact(f"RNTuple-{codec}(1T)", ALL_RNTUPLE_FIELDS, hr1_out, up_out, hep_root, ak)
                assert_columns_bit_exact(f"RNTuple-{codec}(MT)", ALL_RNTUPLE_FIELDS, hrm_out, up_out, hep_root, ak)
                del up_out, hr1_out, hrm_out

                t_up, _ = time_fn(read_up_rnt, args.repeats)
                t_1t, _ = time_fn(read_hr_rnt_1t, args.repeats)
                t_mt, _ = time_fn(read_hr_rnt_mt, args.repeats)
                rows.append((f"RNTuple v1.0 ({codec.upper()}, ak)", file_mb, raw_mb, t_up, t_1t, t_mt))

        print("## Results (median of repeats; bit-exact output verified)")
        print()
        mt_hdr = f"hep-root {mt_threads}T"
        print(
            f"| Workload | File (MB) | `uproot` (ms / MB/s) | `hep-root` 1T (ms / MB/s) | `{mt_hdr}` (ms / MB/s) | Speedup (1T / {mt_threads}T) |"
        )
        print("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for name, file_mb, raw_mb, t_up, t_1t, t_mt in rows:
            up_mbs = raw_mb / t_up if t_up > 0 else float("inf")
            h1_mbs = raw_mb / t_1t if t_1t > 0 else float("inf")
            hm_mbs = raw_mb / t_mt if t_mt > 0 else float("inf")
            sp_1t = t_up / t_1t if t_1t > 0 else float("inf")
            sp_mt = t_up / t_mt if t_mt > 0 else float("inf")
            print(
                f"| {name} | {file_mb:.2f} | "
                f"{t_up * 1e3:.1f} ms ({up_mbs:.0f} MB/s) | "
                f"{t_1t * 1e3:.1f} ms ({h1_mbs:.0f} MB/s) | "
                f"{t_mt * 1e3:.1f} ms ({hm_mbs:.0f} MB/s) | "
                f"{sp_1t:.2f}x / {sp_mt:.2f}x |"
            )
        print()
        print("_Throughput is reported in uncompressed decoded MB/s._")
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entries", type=int, default=250_000, help="number of entries per benchmark file (default: 250000)")
    parser.add_argument("--repeats", type=int, default=5, help="timed repeats per measurement after 1 warm-up (default: 5)")
    parser.add_argument("--threads", type=int, default=0, help="multi-threaded decompression thread count (0 = auto, default: 0)")
    parser.add_argument("--basket-size", type=int, default=65_536, help="target uncompressed basket/page size in bytes (default: 65536)")
    parser.add_argument("--codecs", default="lz4,zstd,zlib", help="comma-separated codecs to test (default: lz4,zstd,zlib)")
    parser.add_argument("--keep-files", default=None, help="optional directory to write and keep generated benchmark .root files")
    args = parser.parse_args()
    if args.entries <= 0 or args.repeats <= 0 or args.basket_size <= 0:
        parser.error("--entries, --repeats, and --basket-size must be positive")
    return run_benchmark(args)


if __name__ == "__main__":
    sys.exit(main())
