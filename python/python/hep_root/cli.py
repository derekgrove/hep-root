"""Command-line interface for ``hep-root`` (zero ROOT / C++ installation required).

Subcommands:
- ``hep-root ls <file.root>`` — list keys, classes, sizes, tree/RNTuple entry counts
- ``hep-root fit <fitDiagnostics.root> [key]`` — inspect ``RooFitResult`` parameters, pulls, correlations
- ``hep-root eff <file.root> [key]`` — display ``TEfficiency`` tables with exact ROOT intervals
- ``hep-root diff <a.root> <b.root>`` — compare keys, histograms, profiles, efficiencies, and ``RooWorkspace``s
- ``hep-root merge <out.root> <in1.root> <in2.root> ...`` — ``hadd``-style pure-Rust merging
- ``hep-root to-rntuple <in.root>:<tree> <out.root>[:<name>]`` — stream ``TTree`` → Format 1.0 ``ROOT::RNTuple``
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Any, Sequence

import numpy as np

import hep_root

_MAX_DIR_DEPTH = 32


def _fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    val = float(n)
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        val /= 1024.0
        if val < 1024.0 or unit == "TiB":
            return f"{val:.1f} {unit}"
    return f"{n} B"


def _join_path(prefix: str, name: str) -> str:
    return f"{prefix}/{name}" if prefix else name


def _walk_keys(
    rf: hep_root.RootFile,
    directory: str = "",
    *,
    latest: bool = True,
    recursive: bool = True,
    max_depth: int = _MAX_DIR_DEPTH,
    _depth: int = 0,
    _visited: set[int] | None = None,
) -> list[tuple[str, hep_root.KeyInfo]]:
    if _depth > max_depth:
        return []
    visited = set() if _visited is None else _visited
    entries: list[tuple[str, hep_root.KeyInfo]] = []
    for key in rf.keys(directory, latest=latest):
        full = _join_path(directory, key.name)
        entries.append((full, key))
        if recursive and key.kind == "Directory" and key.seek_key not in visited and _depth < max_depth:
            visited.add(key.seek_key)
            entries.extend(
                _walk_keys(
                    rf,
                    full,
                    latest=latest,
                    recursive=True,
                    max_depth=max_depth,
                    _depth=_depth + 1,
                    _visited=visited,
                )
            )
    return entries


def _split_spec(spec: str, *, require_key: bool) -> tuple[str, str | None]:
    # For URLs (scheme://authority/path:tree), ignore colons inside `scheme://authority`.
    search_start = 0
    scheme_pos = spec.find("://")
    if scheme_pos != -1:
        after_scheme = scheme_pos + 3
        slash = spec.find("/", after_scheme)
        if slash == -1:
            if require_key:
                raise ValueError(f"expected <file.root>:<path>, got {spec!r}")
            return spec, None
        search_start = slash
    rel = spec[search_start:].rfind(":")
    idx = (search_start + rel) if rel != -1 else -1
    if idx == -1 or (search_start == 0 and idx == 1 and len(spec) > 2 and spec[0].isalpha() and spec[2] in ("\\", "/")):
        if require_key:
            raise ValueError(f"expected <file.root>:<path>, got {spec!r}")
        return spec, None
    file_part = spec[:idx]
    key_part = spec[idx + 1 :]
    if not file_part or not key_part:
        raise ValueError(f"invalid <file.root>:<path> specification {spec!r}")
    return file_part, key_part


def _cmd_ls(args: argparse.Namespace) -> int:
    if args.max_depth < 0:
        raise ValueError(f"--max-depth must be non-negative, got {args.max_depth}")
    with hep_root.open(args.file) as rf:
        start_dir = (args.dir or "").strip("/")
        rows = _walk_keys(
            rf,
            start_dir,
            latest=not args.all_cycles,
            recursive=not args.no_recursive,
            max_depth=args.max_depth,
        )
        if not rows:
            print("(empty)")
            return 0

        display_rows: list[tuple[str, str, str, str]] = []
        for full, key in rows:
            label = f"{full};{key.cycle}"
            size_str = f"{_fmt_bytes(key.obj_len)} ({_fmt_bytes(key.nbytes)} disk)"
            extra = ""
            if key.kind == "Tree":
                try:
                    t = rf.tree(full)
                    extra = f"entries={t.entries} branches={len(t.branches)}"
                except Exception:
                    extra = "entries=?"
            elif key.kind == "RNTuple":
                try:
                    nt = rf.rntuple(full)
                    extra = f"entries={nt.entries} clusters={nt.clusters} fields={len(nt.top_fields)}"
                except Exception:
                    extra = "entries=?"
            display_rows.append((label, key.class_name, size_str, extra))

        w0 = max(len("KEY"), *(len(r[0]) for r in display_rows))
        w1 = max(len("CLASS"), *(len(r[1]) for r in display_rows))
        w2 = max(len("SIZE"), *(len(r[2]) for r in display_rows))
        print(f"{'KEY':<{w0}}  {'CLASS':<{w1}}  {'SIZE':<{w2}}  DETAILS")
        for k_s, c_s, s_s, ex_s in display_rows:
            line = f"{k_s:<{w0}}  {c_s:<{w1}}  {s_s:<{w2}}"
            if ex_s:
                line = f"{line}  {ex_s}"
            print(line)
    return 0


def _print_fit_result(path: str, fit: hep_root.FitResult, top: int) -> None:
    header = f"FitResult {path} ({fit.name})"
    if fit.title:
        header += f" — {fit.title}"
    print(header)
    print(
        f"  status={fit.status}  covQual={fit.covariance_quality}  "
        f"minNll={fit.min_nll:.6g}  edm={fit.edm:.6g}  invalidNll={fit.invalid_nll}"
    )
    if fit.status_history:
        hist_str = ", ".join(f"{lbl}={code}" for lbl, code in fit.status_history)
        print(f"  statusHistory: {hist_str}")

    init_map = {v.name: v for v in fit.initial_parameters}
    pulls: list[tuple[float, str, float, float, float]] = []

    if fit.final_parameters:
        print("  Final parameters:")
        name_w = max(len("NAME"), *(len(v.name) for v in fit.final_parameters))
        print(f"    {'NAME':<{name_w}}  {'VALUE':>12}  {'ERROR':>22}  {'RANGE':>22}  {'PULL':>8}")
        for v in fit.final_parameters:
            if v.has_asym_error:
                err_s = f"{v.error_low:+.4g}/{v.error_high:+.4g}"
            elif v.has_error:
                err_s = f"+/- {v.error:.4g}"
            else:
                err_s = "const" if v.constant else "-"
            rng_s = f"[{v.min:.4g}, {v.max:.4g}]"
            pull_s = ""
            init_v = init_map.get(v.name)
            if init_v is not None and init_v.has_error and init_v.error > 0.0:
                pull = (v.value - init_v.value) / init_v.error
                pull_s = f"{pull:+.3f}"
                pulls.append((abs(pull), v.name, pull, v.value, v.error))
            elif init_v is not None and v.has_error and v.error > 0.0:
                pull = (v.value - init_v.value) / v.error
                pull_s = f"{pull:+.3f}"
                pulls.append((abs(pull), v.name, pull, v.value, v.error))
            print(f"    {v.name:<{name_w}}  {v.value:>12.6g}  {err_s:>22}  {rng_s:>22}  {pull_s:>8}")

    if pulls and top > 0:
        pulls.sort(key=lambda item: item[0], reverse=True)
        print(f"  Top {min(top, len(pulls))} pulls:")
        for _, pname, pull, val, err in pulls[:top]:
            print(f"    {pname}: pull={pull:+.3f} (val={val:.6g}, err={err:.4g})")

    n = len(fit.final_parameters)
    if fit.correlation.ndim == 2 and fit.correlation.shape == (n, n) and n >= 2 and top > 0:
        corrs: list[tuple[float, str, str, float]] = []
        names = [v.name for v in fit.final_parameters]
        for i in range(n):
            for j in range(i + 1, n):
                c = float(fit.correlation[i, j])
                if math.isfinite(c):
                    corrs.append((abs(c), names[i], names[j], c))
        corrs.sort(key=lambda item: item[0], reverse=True)
        if corrs:
            print(f"  Top {min(top, len(corrs))} off-diagonal correlations:")
            for _, a, b, c in corrs[:top]:
                print(f"    corr({a}, {b}) = {c:+.4f}")


def _cmd_fit(args: argparse.Namespace) -> int:
    with hep_root.open(args.file) as rf:
        if args.key:
            targets = [args.key]
        else:
            targets = [p for p, k in _walk_keys(rf) if k.kind == "FitResult"]
            if not targets:
                print(f"error: no RooFitResult keys found in {args.file}", file=sys.stderr)
                return 1
        for i, key_path in enumerate(targets):
            if i > 0:
                print()
            fit = rf.fit_result(key_path)
            _print_fit_result(key_path, fit, args.top)
    return 0


def _print_efficiency(path: str, eff: hep_root.Efficiency, *, all_bins: bool = False) -> None:
    print(f"TEfficiency {path} ({eff.name})")
    print(
        f"  dim={eff.dimension}D  statistic={eff.statistic}  "
        f"CL={eff.confidence_level:.6g}  weighted={eff.uses_weights}"
    )
    vals = eff.values(flow=all_bins)
    lo = eff.errors_low(flow=all_bins)
    hi = eff.errors_high(flow=all_bins)
    passed = eff.passed.values(flow=all_bins)
    total = eff.total.values(flow=all_bins)
    offset = 0 if all_bins else 1

    if eff.dimension == 1:
        edges = eff.total.axes[0].edges
        nbins = eff.total.axes[0].bins
        print(f"  {'BIN':>4}  {'RANGE':>22}  {'PASSED':>10}  {'TOTAL':>10}  {'EFF':>10}  {'-ERR':>10}  {'+ERR':>10}")
        for i in range(vals.shape[0]):
            b = i + offset
            if b == 0:
                rng = "underflow"
            elif b == nbins + 1:
                rng = "overflow"
            else:
                rng = f"[{edges[b - 1]:.4g}, {edges[b]:.4g})"
            print(
                f"  {b:>4}  {rng:>22}  {passed[i]:>10.4g}  {total[i]:>10.4g}  "
                f"{vals[i]:>10.6f}  {-lo[i]:>+10.6f}  {hi[i]:>+10.6f}"
            )
    elif eff.dimension == 2:
        print(f"  {'BIN':>10}  {'PASSED':>10}  {'TOTAL':>10}  {'EFF':>10}  {'-ERR':>10}  {'+ERR':>10}")
        for ix in range(vals.shape[0]):
            for iy in range(vals.shape[1]):
                print(
                    f"  ({ix + offset},{iy + offset})".rjust(12)
                    + f"  {passed[ix, iy]:>10.4g}  {total[ix, iy]:>10.4g}  "
                    + f"{vals[ix, iy]:>10.6f}  {-lo[ix, iy]:>+10.6f}  {hi[ix, iy]:>+10.6f}"
                )
    else:
        print(f"  {'BIN':>12}  {'PASSED':>10}  {'TOTAL':>10}  {'EFF':>10}  {'-ERR':>10}  {'+ERR':>10}")
        for ix in range(vals.shape[0]):
            for iy in range(vals.shape[1]):
                for iz in range(vals.shape[2]):
                    print(
                        f"  ({ix + offset},{iy + offset},{iz + offset})".rjust(14)
                        + f"  {passed[ix, iy, iz]:>10.4g}  {total[ix, iy, iz]:>10.4g}  "
                        + f"{vals[ix, iy, iz]:>10.6f}  {-lo[ix, iy, iz]:>+10.6f}  {hi[ix, iy, iz]:>+10.6f}"
                    )


def _cmd_eff(args: argparse.Namespace) -> int:
    with hep_root.open(args.file) as rf:
        if args.key:
            targets = [args.key]
        else:
            targets = [p for p, k in _walk_keys(rf) if k.kind == "Efficiency"]
            if not targets:
                print(f"error: no TEfficiency keys found in {args.file}", file=sys.stderr)
                return 1
        for i, key_path in enumerate(targets):
            if i > 0:
                print()
            eff = rf.efficiency(key_path)
            _print_efficiency(key_path, eff, all_bins=args.all_bins)
    return 0


def _array_max_diff(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    both_nan = np.isnan(af) & np.isnan(bf)
    if np.any(np.isnan(af) ^ np.isnan(bf)):
        return float("nan")
    diffs = np.where(both_nan, 0.0, np.abs(af - bf))
    return float(np.max(diffs))


def _axes_equal(a: list[hep_root.Axis], b: list[hep_root.Axis], dim: int) -> bool:
    for ax, bx in zip(a[:dim], b[:dim]):
        if ax.bins != bx.bins or ax.edges.shape != bx.edges.shape or not np.array_equal(ax.edges, bx.edges):
            return False
    return True


def _diff_workspace_lines(path: str, wd: hep_root.WorkspaceDiff) -> list[str]:
    lines: list[str] = [f"~ Workspace {path}:"]
    for v in wd.variables_added:
        lines.append(f"    + variable {v.name} = {v.value:.6g}")
    for v in wd.variables_removed:
        lines.append(f"    - variable {v.name} = {v.value:.6g}")
    for vd in wd.variables_changed:
        flags = [
            f
            for f, flag in (
                ("value", vd.value_changed),
                ("error", vd.error_changed),
                ("range", vd.range_changed),
                ("constant", vd.constant_changed),
            )
            if flag
        ]
        lines.append(
            f"    ~ variable {vd.name} ({','.join(flags)}): "
            f"{vd.old.value:.6g} -> {vd.new.value:.6g}"
        )
    for c in wd.categories_added:
        lines.append(f"    + category {c.name}")
    for c in wd.categories_removed:
        lines.append(f"    - category {c.name}")
    for cd in wd.categories_changed:
        flags = [f for f, flag in (("states", cd.states_changed), ("index", cd.index_changed)) if flag]
        lines.append(f"    ~ category {cd.name} ({','.join(flags)})")
    for n in wd.nodes_added:
        lines.append(f"    + node {n.name} ({n.class_name})")
    for n in wd.nodes_removed:
        lines.append(f"    - node {n.name} ({n.class_name})")
    for nd in wd.nodes_changed:
        lines.append(f"    ~ node {nd.name}: {nd.old_class} -> {nd.new_class}")
    for ds in wd.datasets_added:
        lines.append(f"    + dataset {ds.name} ({ds.class_name})")
    for ds in wd.datasets_removed:
        lines.append(f"    - dataset {ds.name} ({ds.class_name})")
    for dd in wd.datasets_changed:
        lines.append(
            f"    ~ dataset {dd.name}: entries {dd.old.entries} -> {dd.new.entries}, "
            f"sumEntries {dd.old.sum_entries} -> {dd.new.sum_entries}"
        )
    for s in wd.snapshots_added:
        lines.append(f"    + snapshot {s.name}")
    for s in wd.snapshots_removed:
        lines.append(f"    - snapshot {s.name}")
    for sd in wd.snapshots_changed:
        lines.append(
            f"    ~ snapshot {sd.name}: +{len(sd.members_added)} -{len(sd.members_removed)} "
            f"changed_vars={len(sd.variables_changed)}"
        )
    return lines


def _cmd_diff(args: argparse.Namespace) -> int:
    tol = float(args.tol)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"--tol must be a finite non-negative number, got {args.tol!r}")
    diffs: list[str] = []
    with hep_root.open(args.file_a) as fa, hep_root.open(args.file_b) as fb:
        keys_a = dict(_walk_keys(fa))
        keys_b = dict(_walk_keys(fb))
        all_paths = list(dict.fromkeys([*keys_a.keys(), *keys_b.keys()]))

        for p in all_paths:
            ka = keys_a.get(p)
            kb = keys_b.get(p)
            if ka is None and kb is not None:
                diffs.append(f"+ {p} ({kb.class_name})")
                continue
            if kb is None and ka is not None:
                diffs.append(f"- {p} ({ka.class_name})")
                continue
            assert ka is not None and kb is not None
            if ka.class_name != kb.class_name:
                diffs.append(f"~ {p}: class {ka.class_name} -> {kb.class_name}")
                continue

            kind = ka.kind
            try:
                if kind in ("Histogram1D", "Histogram2D", "Histogram3D"):
                    ha, hb = fa.histogram(p), fb.histogram(p)
                    if not _axes_equal(ha.axes, hb.axes, ha.dimension):
                        diffs.append(f"~ {p} ({ka.class_name}): axes differ")
                    else:
                        md = _array_max_diff(ha.contents, hb.contents)
                        sd = float(np.sum(hb.contents) - np.sum(ha.contents))
                        entries_diff = abs(ha.entries - hb.entries) > tol or (
                            math.isnan(ha.entries) != math.isnan(hb.entries)
                        )
                        if entries_diff or (md is not None and (math.isnan(md) or md > tol)):
                            diffs.append(
                                f"~ {p} ({ka.class_name}): entries {ha.entries:g} -> {hb.entries:g}, "
                                f"max_abs_diff={md:.6g}, sum_diff={sd:+.6g}"
                            )
                elif kind in ("Profile1D", "Profile2D", "Profile3D"):
                    pa_, pb_ = fa.profile(p), fb.profile(p)
                    if not _axes_equal(pa_.histogram.axes, pb_.histogram.axes, pa_.histogram.dimension):
                        diffs.append(f"~ {p} ({ka.class_name}): axes differ")
                    else:
                        md = _array_max_diff(pa_.values(flow=True), pb_.values(flow=True))
                        me = _array_max_diff(pa_.bin_entries, pb_.bin_entries)
                        if (md is not None and (math.isnan(md) or md > tol)) or (
                            me is not None and (math.isnan(me) or me > tol)
                        ):
                            diffs.append(
                                f"~ {p} ({ka.class_name}): max_val_diff={md:.6g}, max_entries_diff={me:.6g}"
                            )
                elif kind == "Efficiency":
                    ea, eb = fa.efficiency(p), fb.efficiency(p)
                    md = _array_max_diff(ea.values(flow=True), eb.values(flow=True))
                    if (
                        ea.statistic != eb.statistic
                        or abs(ea.confidence_level - eb.confidence_level) > tol
                        or (md is not None and (math.isnan(md) or md > tol))
                    ):
                        diffs.append(
                            f"~ {p} (TEfficiency): stat={ea.statistic}->{eb.statistic}, max_eff_diff={md:.6g}"
                        )
                elif kind == "Parameter":
                    va, vb = fa.parameter(p).value, fb.parameter(p).value
                    if isinstance(va, float) and isinstance(vb, float):
                        if math.isnan(va) != math.isnan(vb) or (not math.isnan(va) and abs(va - vb) > tol):
                            diffs.append(f"~ {p} ({ka.class_name}): {va!r} -> {vb!r}")
                    elif va != vb:
                        diffs.append(f"~ {p} ({ka.class_name}): {va!r} -> {vb!r}")
                elif kind == "ObjString":
                    sa, sb = fa.obj_string(p), fb.obj_string(p)
                    if sa != sb:
                        diffs.append(f"~ {p} (TObjString): {sa!r} -> {sb!r}")
                elif kind == "Named":
                    na, nb = fa.named(p), fb.named(p)
                    if na != nb:
                        diffs.append(f"~ {p} (TNamed): {na!r} -> {nb!r}")
                elif kind == "Workspace":
                    wa, wb = fa.workspace(p), fb.workspace(p)
                    wd = wa.diff(wb)
                    if not wd.is_empty():
                        diffs.extend(_diff_workspace_lines(p, wd))
            except NotImplementedError as exc:
                # If an object cannot be decoded (e.g. buffered TH1), only flag a diff if metadata sizes differ.
                if ka.obj_len != kb.obj_len:
                    diffs.append(f"~ {p} ({ka.class_name}): skipped ({exc}); obj_len {ka.obj_len} -> {kb.obj_len}")

    if not diffs:
        print("No differences found.")
        return 0
    for line in diffs:
        print(line)
    return 1 if args.exit_code else 0


def _cmd_merge(args: argparse.Namespace) -> int:
    conflict = "error" if args.on_conflict in ("error", "error-on-mismatch", "error_on_mismatch") else "keep_first"
    report = hep_root.merge(
        args.inputs,
        args.output,
        compression=args.compression,
        level=args.level,
        metadata_conflict=conflict,
        fast_tree_copy=not args.no_fast_copy,
        large_file_threshold=args.large_file_threshold,
        unsupported_policy="skip" if args.skip_unsupported else "error",
    )
    skipped_note = f", {len(report.objects_skipped)} skipped" if report.objects_skipped else ""
    print(
        f"Merged {report.files_merged} file(s) -> {args.output}: "
        f"{report.directories_created} dirs, {report.objects_merged} objects, "
        f"{report.trees_merged} trees ({report.trees_fast_copied} fast-copied, {report.trees_reencoded} re-encoded), "
        f"{report.rntuples_merged} RNTuples{skipped_note}"
    )
    return 0


def _cmd_to_rntuple(args: argparse.Namespace) -> int:
    if len(args.specs) < 2:
        raise ValueError("to-rntuple requires at least one <in.root>:<tree> and one <out.root>[:<name>]")
    in_specs = args.specs[:-1]
    out_spec = args.specs[-1]

    in_files: list[str] = []
    tree_path: str | None = None
    for spec in in_specs:
        fpath, tpath = _split_spec(spec, require_key=True)
        assert tpath is not None
        if tree_path is None:
            tree_path = tpath
        elif tree_path != tpath:
            raise ValueError(
                f"all input specifications must name the same tree path ({tree_path!r} vs {tpath!r})"
            )
        in_files.append(fpath)
    assert tree_path is not None

    out_path, ntuple_name = _split_spec(out_spec, require_key=False)
    branches = [b.strip() for b in args.branches.split(",") if b.strip()] if args.branches else None
    inputs_arg: Any = in_files[0] if len(in_files) == 1 else in_files
    report = hep_root.tree_to_rntuple(
        inputs_arg,
        tree_path,
        out_path,
        ntuple_name=ntuple_name,
        compression=args.compression,
        level=args.level,
        cluster_entries=args.cluster_entries,
        branches=branches,
        jagged_container="rvec" if args.rvec else "vector",
        unsupported_policy="skip" if args.skip_unsupported else "error",
    )
    print(
        f"Converted {report.entries} entries -> {out_path}"
        f"{f':{ntuple_name}' if ntuple_name else ''}: "
        f"{len(report.fields_converted)} fields, {len(report.branches_skipped)} skipped, "
        f"{report.clusters} clusters"
    )
    return 0


def _cmd_proxy(args: argparse.Namespace) -> int:
    st = hep_root.proxy_status(args.path)
    print(f"state:    {st.state}")
    print(f"usable:   {str(st.usable).lower()}")
    if st.path:
        print(f"path:     {st.path}")
    if st.identity:
        print(f"identity: {st.identity}")
    if st.organisation:
        print(f"vo:       {st.organisation}")
    if st.expires:
        print(f"expires:  {st.expires}")
    if st.warning:
        print(f"warning:  {st.warning}")
    print(f"message:  {st.message}")
    return 0 if st.usable else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hep-root",
        description="Pure-Rust ROOT file inspector, differ, merger, and TTree -> RNTuple converter.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"hep-root {hep_root.__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ls = sub.add_parser("ls", help="List keys, classes, sizes, and entry counts in a ROOT file")
    p_ls.add_argument("file", help="Input ROOT file path or URL")
    p_ls.add_argument("--dir", default="", help="Start listing inside subdirectory path")
    p_ls.add_argument("--all-cycles", action="store_true", help="Show all key cycles instead of latest only")
    p_ls.add_argument("-r", "--recursive", action="store_true", default=True, help="Recurse into subdirectories (default)")
    p_ls.add_argument("--no-recursive", action="store_true", help="List only the requested directory")
    p_ls.add_argument("--max-depth", type=int, default=_MAX_DIR_DEPTH, help="Maximum subdirectory depth to descend (default: 32)")
    p_ls.set_defaults(func=_cmd_ls)

    p_fit = sub.add_parser("fit", help="Inspect RooFitResult status, parameters, pulls, and correlations")
    p_fit.add_argument("file", help="Input ROOT file path or URL")
    p_fit.add_argument("key", nargs="?", default=None, help="Key path of RooFitResult (auto-discovered if omitted)")
    p_fit.add_argument("--top", type=int, default=10, help="Number of top pulls and correlations to display")
    p_fit.set_defaults(func=_cmd_fit)

    p_eff = sub.add_parser("eff", help="Display TEfficiency table with exact ROOT confidence intervals")
    p_eff.add_argument("file", help="Input ROOT file path or URL")
    p_eff.add_argument("key", nargs="?", default=None, help="Key path of TEfficiency (auto-discovered if omitted)")
    p_eff.add_argument("--all-bins", action="store_true", help="Include underflow and overflow bins")
    p_eff.set_defaults(func=_cmd_eff)

    p_diff = sub.add_parser("diff", help="Diff two ROOT files (keys, histograms, profiles, efficiencies, workspaces)")
    p_diff.add_argument("file_a", help="Baseline ROOT file")
    p_diff.add_argument("file_b", help="Comparison ROOT file")
    p_diff.add_argument("--exit-code", action="store_true", help="Exit with code 1 if differences exist")
    p_diff.add_argument("--tol", type=float, default=0.0, help="Absolute floating-point tolerance (default: 0)")
    p_diff.set_defaults(func=_cmd_diff)

    p_merge = sub.add_parser("merge", help="Merge multiple ROOT files (hadd-style) in pure Rust")
    p_merge.add_argument("output", help="Output ROOT file path")
    p_merge.add_argument("inputs", nargs="+", help="Input ROOT file paths")
    p_merge.add_argument(
        "--compression",
        default="lz4",
        choices=["none", "zlib", "lz4", "zstd"],
        help="Output compression codec (default: lz4)",
    )
    p_merge.add_argument("--level", type=int, default=None, help="Compression level")
    p_merge.add_argument(
        "--on-conflict",
        default="keep-first",
        choices=["keep-first", "keep_first", "error"],
        help="Metadata key conflict policy (default: keep-first)",
    )
    p_merge.add_argument(
        "--skip-unsupported",
        action="store_true",
        help="Skip unsupported object classes instead of failing",
    )
    p_merge.add_argument("--no-fast-copy", action="store_true", help="Disable fast raw compressed TBasket copy")
    p_merge.add_argument(
        "--large-file-threshold",
        type=int,
        default=None,
        help="Byte offset threshold for 64-bit TFile upgrade",
    )
    p_merge.set_defaults(func=_cmd_merge)

    p_rnt = sub.add_parser("to-rntuple", help="Convert TTree(s) to a Format 1.0 ROOT::RNTuple")
    p_rnt.add_argument(
        "specs",
        nargs="+",
        metavar="SPEC",
        help="One or more <in.root>:<tree> followed by <out.root>[:<name>]",
    )
    p_rnt.add_argument(
        "--compression",
        default="zstd",
        choices=["none", "zlib", "lz4", "zstd"],
        help="RNTuple compression codec (default: zstd)",
    )
    p_rnt.add_argument("--level", type=int, default=None, help="Compression level")
    p_rnt.add_argument(
        "--cluster-entries",
        type=int,
        default=65536,
        help="Target entries per RNTuple cluster (default: 65536)",
    )
    p_rnt.add_argument("--branches", default=None, help="Comma-separated subset of branch paths to convert")
    p_rnt.add_argument(
        "--skip-unsupported",
        action="store_true",
        help="Skip unsupported leaf branches instead of failing",
    )
    p_rnt.add_argument(
        "--rvec",
        action="store_true",
        help="Emit ROOT::VecOps::RVec<T> instead of std::vector<T> for jagged branches",
    )
    p_rnt.set_defaults(func=_cmd_to_rntuple)

    p_proxy = sub.add_parser("proxy", help="Inspect the local RFC 3820 VOMS grid proxy certificate")
    p_proxy.add_argument("path", nargs="?", default=None, help="Optional proxy file path")
    p_proxy.set_defaults(func=_cmd_proxy)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``hep-root`` CLI."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        return int(exc.code) if isinstance(exc.code, int) else 1
    try:
        return int(args.func(args))
    except (OSError, KeyError, ValueError, NotImplementedError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
