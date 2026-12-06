"""Compare hep-root's reading of RNTuples with uproot's and with ROOT's RNTupleReader, value by value.

    cargo build --release --example rntuple_json
    python compare_rntuple.py <path to target/release/examples/rntuple_json> [--first N] [--last M]
        [--root <path to the root executable> [--library <ACLiC library of make_rntuple_fixtures.C>]] <file.root> ...

For each file, `rntuple_json` prints every RNTuple with the values of each top-level field over entries first..last;
uproot reads the same fields and entries, and with --root so does ROOT (the macro rntuple_root_json.C next to this
script, run by that executable; --library loads the dictionaries of the fixtures' classes first). Every value is
compared exactly (floats as doubles, NaN equal to NaN). A field a reader refuses or fails on is listed with the
reason. One block per file, then the totals for each reference.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile


def plain(value):
    """An uproot value as rntuple_json writes it: lists, dicts, numbers, strings, None."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if hasattr(value, "item"):
        return value.item()
    return value


def number(v):
    if isinstance(v, str) and v in ("nan", "inf", "-inf"):
        return float(v)
    return v


def members(record):
    """A record's members as (name, value) pairs, with the members of its base classes (`:_0`, `:_1`, ...) in their
    place, as uproot lists them."""
    out = []
    for name, value in record.items():
        if name == "_typename":
            continue
        if name.startswith(":_") and isinstance(value, dict):
            out.extend(members(value))
        else:
            out.append((name, value))
    return out


def compare(ours, theirs, where, out):
    """Count the values compared (leaves) and append differences to out. uproot's conventions are accepted: base
    class members inside the record (a clash of names prefixed `Base::`), a record without members as an empty list,
    std::pair and std::tuple as lists, std::unique_ptr as a list of zero or one item."""
    if isinstance(ours, dict) and isinstance(theirs, list):
        if not theirs and not members(ours):
            return 0
        if all(k == f"_{i}" for i, k in enumerate(ours)):
            ours = list(ours.values())
    if isinstance(theirs, list) and not isinstance(ours, list) and len(theirs) <= 1:
        # uproot reads std::unique_ptr as a list of zero or one item.
        if not theirs:
            if ours is not None:
                out.append(f"{where}: {ours!r} against []")
            return 0
        return compare(ours, theirs[0], where, out)
    if isinstance(theirs, dict) and isinstance(ours, dict):
        # Base classes in place (ROOT nests them as ":_0", uproot does not); uproot prefixes a clash of names.
        mine, other = members(ours), members(theirs)
        names = [k.rsplit("::", 1)[-1] for k, _ in other]
        if [n for n, _ in mine] != names and sorted(n for n, _ in mine) != sorted(names):
            out.append(f"{where}: members {[n for n, _ in mine]} against {[k for k, _ in other]}")
            return 0
        count = 0
        for (key, value), name in zip(other, names):
            # The first of ours with that name not yet matched (names clash only between base classes).
            i = next(i for i, (n, _) in enumerate(mine) if n == name)
            count += compare(mine.pop(i)[1], value, f"{where}.{key}", out)
        return count
    if isinstance(theirs, list) and isinstance(ours, list):
        if len(theirs) != len(ours):
            out.append(f"{where}: {len(ours)} items against {len(theirs)}")
            return 0
        return sum(compare(a, b, f"{where}[{i}]", out) for i, (a, b) in enumerate(zip(ours, theirs)))
    a, b = number(ours), number(theirs)
    if isinstance(b, bool) or isinstance(a, bool):
        same = bool(a) == bool(b) and type(a) is type(b)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        same = (math.isnan(a) and math.isnan(b)) if isinstance(a, float) and math.isnan(a) else a == b
    else:
        same = a == b
    if not same:
        out.append(f"{where}: {ours!r} against {theirs!r}")
    return 1


def run_root(root, libraries, path, first, last, only, emulate):
    """rntuple_root_json.C over the file: each RNTuple by name, or the error that stopped ROOT."""
    macro = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rntuple_root_json.C")
    with tempfile.TemporaryDirectory() as scratch:
        output = os.path.join(scratch, "root.jsonl")
        command = [root, "-l", "-b", "-q"]
        for library in libraries:
            command += ["-e", f'gSystem->Load("{library}")']
        command.append(f'{macro}("{path}", {first}, {last}, "{output}", "{only}", {"true" if emulate else "false"})')
        run = subprocess.run(command, capture_output=True, text=True)
        if not os.path.exists(output) or run.returncode != 0:
            lines = [line for line in (run.stderr + run.stdout).splitlines() if line.startswith(("Fatal", "Error", "terminat"))]
            return f"ROOT exits with {run.returncode}: {' / '.join(lines)[:300]}"
        with open(output) as f:
            return {d["name"]: d for d in map(json.loads, f)}


def root_values(root, libraries, path, first, last, names):
    """Each RNTuple as ROOT reads it. ROOT aborts on some classes it emulates: those RNTuples are read again one at a
    time, then without emulation, and the abort is added to their errors."""
    whole = run_root(root, libraries, path, first, last, "", True)
    if isinstance(whole, dict):
        return whole
    out = {}
    for name in names:
        one = run_root(root, libraries, path, first, last, name, True)
        if isinstance(one, str):
            again = run_root(root, libraries, path, first, last, name, False)
            if isinstance(again, str):
                one = {name: {"values": {}, "errors": {}, "failure": again}}
            else:
                errors = again[name]["errors"]
                again[name]["errors"] = {k: f"{v[:100]}; emulated: {one}" for k, v in errors.items()}
                one = again
        out.update(one)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("binary")
    parser.add_argument("files", nargs="+")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=None, help="entries read stop here (default: all)")
    parser.add_argument("--root", help="the root executable, to compare with ROOT's RNTupleReader too")
    parser.add_argument("--no-uproot", action="store_true", help="skip uproot and compare only against --root")
    parser.add_argument("--strict", action="store_true", help="also fail on any refused field or reader failure")
    parser.add_argument("--library", action="append", default=[], help="a library ROOT loads first (dictionaries)")
    args = parser.parse_args()
    if args.no_uproot and not args.root:
        parser.error("--no-uproot requires --root")
    last = args.last if args.last is not None else 2**63
    references = ([] if args.no_uproot else ["uproot"]) + (["ROOT"] if args.root else [])
    if "uproot" in references:
        import awkward as ak
        import uproot
    totals = {r: {"fields": 0, "values": 0, "differences": 0, "failures": 0} for r in references}
    counts = {"files": 0, "rntuples": 0, "fields read": 0, "refused": 0}
    for path in args.files:
        lines = subprocess.run([args.binary, path, str(args.first), str(last)], capture_output=True, text=True, check=True).stdout.splitlines()
        ours = [json.loads(line) for line in lines]
        counts["files"] += 1
        file = uproot.open(path) if "uproot" in references else None
        theirs_root = root_values(args.root, args.library, path, args.first, last, [n["name"] for n in ours]) if args.root else {}
        report = []
        for ntuple in ours:
            name = ntuple["name"]
            counts["rntuples"] += 1
            if "error" in ntuple:
                report.append(f"  {name}: hep-root refuses: {ntuple['error']}")
                counts["refused"] += 1
                continue
            first, stop = ntuple["first"], ntuple["last"]
            for field, reason in ntuple["errors"].items():
                report.append(f"  {name}.{field}: hep-root refuses: {reason}")
                counts["refused"] += 1
            counts["fields read"] += len(ntuple["values"])
            for field, mine in ntuple["values"].items():
                for reference in references:
                    if reference == "uproot":
                        try:
                            array = file[name][field].array(entry_start=first, entry_stop=stop, library="ak")
                            values = plain(ak.to_list(array))
                        except Exception as e:  # noqa: BLE001 - every reason uproot gives is reported
                            report.append(f"  {name}.{field}: uproot fails ({type(e).__name__}: {str(e)[:200]})")
                            totals[reference]["failures"] += 1
                            continue
                    else:
                        entry = theirs_root.get(name, {})
                        values = entry.get("values", {}).get(field)
                        reason = entry.get("errors", {}).get(field, entry.get("failure", "no such field"))
                        if values is None:
                            report.append(f"  {name}.{field}: ROOT fails ({reason[:200]})")
                            totals[reference]["failures"] += 1
                            continue
                    differences = []
                    count = compare(mine, values, f"{name}.{field}", differences)
                    totals[reference]["fields"] += 1
                    totals[reference]["values"] += count
                    totals[reference]["differences"] += len(differences)
                    for d in differences[:5]:
                        report.append(f"  DIFFERENT from {reference}: {d[:300]}")
                    if len(differences) > 5:
                        report.append(f"  ... {len(differences) - 5} more differences from {reference} in {name}.{field}")
        print(f"{path.rsplit('/', 1)[-1]}: {len(ours)} RNTuples, {sum(len(n.get('values', {})) for n in ours)} fields read by hep-root")
        for r in report:
            print(r)
    print("hep-root: " + " ".join(f"{k}={v}" for k, v in counts.items()))
    for reference, t in totals.items():
        print(f"against {reference}: " + " ".join(f"{k}={v}" for k, v in t.items()))
    failed = any(t["differences"] for t in totals.values())
    if args.strict:
        failed = failed or counts["refused"] > 0 or any(t["failures"] for t in totals.values())
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
