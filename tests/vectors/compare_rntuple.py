"""Compare hep-root's reading of RNTuples with uproot's, value by value.

    cargo build --release --example rntuple_json
    python compare_rntuple.py <path to target/release/examples/rntuple_json> [--first N] [--last M] <file.root> ...

For each file, `rntuple_json` prints every RNTuple with the values of each top-level field over entries first..last;
uproot reads the same field and entries. Every value is compared exactly (floats bit for bit as doubles, NaN equal to
NaN); a field either reader refuses is listed with the reason. One line per file, then the totals.
"""

import argparse
import json
import math
import subprocess
import sys

import awkward as ak
import uproot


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
        if name.startswith(":_") and isinstance(value, dict):
            out.extend(members(value))
        else:
            out.append((name, value))
    return out


def compare(ours, theirs, where, out):
    """Count the values compared (leaves) and append differences to out. uproot's conventions are followed: base
    class members inside the record (a clash of names prefixed `Base::`), a record without members as an empty list,
    std::pair and std::tuple as lists."""
    if isinstance(ours, dict) and isinstance(theirs, list):
        if not theirs and not members(ours):
            return 0
        if all(k == f"_{i}" for i, k in enumerate(ours)):
            ours = list(ours.values())
    if isinstance(theirs, dict) and isinstance(ours, dict):
        mine = members(ours)
        names = [k.rsplit("::", 1)[-1] for k in theirs]
        if [n for n, _ in mine] != names and sorted(n for n, _ in mine) != sorted(names):
            out.append(f"{where}: members {[n for n, _ in mine]} against {list(theirs)}")
            return 0
        count = 0
        for key, name in zip(theirs, names):
            # The first of ours with that name not yet matched (names clash only between base classes).
            i = next(i for i, (n, _) in enumerate(mine) if n == name)
            count += compare(mine.pop(i)[1], theirs[key], f"{where}.{key}", out)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("binary")
    parser.add_argument("files", nargs="+")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=None, help="entries read stop here (default: all)")
    args = parser.parse_args()
    totals = {"files": 0, "rntuples": 0, "fields": 0, "values": 0, "differences": 0, "refused": 0}
    for path in args.files:
        command = [args.binary, path, str(args.first), str(args.last if args.last is not None else 2**63)]
        lines = subprocess.run(command, capture_output=True, text=True, check=True).stdout.splitlines()
        totals["files"] += 1
        file = uproot.open(path)
        report = []
        for line in lines:
            ntuple = json.loads(line)
            name = ntuple["name"]
            totals["rntuples"] += 1
            if "error" in ntuple:
                report.append(f"  {name}: hep-root refuses: {ntuple['error']}")
                totals["refused"] += 1
                continue
            theirs = file[name]
            first, last = ntuple["first"], ntuple["last"]
            for field, reason in ntuple["errors"].items():
                report.append(f"  {name}.{field}: hep-root refuses: {reason}")
                totals["refused"] += 1
            for field, ours in ntuple["values"].items():
                try:
                    values = plain(ak.to_list(theirs[field].array(entry_start=first, entry_stop=last, library="ak")))
                except Exception as e:  # noqa: BLE001 - every reason uproot gives is reported
                    report.append(f"  {name}.{field}: uproot fails ({type(e).__name__}: {str(e)[:200]}); not compared")
                    totals["refused"] += 1
                    continue
                differences = []
                count = compare(ours, values, f"{name}.{field}", differences)
                totals["fields"] += 1
                totals["values"] += count
                totals["differences"] += len(differences)
                for d in differences[:5]:
                    report.append(f"  DIFFERENT {d[:300]}")
                if len(differences) > 5:
                    report.append(f"  ... {len(differences) - 5} more differences in {name}.{field}")
        fields = sum(len(json.loads(line).get("values", {})) for line in lines)
        print(f"{path.rsplit('/', 1)[-1]}: {len(lines)} RNTuples, {fields} fields read by hep-root")
        for r in report:
            print(r)
    print(" ".join(f"{k}={v}" for k, v in totals.items()))
    return 1 if totals["differences"] else 0


if __name__ == "__main__":
    sys.exit(main())
