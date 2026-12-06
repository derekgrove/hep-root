#!/usr/bin/env bash
# End-to-end verification of hep-root:
#   1. Pure-Rust unit, integration, hostile-input, and doc tests (unless --skip-cargo).
#   2. Live cross-tool oracles against whichever of ROOT (PyROOT, RDataFrame, RNTupleReader,
#      TFile::Map, hadd) and uproot are installed in the current environment.
#
# Usage:
#   ./tests/vectors/verify_all.sh
#   ./tests/vectors/verify_all.sh --skip-cargo --prebuilt target/release/examples --require-oracles
#
# Options:
#   --skip-cargo       Skip `cargo test` / `cargo build` (use prebuilt example binaries).
#   --prebuilt DIR     Directory containing write_vectors, objects_json, rntuple_json, roofit_json
#                      (default: target/release/examples).
#   --python CMD       Python interpreter to use (default: auto-detect python3 / python).
#   --require-oracles  Fail if ROOT (with PyROOT) or uproot is not available (used in CI).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

SKIP_CARGO=0
PREBUILT=""
PYTHON=""
REQUIRE_ORACLES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-cargo) SKIP_CARGO=1; shift ;;
    --prebuilt) PREBUILT="$2"; shift 2 ;;
    --python) PYTHON="$2"; shift 2 ;;
    --require-oracles) REQUIRE_ORACLES=1; shift ;;
    -h|--help)
      sed -n '2,16p' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

BIN_DIR="${PREBUILT:-$REPO_ROOT/target/release/examples}"

if [[ -z "$PYTHON" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    PYTHON="$(command -v python)"
  fi
fi

# 1. Pure-Rust test suite & release example build
if [[ "$SKIP_CARGO" -eq 0 ]]; then
  echo "==> [1/5] Running pure-Rust test suite (unit, integration, hostile, doctests)"
  cargo test --all-targets --locked
  cargo test --doc --locked
  echo "==> Building release example binaries"
  cargo build --release --examples --locked
fi

for bin in write_vectors objects_json rntuple_json roofit_json; do
  if [[ ! -x "$BIN_DIR/$bin" ]]; then
    echo "error: missing executable example binary: $BIN_DIR/$bin" >&2
    exit 1
  fi
done

# Detect external reference tools
ROOT_BIN=""
if command -v root >/dev/null 2>&1; then
  ROOT_BIN="$(command -v root)"
fi

HAS_PYROOT=0
ROOT_VER_INT=0
ROOT_VER_STR="none"
if [[ -n "$PYTHON" ]] && "$PYTHON" -c "import ROOT" >/dev/null 2>&1; then
  HAS_PYROOT=1
  ROOT_VER_STR="$("$PYTHON" -c "import ROOT; print(ROOT.gROOT.GetVersion())")"
  ROOT_VER_INT="$("$PYTHON" -c "import ROOT; print(ROOT.gROOT.GetVersionInt())")"
fi

HAS_UPROOT=0
UPROOT_VER="none"
if [[ -n "$PYTHON" ]] && "$PYTHON" -c "import uproot, awkward" >/dev/null 2>&1; then
  HAS_UPROOT=1
  UPROOT_VER="$("$PYTHON" -c "import uproot; print(uproot.__version__)")"
fi

echo "==> Environment: ROOT=$ROOT_VER_STR (bin=${ROOT_BIN:-none}, PyROOT=$HAS_PYROOT), uproot=$UPROOT_VER (python=${PYTHON:-none})"

if [[ "$REQUIRE_ORACLES" -eq 1 ]]; then
  if [[ -z "$ROOT_BIN" || "$HAS_PYROOT" -ne 1 || "$HAS_UPROOT" -ne 1 ]]; then
    echo "error: --require-oracles set, but ROOT (with PyROOT) and uproot+awkward are both required" >&2
    exit 1
  fi
fi

if [[ -z "$ROOT_BIN" && "$HAS_UPROOT" -eq 0 ]]; then
  echo "No local ROOT or uproot installation detected; pure-Rust checks passed."
  echo "Install ROOT and/or uproot+awkward to also run the live cross-tool oracles."
  exit 0
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/hep-root-verify.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

# 2. Writer oracle: write_vectors + check_written.py
mkdir -p "$WORK/written"
"$BIN_DIR/write_vectors" "$WORK/written"

if [[ -n "$ROOT_BIN" && "$HAS_PYROOT" -eq 1 ]]; then
  echo "==> [2/5] Verifying written files with ROOT (TFile::Map, hadd, Scan/Draw, PyROOT, RDataFrame, RNTupleReader)$( [[ "$HAS_UPROOT" -eq 1 ]] && echo ' + uproot' )"
  if [[ "$HAS_UPROOT" -eq 1 ]]; then
    "$PYTHON" tests/vectors/check_written.py "$WORK/written"
  else
    "$PYTHON" tests/vectors/check_written.py --without-uproot "$WORK/written"
  fi
else
  echo "==> [2/5] Skipping check_written.py (requires root + PyROOT)"
fi

# 3. Object-reading oracle: compare_with_uproot.py
if [[ "$HAS_UPROOT" -eq 1 ]]; then
  echo "==> [3/5] Verifying histograms, profiles (1D-3D), efficiencies, graphs (1D-2D), TParameter, TObjString, TNamed against uproot"
  "$PYTHON" tests/vectors/compare_with_uproot.py --binary "$BIN_DIR/objects_json" --allow-refused "buffered;1" tests/vectors/objects.root
  "$PYTHON" tests/vectors/compare_with_uproot.py --binary "$BIN_DIR/objects_json" tests/vectors/uproot_objects.root
  "$PYTHON" tests/vectors/compare_with_uproot.py --binary "$BIN_DIR/objects_json" tests/vectors/histograms.root
  "$PYTHON" tests/vectors/compare_with_uproot.py --binary "$BIN_DIR/objects_json" tests/vectors/analysis_objects.root
else
  echo "==> [3/5] Skipping compare_with_uproot.py (requires uproot)"
fi

# 4. RNTuple Format 1.0 oracle: committed fixtures + freshly written v0.5.0 RNTuples
if [[ -n "$ROOT_BIN" && "$ROOT_VER_INT" -ge 63600 ]]; then
  echo "==> [4/5] Verifying RNTuple Format 1.0 reading (all 9 committed fixtures) against ROOT $ROOT_VER_STR"
  mkdir -p "$WORK/aclic"
  cp tests/vectors/make_rntuple_fixtures.C "$WORK/aclic/"
  "$ROOT_BIN" -l -b -q -e "if (!gSystem->CompileMacro(\"$WORK/aclic/make_rntuple_fixtures.C\", \"kO\")) gSystem->Exit(1);" >/dev/null
  FIXTURE_LIB=""
  for candidate in "$WORK"/aclic/make_rntuple_fixtures_C.so "$WORK"/aclic/make_rntuple_fixtures_C.dylib; do
    if [[ -f "$candidate" ]]; then
      FIXTURE_LIB="$candidate"
      break
    fi
  done
  if [[ -z "$FIXTURE_LIB" ]]; then
    echo "error: ACLiC did not produce make_rntuple_fixtures_C shared library" >&2
    exit 1
  fi
  # Compare all 123 fields across all 9 committed RNTuple fixtures strictly against ROOT
  # (uproot 5.7.5 has known failures/bugs on chunked blobs, streamer fields, quantized doubles,
  # representation switches, and multi-cluster variants).
  "$PYTHON" tests/vectors/compare_rntuple.py "$BIN_DIR/rntuple_json" \
    --root "$ROOT_BIN" --no-uproot --strict --library "$FIXTURE_LIB" \
    tests/vectors/rntuple_*.root

  echo "==> [4/5] Verifying freshly written v0.5.0 RNTuples against ROOT $ROOT_VER_STR$( [[ "$HAS_UPROOT" -eq 1 ]] && echo " + uproot $UPROOT_VER" )"
  RNT_FLAGS=(--root "$ROOT_BIN" --strict)
  if [[ "$HAS_UPROOT" -eq 0 ]]; then
    RNT_FLAGS+=(--no-uproot)
  fi
  "$PYTHON" tests/vectors/compare_rntuple.py "$BIN_DIR/rntuple_json" "${RNT_FLAGS[@]}" \
    "$WORK/written/rich_v05.root" \
    "$WORK/written/large64.root" \
    "$WORK/written/updated_by_hep_root.root"
elif [[ "$HAS_UPROOT" -eq 1 ]]; then
  echo "==> [4/5] Verifying freshly written v0.5.0 RNTuples against uproot $UPROOT_VER (ROOT >= 6.36 not present)"
  "$PYTHON" tests/vectors/compare_rntuple.py "$BIN_DIR/rntuple_json" --strict \
    "$WORK/written/rich_v05.root" \
    "$WORK/written/large64.root" \
    "$WORK/written/updated_by_hep_root.root"
else
  echo "==> [4/5] Skipping RNTuple oracle (requires ROOT >= 6.36 or uproot)"
fi

# 5. RooFit oracle: compare_roofit_with_root.py
if [[ "$HAS_PYROOT" -eq 1 ]]; then
  echo "==> [5/5] Verifying RooFit fit results, variable sets, and workspaces against PyROOT $ROOT_VER_STR"
  "$PYTHON" tests/vectors/compare_roofit_with_root.py "$BIN_DIR/roofit_json" \
    tests/vectors/roofit-6.38.root tests/vectors/roofit-6.34.root
else
  echo "==> [5/5] Skipping compare_roofit_with_root.py (requires PyROOT)"
fi

echo "==> All verification checks passed."
