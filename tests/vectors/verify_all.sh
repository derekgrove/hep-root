#!/usr/bin/env bash
# End-to-end verification of hep-root:
#   1. Pure-Rust unit, integration, hostile-input, CLI (when enabled), and doc tests (unless --skip-cargo).
#   2. Writer oracle: write_vectors + check_written.py (ROOT TFile::Map, hadd, Scan/Draw, PyROOT, RDataFrame, RNTupleReader, uproot).
#   3. Object-reading oracle: compare_with_uproot.py across histograms, profiles, efficiencies, graphs, metadata.
#   4. RNTuple Format 1.0 oracle: compare_rntuple.py across all 9 committed fixtures + freshly written v0.5.0 RNTuples.
#   5. RooFit / RooStats oracle: compare_roofit_with_root.py on roofit-6.38.root, roofit-6.34.root, and roofit_v06.root.
#   6. v0.6.0 oracle: v06_vectors + check_v06_oracles.py (merge vs hadd, 64-bit, RNTuple merge, TTree->RNTuple)
#      + compare_rntuple.py on merged & converted RNTuples.
#   7. Optional Python wheel unittest suite & hep-root CLI smoke checks (ls, fit, eff, diff, merge, to-rntuple).
#
# Usage:
#   ./tests/vectors/verify_all.sh
#   ./tests/vectors/verify_all.sh --skip-cargo --prebuilt target/release/examples --cli target/release/hep-root --require-oracles
#
# Options:
#   --skip-cargo       Skip `cargo test` / `cargo build` (use prebuilt example binaries).
#   --prebuilt DIR     Directory containing write_vectors, objects_json, rntuple_json, roofit_json, v06_vectors
#                      (default: target/release/examples).
#   --python CMD       Python interpreter to use (default: auto-detect python3 / python).
#   --cli PATH         Path to `hep-root` CLI binary for smoke checks (default: auto-detect target/release/hep-root or PATH).
#   --require-oracles  Fail if ROOT (with PyROOT & hadd) or uproot is not available (used in CI).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

SKIP_CARGO=0
PREBUILT=""
PYTHON=""
CLI_ARG=""
REQUIRE_ORACLES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-cargo) SKIP_CARGO=1; shift ;;
    --prebuilt) PREBUILT="$2"; shift 2 ;;
    --python) PYTHON="$2"; shift 2 ;;
    --cli) CLI_ARG="$2"; shift 2 ;;
    --require-oracles) REQUIRE_ORACLES=1; shift ;;
    -h|--help)
      sed -n '2,23p' "${BASH_SOURCE[0]}"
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

HAS_CLI_FEATURE=0
if grep -qE '^cli[[:space:]]*=' "$REPO_ROOT/Cargo.toml"; then
  HAS_CLI_FEATURE=1
fi

# Summary table rows: parallel arrays (compatible with bash 3.2 on macOS)
SUMMARY_NAMES=()
SUMMARY_STATUS=()
SUMMARY_DETAILS=()

record_summary() {
  SUMMARY_NAMES+=("$1")
  SUMMARY_STATUS+=("$2")
  SUMMARY_DETAILS+=("$3")
}

print_summary_table() {
  echo ""
  echo "===================================================================================================="
  echo "hep-root Verification Summary"
  echo "===================================================================================================="
  printf "%-38s | %-6s | %s\n" "Check" "Status" "Details"
  printf "%-38s-+-%-6s-+-%s\n" "--------------------------------------" "------" "--------------------------------------------------"
  local i
  for ((i = 0; i < ${#SUMMARY_NAMES[@]}; i++)); do
    printf "%-38s | %-6s | %s\n" "${SUMMARY_NAMES[$i]}" "${SUMMARY_STATUS[$i]}" "${SUMMARY_DETAILS[$i]}"
  done
  echo "===================================================================================================="
}

WORK="$(mktemp -d "${TMPDIR:-/tmp}/hep-root-verify.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

# 1. Pure-Rust test suite & release example build
if [[ "$SKIP_CARGO" -eq 0 ]]; then
  echo "==> [1/7] Running pure-Rust test suite (unit, integration, hostile, doctests)"
  CARGO_LOG="$WORK/cargo_test.log"
  : > "$CARGO_LOG"
  cargo test --all-targets --locked | tee -a "$CARGO_LOG"
  cargo test --doc --locked | tee -a "$CARGO_LOG"
  if [[ "$HAS_CLI_FEATURE" -eq 1 ]]; then
    echo "==> Running pure-Rust CLI tests (--features cli)"
    cargo test --all-targets --features cli --locked | tee -a "$CARGO_LOG"
  fi
  RUST_PASSED="$(awk '/test result: ok\./ { sum += $4 } END { print sum + 0 }' "$CARGO_LOG")"
  RUST_IGNORED="$(awk '/test result: ok\./ { sum += $8 } END { print sum + 0 }' "$CARGO_LOG")"
  record_summary "1. Rust test suite" "PASS" "${RUST_PASSED} passed, 0 failed (${RUST_IGNORED} ignored)"

  echo "==> Building release example binaries"
  if [[ "$HAS_CLI_FEATURE" -eq 1 ]]; then
    cargo build --release --examples --features cli --bins --locked
  else
    cargo build --release --examples --locked
  fi
else
  record_summary "1. Rust test suite" "SKIP" "--skip-cargo (using prebuilt binaries)"
fi

for bin in write_vectors objects_json rntuple_json roofit_json v06_vectors; do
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

HADD_BIN=""
if command -v hadd >/dev/null 2>&1; then
  HADD_BIN="$(command -v hadd)"
elif [[ -n "$ROOT_BIN" && -x "$(dirname "$ROOT_BIN")/hadd" ]]; then
  HADD_BIN="$(dirname "$ROOT_BIN")/hadd"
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

echo "==> Environment: ROOT=$ROOT_VER_STR (bin=${ROOT_BIN:-none}, hadd=${HADD_BIN:-none}, PyROOT=$HAS_PYROOT), uproot=$UPROOT_VER (python=${PYTHON:-none})"

if [[ "$REQUIRE_ORACLES" -eq 1 ]]; then
  if [[ -z "$ROOT_BIN" || -z "$HADD_BIN" || "$HAS_PYROOT" -ne 1 || "$HAS_UPROOT" -ne 1 ]]; then
    echo "error: --require-oracles set, but ROOT (with PyROOT & hadd) and uproot+awkward are all required" >&2
    exit 1
  fi
fi

# 2. Writer oracle: write_vectors + check_written.py
mkdir -p "$WORK/written"
"$BIN_DIR/write_vectors" "$WORK/written"

if [[ -n "$ROOT_BIN" && -n "$HADD_BIN" && "$HAS_PYROOT" -eq 1 ]]; then
  echo "==> [2/7] Verifying written files with ROOT (TFile::Map, hadd, Scan/Draw, PyROOT, RDataFrame, RNTupleReader)$( [[ "$HAS_UPROOT" -eq 1 ]] && echo ' + uproot' )"
  if [[ "$HAS_UPROOT" -eq 1 ]]; then
    "$PYTHON" tests/vectors/check_written.py "$WORK/written"
    record_summary "2. Writer oracle (v0.4-v0.5)" "PASS" "ROOT $ROOT_VER_STR + uproot $UPROOT_VER, 0 diffs"
  else
    "$PYTHON" tests/vectors/check_written.py --without-uproot "$WORK/written"
    record_summary "2. Writer oracle (v0.4-v0.5)" "PASS" "ROOT $ROOT_VER_STR (uproot skipped), 0 diffs"
  fi
else
  echo "==> [2/7] Skipping check_written.py (requires root + hadd + PyROOT)"
  record_summary "2. Writer oracle (v0.4-v0.5)" "SKIP" "requires root + hadd + PyROOT"
fi

# 3. Object-reading oracle: compare_with_uproot.py
if [[ "$HAS_UPROOT" -eq 1 ]]; then
  echo "==> [3/7] Verifying histograms, profiles (1D-3D), efficiencies, graphs (1D-2D), TParameter, TObjString, TNamed against uproot"
  OBJ_LOG="$WORK/objects_uproot.log"
  : > "$OBJ_LOG"
  "$PYTHON" tests/vectors/compare_with_uproot.py --binary "$BIN_DIR/objects_json" --allow-refused "buffered;1" tests/vectors/objects.root | tee -a "$OBJ_LOG"
  "$PYTHON" tests/vectors/compare_with_uproot.py --binary "$BIN_DIR/objects_json" tests/vectors/uproot_objects.root | tee -a "$OBJ_LOG"
  "$PYTHON" tests/vectors/compare_with_uproot.py --binary "$BIN_DIR/objects_json" tests/vectors/histograms.root | tee -a "$OBJ_LOG"
  "$PYTHON" tests/vectors/compare_with_uproot.py --binary "$BIN_DIR/objects_json" tests/vectors/analysis_objects.root | tee -a "$OBJ_LOG"
  OBJ_COUNT="$(awk '/objects compared/ { sum += $1 } END { print sum + 0 }' "$OBJ_LOG")"
  OBJ_DIFFS="$(awk '/objects compared/ { for (i=1; i<=NF; i++) if ($i=="with" && $(i+1)=="differences") sum += $(i-1) } END { print sum + 0 }' "$OBJ_LOG")"
  record_summary "3. Object oracle (uproot)" "PASS" "${OBJ_COUNT} objects across 4 fixtures, ${OBJ_DIFFS} diffs"
else
  echo "==> [3/7] Skipping compare_with_uproot.py (requires uproot)"
  record_summary "3. Object oracle (uproot)" "SKIP" "requires uproot"
fi

# 4. RNTuple Format 1.0 oracle: committed fixtures + freshly written v0.5.0 RNTuples
if [[ -n "$ROOT_BIN" && "$ROOT_VER_INT" -ge 63600 ]]; then
  echo "==> [4/7] Verifying RNTuple Format 1.0 reading (all 9 committed fixtures) against ROOT $ROOT_VER_STR"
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
  RNT_LOG="$WORK/rntuple_v05.log"
  : > "$RNT_LOG"
  # Compare all 123 fields across all 9 committed RNTuple fixtures strictly against ROOT
  # (uproot 5.7.5 has known failures/bugs on chunked blobs, streamer fields, quantized doubles,
  # representation switches, and multi-cluster variants).
  "$PYTHON" tests/vectors/compare_rntuple.py "$BIN_DIR/rntuple_json" \
    --root "$ROOT_BIN" --no-uproot --strict --library "$FIXTURE_LIB" \
    tests/vectors/rntuple_*.root | tee -a "$RNT_LOG"

  echo "==> [4/7] Verifying freshly written v0.5.0 RNTuples against ROOT $ROOT_VER_STR$( [[ "$HAS_UPROOT" -eq 1 ]] && echo " + uproot $UPROOT_VER" )"
  RNT_FLAGS=(--root "$ROOT_BIN" --strict)
  if [[ "$HAS_UPROOT" -eq 0 ]]; then
    RNT_FLAGS+=(--no-uproot)
  fi
  "$PYTHON" tests/vectors/compare_rntuple.py "$BIN_DIR/rntuple_json" "${RNT_FLAGS[@]}" \
    "$WORK/written/rich_v05.root" \
    "$WORK/written/large64.root" \
    "$WORK/written/updated_by_hep_root.root" | tee -a "$RNT_LOG"

  RNT_FIELDS="$(awk '/^against ROOT:/ { for(i=1;i<=NF;i++) if($i~/^fields=/) { split($i,a,"="); sum+=a[2] } } END { print sum+0 }' "$RNT_LOG")"
  RNT_VALUES="$(awk '/^against ROOT:/ { for(i=1;i<=NF;i++) if($i~/^values=/) { split($i,a,"="); sum+=a[2] } } END { print sum+0 }' "$RNT_LOG")"
  record_summary "4. RNTuple v1.0 oracle (fixtures+v0.5)" "PASS" "${RNT_FIELDS} fields, ${RNT_VALUES} values, 0 diffs"
elif [[ "$HAS_UPROOT" -eq 1 ]]; then
  echo "==> [4/7] Verifying freshly written v0.5.0 RNTuples against uproot $UPROOT_VER (ROOT >= 6.36 not present)"
  RNT_LOG="$WORK/rntuple_v05.log"
  "$PYTHON" tests/vectors/compare_rntuple.py "$BIN_DIR/rntuple_json" --strict \
    "$WORK/written/rich_v05.root" \
    "$WORK/written/large64.root" \
    "$WORK/written/updated_by_hep_root.root" | tee "$RNT_LOG"
  RNT_FIELDS="$(awk '/^against uproot:/ { for(i=1;i<=NF;i++) if($i~/^fields=/) { split($i,a,"="); sum+=a[2] } } END { print sum+0 }' "$RNT_LOG")"
  RNT_VALUES="$(awk '/^against uproot:/ { for(i=1;i<=NF;i++) if($i~/^values=/) { split($i,a,"="); sum+=a[2] } } END { print sum+0 }' "$RNT_LOG")"
  record_summary "4. RNTuple v1.0 oracle (v0.5 uproot)" "PASS" "${RNT_FIELDS} fields, ${RNT_VALUES} values, 0 diffs"
else
  echo "==> [4/7] Skipping RNTuple oracle (requires ROOT >= 6.36 or uproot)"
  record_summary "4. RNTuple v1.0 oracle (fixtures+v0.5)" "SKIP" "requires ROOT >= 6.36 or uproot"
fi

# 5. RooFit / RooStats oracle: compare_roofit_with_root.py
if [[ "$HAS_PYROOT" -eq 1 ]]; then
  echo "==> [5/7] Verifying RooFit & RooStats (roofit-6.38, roofit-6.34, roofit_v06) against PyROOT $ROOT_VER_STR"
  ROOFIT_LOG="$WORK/roofit.log"
  "$PYTHON" tests/vectors/compare_roofit_with_root.py "$BIN_DIR/roofit_json" \
    tests/vectors/roofit-6.38.root tests/vectors/roofit-6.34.root tests/vectors/roofit_v06.root | tee "$ROOFIT_LOG"
  ROOFIT_TOTAL="$(grep '^TOTAL ' "$ROOFIT_LOG" | tail -n 1)"
  if [[ ! "$ROOFIT_TOTAL" =~ different\ 0 ]] || [[ ! "$ROOFIT_TOTAL" =~ refused\ 0 ]] || [[ ! "$ROOFIT_TOTAL" =~ root_failed\ 0 ]]; then
    echo "error: RooFit oracle did not report zero different/refused/root_failed: $ROOFIT_TOTAL" >&2
    exit 1
  fi
  RF_OBJS="$(awk '/^TOTAL / { for(i=1;i<=NF;i++) if($i=="objects") print $(i+1) }' "$ROOFIT_LOG" | tail -n 1)"
  RF_VALS="$(awk '/^TOTAL / { for(i=1;i<=NF;i++) if($i=="values") print $(i+1) }' "$ROOFIT_LOG" | tail -n 1)"
  record_summary "5. RooFit & RooStats oracle" "PASS" "${RF_OBJS} objects, ${RF_VALS} values, 0 diffs, 0 refused"
else
  echo "==> [5/7] Skipping compare_roofit_with_root.py (requires PyROOT)"
  record_summary "5. RooFit & RooStats oracle" "SKIP" "requires PyROOT"
fi

# 6. v0.6.0 oracle: v06_vectors + check_v06_oracles.py + compare_rntuple.py on merged & converted RNTuples
mkdir -p "$WORK/v06"
"$BIN_DIR/v06_vectors" "$WORK/v06"

if [[ -n "$ROOT_BIN" && -n "$HADD_BIN" && "$HAS_PYROOT" -eq 1 && "$ROOT_VER_INT" -ge 63600 ]]; then
  echo "==> [6/7] Verifying v0.6.0 merge & TTree->RNTuple oracles against ROOT $ROOT_VER_STR$( [[ "$HAS_UPROOT" -eq 1 ]] && echo " + uproot $UPROOT_VER" )"
  V06_LOG="$WORK/v06_oracle.log"
  V06_FLAGS=(--root "$ROOT_BIN" --hadd "$HADD_BIN")
  if [[ "$HAS_UPROOT" -eq 0 ]]; then
    V06_FLAGS+=(--without-uproot)
  fi
  "$PYTHON" tests/vectors/check_v06_oracles.py "${V06_FLAGS[@]}" "$WORK/v06" | tee "$V06_LOG"
  V06_LINE="$(grep '^V06_ORACLE_SUMMARY ' "$V06_LOG" | tail -n 1)"
  if [[ ! "$V06_LINE" =~ diffs\ 0$ ]]; then
    echo "error: v0.6.0 oracle did not report diffs 0: $V06_LINE" >&2
    exit 1
  fi
  V06_FILES="$(awk '/^V06_ORACLE_SUMMARY / { for(i=1;i<=NF;i++) if($i=="files") print $(i+1) }' "$V06_LOG" | tail -n 1)"
  V06_OBJS="$(awk '/^V06_ORACLE_SUMMARY / { for(i=1;i<=NF;i++) if($i=="objects") print $(i+1) }' "$V06_LOG" | tail -n 1)"
  V06_FIELDS="$(awk '/^V06_ORACLE_SUMMARY / { for(i=1;i<=NF;i++) if($i=="fields") print $(i+1) }' "$V06_LOG" | tail -n 1)"
  V06_VALS="$(awk '/^V06_ORACLE_SUMMARY / { for(i=1;i<=NF;i++) if($i=="values") print $(i+1) }' "$V06_LOG" | tail -n 1)"
  record_summary "6a. v0.6.0 merge + converter oracle" "PASS" "${V06_FILES} files, ${V06_OBJS} objs, ${V06_FIELDS} fields, ${V06_VALS} values, 0 diffs"

  echo "==> [6/7] Cross-checking merged & converted RNTuples with compare_rntuple.py (ROOT + uproot)"
  V06_RNT_LOG="$WORK/v06_rntuple.log"
  V06_RNT_FLAGS=(--root "$ROOT_BIN" --strict)
  if [[ "$HAS_UPROOT" -eq 0 ]]; then
    V06_RNT_FLAGS+=(--no-uproot)
  fi
  "$PYTHON" tests/vectors/compare_rntuple.py "$BIN_DIR/rntuple_json" "${V06_RNT_FLAGS[@]}" \
    "$WORK/v06/merged_rntuple.root" \
    "$WORK/v06/conv_tree_v05.root" \
    "$WORK/v06/conv_tree_v05_rvec.root" \
    "$WORK/v06/conv_stl_vectors.root" \
    "$WORK/v06/conv_scalar_strings.root" \
    "$WORK/v06/conv_codecs_lz4.root" \
    "$WORK/v06/conv_chain.root" | tee "$V06_RNT_LOG"
  V06_RF="$(awk '/^against ROOT:/ { for(i=1;i<=NF;i++) if($i~/^fields=/) { split($i,a,"="); sum+=a[2] } } END { print sum+0 }' "$V06_RNT_LOG")"
  V06_RV="$(awk '/^against ROOT:/ { for(i=1;i<=NF;i++) if($i~/^values=/) { split($i,a,"="); sum+=a[2] } } END { print sum+0 }' "$V06_RNT_LOG")"
  record_summary "6b. v0.6.0 RNTuple cross-check" "PASS" "7 files, ${V06_RF} fields, ${V06_RV} values, 0 diffs"
else
  echo "==> [6/7] Skipping v0.6.0 oracle (requires ROOT >= 6.36 + hadd + PyROOT)"
  record_summary "6a. v0.6.0 merge + converter oracle" "SKIP" "requires ROOT >= 6.36 + hadd + PyROOT"
  record_summary "6b. v0.6.0 RNTuple cross-check" "SKIP" "requires ROOT >= 6.36 + PyROOT"
fi

# 7. Optional Python wheel tests & CLI smoke checks
if [[ -n "$PYTHON" ]] && "$PYTHON" -c "import hep_root" >/dev/null 2>&1; then
  echo "==> [7/7] Running Python wheel unittest suite (hep_root importable in $PYTHON)"
  PY_LOG="$WORK/python_tests.log"
  "$PYTHON" -m unittest discover -v python/tests 2>&1 | tee "$PY_LOG"
  PY_RAN="$(awk '/^Ran [0-9]+ tests/ { print $2 }' "$PY_LOG" | tail -n 1)"
  record_summary "7a. Python wheel tests" "PASS" "${PY_RAN:-0} tests passed"
else
  echo "==> [7/7] Skipping Python wheel tests (hep_root not importable in ${PYTHON:-none})"
  record_summary "7a. Python wheel tests" "SKIP" "hep_root not installed in Python"
fi

CLI_BIN=""
if [[ -n "$CLI_ARG" ]]; then
  if [[ ! -x "$CLI_ARG" ]]; then
    echo "error: --cli binary not executable: $CLI_ARG" >&2
    exit 1
  fi
  CLI_BIN="$CLI_ARG"
elif [[ -x "$REPO_ROOT/target/release/hep-root" ]]; then
  CLI_BIN="$REPO_ROOT/target/release/hep-root"
elif command -v hep-root >/dev/null 2>&1; then
  CLI_BIN="$(command -v hep-root)"
fi

if [[ -n "$CLI_BIN" ]]; then
  echo "==> [7/7] Running hep-root CLI smoke checks ($CLI_BIN)"
  mkdir -p "$WORK/cli_smoke"
  "$CLI_BIN" --version
  "$CLI_BIN" ls tests/vectors/objects.root >/dev/null
  "$CLI_BIN" fit tests/vectors/roofit-6.38.root >/dev/null
  "$CLI_BIN" eff tests/vectors/objects.root >/dev/null
  "$CLI_BIN" diff tests/vectors/roofit_v06.root tests/vectors/roofit_v06.root >/dev/null
  "$CLI_BIN" merge "$WORK/cli_smoke/merged.root" "$WORK/v06/merge_part1.root" "$WORK/v06/merge_part2.root" >/dev/null
  "$CLI_BIN" to-rntuple "tests/vectors/codecs-lz4.root:Events" "$WORK/cli_smoke/conv.root" >/dev/null
  record_summary "7b. hep-root CLI smoke checks" "PASS" "version, ls, fit, eff, diff, merge, to-rntuple"
else
  echo "==> [7/7] Skipping hep-root CLI smoke checks (binary not found)"
  record_summary "7b. hep-root CLI smoke checks" "SKIP" "hep-root binary not built/installed"
fi

print_summary_table
echo "==> All verification checks passed."
