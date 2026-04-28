#!/usr/bin/env bash
# Phase-3 orchestrator: new experiments (EXP-K expansion, optimizer
# sweep, strengthened classical ladder, Dolan-Moré profiles).
#
# A single --scale argument flips every child script between the
# overnight 'option-b' preset and the full-fat 'option-a' preset that
# take ~12-16 h and ~40-55 h on a 6-core Apple M-series laptop,
# respectively.  'smoke' runs the full pipeline in ~5 min on tiny
# sub-panels and is the suggested pre-flight check before kicking off
# the long run.
#
# Usage:
#   bash scripts/run_phase3.sh --scale option-b --n-jobs 6
#   bash scripts/run_phase3.sh --scale option-a --n-jobs 6
#   bash scripts/run_phase3.sh --scale smoke --n-jobs 2     # pre-flight
#
# All child scripts check-point every N cells, so interruptions are
# recoverable (rerun with the same --out path).

set -euo pipefail

SCALE="option-b"
N_JOBS=6
SKIP_CLASSICAL=0
SKIP_OPT=0
SKIP_MPS=0
SKIP_DOLAN=0

print_help() {
  cat <<EOF
Usage: bash scripts/run_phase3.sh [options]

Options:
  --scale {smoke|option-b|option-a|v1}  Preset; default option-b
  --n-jobs N                            Parallel workers; default 6
  --skip-classical                      Skip classical ladder rerun
  --skip-opt                            Skip optimizer sweep (EXP-A)
  --skip-mps                            Skip MPS scaling (EXP-K)
  --skip-dolan                          Skip Dolan-Moré profiles
  -h, --help                            Show this help
EOF
}

while (( "$#" )); do
  case "$1" in
    --scale)          SCALE="$2"; shift 2;;
    --n-jobs)         N_JOBS="$2"; shift 2;;
    --skip-classical) SKIP_CLASSICAL=1; shift;;
    --skip-opt)       SKIP_OPT=1; shift;;
    --skip-mps)       SKIP_MPS=1; shift;;
    --skip-dolan)     SKIP_DOLAN=1; shift;;
    -h|--help)        print_help; exit 0;;
    *) echo "Unknown arg: $1" >&2; print_help; exit 2;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${CODE_ROOT}"

LOG_DIR="results/phase3_logs"
mkdir -p "${LOG_DIR}"

banner() {
  echo
  echo "=============================================================="
  echo "  $1"
  echo "=============================================================="
  date -u +"  start %Y-%m-%dT%H:%M:%SZ"
}

t_total_start=$(date +%s)

if [[ "${SKIP_CLASSICAL}" -eq 0 ]]; then
  banner "[1/4] Classical ladder + PT (scale=${SCALE})"
  python3 scripts/03_run_classical.py \
      --scale "${SCALE}" \
      --out "results/classical.csv" \
      --verbose \
      2>&1 | tee "${LOG_DIR}/03_classical_${SCALE}.log"
fi

if [[ "${SKIP_OPT}" -eq 0 ]]; then
  banner "[2/4] Optimizer sweep EXP-A (scale=${SCALE}, n_jobs=${N_JOBS})"
  python3 scripts/17_optimizer_sweep.py \
      --scale "${SCALE}" \
      --n-jobs "${N_JOBS}" \
      --out "results/opt_sweep.csv" \
      --checkpoint-every 50 \
      --verbose \
      2>&1 | tee "${LOG_DIR}/17_optsweep_${SCALE}.log"
fi

if [[ "${SKIP_MPS}" -eq 0 ]]; then
  banner "[3/4] MPS scaling EXP-K (scale=${SCALE}, n_jobs=${N_JOBS})"
  python3 scripts/21_mps_scaling_deep.py \
      --scale "${SCALE}" \
      --n-jobs "${N_JOBS}" \
      --out "results/mps_scaling_deep.csv" \
      --checkpoint-every 16 \
      2>&1 | tee "${LOG_DIR}/21_mps_${SCALE}.log"
fi

if [[ "${SKIP_DOLAN}" -eq 0 ]]; then
  banner "[4/4] Dolan-Moré performance profiles (DJ30 + full)"
  python3 scripts/27_dolan_more.py --scale dj30 \
      --ratios-out results/dolan_more_ratios_dj30.csv \
      --profile-out results/dolan_more_profile_dj30.csv \
      2>&1 | tee "${LOG_DIR}/27_dolan_dj30.log"
  python3 scripts/27_dolan_more.py --scale full \
      --ratios-out results/dolan_more_ratios_full.csv \
      --profile-out results/dolan_more_profile_full.csv \
      2>&1 | tee "${LOG_DIR}/27_dolan_full.log"
fi

t_total_end=$(date +%s)
elapsed=$((t_total_end - t_total_start))
echo
echo "=============================================================="
echo "  Phase-3 complete: ${elapsed}s wall-clock (scale=${SCALE})"
echo "=============================================================="
echo "  New/updated CSVs in results/:"
ls -lh results/classical.csv results/opt_sweep.csv \
       results/mps_scaling_deep.csv \
       results/dolan_more_*.csv 2>/dev/null | awk '{print "    " $0}'
echo
echo "Next step: rerun scripts/24_tqe_statistics.py to refresh Tables"
echo "II and III and the Holm/TOST ledger, then move to Phase 5 figures."
