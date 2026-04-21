#!/usr/bin/env bash
# End-to-end driver for the SRP-HUBO / TQE artifact.
#
# Invocations:
#   bash scripts/run_all.sh                 # standard (DJ30, online prices)
#   bash scripts/run_all.sh --synthetic     # DJ30 offline (no yfinance)
#   bash scripts/run_all.sh --smoke         # 3-instance smoke test
#   bash scripts/run_all.sh --tqe-full      # everything inc. EXP-H/I/J/K/Syn/Stats
#
# Produces CSVs in results/ and LaTeX tables + PDFs in
# ../paper/tables and ../paper/figures.

set -euo pipefail

SYNTHETIC=""
SMOKE=""
TQE_FULL=""
for arg in "$@"; do
  case "$arg" in
    --synthetic) SYNTHETIC="--synthetic" ;;
    --smoke)     SMOKE="--subset 3" ;;
    --tqe-full)  TQE_FULL="1" ;;
    *) echo "unknown option $arg"; exit 2 ;;
  esac
done

echo "[1/10] Building panel..."
python scripts/01_build_panel.py ${SYNTHETIC} --verbose

echo "[2/10] Building instances..."
python scripts/02_build_instances.py --verbose

echo "[3/10] Running classical baselines..."
python scripts/03_run_classical.py --verbose ${SMOKE}

echo "[4/10] Running QAOA..."
python scripts/04_run_qaoa.py --verbose ${SMOKE}

echo "[5/10] Running diagnostics (lambda sensitivity)..."
python scripts/05_run_diagnostics.py ${SMOKE}

echo "[6/10] Building base tables + figures..."
python scripts/06_make_artifacts.py

if [[ -n "${TQE_FULL}" ]]; then
  echo "[7/10] EXP-H: compute-budget parity Pareto..."
  python scripts/22_budget_parity.py

  echo "[8/10] EXP-I: bootstrap CIs + non-monotonic p..."
  python scripts/19_bootstrap_variance.py

  echo "[9/10] EXP-J: 5x5 (q2, q3) stress grid..."
  python scripts/20_q_grid.py

  echo "[9a/10] EXP-K: deep MPS scaling..."
  python scripts/21_mps_scaling_deep.py

  echo "[9b/10] Synthetic benchmark across 4 regimes..."
  python scripts/23_run_synthetic_benchmark.py

  echo "[10/10] Statistical analysis + TQE artifacts..."
  python scripts/24_tqe_statistics.py
  python scripts/25_tqe_artifacts.py
fi

echo ""
echo "Done.  Results under results/, artefacts under ../paper/{tables,figures}/."
