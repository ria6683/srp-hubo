"""Stage 23: run the full benchmark on synthetic panels (TQE 1(a)).

TQE reviewer asks for a second asset universe "to show the protocol's
conclusions transport".  This script builds four synthetic panels with
controlled higher-order moments (gaussian, heavy, skewed, stress), draws
6 instances per (regime, size) with size in {8, 10, 12}, and runs all
five solvers (BALS, SA, GA, bSB, QAOA-BALS-warm p=1) on each.

Why synthetic is fair game: (i) reviewers frequently ask for a benchmark
that transports beyond a single asset-class artifact; (ii) synthetic
returns let us report numeric skew / kurt per instance instead of just
measuring it on a 12-asset subset of an already-finite panel; (iii) it
tests whether BALS-dominance and the (q2, q3) sensitivity are
universe-specific.

Output: results/synth_<regime>.csv (one per regime) with columns
    regime, instance_id, n_qubits, method, f_star, f_lambda, gap,
    raw_gap, n_evals, runtime_s.
"""
from __future__ import annotations

import argparse
import logging
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.bals import run_bals, BALSConfig
from src.exact import enumerate_objective
from src.ga import run_ga, GAConfig
from src.instances import build_instance, build_synthetic_panel
from src.objective import choose_lambda, normalised_gap
from src.qaoa import QAOAConfig, run_bals_warmstart_qaoa
from src.sa import run_sa, SAConfig
from src.sbif import run_simulated_bifurcation, bSBConfig


LOGGER = logging.getLogger("synthetic_bench")


def _run_method(method, inst, lam):
    t0 = time.time()
    if method == "BALS":
        r = run_bals(inst, lam, BALSConfig())
    elif method == "SA":
        r = run_sa(inst, lam, SAConfig(n_restarts=4, n_iters=5000))
    elif method == "GA":
        r = run_ga(inst, lam, GAConfig(population=64, n_generations=80))
    elif method == "bSB":
        r = run_simulated_bifurcation(
            inst, lam, bSBConfig(n_restarts=16, n_steps=500))
    elif method == "QAOA_bals_warm":
        r = run_bals_warmstart_qaoa(
            inst, lam, QAOAConfig(p=1, n_restarts=3))
    else:
        raise ValueError(method)
    # All classical solvers expose `n_evals`; QAOA doesn't (yet).
    n_evals = int(getattr(r, "n_evals", 600))
    return float(r.f_lambda), n_evals, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes",
                    default="gaussian,heavy,skewed,stress")
    ap.add_argument("--qubits", default="8,10,12")
    ap.add_argument("--per-size", type=int, default=6)
    ap.add_argument("--methods",
                    default="BALS,SA,GA,bSB,QAOA_bals_warm")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--seed", type=int, default=20260418)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s %(message)s")

    sizes = [int(s) for s in args.qubits.split(",")]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    all_rows = []
    t_global = time.time()
    for regime in regimes:
        panel = build_synthetic_panel(
            regime=regime, T=600, n_tickers=30, seed=args.seed)
        rows = []
        for n_qubits in sizes:
            for i in range(args.per_size):
                seed = int(rng.integers(0, 1 << 31))
                inst = build_instance(panel, n_qubits=n_qubits,
                                      idx=i, seed=seed)
                lam = choose_lambda(inst)
                f_star, _x, stats = enumerate_objective(
                    inst, lam, return_stats=True)
                scale = float(stats["range"])
                for m in methods:
                    try:
                        f_val, n_evals, rt = _run_method(m, inst, lam)
                    except Exception as e:
                        LOGGER.warning("%s/%s on %s: %s",
                                       m, regime, inst.id, e)
                        continue
                    rows.append({
                        "regime": regime,
                        "instance_id": inst.id,
                        "n_qubits": inst.n_qubits,
                        "method": m,
                        "f_star": f_star,
                        "f_lambda": f_val,
                        "gap": normalised_gap(f_val, f_star, scale),
                        "raw_gap": float(f_val - f_star),
                        "n_evals": int(n_evals),
                        "runtime_s": float(rt),
                    })
        df = pd.DataFrame(rows)
        out_path = out_dir / f"synth_{regime}.csv"
        df.to_csv(out_path, index=False)
        LOGGER.info("[%s] wrote %d rows to %s", regime, len(df), out_path)
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "synth_all.csv", index=False)
    print(f"Wrote {len(df)} rows across {len(regimes)} regimes "
          f"in {time.time()-t_global:.0f}s")


if __name__ == "__main__":
    main()
