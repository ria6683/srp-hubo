"""Stage 20: full 2D (q2, q3) stress grid (EXP-J).

Reviewer requirement 2(b): replace the three-point (q2, q3) sensitivity
with a full 2D grid including stress configurations (kurtosis-heavy,
skew-heavy, and near-Gaussian).  We run a 5x5 grid:

    q2 = skew_pref   in {0.0, 0.25, 0.5, 0.75, 1.0}
    q3 = kurt_aversion in {0.0, 0.25, 0.5, 0.75, 1.0}

(q2=0, q3=0) is the near-Gaussian (mean-variance only) corner.
(q2=0, q3=1) is kurtosis-only (heavy-tailed) stress.
(q2=1, q3=0) is skew-only stress.
(q2=1, q3=1) is the worst-case HUBO.

For each grid point we build 3 random instances per qubit size in
{6, 8, 10} (9 instances per cell, 25 cells = 225 instances total), run
BALS and the best-effort QAOA (COBYLA p=1, BALS-warm), and report
median gap and exact-hit rate for each (q2, q3).

Output: results/q_grid.csv.
"""
from __future__ import annotations

import argparse
import logging
import pathlib
import pickle
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.exact import enumerate_objective
from src.instances import build_instance
from src.objective import choose_lambda, normalised_gap
from src.bals import run_bals, BALSConfig
from src.sa import run_sa, SAConfig
from src.sbif import run_simulated_bifurcation, bSBConfig
from src.qaoa import QAOAConfig, run_bals_warmstart_qaoa


LOGGER = logging.getLogger("q_grid")


Q_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/panel.pkl")
    ap.add_argument("--out", default="results/q_grid.csv")
    ap.add_argument("--qubits", default="6,8,10")
    ap.add_argument("--per-size", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20260418)
    ap.add_argument("--methods", default="BALS,SA,bSB,QAOA_bals_warm")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s %(message)s")

    panel = pd.read_pickle(args.panel)
    sizes = [int(s) for s in args.qubits.split(",")]
    methods = [m.strip() for m in args.methods.split(",")]
    rng = np.random.default_rng(args.seed)

    rows = []
    t_global = time.time()
    cells = [(q2, q3) for q2 in Q_GRID for q3 in Q_GRID]
    total = len(cells) * len(sizes) * args.per_size * len(methods)
    done = 0
    for q2 in Q_GRID:
        for q3 in Q_GRID:
            for n_qubits in sizes:
                for i in range(args.per_size):
                    seed = int(rng.integers(0, 1 << 31))
                    inst = build_instance(
                        panel, n_qubits=n_qubits, idx=i,
                        seed=seed, skew_pref=q2, kurt_aversion=q3,
                    )
                    lam = choose_lambda(inst)
                    f_star, x_star, stats = enumerate_objective(
                        inst, lam, return_stats=True)
                    scale = float(stats["range"])
                    for m in methods:
                        t0 = time.time()
                        try:
                            if m == "BALS":
                                r = run_bals(inst, lam, BALSConfig())
                                f_val = r.f_lambda
                            elif m == "SA":
                                r = run_sa(inst, lam,
                                           SAConfig(n_restarts=4, n_iters=5000))
                                f_val = r.f_lambda
                            elif m == "bSB":
                                r = run_simulated_bifurcation(
                                    inst, lam,
                                    bSBConfig(n_restarts=16, n_steps=500))
                                f_val = r.f_lambda
                            elif m == "QAOA_bals_warm":
                                r = run_bals_warmstart_qaoa(
                                    inst, lam, QAOAConfig(p=1, n_restarts=3))
                                f_val = r.f_lambda
                            else:
                                continue
                        except Exception as e:
                            LOGGER.warning("%s/%s q2=%.2f q3=%.2f: %s",
                                           inst.id, m, q2, q3, e)
                            done += 1
                            continue
                        rows.append({
                            "q2_skew": q2,
                            "q3_kurt": q3,
                            "instance_id": inst.id,
                            "n_qubits": inst.n_qubits,
                            "method": m,
                            "f_star": f_star,
                            "f_lambda": float(f_val),
                            "gap": normalised_gap(f_val, f_star, scale),
                            "raw_gap": float(f_val - f_star),
                            "runtime_s": time.time() - t0,
                        })
                        done += 1
            elapsed = time.time() - t_global
            rate = done / max(elapsed, 1e-6)
            eta = (total - done) / max(rate, 1e-6)
            print(f"  q2={q2:.2f} q3={q3:.2f}: "
                  f"{done}/{total} cells, elapsed {elapsed:.0f}s, ETA {eta:.0f}s")

    df = pd.DataFrame(rows)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out} in {time.time()-t_global:.0f}s")


if __name__ == "__main__":
    main()
