"""Stage 9: (q2, q3) weight-sensitivity sweep.

Runs the core classical + QAOA ladder at two alternative (skew_pref,
kurt_aversion) configurations in addition to the paper's default (0.5, 0.5):

  * (0.25, 1.0)  -- kurtosis-dominant
  * (1.0, 0.25)  -- skewness-dominant

Outputs results/q_sensitivity.csv which stage 6 aggregates into a small
supplementary table showing that the qualitative conclusions (classical
cohort cluster, QAOA trails, BALS-seeded warm-start outperforms
continuous-seeded warm-start on the same protocol) are robust to the
weight choice.
"""
from __future__ import annotations

import argparse
import logging
import pathlib
import pickle
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.exact import enumerate_objective
from src.instances import build_instance
from src.objective import choose_lambda, normalised_gap, raw_objective
from src.bals import run_bals, BALSConfig
from src.sa import run_sa
from src.tabu import run_tabu
from src.ga import run_ga
from src.qaoa import (QAOAConfig, run_vanilla_qaoa, run_warmstart_qaoa,
                     run_bals_warmstart_qaoa)


LOGGER = logging.getLogger("q_sensitivity")


CONFIGS = [
    ("kurt_dominant", {"skew_pref": 0.25, "kurt_aversion": 1.0}),
    ("skew_dominant", {"skew_pref": 1.0,  "kurt_aversion": 0.25}),
]


def _obj_range(inst, lam):
    from src.exact import enumerate_objective
    _fs, _xs, stats = enumerate_objective(inst, lam, return_stats=True)
    return float(stats.get("range", 1.0))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--panel", default="data/panel.pkl")
    p.add_argument("--out", default="results/q_sensitivity.csv")
    p.add_argument("--qubits", default="6,8,10,12")
    p.add_argument("--per-size", type=int, default=5)
    p.add_argument("--seed", type=int, default=20260418)
    p.add_argument("--methods", default="BALS,SA,Tabu,GA,QAOA_vanilla,QAOA_warmstart,QAOA_bals_warm")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s %(message)s")

    panel = pd.read_pickle(args.panel)
    sizes = [int(s) for s in args.qubits.split(",")]
    methods = [m.strip() for m in args.methods.split(",")]
    rng = np.random.default_rng(args.seed)

    rows = []
    for label, cfg_kw in CONFIGS:
        for n_qubits in sizes:
            for i in range(args.per_size):
                seed = int(rng.integers(0, 1 << 31))
                inst = build_instance(panel, n_qubits=n_qubits, idx=i,
                                      seed=seed, **cfg_kw)
                lam = choose_lambda(inst)
                f_star, x_star, _st = enumerate_objective(
                    inst, lam, return_stats=True)
                scale = _obj_range(inst, lam)
                for m in methods:
                    try:
                        if m == "BALS":
                            r = run_bals(inst, lam, BALSConfig())
                            f_val = r.f_lambda
                        elif m == "SA":
                            r = run_sa(inst, lam)
                            f_val = r.f_lambda
                        elif m == "Tabu":
                            r = run_tabu(inst, lam)
                            f_val = r.f_lambda
                        elif m == "GA":
                            r = run_ga(inst, lam)
                            f_val = r.f_lambda
                        elif m == "QAOA_vanilla":
                            r = run_vanilla_qaoa(inst, lam,
                                                 QAOAConfig(p=1, n_restarts=5))
                            f_val = r.f_lambda
                        elif m == "QAOA_warmstart":
                            r = run_warmstart_qaoa(inst, lam,
                                                   QAOAConfig(p=1, n_restarts=5))
                            f_val = r.f_lambda
                        elif m == "QAOA_bals_warm":
                            r = run_bals_warmstart_qaoa(
                                inst, lam, QAOAConfig(p=1, n_restarts=5))
                            f_val = r.f_lambda
                        else:
                            continue
                    except Exception as e:
                        LOGGER.warning("%s / %s failed: %s", inst.id, m, e)
                        continue
                    rows.append({
                        "config": label,
                        "skew_pref": cfg_kw["skew_pref"],
                        "kurt_aversion": cfg_kw["kurt_aversion"],
                        "instance_id": inst.id,
                        "n_qubits": inst.n_qubits,
                        "method": m,
                        "f_star": f_star,
                        "f_lambda": float(f_val),
                        "normalised_gap": normalised_gap(f_val, f_star, scale),
                    })

    df = pd.DataFrame(rows)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
