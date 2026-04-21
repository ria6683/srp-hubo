"""Stage 14: warm-start strength (eps_w) and decoding-rule (top-K) sensitivity.

    python scripts/14_eps_k_sweep.py \
        --instances data/instances.pkl \
        --out-eps results/eps_sweep.csv \
        --out-k   results/k_sweep.csv

Sweeps:
  * eps_w in {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50} at fixed K=32, p=1
  * K in {1, 2, 4, 8, 16, 32, 64, 128, 256} at fixed eps_w=0.25, p=1

Per (eps_w) cell: one QAOA run → decode at K=32.
Per (K) cell: zero QAOA runs; reuse the eps=0.25 final statevector and decode
at each K — the whole K sweep costs 35 extra sorts per instance.

Outputs one long-format row per (instance, eps_or_K, method) with the usual
CSV schema plus the sweep axis.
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
from src.instances import Instance
from src.objective import (
    choose_lambda, decode_shares, normalised_gap,
)
from src.qaoa import (
    QAOAConfig, _sample_best, run_bals_warmstart_qaoa_state,
)

LOGGER = logging.getLogger("eps_k_sweep")

EPS_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
K_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def _row(inst: Instance, lam: float, f_star: float, scale: float,
         best_idx: int, cost_diag: np.ndarray, p_opt: float,
         sweep_name: str, sweep_value: float, runtime: float,
         method: str) -> dict:
    n = inst.n_qubits
    bits = np.array([(best_idx >> k) & 1 for k in range(n)], dtype=np.int64)
    x = decode_shares(bits, inst)
    util = float(inst.prices @ x) / inst.budget
    f = float(cost_diag[best_idx])
    return {
        "instance_id": inst.id,
        "n_qubits": inst.n_qubits,
        "n_assets": inst.n_assets,
        "bits_per_asset": inst.bits_per_asset,
        "method": method,
        "p": 1,
        "lambda": lam,
        "f_lambda": f,
        "f_star": f_star,
        "scale": scale,
        "utilisation": util,
        "feasible_95_105": bool(0.95 <= util <= 1.05),
        "gap": normalised_gap(f, f_star, scale),
        "raw_gap": float(f - f_star),
        "p_opt_probability": p_opt,
        sweep_name: sweep_value,
        "runtime_s": runtime,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="data/instances.pkl")
    ap.add_argument("--out-eps", default="results/eps_sweep.csv")
    ap.add_argument("--out-k", default="results/k_sweep.csv")
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s %(message)s")

    with open(args.instances, "rb") as fh:
        instances = pickle.load(fh)
    if args.subset:
        instances = instances[: args.subset]

    eps_rows: list[dict] = []
    k_rows: list[dict] = []
    t_start = time.time()

    for i, inst in enumerate(instances, 1):
        lam = choose_lambda(inst)
        f_star, _x_star, stats = enumerate_objective(inst, lam, return_stats=True)
        scale = float(stats["range"])

        # --- eps sweep ------------------------------------------------------
        t_inst = time.time()
        cache_state = None
        cache_cd = None
        for eps in EPS_GRID:
            cfg = QAOAConfig(p=1, n_restarts=5)
            state, cd, rt = run_bals_warmstart_qaoa_state(inst, lam, cfg, eps=eps)
            idx, _f, p_opt = _sample_best(state, cd, top_k=32)
            eps_rows.append(_row(
                inst, lam, f_star, scale, idx, cd, p_opt,
                sweep_name="eps_w", sweep_value=float(eps), runtime=rt,
                method="qaoa_bals_warm_p1_epsW",
            ))
            if abs(eps - 0.25) < 1e-9:
                cache_state, cache_cd = state, cd
        if cache_state is None:
            # fallback if 0.25 wasn't in grid for some reason
            cfg = QAOAConfig(p=1, n_restarts=5)
            cache_state, cache_cd, _ = run_bals_warmstart_qaoa_state(
                inst, lam, cfg, eps=0.25,
            )

        # --- K sweep (reuses cached state) ----------------------------------
        for K in K_GRID:
            idx, _f, p_opt = _sample_best(cache_state, cache_cd, top_k=K)
            k_rows.append(_row(
                inst, lam, f_star, scale, idx, cache_cd, p_opt,
                sweep_name="top_k", sweep_value=int(K), runtime=0.0,
                method="qaoa_bals_warm_p1_K",
            ))

        print(f"[{i}/{len(instances)}] {inst.id}: "
              f"{len(EPS_GRID)} eps + {len(K_GRID)} K rows "
              f"({time.time()-t_inst:.1f}s)")

    for rows, path in ((eps_rows, args.out_eps), (k_rows, args.out_k)):
        df = pd.DataFrame(rows)
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"Wrote {len(df)} rows to {out}")
    print(f"Total runtime: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
