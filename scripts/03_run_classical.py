"""Stage 3: run every classical method on every instance.

    python scripts/03_run_classical.py --instances data/instances.pkl \
        --out results/classical.csv

Writes a long-format CSV (one row per (instance, method)) with columns:
  instance_id, n_qubits, method, f_lambda, utilisation, feasible_95_105,
  gap, raw_gap, runtime_s, lambda.

The CSV is the single source of truth used by the analysis / paper-building
scripts downstream.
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

from src.instances import Instance
from src.objective import (
    LAMBDA_LADDER, choose_lambda, decode_shares, penalised_objective,
    raw_objective, normalised_gap,
)
from src.exact import enumerate_objective
from src.continuous import continuous_then_round
from src.bals import run_bals, run_bals_no_transfer, run_bals_no_continuous, run_bals_single_start
from src.sa import run_sa
from src.tabu import run_tabu
from src.ga import run_ga
from src.miqp import mip_quadratic_relaxation
from src.sbif import run_simulated_bifurcation, bSBConfig

LOGGER = logging.getLogger("run_classical")


def _evaluate_point(name: str, x: np.ndarray, runtime: float,
                    inst: Instance, lam: float,
                    f_star: float, scale: float) -> dict:
    f = penalised_objective(x, inst, lam)
    util = float(inst.prices @ x) / inst.budget
    return {
        "instance_id": inst.id,
        "n_qubits": inst.n_qubits,
        "n_assets": inst.n_assets,
        "bits_per_asset": inst.bits_per_asset,
        "method": name,
        "lambda": lam,
        "f_lambda": float(f),
        "f_star": float(f_star),
        "scale": float(scale),
        "utilisation": float(util),
        "feasible_95_105": bool(0.95 <= util <= 1.05),
        "gap": normalised_gap(f, f_star, scale),
        "raw_gap": float(f - f_star),
        "runtime_s": float(runtime),
    }


def run_instance(inst: Instance, *, include_mip: bool = True,
                 include_ablation: bool = True) -> list[dict]:
    # Per-instance lambda selection
    lam = choose_lambda(inst)
    # Exact reference + scale
    f_star, _x_star, stats = enumerate_objective(inst, lam, return_stats=True)
    scale = stats["range"]

    rows: list[dict] = []

    # Exact point
    rows.append({
        "instance_id": inst.id, "n_qubits": inst.n_qubits,
        "n_assets": inst.n_assets, "bits_per_asset": inst.bits_per_asset,
        "method": "exact", "lambda": lam,
        "f_lambda": f_star, "f_star": f_star, "scale": scale,
        "utilisation": float(inst.prices @ stats["best_x"]) / inst.budget,
        "feasible_95_105": bool(0.95 <= float(inst.prices @ stats["best_x"]) / inst.budget <= 1.05),
        "gap": 0.0, "raw_gap": 0.0, "runtime_s": 0.0,
    })

    # Continuous+round
    t0 = time.time()
    x_ct, f_ct = continuous_then_round(inst, lam)
    rows.append(_evaluate_point("continuous", x_ct, time.time() - t0,
                                inst, lam, f_star, scale))

    # BALS (full)
    r = run_bals(inst, lam)
    rows.append(_evaluate_point("bals", r.x, r.runtime_s, inst, lam, f_star, scale))

    # BALS ablations
    if include_ablation:
        r = run_bals_no_transfer(inst, lam)
        rows.append(_evaluate_point("bals_no_transfer", r.x, r.runtime_s, inst, lam, f_star, scale))
        r = run_bals_no_continuous(inst, lam)
        rows.append(_evaluate_point("bals_no_continuous", r.x, r.runtime_s, inst, lam, f_star, scale))
        r = run_bals_single_start(inst, lam)
        rows.append(_evaluate_point("bals_single_start", r.x, r.runtime_s, inst, lam, f_star, scale))

    # SA
    r = run_sa(inst, lam)
    rows.append(_evaluate_point("sa", r.x, r.runtime_s, inst, lam, f_star, scale))

    # Tabu
    r = run_tabu(inst, lam)
    rows.append(_evaluate_point("tabu", r.x, r.runtime_s, inst, lam, f_star, scale))

    # GA
    r = run_ga(inst, lam)
    rows.append(_evaluate_point("ga", r.x, r.runtime_s, inst, lam, f_star, scale))

    # Simulated Bifurcation (quantum-inspired classical baseline)
    try:
        r = run_simulated_bifurcation(inst, lam, bSBConfig(n_restarts=16,
                                                            n_steps=800))
        rows.append(_evaluate_point("simulated_bifurcation", r.x, r.runtime_s,
                                    inst, lam, f_star, scale))
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("bSB failed on %s: %s", inst.id, exc)

    # MIP quadratic-relaxation baseline (skips higher-order terms, then
    # evaluates full objective at the integer solution)
    if include_mip:
        try:
            r = mip_quadratic_relaxation(inst, lam, time_limit=30.0)
            rows.append(_evaluate_point("mip_qrelax", r.x, r.runtime_s,
                                        inst, lam, f_star, scale))
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("MIP skipped on %s: %s", inst.id, exc)

    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instances", default="data/instances.pkl")
    p.add_argument("--out", default="results/classical.csv")
    p.add_argument("--subset", type=int, default=None,
                   help="Only run the first N instances (smoke test).")
    p.add_argument("--no-mip", action="store_true")
    p.add_argument("--no-ablation", action="store_true")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s %(message)s")

    with open(args.instances, "rb") as fh:
        instances = pickle.load(fh)
    if args.subset:
        instances = instances[:args.subset]

    all_rows: list[dict] = []
    for i, inst in enumerate(instances, 1):
        t0 = time.time()
        rows = run_instance(inst,
                            include_mip=not args.no_mip,
                            include_ablation=not args.no_ablation)
        all_rows.extend(rows)
        LOGGER.info("[%3d/%3d] %s: %d rows in %.1fs",
                    i, len(instances), inst.id, len(rows), time.time() - t0)
        print(f"[{i}/{len(instances)}] {inst.id}: {len(rows)} rows ({time.time()-t0:.1f}s)")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
