"""Stage 3: run every classical method on every instance.

Phase-3 update: a single ``--scale`` flag picks one of three presets
that match the EXP-K / optimizer-sweep schedule, so the three
compute-heavy scripts can be driven from a common ``run_phase3.sh``.
v1 behaviour is still the default when ``--scale v1`` is passed.

Presets:

    --scale v1       (reproduces v1 settings exactly)
    --scale option-b (DEFAULT): adds parallel-tempering baseline,
                      bSB with 16 restarts x 800 steps, SA full
    --scale option-a adds PT with a longer schedule and repeats
                      stochastic baselines twice (median reporting)
    --scale smoke    first 2 instances only, minimal PT

Writes a long-format CSV (one row per (instance, method)) with columns:
  instance_id, n_qubits, method, f_lambda, utilisation, feasible_95_105,
  gap, raw_gap, runtime_s, lambda.

    python scripts/03_run_classical.py --scale option-b
"""
from __future__ import annotations

import argparse
import logging
import pathlib
import pickle
import sys
import time
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.bals import (run_bals, run_bals_no_continuous,
                      run_bals_no_transfer, run_bals_single_start)
from src.continuous import continuous_then_round
from src.exact import enumerate_objective
from src.ga import run_ga
from src.instances import Instance
from src.miqp import mip_quadratic_relaxation
from src.objective import (LAMBDA_LADDER, choose_lambda, decode_shares,
                            normalised_gap, penalised_objective,
                            raw_objective)
from src.pt import PTConfig, run_parallel_tempering
from src.sa import SAConfig, run_sa
from src.sbif import bSBConfig, run_simulated_bifurcation
from src.tabu import run_tabu

LOGGER = logging.getLogger("run_classical")


# ---------------------------------------------------------------------------
# Scale presets
# ---------------------------------------------------------------------------

SCALE_PRESETS: dict[str, dict[str, Any]] = {
    "v1": dict(
        include_pt=False, include_mip=True, include_ablation=True,
        sa_iters=5000, sa_restarts=4,
        bsb_restarts=16, bsb_steps=800,
        pt_sweeps=2000, pt_replicas=6,
        pt_repeats=1,
    ),
    "option-b": dict(
        include_pt=True, include_mip=True, include_ablation=True,
        sa_iters=8000, sa_restarts=4,
        bsb_restarts=16, bsb_steps=800,
        pt_sweeps=3000, pt_replicas=6,
        pt_repeats=1,
    ),
    "option-a": dict(
        include_pt=True, include_mip=True, include_ablation=True,
        sa_iters=15000, sa_restarts=8,
        bsb_restarts=32, bsb_steps=1600,
        pt_sweeps=6000, pt_replicas=8,
        pt_repeats=2,
    ),
    "smoke": dict(
        include_pt=True, include_mip=False, include_ablation=False,
        sa_iters=500, sa_restarts=1,
        bsb_restarts=2, bsb_steps=100,
        pt_sweeps=200, pt_replicas=3,
        pt_repeats=1,
    ),
}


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


def run_instance(inst: Instance, preset: dict) -> list[dict]:
    lam = choose_lambda(inst)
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
        "feasible_95_105": bool(0.95 <= float(
            inst.prices @ stats["best_x"]) / inst.budget <= 1.05),
        "gap": 0.0, "raw_gap": 0.0, "runtime_s": 0.0,
    })

    # Continuous+round
    t0 = time.time()
    x_ct, _f_ct = continuous_then_round(inst, lam)
    rows.append(_evaluate_point("continuous", x_ct, time.time() - t0,
                                inst, lam, f_star, scale))

    # BALS (full)
    r = run_bals(inst, lam)
    rows.append(_evaluate_point("bals", r.x, r.runtime_s,
                                inst, lam, f_star, scale))

    # BALS ablations
    if preset["include_ablation"]:
        r = run_bals_no_transfer(inst, lam)
        rows.append(_evaluate_point("bals_no_transfer", r.x, r.runtime_s,
                                    inst, lam, f_star, scale))
        r = run_bals_no_continuous(inst, lam)
        rows.append(_evaluate_point("bals_no_continuous", r.x, r.runtime_s,
                                    inst, lam, f_star, scale))
        r = run_bals_single_start(inst, lam)
        rows.append(_evaluate_point("bals_single_start", r.x, r.runtime_s,
                                    inst, lam, f_star, scale))

    # SA
    sa_cfg = SAConfig(n_restarts=preset["sa_restarts"],
                      n_iters=preset["sa_iters"])
    r = run_sa(inst, lam, sa_cfg)
    rows.append(_evaluate_point("sa", r.x, r.runtime_s,
                                inst, lam, f_star, scale))

    # Tabu
    r = run_tabu(inst, lam)
    rows.append(_evaluate_point("tabu", r.x, r.runtime_s,
                                inst, lam, f_star, scale))

    # GA
    r = run_ga(inst, lam)
    rows.append(_evaluate_point("ga", r.x, r.runtime_s,
                                inst, lam, f_star, scale))

    # Simulated Bifurcation
    try:
        r = run_simulated_bifurcation(
            inst, lam,
            bSBConfig(n_restarts=preset["bsb_restarts"],
                      n_steps=preset["bsb_steps"]),
        )
        rows.append(_evaluate_point("simulated_bifurcation", r.x, r.runtime_s,
                                    inst, lam, f_star, scale))
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("bSB failed on %s: %s", inst.id, exc)

    # Parallel tempering (new in Phase 3)
    if preset["include_pt"]:
        pt_repeats = preset["pt_repeats"]
        best_r = None
        for rep in range(pt_repeats):
            try:
                pt_cfg = PTConfig(
                    n_replicas=preset["pt_replicas"],
                    n_sweeps=preset["pt_sweeps"],
                    seed=20260418 + rep * 7919,
                )
                r = run_parallel_tempering(inst, lam, pt_cfg)
                if best_r is None or r.f_lambda < best_r.f_lambda:
                    best_r = r
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("PT failed on %s: %s", inst.id, exc)
        if best_r is not None:
            rows.append(_evaluate_point(
                "parallel_tempering", best_r.x, best_r.runtime_s,
                inst, lam, f_star, scale))

    # MIP quadratic-relaxation baseline
    if preset["include_mip"]:
        try:
            r = mip_quadratic_relaxation(inst, lam, time_limit=30.0)
            rows.append(_evaluate_point("mip_qrelax", r.x, r.runtime_s,
                                        inst, lam, f_star, scale))
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("MIP skipped on %s: %s", inst.id, exc)

    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="data/instances.pkl")
    ap.add_argument("--out", default="results/classical.csv")
    ap.add_argument("--subset", type=int, default=None,
                    help="Only run the first N instances (smoke test).")
    ap.add_argument("--scale", choices=list(SCALE_PRESETS),
                    default="option-b")
    ap.add_argument("--no-mip", action="store_true")
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--no-pt", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s %(message)s",
    )

    preset = dict(SCALE_PRESETS[args.scale])  # shallow copy
    if args.no_mip:
        preset["include_mip"] = False
    if args.no_ablation:
        preset["include_ablation"] = False
    if args.no_pt:
        preset["include_pt"] = False

    with open(args.instances, "rb") as fh:
        instances = pickle.load(fh)
    if args.subset:
        instances = instances[: args.subset]

    print(f"[scale={args.scale}] {len(instances)} instances; "
          f"pt={preset['include_pt']} ablation={preset['include_ablation']} "
          f"mip={preset['include_mip']}")

    all_rows: list[dict] = []
    t_global = time.time()
    for i, inst in enumerate(instances, 1):
        t0 = time.time()
        rows = run_instance(inst, preset)
        all_rows.extend(rows)
        print(f"[{i}/{len(instances)}] {inst.id}: {len(rows)} rows "
              f"({time.time() - t0:.1f}s, total "
              f"{time.time() - t_global:.0f}s)")
        if i % 5 == 0 or i == len(instances):
            out = pathlib.Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(all_rows).to_csv(out, index=False)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(out, index=False)
    print(f"Wrote {len(all_rows)} rows to {out} "
          f"in {time.time() - t_global:.0f}s")


if __name__ == "__main__":
    main()
