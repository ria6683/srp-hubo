"""Stage 4: run every QAOA variant on every instance.

    python scripts/04_run_qaoa.py --instances data/instances.pkl \
        --out results/qaoa.csv --p-max 3

Runs the full ladder, with the revision's two new positive-QAOA variants:
  * vanilla QAOA at p = 1, 2, 3
  * continuous-relaxation warm-start QAOA at p = 1, 2, 3
  * XY-ring-mixer QAOA at p = 1, 2, 3 (binary-encoding instances only)
  * NEW: BALS-seeded warm-start QAOA at p = 1, 2, 3
  * NEW: Dicke-state + complete-XY mixer at p = 1, 2, 3
         (k matched to the exact optimum's cardinality, binary-encoding
         instances only; see src/qaoa.py for k-estimation fallback)
  * Uotila et al. (QCE 2025) comparator at p = 3

Decoding rule.  Every variant returns the bitstring hat{z} = argmin of
f_lambda restricted to the top-32 most-probable computational-basis states
of the final quantum state (`_sample_best` in src/qaoa.py).  This is
deterministic given the final state and is reported explicitly to address
the reviewer's concern that decoding was underspecified.

A separate CSV is written so the classical stage and QAOA stage can be run
independently.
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
from src.objective import choose_lambda, normalised_gap, penalised_objective
from src.exact import enumerate_objective
from src.qaoa import (
    QAOAConfig, run_vanilla_qaoa, run_warmstart_qaoa, run_xy_mixer_qaoa,
    run_bals_warmstart_qaoa, run_dicke_xy_qaoa_exact_k,
)
from src.uotila import UotilaConfig, run_uotila_qaoa

LOGGER = logging.getLogger("run_qaoa")


def _row(name: str, result, inst: Instance, lam: float,
         f_star: float, scale: float) -> dict:
    util = float(inst.prices @ result.x) / inst.budget
    f = float(penalised_objective(result.x, inst, lam))
    return {
        "instance_id": inst.id,
        "n_qubits": inst.n_qubits,
        "n_assets": inst.n_assets,
        "bits_per_asset": inst.bits_per_asset,
        "method": name,
        "p": result.p,
        "lambda": lam,
        "f_lambda": f,
        "f_star": f_star,
        "scale": scale,
        "utilisation": util,
        "feasible_95_105": bool(0.95 <= util <= 1.05),
        "gap": normalised_gap(f, f_star, scale),
        "raw_gap": float(f - f_star),
        "p_opt_probability": float(result.p_opt),
        "expectation": float(result.expectation),
        "runtime_s": float(result.runtime_s),
    }


def run_instance(inst: Instance, p_max: int,
                 include_xy: bool = True,
                 include_uotila: bool = True) -> list[dict]:
    lam = choose_lambda(inst)
    f_star, _x, stats = enumerate_objective(inst, lam, return_stats=True)
    scale = stats["range"]
    rows = []
    for p in range(1, p_max + 1):
        cfg = QAOAConfig(p=p, n_restarts=10, optimizer="COBYLA")
        r = run_vanilla_qaoa(inst, lam, cfg);    rows.append(_row(f"qaoa_vanilla_p{p}", r, inst, lam, f_star, scale))
        r = run_warmstart_qaoa(inst, lam, cfg);  rows.append(_row(f"qaoa_warmstart_p{p}", r, inst, lam, f_star, scale))
        if include_xy and inst.bits_per_asset == 1:
            r = run_xy_mixer_qaoa(inst, lam, config=cfg)
            rows.append(_row(f"qaoa_xy_p{p}", r, inst, lam, f_star, scale))
        # NEW (revision): BALS-seeded warm-start — seed the warm-start state from
        # the BALS integer bit vector instead of the continuous-relaxation
        # rounding, preserving the Egger warm-start circuit.
        r = run_bals_warmstart_qaoa(inst, lam, cfg)
        rows.append(_row(f"qaoa_bals_warm_p{p}", r, inst, lam, f_star, scale))
        # NEW (revision): Dicke-state + complete-XY mixer on b=1 instances,
        # with k matched to the exact optimum's cardinality.
        if inst.bits_per_asset == 1:
            r = run_dicke_xy_qaoa_exact_k(inst, lam, cfg)
            rows.append(_row(f"qaoa_dicke_xy_p{p}", r, inst, lam, f_star, scale))
    if include_uotila:
        r = run_uotila_qaoa(inst, lam)
        rows.append(_row("qaoa_uotila_p3", r, inst, lam, f_star, scale))
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instances", default="data/instances.pkl")
    p.add_argument("--out", default="results/qaoa.csv")
    p.add_argument("--subset", type=int, default=None)
    p.add_argument("--p-max", type=int, default=3)
    p.add_argument("--no-xy", action="store_true")
    p.add_argument("--no-uotila", action="store_true")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s %(message)s")

    with open(args.instances, "rb") as fh:
        instances = pickle.load(fh)
    if args.subset:
        instances = instances[:args.subset]

    all_rows = []
    for i, inst in enumerate(instances, 1):
        t0 = time.time()
        rows = run_instance(inst, args.p_max,
                            include_xy=not args.no_xy,
                            include_uotila=not args.no_uotila)
        all_rows.extend(rows)
        print(f"[{i}/{len(instances)}] {inst.id} qubits={inst.n_qubits}: "
              f"{len(rows)} QAOA rows ({time.time()-t0:.1f}s)")

    df = pd.DataFrame(all_rows)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
