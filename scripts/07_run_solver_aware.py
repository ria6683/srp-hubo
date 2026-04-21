"""Stage 7: solver-aware penalty protocol.

For each (instance, solver) pair, sweep lambda over the ladder and pick the
smallest feasible lambda.  Report raw + normalised gap under both protocols
side by side.  This addresses the single strongest review objection: that
the shared-lambda headline confounds optimisation quality with penalty
protocol.

Output CSV columns:
  instance_id, n_qubits, method, shared_lambda, shared_feasible,
  shared_f_raw, shared_f_lambda, solver_aware_lambda,
  solver_aware_feasible, solver_aware_f_raw, solver_aware_f_lambda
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
from src.objective import LAMBDA_LADDER, choose_lambda, raw_objective
from src.penalty import shared_vs_solver_aware


LOGGER = logging.getLogger("solver_aware")


def _bals_runner(inst, lam):
    from src.bals import run_bals, BALSConfig
    return run_bals(inst, lam, BALSConfig())


def _sa_runner(inst, lam):
    from src.sa import run_sa
    return run_sa(inst, lam)


def _tabu_runner(inst, lam):
    from src.tabu import run_tabu
    return run_tabu(inst, lam)


def _ga_runner(inst, lam):
    from src.ga import run_ga
    return run_ga(inst, lam)


def _vanilla_runner(inst, lam):
    from src.qaoa import run_vanilla_qaoa, QAOAConfig
    return run_vanilla_qaoa(inst, lam, QAOAConfig(p=1, n_restarts=5))


def _warmstart_runner(inst, lam):
    from src.qaoa import run_warmstart_qaoa, QAOAConfig
    return run_warmstart_qaoa(inst, lam, QAOAConfig(p=1, n_restarts=5))


def _bals_warm_runner(inst, lam):
    from src.qaoa import run_bals_warmstart_qaoa, QAOAConfig
    return run_bals_warmstart_qaoa(inst, lam, QAOAConfig(p=1, n_restarts=5))


def _dicke_xy_runner(inst, lam):
    from src.qaoa import run_dicke_xy_qaoa_exact_k, QAOAConfig
    return run_dicke_xy_qaoa_exact_k(inst, lam, QAOAConfig(p=1, n_restarts=5))


RUNNERS = {
    "BALS": _bals_runner,
    "SA": _sa_runner,
    "Tabu": _tabu_runner,
    "GA": _ga_runner,
    "QAOA vanilla p=1": _vanilla_runner,
    "QAOA warm-start p=1": _warmstart_runner,
    "QAOA BALS-warm p=1": _bals_warm_runner,
    "QAOA Dicke+XY_c p=1": _dicke_xy_runner,
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instances", default="data/instances.pkl")
    p.add_argument("--out", default="results/solver_aware.csv")
    p.add_argument("--subset", type=int, default=None,
                   help="run only first N instances (smoke)")
    p.add_argument("--methods", default=",".join(RUNNERS.keys()),
                   help="comma-separated method names")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s %(message)s")

    with open(args.instances, "rb") as fh:
        instances = pickle.load(fh)
    if args.subset:
        instances = instances[:args.subset]

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    rows = []
    for inst in instances:
        shared_lam = choose_lambda(inst)
        _f_star, x_star, _st = enumerate_objective(inst, shared_lam,
                                                   return_stats=True)
        f_star_raw = raw_objective(x_star, inst)
        for m in methods:
            if m not in RUNNERS:
                continue
            runner = RUNNERS[m]
            # XY-style QAOA is only meaningful on bits_per_asset == 1
            if "Dicke" in m and inst.bits_per_asset != 1:
                continue
            try:
                res = shared_vs_solver_aware(runner, inst, shared_lam,
                                             LAMBDA_LADDER, tolerance=0.05)
            except Exception as e:
                LOGGER.warning("%s on %s failed: %s", m, inst.id, e)
                continue
            rows.append({
                "instance_id": inst.id,
                "n_qubits": inst.n_qubits,
                "bits_per_asset": inst.bits_per_asset,
                "method": m,
                "f_star_raw": f_star_raw,
                "shared_lambda": res["shared_lambda"],
                "shared_feasible": res["shared_feasible"],
                "shared_utilisation": res["shared_utilisation"],
                "shared_f_raw": res["shared_f_raw"],
                "shared_f_lambda": res["shared_f_lambda"],
                "solver_aware_lambda": res["solver_aware_lambda"],
                "solver_aware_feasible": res["solver_aware_feasible"],
                "solver_aware_utilisation": res["solver_aware_utilisation"],
                "solver_aware_f_raw": res["solver_aware_f_raw"],
                "solver_aware_f_lambda": res["solver_aware_f_lambda"],
                "delta_raw": res["delta_raw"],
            })
            LOGGER.info("%s / %-22s  shared_feas=%s  SA_feas=%s  delta_raw=%+.4f",
                        inst.id, m, res["shared_feasible"],
                        res["solver_aware_feasible"], res["delta_raw"])

    df = pd.DataFrame(rows)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
