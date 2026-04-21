"""Stage 17: optimizer x initialization x depth sweep (EXP-A).

This is the scientific core of the RESP.  We run every combination of

  * optimizer     ∈ {COBYLA, L-BFGS-B, Nelder-Mead, basin_hopping}
  * initialization∈ {random, continuous-warm, BALS-warm, INTERP}
  * depth p       ∈ {1, 2, 3, 4, 5, 6}
  * mixer         = X  (the standard transverse-field mixer)

on every benchmark instance.  Each (instance, optimizer, init, p) cell
produces one row with the decoded gap, probability on the exact
minimum, and run-time.

Grid size: 4 × 4 × 6 × 35 = 3360 cells by default.  A smaller
grid can be selected with --optimizer-grid SHORT, --init-grid SHORT,
--depth-grid SHORT.

    python scripts/17_optimizer_sweep.py \
        --instances data/instances.pkl \
        --out       results/opt_sweep.csv \
        --optimizer-grid SHORT   # only {COBYLA, L-BFGS-B}
        --depth-grid 1 2 3       # only p = 1,2,3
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
from scipy.optimize import basinhopping, minimize

from src.bals import run_bals
from src.exact import enumerate_objective
from src.instances import Instance
from src.objective import (
    choose_lambda, decode_shares, normalised_gap, share_to_bits,
)
from src.qaoa import (
    _apply_cost, _apply_x_mixer, _plus_state, _qaoa_expectation,
    _sample_best, _warm_start_from_bits, _warm_start_state, cost_diagonal,
)

LOGGER = logging.getLogger("opt_sweep")


# ---------------------------------------------------------------------------
# Initialisations
# ---------------------------------------------------------------------------

def _make_init(inst: Instance, lam: float, init_name: str) -> np.ndarray:
    n = inst.n_qubits
    if init_name == "random" or init_name == "uniform":
        return _plus_state(n)  # random refers to random params, not random state
    if init_name == "warmstart":
        return _warm_start_state(inst, lam)
    if init_name == "bals_warm":
        bals = run_bals(inst, lam)
        bits = share_to_bits(bals.x, inst)
        return _warm_start_from_bits(bits)
    raise ValueError(init_name)


def _param_init(init_name: str, p: int, rng: np.random.Generator) -> np.ndarray:
    """Parameter initialisation policy: random, INTERP, or FOURIER."""
    if init_name == "INTERP":
        # Linear interpolation across layers: gamma goes from gamma_end toward 0
        # as we ramp, beta goes from 0 toward beta_end.  Random values for the
        # endpoints, deterministic interpolation between.
        gamma_end = rng.uniform(0, 2 * np.pi)
        beta_end = rng.uniform(0, np.pi)
        gammas = np.linspace(gamma_end, 0.1 * gamma_end, p)
        betas = np.linspace(0.1 * beta_end, beta_end, p)
        return np.concatenate([gammas, betas])
    # Default: iid uniform in (0, 2π)
    return rng.uniform(0, 2 * np.pi, size=2 * p)


# ---------------------------------------------------------------------------
# Optimiser dispatch
# ---------------------------------------------------------------------------

def _optimise(cost_diag: np.ndarray, n: int, init_state: np.ndarray,
              p: int, optimizer: str, init_name: str,
              n_restarts: int, seed: int) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    best_f = np.inf
    best_params = None

    args = (cost_diag, n, init_state, "x")

    for r in range(n_restarts):
        x0 = _param_init(init_name, p, rng)
        if optimizer == "COBYLA":
            res = minimize(_qaoa_expectation, x0, args=args,
                           method="COBYLA",
                           options={"maxiter": 200, "rhobeg": 0.5})
        elif optimizer == "L-BFGS-B":
            res = minimize(_qaoa_expectation, x0, args=args,
                           method="L-BFGS-B",
                           options={"maxiter": 200, "gtol": 1e-6})
        elif optimizer == "Nelder-Mead":
            res = minimize(_qaoa_expectation, x0, args=args,
                           method="Nelder-Mead",
                           options={"maxiter": 400, "xatol": 1e-4,
                                    "fatol": 1e-6})
        elif optimizer == "basin_hopping":
            # Inner: COBYLA.  Outer: 5 random hops.  Capped to keep runtime manageable.
            inner = {"method": "COBYLA", "args": args,
                     "options": {"maxiter": 100, "rhobeg": 0.5}}
            res = basinhopping(_qaoa_expectation, x0,
                               minimizer_kwargs=inner,
                               niter=5, seed=int(rng.integers(0, 2**31)),
                               disp=False)
        else:
            raise ValueError(optimizer)
        if res.fun < best_f:
            best_f = res.fun
            best_params = res.x
    return best_params, float(best_f)


def _run_cell(inst: Instance, lam: float, f_star: float, scale: float,
              optimizer: str, init_name: str, p: int,
              n_restarts: int, seed: int) -> dict:
    t0 = time.time()
    n = inst.n_qubits
    cd = cost_diagonal(inst, lam)
    init_state = _make_init(inst, lam, init_name)
    params, _expect = _optimise(
        cd, n, init_state, p, optimizer, init_name, n_restarts, seed,
    )
    # Final state
    state = init_state.astype(np.complex128, copy=True)
    gammas, betas = params[:p], params[p:]
    for layer in range(p):
        state = _apply_cost(state, gammas[layer], cd)
        state = _apply_x_mixer(state, betas[layer], n)
    idx, f_best, p_opt = _sample_best(state, cd, top_k=32)
    bits = np.array([(idx >> k) & 1 for k in range(n)], dtype=np.int64)
    x = decode_shares(bits, inst)
    util = float(inst.prices @ x) / inst.budget
    return {
        "instance_id": inst.id,
        "n_qubits": inst.n_qubits,
        "n_assets": inst.n_assets,
        "bits_per_asset": inst.bits_per_asset,
        "optimizer": optimizer,
        "init": init_name,
        "p": p,
        "lambda": lam,
        "f_lambda": f_best,
        "f_star": f_star,
        "scale": scale,
        "utilisation": util,
        "feasible_95_105": bool(0.95 <= util <= 1.05),
        "gap": normalised_gap(f_best, f_star, scale),
        "raw_gap": f_best - f_star,
        "p_opt_probability": p_opt,
        "runtime_s": time.time() - t0,
    }


OPTIMIZER_GRIDS = {
    "FULL": ["COBYLA", "L-BFGS-B", "Nelder-Mead", "basin_hopping"],
    "SHORT": ["COBYLA", "L-BFGS-B"],
    "MEDIUM": ["COBYLA", "L-BFGS-B", "basin_hopping"],
}
INIT_GRIDS = {
    "FULL": ["random", "warmstart", "bals_warm", "INTERP"],
    "SHORT": ["random", "bals_warm"],
    "MEDIUM": ["random", "warmstart", "bals_warm"],
}
DEFAULT_DEPTHS = [1, 2, 3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="data/instances.pkl")
    ap.add_argument("--out", default="results/opt_sweep.csv")
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--optimizer-grid", choices=list(OPTIMIZER_GRIDS),
                    default="MEDIUM")
    ap.add_argument("--init-grid", choices=list(INIT_GRIDS),
                    default="MEDIUM")
    ap.add_argument("--depth-grid", nargs="+", type=int,
                    default=DEFAULT_DEPTHS)
    ap.add_argument("--n-restarts", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20260418)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s %(message)s",
    )

    with open(args.instances, "rb") as fh:
        instances = pickle.load(fh)
    if args.subset:
        instances = instances[: args.subset]

    optimizers = OPTIMIZER_GRIDS[args.optimizer_grid]
    inits = INIT_GRIDS[args.init_grid]
    depths = args.depth_grid

    total_cells = len(instances) * len(optimizers) * len(inits) * len(depths)
    print(f"Grid: {len(instances)} instances × {len(optimizers)} optimizers "
          f"× {len(inits)} inits × {len(depths)} depths = "
          f"{total_cells} cells")

    rows: list[dict] = []
    t_global = time.time()
    for i, inst in enumerate(instances, 1):
        lam = choose_lambda(inst)
        f_star, _x_star, stats = enumerate_objective(
            inst, lam, return_stats=True,
        )
        scale = float(stats["range"])
        t_inst = time.time()
        for optimizer in optimizers:
            for init in inits:
                for p in depths:
                    row = _run_cell(
                        inst, lam, f_star, scale,
                        optimizer, init, p,
                        n_restarts=args.n_restarts,
                        seed=args.seed + p * 101 + hash(init) % 1000,
                    )
                    rows.append(row)
        elapsed = time.time() - t_global
        print(f"[{i}/{len(instances)}] {inst.id}: "
              f"{len(optimizers)*len(inits)*len(depths)} cells "
              f"({time.time()-t_inst:.1f}s, total {elapsed:.0f}s)")
        # Periodic save so we don't lose partial results
        if i % 5 == 0 or i == len(instances):
            tmp_df = pd.DataFrame(rows)
            out = pathlib.Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp_df.to_csv(out, index=False)

    df = pd.DataFrame(rows)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out} "
          f"in {time.time()-t_global:.0f}s total")


if __name__ == "__main__":
    main()
