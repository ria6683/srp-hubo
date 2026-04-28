"""Stage 17: optimizer x initialization x depth sweep (EXP-A).

Phase-3 update:

  * A single ``--scale`` flag picks one of four named presets (smoke /
    v1 / option-b / option-a) that trade wall-clock against coverage.
    Individual flags still override the preset (v1 interface preserved).
  * New optimizers: CMA-ES (uses the ``cma`` package if importable,
    falls back to ``scipy.optimize.differential_evolution``).  This
    answers Reviewer 1's R1-M4 request for a gradient-free, global
    optimiser alongside COBYLA / L-BFGS-B.
  * New parameter inits: TQA (Trotterised quantum annealing schedule;
    Zhou et al.) and FOURIER (a low-dimensional cosine/sine
    reparametrisation; Zhou et al., also cited by Akshay et al.).
    These join ``random`` and ``INTERP`` on the init-grid.
  * New aggregation option: CVaR.  Passing ``--aggregation cvar-0.25``
    optimises the 25%-CVaR of the cost distribution rather than the
    mean (see Barkoutsos et al., *Quantum* 2020).  Default stays
    ``mean`` so v1 numbers are unchanged.
  * Parallelism: ``--n-jobs N`` dispatches individual cells across
    ``N`` worker processes (ProcessPoolExecutor).
  * Checkpoints: partial CSV flush every ``--checkpoint-every`` cells.

Presets:

    --scale v1      (reproduces v1: FULL x FULL x {1..3}, 5 restarts)
    --scale option-b   (DEFAULT): MEDIUM opt x MEDIUM init x p in {1,2,3},
                        6 restarts, TQA+FOURIER inits enabled, CMA-ES on
    --scale option-a   FULL opt x FULL init x p in {1..4}, 10 restarts,
                        TQA+FOURIER+CVaR enabled
    --scale smoke   COBYLA only, random init, p=1, 1 restart

Usage:
    python scripts/17_optimizer_sweep.py --scale option-b --n-jobs 6
    python scripts/17_optimizer_sweep.py --scale option-a --n-jobs 6 \
        --aggregation cvar-0.25  # escalation for deep-p CVaR claim
"""
from __future__ import annotations

import argparse
import concurrent.futures
import logging
import pathlib
import pickle
import sys
import time
from dataclasses import dataclass
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.optimize import basinhopping, differential_evolution, minimize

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
# Optional CMA-ES package detection
# ---------------------------------------------------------------------------

try:  # pragma: no cover - environment dependent
    import cma  # type: ignore
    _HAS_CMA = True
except Exception:
    _HAS_CMA = False


# ---------------------------------------------------------------------------
# Scale presets
# ---------------------------------------------------------------------------

SCALE_PRESETS: dict[str, dict[str, Any]] = {
    "v1": dict(
        optimizer_grid="FULL", init_grid="FULL", param_init_grid="random,INTERP",
        depth_grid="1,2,3", n_restarts=5, aggregation="mean",
    ),
    "option-b": dict(
        optimizer_grid="MEDIUM_CMA", init_grid="MEDIUM",
        param_init_grid="random,INTERP,TQA,FOURIER",
        depth_grid="1,2,3", n_restarts=6, aggregation="mean",
    ),
    "option-a": dict(
        optimizer_grid="FULL_CMA", init_grid="FULL",
        param_init_grid="random,INTERP,TQA,FOURIER",
        depth_grid="1,2,3,4", n_restarts=10, aggregation="mean",
    ),
    "smoke": dict(
        optimizer_grid="SMOKE", init_grid="SHORT",
        param_init_grid="random", depth_grid="1",
        n_restarts=1, aggregation="mean",
    ),
}


# ---------------------------------------------------------------------------
# Optimiser / init grids
# ---------------------------------------------------------------------------

OPTIMIZER_GRIDS: dict[str, list[str]] = {
    "SMOKE": ["COBYLA"],
    "SHORT": ["COBYLA", "L-BFGS-B"],
    "MEDIUM": ["COBYLA", "L-BFGS-B", "basin_hopping"],
    "MEDIUM_CMA": ["COBYLA", "L-BFGS-B", "CMA-ES"],
    "FULL": ["COBYLA", "L-BFGS-B", "Nelder-Mead", "basin_hopping"],
    "FULL_CMA": ["COBYLA", "L-BFGS-B", "Nelder-Mead", "basin_hopping", "CMA-ES"],
}
INIT_GRIDS: dict[str, list[str]] = {
    "SHORT": ["random", "bals_warm"],
    "MEDIUM": ["random", "warmstart", "bals_warm"],
    "FULL": ["random", "warmstart", "bals_warm"],
}


# ---------------------------------------------------------------------------
# Initial-state builders
# ---------------------------------------------------------------------------

def _make_init(inst: Instance, lam: float, init_name: str) -> np.ndarray:
    n = inst.n_qubits
    if init_name == "random" or init_name == "uniform":
        return _plus_state(n)
    if init_name == "warmstart":
        return _warm_start_state(inst, lam)
    if init_name == "bals_warm":
        bals = run_bals(inst, lam)
        bits = share_to_bits(bals.x, inst)
        return _warm_start_from_bits(bits)
    raise ValueError(f"unknown init_state: {init_name}")


# ---------------------------------------------------------------------------
# Parameter initialisations
# ---------------------------------------------------------------------------

def _param_init(param_init: str, p: int,
                rng: np.random.Generator) -> np.ndarray:
    """Parameter init policy.  Returns a 2p-vector (gamma..., beta...)."""
    if param_init == "INTERP":
        gamma_end = rng.uniform(0, 2 * np.pi)
        beta_end = rng.uniform(0, np.pi)
        gammas = np.linspace(gamma_end, 0.1 * gamma_end, p)
        betas = np.linspace(0.1 * beta_end, beta_end, p)
        return np.concatenate([gammas, betas])
    if param_init == "TQA":
        # Trotterised quantum-annealing schedule (Sack & Serbyn 2021):
        # linear ramp from pure-X mixer to pure-cost over p layers, with
        # small random jitter so restarts cover a neighbourhood.
        dt = rng.uniform(0.6, 0.9)  # total annealing time in units of pi
        frac = (np.arange(1, p + 1) - 0.5) / p       # shape (p,)
        gammas = dt * frac + 0.05 * rng.standard_normal(p)
        betas = dt * (1.0 - frac) + 0.05 * rng.standard_normal(p)
        return np.concatenate([gammas, betas])
    if param_init == "FOURIER":
        # Zhou et al. 2020: reparametrise (gamma_k, beta_k) via q cosine
        # coefficients (u_j, v_j), q = min(p, 3).  Low-frequency modes
        # are known to be transferable across depths.
        q = min(p, 3)
        u = 0.3 * rng.standard_normal(q)
        v = 0.3 * rng.standard_normal(q)
        k_idx = (np.arange(1, p + 1) - 0.5)           # shape (p,)
        gammas = np.zeros(p)
        betas = np.zeros(p)
        for j in range(q):
            phase = (j + 0.5) * k_idx * np.pi / p
            gammas += u[j] * np.sin(phase)
            betas += v[j] * np.cos(phase)
        # Keep magnitude O(1); otherwise flat landscape traps in barren region
        gammas = gammas * 2.0
        betas = betas * 2.0
        return np.concatenate([gammas, betas])
    # default random uniform
    return rng.uniform(0, 2 * np.pi, size=2 * p)


# ---------------------------------------------------------------------------
# CVaR objective wrapper
# ---------------------------------------------------------------------------

def _cvar_objective(params: np.ndarray, cost_diag: np.ndarray,
                    n: int, init_state: np.ndarray, mixer: str,
                    alpha: float) -> float:
    """CVaR at level alpha of the cost distribution under QAOA final state.

    Lower-tail CVaR: we want the expected value of the cost conditional
    on being in the best-alpha fraction of sampled bitstrings (weighted
    by |amplitude|^2).  ``alpha=1`` reproduces the plain expectation.
    """
    p = len(params) // 2
    gammas, betas = params[:p], params[p:]
    state = init_state.astype(np.complex128, copy=True)
    for layer in range(p):
        state = _apply_cost(state, gammas[layer], cost_diag)
        if mixer == "x":
            state = _apply_x_mixer(state, betas[layer], n)
        else:
            raise ValueError(f"cvar wrapper expects mixer 'x', got {mixer}")
    probs = np.abs(state) ** 2
    order = np.argsort(cost_diag)           # ascending cost
    cum = np.cumsum(probs[order])
    # index of the first bitstring where cumulative probability >= alpha
    cut = int(np.searchsorted(cum, alpha))
    cut = max(cut, 0)
    kept = order[: cut + 1]
    kept_probs = probs[kept].copy()
    # shrink the last one so cumulative mass is exactly alpha
    overflow = kept_probs.sum() - alpha
    if overflow > 0 and cut < len(order):
        kept_probs[-1] -= overflow
    if kept_probs.sum() <= 0:
        return float((probs * cost_diag).sum())
    return float((kept_probs * cost_diag[kept]).sum() / kept_probs.sum())


# ---------------------------------------------------------------------------
# Optimiser dispatch
# ---------------------------------------------------------------------------

def _optimise(cost_diag: np.ndarray, n: int, init_state: np.ndarray,
              p: int, optimizer: str, param_init: str,
              n_restarts: int, aggregation: str,
              seed: int) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    best_f = np.inf
    best_params = None

    if aggregation.startswith("cvar"):
        alpha = float(aggregation.split("-", 1)[1])
        def _fun(x):  # noqa: E306
            return _cvar_objective(x, cost_diag, n, init_state, "x", alpha)
    else:
        def _fun(x):  # noqa: E306
            return _qaoa_expectation(x, cost_diag, n, init_state, "x")

    # Bounds for global optimisers — periodic, but a box is enough.
    lb_ub = [(-np.pi, 3 * np.pi)] * (2 * p)

    for r in range(n_restarts):
        x0 = _param_init(param_init, p, rng)
        if optimizer == "COBYLA":
            res = minimize(_fun, x0, method="COBYLA",
                           options={"maxiter": 200, "rhobeg": 0.5})
            fun, xsol = float(res.fun), np.asarray(res.x)
        elif optimizer == "L-BFGS-B":
            res = minimize(_fun, x0, method="L-BFGS-B",
                           options={"maxiter": 200, "gtol": 1e-6})
            fun, xsol = float(res.fun), np.asarray(res.x)
        elif optimizer == "Nelder-Mead":
            res = minimize(_fun, x0, method="Nelder-Mead",
                           options={"maxiter": 400, "xatol": 1e-4,
                                    "fatol": 1e-6})
            fun, xsol = float(res.fun), np.asarray(res.x)
        elif optimizer == "basin_hopping":
            inner = {"method": "COBYLA",
                     "options": {"maxiter": 100, "rhobeg": 0.5}}
            res = basinhopping(_fun, x0,
                               minimizer_kwargs=inner,
                               niter=5, seed=int(rng.integers(0, 2**31)),
                               disp=False)
            fun, xsol = float(res.fun), np.asarray(res.x)
        elif optimizer == "CMA-ES":
            if _HAS_CMA:
                sigma0 = 0.6
                es = cma.CMAEvolutionStrategy(
                    list(x0), sigma0,
                    {"bounds": [[-np.pi] * (2 * p), [3 * np.pi] * (2 * p)],
                     "verbose": -9, "maxiter": 60,
                     "seed": int(rng.integers(1, 2**31))},
                )
                es.optimize(_fun)
                xsol = np.asarray(es.result.xbest
                                  if es.result.xbest is not None else x0)
                fun = float(_fun(xsol))
            else:
                # differential_evolution as a CMA-ES substitute.  This is
                # not identical but covers the "gradient-free global"
                # requirement in R1-M4 without adding a hard dependency.
                res = differential_evolution(
                    _fun, lb_ub, maxiter=30, popsize=10, tol=1e-5,
                    seed=int(rng.integers(1, 2**31)),
                    polish=False, init="sobol",
                )
                fun, xsol = float(res.fun), np.asarray(res.x)
        else:
            raise ValueError(optimizer)
        if fun < best_f:
            best_f = fun
            best_params = xsol
    return best_params, float(best_f)


# ---------------------------------------------------------------------------
# Per-cell worker
# ---------------------------------------------------------------------------

@dataclass
class OptCell:
    inst: Any
    lam: float
    f_star: float
    scale: float
    optimizer: str
    init_name: str
    param_init: str
    p: int
    n_restarts: int
    aggregation: str
    seed: int


def _run_cell(cell: OptCell) -> dict | None:
    t0 = time.time()
    try:
        n = cell.inst.n_qubits
        cd = cost_diagonal(cell.inst, cell.lam)
        init_state = _make_init(cell.inst, cell.lam, cell.init_name)
        params, _expect = _optimise(
            cd, n, init_state, cell.p,
            cell.optimizer, cell.param_init,
            cell.n_restarts, cell.aggregation, cell.seed,
        )
        state = init_state.astype(np.complex128, copy=True)
        p = cell.p
        gammas, betas = params[:p], params[p:]
        for layer in range(p):
            state = _apply_cost(state, gammas[layer], cd)
            state = _apply_x_mixer(state, betas[layer], n)
        idx, f_best, p_opt = _sample_best(state, cd, top_k=32)
        bits = np.array([(idx >> k) & 1 for k in range(n)], dtype=np.int64)
        x = decode_shares(bits, cell.inst)
        util = float(cell.inst.prices @ x) / cell.inst.budget
    except Exception as e:  # noqa: BLE001
        LOGGER.warning("cell %s %s/%s/%s p=%d failed: %s",
                       cell.inst.id, cell.optimizer, cell.init_name,
                       cell.param_init, cell.p, e)
        return None
    return {
        "instance_id": cell.inst.id,
        "n_qubits": cell.inst.n_qubits,
        "n_assets": cell.inst.n_assets,
        "bits_per_asset": cell.inst.bits_per_asset,
        "optimizer": cell.optimizer,
        "init_state": cell.init_name,
        "param_init": cell.param_init,
        "aggregation": cell.aggregation,
        "p": cell.p,
        "n_restarts": cell.n_restarts,
        "lambda": cell.lam,
        "f_lambda": f_best,
        "f_star": cell.f_star,
        "scale": cell.scale,
        "utilisation": util,
        "feasible_95_105": bool(0.95 <= util <= 1.05),
        "gap": normalised_gap(f_best, cell.f_star, cell.scale),
        "raw_gap": f_best - cell.f_star,
        "p_opt_probability": p_opt,
        "runtime_s": time.time() - t0,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="data/instances.pkl")
    ap.add_argument("--out", default="results/opt_sweep.csv")
    ap.add_argument("--subset", type=int, default=None,
                    help="Use only the first N instances (debug).")
    ap.add_argument("--scale", choices=list(SCALE_PRESETS),
                    default="option-b",
                    help="Preset bundle; individual flags override.")
    ap.add_argument("--optimizer-grid", default=None,
                    choices=list(OPTIMIZER_GRIDS) + [None])
    ap.add_argument("--init-grid", default=None,
                    choices=list(INIT_GRIDS) + [None])
    ap.add_argument("--param-init-grid", default=None,
                    help="Comma-separated subset of {random,INTERP,TQA,FOURIER}")
    ap.add_argument("--depth-grid", default=None,
                    help="Comma-separated depths, e.g. 1,2,3")
    ap.add_argument("--n-restarts", type=int, default=None)
    ap.add_argument("--aggregation", default=None,
                    help="'mean' or 'cvar-<alpha>' e.g. cvar-0.25")
    ap.add_argument("--seed", type=int, default=20260418)
    ap.add_argument("--n-jobs", type=int, default=1,
                    help="Worker processes (1 = sequential).")
    ap.add_argument("--checkpoint-every", type=int, default=50,
                    help="Flush partial CSV every N completed cells.")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s %(message)s",
    )

    preset = SCALE_PRESETS[args.scale]
    def pick(name):  # noqa: E306
        v = getattr(args, name.replace("-", "_"))
        return v if v is not None else preset[name.replace("-", "_")]

    optimizers = OPTIMIZER_GRIDS[pick("optimizer_grid")]
    inits = INIT_GRIDS[pick("init_grid")]
    param_inits = [s.strip() for s in str(pick("param_init_grid")).split(",")
                   if s.strip()]
    depths = [int(s) for s in str(pick("depth_grid")).split(",")]
    n_restarts = int(pick("n_restarts"))
    aggregation = str(pick("aggregation"))

    with open(args.instances, "rb") as fh:
        instances = pickle.load(fh)
    if args.subset:
        instances = instances[: args.subset]

    total_cells = (len(instances) * len(optimizers) * len(inits)
                   * len(param_inits) * len(depths))
    print(f"[scale={args.scale}] grid: {len(instances)} inst × "
          f"{len(optimizers)} opt × {len(inits)} init_state × "
          f"{len(param_inits)} param_init × {len(depths)} depth "
          f"= {total_cells} cells, agg={aggregation}, n_restarts={n_restarts}")
    if "CMA-ES" in optimizers:
        print(f"  CMA-ES: {'cma package' if _HAS_CMA else 'scipy DE fallback'}")

    # Build the cell list.  Reference/scale are computed once per instance.
    cells: list[OptCell] = []
    t_ref = time.time()
    for inst in instances:
        lam = choose_lambda(inst)
        try:
            f_star, _x, stats = enumerate_objective(
                inst, lam, return_stats=True)
            scale = float(stats["range"])
        except Exception as e:
            LOGGER.warning("enumerate failed for %s: %s", inst.id, e)
            f_star, scale = float("nan"), 1.0
        for optimizer in optimizers:
            for init_name in inits:
                for param_init in param_inits:
                    for p in depths:
                        seed = (args.seed + p * 101
                                + (hash(init_name) & 0xFFFF)
                                + (hash(param_init) & 0xFFFF)
                                + (hash(optimizer) & 0xFFFF))
                        cells.append(OptCell(
                            inst=inst, lam=lam, f_star=f_star, scale=scale,
                            optimizer=optimizer, init_name=init_name,
                            param_init=param_init, p=p,
                            n_restarts=n_restarts,
                            aggregation=aggregation, seed=int(seed),
                        ))
    print(f"  built {len(cells)} cells in {time.time() - t_ref:.1f}s")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    t_global = time.time()

    def _flush():
        pd.DataFrame(rows).to_csv(out, index=False)

    if args.n_jobs <= 1:
        for k, cell in enumerate(cells, 1):
            row = _run_cell(cell)
            if row:
                rows.append(row)
            if k % args.checkpoint_every == 0:
                _flush()
                print(f"  [{k}/{len(cells)}] flushed "
                      f"({time.time() - t_global:.0f}s)")
    else:
        with concurrent.futures.ProcessPoolExecutor(
                max_workers=args.n_jobs) as pool:
            futures = {pool.submit(_run_cell, cell): cell for cell in cells}
            for k, fut in enumerate(
                    concurrent.futures.as_completed(futures), 1):
                row = fut.result()
                if row:
                    rows.append(row)
                if k % args.checkpoint_every == 0:
                    _flush()
                    print(f"  [{k}/{len(cells)}] flushed "
                          f"({time.time() - t_global:.0f}s)")

    _flush()
    print(f"Wrote {len(rows)} rows to {out} in "
          f"{time.time() - t_global:.0f}s wall-clock "
          f"(n_jobs={args.n_jobs}, scale={args.scale})")


if __name__ == "__main__":
    main()
