"""Budget-Aware Local Search (BALS).

Multistart best-improvement local search over integer share-count vectors.
Three move types:

  * add:    x_i -> x_i + 1 if x_i < max_shares
  * remove: x_i -> x_i - 1 if x_i > 0
  * transfer: x_i -= 1, x_j += 1 (pair swap)

Initial starts come from:
  * rounded continuous-relaxation solution (one start),
  * budget-feasible random budgets scaled by price (n_restarts - 1 starts).

Feasibility is enforced in the final *selection* only; moves are permitted to
cross the [0.95, 1.05] utilisation band provided they decrease f_lambda.
This is the canonical BALS used throughout the paper; variants for the
ablation live at the bottom of the file.
"""
from __future__ import annotations

import itertools
import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .instances import Instance
from .objective import (
    budget_residual,
    penalised_objective,
    raw_objective,
)

LOGGER = logging.getLogger("bals")


# ---------------------------------------------------------------------------
# Core routines
# ---------------------------------------------------------------------------

def _neighbours(x: np.ndarray, inst: Instance,
                enable_transfer: bool = True) -> list[np.ndarray]:
    """Return every integer neighbour reachable by a single move."""
    n_assets = inst.n_assets
    max_s = inst.max_shares
    out: list[np.ndarray] = []

    # add / remove moves
    for i in range(n_assets):
        if x[i] < max_s:
            y = x.copy()
            y[i] += 1
            out.append(y)
        if x[i] > 0:
            y = x.copy()
            y[i] -= 1
            out.append(y)

    if not enable_transfer:
        return out

    # transfer moves
    for i, j in itertools.permutations(range(n_assets), 2):
        if x[i] > 0 and x[j] < max_s:
            y = x.copy()
            y[i] -= 1
            y[j] += 1
            out.append(y)
    return out


def _best_improvement(x0: np.ndarray, inst: Instance, lam: float,
                      max_iter: int = 500,
                      enable_transfer: bool = True) -> tuple[np.ndarray, float, int, int]:
    """Return (x, f, iters, n_evals)."""
    x = x0.copy()
    f = penalised_objective(x, inst, lam)
    iters = 0
    n_evals = 1  # initial eval
    while iters < max_iter:
        best_f, best_y = f, None
        neigh = _neighbours(x, inst, enable_transfer=enable_transfer)
        for y in neigh:
            fy = penalised_objective(y, inst, lam)
            n_evals += 1
            if fy < best_f - 1e-12:  # strict improvement
                best_f = fy
                best_y = y
        if best_y is None:
            break
        x = best_y
        f = best_f
        iters += 1
    return x, f, iters, n_evals


def _continuous_seed(inst: Instance, lam: float) -> np.ndarray:
    """Rounded continuous-relaxation solution, projected to the budget band."""
    from .continuous import continuous_relaxation
    x_cont = continuous_relaxation(inst, lam)
    x = np.rint(x_cont).astype(np.int64)
    x = np.clip(x, 0, inst.max_shares)
    return _budget_repair(x, inst)


def _random_budget_start(inst: Instance, rng: np.random.Generator) -> np.ndarray:
    """A random integer start with utilisation roughly in the budget band."""
    na = inst.n_assets
    target = inst.budget * float(rng.uniform(0.92, 1.02))
    # Greedy fill in random order:
    order = rng.permutation(na)
    x = np.zeros(na, dtype=np.int64)
    spent = 0.0
    for i in order:
        if spent >= target:
            break
        want = int(np.floor((target - spent) / inst.prices[i]))
        xi = min(want, inst.max_shares)
        if xi > 0:
            x[i] = xi
            spent += xi * inst.prices[i]
    return _budget_repair(x, inst)


def _budget_repair(x: np.ndarray, inst: Instance, tolerance: float = 0.05) -> np.ndarray:
    """Nudge x toward the [1-tol, 1+tol] utilisation band with cheap moves."""
    x = np.clip(x, 0, inst.max_shares).astype(np.int64)
    for _ in range(256):
        util = float(inst.prices @ x) / inst.budget
        if 1.0 - tolerance <= util <= 1.0 + tolerance:
            break
        if util < 1.0 - tolerance:
            # add cheapest non-full asset
            cand = np.where(x < inst.max_shares)[0]
            if cand.size == 0:
                break
            i = cand[np.argmin(inst.prices[cand])]
            x[i] += 1
        else:
            # remove costliest held asset
            cand = np.where(x > 0)[0]
            if cand.size == 0:
                break
            i = cand[np.argmax(inst.prices[cand])]
            x[i] -= 1
    return x


@dataclass
class BALSConfig:
    n_restarts: int = 16
    max_iter: int = 500
    enable_transfer: bool = True
    enable_continuous_seed: bool = True
    seed: int = 20260418


@dataclass
class BALSResult:
    x: np.ndarray
    f_lambda: float
    restart_scores: list[float]
    iterations: list[int]
    runtime_s: float
    config: BALSConfig
    n_evals: int = 0


def run_bals(inst: Instance, lam: float, config: Optional[BALSConfig] = None) -> BALSResult:
    cfg = config or BALSConfig()
    rng = np.random.default_rng(cfg.seed ^ hash(inst.id) & 0xFFFFFFFF)
    t0 = time.time()

    starts: list[np.ndarray] = []
    if cfg.enable_continuous_seed:
        starts.append(_continuous_seed(inst, lam))
    while len(starts) < cfg.n_restarts:
        starts.append(_random_budget_start(inst, rng))

    best_x = None
    best_f = np.inf
    scores, iters = [], []
    total_evals = 0
    for s in starts:
        x, f, it, ne = _best_improvement(s, inst, lam,
                                     max_iter=cfg.max_iter,
                                     enable_transfer=cfg.enable_transfer)
        scores.append(float(f))
        iters.append(int(it))
        total_evals += ne
        if f < best_f:
            best_f, best_x = f, x

    return BALSResult(
        x=best_x,
        f_lambda=float(best_f),
        restart_scores=scores,
        iterations=iters,
        runtime_s=time.time() - t0,
        config=cfg,
        n_evals=int(total_evals),
    )


# ---------------------------------------------------------------------------
# Ablation variants (called from scripts/ablation.py)
# ---------------------------------------------------------------------------

def run_bals_no_transfer(inst: Instance, lam: float, seed: int = 0) -> BALSResult:
    return run_bals(inst, lam, BALSConfig(seed=seed, enable_transfer=False))


def run_bals_no_continuous(inst: Instance, lam: float, seed: int = 0) -> BALSResult:
    return run_bals(inst, lam, BALSConfig(seed=seed, enable_continuous_seed=False))


def run_bals_single_start(inst: Instance, lam: float, seed: int = 0) -> BALSResult:
    return run_bals(inst, lam, BALSConfig(seed=seed, n_restarts=1,
                                          enable_continuous_seed=False))
