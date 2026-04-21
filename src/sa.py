"""Simulated annealing over integer share-count vectors.

Addresses reviewer point #5: missing strong classical metaheuristic baselines.
Uses a geometric cooling schedule and the same move set as BALS (add / remove
/ transfer), with temperature-tuned acceptance.  The temperature schedule and
random seed are documented for reproducibility.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .instances import Instance
from .objective import penalised_objective
from .bals import _random_budget_start, _continuous_seed


@dataclass
class SAConfig:
    n_restarts: int = 4
    n_iters: int = 5000
    t_start: float = 1.0
    t_end: float = 1e-3
    seed: int = 20260418
    warm_start: bool = True


@dataclass
class SAResult:
    x: np.ndarray
    f_lambda: float
    runtime_s: float
    config: SAConfig
    n_evals: int = 0


def _random_move(x: np.ndarray, inst: Instance,
                 rng: np.random.Generator) -> np.ndarray:
    n_assets = inst.n_assets
    move_type = rng.integers(3)  # 0=add, 1=remove, 2=transfer
    y = x.copy()
    if move_type == 0:
        cand = np.where(y < inst.max_shares)[0]
        if cand.size:
            y[cand[rng.integers(cand.size)]] += 1
    elif move_type == 1:
        cand = np.where(y > 0)[0]
        if cand.size:
            y[cand[rng.integers(cand.size)]] -= 1
    else:
        src = np.where(y > 0)[0]
        dst = np.where(y < inst.max_shares)[0]
        if src.size and dst.size:
            i = src[rng.integers(src.size)]
            j = dst[rng.integers(dst.size)]
            if i != j:
                y[i] -= 1
                y[j] += 1
    return y


def _single_sa(inst: Instance, lam: float, x0: np.ndarray,
               cfg: SAConfig, rng: np.random.Generator) -> tuple[np.ndarray, float, int]:
    x = x0.copy()
    f = penalised_objective(x, inst, lam)
    n_evals = 1
    best_x, best_f = x.copy(), f
    t_start, t_end, N = cfg.t_start, cfg.t_end, cfg.n_iters
    for k in range(N):
        alpha = k / max(N - 1, 1)
        T = t_start * (t_end / t_start) ** alpha
        y = _random_move(x, inst, rng)
        fy = penalised_objective(y, inst, lam)
        n_evals += 1
        df = fy - f
        if df < 0 or rng.random() < np.exp(-df / max(T, 1e-12)):
            x, f = y, fy
            if f < best_f:
                best_x, best_f = x.copy(), f
    return best_x, float(best_f), n_evals


def run_sa(inst: Instance, lam: float, config: Optional[SAConfig] = None) -> SAResult:
    cfg = config or SAConfig()
    rng = np.random.default_rng(cfg.seed ^ (hash(inst.id) & 0xFFFFFFFF))
    t0 = time.time()
    best_x = None
    best_f = np.inf
    total_evals = 0
    for r in range(cfg.n_restarts):
        if cfg.warm_start and r == 0:
            x0 = _continuous_seed(inst, lam)
        else:
            x0 = _random_budget_start(inst, rng)
        x, f, ne = _single_sa(inst, lam, x0, cfg, rng)
        total_evals += ne
        if f < best_f:
            best_f, best_x = f, x
    return SAResult(x=best_x, f_lambda=best_f,
                    runtime_s=time.time() - t0, config=cfg,
                    n_evals=int(total_evals))
