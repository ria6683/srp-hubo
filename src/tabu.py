"""Short-term-memory tabu search over integer share vectors.

Uses the BALS move set and a fixed-length tabu list of recently visited
`(asset_index, move_type)` tuples.  Aspiration criterion: a tabu move is
accepted if it improves the global best.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import itertools
import numpy as np

from .instances import Instance
from .objective import penalised_objective
from .bals import _random_budget_start, _continuous_seed


@dataclass
class TabuConfig:
    n_restarts: int = 4
    n_iters: int = 400
    tabu_tenure: int = 10
    seed: int = 20260418
    warm_start: bool = True


@dataclass
class TabuResult:
    x: np.ndarray
    f_lambda: float
    runtime_s: float
    config: TabuConfig


def _enum_moves(x: np.ndarray, inst: Instance):
    """Yield (y, move_key) for every admissible move."""
    na = inst.n_assets
    max_s = inst.max_shares
    for i in range(na):
        if x[i] < max_s:
            y = x.copy(); y[i] += 1
            yield y, (i, 'add')
        if x[i] > 0:
            y = x.copy(); y[i] -= 1
            yield y, (i, 'rem')
    for i, j in itertools.permutations(range(na), 2):
        if x[i] > 0 and x[j] < max_s:
            y = x.copy(); y[i] -= 1; y[j] += 1
            yield y, ((i, j), 'xfer')


def _single_tabu(inst: Instance, lam: float, x0: np.ndarray,
                 cfg: TabuConfig) -> tuple[np.ndarray, float]:
    x = x0.copy()
    f = penalised_objective(x, inst, lam)
    best_x, best_f = x.copy(), f
    tabu = deque(maxlen=cfg.tabu_tenure)
    for _ in range(cfg.n_iters):
        best_cand_f, best_cand_y, best_cand_key = np.inf, None, None
        for y, key in _enum_moves(x, inst):
            fy = penalised_objective(y, inst, lam)
            allowed = (key not in tabu) or (fy < best_f - 1e-9)
            if allowed and fy < best_cand_f:
                best_cand_f, best_cand_y, best_cand_key = fy, y, key
        if best_cand_y is None:
            break
        x, f = best_cand_y, best_cand_f
        tabu.append(best_cand_key)
        if f < best_f:
            best_f, best_x = f, x.copy()
    return best_x, float(best_f)


def run_tabu(inst: Instance, lam: float,
             config: Optional[TabuConfig] = None) -> TabuResult:
    cfg = config or TabuConfig()
    rng = np.random.default_rng(cfg.seed ^ (hash(inst.id) & 0xFFFFFFFF))
    t0 = time.time()
    best_x, best_f = None, np.inf
    for r in range(cfg.n_restarts):
        x0 = _continuous_seed(inst, lam) if (cfg.warm_start and r == 0) \
             else _random_budget_start(inst, rng)
        x, f = _single_tabu(inst, lam, x0, cfg)
        if f < best_f:
            best_f, best_x = f, x
    return TabuResult(x=best_x, f_lambda=best_f,
                      runtime_s=time.time() - t0, config=cfg)
