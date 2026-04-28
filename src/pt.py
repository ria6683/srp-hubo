"""Parallel tempering over integer share-count vectors.

Answers Reviewer 1's R1-M4 (strengthen the classical ladder).  Parallel
tempering (PT, Swendsen-Wang 1986; Geyer 1991) runs ``n_replicas``
independent Metropolis chains at geometrically spaced temperatures and
periodically proposes swaps between adjacent replicas, accepting with the
Metropolis-Hastings probability

    P(swap i, i+1) = min{1, exp((f_i - f_{i+1})(1/T_i - 1/T_{i+1}))}.

This lets the lowest-temperature (target) chain escape local minima via
the well-mixed high-temperature chains.  It is the canonical "serious"
classical baseline for rugged discrete landscapes; adding it closes the
gap with the ``tabu`` / ``SA`` / ``bSB`` ladder already in the paper.

The move set is the same three-move neighbourhood used by BALS and SA:
``add``, ``remove``, ``transfer``.  Bookkeeping is identical in spirit to
``src/sa.py`` so downstream ``normalised_gap`` / utilisation / feasibility
columns behave consistently.

References
----------
- Swendsen R.H., Wang J.-S., *Phys. Rev. Lett.* **57**, 2607 (1986)
- Geyer C.J., "Markov chain Monte Carlo maximum likelihood" (1991)
- Earl & Deem, *Phys. Chem. Chem. Phys.* **7**, 3910 (2005) (review)
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .bals import _continuous_seed, _random_budget_start
from .instances import Instance
from .objective import penalised_objective
from .sa import _random_move


@dataclass
class PTConfig:
    n_replicas: int = 6
    n_sweeps: int = 2000
    swap_every: int = 20
    t_min: float = 1e-3
    t_max: float = 1.0
    warm_start: bool = True
    seed: int = 20260418


@dataclass
class PTResult:
    x: np.ndarray
    f_lambda: float
    runtime_s: float
    config: PTConfig
    n_evals: int = 0
    swap_acceptance: float = 0.0


def _temperature_ladder(cfg: PTConfig) -> np.ndarray:
    """Geometric temperature ladder T_min..T_max with ``n_replicas`` rungs."""
    return np.geomspace(cfg.t_min, cfg.t_max, num=cfg.n_replicas)


def run_parallel_tempering(
    inst: Instance, lam: float,
    config: Optional[PTConfig] = None,
) -> PTResult:
    cfg = config or PTConfig()
    rng = np.random.default_rng(cfg.seed ^ (hash(inst.id) & 0xFFFFFFFF))
    t0 = time.time()

    ladder = _temperature_ladder(cfg)
    R = cfg.n_replicas

    # Initialise R replicas; replica 0 gets the continuous warm start if
    # requested, the rest are random budget-feasible starts.
    xs: list[np.ndarray] = []
    fs: list[float] = []
    for r in range(R):
        if cfg.warm_start and r == 0:
            xs.append(_continuous_seed(inst, lam).astype(np.int64, copy=True))
        else:
            xs.append(_random_budget_start(inst, rng))
        fs.append(float(penalised_objective(xs[-1], inst, lam)))

    best_x = xs[0].copy()
    best_f = fs[0]
    n_evals = R
    n_swaps_tried = 0
    n_swaps_accepted = 0

    for sweep in range(cfg.n_sweeps):
        # Metropolis sweep within each replica
        for r in range(R):
            y = _random_move(xs[r], inst, rng)
            fy = float(penalised_objective(y, inst, lam))
            n_evals += 1
            df = fy - fs[r]
            if df <= 0 or rng.random() < np.exp(-df / max(ladder[r], 1e-12)):
                xs[r] = y
                fs[r] = fy
                if r == 0 and fy < best_f:
                    best_f = fy
                    best_x = y.copy()

        # Periodic replica swaps between alternating neighbouring pairs
        if (sweep + 1) % cfg.swap_every == 0:
            offset = (sweep // cfg.swap_every) % 2  # even/odd pairing
            for r in range(offset, R - 1, 2):
                delta = (fs[r] - fs[r + 1]) * (
                    1.0 / max(ladder[r], 1e-12)
                    - 1.0 / max(ladder[r + 1], 1e-12)
                )
                n_swaps_tried += 1
                if delta >= 0 or rng.random() < np.exp(delta):
                    xs[r], xs[r + 1] = xs[r + 1], xs[r]
                    fs[r], fs[r + 1] = fs[r + 1], fs[r]
                    n_swaps_accepted += 1
                    if r == 0 and fs[0] < best_f:
                        best_f = fs[0]
                        best_x = xs[0].copy()

    swap_acc = (n_swaps_accepted / n_swaps_tried) if n_swaps_tried else 0.0
    return PTResult(
        x=best_x, f_lambda=float(best_f),
        runtime_s=time.time() - t0, config=cfg,
        n_evals=int(n_evals),
        swap_acceptance=float(swap_acc),
    )
