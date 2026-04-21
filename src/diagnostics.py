"""Diagnostics for the 135x / 148x QAOA gap complaint (reviewer point #6).

Three diagnostic queries per instance:

  (a) `lambda_sensitivity` -- sweep lambda across the ladder and report f*(lam)
       and the ground-state utilisation.  Lets the reviewer see that our
       per-instance lambda selection is not pathological.
  (b) `optimum_state_probability` -- for a QAOA result, the probability mass
       on the exact minimiser.  Flagged in the original submission but not
       reported; now first-class.
  (c) `gap_decomposition` -- split the gap between methods into a feasibility
       component (budget utilisation outside the 95-105% band) and an
       optimisation component (objective value gap conditioned on feasibility).

All three are one-liners so the analysis script can call them inline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .instances import Instance
from .exact import enumerate_objective
from .objective import (
    LAMBDA_LADDER, budget_residual, penalised_objective, raw_objective,
)


@dataclass
class LambdaPoint:
    lam: float
    f_star: float
    utilisation: float
    feasible: bool


def lambda_sensitivity(inst: Instance,
                       ladder: Iterable[float] = LAMBDA_LADDER) -> list[LambdaPoint]:
    out = []
    for lam in ladder:
        f_star, x_star = enumerate_objective(inst, lam)
        util = float(inst.prices @ x_star) / inst.budget
        out.append(LambdaPoint(
            lam=float(lam), f_star=float(f_star),
            utilisation=float(util),
            feasible=bool(0.95 <= util <= 1.05),
        ))
    return out


def optimum_state_probability(qaoa_state_probs: np.ndarray,
                              cost_diag: np.ndarray) -> float:
    i_star = int(np.argmin(cost_diag))
    return float(qaoa_state_probs[i_star])


@dataclass
class GapComponents:
    feasibility_component: float
    optimisation_component: float
    total_gap: float


def gap_decomposition(x: np.ndarray, inst: Instance, lam: float,
                      f_star_penalised: float, scale: float) -> GapComponents:
    """Split (f - f*)/scale into feasibility-driven and optimisation-driven parts.

    Feasibility component: the penalty contribution of the candidate.
    Optimisation component: the raw-objective gap (bounded below by 0 for a
    feasible candidate that sits at a local minimum of the raw objective).
    """
    raw = raw_objective(x, inst)
    pen = penalised_objective(x, inst, lam) - raw
    # f_star may be <0; use scale-robust denominator.
    denom = max(abs(f_star_penalised), scale, 1e-9)
    f = raw + pen
    total = (f - f_star_penalised) / denom
    # Decompose: the penalty portion is the feasibility component;
    # the remainder is the optimisation component.
    feas = pen / denom
    opt = total - feas
    return GapComponents(
        feasibility_component=float(feas),
        optimisation_component=float(opt),
        total_gap=float(total),
    )
