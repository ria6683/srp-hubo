"""Solver-aware penalty tuning.

Reviewer 2 observed that the shared-lambda protocol (one lambda per
instance, chosen once by exact enumeration of f_lambda and reused for
every solver) confounds QAOA's low feasibility rate with the optimisation
quality claim we want to measure.  QAOA returns a *distribution* over
bit-strings and its modal sample can easily land outside the feasibility
band even when the ground state of f_lambda sits comfortably inside.

This module provides a *solver-aware* lambda: for a given (instance, solver)
pair, sweep the ladder and pick the smallest lambda whose solver-returned
bit-string lies in [1 - tol, 1 + tol] * B.  The paper reports both:

  * shared-lambda  : the protocol from the original submission (one lambda
                     per instance, picked by enumeration of f_lambda, used
                     for every solver).  Preserved for comparability.
  * solver-aware   : one lambda per (instance, solver) pair.  This is the
                     stronger comparison the review asks for.

Both results are reported side-by-side; the NIER claim now splits into
"under the shared protocol" vs "under the solver-aware protocol" so the
reader can see exactly which part of the gap is protocol-driven.

The function `tune_solver_aware` is generic over solvers: it takes a
callable that runs a single solver at a given lambda and returns a
dataclass with `.x` (the final integer solution) and `.f_lambda`.  BALS,
SA, tabu, GA, MILP, vanilla QAOA, and every warm-start variant share this
return shape.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional

import numpy as np

from .instances import Instance
from .objective import LAMBDA_LADDER, budget_residual, raw_objective


@dataclass
class PenaltySweep:
    """Result of sweeping a single solver over the lambda ladder."""
    lambdas: list[float]
    utilisations: list[float]
    feasibilities: list[bool]
    raw_objectives: list[float]
    f_lambdas: list[float]
    chosen_lambda: float
    chosen_feasible: bool


def tune_solver_aware(
    run_solver: Callable[[Instance, float], "object"],
    inst: Instance,
    ladder: Iterable[float] = LAMBDA_LADDER,
    tolerance: float = 0.05,
) -> PenaltySweep:
    """Sweep `run_solver(inst, lam)` over the ladder, pick smallest feasible lam.

    The chosen lambda is the smallest ladder value for which the solver's
    returned solution x satisfies (1-tol) <= (p.x)/B <= (1+tol).  If no
    ladder value satisfies that, the largest is chosen (fallback) and
    `chosen_feasible` is set to False.
    """
    lambdas, utils, feas, raw, flams = [], [], [], [], []
    chosen: Optional[float] = None
    for lam in ladder:
        res = run_solver(inst, lam)
        x = np.asarray(res.x, dtype=np.int64)
        util = float(inst.prices @ x) / inst.budget
        is_feasible = (1.0 - tolerance) <= util <= (1.0 + tolerance)
        lambdas.append(float(lam))
        utils.append(float(util))
        feas.append(bool(is_feasible))
        raw.append(float(raw_objective(x, inst)))
        flams.append(float(res.f_lambda))
        if is_feasible and chosen is None:
            chosen = float(lam)
    if chosen is None:
        chosen = float(lambdas[-1])
    return PenaltySweep(
        lambdas=lambdas, utilisations=utils, feasibilities=feas,
        raw_objectives=raw, f_lambdas=flams,
        chosen_lambda=chosen,
        chosen_feasible=any(feas),
    )


def shared_vs_solver_aware(
    run_solver: Callable[[Instance, float], "object"],
    inst: Instance,
    shared_lambda: float,
    ladder: Iterable[float] = LAMBDA_LADDER,
    tolerance: float = 0.05,
) -> dict:
    """Run the solver under both protocols and return a comparable row.

    Returns a dict with keys:
      shared_lambda, shared_x, shared_f_raw, shared_feasible,
      solver_aware_lambda, solver_aware_x, solver_aware_f_raw,
      solver_aware_feasible, delta_raw (solver_aware - shared on raw f0).
    """
    # Shared-lambda protocol
    sh = run_solver(inst, shared_lambda)
    sh_x = np.asarray(sh.x, dtype=np.int64)
    sh_util = float(inst.prices @ sh_x) / inst.budget
    sh_feasible = (1.0 - tolerance) <= sh_util <= (1.0 + tolerance)
    sh_raw = float(raw_objective(sh_x, inst))

    # Solver-aware protocol
    sweep = tune_solver_aware(run_solver, inst, ladder, tolerance)
    sa = run_solver(inst, sweep.chosen_lambda)
    sa_x = np.asarray(sa.x, dtype=np.int64)
    sa_util = float(inst.prices @ sa_x) / inst.budget
    sa_feasible = (1.0 - tolerance) <= sa_util <= (1.0 + tolerance)
    sa_raw = float(raw_objective(sa_x, inst))

    return {
        "shared_lambda": shared_lambda,
        "shared_feasible": sh_feasible,
        "shared_utilisation": sh_util,
        "shared_f_raw": sh_raw,
        "shared_f_lambda": float(sh.f_lambda),
        "solver_aware_lambda": sweep.chosen_lambda,
        "solver_aware_feasible": sa_feasible,
        "solver_aware_utilisation": sa_util,
        "solver_aware_f_raw": sa_raw,
        "solver_aware_f_lambda": float(sa.f_lambda),
        "delta_raw": sa_raw - sh_raw,
        "lambda_sweep": sweep,
    }
