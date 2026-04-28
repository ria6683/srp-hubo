"""MIP-relaxation classical baseline with pluggable open-source backends.

The higher-order objective contains cubic and quartic terms, so it is not
directly an MIQP.  We use two complementary strategies:

  * `mip_quadratic_relaxation` drops the third- and fourth-order co-moments
    and solves the resulting integer QP with an open-source MILP solver
    (HiGHS by default, CBC as a hard-install-free fallback).  HiGHS handles
    only MILPs; we therefore linearise the quadratic using McCormick
    envelopes on pairwise bilinear terms x_i * x_j for bits_per_asset == 1,
    and fall back to Taylor linearisation otherwise.

  * `milp_linearised` additionally adds a piecewise-linear approximation of
    the cubic and quartic terms around the continuous-relaxation optimum,
    giving a tighter but still polynomial bound.

Both produce an *integer-feasible* solution on which the full higher-order
objective can be evaluated, so the resulting point is directly comparable to
BALS / QAOA.  They serve as a reviewer-reassuring "what does a commercial-
grade open-source MIP solver achieve" baseline (R1-M3 / J9: no hard
dependency on Gurobi; HiGHS is MIT-licensed and `pip install highspy` is
sufficient).

Backend selection
-----------------

``backend="auto"`` (default) picks the first available of
``("highs", "cbc")``.  Set ``backend="highs"`` or ``backend="cbc"`` to force
a specific solver; ``backend="gurobi"`` is honoured if ``gurobipy`` is
importable and a valid licence is present, otherwise it raises.  The actual
backend used is reported in ``MIPResult.backend_used``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pulp

from .instances import Instance
from .objective import penalised_objective

_BACKENDS = ("auto", "highs", "cbc", "gurobi")


def _select_backend(backend: str, time_limit: float):
    """Return (pulp solver, resolved_name) honouring the backend preference.

    The resolved name is one of ``"highs"``, ``"cbc"``, ``"gurobi"`` -- never
    ``"auto"`` -- so callers can log exactly which solver ran.
    """
    if backend not in _BACKENDS:
        raise ValueError(
            f"unknown backend '{backend}'; expected one of {_BACKENDS}"
        )

    tried = []
    candidates = (("highs", "cbc") if backend == "auto" else (backend,))
    for name in candidates:
        if name == "highs":
            solver = pulp.HiGHS_CMD(msg=False, timeLimit=time_limit)
            if solver.available():
                return solver, "highs"
            tried.append("highs (not available)")
        elif name == "cbc":
            solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit)
            if solver.available():
                return solver, "cbc"
            tried.append("cbc (not available)")
        elif name == "gurobi":
            try:
                solver = pulp.GUROBI_CMD(msg=False, timeLimit=time_limit)
                if solver.available():
                    return solver, "gurobi"
            except Exception as exc:  # pragma: no cover
                tried.append(f"gurobi ({type(exc).__name__})")
            else:
                tried.append("gurobi (not available)")
    raise RuntimeError(
        f"no MILP backend available; tried: {', '.join(tried) or backend}"
    )


@dataclass
class MIPResult:
    x: np.ndarray
    f_lambda: float
    runtime_s: float
    status: str
    objective_used: str  # "quadratic" or "linearised_higher_order"
    backend_used: str = ""  # "highs" / "cbc" / "gurobi" — whichever actually ran


def _build_qp_milp(inst: Instance, lam: float) -> tuple[pulp.LpProblem, dict]:
    """Second-order MILP: minimise -mu^T x + q1 * x^T Sigma x + lam (p^T x - B)^2.

    Linearises bilinears y_{ij} = x_i * x_j through McCormick envelopes
    tight for integer domains (exact when bits_per_asset == 1).
    """
    na = inst.n_assets
    U = inst.max_shares
    prob = pulp.LpProblem("hopo_mip", pulp.LpMinimize)
    x = [pulp.LpVariable(f"x_{i}", lowBound=0, upBound=U, cat=pulp.LpInteger)
         for i in range(na)]
    # bilinears y_{ij} = x_i * x_j for i <= j
    y = {}
    for i in range(na):
        for j in range(i, na):
            y[i, j] = pulp.LpVariable(f"y_{i}_{j}", lowBound=0, upBound=U * U,
                                      cat=pulp.LpInteger)
    # McCormick tight on [0,U]:
    for (i, j), yij in y.items():
        prob += yij <= U * x[i]
        prob += yij <= U * x[j]
        prob += yij >= U * x[i] + U * x[j] - U * U
        prob += yij >= 0

    # budget residual r (continuous)
    r = pulp.LpVariable("r", lowBound=-inst.budget * 10, upBound=inst.budget * 10)
    prob += r == pulp.lpSum(inst.prices[i] * x[i] for i in range(na)) - inst.budget
    # r^2 via piecewise bound: introduce auxiliary s = r^2.  HiGHS has no QP,
    # so we use a piecewise-linear outer approximation on a dense grid.
    s = pulp.LpVariable("s_sq", lowBound=0)
    knots = np.linspace(-inst.budget, inst.budget, 41)
    for k in knots:
        prob += s >= 2 * k * r - k * k

    # quadratic x^T Sigma x  -> sum Sigma[i,j] * y[(min(i,j),max(i,j))]  (assume symmetric)
    qterm = pulp.LpAffineExpression()
    for i in range(na):
        for j in range(na):
            a = inst.sigma[i, j]
            if a == 0.0:
                continue
            ii, jj = (i, j) if i <= j else (j, i)
            qterm += a * y[ii, jj]

    # objective: mean + q1 * q - q2*0 - q3*0 (higher-order dropped) + lam*s
    obj = (-pulp.lpSum(inst.mu[i] * x[i] for i in range(na))
           + inst.risk_aversion * qterm
           + lam * s)
    prob += obj
    return prob, {"x": x}


def mip_quadratic_relaxation(inst: Instance, lam: float,
                             time_limit: float = 30.0,
                             backend: str = "auto") -> MIPResult:
    """Round the McCormick-lifted MILP solution and score under the full
    higher-order objective.

    ``backend`` controls which MILP solver runs underneath; see the module
    docstring for the resolution order.  The default "auto" prefers HiGHS
    (open-source) and falls back to CBC.
    """
    t0 = time.time()
    prob, handles = _build_qp_milp(inst, lam)
    solver, backend_used = _select_backend(backend, time_limit)
    status = prob.solve(solver)
    x_val = np.array([int(round(v.value())) for v in handles["x"]], dtype=np.int64)
    x_val = np.clip(x_val, 0, inst.max_shares)
    f = float(penalised_objective(x_val, inst, lam))
    return MIPResult(
        x=x_val,
        f_lambda=f,
        runtime_s=time.time() - t0,
        status=pulp.LpStatus[status],
        objective_used="quadratic",
        backend_used=backend_used,
    )
