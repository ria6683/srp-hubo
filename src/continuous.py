"""Continuous-relaxation + discretisation baseline.

The continuous relaxation minimises the higher-order objective with x in
[0, max_shares]^n_assets, then rounds to integers and projects onto the
feasible budget band.  This is the weakest "practical" classical baseline and
is retained for continuity with the original paper.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .instances import Instance


def _objective_and_grad(x: np.ndarray, inst: Instance, lam: float):
    mu = inst.mu
    Sigma = inst.sigma
    M3 = inst.coskew
    M4 = inst.cokurt
    p = inst.prices
    B = inst.budget
    q1 = inst.risk_aversion
    q2 = inst.skew_pref
    q3 = inst.kurt_aversion

    # value
    mean_term = -float(mu @ x)
    var_term = q1 * float(x @ Sigma @ x)
    skew_term = -q2 * float(np.einsum('ijk,i,j,k->', M3, x, x, x))
    kurt_term = q3 * float(np.einsum('ijkl,i,j,k,l->', M4, x, x, x, x))
    res = float(p @ x) - B
    pen = lam * res * res
    f = mean_term + var_term + skew_term + kurt_term + pen

    # gradient
    g_mean = -mu
    g_var = 2.0 * q1 * (Sigma @ x)
    g_skew = -3.0 * q2 * np.einsum('ijk,j,k->i', M3, x, x)
    g_kurt = 4.0 * q3 * np.einsum('ijkl,j,k,l->i', M4, x, x, x)
    g_pen = 2.0 * lam * res * p
    g = g_mean + g_var + g_skew + g_kurt + g_pen
    return f, g


def continuous_relaxation(inst: Instance, lam: float,
                          x0: np.ndarray | None = None) -> np.ndarray:
    bounds = [(0.0, inst.max_shares)] * inst.n_assets
    if x0 is None:
        x0 = 0.5 * inst.max_shares * np.ones(inst.n_assets)

    def fg(x):
        return _objective_and_grad(x, inst, lam)

    res = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 200, "ftol": 1e-9})
    return np.clip(res.x, 0.0, inst.max_shares)


def continuous_then_round(inst: Instance, lam: float) -> tuple[np.ndarray, float]:
    from .objective import penalised_objective
    from .bals import _budget_repair
    x_cont = continuous_relaxation(inst, lam)
    x_int = np.rint(x_cont).astype(np.int64)
    x_int = _budget_repair(x_int, inst)
    return x_int, float(penalised_objective(x_int, inst, lam))
