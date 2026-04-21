"""Higher-order penalised portfolio objective.

The benchmark objective is

    f_lambda(z) = -mu^T x(z) + q1 * x' Sigma x
                  - q2 * sum_{ijk} M3_{ijk} x_i x_j x_k
                  + q3 * sum_{ijkl} M4_{ijkl} x_i x_j x_k x_l
                  + lambda * (p^T x(z) - B)^2

where x(z) decodes the binary vector z (length n_qubits) into integer share
counts using a fixed bit-width per asset.  This module separates the *raw*
financial objective f0 from the *penalised* objective f_lambda so that the
diagnostics module can report feasibility and raw objective value
independently.

A scale-robust normalised gap

    g(z) = (f_lambda(z) - f*) / (max(|f*|, scale) + eps)

is also defined here, with `scale` being the per-instance objective range
observed during enumeration.  This addresses reviewer point about the 135x /
148x gap magnitudes (which were arithmetically dominated by tiny |f*|).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .instances import Instance


def decode_shares(z: np.ndarray, inst: Instance) -> np.ndarray:
    """Decode binary vector z (n_qubits,) into integer share counts (n_assets,)."""
    z = np.asarray(z, dtype=np.int64).reshape(inst.n_assets, inst.bits_per_asset)
    weights = (1 << np.arange(inst.bits_per_asset, dtype=np.int64))
    return z @ weights


def share_to_bits(x: np.ndarray, inst: Instance) -> np.ndarray:
    """Encode integer share counts back into a (n_qubits,) binary vector."""
    x = np.asarray(x, dtype=np.int64)
    bits = np.zeros((inst.n_assets, inst.bits_per_asset), dtype=np.int64)
    for b in range(inst.bits_per_asset):
        bits[:, b] = (x >> b) & 1
    return bits.reshape(-1)


def raw_objective(x: np.ndarray, inst: Instance) -> float:
    """Higher-order portfolio objective without the budget penalty."""
    x = np.asarray(x, dtype=np.float64)
    mean_term = -float(inst.mu @ x)
    var_term = inst.risk_aversion * float(x @ inst.sigma @ x)
    skew_term = -inst.skew_pref * float(np.einsum('ijk,i,j,k->', inst.coskew, x, x, x))
    kurt_term = inst.kurt_aversion * float(np.einsum('ijkl,i,j,k,l->', inst.cokurt,
                                                     x, x, x, x))
    return mean_term + var_term + skew_term + kurt_term


def budget_residual(x: np.ndarray, inst: Instance) -> float:
    return float(inst.prices @ x) - inst.budget


def penalty_term(x: np.ndarray, inst: Instance, lam: float) -> float:
    r = budget_residual(x, inst)
    return lam * r * r


def penalised_objective(x: np.ndarray, inst: Instance, lam: float) -> float:
    return raw_objective(x, inst) + penalty_term(x, inst, lam)


def evaluate_bits(z: np.ndarray, inst: Instance, lam: float) -> dict:
    """Evaluate everything we want to log for a candidate bit-vector."""
    x = decode_shares(z, inst)
    raw = raw_objective(x, inst)
    pen = penalty_term(x, inst, lam)
    res = budget_residual(x, inst)
    util = float(inst.prices @ x) / inst.budget
    return {
        "x": x,
        "raw": raw,
        "penalty": pen,
        "f_lambda": raw + pen,
        "budget_residual": res,
        "utilisation": util,
        "feasible_95_105": 0.95 <= util <= 1.05,
    }


def normalised_gap(f_method: float, f_star: float, scale: float, eps: float = 1e-9) -> float:
    """Scale-robust normalised gap.

    Falls back to the per-instance objective range `scale` when |f*| is small.
    Empirically this prevents the spurious 100x+ gaps the reviewer flagged.
    """
    denom = max(abs(f_star), scale, eps)
    return (f_method - f_star) / denom


# ---------------------------------------------------------------------------
# Lambda selection
# ---------------------------------------------------------------------------

# Standard ladder; identical for every method to ensure apples-to-apples.
LAMBDA_LADDER = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]


def choose_lambda(inst: Instance,
                  ladder: Iterable[float] = LAMBDA_LADDER,
                  tolerance: float = 0.05) -> float:
    """Per-instance lambda selection by exact enumeration.

    Returns the smallest lambda such that the unconstrained minimiser of
    f_lambda lies within the [1-tol, 1+tol] budget band.  Fully deterministic
    and identical across all methods (BALS, continuous, every QAOA variant).
    Documented in the appendix.
    """
    from .exact import enumerate_objective  # local import avoids cycle
    for lam in ladder:
        f_star, x_star, _stats = enumerate_objective(inst, lam, return_stats=True)
        util = float(inst.prices @ x_star) / inst.budget
        if (1.0 - tolerance) <= util <= (1.0 + tolerance):
            return lam
    return float(ladder[-1])
