"""Landscape diagnostics for QAOA: quantum Fisher information + parameter concentration.

Two diagnostics:

  1. Quantum Fisher Information (QFI) of the QAOA ansatz at depth p=1.
     For a pure state |psi(theta)>, QFI is 4 * Re(<d_i psi | d_j psi>
     - <d_i psi | psi><psi | d_j psi>).  Flat rank <=> vanishing-gradient
     (barren) regions of the loss landscape.  We compute the QFI spectrum
     numerically by finite differences around the optimiser's best point.

  2. Parameter concentration.  Aggregates the argmin parameters across
     n_restarts * n_instances runs and measures their dispersion.  Tight
     clustering => a universal optimum; wide dispersion => per-instance
     tuning required.

Both diagnostics use the statevector QAOA primitives already in `src.qaoa`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .instances import Instance
from .objective import choose_lambda
from .qaoa import (
    QAOAConfig, _apply_cost, _apply_x_mixer, _plus_state,
    _sample_best, cost_diagonal,
)


# ---------------------------------------------------------------------------
# QFI at depth p=1
# ---------------------------------------------------------------------------

def _qaoa_state_p1(gamma: float, beta: float,
                    init_state: np.ndarray,
                    cost_diag: np.ndarray, n: int) -> np.ndarray:
    """Return |psi(gamma, beta)> at p=1 for the X-mixer."""
    state = init_state.astype(np.complex128, copy=True)
    state = _apply_cost(state, gamma, cost_diag)
    state = _apply_x_mixer(state, beta, n)
    return state


def _numerical_derivative(f, x: np.ndarray, i: int, h: float = 1e-3) -> np.ndarray:
    """Central difference for vector-valued f at x along axis i."""
    x_plus = x.copy(); x_plus[i] += h
    x_minus = x.copy(); x_minus[i] -= h
    return (f(x_plus) - f(x_minus)) / (2 * h)


def quantum_fisher_information(
    inst: Instance, lam: float,
    params: Optional[np.ndarray] = None,
    init_state: Optional[np.ndarray] = None,
    h: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (QFI_matrix, eigenvalues_ascending) at the given (gamma, beta).

    If params is None we use (pi/8, pi/4) as a canonical mid-landscape probe
    (chosen because the X-mixer has period pi/2 and the cost has period 2*pi).
    """
    n = inst.n_qubits
    cd = cost_diagonal(inst, lam)
    if init_state is None:
        init_state = _plus_state(n)
    if params is None:
        params = np.array([np.pi / 8.0, np.pi / 4.0])

    def psi(p):
        return _qaoa_state_p1(p[0], p[1], init_state, cd, n)

    psi0 = psi(params)
    # Derivatives via central differences
    d_psi = np.stack([
        _numerical_derivative(psi, params, 0, h),
        _numerical_derivative(psi, params, 1, h),
    ])

    QFI = np.zeros((2, 2), dtype=np.float64)
    for i in range(2):
        for j in range(2):
            t1 = np.vdot(d_psi[i], d_psi[j])
            t2 = np.vdot(d_psi[i], psi0) * np.vdot(psi0, d_psi[j])
            QFI[i, j] = 4.0 * (t1 - t2).real

    # Symmetrise in case of FD noise
    QFI = 0.5 * (QFI + QFI.T)
    eigvals = np.sort(np.linalg.eigvalsh(QFI))
    return QFI, eigvals


# ---------------------------------------------------------------------------
# Parameter concentration
# ---------------------------------------------------------------------------

@dataclass
class ParamConcentration:
    gamma_mean: float
    gamma_std: float
    gamma_range: tuple[float, float]
    beta_mean: float
    beta_std: float
    beta_range: tuple[float, float]
    gamma_values: list[float]
    beta_values: list[float]


def _normalise_params(params: np.ndarray) -> tuple[float, float]:
    """Wrap (gamma, beta) to canonical fundamental-domain representatives.

    gamma has period 2*pi (for the cost on integer-valued cost diag it's
    actually the GCD of cost levels, but we use the loosest 2*pi).
    beta has period pi (since the X-mixer at beta+pi equals the mixer at beta
    composed with Z^n, which is a global phase).
    """
    g = float(params[0]) % (2 * np.pi)
    b = float(params[1]) % (np.pi)
    # Fold to [-pi, pi] / [-pi/2, pi/2] around 0 for visual clarity.
    if g > np.pi:
        g -= 2 * np.pi
    if b > np.pi / 2:
        b -= np.pi
    return g, b


def parameter_concentration(
    inst: Instance, lam: float,
    variant: str = "vanilla",
    n_restarts: int = 16,
    seed: int = 20260418,
) -> ParamConcentration:
    """Run n_restarts QAOA optimisations from random starts and return the
    distribution of optimiser-argmin (gamma, beta).

    Only variants with a single gamma/beta (p=1, X-mixer) are supported.
    """
    from scipy.optimize import minimize
    from .qaoa import _qaoa_expectation, _warm_start_state, _warm_start_from_bits
    from .bals import run_bals
    from .objective import share_to_bits

    n = inst.n_qubits
    cd = cost_diagonal(inst, lam)
    if variant == "vanilla":
        init = _plus_state(n)
    elif variant == "warmstart":
        init = _warm_start_state(inst, lam)
    elif variant == "bals_warm":
        bals = run_bals(inst, lam)
        init = _warm_start_from_bits(share_to_bits(bals.x, inst))
    else:
        raise ValueError(variant)

    rng = np.random.default_rng(seed ^ hash(inst.id) & 0xFFFFFFFF)
    gammas, betas = [], []
    for _ in range(n_restarts):
        x0 = rng.uniform(0, 2 * np.pi, size=2)
        res = minimize(
            _qaoa_expectation, x0,
            args=(cd, n, init, "x"),
            method="COBYLA",
            options={"maxiter": 200, "rhobeg": 0.5},
        )
        g, b = _normalise_params(res.x)
        gammas.append(g)
        betas.append(b)

    return ParamConcentration(
        gamma_mean=float(np.mean(gammas)),
        gamma_std=float(np.std(gammas)),
        gamma_range=(float(min(gammas)), float(max(gammas))),
        beta_mean=float(np.mean(betas)),
        beta_std=float(np.std(betas)),
        beta_range=(float(min(betas)), float(max(betas))),
        gamma_values=gammas,
        beta_values=betas,
    )
