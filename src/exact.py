"""Brute-force exact enumerator.

Enumerates all 2**n_qubits binary assignments and returns the minimiser along
with instance-level diagnostics (objective range, feasible fraction).  Used
both to compute f* for the normalised gap and to produce the scale-robust gap
denominator.

Chunked evaluation keeps the memory footprint bounded (<= 256 MB by default)
so the enumerator is usable up to n_qubits = 20 on a laptop.  Beyond that the
caller should fall back to the `best-known` reference constructed by
metaheuristic multistart.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .instances import Instance

MAX_EXACT_QUBITS = 20


def _build_share_matrix(inst: Instance) -> np.ndarray:
    """Return X of shape (2**n_qubits, n_assets) with integer share counts."""
    b = inst.bits_per_asset
    share_universe = np.arange(1 << b, dtype=np.int64)
    grids = np.meshgrid(*([share_universe] * inst.n_assets), indexing="ij")
    return np.stack([g.reshape(-1) for g in grids], axis=1)


def _chunked_quartic(X: np.ndarray, M4: np.ndarray, q3: float,
                     chunk: int = 8192) -> np.ndarray:
    """sum_{ijkl} M4[i,j,k,l] x_i x_j x_k x_l via BLAS matmul.

    Builds per-sample pairwise product Y = outer(x, x), flattens to (N, na^2),
    and computes (Y @ W) element-wise multiplied by Y summed along axis 1
    where W is the (na^2, na^2) flattening of M4.  Roughly 10-20x faster than
    the naive einsum for n_qubits >= 14.
    """
    N, na = X.shape
    W = M4.reshape(na * na, na * na).astype(np.float64, copy=False)
    Xf = X.astype(np.float64, copy=False)
    out = np.empty(N, dtype=np.float64)
    for start in range(0, N, chunk):
        end = min(N, start + chunk)
        xc = Xf[start:end]
        Y = (xc[:, :, None] * xc[:, None, :]).reshape(end - start, na * na)
        out[start:end] = q3 * np.einsum('nk,nk->n', Y @ W, Y, optimize=True)
    return out


def _chunked_cubic(X: np.ndarray, M3: np.ndarray, q2: float,
                   chunk: int = 32768) -> np.ndarray:
    """sum_{ijk} M3[i,j,k] x_i x_j x_k via matmul.

    For each chunk: A = M3 contracted with x over one index -> (N, na, na).
    Equivalently, reshape M3 to (na, na*na), compute X @ M3_flat -> (N, na^2)
    and dot with Y=outer(x,x) flattened.  O(N * na^3) but BLAS-bound.
    """
    N, na = X.shape
    M3f = M3.reshape(na, na * na).astype(np.float64, copy=False)
    Xf = X.astype(np.float64, copy=False)
    out = np.empty(N, dtype=np.float64)
    for start in range(0, N, chunk):
        end = min(N, start + chunk)
        xc = Xf[start:end]
        A = xc @ M3f  # (nc, na^2)
        Y = (xc[:, :, None] * xc[:, None, :]).reshape(end - start, na * na)
        out[start:end] = -q2 * np.einsum('nk,nk->n', A, Y, optimize=True)
    return out


def enumerate_objective(inst: Instance, lam: float,
                        return_stats: bool = False,
                        chunk: int = 4096):
    """Return (f_star, x_star) or (f_star, x_star, stats) if return_stats."""
    n = inst.n_qubits
    if n > MAX_EXACT_QUBITS:
        raise ValueError(f"enumerate_objective: n_qubits={n} > {MAX_EXACT_QUBITS}")

    X = _build_share_matrix(inst)
    mean_term = -(X @ inst.mu)
    var_term = inst.risk_aversion * np.einsum(
        'ni,ij,nj->n', X, inst.sigma, X, optimize=True,
    )
    skew_term = _chunked_cubic(X, inst.coskew, inst.skew_pref, chunk=chunk * 4)
    kurt_term = _chunked_quartic(X, inst.cokurt, inst.kurt_aversion, chunk=chunk)
    raw = mean_term + var_term + skew_term + kurt_term
    res = (X @ inst.prices) - inst.budget
    f = raw + lam * res * res

    i_min = int(np.argmin(f))
    f_star = float(f[i_min])
    x_star = X[i_min].copy()

    if not return_stats:
        return f_star, x_star

    util = (X @ inst.prices) / inst.budget
    feas = (util >= 0.95) & (util <= 1.05)
    stats = {
        "f_min": float(f.min()),
        "f_max": float(f.max()),
        "range": float(f.max() - f.min()),
        "raw_min": float(raw.min()),
        "raw_max": float(raw.max()),
        "n_feasible": int(feas.sum()),
        "feasible_fraction": float(feas.mean()),
        "f_min_feasible": float(f[feas].min()) if feas.any() else float("inf"),
        "best_x": x_star,
    }
    return f_star, x_star, stats


def enumerate_raw(inst: Instance,
                  chunk: int = 4096) -> tuple[float, np.ndarray]:
    """Return (f0_star, x_star) for the raw (un-penalised) objective.

    Useful as a sanity check: at lam=0 the optimum may violate the budget,
    but it anchors the scale of the raw objective.
    """
    return enumerate_objective(inst, lam=0.0, chunk=chunk)
