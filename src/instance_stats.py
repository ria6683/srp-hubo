"""Per-instance difficulty features.

Computes the structural features we regress QAOA-after-BALS improvement against
in §VI.B.  Each feature is deterministic and depends only on the instance (and,
for the warm-start features, on the BALS result).

Features:

    abs_fstar              |f*|
    obj_range              R = f_max - f_min over the full 2**n_qubits Hilbert space
    spectral_gap_raw       f_(2) - f_(1), where f_(k) is the kth smallest value
    spectral_gap_norm      (f_(2) - f_(1)) / R
    degeneracy             number of bitstrings z with f_lambda(z) == f_min (tol 1e-9)
    top10_density          fraction of the top-10 states (by penalised f) that are
                           feasible in [0.95, 1.05]
    kurt_density           |{(i,j,k,l) : |M4_{ijkl}| > 1e-12}| / n_assets^4
    skew_density           |{(i,j,k) : |M3_{ijk}| > 1e-12}| / n_assets^3
    mu_l2                  ||mu||_2
    sigma_frob             ||Sigma||_F
    coskew_frob            ||M3||_F
    cokurt_frob            ||M4||_F
    kurt_to_var_ratio      ||M4||_F / (||Sigma||_F + eps)
    skew_to_var_ratio      ||M3||_F / (||Sigma||_F + eps)
    budget_utilisation_star  prices . x_star / budget
    warm_overlap           (optional) bitwise overlap between BALS bitstring and x_star
    hamming_to_ground      (optional) Hamming distance between BALS bitstring and x_star

This module is intentionally small: all heavy lifting reuses
`exact.enumerate_objective`.  For 6-12 qubits the per-instance cost is
dominated by the 4D einsum inside that call (seconds at n=12, milliseconds at
n=6).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .exact import _build_share_matrix, _chunked_cubic, _chunked_quartic
from .instances import Instance
from .objective import choose_lambda, share_to_bits


# ---------------------------------------------------------------------------
# Internal: full-spectrum enumeration (all 2**n_qubits f-values)
# ---------------------------------------------------------------------------

def _full_spectrum(inst: Instance, lam: float,
                   chunk: int = 4096) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X, f_all, util_all) over every bitstring in 2**n_qubits.

    The X matrix is (2**n_qubits, n_assets) of integer share counts, f_all is
    the penalised objective on every point, and util_all = prices . x / budget.
    """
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
    util = (X @ inst.prices) / inst.budget
    return X, f, util


# ---------------------------------------------------------------------------
# Public: per-instance feature extraction
# ---------------------------------------------------------------------------

@dataclass
class InstanceStats:
    instance_id: str
    n_qubits: int
    n_assets: int
    bits_per_asset: int
    lam: float
    abs_fstar: float
    obj_range: float
    spectral_gap_raw: float
    spectral_gap_norm: float
    degeneracy: int
    top10_feasible_frac: float
    kurt_density: float
    skew_density: float
    mu_l2: float
    sigma_frob: float
    coskew_frob: float
    cokurt_frob: float
    kurt_to_var_ratio: float
    skew_to_var_ratio: float
    budget_utilisation_star: float
    feasible_fraction: float
    # Optional warm-start features:
    warm_overlap: Optional[float] = None
    hamming_to_ground: Optional[int] = None
    runtime_s: float = 0.0

    def to_row(self) -> dict:
        return self.__dict__.copy()


def compute_instance_stats(
    inst: Instance,
    lam: Optional[float] = None,
    warm_bits: Optional[np.ndarray] = None,
) -> InstanceStats:
    """Compute deterministic difficulty features for a single instance.

    If `lam` is None the canonical choose_lambda() is used.  If `warm_bits` is
    provided it must be a length-n_qubits 0/1 vector; then we also compute the
    BALS-to-ground overlap / Hamming features.
    """
    t0 = time.time()
    if lam is None:
        lam = choose_lambda(inst)
    X, f_all, util_all = _full_spectrum(inst, lam)

    i_min = int(np.argmin(f_all))
    f_star = float(f_all[i_min])
    f_max = float(f_all.max())
    obj_range = f_max - f_star

    # Degeneracy: count states within 1e-9 of the global minimum.
    tol = 1e-9 * max(abs(f_star), obj_range, 1.0)
    degeneracy = int(np.sum(np.abs(f_all - f_star) <= tol))

    # Spectral gap: distinct sorted values, take f_(2) - f_(1).
    sorted_f = np.sort(f_all)
    # f_(2) = first entry strictly greater than f_star + tol
    above = sorted_f[sorted_f > f_star + tol]
    spectral_gap_raw = float(above[0] - f_star) if above.size else 0.0
    spectral_gap_norm = (
        spectral_gap_raw / obj_range if obj_range > 0 else 0.0
    )

    # Top-10 feasible fraction (how "clean" is the tail?):
    top10 = np.argsort(f_all)[:10]
    util_top10 = util_all[top10]
    top10_feasible_frac = float(np.mean((util_top10 >= 0.95) & (util_top10 <= 1.05)))

    # Tensor densities (problem complexity proxies):
    kurt_density = float(
        (np.abs(inst.cokurt) > 1e-12).sum() / inst.cokurt.size
    )
    skew_density = float(
        (np.abs(inst.coskew) > 1e-12).sum() / inst.coskew.size
    )

    # Frobenius-norm tensor features (scale of higher-order terms):
    mu_l2 = float(np.linalg.norm(inst.mu))
    sigma_frob = float(np.linalg.norm(inst.sigma))
    coskew_frob = float(np.linalg.norm(inst.coskew))
    cokurt_frob = float(np.linalg.norm(inst.cokurt))
    eps_ratio = 1e-12
    kurt_to_var_ratio = cokurt_frob / (sigma_frob + eps_ratio)
    skew_to_var_ratio = coskew_frob / (sigma_frob + eps_ratio)

    budget_utilisation_star = float(inst.prices @ X[i_min]) / inst.budget
    feasible_fraction = float(
        np.mean((util_all >= 0.95) & (util_all <= 1.05))
    )

    # Warm-start overlap features
    warm_overlap = None
    hamming_to_ground = None
    if warm_bits is not None:
        ground_bits = share_to_bits(X[i_min], inst)
        w = np.asarray(warm_bits, dtype=np.int64).reshape(-1)
        g = np.asarray(ground_bits, dtype=np.int64).reshape(-1)
        if w.size != g.size:
            raise ValueError(
                f"warm_bits has length {w.size} but instance has "
                f"{g.size} qubits"
            )
        hamming_to_ground = int(np.sum(w != g))
        warm_overlap = float(np.mean(w == g))

    return InstanceStats(
        instance_id=inst.id,
        n_qubits=inst.n_qubits,
        n_assets=inst.n_assets,
        bits_per_asset=inst.bits_per_asset,
        lam=float(lam),
        abs_fstar=abs(f_star),
        obj_range=obj_range,
        spectral_gap_raw=spectral_gap_raw,
        spectral_gap_norm=spectral_gap_norm,
        degeneracy=degeneracy,
        top10_feasible_frac=top10_feasible_frac,
        kurt_density=kurt_density,
        skew_density=skew_density,
        mu_l2=mu_l2,
        sigma_frob=sigma_frob,
        coskew_frob=coskew_frob,
        cokurt_frob=cokurt_frob,
        kurt_to_var_ratio=kurt_to_var_ratio,
        skew_to_var_ratio=skew_to_var_ratio,
        budget_utilisation_star=budget_utilisation_star,
        feasible_fraction=feasible_fraction,
        warm_overlap=warm_overlap,
        hamming_to_ground=hamming_to_ground,
        runtime_s=time.time() - t0,
    )
