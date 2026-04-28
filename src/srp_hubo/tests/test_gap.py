"""Tests for the scale-robust normalised gap.

The gap is

    g(z) = (f_method - f*) / max(|f*|, scale, eps)

Properties the paper relies on:

* Scale-invariance under positive rescaling of the objective (multiplying
  mu, Sigma, M3, M4 by the same positive scalar c) -- this is the
  reviewer-facing claim of §VII.
* eps-floor behaviour: when |f*| is small, the denominator must fall
  back to ``scale`` (the per-instance objective range) rather than the
  spurious 100x gaps the reviewer flagged in v1.
* Non-negativity when f_method >= f*.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ...exact import enumerate_objective  # type: ignore
from ...objective import normalised_gap, penalised_objective  # type: ignore


def _scale(inst, c):
    return dataclasses.replace(
        inst,
        id=inst.id + f"_x{c:g}",
        mu=inst.mu * c,
        sigma=inst.sigma * c,
        coskew=inst.coskew * c,
        cokurt=inst.cokurt * c,
    )


def test_gap_scale_invariance_under_argmin_preserving_rescale(larger_instance):
    """Rescaling mu/Sigma/M3/M4 AND lam by the same c leaves argmin fixed,
    so the normalised gap at any fixed x is preserved."""
    inst = larger_instance
    lam = 1.0
    f_star, x_star, stats = enumerate_objective(inst, lam, return_stats=True)

    # Evaluate at an arbitrary non-optimal candidate x.
    x = np.array([1, 0, 1, 0, 1, 0, 0, 1], dtype=np.int64)
    f = penalised_objective(x, inst, lam)
    gap0 = normalised_gap(f, f_star, stats["range"])

    for c in (0.5, 1.0, 2.0, 17.0, 101.3):
        inst_c = _scale(inst, c)
        lam_c = c * lam  # scale the penalty multiplier uniformly
        fs_c, _, st_c = enumerate_objective(inst_c, lam_c, return_stats=True)
        f_c = penalised_objective(x, inst_c, lam_c)
        gap_c = normalised_gap(f_c, fs_c, st_c["range"])
        assert np.isclose(gap0, gap_c, atol=1e-9, rtol=1e-6), (
            f"scale c={c}: gap drift {gap0:.6g} vs {gap_c:.6g}"
        )


def test_gap_eps_floor_prevents_blowup_at_small_fstar():
    """When |f*| is tiny the denominator falls back to the scale floor."""
    tiny = 1e-18
    big_gap = normalised_gap(0.1, tiny, scale=1.0)
    # scale wins over |f*|, so gap = 0.1 / 1.0 = 0.1 (not 1e17).
    assert np.isclose(big_gap, 0.1)


def test_gap_nonneg_at_optimum(toy_instance):
    inst = toy_instance
    f_star, x_star, stats = enumerate_objective(inst, 1.0, return_stats=True)
    gap = normalised_gap(f_star, f_star, stats["range"])
    assert gap == 0.0


def test_gap_positive_above_optimum(larger_instance):
    inst = larger_instance
    f_star, _, stats = enumerate_objective(inst, 1.0, return_stats=True)
    # Any f > f_star gives a strictly positive gap.
    assert normalised_gap(f_star + 0.1, f_star, stats["range"]) > 0.0
