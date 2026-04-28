"""Tests for BALS termination and move coverage."""
from __future__ import annotations

import numpy as np
import pytest

from ...bals import (  # type: ignore
    BALSConfig,
    _neighbours,
    run_bals,
)
from ...exact import enumerate_objective  # type: ignore


def test_bals_terminates(toy_instance):
    res = run_bals(toy_instance, lam=1.0,
                   config=BALSConfig(seed=42, max_iter=1000, n_restarts=4))
    assert np.isfinite(res.f_lambda)
    assert len(res.restart_scores) == 4
    assert all(it < 1000 for it in res.iterations), (
        f"BALS hit max_iter on at least one restart: iters={res.iterations}"
    )


def test_bals_reaches_optimum_on_toy(toy_instance):
    """On the 16-point toy problem BALS should find the exact argmin."""
    f_star, _ = enumerate_objective(toy_instance, 1.0)
    res = run_bals(toy_instance, lam=1.0,
                   config=BALSConfig(seed=7, n_restarts=8, max_iter=500))
    assert np.isclose(res.f_lambda, f_star, atol=1e-9)


def test_neighbours_cover_three_move_types(toy_instance):
    """Neighbourhood must include at least one add, one remove, one transfer."""
    inst = toy_instance
    # pick an interior point so all three moves are admissible
    x = np.array([1, 0, 1, 0], dtype=np.int64)
    neigh = _neighbours(x, inst, enable_transfer=True)

    # add moves: x[i] == 0 becomes 1 somewhere
    adds = [y for y in neigh if (y - x).sum() == 1 and (y > x).sum() == 1]
    # remove moves: x[i] == 1 becomes 0 somewhere
    removes = [y for y in neigh if (x - y).sum() == 1 and (x > y).sum() == 1]
    # transfer: one +1 and one -1
    transfers = [y for y in neigh
                 if (y - x).sum() == 0 and (np.abs(y - x)).sum() == 2]
    assert len(adds) >= 1
    assert len(removes) >= 1
    assert len(transfers) >= 1


def test_bals_no_transfer_still_terminates(toy_instance):
    from ...bals import run_bals_no_transfer  # type: ignore
    res = run_bals_no_transfer(toy_instance, lam=1.0, seed=3)
    assert np.isfinite(res.f_lambda)
