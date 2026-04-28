"""Tests for the penalised-objective math."""
from __future__ import annotations

import numpy as np
import pytest

from ...objective import (  # type: ignore
    budget_residual,
    decode_shares,
    penalised_objective,
    penalty_term,
    raw_objective,
    share_to_bits,
)


def test_decode_encode_roundtrip(toy_instance):
    inst = toy_instance
    for seed in range(10):
        rng = np.random.default_rng(seed)
        x = rng.integers(0, inst.max_shares + 1, size=inst.n_assets)
        bits = share_to_bits(x, inst)
        x_back = decode_shares(bits, inst)
        np.testing.assert_array_equal(x, x_back)


def test_penalised_equals_raw_plus_penalty(toy_instance):
    inst = toy_instance
    x = np.array([0, 1, 0, 1], dtype=np.int64)
    lam = 2.0
    assert np.isclose(
        penalised_objective(x, inst, lam),
        raw_objective(x, inst) + penalty_term(x, inst, lam),
    )


def test_budget_residual_sign(toy_instance):
    inst = toy_instance
    x_full = np.array([1, 1, 1, 1], dtype=np.int64)
    x_zero = np.array([0, 0, 0, 0], dtype=np.int64)
    assert budget_residual(x_full, inst) > 0
    assert budget_residual(x_zero, inst) < 0


def test_penalty_is_nonneg(toy_instance):
    inst = toy_instance
    for k in range(16):
        bits = np.array([(k >> i) & 1 for i in range(4)], dtype=np.int64)
        x = decode_shares(bits, inst)
        assert penalty_term(x, inst, 1.0) >= 0.0


def test_raw_objective_matches_manual_expansion(toy_instance):
    inst = toy_instance
    x = np.array([1, 0, 1, 0], dtype=np.int64).astype(np.float64)
    manual = (-inst.mu @ x
              + inst.risk_aversion * (x @ inst.sigma @ x)
              - inst.skew_pref * np.einsum('ijk,i,j,k->', inst.coskew, x, x, x)
              + inst.kurt_aversion * np.einsum('ijkl,i,j,k,l->',
                                               inst.cokurt, x, x, x, x))
    assert np.isclose(raw_objective(x, inst), float(manual))
