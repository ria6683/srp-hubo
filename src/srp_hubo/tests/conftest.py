"""Shared fixtures for the srp_hubo test suite."""
from __future__ import annotations

import numpy as np
import pytest

from ...instances import Instance  # type: ignore


@pytest.fixture
def toy_instance() -> Instance:
    """Tiny 4-asset, 1-bit-per-asset instance (16 enumerable points)."""
    rng = np.random.default_rng(20260422)
    na = 4
    prices = rng.uniform(1.0, 4.0, size=na)
    mu = rng.normal(0.05, 0.02, size=na)
    sigma = np.eye(na) * 0.01 + 0.002
    coskew = np.zeros((na, na, na))
    cokurt = np.zeros((na, na, na, na))
    for i in range(na):
        cokurt[i, i, i, i] = 1e-4
    return Instance(
        id="pytest_toy",
        n_assets=na,
        n_qubits=na,
        bits_per_asset=1,
        max_shares=1,
        tickers=tuple(f"T{i}" for i in range(na)),
        prices=prices,
        mu=mu,
        sigma=sigma,
        coskew=coskew,
        cokurt=cokurt,
        budget=float(prices.sum() * 0.6),
        risk_aversion=1.0,
        skew_pref=0.0,
        kurt_aversion=0.0,
        seed=20260422,
    )


@pytest.fixture
def larger_instance() -> Instance:
    """8-asset, 1-bit instance (256 enumerable points) for gap tests."""
    rng = np.random.default_rng(20260423)
    na = 8
    prices = rng.uniform(1.0, 5.0, size=na)
    mu = rng.normal(0.08, 0.03, size=na)
    sigma = np.eye(na) * 0.02 + 0.004
    coskew = np.zeros((na, na, na))
    cokurt = np.zeros((na, na, na, na))
    for i in range(na):
        cokurt[i, i, i, i] = 2e-4
    return Instance(
        id="pytest_larger",
        n_assets=na,
        n_qubits=na,
        bits_per_asset=1,
        max_shares=1,
        tickers=tuple(f"U{i}" for i in range(na)),
        prices=prices,
        mu=mu,
        sigma=sigma,
        coskew=coskew,
        cokurt=cokurt,
        budget=float(prices.sum() * 0.5),
        risk_aversion=1.0,
        skew_pref=0.0,
        kurt_aversion=0.0,
        seed=20260423,
    )
