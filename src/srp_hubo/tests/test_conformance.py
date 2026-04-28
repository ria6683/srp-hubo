"""Tests for the conformance harness itself.

These run ``check_solver`` against the built-in BALS adapter (which is
small and fast on the toy instance), and against a deliberately
non-conformant mock solver to confirm the harness actually rejects.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from .. import solvers  # noqa: F401 -- registers built-ins
from ..conformance import check_solver
from ..solvers.base import Solver, SolverResult


def test_conformance_passes_for_bals():
    report = check_solver("bals")
    assert report.passed, report.summary()


def test_conformance_passes_for_exact():
    report = check_solver("exact", check_determinism=False)
    # Exact is deterministic, but the "two runs" with the same seed test
    # is still useful.  Skip scale invariance only if you want to keep it fast.
    assert report.passed, report.summary()


def test_conformance_rejects_wrong_shape():
    class BadSolver(Solver):
        name = "bad_shape"

        def solve(self, instance, lam, *, seed=None, **kwargs):
            # Deliberately wrong shape -- should be caught by run()'s
            # _validate_result, and the resulting exception surfaced as a
            # FAIL in the report.
            return SolverResult(
                x=np.zeros(instance.n_assets + 1, dtype=np.int64),
                f_lambda=0.0,
                runtime_s=0.0,
            )

    report = check_solver(BadSolver(), check_scale_invariance=False,
                          check_determinism=False)
    assert not report.passed, report.summary()


def test_conformance_rejects_inconsistent_f_lambda():
    class LyingSolver(Solver):
        name = "lies_about_f"

        def solve(self, instance, lam, *, seed=None, **kwargs):
            x = np.zeros(instance.n_assets, dtype=np.int64)
            return SolverResult(x=x, f_lambda=-12345.0, runtime_s=0.0)

    report = check_solver(LyingSolver(), check_scale_invariance=False,
                          check_determinism=False)
    assert not report.passed, report.summary()
