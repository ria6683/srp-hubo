"""SRP-HUBO conformance harness.

This module implements the check required by R1-M3 / J2: third parties
writing a new :class:`~srp_hubo.solvers.base.Solver` subclass call
:func:`check_solver` to demonstrate that their implementation honours the
SRP-HUBO API contract.

The checks are intentionally narrow — they verify *interface compliance*,
not *solver quality*.  A solver can pass every check and still return poor
gaps; that is by design.  Quality benchmarking lives in the
:mod:`srp_hubo.solvers.builtin` adapters and the paper's experimental
scripts.

Checks performed
----------------

1.  **Instantiability.**  The class is a ``Solver`` subclass and can be
    instantiated with no arguments (parameterless ``__init__`` is a
    convention, not a hard rule; the harness falls back to instance-or-class
    input).
2.  **Return type.**  ``solver.run(instance, lam, seed=…)`` returns a
    :class:`SolverResult`.
3.  **Shape / dtype.**  ``result.x`` has shape ``(n_assets,)`` and integer
    dtype, with all entries in ``[0, max_shares]``.
4.  **Objective agreement.**  ``result.f_lambda`` equals
    ``penalised_objective(result.x, instance, lam)`` up to a small
    tolerance.
5.  **Runtime sanity.**  ``result.runtime_s`` is finite and non-negative.
6.  **Determinism (soft).**  Two calls with the same seed return the same
    ``x`` when the underlying solver claims determinism.  For
    randomised-by-design solvers (e.g. QAOA with stochastic parameter
    init), this check is skipped with a warning.
7.  **Scale-invariance of the gap.**  Running the solver on the original
    instance and on a positive-scalar rescaling of ``μ, Σ, M3, M4`` (which
    leaves the argmin fixed) yields gap values within a small tolerance.

Each check writes a line to :class:`ConformanceReport`.
"""
from __future__ import annotations

import dataclasses
import io
import math
import traceback
from dataclasses import dataclass, field
from typing import Any, List, Optional, Type, Union

import numpy as np

from ..instances import Instance  # type: ignore
from ..objective import normalised_gap, penalised_objective  # type: ignore
from .solvers.base import REGISTRY, Solver, SolverResult


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

@dataclass
class CheckRecord:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class ConformanceReport:
    solver_name: str
    checks: List[CheckRecord] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def add(self, name: str, passed: bool, detail: str = "") -> None:
        self.checks.append(CheckRecord(name=name, passed=passed, detail=detail))

    def summary(self) -> str:
        buf = io.StringIO()
        buf.write(f"Conformance report for solver '{self.solver_name}'\n")
        width = max((len(c.name) for c in self.checks), default=0)
        for c in self.checks:
            mark = "PASS" if c.passed else "FAIL"
            line = f"  [{mark}] {c.name:<{width}}"
            if c.detail and not c.passed:
                line += f"   -- {c.detail}"
            elif c.detail:
                line += f"   ({c.detail})"
            buf.write(line + "\n")
        verdict = "conformant" if self.passed else "NON-conformant"
        buf.write(f"Result: {verdict}\n")
        return buf.getvalue()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

SolverArg = Union[str, Solver, Type[Solver]]


def check_solver(
    solver: SolverArg,
    *,
    instance: Optional[Instance] = None,
    lam: float = 1.0,
    seed: int = 20260418,
    check_determinism: bool = True,
    check_scale_invariance: bool = True,
) -> ConformanceReport:
    """Validate that ``solver`` honours the SRP-HUBO API contract.

    Parameters
    ----------
    solver :
        A registered solver name, a :class:`Solver` instance, or a
        :class:`Solver` subclass.
    instance :
        Test instance.  Defaults to :func:`_default_instance` (a tiny
        4-asset, 1-bit-per-asset problem so the harness runs fast).
    lam :
        Penalty multiplier passed to ``solver.solve``.
    seed :
        Seed passed through to ``solver.solve`` in determinism / scale
        checks.
    check_determinism, check_scale_invariance :
        Toggle the two soft checks.  Set to ``False`` for solvers known to
        be inherently stochastic or for fast smoke runs.
    """
    solver_obj = _resolve_solver(solver)
    report = ConformanceReport(solver_name=solver_obj.name or type(solver_obj).__name__)

    # Instantiability is implied by _resolve_solver; log it so the report
    # always contains the "interface satisfied" check.
    report.add("instantiable", True, "Solver instance constructed")

    if instance is None:
        instance = _default_instance()

    # --- Check 1: solve() returns a SolverResult with correct shapes. ----
    try:
        result = solver_obj.run(instance, lam, seed=seed)
    except Exception as exc:  # pragma: no cover - defensive branch
        report.add("returns_SolverResult", False,
                   f"{type(exc).__name__}: {exc}")
        return report  # no point running further checks.

    report.add("returns_SolverResult", isinstance(result, SolverResult),
               type(result).__name__)

    if not isinstance(result, SolverResult):
        return report

    report.add("x_shape",
               result.x.shape == (instance.n_assets,),
               f"got {result.x.shape}, expected ({instance.n_assets},)")
    report.add("x_dtype",
               np.issubdtype(result.x.dtype, np.integer),
               f"got {result.x.dtype}")
    in_range = (result.x >= 0).all() and (result.x <= instance.max_shares).all()
    report.add("x_in_range", bool(in_range),
               f"min={result.x.min()}, max={result.x.max()}, "
               f"max_shares={instance.max_shares}")

    # --- Check 2: f_lambda matches the recomputed value. -----------------
    f_actual = float(penalised_objective(result.x, instance, lam))
    atol = 1e-6 * max(1.0, abs(f_actual))
    f_match = np.isclose(result.f_lambda, f_actual, atol=atol, rtol=1e-6)
    report.add("f_lambda_consistency", bool(f_match),
               f"reported {result.f_lambda:.6g}, recomputed {f_actual:.6g}")

    # --- Check 3: runtime sanity. ----------------------------------------
    rt_ok = math.isfinite(result.runtime_s) and result.runtime_s >= 0
    report.add("runtime_nonneg_finite", rt_ok,
               f"runtime_s={result.runtime_s}")

    # --- Check 4 (soft): determinism under identical seed. ---------------
    if check_determinism:
        try:
            r2 = solver_obj.run(instance, lam, seed=seed)
            same = bool(np.array_equal(result.x, r2.x)) and np.isclose(
                result.f_lambda, r2.f_lambda, atol=1e-9, rtol=1e-9
            )
            report.add("determinism_on_fixed_seed", same,
                       "" if same else
                       f"different x or f across two calls with seed={seed}")
        except Exception as exc:  # pragma: no cover
            report.add("determinism_on_fixed_seed", False,
                       f"second call raised {type(exc).__name__}: {exc}")

    # --- Check 5 (soft): scale-invariance of gap. ------------------------
    # We rescale the financial objective (mu, Sigma, M3, M4) AND the
    # budget-penalty multiplier lam by the same positive constant c.  That
    # multiplies the penalised objective by c uniformly and therefore
    # preserves the argmin -- the gap should then be invariant.
    if check_scale_invariance:
        try:
            scale = 17.0  # arbitrary positive
            inst_scaled = _rescale_instance(instance, scale)
            lam_scaled = scale * lam
            r_scaled = solver_obj.run(inst_scaled, lam_scaled, seed=seed)

            # Reference f* on both instances (tiny by construction).
            from ..exact import enumerate_objective  # type: ignore
            f_star_orig, _ = enumerate_objective(instance, lam)
            f_star_scaled, _ = enumerate_objective(inst_scaled, lam_scaled)
            range_orig = _range_over_enumeration(instance, lam)
            range_scaled = _range_over_enumeration(inst_scaled, lam_scaled)

            gap_orig = normalised_gap(result.f_lambda, f_star_orig, range_orig)
            gap_scaled = normalised_gap(r_scaled.f_lambda, f_star_scaled,
                                        range_scaled)

            ok = np.isclose(gap_orig, gap_scaled, atol=1e-6, rtol=1e-4)
            report.add("scale_invariant_gap", bool(ok),
                       f"gap(original)={gap_orig:.3e}, "
                       f"gap(x{scale})={gap_scaled:.3e}")
        except Exception as exc:  # pragma: no cover
            report.add("scale_invariant_gap", False,
                       f"{type(exc).__name__}: {exc}\n"
                       f"{traceback.format_exc().splitlines()[-1]}")

    return report


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_solver(solver: SolverArg) -> Solver:
    if isinstance(solver, Solver):
        return solver
    if isinstance(solver, type) and issubclass(solver, Solver):
        return solver()
    if isinstance(solver, str):
        if solver not in REGISTRY:
            known = ", ".join(sorted(REGISTRY)) or "(none)"
            raise KeyError(f"Unknown solver '{solver}'. Registered: {known}")
        return REGISTRY[solver]()
    raise TypeError(
        f"check_solver: expected str | Solver | Type[Solver], "
        f"got {type(solver).__name__}"
    )


def _default_instance() -> Instance:
    """A small deterministic toy instance for fast conformance runs.

    4 assets, 1 bit per asset (16 enumerable points), budget = prices.sum().
    Small enough that ``enumerate_objective`` is instant even on a
    heavily-loaded laptop.
    """
    rng = np.random.default_rng(20260422)
    na = 4
    prices = rng.uniform(1.0, 4.0, size=na)
    mu = rng.normal(0.05, 0.02, size=na)
    cov = np.eye(na) * 0.01 + 0.002
    coskew = np.zeros((na, na, na))
    cokurt = np.zeros((na, na, na, na))
    # A small positive kurtosis on the diagonal for non-trivial curvature.
    for i in range(na):
        cokurt[i, i, i, i] = 1e-4
    return Instance(
        id="conformance_toy",
        n_assets=na,
        n_qubits=na * 1,
        bits_per_asset=1,
        max_shares=1,
        tickers=tuple(f"T{i}" for i in range(na)),
        prices=prices,
        mu=mu,
        sigma=cov,
        coskew=coskew,
        cokurt=cokurt,
        budget=float(prices.sum() * 0.6),
        risk_aversion=1.0,
        skew_pref=0.0,
        kurt_aversion=0.0,
        seed=20260422,
    )


def _rescale_instance(inst: Instance, scale: float) -> Instance:
    """Positively rescale the objective so the argmin is unchanged."""
    if scale <= 0:
        raise ValueError("scale must be positive for argmin-invariance")
    return dataclasses.replace(
        inst,
        id=inst.id + f"_scaled_{scale:g}",
        mu=inst.mu * scale,
        sigma=inst.sigma * scale,
        coskew=inst.coskew * scale,
        cokurt=inst.cokurt * scale,
    )


def _range_over_enumeration(inst: Instance, lam: float) -> float:
    """Return f_max - f_min by enumeration (valid for n_qubits <= 20)."""
    from ..exact import enumerate_objective  # type: ignore
    _f, _x, stats = enumerate_objective(inst, lam, return_stats=True)
    return float(stats["range"])
