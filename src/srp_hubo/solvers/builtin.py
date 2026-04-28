"""Adapters around the legacy ``src/*.py`` solvers so they are plugin-API
compliant.

Each adapter:

* declares a stable ``name`` that matches the paper's solver labels,
* forwards the ``seed`` keyword through to the underlying config,
* returns a :class:`~srp_hubo.solvers.base.SolverResult` with the integer
  share-count vector ``x``, the penalised objective value, and a small
  ``meta`` dict of solver-specific telemetry.

The adapters are thin — no algorithm lives here.  Everything algorithmic
stays in the legacy modules so that the paper's experimental pipeline keeps
running unchanged.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Optional

import numpy as np

from ...instances import Instance  # type: ignore
from ...objective import penalised_objective  # type: ignore
from .base import Solver, SolverResult, register_solver

_DEFAULT_SEED = 20260418


def _coerce_x(x: np.ndarray) -> np.ndarray:
    """Return x as a contiguous int64 numpy array."""
    return np.ascontiguousarray(np.asarray(x, dtype=np.int64))


# ---------------------------------------------------------------------------
# Budget-aware local search (BALS) and ablations
# ---------------------------------------------------------------------------

@register_solver
class BALSSolver(Solver):
    name = "bals"
    description = "Budget-Aware Local Search (multistart, 3-move neighbourhood)."

    def solve(self, instance: Instance, lam: float, *,
              seed: Optional[int] = None, **kwargs: Any) -> SolverResult:
        from ...bals import BALSConfig, run_bals  # type: ignore

        cfg = BALSConfig(seed=int(seed) if seed is not None else _DEFAULT_SEED)
        for k, v in kwargs.items():
            if hasattr(cfg, k):
                cfg = replace(cfg, **{k: v})
        res = run_bals(instance, lam, config=cfg)
        return SolverResult(
            x=_coerce_x(res.x),
            f_lambda=float(res.f_lambda),
            runtime_s=float(res.runtime_s),
            meta={
                "restart_scores": list(res.restart_scores),
                "iterations": list(res.iterations),
                "n_evals": int(res.n_evals),
                "n_restarts": int(cfg.n_restarts),
            },
        )


@register_solver
class BALSNoTransferSolver(Solver):
    name = "bals_no_transfer"
    description = "BALS without the transfer move (add/remove only)."

    def solve(self, instance: Instance, lam: float, *,
              seed: Optional[int] = None, **kwargs: Any) -> SolverResult:
        from ...bals import run_bals_no_transfer  # type: ignore
        res = run_bals_no_transfer(instance, lam,
                                   seed=int(seed) if seed is not None else _DEFAULT_SEED)
        return SolverResult(x=_coerce_x(res.x), f_lambda=float(res.f_lambda),
                            runtime_s=float(res.runtime_s),
                            meta={"n_evals": int(res.n_evals)})


@register_solver
class BALSNoContinuousSolver(Solver):
    name = "bals_no_continuous"
    description = "BALS without the rounded-continuous warm start."

    def solve(self, instance: Instance, lam: float, *,
              seed: Optional[int] = None, **kwargs: Any) -> SolverResult:
        from ...bals import run_bals_no_continuous  # type: ignore
        res = run_bals_no_continuous(instance, lam,
                                     seed=int(seed) if seed is not None else _DEFAULT_SEED)
        return SolverResult(x=_coerce_x(res.x), f_lambda=float(res.f_lambda),
                            runtime_s=float(res.runtime_s),
                            meta={"n_evals": int(res.n_evals)})


# ---------------------------------------------------------------------------
# Simulated annealing, tabu, GA, PT
# ---------------------------------------------------------------------------

@register_solver
class SASolver(Solver):
    name = "sa"
    description = "Simulated annealing over integer share counts."

    def solve(self, instance: Instance, lam: float, *,
              seed: Optional[int] = None, **kwargs: Any) -> SolverResult:
        from ...sa import SAConfig, run_sa  # type: ignore
        cfg = SAConfig(seed=int(seed) if seed is not None else _DEFAULT_SEED)
        res = run_sa(instance, lam, config=cfg)
        return SolverResult(x=_coerce_x(res.x), f_lambda=float(res.f_lambda),
                            runtime_s=float(res.runtime_s),
                            meta={"n_evals": int(res.n_evals),
                                  "n_restarts": int(cfg.n_restarts)})


@register_solver
class TabuSolver(Solver):
    name = "tabu"
    description = "Short-term-memory tabu search."

    def solve(self, instance: Instance, lam: float, *,
              seed: Optional[int] = None, **kwargs: Any) -> SolverResult:
        from ...tabu import TabuConfig, run_tabu  # type: ignore
        cfg = TabuConfig(seed=int(seed) if seed is not None else _DEFAULT_SEED)
        res = run_tabu(instance, lam, config=cfg)
        return SolverResult(x=_coerce_x(res.x), f_lambda=float(res.f_lambda),
                            runtime_s=float(res.runtime_s),
                            meta={"n_restarts": int(cfg.n_restarts),
                                  "tabu_tenure": int(cfg.tabu_tenure)})


@register_solver
class GASolver(Solver):
    name = "ga"
    description = "Bit-encoded genetic algorithm with tournament selection."

    def solve(self, instance: Instance, lam: float, *,
              seed: Optional[int] = None, **kwargs: Any) -> SolverResult:
        from ...ga import GAConfig, run_ga  # type: ignore
        cfg = GAConfig(seed=int(seed) if seed is not None else _DEFAULT_SEED)
        res = run_ga(instance, lam, config=cfg)
        meta = {
            "population": int(cfg.population),
            "n_generations": int(cfg.n_generations),
        }
        if hasattr(res, "n_evals"):
            meta["n_evals"] = int(res.n_evals)
        return SolverResult(x=_coerce_x(res.x), f_lambda=float(res.f_lambda),
                            runtime_s=float(res.runtime_s), meta=meta)


@register_solver
class PTSolver(Solver):
    name = "pt"
    description = "Geyer-style parallel tempering with K-replica ladder."

    def solve(self, instance: Instance, lam: float, *,
              seed: Optional[int] = None, **kwargs: Any) -> SolverResult:
        from ...pt import run_parallel_tempering  # type: ignore
        res = run_parallel_tempering(instance, lam,
                                     seed=int(seed) if seed is not None else _DEFAULT_SEED)
        return SolverResult(x=_coerce_x(res.x), f_lambda=float(res.f_lambda),
                            runtime_s=float(res.runtime_s),
                            meta={k: _meta_scalar(v)
                                  for k, v in getattr(res, "__dict__", {}).items()
                                  if k not in {"x", "f_lambda", "runtime_s"}})


def _meta_scalar(v: Any) -> Any:
    """Collapse large arrays to a small summary for meta logging."""
    if isinstance(v, np.ndarray):
        if v.size <= 16:
            return v.tolist()
        return {"shape": list(v.shape), "mean": float(v.mean()),
                "min": float(v.min()), "max": float(v.max())}
    if isinstance(v, (list, tuple)) and len(v) > 32:
        return {"len": len(v), "head": list(v[:4])}
    return v


# ---------------------------------------------------------------------------
# Exact + continuous relaxation + MIP-relaxation + sBIF
# ---------------------------------------------------------------------------

@register_solver
class ExactSolver(Solver):
    name = "exact"
    description = "Brute-force enumeration (n_qubits <= 20 only)."

    def solve(self, instance: Instance, lam: float, *,
              seed: Optional[int] = None, **kwargs: Any) -> SolverResult:
        import time
        from ...exact import enumerate_objective  # type: ignore
        t0 = time.time()
        f_star, x_star = enumerate_objective(instance, lam)
        return SolverResult(x=_coerce_x(x_star),
                            f_lambda=float(f_star),
                            runtime_s=float(time.time() - t0),
                            meta={"method": "full_enumeration"})


@register_solver
class ContinuousSolver(Solver):
    name = "continuous"
    description = "Rounded continuous relaxation (L-BFGS-B on the relaxed problem)."

    def solve(self, instance: Instance, lam: float, *,
              seed: Optional[int] = None, **kwargs: Any) -> SolverResult:
        import time
        from ...continuous import continuous_relaxation  # type: ignore
        t0 = time.time()
        x_cont = continuous_relaxation(instance, lam)
        x = np.rint(x_cont).astype(np.int64)
        x = np.clip(x, 0, instance.max_shares)
        f = float(penalised_objective(x, instance, lam))
        return SolverResult(x=_coerce_x(x), f_lambda=f,
                            runtime_s=float(time.time() - t0),
                            meta={"relaxation": "lbfgsb"})


@register_solver
class MIPRelaxSolver(Solver):
    name = "milp_round"
    description = ("Quadratic MIP relaxation (HiGHS / CBC) with rounded "
                   "solution evaluated against full higher-order objective.")

    def solve(self, instance: Instance, lam: float, *,
              seed: Optional[int] = None,
              backend: str = "auto",
              time_limit: float = 30.0,
              **kwargs: Any) -> SolverResult:
        from ...miqp import mip_quadratic_relaxation  # type: ignore
        res = mip_quadratic_relaxation(instance, lam,
                                       time_limit=time_limit,
                                       backend=backend)
        return SolverResult(x=_coerce_x(res.x), f_lambda=float(res.f_lambda),
                            runtime_s=float(res.runtime_s),
                            meta={"status": res.status,
                                  "objective_used": res.objective_used,
                                  "backend_requested": backend,
                                  "backend_used": res.backend_used})


@register_solver
class SBIFSolver(Solver):
    name = "bsb"
    description = "Simulated-bifurcation (ballistic) adapted to quartic couplings."

    def solve(self, instance: Instance, lam: float, *,
              seed: Optional[int] = None, **kwargs: Any) -> SolverResult:
        from ...sbif import run_simulated_bifurcation  # type: ignore
        res = run_simulated_bifurcation(
            instance, lam,
            seed=int(seed) if seed is not None else _DEFAULT_SEED,
        )
        return SolverResult(x=_coerce_x(res.x), f_lambda=float(res.f_lambda),
                            runtime_s=float(res.runtime_s),
                            meta={"algorithm": "ballistic_simulated_bifurcation"})


# ---------------------------------------------------------------------------
# QAOA variants (statevector)
# ---------------------------------------------------------------------------

class _QAOABase(Solver):
    _driver: str = ""  # overridden

    def solve(self, instance: Instance, lam: float, *,
              seed: Optional[int] = None, p: int = 1,
              **kwargs: Any) -> SolverResult:
        from ... import qaoa as _qaoa  # type: ignore
        import time

        fn = getattr(_qaoa, self._driver)
        t0 = time.time()
        res = fn(instance, lam, p=p,
                 seed=int(seed) if seed is not None else _DEFAULT_SEED,
                 **{k: v for k, v in kwargs.items() if k != "seed"})
        elapsed = time.time() - t0
        # The qaoa module returns a dict; common keys are x, f_lambda, gammas, betas.
        x = _coerce_x(res["x"])
        f = float(res.get("f_lambda", penalised_objective(x, instance, lam)))
        meta = {k: _meta_scalar(v) for k, v in res.items()
                if k not in {"x", "f_lambda"}}
        meta["p"] = int(p)
        return SolverResult(x=x, f_lambda=f,
                            runtime_s=float(res.get("runtime_s", elapsed)),
                            meta=meta)


@register_solver
class QAOAVanilla(_QAOABase):
    name = "qaoa_vanilla"
    description = "QAOA with uniform initial state, L-BFGS-B outer optimiser."
    _driver = "run_vanilla_qaoa"


@register_solver
class QAOAEggerWarm(_QAOABase):
    name = "qaoa_warm"
    description = "Egger-style warm-started QAOA from the continuous relaxation."
    _driver = "run_warmstart_qaoa"


@register_solver
class QAOABalsWarm(_QAOABase):
    name = "qaoa_bals_warm"
    description = "QAOA warm-started from the BALS incumbent (mixer tilt)."
    _driver = "run_bals_warmstart_qaoa"
