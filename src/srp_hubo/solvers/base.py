"""Abstract ``Solver`` base class and registry for SRP-HUBO plugins.

A third-party solver declares SRP-HUBO compliance by subclassing
:class:`Solver` and decorating the subclass with :func:`register_solver`.
Compliance is then *validated* by
:func:`srp_hubo.conformance.check_solver`, which the built-in CLI
``srp-hubo-check`` exposes.

The API is deliberately tiny.  The only contract is::

    class MySolver(Solver):
        name = "my-solver"

        def solve(self, instance, lam, *, seed=None):
            ...
            return SolverResult(x=x, f_lambda=f, runtime_s=t)

Results are validated against :class:`SolverResult` (shape, dtype,
finiteness, matching f_lambda).  The ``meta`` dict is free-form for
solver-specific telemetry (iteration counts, restart scores, etc.).
"""
from __future__ import annotations

import abc
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Optional, Type

import numpy as np

from ...instances import Instance  # type: ignore
from ...objective import penalised_objective  # type: ignore


# ---------------------------------------------------------------------------
# Result carrier
# ---------------------------------------------------------------------------

@dataclass
class SolverResult:
    """Canonical solver return type.

    Attributes
    ----------
    x :
        Integer share-count vector of shape ``(inst.n_assets,)``.  Must be
        non-negative and element-wise ``<= inst.max_shares``.
    f_lambda :
        Value of the penalised objective at ``x`` under the caller's
        ``lam``.  Validated to match ``penalised_objective(x, inst, lam)``
        up to a small tolerance; mismatch raises at conformance time.
    runtime_s :
        Wall-clock seconds consumed by ``solve``.  Must be finite and
        non-negative.
    meta :
        Solver-specific telemetry (restart scores, iteration counts,
        temperature schedules, QAOA depth ...).  Free-form.
    solver_name :
        Auto-filled by :meth:`Solver.run` from ``self.name``; set manually
        if you build a ``SolverResult`` outside ``run``.
    """

    x: np.ndarray
    f_lambda: float
    runtime_s: float
    meta: Dict[str, Any] = field(default_factory=dict)
    solver_name: str = ""

    def as_certificate(self, instance: Instance, lam: float) -> Dict[str, Any]:
        """Return a JSON-serialisable result certificate.

        Schema: ``src/srp_hubo/schemas/result.schema.json``.
        """
        budget_util = float(instance.prices @ self.x) / instance.budget
        return {
            "schema_version": "1.0",
            "solver": self.solver_name or "unknown",
            "instance_id": instance.id,
            "lambda": float(lam),
            "x": [int(xi) for xi in self.x],
            "f_lambda": float(self.f_lambda),
            "runtime_s": float(self.runtime_s),
            "budget_utilisation": budget_util,
            "budget_ok": bool(0.95 <= budget_util <= 1.05),
            "meta": _json_safe(self.meta),
        }


def _json_safe(obj: Any) -> Any:
    """Recursively coerce numpy scalars / arrays to plain Python for JSON."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


# ---------------------------------------------------------------------------
# Abstract Solver
# ---------------------------------------------------------------------------

class Solver(abc.ABC):
    """Base class for SRP-HUBO solver plugins.

    Subclasses implement :meth:`solve`.  Prefer :meth:`run`, which wraps
    ``solve`` with a timer, populates ``solver_name``, and validates the
    result shape / objective agreement.  ``run`` is what callers should
    invoke.
    """

    #: Public, stable solver name used in the registry and paper tables.
    name: str = ""

    #: Short human-readable blurb, surfaced by ``srp-hubo-check --list``.
    description: str = ""

    @abc.abstractmethod
    def solve(
        self,
        instance: Instance,
        lam: float,
        *,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> SolverResult:
        """Return a :class:`SolverResult` for ``(instance, lam)``.

        Implementations should set ``result.runtime_s``; :meth:`run` also
        times the call and will overwrite ``runtime_s`` with its own
        measurement to prevent reporter drift.
        """

    def run(
        self,
        instance: Instance,
        lam: float,
        *,
        seed: Optional[int] = None,
        validate: bool = True,
        **kwargs: Any,
    ) -> SolverResult:
        """Timed + validated wrapper around :meth:`solve`."""
        t0 = time.time()
        result = self.solve(instance, lam, seed=seed, **kwargs)
        elapsed = time.time() - t0

        if not isinstance(result, SolverResult):
            raise TypeError(
                f"{type(self).__name__}.solve must return SolverResult, "
                f"got {type(result).__name__}"
            )

        # Authoritative timer.  Keep solver's own reading in meta for audit.
        if result.runtime_s:
            result.meta.setdefault("reported_runtime_s", float(result.runtime_s))
        result.runtime_s = float(elapsed)
        result.solver_name = self.name or type(self).__name__

        if validate:
            _validate_result(result, instance, lam)
        return result


def _validate_result(result: SolverResult, instance: Instance, lam: float) -> None:
    x = np.asarray(result.x)
    if x.shape != (instance.n_assets,):
        raise ValueError(
            f"SolverResult.x has shape {x.shape}; expected "
            f"({instance.n_assets},)"
        )
    if not np.issubdtype(x.dtype, np.integer):
        raise TypeError(
            f"SolverResult.x has dtype {x.dtype}; expected integer"
        )
    if (x < 0).any() or (x > instance.max_shares).any():
        raise ValueError(
            "SolverResult.x has entries outside "
            f"[0, {instance.max_shares}]"
        )
    if not np.isfinite(result.f_lambda):
        raise ValueError("SolverResult.f_lambda is not finite")
    if not np.isfinite(result.runtime_s) or result.runtime_s < 0:
        raise ValueError("SolverResult.runtime_s is not finite or negative")
    # Check the reported f_lambda really is the penalised objective at x.
    f_check = float(penalised_objective(x, instance, lam))
    atol = 1e-6 * max(1.0, abs(f_check))
    if not np.isclose(result.f_lambda, f_check, atol=atol, rtol=1e-6):
        raise ValueError(
            f"SolverResult.f_lambda={result.f_lambda:.6g} does not match "
            f"penalised_objective(x)={f_check:.6g}"
        )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

#: Name -> Solver subclass.  Populated by :func:`register_solver`.
REGISTRY: Dict[str, Type[Solver]] = {}


def register_solver(
    cls: Optional[Type[Solver]] = None,
    *,
    name: Optional[str] = None,
) -> Callable[[Type[Solver]], Type[Solver]]:
    """Decorator: register ``cls`` in :data:`REGISTRY` under ``cls.name``.

    Usage::

        @register_solver
        class MySolver(Solver):
            name = "my-solver"
            ...

    Or with an explicit override::

        @register_solver(name="my-solver-v2")
        class MySolver(Solver):
            ...
    """

    def _register(klass: Type[Solver]) -> Type[Solver]:
        key = name or klass.name
        if not key:
            raise ValueError(
                f"register_solver: {klass.__name__} has no 'name' attribute "
                "and no override was given"
            )
        if key in REGISTRY and REGISTRY[key] is not klass:
            raise ValueError(
                f"register_solver: name '{key}' is already registered by "
                f"{REGISTRY[key].__name__}"
            )
        klass.name = key
        REGISTRY[key] = klass
        return klass

    if cls is not None:
        return _register(cls)  # type: ignore[return-value]
    return _register


def get_solver(name: str) -> Solver:
    """Instantiate the registered solver named ``name``."""
    if name not in REGISTRY:
        known = ", ".join(sorted(REGISTRY)) or "(none registered)"
        raise KeyError(f"Unknown solver '{name}'.  Registered: {known}")
    return REGISTRY[name]()


def list_solvers() -> Iterable[str]:
    """Iterate over registered solver names in alphabetical order."""
    return sorted(REGISTRY)
