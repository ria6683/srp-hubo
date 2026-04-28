"""SRP-HUBO reference library.

Phase-4 library refactor of the TQE revision (R1-M3).  This subpackage is a
thin, stable facade over the legacy flat ``src/*.py`` modules.  The goal is
*not* to rewrite any of the experimental code: every script under
``code/scripts/`` keeps importing from the old module paths (e.g. ``from
src.bals import run_bals``).  Instead, ``srp_hubo`` layers four things on top:

    1. A small public re-export of the load-bearing types and functions
       (``Instance``, ``penalised_objective``, ``normalised_gap`` ...).
    2. A solver plugin API (``srp_hubo.solvers.base.Solver``) with a
       ``register_solver`` hook and a registry populated by adapters around
       the existing solvers in ``src/*.py``.
    3. A conformance harness (``srp_hubo.conformance.check_solver``) that
       third-party solvers can use to demonstrate SRP-HUBO compliance.
    4. JSON schemas + a ``srp-hubo-lint`` CLI for instance files and result
       certificates.

This split addresses reviewer items J1, J2, J3, J5, J8, J9 of the Phase-4
issue matrix.
"""
from __future__ import annotations

# Re-export the load-bearing pieces from the legacy flat modules so third
# parties only need ``import srp_hubo``.
from ..instances import Instance  # type: ignore
from ..objective import (  # type: ignore
    LAMBDA_LADDER,
    budget_residual,
    choose_lambda,
    decode_shares,
    evaluate_bits,
    normalised_gap,
    penalised_objective,
    penalty_term,
    raw_objective,
    share_to_bits,
)

from .solvers.base import (
    REGISTRY,
    Solver,
    SolverResult,
    get_solver,
    list_solvers,
    register_solver,
)
from .conformance import ConformanceReport, check_solver

__all__ = [
    # instance + objective
    "Instance",
    "raw_objective",
    "penalised_objective",
    "penalty_term",
    "budget_residual",
    "normalised_gap",
    "decode_shares",
    "share_to_bits",
    "evaluate_bits",
    "choose_lambda",
    "LAMBDA_LADDER",
    # solver plugin API
    "Solver",
    "SolverResult",
    "register_solver",
    "get_solver",
    "list_solvers",
    "REGISTRY",
    # conformance
    "check_solver",
    "ConformanceReport",
]

__version__ = "2.0.0"
