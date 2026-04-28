"""Solver plugin API + built-in adapters.

Importing this package populates the solver registry with the built-in
solvers wrapped from the legacy ``src/*.py`` modules.  Third-party solvers
should be registered via ``srp_hubo.register_solver`` from a user module.
"""
from __future__ import annotations

from .base import (  # noqa: F401
    REGISTRY,
    Solver,
    SolverResult,
    get_solver,
    list_solvers,
    register_solver,
)

# Side-effect import: registers built-in adapters under canonical names.
from . import builtin  # noqa: F401

__all__ = [
    "REGISTRY",
    "Solver",
    "SolverResult",
    "register_solver",
    "get_solver",
    "list_solvers",
]
