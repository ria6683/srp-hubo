"""``srp-hubo-check`` — run the conformance harness on a registered solver.

Usage
-----

::

    python -m srp_hubo.cli.check bals
    python -m srp_hubo.cli.check sa --lambda 2.0 --no-determinism
    python -m srp_hubo.cli.check --list

Exit codes: 0 if the report is conformant, 1 if any check fails, 2 on
usage error.
"""
from __future__ import annotations

import argparse
import sys
from typing import Iterable, Optional

from .. import list_solvers
from ..conformance import check_solver


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="srp-hubo-check",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("solver", nargs="?",
                        help="Name of a registered solver (see --list).")
    parser.add_argument("--list", action="store_true",
                        help="List registered solvers and exit.")
    parser.add_argument("--lambda", dest="lam", type=float, default=1.0,
                        help="Budget-penalty multiplier (default 1.0).")
    parser.add_argument("--seed", type=int, default=20260418)
    parser.add_argument("--no-determinism", action="store_true",
                        help="Skip the fixed-seed determinism check.")
    parser.add_argument("--no-scale-invariance", action="store_true",
                        help="Skip the gap scale-invariance check.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    # Importing the solvers package populates the registry.
    from .. import solvers  # noqa: F401

    if args.list:
        for name in list_solvers():
            print(name)
        return 0

    if not args.solver:
        parser.print_usage(sys.stderr)
        return 2

    report = check_solver(
        args.solver,
        lam=args.lam,
        seed=args.seed,
        check_determinism=not args.no_determinism,
        check_scale_invariance=not args.no_scale_invariance,
    )
    sys.stdout.write(report.summary())
    return 0 if report.passed else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
