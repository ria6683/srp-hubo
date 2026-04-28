"""``srp-hubo-lint`` — validate an SRP-HUBO instance or result JSON file.

Usage
-----

::

    python -m srp_hubo.cli.lint path/to/instance.json
    python -m srp_hubo.cli.lint --kind result path/to/result.json
    python -m srp_hubo.cli.lint --kind auto path/to/file.json
    python -m srp_hubo.cli.lint --dump-schema instance

``--kind auto`` (the default) inspects the top-level keys to guess whether
the file is an instance or a result certificate.  Pass ``--kind instance``
or ``--kind result`` to force.

Exit codes: 0 on valid, 1 on schema failure, 2 on usage error, 3 on
semantic failure (e.g. dimension mismatch between ``n_assets`` and
``len(prices)``).

The validator depends only on :mod:`jsonschema` (listed in
``requirements.txt``).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, Iterable, Optional, Tuple

try:
    import jsonschema
except ImportError as exc:  # pragma: no cover - hard dependency
    raise SystemExit(
        "srp-hubo-lint requires the 'jsonschema' package. "
        "Install it with `pip install jsonschema`."
    ) from exc


SCHEMA_DIR = pathlib.Path(__file__).resolve().parent.parent / "schemas"

_KINDS = {"instance", "result"}


def _load_schema(kind: str) -> Dict[str, Any]:
    if kind not in _KINDS:
        raise ValueError(f"unknown kind '{kind}'; expected one of {_KINDS}")
    path = SCHEMA_DIR / f"{kind}.schema.json"
    with path.open() as f:
        return json.load(f)


def _guess_kind(payload: Dict[str, Any]) -> str:
    """Best-effort: inspect top-level keys to tell instance from result."""
    if "mu" in payload and "sigma" in payload and "budget" in payload:
        return "instance"
    if "solver" in payload and "x" in payload and "f_lambda" in payload:
        return "result"
    raise ValueError(
        "cannot auto-detect kind; pass --kind {instance,result} explicitly"
    )


# ---------------------------------------------------------------------------
# Semantic (cross-field) checks that a pure JSON schema can't express.
# ---------------------------------------------------------------------------

def _semantic_checks_instance(payload: Dict[str, Any]) -> Iterable[str]:
    na = int(payload["n_assets"])
    b = int(payload["bits_per_asset"])
    nq = int(payload["n_qubits"])
    if nq != na * b:
        yield (f"n_qubits ({nq}) != n_assets * bits_per_asset "
               f"({na} * {b} = {na * b})")

    expected_max = (1 << b) - 1
    if int(payload["max_shares"]) != expected_max:
        yield (f"max_shares ({payload['max_shares']}) != 2**bits_per_asset - 1 "
               f"({expected_max})")

    if len(payload["prices"]) != na:
        yield f"len(prices)={len(payload['prices'])} != n_assets={na}"
    if len(payload["mu"]) != na:
        yield f"len(mu)={len(payload['mu'])} != n_assets={na}"

    sigma = payload["sigma"]
    if len(sigma) != na or any(len(row) != na for row in sigma):
        yield f"sigma has shape != ({na}, {na})"

    tickers = payload.get("tickers")
    if tickers is not None and len(tickers) != na:
        yield f"len(tickers)={len(tickers)} != n_assets={na}"


def _semantic_checks_result(payload: Dict[str, Any]) -> Iterable[str]:
    x = payload["x"]
    util = payload["budget_utilisation"]
    ok = payload["budget_ok"]
    claimed_ok = 0.95 <= float(util) <= 1.05
    if bool(ok) != claimed_ok:
        yield (f"budget_ok={ok} disagrees with utilisation={util:.4f} "
               f"(band [0.95, 1.05])")
    if any((not isinstance(xi, int)) or xi < 0 for xi in x):
        yield "x contains negative or non-integer entries"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def _best_validator():
    """Return the newest JSON-Schema validator class available.

    jsonschema < 4 ships Draft7 as the newest.  jsonschema >= 4 adds
    Draft202012 (and Draft201909).  We prefer the newest available so the
    validator keeps up with the schema files if users pin jsonschema >= 4.
    """
    for name in ("Draft202012Validator", "Draft201909Validator",
                 "Draft7Validator", "Draft6Validator", "Draft4Validator"):
        cls = getattr(jsonschema, name, None)
        if cls is not None:
            return cls
    raise RuntimeError("jsonschema has no Draft*Validator classes")  # pragma: no cover


def validate_payload(payload: Dict[str, Any], kind: str) -> Tuple[bool, str]:
    """Run schema + semantic validation. Returns (ok, message)."""
    schema = _load_schema(kind)
    Validator = _best_validator()
    validator = Validator(schema)
    errors = sorted(validator.iter_errors(payload), key=lambda e: list(e.path))
    if errors:
        lines = ["Schema errors:"]
        for e in errors:
            loc = "/".join(str(p) for p in e.absolute_path) or "<root>"
            lines.append(f"  - {loc}: {e.message}")
        return False, "\n".join(lines)

    semantic = (_semantic_checks_instance if kind == "instance"
                else _semantic_checks_result)
    semantic_errors = list(semantic(payload))
    if semantic_errors:
        return False, "Semantic errors:\n" + "\n".join(
            f"  - {m}" for m in semantic_errors
        )

    return True, f"OK — valid {kind} payload"


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="srp-hubo-lint",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("path", nargs="?",
                        help="JSON file to validate (omit with --dump-schema)")
    parser.add_argument("--kind", choices=("instance", "result", "auto"),
                        default="auto",
                        help="Force instance or result schema; 'auto' (default) "
                             "inspects top-level keys.")
    parser.add_argument("--dump-schema",
                        choices=sorted(_KINDS),
                        help="Print the schema for {instance,result} and exit.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.dump_schema:
        json.dump(_load_schema(args.dump_schema), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0

    if args.path is None:
        parser.print_usage(sys.stderr)
        return 2

    path = pathlib.Path(args.path)
    if not path.is_file():
        print(f"srp-hubo-lint: file not found: {path}", file=sys.stderr)
        return 2

    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        print(f"srp-hubo-lint: {path}: invalid JSON ({exc})", file=sys.stderr)
        return 1

    kind = args.kind
    if kind == "auto":
        try:
            kind = _guess_kind(payload)
        except ValueError as exc:
            print(f"srp-hubo-lint: {path}: {exc}", file=sys.stderr)
            return 2

    ok, msg = validate_payload(payload, kind)
    print(msg, file=sys.stdout if ok else sys.stderr)
    return 0 if ok else (1 if msg.startswith("Schema") else 3)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
