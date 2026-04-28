"""Tests for the JSON schemas shipped under ``srp_hubo/schemas/``.

We validate three things:

1. Each schema is a syntactically valid JSON Schema (Draft 2020-12).
2. A minimal valid payload passes ``srp-hubo-lint``.
3. Deliberately malformed payloads trip at least one schema or semantic
   error.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from ..cli.lint import _load_schema, validate_payload


def _valid_instance_payload():
    na = 3
    b = 1
    return {
        "schema_version": "1.0",
        "id": "unit_test_instance",
        "n_assets": na,
        "n_qubits": na * b,
        "bits_per_asset": b,
        "max_shares": (1 << b) - 1,
        "tickers": ["A", "B", "C"],
        "prices": [1.0, 2.0, 3.0],
        "mu": [0.1, 0.05, 0.08],
        "sigma": [[0.01, 0.0, 0.0],
                  [0.0, 0.01, 0.0],
                  [0.0, 0.0, 0.01]],
        "coskew": np.zeros((na, na, na)).tolist(),
        "cokurt": np.zeros((na, na, na, na)).tolist(),
        "budget": 2.0,
        "risk_aversion": 1.0,
        "skew_pref": 0.0,
        "kurt_aversion": 0.0,
        "seed": 123,
    }


def _valid_result_payload():
    return {
        "schema_version": "1.0",
        "solver": "bals",
        "instance_id": "unit_test_instance",
        "lambda": 1.0,
        "x": [1, 0, 1],
        "f_lambda": -0.17,
        "runtime_s": 0.04,
        "budget_utilisation": 1.0,
        "budget_ok": True,
    }


# ---- schema-validity (jsonschema will raise on ill-formed schemas) --------

def _Validator():
    import jsonschema
    for name in ("Draft202012Validator", "Draft201909Validator",
                 "Draft7Validator"):
        cls = getattr(jsonschema, name, None)
        if cls is not None:
            return cls
    raise RuntimeError("jsonschema has no Draft*Validator classes")


def test_instance_schema_loads():
    schema = _load_schema("instance")
    _Validator().check_schema(schema)


def test_result_schema_loads():
    schema = _load_schema("result")
    _Validator().check_schema(schema)


# ---- valid payloads ------------------------------------------------------

def test_valid_instance_passes():
    ok, msg = validate_payload(_valid_instance_payload(), "instance")
    assert ok, msg


def test_valid_result_passes():
    ok, msg = validate_payload(_valid_result_payload(), "result")
    assert ok, msg


# ---- invalid payloads ----------------------------------------------------

def test_instance_rejects_wrong_prices_length():
    p = _valid_instance_payload()
    p["prices"] = [1.0, 2.0]  # too short
    ok, msg = validate_payload(p, "instance")
    assert not ok
    assert "prices" in msg


def test_instance_rejects_wrong_nqubits():
    p = _valid_instance_payload()
    p["n_qubits"] = 99  # inconsistent with n_assets * bits_per_asset
    ok, msg = validate_payload(p, "instance")
    assert not ok


def test_result_rejects_budget_mismatch():
    p = _valid_result_payload()
    p["budget_ok"] = True
    p["budget_utilisation"] = 3.0  # outside the [0.95, 1.05] band
    ok, msg = validate_payload(p, "result")
    assert not ok
    assert "budget" in msg.lower()


def test_result_rejects_negative_x():
    p = _valid_result_payload()
    p["x"] = [1, -1, 1]
    ok, msg = validate_payload(p, "result")
    assert not ok
