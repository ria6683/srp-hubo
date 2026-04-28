"""Stage 21: MPS QAOA scaling (EXP-K).

Phase-3 update: a single ``--scale`` flag picks one of three named presets
that trade wall-clock against statistical resolution.  Everything else in
the v1 interface still works --- individual flags override the preset.

Presets:

    --scale v1
        Reproduces the v1 submission exactly: n in {14,16}, chi in {64,128},
        p in {2,3}, 2 instances/size, max_iter=8, 1 restart.
        Expected wall-clock: ~5 h on Apple M-series (serial).

    --scale option-b   (DEFAULT for Phase-3)
        Reviewer-responsive compromise: n in {14,16,18}, chi in {64,128},
        p in {2,3}, 4 instances/size, max_iter=50, 1 restart.
        Expected wall-clock: ~12-16 h on Apple M-series with --n-jobs=6
        (parallel over cells).

    --scale option-a
        Reviewer-requested full-fat: n in {14,16,18}, chi in {64,128},
        p in {2,3}, 8 instances/size, max_iter=100, 1 restart.
        Expected wall-clock: ~40-55 h on Apple M-series with --n-jobs=6.

    --scale smoke
        Minimal sanity-check: n=14, chi=64, p=2, 1 instance, max_iter=5.
        Expected wall-clock: ~90 s.

Parallelism:
    ``--n-jobs N`` dispatches (instance, p, chi, variant) cells across N
    worker processes via ``concurrent.futures.ProcessPoolExecutor``.
    Pass 1 to force sequential execution (useful for debugging).  The
    reference/scale computations per instance (exact enumerate + scale
    proxy) run once per instance in the driver before cells are shipped
    to workers, so there is no redundant work.

Usage:
    python scripts/21_mps_scaling_deep.py --scale option-b --n-jobs 6
    python scripts/21_mps_scaling_deep.py --scale option-a --n-jobs 6
    python scripts/21_mps_scaling_deep.py --qubits 14,16,18 --max-iter 75 \
        --per-size 6   # custom mid-point
"""
from __future__ import annotations

import argparse
import concurrent.futures
import logging
import pathlib
import sys
import time
from dataclasses import dataclass
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.bals import run_bals, BALSConfig
from src.exact import enumerate_objective
from src.instances import build_instance
from src.objective import (choose_lambda, normalised_gap,
                            penalised_objective, raw_objective)
from src.qaoa_mps import run_qaoa_mps, QAOAMPSConfig
from src.sa import run_sa, SAConfig
from src.sbif import run_simulated_bifurcation, bSBConfig


LOGGER = logging.getLogger("mps_deep")


# ---------------------------------------------------------------------------
# Scale presets
# ---------------------------------------------------------------------------

SCALE_PRESETS: dict[str, dict[str, Any]] = {
    "v1": dict(
        qubits="14,16", bond_dims="64,128", p_vals="2,3",
        per_size=2, max_iter=8, n_restarts=1,
    ),
    "option-b": dict(
        qubits="14,16,18", bond_dims="64,128", p_vals="2,3",
        per_size=4, max_iter=50, n_restarts=1,
    ),
    "option-a": dict(
        qubits="14,16,18", bond_dims="64,128", p_vals="2,3",
        per_size=8, max_iter=100, n_restarts=1,
    ),
    "smoke": dict(
        qubits="14", bond_dims="64", p_vals="2",
        per_size=1, max_iter=5, n_restarts=1,
    ),
}


# ---------------------------------------------------------------------------
# Per-cell worker
# ---------------------------------------------------------------------------

@dataclass
class MPSCell:
    instance_key: int               # position in the panel (for logging)
    inst: Any                       # Instance object (picklable)
    lam: float
    f_star: float
    scale: float
    variant: str
    p_val: int
    chi: int
    max_iter: int
    n_restarts: int


def _run_cell(cell: MPSCell) -> dict | None:
    cfg = QAOAMPSConfig(
        p=cell.p_val, n_restarts=cell.n_restarts,
        max_bond=cell.chi, variant=cell.variant,
        max_iter=cell.max_iter,
    )
    try:
        res = run_qaoa_mps(cell.inst, cell.lam, cfg)
    except Exception as e:  # noqa: BLE001
        LOGGER.warning("cell %s v=%s chi=%d p=%d failed: %s",
                       cell.inst.id, cell.variant, cell.chi, cell.p_val, e)
        return None
    f_raw = raw_objective(res.x, cell.inst)
    gap = (normalised_gap(res.f_lambda, cell.f_star, cell.scale)
           if not np.isnan(cell.f_star) else float("nan"))
    return {
        "instance_id": cell.inst.id,
        "n_qubits": cell.inst.n_qubits,
        "bond_dim": cell.chi,
        "method": f"QAOA {cell.variant} MPS p={cell.p_val}",
        "variant": cell.variant,
        "p": cell.p_val,
        "f_star": cell.f_star,
        "f_lambda": res.f_lambda,
        "raw": f_raw,
        "normalised_gap": gap,
        "runtime_s": res.runtime_s,
        "max_iter": cell.max_iter,
    }


# ---------------------------------------------------------------------------
# Reference & scale helpers (kept per-instance, run serial in driver)
# ---------------------------------------------------------------------------

def _reference_f(inst, lam, rng):
    fs = []
    for solver_name, callable_ in [
        ("BALS", lambda: run_bals(inst, lam, BALSConfig())),
        ("SA", lambda: run_sa(inst, lam, SAConfig(n_restarts=4, n_iters=8000))),
        ("bSB", lambda: run_simulated_bifurcation(
            inst, lam, bSBConfig(n_restarts=16, n_steps=500))),
    ]:
        try:
            r = callable_()
            fs.append(float(r.f_lambda))
        except Exception as e:
            LOGGER.warning("%s failed on %s: %s", solver_name, inst.id, e)
    return float(min(fs)) if fs else float("nan")


def _scale_proxy(inst, lam):
    if inst.n_qubits <= 20:
        try:
            _f, _x, stats = enumerate_objective(inst, lam, return_stats=True)
            return float(stats.get("range", 1.0))
        except Exception:
            pass
    from src.objective import decode_shares
    rng = np.random.default_rng(1234 ^ (hash(inst.id) & 0xFFFFFFFF))
    vals = []
    for _ in range(4096):
        bits = rng.integers(0, 2, size=inst.n_qubits)
        x = decode_shares(bits, inst)
        vals.append(penalised_objective(x, inst, lam))
    return float(max(vals) - min(vals))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/panel.pkl")
    ap.add_argument("--out", default="results/mps_scaling_deep.csv")
    ap.add_argument("--scale", choices=list(SCALE_PRESETS),
                    default="option-b",
                    help="Preset bundle; individual flags override.")
    ap.add_argument("--qubits", default=None)
    ap.add_argument("--bond-dims", default=None)
    ap.add_argument("--p-vals", default=None)
    ap.add_argument("--variants", default="vanilla,bals_warmstart")
    ap.add_argument("--per-size", type=int, default=None)
    ap.add_argument("--max-iter", type=int, default=None)
    ap.add_argument("--n-restarts", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20260418)
    ap.add_argument("--n-jobs", type=int, default=1,
                    help=("Parallel workers over (inst, p, chi, variant) "
                          "cells.  Pass 1 for sequential."))
    ap.add_argument("--checkpoint-every", type=int, default=16,
                    help="Flush partial CSV every N completed cells.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s %(message)s")

    # Apply scale preset with overrides
    preset = SCALE_PRESETS[args.scale]
    def pick(name):  # noqa: E306
        val = getattr(args, name.replace("-", "_"))
        return val if val is not None else preset[name.replace("-", "_")]

    qubits = [int(s) for s in pick("qubits").split(",")]
    chis = [int(c) for c in pick("bond_dims").split(",")]
    ps = [int(p) for p in pick("p_vals").split(",")]
    per_size = pick("per_size")
    max_iter = pick("max_iter")
    n_restarts = pick("n_restarts")
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    LOGGER.info("Scale preset: %s", args.scale)
    LOGGER.info("  qubits=%s chis=%s ps=%s variants=%s per_size=%d "
                "max_iter=%d n_restarts=%d",
                qubits, chis, ps, variants, per_size, max_iter, n_restarts)

    panel = pd.read_pickle(args.panel)
    rng = np.random.default_rng(args.seed)

    # Build the cell list.  Reference/scale are computed once per instance.
    cells: list[MPSCell] = []
    t_ref = time.time()
    for n_qubits in qubits:
        for i in range(per_size):
            seed = int(rng.integers(0, 1 << 31))
            inst = build_instance(panel, n_qubits=n_qubits, idx=i, seed=seed)
            LOGGER.info("=== %s (n_assets=%d bits=%d) ===",
                        inst.id, inst.n_assets, inst.bits_per_asset)
            lam = choose_lambda(inst)
            if inst.n_qubits <= 20:
                try:
                    f_star, _x, _stats = enumerate_objective(
                        inst, lam, return_stats=True)
                except Exception as e:
                    LOGGER.warning("enumerate failed for %s: %s", inst.id, e)
                    f_star = _reference_f(inst, lam, rng)
            else:
                f_star = _reference_f(inst, lam, rng)
            scale = _scale_proxy(inst, lam)
            LOGGER.info("ref f=%.4f scale=%.4f", f_star, scale)
            for p_val in ps:
                for chi in chis:
                    for variant in variants:
                        cells.append(MPSCell(
                            instance_key=len(cells),
                            inst=inst, lam=lam, f_star=f_star, scale=scale,
                            variant=variant, p_val=p_val, chi=chi,
                            max_iter=max_iter, n_restarts=n_restarts,
                        ))
    LOGGER.info("built %d cells (ref + scale took %.1fs)",
                len(cells), time.time() - t_ref)

    # Dispatch (parallel or sequential)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    t_global = time.time()

    def _flush():
        pd.DataFrame(rows).to_csv(out, index=False)

    if args.n_jobs <= 1:
        for k, cell in enumerate(cells, 1):
            row = _run_cell(cell)
            if row:
                rows.append(row)
                LOGGER.info(
                    "  [%d/%d] %s v=%-16s chi=%3d p=%d  gap=%.4f t=%.1fs",
                    k, len(cells), cell.inst.id, cell.variant,
                    cell.chi, cell.p_val,
                    row["normalised_gap"], row["runtime_s"])
            if k % args.checkpoint_every == 0:
                _flush()
    else:
        with concurrent.futures.ProcessPoolExecutor(
                max_workers=args.n_jobs) as pool:
            futures = {pool.submit(_run_cell, cell): cell for cell in cells}
            for k, fut in enumerate(
                    concurrent.futures.as_completed(futures), 1):
                cell = futures[fut]
                row = fut.result()
                if row:
                    rows.append(row)
                    LOGGER.info(
                        "  [%d/%d] %s v=%-16s chi=%3d p=%d  gap=%.4f "
                        "t=%.1fs",
                        k, len(cells), cell.inst.id, cell.variant,
                        cell.chi, cell.p_val,
                        row["normalised_gap"], row["runtime_s"])
                if k % args.checkpoint_every == 0:
                    _flush()

    _flush()
    print(f"Wrote {len(rows)} rows to {out} in "
          f"{time.time() - t_global:.0f}s wall-clock "
          f"(n_jobs={args.n_jobs}, scale={args.scale})")


if __name__ == "__main__":
    main()
