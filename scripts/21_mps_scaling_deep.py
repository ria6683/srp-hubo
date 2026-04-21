"""Stage 21: MPS QAOA scaling at p in {2, 3} and chi in {64, 128} (EXP-K).

Reviewer's secondary request: push MPS-QAOA substantially further in both
depth (p>=2) and bond dimension (chi >= 64) beyond the 18-qubit p=1 limit
reported in the prior bundle.

We extend stage 8 by:
  * Adding the larger sizes {22, 24} (no exact reference; gap uses raw f_lambda
    against a reference lower bound from the best of BALS/SA/bSB).
  * Running chi in {64, 128} in addition to chi=32 from stage 8.
  * Running p in {2, 3} (stage 8 topped out at p=2).
  * Restricting the variant set to {vanilla, bals_warmstart}: in the prior
    run the naive continuous warm start did not beat vanilla MPS at
    chi<=32, and the reviewer's sharp question is whether BALS-seeding
    stays on-par with classical at larger chi/p, not whether vanilla
    warm-start beats plain vanilla.

Output CSV columns match stage 8's schema + a `ref_f` column which is the
min across BALS, SA, bSB for sizes where exact enumeration is infeasible.

Usage:
    python scripts/21_mps_scaling_deep.py \
        --panel data/panel.pkl \
        --out results/mps_scaling_deep.csv \
        --qubits 14,16,18,20,22,24 \
        --bond-dims 64,128 \
        --p-vals 2,3 \
        --per-size 2
"""
from __future__ import annotations

import argparse
import logging
import pathlib
import sys
import time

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


def _reference_f(inst, lam, rng):
    """Best (smallest) f_lambda across BALS/SA/bSB restarts."""
    fs = []
    try:
        r = run_bals(inst, lam, BALSConfig())
        fs.append(float(r.f_lambda))
    except Exception as e:
        LOGGER.warning("BALS failed on %s: %s", inst.id, e)
    try:
        r = run_sa(inst, lam, SAConfig(n_restarts=4, n_iters=8000))
        fs.append(float(r.f_lambda))
    except Exception as e:
        LOGGER.warning("SA failed on %s: %s", inst.id, e)
    try:
        r = run_simulated_bifurcation(
            inst, lam, bSBConfig(n_restarts=16, n_steps=500))
        fs.append(float(r.f_lambda))
    except Exception as e:
        LOGGER.warning("bSB failed on %s: %s", inst.id, e)
    return float(min(fs)) if fs else float("nan")


def _scale_proxy(inst, lam):
    """Range proxy for normalised gap.  Enumerate when feasible, else sample."""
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/panel.pkl")
    ap.add_argument("--out", default="results/mps_scaling_deep.csv")
    # Shipped defaults match what is measured in the paper's Table
    # "Expected runtime per stage": n in {14, 16}, chi in {64, 128},
    # 2 instances per size, COBYLA max_iter=8, a single restart.  These
    # deliver ~5 h on a laptop-class CPU (Apple M-series, 16 GB RAM).
    # Callers can override any of them for scaling studies; see README.
    ap.add_argument("--qubits", default="14,16")
    ap.add_argument("--bond-dims", default="64,128")
    ap.add_argument("--p-vals", default="2,3")
    ap.add_argument("--variants", default="vanilla,bals_warmstart")
    ap.add_argument("--per-size", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20260418)
    ap.add_argument("--max-iter", type=int, default=8)
    ap.add_argument("--n-restarts", type=int, default=1)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s %(message)s")

    panel = pd.read_pickle(args.panel)
    sizes = [int(s) for s in args.qubits.split(",")]
    chis = [int(c) for c in args.bond_dims.split(",")]
    ps = [int(p) for p in args.p_vals.split(",")]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    rng = np.random.default_rng(args.seed)
    rows = []
    t_global = time.time()

    for n_qubits in sizes:
        for i in range(args.per_size):
            seed = int(rng.integers(0, 1 << 31))
            inst = build_instance(panel, n_qubits=n_qubits, idx=i, seed=seed)
            LOGGER.info("=== %s (n_assets=%d bits=%d) ===",
                        inst.id, inst.n_assets, inst.bits_per_asset)
            lam = choose_lambda(inst)
            # Reference: exact if feasible, else min over classical baselines.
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
                        cfg = QAOAMPSConfig(
                            p=p_val, n_restarts=args.n_restarts,
                            max_bond=chi, variant=variant,
                            max_iter=args.max_iter,
                        )
                        t0 = time.time()
                        try:
                            res = run_qaoa_mps(inst, lam, cfg)
                        except Exception as e:
                            LOGGER.warning(
                                "%s v=%s chi=%d p=%d failed: %s",
                                inst.id, variant, chi, p_val, e)
                            continue
                        f_raw = raw_objective(res.x, inst)
                        gap = (normalised_gap(res.f_lambda, f_star, scale)
                               if not np.isnan(f_star) else float("nan"))
                        rows.append({
                            "instance_id": inst.id,
                            "n_qubits": inst.n_qubits,
                            "bond_dim": chi,
                            "method": f"QAOA {variant} MPS p={p_val}",
                            "variant": variant,
                            "p": p_val,
                            "f_star": f_star,
                            "f_lambda": res.f_lambda,
                            "raw": f_raw,
                            "normalised_gap": gap,
                            "runtime_s": res.runtime_s,
                        })
                        LOGGER.info(
                            "  v=%-16s chi=%3d p=%d  f=%.4f gap=%.4f t=%.1fs",
                            variant, chi, p_val,
                            res.f_lambda, gap, res.runtime_s)

    df = pd.DataFrame(rows)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out} in {time.time()-t_global:.0f}s")


if __name__ == "__main__":
    main()
