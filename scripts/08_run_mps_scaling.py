"""Stage 8: MPS QAOA scaling to 14-20 qubits.

Generates a small set of additional instances at n_qubits in {14, 16, 18, 20}
and runs MPS-backed QAOA at chi in {16, 32} for vanilla, warm-start, and
BALS-warm-start variants.  Outputs a CSV consumed by stage 6 to produce the
scaling figure the reviewer requested.

Because MPS QAOA is the tightest compute budget in the pipeline, this stage
accepts a `--per-size` knob so the user can dial the breadth up or down.

Output CSV columns:
  instance_id, n_qubits, bond_dim, method, p, f_star, f_lambda, raw,
  normalised_gap, runtime_s
"""
from __future__ import annotations

import argparse
import logging
import pathlib
import pickle
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.exact import enumerate_objective
from src.instances import build_instance
from src.objective import (LAMBDA_LADDER, choose_lambda, normalised_gap,
                            raw_objective)
from src.qaoa_mps import run_qaoa_mps, QAOAMPSConfig


LOGGER = logging.getLogger("mps_scaling")


def _obj_range(inst, lam):
    """Approximate per-instance objective range by sampling."""
    # Cheap proxy: run exact if n<=18, else stochastic sample.
    if inst.n_qubits <= 18:
        _f_star, _x, stats = enumerate_objective(inst, lam, return_stats=True)
        return float(stats.get("range", 1.0))
    # Coarse stochastic proxy at larger n: sample 8000 integer points.
    from src.objective import penalised_objective, decode_shares
    rng = np.random.default_rng(1234 ^ hash(inst.id) & 0xFFFFFFFF)
    vals = []
    for _ in range(4096):
        bits = rng.integers(0, 2, size=inst.n_qubits)
        x = decode_shares(bits, inst)
        vals.append(penalised_objective(x, inst, lam))
    return float(max(vals) - min(vals))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--panel", default="data/panel.pkl")
    p.add_argument("--out", default="results/mps_scaling.csv")
    p.add_argument("--qubits", default="14,16,18,20",
                   help="comma-separated qubit sizes to run")
    p.add_argument("--per-size", type=int, default=3)
    p.add_argument("--bond-dims", default="16,32")
    p.add_argument("--p-max", type=int, default=2)
    p.add_argument("--variants", default="vanilla,warmstart,bals_warmstart")
    p.add_argument("--seed", type=int, default=20260418)
    p.add_argument("--max-iter", type=int, default=12)
    p.add_argument("--n-restarts", type=int, default=2)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s %(message)s")

    panel = pd.read_pickle(args.panel)
    sizes = [int(s) for s in args.qubits.split(",")]
    chis = [int(c) for c in args.bond_dims.split(",")]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    rng = np.random.default_rng(args.seed)
    rows = []
    for n_qubits in sizes:
        for i in range(args.per_size):
            seed = int(rng.integers(0, 1 << 31))
            inst = build_instance(panel, n_qubits=n_qubits, idx=i, seed=seed)
            LOGGER.info("built %s (n_assets=%d bits=%d)",
                        inst.id, inst.n_assets, inst.bits_per_asset)
            lam = choose_lambda(inst)
            if inst.n_qubits <= 18:
                f_star, _x_star, _stats = enumerate_objective(
                    inst, lam, return_stats=True)
            else:
                f_star = float("nan")  # no exact reference at n >= 20
            scale = _obj_range(inst, lam)
            for p_val in range(1, args.p_max + 1):
                for chi in chis:
                    for variant in variants:
                        cfg = QAOAMPSConfig(
                            p=p_val, n_restarts=args.n_restarts,
                            max_bond=chi, variant=variant,
                            max_iter=args.max_iter,
                        )
                        try:
                            res = run_qaoa_mps(inst, lam, cfg)
                        except Exception as e:
                            LOGGER.warning("%s variant=%s chi=%d p=%d failed: %s",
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
                        LOGGER.info("%s  v=%s  chi=%d  p=%d  f=%.4f  gap=%.4f  t=%.1fs",
                                    inst.id, variant, chi, p_val,
                                    res.f_lambda, gap, res.runtime_s)

    df = pd.DataFrame(rows)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
