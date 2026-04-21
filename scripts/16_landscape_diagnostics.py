"""Stage 16: QAOA landscape diagnostics (EXP-B).

Computes, per instance:
  * QFI eigenvalues and condition number at p=1 for each of
    {vanilla, BALS-warm}.
  * Parameter concentration (std of argmin gamma / beta across 16 random
    COBYLA restarts) for the same variants.

    python scripts/16_landscape_diagnostics.py \
        --instances data/instances.pkl \
        --out       results/landscape.csv

Output columns: instance_id, n_qubits, variant, qfi_eig_max, qfi_eig_min,
qfi_cond, qfi_rank_flat_frac, gamma_std, beta_std, runtime_s.
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import pickle
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.bals import run_bals
from src.instances import Instance
from src.landscape import (
    parameter_concentration, quantum_fisher_information,
)
from src.objective import choose_lambda, share_to_bits
from src.qaoa import _plus_state, _warm_start_state, _warm_start_from_bits

LOGGER = logging.getLogger("landscape")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="data/instances.pkl")
    ap.add_argument("--out", default="results/landscape.csv")
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--variants", nargs="+",
                    default=["vanilla", "warmstart", "bals_warm"])
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s %(message)s",
    )

    with open(args.instances, "rb") as fh:
        instances = pickle.load(fh)
    if args.subset:
        instances = instances[: args.subset]

    rows: list[dict] = []
    t_start = time.time()
    for i, inst in enumerate(instances, 1):
        lam = choose_lambda(inst)
        for variant in args.variants:
            t0 = time.time()
            n = inst.n_qubits
            if variant == "vanilla":
                init = _plus_state(n)
            elif variant == "warmstart":
                init = _warm_start_state(inst, lam)
            elif variant == "bals_warm":
                bals = run_bals(inst, lam)
                init = _warm_start_from_bits(share_to_bits(bals.x, inst))
            else:
                raise ValueError(variant)

            QFI, eigs = quantum_fisher_information(inst, lam, init_state=init)
            eig_max = float(eigs[-1])
            eig_min = float(max(eigs[0], 0.0))
            cond = eig_max / eig_min if eig_min > 1e-14 else float("inf")
            # "flat rank" = fraction of eigenvalues below 1% of the max
            flat_frac = float((eigs < 0.01 * eig_max).mean())

            pc = parameter_concentration(inst, lam, variant=variant,
                                          n_restarts=16)

            rows.append({
                "instance_id": inst.id,
                "n_qubits": inst.n_qubits,
                "n_assets": inst.n_assets,
                "bits_per_asset": inst.bits_per_asset,
                "variant": variant,
                "qfi_eig_max": eig_max,
                "qfi_eig_min": eig_min,
                "qfi_cond": cond if cond != float("inf") else 1e18,
                "qfi_rank_flat_frac": flat_frac,
                "gamma_std": pc.gamma_std,
                "beta_std": pc.beta_std,
                "gamma_range_span": pc.gamma_range[1] - pc.gamma_range[0],
                "beta_range_span": pc.beta_range[1] - pc.beta_range[0],
                "runtime_s": time.time() - t0,
            })
        print(f"[{i}/{len(instances)}] {inst.id}: "
              f"{len(args.variants)} variants "
              f"({time.time()-t_start:.1f}s cumulative)")

    df = pd.DataFrame(rows)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out} in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
