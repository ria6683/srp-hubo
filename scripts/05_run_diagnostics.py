"""Stage 5: per-instance lambda sweep + gap diagnostics."""
from __future__ import annotations

import argparse
import logging
import pathlib
import pickle
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pandas as pd

from src.diagnostics import lambda_sensitivity
from src.objective import LAMBDA_LADDER

LOGGER = logging.getLogger("run_diag")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instances", default="data/instances.pkl")
    p.add_argument("--out", default="results/lambda_sensitivity.csv")
    p.add_argument("--subset", type=int, default=None)
    args = p.parse_args()

    with open(args.instances, "rb") as fh:
        instances = pickle.load(fh)
    if args.subset:
        instances = instances[:args.subset]

    rows = []
    for i, inst in enumerate(instances, 1):
        sweep = lambda_sensitivity(inst)
        for pt in sweep:
            rows.append({
                "instance_id": inst.id,
                "n_qubits": inst.n_qubits,
                "lam": pt.lam,
                "f_star": pt.f_star,
                "utilisation": pt.utilisation,
                "feasible_95_105": pt.feasible,
            })
        print(f"[{i}/{len(instances)}] {inst.id}: lambda sweep done")

    df = pd.DataFrame(rows)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
