"""Stage 13: compute per-instance structural difficulty features (EXP-E).

    python scripts/13_instance_stats.py \
        --instances data/instances.pkl \
        --bals-result results/classical.csv \
        --out results/instance_stats.csv

The optional --bals-result argument points at a CSV produced by
`scripts/03_run_classical.py`; when supplied we recover the BALS bitstring for
each instance via the stored `utilisation`/`f_lambda` and rerun BALS once to
obtain the exact bit vector.  The warm-start features (warm_overlap,
hamming_to_ground) are None for instances where BALS is unavailable.

Output CSV columns match `InstanceStats.to_row()` in `src.instance_stats`.
"""
from __future__ import annotations

import argparse
import logging
import pathlib
import pickle
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pandas as pd

from src.bals import run_bals
from src.instance_stats import compute_instance_stats
from src.objective import choose_lambda, share_to_bits

LOGGER = logging.getLogger("instance_stats")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instances", default="data/instances.pkl")
    p.add_argument("--out", default="results/instance_stats.csv")
    p.add_argument("--with-warmstart", action="store_true", default=True,
                   help="Rerun BALS to compute warm-start overlap features.")
    p.add_argument("--subset", type=int, default=None,
                   help="Only process the first N instances (smoke test).")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s %(message)s",
    )

    with open(args.instances, "rb") as fh:
        instances = pickle.load(fh)
    if args.subset:
        instances = instances[: args.subset]

    rows: list[dict] = []
    t0 = time.time()
    for i, inst in enumerate(instances, 1):
        lam = choose_lambda(inst)
        warm_bits = None
        if args.with_warmstart:
            try:
                r = run_bals(inst, lam)
                warm_bits = share_to_bits(r.x, inst)
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("BALS failed on %s: %s", inst.id, exc)
        stats = compute_instance_stats(inst, lam=lam, warm_bits=warm_bits)
        rows.append(stats.to_row())
        print(
            f"[{i}/{len(instances)}] {inst.id} "
            f"|f*|={stats.abs_fstar:.3g} R={stats.obj_range:.3g} "
            f"gap1={stats.spectral_gap_norm:.3f} deg={stats.degeneracy} "
            f"overlap={stats.warm_overlap} ({stats.runtime_s:.1f}s)"
        )

    df = pd.DataFrame(rows)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
