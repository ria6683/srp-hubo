"""Chunked QAOA driver that writes per-instance CSV rows as it goes.

Exists so the full revision-era ladder (6 variants plus Uotila at p=3) can be
re-run in chunks that fit inside the agent's wall-clock budget.  Each call
appends to the master CSV and skips instances that are already covered.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import pickle
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pandas as pd

# re-import the runner logic from the canonical driver
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "stage04", pathlib.Path(__file__).parent / "04_run_qaoa.py")
_stage04 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_stage04)
run_instance = _stage04.run_instance


def _done_ids(path: pathlib.Path) -> set:
    if not path.exists():
        return set()
    try:
        return set(pd.read_csv(path)["instance_id"].unique())
    except Exception:
        return set()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instances", default="data/instances.pkl")
    p.add_argument("--out", default="results/qaoa.csv")
    p.add_argument("--p-max", type=int, default=3)
    p.add_argument("--qubits", default="",
                   help="comma-separated list of n_qubits to process (empty = all)")
    p.add_argument("--budget-s", type=float, default=540.0,
                   help="stop taking new instances once this many seconds elapsed")
    args = p.parse_args()

    with open(args.instances, "rb") as fh:
        instances = pickle.load(fh)
    if args.qubits:
        wanted = {int(q) for q in args.qubits.split(",") if q.strip()}
        instances = [i for i in instances if i.n_qubits in wanted]

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = _done_ids(out)
    print(f"[chunked] {len(done)} instances already in {out}")
    t0 = time.time()
    header_needed = not out.exists()
    for k, inst in enumerate(instances, 1):
        if inst.id in done:
            continue
        if time.time() - t0 > args.budget_s:
            print(f"[chunked] wall-clock budget reached after {k-1} new instances")
            break
        tic = time.time()
        rows = run_instance(inst, args.p_max)
        df = pd.DataFrame(rows)
        df.to_csv(out, mode="a", index=False, header=header_needed)
        header_needed = False
        print(f"[chunked] {inst.id} (n={inst.n_qubits}): {len(rows)} rows "
              f"in {time.time()-tic:.1f}s  total={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
