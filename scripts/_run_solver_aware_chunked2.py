"""Variant of _run_solver_aware_chunked.py that accepts a max-n and skips
instances above that size -- used to keep the QAOA slice tractable.
"""
from __future__ import annotations
import argparse, pathlib, pickle, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pandas as pd
from src.exact import enumerate_objective
from src.objective import LAMBDA_LADDER, choose_lambda, raw_objective
from src.penalty import shared_vs_solver_aware

import importlib.util
_s = importlib.util.spec_from_file_location(
    "stage07", pathlib.Path(__file__).parent / "07_run_solver_aware.py")
_m = importlib.util.module_from_spec(_s); _s.loader.exec_module(_m)
RUNNERS = _m.RUNNERS


def _done_pairs(path):
    if not path.exists():
        return set()
    try:
        df = pd.read_csv(path)
        return set(zip(df["instance_id"], df["method"]))
    except Exception:
        return set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="data/instances.pkl")
    ap.add_argument("--out", default="results/solver_aware.csv")
    ap.add_argument("--methods", required=True)
    ap.add_argument("--max-n", type=int, default=100)
    ap.add_argument("--budget-s", type=float, default=540.0)
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    with open(args.instances, "rb") as fh:
        instances = pickle.load(fh)
    instances = [i for i in instances if i.n_qubits <= args.max_n]
    done = _done_pairs(pathlib.Path(args.out))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header_needed = not out.exists()
    t0 = time.time()
    n_appended = 0
    for inst in instances:
        shared_lam = choose_lambda(inst)
        _f_star, x_star, _st = enumerate_objective(inst, shared_lam,
                                                    return_stats=True)
        f_star_raw = raw_objective(x_star, inst)
        for m in methods:
            if (inst.id, m) in done:
                continue
            if m not in RUNNERS:
                continue
            if "Dicke" in m and inst.bits_per_asset != 1:
                continue
            if time.time() - t0 > args.budget_s:
                print(f"[chunked] budget reached")
                return
            try:
                res = shared_vs_solver_aware(RUNNERS[m], inst, shared_lam,
                                             LAMBDA_LADDER, tolerance=0.05)
            except Exception as e:
                print(f"[chunked] {inst.id}/{m} FAIL: {e}")
                continue
            row = {"instance_id": inst.id, "n_qubits": inst.n_qubits,
                   "bits_per_asset": inst.bits_per_asset, "method": m,
                   "f_star_raw": f_star_raw,
                   **{k: res[k] for k in
                      ("shared_lambda","shared_feasible","shared_utilisation",
                       "shared_f_raw","shared_f_lambda","solver_aware_lambda",
                       "solver_aware_feasible","solver_aware_utilisation",
                       "solver_aware_f_raw","solver_aware_f_lambda","delta_raw")}}
            pd.DataFrame([row]).to_csv(out, mode="a", index=False,
                                       header=header_needed)
            header_needed = False
            n_appended += 1
            print(f"[{n_appended}] {inst.id}/{m}  delta_raw={res['delta_raw']:+.4f}  "
                  f"total={time.time()-t0:.1f}s")
    print(f"Done: appended {n_appended} rows")


if __name__ == "__main__":
    main()
