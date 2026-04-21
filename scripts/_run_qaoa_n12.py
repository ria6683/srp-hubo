"""One-off n=12 QAOA driver with reduced restart budget so the remaining
instances fit inside the agent's wall-clock window.  Runs a single instance
per call; pass --idx {0..4} to pick the slot.
"""
from __future__ import annotations
import argparse, pathlib, pickle, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pandas as pd
from src.objective import choose_lambda, normalised_gap, penalised_objective
from src.exact import enumerate_objective
from src.qaoa import (QAOAConfig, run_vanilla_qaoa, run_warmstart_qaoa,
                     run_xy_mixer_qaoa, run_bals_warmstart_qaoa,
                     run_dicke_xy_qaoa_exact_k)
from src.uotila import run_uotila_qaoa


def _row(name, result, inst, lam, f_star, scale):
    util = float(inst.prices @ result.x) / inst.budget
    f = float(penalised_objective(result.x, inst, lam))
    return {"instance_id": inst.id, "n_qubits": inst.n_qubits,
            "n_assets": inst.n_assets, "bits_per_asset": inst.bits_per_asset,
            "method": name, "p": result.p, "lambda": lam, "f_lambda": f,
            "f_star": f_star, "scale": scale, "utilisation": util,
            "feasible_95_105": bool(0.95 <= util <= 1.05),
            "gap": normalised_gap(f, f_star, scale),
            "raw_gap": float(f - f_star),
            "p_opt_probability": float(result.p_opt),
            "expectation": float(result.expectation),
            "runtime_s": float(result.runtime_s)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, required=True,
                    help="n=12 slot index (q12_i000..q12_i004)")
    ap.add_argument("--restarts", type=int, default=4,
                    help="COBYLA restarts per QAOA variant (reduced from 10)")
    ap.add_argument("--p-max", type=int, default=3)
    ap.add_argument("--out", default="results/qaoa.csv")
    args = ap.parse_args()

    with open("data/instances.pkl", "rb") as fh:
        instances = pickle.load(fh)
    target_id = f"q12_i{args.idx:03d}"
    inst = next(i for i in instances if i.id == target_id)
    lam = choose_lambda(inst)
    f_star, _x, stats = enumerate_objective(inst, lam, return_stats=True)
    scale = stats["range"]
    rows = []
    t0 = time.time()
    for p in range(1, args.p_max + 1):
        cfg = QAOAConfig(p=p, n_restarts=args.restarts, optimizer="COBYLA")
        for name_fn in [
            (f"qaoa_vanilla_p{p}", run_vanilla_qaoa),
            (f"qaoa_warmstart_p{p}", run_warmstart_qaoa),
            (f"qaoa_bals_warm_p{p}", run_bals_warmstart_qaoa),
        ]:
            r = name_fn[1](inst, lam, cfg)
            rows.append(_row(name_fn[0], r, inst, lam, f_star, scale))
            print(f"[n12] {inst.id} {name_fn[0]}  t={time.time()-t0:.1f}s")
        if inst.bits_per_asset == 1:
            r = run_xy_mixer_qaoa(inst, lam, config=cfg)
            rows.append(_row(f"qaoa_xy_p{p}", r, inst, lam, f_star, scale))
            print(f"[n12] {inst.id} qaoa_xy_p{p}  t={time.time()-t0:.1f}s")
            r = run_dicke_xy_qaoa_exact_k(inst, lam, cfg)
            rows.append(_row(f"qaoa_dicke_xy_p{p}", r, inst, lam, f_star, scale))
            print(f"[n12] {inst.id} qaoa_dicke_xy_p{p}  t={time.time()-t0:.1f}s")
    r = run_uotila_qaoa(inst, lam)
    rows.append(_row("qaoa_uotila_p3", r, inst, lam, f_star, scale))
    print(f"[n12] {inst.id} uotila  t={time.time()-t0:.1f}s")

    out = pathlib.Path(args.out)
    df = pd.DataFrame(rows)
    header = not out.exists()
    df.to_csv(out, mode="a", index=False, header=header)
    print(f"Wrote {len(df)} rows; total elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
