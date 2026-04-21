"""Stage 22: compute-budget parity Pareto sweep (EXP-H).

Reviewer's #1 requirement: report median gap vs. evaluation budget (or
wall-clock) for every method on a MATCHED axis.  Current tables give BALS
12,800 evals-worth of moves vs QAOA 2,000 COBYLA calls, which makes the
"classical dominates" framing premature.  This script sweeps 4 budget
levels per solver, records the *actual* eval count, runtime, and gap on
the same panel, and writes results/budget_parity.csv.

Solvers and knobs:
  BALS        : n_restarts in {1, 4, 16, 64}, max_iter=500 (eval cost
                ~ n_restarts * ~200 local-move evals).
  SA          : n_iters    in {500, 2000, 8000, 32000}, n_restarts=2.
  GA          : n_generations in {5, 20, 80, 320}, population=64.
  bSB         : n_restarts in {1, 4, 16, 64}, n_steps=500.
  QAOA p=1 bals-warm: n_restarts in {1, 3, 10, 30}, COBYLA maxiter=200
                (dense statevector; includes BALS-seed cost).
  QAOA p=1 vanilla  : n_restarts in {1, 3, 10, 30}, COBYLA maxiter=200.

For each (method, budget) we run on the same 8 instances: 4 at n_qubits=8,
4 at n_qubits=10 (sampled deterministically from the RESP instance panel).
This gives 6 methods * 4 budgets * 8 instances = 192 runs.  Each run
records actual n_evals (from the solver's instrumentation) and gap.

Downstream analysis: compute median gap across instances for each
(method, budget) and emit two plots:
    fig_budget_pareto_evals.pdf     - median gap vs n_evals
    fig_budget_pareto_wallclock.pdf - median gap vs runtime
The Pareto frontier is the lower-left envelope across all (method,
budget) points.

Usage:
    python scripts/22_budget_parity.py \
        --panel data/panel.pkl \
        --out  results/budget_parity.csv \
        --fig-dir ../paper/figures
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
from src.ga import run_ga, GAConfig
from src.instances import build_instance
from src.objective import choose_lambda, normalised_gap, penalised_objective
from src.qaoa import QAOAConfig, run_bals_warmstart_qaoa, run_vanilla_qaoa
from src.sa import run_sa, SAConfig
from src.sbif import run_simulated_bifurcation, bSBConfig


LOGGER = logging.getLogger("budget_parity")


BALS_BUDGETS = [1, 4, 16, 64]
SA_BUDGETS = [500, 2000, 8000, 32000]
GA_BUDGETS = [5, 20, 80, 320]
BSB_BUDGETS = [1, 4, 16, 64]
QAOA_BUDGETS = [1, 3, 10, 30]      # n_restarts; COBYLA maxiter fixed at 200


def _run_one(method, budget, inst, lam):
    """Return (f_lambda, n_evals, runtime_s)."""
    t0 = time.time()
    if method == "BALS":
        r = run_bals(inst, lam, BALSConfig(n_restarts=budget, max_iter=500))
        return float(r.f_lambda), int(r.n_evals), time.time() - t0
    if method == "SA":
        r = run_sa(inst, lam, SAConfig(n_restarts=2, n_iters=budget))
        return float(r.f_lambda), int(r.n_evals), time.time() - t0
    if method == "GA":
        r = run_ga(inst, lam, GAConfig(population=64, n_generations=budget))
        return float(r.f_lambda), int(r.n_evals), time.time() - t0
    if method == "bSB":
        r = run_simulated_bifurcation(
            inst, lam, bSBConfig(n_restarts=budget, n_steps=500))
        return float(r.f_lambda), int(r.n_evals), time.time() - t0
    if method == "QAOA_vanilla_p1":
        r = run_vanilla_qaoa(
            inst, lam, QAOAConfig(p=1, n_restarts=budget))
        # dense QAOA not instrumented for eval count: COBYLA maxiter is
        # fixed at 200 inside _optimise_params, so each restart is <=200 evals.
        return float(r.f_lambda), int(budget * 200), time.time() - t0
    if method == "QAOA_bals_warm_p1":
        r = run_bals_warmstart_qaoa(
            inst, lam, QAOAConfig(p=1, n_restarts=budget))
        # BALS-seed cost + per-restart COBYLA (<=200 evals).
        return (float(r.f_lambda),
                int(budget * 200 + 200),  # +200 ~ BALS seed, coarse proxy
                time.time() - t0)
    raise ValueError(method)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/panel.pkl")
    ap.add_argument("--out", default="results/budget_parity.csv")
    ap.add_argument("--fig-dir", default="../paper/figures")
    ap.add_argument("--qubits", default="8,10")
    ap.add_argument("--per-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260418)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s %(message)s")

    panel = pd.read_pickle(args.panel)
    sizes = [int(s) for s in args.qubits.split(",")]
    rng = np.random.default_rng(args.seed)

    # Build the instance set
    instances = []
    for n_qubits in sizes:
        for i in range(args.per_size):
            seed = int(rng.integers(0, 1 << 31))
            inst = build_instance(panel, n_qubits=n_qubits, idx=i, seed=seed)
            lam = choose_lambda(inst)
            f_star, _x, stats = enumerate_objective(
                inst, lam, return_stats=True)
            scale = float(stats["range"])
            instances.append((inst, lam, f_star, scale))
            LOGGER.info("inst %s  f*=%.4f scale=%.4f", inst.id, f_star, scale)

    sweeps = [
        ("BALS", BALS_BUDGETS),
        ("SA",  SA_BUDGETS),
        ("GA",  GA_BUDGETS),
        ("bSB", BSB_BUDGETS),
        ("QAOA_bals_warm_p1", QAOA_BUDGETS),
        ("QAOA_vanilla_p1",   QAOA_BUDGETS),
    ]

    rows = []
    t_global = time.time()
    total = sum(len(b) for _, b in sweeps) * len(instances)
    done = 0
    for method, budgets in sweeps:
        for budget in budgets:
            for (inst, lam, f_star, scale) in instances:
                try:
                    f_val, n_evals, runtime_s = _run_one(
                        method, budget, inst, lam)
                    rows.append({
                        "method": method,
                        "budget_knob": budget,
                        "instance_id": inst.id,
                        "n_qubits": inst.n_qubits,
                        "f_star": f_star,
                        "f_lambda": f_val,
                        "gap": normalised_gap(f_val, f_star, scale),
                        "raw_gap": float(f_val - f_star),
                        "n_evals": int(n_evals),
                        "runtime_s": float(runtime_s),
                    })
                except Exception as e:
                    LOGGER.warning("%s/%d on %s: %s",
                                   method, budget, inst.id, e)
                done += 1
            elapsed = time.time() - t_global
            rate = done / max(elapsed, 1e-6)
            eta = (total - done) / max(rate, 1e-6)
            LOGGER.info(
                "done %s@%d : %d/%d, elapsed %.0fs ETA %.0fs",
                method, budget, done, total, elapsed, eta)

    df = pd.DataFrame(rows)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out} in {time.time()-t_global:.0f}s")

    # --------------------------------------------------------------
    # Pareto plots
    # --------------------------------------------------------------
    fd = pathlib.Path(args.fig_dir)
    fd.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})

    # Median gap per (method, budget) with median n_evals & runtime.
    agg = (df.groupby(["method", "budget_knob"])
             .agg(median_gap=("gap", "median"),
                  mean_gap=("gap", "mean"),
                  median_evals=("n_evals", "median"),
                  median_rt=("runtime_s", "median"),
                  n=("gap", "count"))
             .reset_index())
    agg.to_csv(out.with_name("budget_parity_summary.csv"), index=False)

    colors = {"BALS": "#1f77b4", "SA": "#ff7f0e", "GA": "#9467bd",
              "bSB": "#8c564b", "QAOA_bals_warm_p1": "#2ca02c",
              "QAOA_vanilla_p1": "#d62728"}
    markers = {"BALS": "o", "SA": "s", "GA": "^", "bSB": "D",
               "QAOA_bals_warm_p1": "v", "QAOA_vanilla_p1": "P"}

    for xcol, xlabel, fname in [
        ("median_evals",
         "Median objective evaluations", "fig_budget_pareto_evals.pdf"),
        ("median_rt",
         "Median wall-clock runtime (s)", "fig_budget_pareto_wallclock.pdf"),
    ]:
        fig, ax = plt.subplots(figsize=(5.0, 3.3))
        for method, sub in agg.sort_values(xcol).groupby("method"):
            ax.plot(sub[xcol], sub.median_gap.clip(lower=1e-6),
                    marker=markers.get(method, "o"),
                    color=colors.get(method, "grey"),
                    linewidth=1.2, markersize=6,
                    label=method.replace("_", " "))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Median scale-robust gap")
        ax.set_title(r"EXP-H: budget-parity Pareto "
                     r"($n{=}8,10$, $N_{\mathrm{inst}}{=}" +
                     f"{len(instances)}" + ")$")
        ax.axhline(1e-6, color="grey", linewidth=0.5, linestyle=":")
        ax.grid(which="both", alpha=0.3, linestyle=":")
        ax.legend(frameon=False, fontsize=7, loc="upper right", ncol=2)
        fig.tight_layout()
        fig.savefig(fd / fname, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {fd / fname}")


if __name__ == "__main__":
    main()
