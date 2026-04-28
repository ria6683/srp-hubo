"""Stage 27: Dolan-Moré performance profiles.

Answers Reviewer 1's R1-M5 — protocol novelty positioning vs
Dolan & Moré (2002), "Benchmarking optimization software with
performance profiles", *Math. Program.* 91: 201-213.

Given a panel of (solver s, instance p) pairs with a non-negative
performance metric ``t_{s,p}`` (here we use the normalised gap
``g(hat z_{s,p})`` already archived in ``results/classical.csv`` and
``results/qaoa.csv``), the Dolan-Moré performance ratio is

    r_{s,p} = t_{s,p} / min_{s'} t_{s',p},

and the performance profile is the cumulative distribution

    rho_s(tau) = (1/n_p) * #{p : r_{s,p} <= tau}.

``rho_s(1)`` is the empirical probability that solver s is the best
on a random instance; ``rho_s(tau)`` with tau growing is the
probability of being within factor tau of the best.

This script writes two artifacts:

  * ``results/dolan_more_ratios.csv`` — one row per (solver, instance)
    with the ratio and the minimum-per-instance normaliser.
  * ``results/dolan_more_profile.csv`` — rho_s(tau) sampled on a log
    grid, used downstream by Figure ``fig:dolan_more`` and
    §VII-J.

``--scale`` selects which panel to use: 'dj30' (default, the n=35 DJ30
ladder used for Table III), 'full' (concatenates the DJ30 panel with
the synthetic panel, 83 instances total).  The metric is configurable
via ``--metric``; gap is the default per the protocol.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd


def _normalise_method(name: str) -> str:
    """Collapse optimiser/init variants into a single solver label
    so the Dolan-Moré plot stays readable."""
    n = name.lower()
    if n.startswith("qaoa"):
        # preserve the core distinction between vanilla / warm / bals_warm
        if "bals" in n and "warm" in n:
            return "QAOA (BALS-warm)"
        if "warm" in n:
            return "QAOA (Egger-warm)"
        return "QAOA (vanilla)"
    if n == "bals":
        return "BALS"
    if n.startswith("bals_"):
        return f"BALS-ablation ({n.split('_', 1)[1]})"
    if n == "parallel_tempering":
        return "PT"
    if n == "simulated_bifurcation":
        return "bSB"
    if n == "sa":
        return "SA"
    if n == "tabu":
        return "tabu"
    if n == "ga":
        return "GA"
    if n == "continuous":
        return "continuous"
    if n in {"mip_qrelax", "mip_qrelax"}:
        return "MILP-round"
    if n == "exact":
        return "exact"
    return name


def _load_panel(which: str) -> pd.DataFrame:
    """Load the long-format results panel.

    Panels are source-CSV-scoped because the instance-ID namespace
    (``qNN_iNNN``) is shared between the 35-instance comparison panel
    and the synthetic regimes:

    * ``dj30``  — ``classical.csv`` ∪ ``qaoa.csv`` (the 35-instance
                  panel that Table III / Wilcoxon operates on).
    * ``synth`` — ``synth_all.csv`` (12 instances across 4 regimes).
                  Tags each row with a ``regime`` column.
    * ``full``  — union of the two; ``regime`` is NaN for DJ30 rows.
    """
    needed = {"method", "instance_id", "gap"}
    pieces: list[pd.DataFrame] = []
    if which in ("dj30", "full"):
        classical = pd.read_csv("results/classical.csv")
        qaoa = pd.read_csv("results/qaoa.csv")
        for df, name in [(classical, "classical.csv"), (qaoa, "qaoa.csv")]:
            missing = needed - set(df.columns)
            if missing:
                raise RuntimeError(f"{name} missing columns: {missing}")
        # Tag DJ30 rows so concat with synth keeps regimes distinguishable
        classical = classical.assign(panel_source="dj30")
        qaoa = qaoa.assign(panel_source="dj30")
        pieces.extend([classical, qaoa])
    if which in ("synth", "full"):
        try:
            synth = pd.read_csv("results/synth_all.csv")
        except FileNotFoundError:
            if which == "synth":
                raise
            synth = None
        if synth is not None:
            missing = needed - set(synth.columns)
            if missing:
                raise RuntimeError(f"synth_all.csv missing columns: {missing}")
            synth = synth.assign(panel_source="synth")
            pieces.append(synth)
    if not pieces:
        raise RuntimeError(f"panel '{which}' produced no pieces to load")
    return pd.concat(pieces, ignore_index=True, sort=False)


def _ratios(panel: pd.DataFrame, metric: str,
            eps_floor: float = 1e-9) -> pd.DataFrame:
    """Per-(solver, instance) Dolan-Moré ratio, with ``eps_floor`` used
    to regularise solvers that hit exactly zero (so the ratio is finite
    even when two solvers tie at g=0 on the same instance)."""
    df = panel.copy()
    df["solver"] = df["method"].map(_normalise_method)
    df["metric"] = df[metric].clip(lower=0.0) + eps_floor

    # best-per-instance (across all solvers) is the denominator
    best = (df.groupby("instance_id")["metric"].min()
              .rename("min_over_solvers").reset_index())
    df = df.merge(best, on="instance_id", how="left")
    df["ratio"] = df["metric"] / df["min_over_solvers"]

    # If a solver produced multiple rows per instance (e.g. multiple
    # optimizer/init variants within the same QAOA family), keep the
    # best (minimum-ratio) representative per (solver, instance).
    df = (df.sort_values("ratio")
            .drop_duplicates(subset=["solver", "instance_id"], keep="first"))
    return df[["instance_id", "solver", "metric",
               "min_over_solvers", "ratio"]]


def _profile(ratios: pd.DataFrame, taus: np.ndarray) -> pd.DataFrame:
    """Compute rho_s(tau) on a log grid."""
    rows: list[dict] = []
    for solver, grp in ratios.groupby("solver"):
        n_p = grp["instance_id"].nunique()
        if n_p == 0:
            continue
        rvals = grp["ratio"].values
        for tau in taus:
            rho = float(np.mean(rvals <= tau))
            rows.append({"solver": solver, "tau": float(tau),
                         "rho": rho, "n_instances": int(n_p)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["dj30", "synth", "full"],
                    default="dj30")
    ap.add_argument("--metric", default="gap",
                    help="Column in results CSVs to use as t_{s,p}.")
    ap.add_argument("--tau-max", type=float, default=20.0)
    ap.add_argument("--n-taus", type=int, default=200)
    ap.add_argument("--ratios-out",
                    default="results/dolan_more_ratios.csv")
    ap.add_argument("--profile-out",
                    default="results/dolan_more_profile.csv")
    ap.add_argument("--eps-floor", type=float, default=1e-9,
                    help="Gap floor added to g_{s,p} so Dolan-More ratios "
                         "stay finite when solvers tie at g=0. Default "
                         "matches the numerical floor eps in the paper's "
                         "Definition 1.")
    ap.add_argument("--floor-sweep", action="store_true",
                    help="Recompute rho_s(1) across a sweep of floor "
                         "values and write a sensitivity CSV. Uses "
                         "--scale panel; does not overwrite the main "
                         "ratios/profile outputs.")
    ap.add_argument("--floor-sweep-out",
                    default="results/dolan_more_floor_sensitivity.csv")
    args = ap.parse_args()

    panel = _load_panel(args.scale)
    if panel.empty:
        raise RuntimeError(f"panel '{args.scale}' has 0 rows")

    if args.floor_sweep:
        floors = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9]
        sweep_rows: list[dict] = []
        for fl in floors:
            ratios_fl = _ratios(panel, args.metric, eps_floor=fl)
            for solver, grp in ratios_fl.groupby("solver"):
                rho1 = float(np.mean(grp["ratio"].values <= 1.0 + 1e-12))
                sweep_rows.append({
                    "scale": args.scale,
                    "eps_floor": fl,
                    "solver": solver,
                    "rho_s_at_tau_1": rho1,
                    "n_instances": int(grp["instance_id"].nunique()),
                })
        sweep_df = pd.DataFrame(sweep_rows)
        pathlib.Path(args.floor_sweep_out).parent.mkdir(parents=True,
                                                       exist_ok=True)
        sweep_df.to_csv(args.floor_sweep_out, index=False)
        print(f"[floor-sweep/{args.scale}] {len(floors)} floors × "
              f"{sweep_df.solver.nunique()} solvers")
        # Print a compact pivot for quick visual inspection.
        piv = (sweep_df.pivot(index="solver", columns="eps_floor",
                              values="rho_s_at_tau_1")
                      .sort_index())
        print(piv.to_string(float_format=lambda v: f"{v:.3f}"))
        print(f"Wrote {args.floor_sweep_out}")
        return

    ratios = _ratios(panel, args.metric, eps_floor=args.eps_floor)
    taus = np.geomspace(1.0, args.tau_max, num=args.n_taus)
    profile = _profile(ratios, taus)

    for path in (args.ratios_out, args.profile_out):
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    ratios.to_csv(args.ratios_out, index=False)
    profile.to_csv(args.profile_out, index=False)

    print(f"[scale={args.scale}] {ratios.solver.nunique()} solvers × "
          f"{ratios.instance_id.nunique()} instances = "
          f"{len(ratios)} pairs")
    print(f"  rho_s(1) ranking:")
    rho1 = (profile[profile.tau == profile.tau.min()]
            .sort_values("rho", ascending=False))
    for _, row in rho1.iterrows():
        print(f"    {row.solver:30s}  rho(1) = {row.rho:.3f}")
    print(f"Wrote {args.ratios_out}")
    print(f"Wrote {args.profile_out}")


if __name__ == "__main__":
    main()
