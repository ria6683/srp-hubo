"""Build the five new RESP figures from CSVs produced by stages 13-17.

Figures produced (output path: bundle/paper/figures/*.pdf):
    fig_opt_sweep_p.pdf         - EXP-A optimizer/init/p sweep
    fig_qfi.pdf                 - EXP-B QFI eigenvalue spectrum
    fig_param_conc.pdf          - EXP-B parameter concentration scatter
    fig_post_bals_scatter.pdf   - EXP-C post-BALS polishing delta vs instance features
    fig_instance_difficulty.pdf - EXP-E difficulty-feature pair plot

Inputs (all under results/):
    opt_sweep.csv, landscape.csv, instance_stats.csv,
    post_bals_regression.csv, qaoa.csv (for per-instance BALS/QAOA gap)

Usage:
    python scripts/18_make_resp_figures.py \
        --results-dir results --figures-dir ../paper/figures
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ---------------------------------------------------------------------------
# EXP-A: optimizer sweep depth plot
# ---------------------------------------------------------------------------

def fig_opt_sweep_p(csv: pathlib.Path, out: pathlib.Path) -> None:
    df = pd.read_csv(csv)
    agg = df.groupby(["optimizer", "init", "p"]).agg(
        median_gap=("gap", "median"),
        mean_gap=("gap", "mean"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    cmap = {"COBYLA": "#1f77b4", "L-BFGS-B": "#ff7f0e", "basin_hopping": "#2ca02c"}
    marker = {"random": "o", "warmstart": "s", "bals_warm": "^"}
    linestyle = {"random": "-", "warmstart": "--", "bals_warm": ":"}
    for (opt, init), sub in agg.groupby(["optimizer", "init"]):
        sub = sub.sort_values("p")
        # Offset-from-zero floor so log scale can show "0" clipped points:
        y = sub["median_gap"].clip(lower=1e-6).values
        ax.plot(sub["p"], y,
                color=cmap[opt], marker=marker[init],
                linestyle=linestyle[init],
                linewidth=1.2, markersize=5,
                label=f"{opt} + {init}")

    ax.set_yscale("log")
    ax.set_ylim(5e-7, 2e-2)
    ax.set_xticks([1, 2, 3])
    ax.set_xlabel(r"QAOA depth $p$")
    ax.set_ylabel(r"Median scale-robust gap $g(\hat z)$")
    ax.set_title(r"EXP-A: optimizer $\times$ init $\times$ depth sweep "
                 r"(N=35 instances)")
    # Mark the floor
    ax.axhline(1e-6, color="grey", linewidth=0.6, linestyle=":")
    ax.text(3.05, 1e-6, "exact", fontsize=7, color="grey", va="center")

    # Legend: group by optimizer color
    handles = [plt.Line2D([0], [0], color=c, marker="o", linestyle="-",
                          markersize=5, label=o)
               for o, c in cmap.items()]
    handles += [plt.Line2D([0], [0], color="black", marker=m, linestyle=ls,
                           markersize=5, label=i)
                for i, m, ls in
                [("random", "o", "-"), ("warmstart", "s", "--"),
                 ("bals_warm", "^", ":")]]
    ax.legend(handles=handles, loc="center left",
              bbox_to_anchor=(1.02, 0.5), frameon=False,
              title="Optimizer / Init")

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [ok] {out}")


# ---------------------------------------------------------------------------
# EXP-B: QFI spectrum figure
# ---------------------------------------------------------------------------

def fig_qfi(csv: pathlib.Path, out: pathlib.Path) -> None:
    df = pd.read_csv(csv)
    fig, ax = plt.subplots(figsize=(4.4, 3.2))

    variant_order = ["vanilla", "warmstart", "bals_warm"]
    cmap = {"vanilla": "#1f77b4", "warmstart": "#ff7f0e",
            "bals_warm": "#2ca02c"}

    # Condition number as scatter per instance per variant
    x_offset = {"vanilla": -0.2, "warmstart": 0.0, "bals_warm": 0.2}
    for variant in variant_order:
        sub = df[df["variant"] == variant]
        xs = sub["n_qubits"].values + x_offset[variant]
        ys = sub["qfi_cond"].clip(upper=1e3).values  # clip outliers
        ax.scatter(xs, ys, color=cmap[variant], alpha=0.7,
                   s=18, label=variant, edgecolor="white", linewidth=0.3)
        # overlay median per n_qubits
        med = sub.groupby("n_qubits")["qfi_cond"].median()
        ax.plot(med.index + x_offset[variant], med.clip(upper=1e3).values,
                color=cmap[variant], linewidth=1.2, linestyle="--",
                alpha=0.9)

    ax.axhline(1.0, color="grey", linewidth=0.6, linestyle=":")
    ax.set_yscale("log")
    ax.set_xlabel(r"Problem size $n_q$")
    ax.set_ylabel(r"QFI condition number $\kappa = \lambda_1/\lambda_{2p}$")
    ax.set_title("EXP-B: QFI spectrum at $p{=}1$ across 35 instances")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [ok] {out}")


# ---------------------------------------------------------------------------
# EXP-B: parameter concentration scatter
# ---------------------------------------------------------------------------

def fig_param_conc(csv: pathlib.Path, out: pathlib.Path) -> None:
    df = pd.read_csv(csv)
    fig, ax = plt.subplots(figsize=(4.4, 3.2))

    variant_order = ["vanilla", "warmstart", "bals_warm"]
    cmap = {"vanilla": "#1f77b4", "warmstart": "#ff7f0e",
            "bals_warm": "#2ca02c"}

    for variant in variant_order:
        sub = df[df["variant"] == variant]
        ax.scatter(sub["gamma_std"], sub["beta_std"],
                   color=cmap[variant], alpha=0.7, s=20,
                   edgecolor="white", linewidth=0.3,
                   label=f"{variant} (n={len(sub)})")

    # Reference: an 'ideally concentrated' optimum would be at (0, 0)
    # Truly uniform over fundamental domain would be (1.81, 0.91)
    ax.axvline(np.pi * 2 / np.sqrt(12), color="grey", linewidth=0.6,
               linestyle=":", label="uniform std")
    ax.axhline(np.pi / np.sqrt(12), color="grey", linewidth=0.6,
               linestyle=":")
    ax.set_xlabel(r"$\sigma_\gamma$ across 16 random restarts")
    ax.set_ylabel(r"$\sigma_\beta$ across 16 random restarts")
    ax.set_title("EXP-B: Parameter concentration at $p{=}1$")
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [ok] {out}")


# ---------------------------------------------------------------------------
# EXP-C: post-BALS scatter
# ---------------------------------------------------------------------------

def fig_post_bals_scatter(csv_in: pathlib.Path, stats_csv: pathlib.Path,
                          out: pathlib.Path) -> None:
    df = pd.read_csv(csv_in)
    stats = pd.read_csv(stats_csv)
    merged = df.merge(stats, on="instance_id", how="left",
                      suffixes=("", "_stat"))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)

    # Left: delta_gap vs bits/asset
    ax = axes[0]
    x = merged["bits_per_asset"]
    y = merged["delta_gap"]
    ax.scatter(x + np.random.default_rng(0).normal(0, 0.05, size=len(x)),
               y, s=18, alpha=0.7, color="#9467bd",
               edgecolor="white", linewidth=0.3)
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xlabel(r"Bits per asset $b$")
    ax.set_ylabel(r"$\Delta g = g_{\text{QAOA}} - g_{\text{BALS}}$")
    ax.set_xticks(sorted(x.unique()))
    ax.set_title(r"(a) by $b$ ($\rho_s = -0.38$)")

    # Right: delta_gap vs |f*|
    ax = axes[1]
    x = merged["abs_fstar"]
    y = merged["delta_gap"]
    ax.scatter(x, y, s=18, alpha=0.7, color="#9467bd",
               edgecolor="white", linewidth=0.3)
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel(r"$|f^\ast|$")
    ax.set_title(r"(b) by $|f^\ast|$ ($\rho_s = -0.34$)")

    fig.suptitle(r"EXP-C: QAOA-polishes-BALS delta gap (88.6\% hurts, "
                 r"0\% helps; $R^2_{\text{LOO-CV}} < 0$)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [ok] {out}")


# ---------------------------------------------------------------------------
# EXP-E: instance difficulty heatmap
# ---------------------------------------------------------------------------

def fig_instance_difficulty(csv: pathlib.Path, out: pathlib.Path) -> None:
    df = pd.read_csv(csv)
    features = ["abs_fstar", "obj_range", "spectral_gap_raw",
                "budget_utilisation_star"]
    fig, axes = plt.subplots(1, len(features), figsize=(8.2, 2.2),
                             sharey=False)
    for ax, feat in zip(axes, features):
        x = df["n_qubits"]
        y = df[feat]
        ax.scatter(x + np.random.default_rng(1).normal(0, 0.08, size=len(x)),
                   y, s=14, alpha=0.7, color="#17becf",
                   edgecolor="white", linewidth=0.3)
        med = df.groupby("n_qubits")[feat].median()
        ax.plot(med.index, med.values, color="#17becf",
                linewidth=1.4, linestyle="-")
        if feat in ("abs_fstar", "obj_range", "spectral_gap_raw"):
            ax.set_yscale("log")
        ax.set_xlabel(r"$n_q$")
        ax.set_title(feat, fontsize=8)
    fig.suptitle(r"EXP-E: 4 difficulty features vs.\ problem size "
                 r"(N=35 instances)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [ok] {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--figures-dir", default="../paper/figures")
    args = ap.parse_args()

    rd = pathlib.Path(args.results_dir)
    fd = pathlib.Path(args.figures_dir)
    fd.mkdir(parents=True, exist_ok=True)

    jobs = [
        ("opt_sweep.csv", fig_opt_sweep_p, "fig_opt_sweep_p.pdf"),
        ("landscape.csv", fig_qfi, "fig_qfi.pdf"),
        ("landscape.csv", fig_param_conc, "fig_param_conc.pdf"),
        ("instance_stats.csv", fig_instance_difficulty,
         "fig_instance_difficulty.pdf"),
    ]
    for csv, fn, out in jobs:
        path = rd / csv
        if not path.exists():
            print(f"  [skip] {csv} (missing)")
            continue
        fn(path, fd / out)

    # post-BALS scatter needs two inputs
    if (rd / "post_bals_regression.csv").exists() and \
       (rd / "instance_stats.csv").exists():
        fig_post_bals_scatter(
            rd / "post_bals_regression.csv",
            rd / "instance_stats.csv",
            fd / "fig_post_bals_scatter.pdf",
        )
    else:
        print("  [skip] fig_post_bals_scatter (missing inputs)")


if __name__ == "__main__":
    main()
