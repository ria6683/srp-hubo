"""Stage 25: generate paper/tables/snippets_tqe.tex and TQE figures.

Populates the TQE-specific LaTeX macros consumed by main_tqe.tex and
regenerates the q-grid heatmap (EXP-J) and the MPS-deep scaling plot
(EXP-K).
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


def build_snippets(out_path, classical_csv, qaoa_csv, synth_csv,
                   q_grid_csv, bootstrap_csv, mps_deep_csv=None):
    """Emit \\newcommand lines for the TQE paper macros."""
    cla = pd.read_csv(classical_csv)
    qaoa = pd.read_csv(qaoa_csv)
    synth = pd.read_csv(synth_csv) if pathlib.Path(synth_csv).exists() else None
    q_grid = (pd.read_csv(q_grid_csv)
              if pathlib.Path(q_grid_csv).exists() else None)
    mps_deep = (pd.read_csv(mps_deep_csv)
                if mps_deep_csv and pathlib.Path(mps_deep_csv).exists()
                else None)

    dj_instances = cla[cla.method == "exact"].instance_id.nunique()
    if synth is not None:
        # Unique (regime, instance_id) pairs, since instance_ids repeat
        # across regimes.
        synth_instances = synth.groupby(
            ["regime", "instance_id"]).ngroups
    else:
        synth_instances = 0
    total_instances = dj_instances + synth_instances

    bals = cla[cla.method == "bals"]
    bals_exact_rate = float((bals.gap < 1e-6).mean()) * 100.0
    bals_median_gap = float(bals.gap.median())

    bw = qaoa[qaoa.method == "qaoa_bals_warm_p1"]
    bw_median_gap = float(bw.gap.median())

    if synth is not None:
        # On synthetic data BALS is frequently exact, so the ratio we
        # care about is QAOA-BALS-warm gap in the "stress" regime vs.
        # the same in "gaussian".  Use mean rather than median because
        # median is often 0 on both.
        stress = synth[(synth.regime == "stress")
                        & (synth.method == "QAOA_bals_warm")]
        gaussian = synth[(synth.regime == "gaussian")
                          & (synth.method == "QAOA_bals_warm")]
        if len(stress) and len(gaussian):
            stress_gap_ratio = (float(stress.gap.mean()) /
                                max(float(gaussian.gap.mean()), 1e-8))
        else:
            stress_gap_ratio = float("nan")
    else:
        stress_gap_ratio = float("nan")

    if q_grid is not None:
        # BALS hits exact on almost every cell, so the "hardest cell"
        # for BALS is trivial.  Instead report BALS-warm QAOA's hardest
        # median cell — that's the value the reviewer cares about.
        cells = q_grid[q_grid.method == "QAOA_bals_warm"]
        if len(cells):
            cells_agg = cells.groupby(["q2_skew", "q3_kurt"])["gap"].median()
            hardest = float(cells_agg.max())
        else:
            hardest = float("nan")
    else:
        hardest = float("nan")

    # Absolute median |Delta g| between chi=64 and chi=128 at matched
    # (variant, p, n).  Reported in the scale-robust gap's own units.
    # Using a relative/clipped metric is misleading near the exact-recovery
    # floor: with gaps around 1e-4, a "floor" in the denominator inflates
    # the ratio even when both chi values are indistinguishable from exact.
    mps_chi_absdelta = "N/A"
    if mps_deep is not None and len(mps_deep):
        try:
            piv = (mps_deep.groupby(
                ["variant", "p", "n_qubits", "bond_dim"])
                .normalised_gap.median().unstack("bond_dim"))
            if 64 in piv.columns and 128 in piv.columns:
                ok = piv[[64, 128]].dropna()
                if len(ok):
                    d = (ok[128] - ok[64]).abs().median()
                    # Format as 1 \times 10^{-n} so it reads cleanly in LaTeX.
                    if d > 0:
                        exp = int(np.floor(np.log10(d)))
                        mant = d / (10.0 ** exp)
                        mps_chi_absdelta = (
                            f"{mant:.1f}{{\\times}}10^{{{exp}}}")
                    else:
                        mps_chi_absdelta = "0"
        except Exception:
            pass

    snippets = {
        "DJINSTANCES": f"{dj_instances}",
        "SYNTHINSTANCES": f"{synth_instances}",
        "TOTALINSTANCES": f"{total_instances}",
        "BALSEXACTRATEPERCENT": f"{bals_exact_rate:.0f}\\%",
        "BALSMEDIANGAP": f"{bals_median_gap:.4f}",
        "BALSWARMPONEMEDIANGAP": f"{bw_median_gap:.4f}",
        "STRESSGAPRATIO": f"{stress_gap_ratio:.1f}",
        "QGRIDHARDESTGAP": f"{hardest:.4f}",
        "MPSCHIABSDELTA": mps_chi_absdelta,
    }
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in snippets.items()]
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out_path).write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path}")
    for k, v in snippets.items():
        print(f"  \\{k} = {v}")


def build_q_grid_heatmap(q_grid_csv, fig_path):
    df = pd.read_csv(q_grid_csv)
    # Median gap per (q2, q3, method)
    agg = (df.groupby(["q2_skew", "q3_kurt", "method"])
             .gap.median().reset_index())
    q2s = sorted(agg.q2_skew.unique())
    q3s = sorted(agg.q3_kurt.unique())
    methods_plot = ["BALS", "QAOA_bals_warm"]
    fig, axes = plt.subplots(1, len(methods_plot), figsize=(7.0, 3.0),
                             sharey=True)
    for ax, m in zip(axes, methods_plot):
        sub = agg[agg.method == m].pivot(index="q3_kurt",
                                         columns="q2_skew",
                                         values="gap")
        sub = sub.reindex(index=q3s, columns=q2s)
        im = ax.imshow(sub.values, origin="lower", cmap="viridis",
                       aspect="auto",
                       extent=[q2s[0], q2s[-1], q3s[0], q3s[-1]])
        ax.set_title(m.replace("QAOA_bals_warm",
                               r"QAOA BALS-warm $p{=}1$"))
        ax.set_xlabel(r"$q_2$ (skew pref.)")
        ax.set_ylabel(r"$q_3$ (kurt aversion)")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    fig.suptitle(r"EXP-J: median scale-robust gap across $5{\times}5$ "
                 r"$(q_2, q_3)$ grid")
    fig.tight_layout()
    pathlib.Path(fig_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {fig_path}")


def build_dolan_more_fig(profile_csv, fig_path):
    """Plot rho_s(tau) for every solver on the DJ30 panel.

    Solvers are partitioned into four visual groups so the legend
    stays readable:
      * cluster = {exact, BALS, PT, SA, tabu}      -> solid, heavy
      * other   = {GA, bSB, MILP-round, continuous} -> dashed, medium
      * QAOA    = {vanilla, BALS-warm, Egger-warm}  -> dotted, thin
      * ablations (bals_no_*, bals_single_start)    -> dash-dot, light
    Colour palette is distinct within group.  The legend prints
    $\\rho_s(1)$ next to each entry so the ordering at the left edge
    matches the ordering reported in Table~II / the log.
    """
    if not pathlib.Path(profile_csv).exists():
        print(f"Skipping {fig_path}: {profile_csv} missing")
        return
    prof = pd.read_csv(profile_csv)
    if prof.empty:
        print(f"Skipping {fig_path}: empty {profile_csv}")
        return

    # Group assignments (order within group = rho_s(1) descending).
    GROUPS = {
        "cluster":   {"exact", "BALS", "PT", "SA", "tabu"},
        "other":     {"GA", "bSB", "MILP-round", "continuous"},
        "QAOA":      {"QAOA (vanilla)", "QAOA (BALS-warm)",
                      "QAOA (Egger-warm)"},
    }
    STYLE = {
        "cluster":   dict(linestyle="-",  linewidth=2.2, alpha=0.95),
        "other":     dict(linestyle="--", linewidth=1.5, alpha=0.85),
        "QAOA":      dict(linestyle=":",  linewidth=1.6, alpha=0.9),
        "ablation":  dict(linestyle="-.", linewidth=1.0, alpha=0.65),
    }
    PALETTE = {
        "cluster": ["#000000", "#d62728", "#1f77b4",
                    "#2ca02c", "#9467bd"],         # exact=black, BALS=red, PT=blue, SA=green, tabu=purple
        "other":   ["#ff7f0e", "#8c564b", "#e377c2", "#7f7f7f"],
        "QAOA":    ["#17becf", "#bcbd22", "#cc66cc"],
        "ablation": ["#aaaaaa"] * 5,
    }

    def classify(solver):
        for grp, members in GROUPS.items():
            if solver in members:
                return grp
        return "ablation"

    rho1 = (prof[prof.tau == prof.tau.min()]
            .sort_values("rho", ascending=False))
    # Build an ordered list per group (descending rho(1)), which
    # determines both legend order and palette assignment.
    group_order = {grp: [] for grp in STYLE}
    for solver in rho1.solver:
        group_order[classify(solver)].append(solver)

    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    legend_handles = []
    for grp in ["cluster", "other", "QAOA", "ablation"]:
        palette = PALETTE[grp]
        for i, solver in enumerate(group_order[grp]):
            sub = prof[prof.solver == solver].sort_values("tau")
            if sub.empty:
                continue
            colour = palette[i % len(palette)]
            rho1_val = float(sub.iloc[0].rho)
            label = rf"{solver} ($\rho{{=}}{rho1_val:.2f}$)"
            h, = ax.plot(sub.tau, sub.rho, color=colour, label=label,
                         **STYLE[grp])
            legend_handles.append(h)

    ax.set_xscale("log")
    ax.set_xlabel(r"performance ratio $\tau$")
    ax.set_ylabel(r"$\rho_s(\tau)$")
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlim(1.0, prof.tau.max())
    ax.axvline(1.0, color="k", alpha=0.25, linewidth=0.8)
    ax.grid(alpha=0.3, linestyle=":")
    ax.legend(handles=legend_handles, frameon=False, fontsize=6.5,
              ncol=2, loc="lower right", handlelength=2.4,
              columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {fig_path}")


def build_mps_deep_fig(mps_csv, fig_path):
    """EXP-K figure: median gap vs qubit count.

    Colour encodes $(p, \\chi)$ so vanilla/BALS-warm pairs share colour;
    linestyle (dashed=vanilla, solid=BALS-warm) encodes variant to match
    the caption in main_tqe.tex.  Integer ticks on x.
    """
    if not pathlib.Path(mps_csv).exists():
        print(f"Skipping {fig_path}: {mps_csv} missing")
        return
    df = pd.read_csv(mps_csv)
    if df.empty:
        print(f"Skipping {fig_path}: empty {mps_csv}")
        return
    # Stable colour per (p, chi)
    palette = {
        (2, 64):  "#1f77b4",  # blue
        (3, 64):  "#2ca02c",  # green
        (2, 128): "#ff7f0e",  # orange
        (3, 128): "#d62728",  # red
    }

    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    legend_entries = []
    for (p, chi), sub in df.groupby(["p", "bond_dim"]):
        colour = palette.get((int(p), int(chi)), None)
        for variant, v_sub in sub.groupby("variant"):
            med = v_sub.groupby("n_qubits").normalised_gap.median().sort_index()
            is_warm = variant == "bals_warmstart"
            ls = "-" if is_warm else "--"
            v_label = "BALS-warm" if is_warm else "vanilla"
            label = rf"{v_label}, $p{{=}}{int(p)}$, $\chi{{=}}{int(chi)}$"
            ax.plot(med.index, med.values.clip(min=1e-6), ls, marker="o",
                    color=colour, label=label, linewidth=1.4, markersize=4)

    ax.set_yscale("log")
    ax.set_xlabel(r"qubit count $n$")
    ax.set_ylabel(r"median scale-robust gap $g(\hat z)$")
    ax.set_xticks(sorted(df.n_qubits.unique()))
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    ax.grid(alpha=0.3, linestyle=":")
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {fig_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classical-csv", default="results/classical.csv")
    ap.add_argument("--qaoa-csv", default="results/qaoa.csv")
    ap.add_argument("--synth-csv", default="results/synth_all.csv")
    ap.add_argument("--q-grid-csv", default="results/q_grid.csv")
    ap.add_argument("--mps-deep-csv", default="results/mps_scaling_deep.csv")
    ap.add_argument("--bootstrap-csv", default="results/bootstrap_ci.csv")
    ap.add_argument("--dolan-more-csv",
                    default="results/dolan_more_profile_dj30.csv")
    ap.add_argument("--fig-dir", default="../paper/figures")
    ap.add_argument("--snippets-out", default="../paper/tables/snippets_tqe.tex")
    args = ap.parse_args()

    build_snippets(args.snippets_out, args.classical_csv, args.qaoa_csv,
                   args.synth_csv, args.q_grid_csv, args.bootstrap_csv,
                   mps_deep_csv=args.mps_deep_csv)
    build_q_grid_heatmap(args.q_grid_csv,
                         pathlib.Path(args.fig_dir) / "fig_q_grid_heatmap.pdf")
    build_mps_deep_fig(args.mps_deep_csv,
                       pathlib.Path(args.fig_dir) / "fig_mps_scaling_deep.pdf")
    build_dolan_more_fig(args.dolan_more_csv,
                         pathlib.Path(args.fig_dir) / "fig_dolan_more.pdf")


if __name__ == "__main__":
    main()
