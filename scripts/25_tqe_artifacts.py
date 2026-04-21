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


def build_mps_deep_fig(mps_csv, fig_path):
    if not pathlib.Path(mps_csv).exists():
        print(f"Skipping {fig_path}: {mps_csv} missing")
        return
    df = pd.read_csv(mps_csv)
    if df.empty:
        print(f"Skipping {fig_path}: empty {mps_csv}")
        return
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    for (variant, p, chi), sub in df.groupby(["variant", "p", "bond_dim"]):
        key = f"{variant[:6]} p={p} chi={chi}"
        med = sub.groupby("n_qubits").normalised_gap.median().sort_index()
        ls = "-" if variant == "bals_warmstart" else "--"
        ax.plot(med.index, med.values.clip(min=1e-6), ls, marker="o",
                label=key)
    ax.set_yscale("log")
    ax.set_xlabel("qubit count $n$")
    ax.set_ylabel("median scale-robust gap")
    ax.set_title("EXP-K: MPS-QAOA scaling deep")
    ax.legend(frameon=False, fontsize=7, ncol=2)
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


if __name__ == "__main__":
    main()
