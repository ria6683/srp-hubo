"""Stage 19: bootstrap CIs + non-monotonic p diagnosis (EXP-I).

Reviewer's requirement 3: report 95% bootstrap CIs on median gap for the
QAOA variants.  Additionally, explain why BALS-warm p=3 is worse than
BALS-warm p=1 on the default configuration: is it an optimizer-budget
artefact (higher p means more parameters at matched eval budget), a
statevector-landscape artefact (deeper circuits -> more local minima),
or a per-instance outlier issue?

Outputs:
    results/bootstrap_ci.csv           -- per method, per-p: median,
        mean, 2.5%/97.5% bootstrap CI, and fraction exact-f*.
    results/post_bals_nonmonotonic.csv -- per-instance BALS-warm p=1 vs
        p=2 vs p=3 gaps + delta columns.
    paper/figures/fig_bootstrap_ci.pdf -- CI plot.
    paper/figures/fig_bals_warm_nonmono.pdf -- per-instance scatter
        with paired-line segments.

Usage:
    python scripts/19_bootstrap_variance.py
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


RNG_BOOT = np.random.default_rng(20260418)
N_BOOT = 10_000


def bootstrap_median_ci(x: np.ndarray, n_boot: int = N_BOOT,
                         alpha: float = 0.05) -> tuple[float, float, float]:
    """Return (median, lo, hi) at 1-alpha confidence."""
    x = np.asarray(x)
    idx = RNG_BOOT.integers(0, len(x), size=(n_boot, len(x)))
    meds = np.median(x[idx], axis=1)
    lo = float(np.quantile(meds, alpha / 2))
    hi = float(np.quantile(meds, 1 - alpha / 2))
    return float(np.median(x)), lo, hi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qaoa-csv", default="results/qaoa.csv")
    ap.add_argument("--classical-csv", default="results/classical.csv")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--fig-dir", default="../paper/figures")
    args = ap.parse_args()

    out = pathlib.Path(args.out_dir)
    fd = pathlib.Path(args.fig_dir)
    fd.mkdir(parents=True, exist_ok=True)

    qaoa = pd.read_csv(args.qaoa_csv)
    cla = pd.read_csv(args.classical_csv)

    # ---------------------------------------------------------------
    # Bootstrap CI per method across instances.  For QAOA use
    # (method, p).  For classical use method.
    # ---------------------------------------------------------------
    rows = []
    for (method, p), sub in qaoa.groupby(["method", "p"]):
        med, lo, hi = bootstrap_median_ci(sub["gap"].values)
        rows.append({
            "method": method, "p": p,
            "n_instances": len(sub),
            "median_gap": med, "ci_lo": lo, "ci_hi": hi,
            "mean_gap": float(sub["gap"].mean()),
            "exact_rate": float((sub["gap"] < 1e-6).mean()),
        })
    for method, sub in cla.groupby("method"):
        med, lo, hi = bootstrap_median_ci(sub["gap"].values)
        rows.append({
            "method": method, "p": np.nan,
            "n_instances": len(sub),
            "median_gap": med, "ci_lo": lo, "ci_hi": hi,
            "mean_gap": float(sub["gap"].mean()),
            "exact_rate": float((sub["gap"] < 1e-6).mean()),
        })
    ci_df = pd.DataFrame(rows).sort_values(["method", "p"])
    ci_df.to_csv(out / "bootstrap_ci.csv", index=False)
    print(f"Wrote {len(ci_df)} rows to {out / 'bootstrap_ci.csv'}")

    # ---------------------------------------------------------------
    # Non-monotonic p for BALS-warm
    # ---------------------------------------------------------------
    bw = qaoa[qaoa.method.str.startswith("qaoa_bals_warm")].copy()
    piv = bw.pivot_table(
        index=["instance_id", "n_qubits"],
        columns="p",
        values="gap",
    ).reset_index()
    piv.columns = ["instance_id", "n_qubits", "gap_p1", "gap_p2", "gap_p3"]
    piv["delta_p1_to_p2"] = piv["gap_p2"] - piv["gap_p1"]
    piv["delta_p1_to_p3"] = piv["gap_p3"] - piv["gap_p1"]
    piv["delta_p2_to_p3"] = piv["gap_p3"] - piv["gap_p2"]
    piv.to_csv(out / "post_bals_nonmonotonic.csv", index=False)

    print("\nBALS-warm non-monotonic analysis:")
    print(f"  p=1 median: {piv.gap_p1.median():.6f}, mean: {piv.gap_p1.mean():.6f}")
    print(f"  p=2 median: {piv.gap_p2.median():.6f}, mean: {piv.gap_p2.mean():.6f}")
    print(f"  p=3 median: {piv.gap_p3.median():.6f}, mean: {piv.gap_p3.mean():.6f}")
    print(f"  Instances where p=3 > p=1: "
          f"{(piv.delta_p1_to_p3 > 1e-8).sum()}/{len(piv)}")
    print(f"  Instances where p=3 < p=1: "
          f"{(piv.delta_p1_to_p3 < -1e-8).sum()}/{len(piv)}")
    print(f"  Instances where tied:       "
          f"{(piv.delta_p1_to_p3.abs() <= 1e-8).sum()}/{len(piv)}")
    print(f"  delta_p1_to_p3 mean: {piv.delta_p1_to_p3.mean():.6f}, "
          f"std: {piv.delta_p1_to_p3.std():.6f}")

    # ---------------------------------------------------------------
    # Figure 1: bootstrap CI plot
    # ---------------------------------------------------------------
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    qaoa_methods = [m for m in ci_df.method.unique() if "qaoa" in m]
    ordering = (sorted([m for m in qaoa_methods if "bals_warm" in m]) +
                sorted([m for m in qaoa_methods if "warmstart" in m and "bals" not in m]) +
                sorted([m for m in qaoa_methods if "vanilla" in m]) +
                sorted([m for m in qaoa_methods if m not in set(qaoa_methods) -
                        set([x for x in qaoa_methods if "xy" in x or "dicke" in x or "uotila" in x])]))
    ordering = list(dict.fromkeys(ordering))
    remainder = [m for m in qaoa_methods if m not in ordering]
    ordering += remainder
    classical_order = ["bals", "sa", "ga", "bsb"]
    shown = [m for m in classical_order if m in ci_df.method.unique()]
    ordering = shown + ordering

    # Only rows whose method is in `ordering`:
    sub = ci_df[ci_df.method.isin(ordering)].copy()
    sub["ord"] = sub["method"].apply(lambda m: ordering.index(m))
    sub = sub.sort_values("ord")
    y = np.arange(len(sub))[::-1]
    colors = ["#1f77b4" if "bals" in m and "warm" not in m else
              "#ff7f0e" if "sa" == m else
              "#9467bd" if "ga" == m else
              "#8c564b" if "bsb" == m else
              "#2ca02c" if "bals_warm" in m else
              "#d62728" if "vanilla" in m else
              "#7f7f7f"
              for m in sub.method]
    ax.errorbar(sub.median_gap.clip(lower=1e-6), y,
                xerr=[sub.median_gap.clip(lower=1e-6) - sub.ci_lo.clip(lower=1e-6),
                      sub.ci_hi.clip(lower=1e-6) - sub.median_gap.clip(lower=1e-6)],
                fmt="o", ecolor="grey", capsize=3, markersize=5,
                mfc="white", mec="black")
    for yi, (_, r) in zip(y, sub.iterrows()):
        ax.plot(max(r.median_gap, 1e-6), yi, "o",
                color="black", markersize=3)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{m}" + (f" p={int(p)}" if not pd.isna(p) else "")
                         for m, p in zip(sub.method, sub.p)],
                        fontsize=7)
    ax.set_xlabel(r"Median scale-robust gap (95\% bootstrap CI)")
    ax.set_title(r"EXP-I: Median gap with 10,000-bootstrap 95\% CI, "
                  r"N={} instances".format(int(sub.n_instances.iloc[0])))
    ax.axvline(1e-6, color="grey", linewidth=0.5, linestyle=":")
    ax.grid(axis="x", which="both", alpha=0.3, linestyle=":")
    fig.tight_layout()
    fig.savefig(fd / "fig_bootstrap_ci.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {fd / 'fig_bootstrap_ci.pdf'}")

    # ---------------------------------------------------------------
    # Figure 2: BALS-warm non-monotonic per-instance scatter
    # ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    piv_sort = piv.sort_values("gap_p1").reset_index(drop=True)
    xs = np.arange(len(piv_sort))
    for col, color, label in [
        ("gap_p1", "#1f77b4", "p=1"),
        ("gap_p2", "#ff7f0e", "p=2"),
        ("gap_p3", "#d62728", "p=3"),
    ]:
        ax.plot(xs, piv_sort[col].clip(lower=1e-6), "o",
                color=color, label=label, markersize=4, alpha=0.8)

    # Draw a segment for each instance connecting p=1 to p=3
    for i in range(len(piv_sort)):
        ys = [piv_sort.gap_p1.iloc[i], piv_sort.gap_p2.iloc[i],
              piv_sort.gap_p3.iloc[i]]
        ax.plot([i, i, i], [max(y, 1e-6) for y in ys],
                color="grey", linewidth=0.3, alpha=0.5)

    ax.axhline(1e-6, color="grey", linewidth=0.5, linestyle=":",
               label="exact $f^\\star$")
    ax.set_yscale("log")
    ax.set_xlabel(r"Instance (sorted by BALS-warm $p{=}1$ gap)")
    ax.set_ylabel(r"Scale-robust gap")
    ax.set_title(r"EXP-I: BALS-warm QAOA per-instance gap at $p\in\{1,2,3\}$")
    ax.legend(frameon=False, loc="upper left", ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(fd / "fig_bals_warm_nonmono.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {fd / 'fig_bals_warm_nonmono.pdf'}")


if __name__ == "__main__":
    main()
