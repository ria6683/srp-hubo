"""Stage 24: rigorous statistical analysis for TQE submission.

Produces pairwise Wilcoxon signed-rank tests with Holm-Bonferroni
adjustment, rank-biserial effect sizes, exact-hit Wilson-score CIs,
and bootstrap CIs combining DJ30 + synthetic results.  Output goes
into paper/tables/tab_wilcoxon.tex and an aggregated summary CSV.

Comparison family (6 tests, Holm-Bonferroni across family):
    1. BALS vs. SA
    2. BALS vs. GA
    3. BALS vs. bSB
    4. BALS vs. QAOA_bals_warm (p=1)
    5. QAOA_bals_warm p=1 vs. QAOA_bals_warm p=3   (non-monotonic check)
    6. QAOA_vanilla p=1 vs. QAOA_bals_warm p=1   (warm-start benefit)

Also produces tab_synth.tex summarising per-regime results.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy import stats


N_BOOT = 10_000
RNG = np.random.default_rng(20260418)


def holm_bonferroni(pvals):
    """Return Holm-Bonferroni-adjusted p-values (same ordering as input)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running_max = 0.0
    for rank, idx in enumerate(order):
        scale = m - rank
        adj_p = p[idx] * scale
        running_max = max(running_max, adj_p)
        adj[idx] = min(running_max, 1.0)
    return adj


def rank_biserial(a, b):
    """Compute rank-biserial correlation for paired samples.

    Positive r means `a` tends to exceed `b`.  For optimisation gaps
    (lower is better), positive r means `a` is worse than `b`.
    """
    d = np.asarray(a) - np.asarray(b)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    signed_ranks = stats.rankdata(np.abs(d)) * np.sign(d)
    return float(signed_ranks.sum() /
                 (len(d) * (len(d) + 1) / 2))


def wilson_ci(k, n, z=1.96):
    """Wilson-score confidence interval for a Bernoulli parameter."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def boot_median(x, n_boot=N_BOOT, alpha=0.05, rng=None):
    rng = rng or RNG
    x = np.asarray(x)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    meds = np.median(x[idx], axis=1)
    return (float(np.median(x)),
            float(np.quantile(meds, alpha / 2)),
            float(np.quantile(meds, 1 - alpha / 2)))


def load_paired(qaoa_csv, cla_csv):
    """Build a per-instance wide table of gaps for every method we need."""
    qaoa = pd.read_csv(qaoa_csv)
    cla = pd.read_csv(cla_csv)

    # Classical wide table
    cla_wide = (cla.pivot_table(index="instance_id", columns="method",
                                 values="gap").reset_index())
    cla_wide.columns.name = None
    cla_wide.rename(columns={"bals": "gap_bals", "sa": "gap_sa",
                              "ga": "gap_ga",
                              "simulated_bifurcation": "gap_bsb"},
                     inplace=True)

    # QAOA wide: bals_warm p=1, p=3 and vanilla p=1.  Method column is
    # "qaoa_bals_warm_p1", "qaoa_bals_warm_p3", "qaoa_vanilla_p1".
    bw1 = qaoa[qaoa.method == "qaoa_bals_warm_p1"][["instance_id", "gap"]]
    bw1 = bw1.rename(columns={"gap": "gap_bw_p1"})
    bw3 = qaoa[qaoa.method == "qaoa_bals_warm_p3"][["instance_id", "gap"]]
    bw3 = bw3.rename(columns={"gap": "gap_bw_p3"})
    v = qaoa[qaoa.method == "qaoa_vanilla_p1"][["instance_id", "gap"]]
    v_wide = v.rename(columns={"gap": "gap_vanilla_p1"})

    merged = (cla_wide
              .merge(bw1, on="instance_id", how="inner")
              .merge(bw3, on="instance_id", how="inner")
              .merge(v_wide, on="instance_id", how="inner"))
    return merged


def compare(pairs, names, labels):
    """Run Wilcoxon signed-rank + rank-biserial + medians on each pair."""
    rows = []
    raw_ps = []
    for (a, b), name, label in zip(pairs, names, labels):
        a = a.dropna().values
        b = b.dropna().values
        # align: both must have same length (they come from same pivot)
        if len(a) != len(b):
            m = min(len(a), len(b))
            a, b = a[:m], b[:m]
        try:
            W, p = stats.wilcoxon(a, b, zero_method="wilcox",
                                  alternative="two-sided")
            r = rank_biserial(a, b)
        except ValueError:
            W, p, r = 0.0, 1.0, 0.0
        raw_ps.append(p)
        med_a, lo_a, hi_a = boot_median(a)
        med_b, lo_b, hi_b = boot_median(b)
        rows.append({
            "comparison": name,
            "label_latex": label,
            "n": len(a),
            "median_a": med_a,
            "median_b": med_b,
            "p_raw": p,
            "W": float(W),
            "rank_biserial": r,
        })
    adj = holm_bonferroni([r["p_raw"] for r in rows])
    for row, p_adj in zip(rows, adj):
        row["p_holm"] = p_adj
    return rows


def build_tables(qaoa_csv, cla_csv, out_dir):
    merged = load_paired(qaoa_csv, cla_csv)
    pairs = [
        (merged.gap_bals, merged.gap_sa),
        (merged.gap_bals, merged.gap_ga),
        (merged.gap_bals, merged.gap_bsb),
        (merged.gap_bals, merged.gap_bw_p1),
        (merged.gap_bw_p1, merged.gap_bw_p3),
        (merged.gap_vanilla_p1, merged.gap_bw_p1),
    ]
    names = [
        "BALS vs SA", "BALS vs GA", "BALS vs bSB",
        "BALS vs BALS-warm(p=1)",
        "BALS-warm(p=1) vs BALS-warm(p=3)",
        "QAOA vanilla(p=1) vs BALS-warm(p=1)",
    ]
    labels = [
        r"BALS vs. SA", r"BALS vs. GA", r"BALS vs. bSB",
        r"BALS vs. QAOA-warm $p{=}1$",
        r"QAOA-warm $p{=}1$ vs. $p{=}3$",
        r"QAOA vanilla vs.\ warm $p{=}1$",
    ]
    rows = compare(pairs, names, labels)

    df = pd.DataFrame(rows)
    df.to_csv(pathlib.Path(out_dir) / "wilcoxon.csv", index=False)

    # Self-contained LaTeX table fragment — \input directly from main_tqe.tex.
    data_lines = []
    for r in rows:
        p_txt = (r"$<\!10^{-4}$" if r["p_holm"] < 1e-4
                 else f"{r['p_holm']:.3f}")
        eff_txt = f"{r['rank_biserial']:+.2f}"
        data_lines.append(f"{r['label_latex']} & {p_txt} & {eff_txt} \\\\")
    preamble = [
        r"\begin{table}[t]",
        r"\caption{Pairwise Wilcoxon signed-rank tests on per-instance gap.",
        r"$p$ is Holm--Bonferroni-adjusted across the $6$-comparison family.",
        r"\emph{Effect} is rank-biserial $r$; negative $r$ favours the first method.}",
        r"\label{tab:wilcoxon}",
        r"\centering",
        r"\begin{tabular}{lll}",
        r"\toprule",
        r"Comparison & $p_{\text{adj}}$ & $r$ \\",
        r"\midrule",
    ]
    postamble = [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    tex_path = pathlib.Path("../paper/tables/tab_wilcoxon.tex")
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text(
        "\n".join(preamble + data_lines + postamble) + "\n")
    print(f"Wrote {tex_path}")

    # Exact-hit rate Wilson CIs
    ex_rows = []
    for col in ["gap_bals", "gap_sa", "gap_ga", "gap_bsb",
                "gap_bw_p1", "gap_bw_p3", "gap_vanilla_p1"]:
        arr = merged[col].dropna().values
        n = len(arr)
        k = int((arr < 1e-6).sum())
        lo, hi = wilson_ci(k, n)
        ex_rows.append({
            "method": col.replace("gap_", ""),
            "n": n, "k_exact": k,
            "rate": k / n if n else np.nan,
            "ci_lo": lo, "ci_hi": hi,
        })
    pd.DataFrame(ex_rows).to_csv(
        pathlib.Path(out_dir) / "exact_hit_wilson.csv", index=False)
    print(f"Wrote {out_dir}/exact_hit_wilson.csv")

    return rows


def build_synth_table(synth_dir):
    synth_path = pathlib.Path(synth_dir) / "synth_all.csv"
    if not synth_path.exists():
        print(f"No synth_all.csv at {synth_path}, skipping synth table")
        return None
    df = pd.read_csv(synth_path)
    summary_rows = []
    for regime, reg_df in df.groupby("regime"):
        for method, sub in reg_df.groupby("method"):
            med, lo, hi = boot_median(sub.gap.values)
            summary_rows.append({
                "regime": regime,
                "method": method,
                "n": len(sub),
                "median": med,
                "ci_lo": lo,
                "ci_hi": hi,
                "exact_rate": float((sub.gap < 1e-6).mean()),
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(pathlib.Path(synth_dir) / "synth_summary.csv", index=False)

    # Build LaTeX table: rows = methods, cols = regimes
    piv_med = summary.pivot(index="method", columns="regime", values="median")
    piv_ex = summary.pivot(index="method", columns="regime",
                           values="exact_rate")
    method_order = ["BALS", "SA", "GA", "bSB", "QAOA_bals_warm"]
    present = [m for m in method_order if m in piv_med.index]
    piv_med = piv_med.loc[present]
    piv_ex = piv_ex.loc[present]

    lines = [
        r"\begin{table}[t]",
        r"\caption{Synthetic-regime summary.  Median scale-robust gap "
        r"and (in parentheses) exact-hit rate.  $N_{\text{inst}}$ per "
        r"regime = "
        + str(int(summary.groupby("regime").n.mean().median())) + r".}",
        r"\label{tab:synth}",
        r"\centering\small",
        r"\begin{tabular}{l" + "r" * len(piv_med.columns) + r"}",
        r"\toprule",
        r"Method & " + " & ".join(piv_med.columns) + r" \\",
        r"\midrule",
    ]
    for m in piv_med.index:
        cells = []
        for r in piv_med.columns:
            med = piv_med.loc[m, r]
            ex = piv_ex.loc[m, r]
            cells.append(f"{med:.4f} ({ex*100:.0f}\\%)")
        pretty = m.replace("QAOA_bals_warm", r"QAOA-warm $p{=}1$")
        lines.append(pretty + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex = "\n".join(lines) + "\n"
    tex_path = pathlib.Path("../paper/tables/tab_synth.tex")
    tex_path.write_text(tex)
    print(f"Wrote {tex_path}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qaoa-csv", default="results/qaoa.csv")
    ap.add_argument("--classical-csv", default="results/classical.csv")
    ap.add_argument("--synth-dir", default="results")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    rows = build_tables(args.qaoa_csv, args.classical_csv, args.out_dir)
    print("\nPairwise Wilcoxon summary:")
    for r in rows:
        print(f"  {r['comparison']:<40} "
              f"median(a)={r['median_a']:.5f} "
              f"median(b)={r['median_b']:.5f} "
              f"p_adj={r['p_holm']:.4f} "
              f"r={r['rank_biserial']:+.3f}")

    build_synth_table(args.synth_dir)


if __name__ == "__main__":
    main()
