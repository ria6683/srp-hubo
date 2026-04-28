"""Stage 24: rigorous statistical analysis for TQE submission (Phase-2 revision).

What changed in v2 (Phase-2 of the major-revision response):

    1. The Holm--Bonferroni family now covers the FULL pairwise ladder
       referenced in the prose (10 comparisons across DJ30), not just the
       6 picked in v1.  This answers R1-M1's "family-of-tests" note.
    2. Every paired Wilcoxon also reports a two-one-sided-test (TOST)
       of equivalence with a pre-registered margin delta = 1e-3 on the
       scale-robust gap g(z).  This replaces the v1 "statistically
       indistinguishable" prose that was contradicted by Table III.
    3. Table III now reports: panel label, sample size n, number of
       non-tied pairs, the W statistic, raw AND Holm-adjusted p-values,
       rank-biserial r, and a TOST equivalence verdict.
    4. Table II now reports bootstrap median CIs and Wilson exact-hit CIs.

The pre-registered TOST margin delta = 1e-3 was chosen before Phase-2
ran: it matches the smallest effect size deemed practically relevant in
the discussion of Figure 3 (a one-part-per-thousand shift in the
scale-robust gap).  The margin is documented in paper/main_tqe.tex
Section VII-A.

Output files:
    results/wilcoxon.csv                    -- full ladder, Wilcoxon + TOST
    results/exact_hit_wilson.csv            -- Wilson CIs for exact-hit rates
    results/synth_summary.csv               -- bootstrap CIs for synth regimes
    paper/tables/tab_wilcoxon.tex           -- Table III (rebuilt)
    paper/tables/tab_synth.tex              -- Table II (rebuilt, with CIs)
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy import stats

from src.analysis import tost_wilcoxon


N_BOOT = 10_000
RNG = np.random.default_rng(20260418)
TOST_DELTA = 1e-3   # pre-registered equivalence margin on g(z)
TOST_ALPHA = 0.05   # one-sided alpha for TOST


def holm_bonferroni(pvals):
    """Return Holm-Bonferroni-adjusted p-values (same ordering as input).

    NaN p-values (fully-tied Wilcoxon) are treated as p = 1 for the
    purposes of multiple-comparison correction: an undefined test
    contributes zero evidence, so adjusted-p should be 1.
    """
    p = np.asarray(pvals, dtype=float)
    p_for_corr = np.where(np.isnan(p), 1.0, p)
    m = len(p_for_corr)
    order = np.argsort(p_for_corr)
    adj = np.empty_like(p_for_corr)
    running_max = 0.0
    for rank, idx in enumerate(order):
        scale = m - rank
        adj_p = p_for_corr[idx] * scale
        running_max = max(running_max, adj_p)
        adj[idx] = min(running_max, 1.0)
    return adj


def rank_biserial(a, b):
    """Matched-pairs rank-biserial correlation (Kerby 2014)."""
    d = np.asarray(a) - np.asarray(b)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    signed_ranks = stats.rankdata(np.abs(d)) * np.sign(d)
    return float(signed_ranks.sum() / (len(d) * (len(d) + 1) / 2))


def wilson_ci(k, n, z=1.96):
    """Wilson-score 95 % CI for a Bernoulli parameter."""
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


# ---------------------------------------------------------------------------
# Panel construction
# ---------------------------------------------------------------------------

def load_ladder(qaoa_csv: str, cla_csv: str) -> pd.DataFrame:
    """Return a wide per-instance table with one column per solver on DJ30.

    Columns: instance_id + one gap column per solver in LADDER.
    """
    qa = pd.read_csv(qaoa_csv)
    cla = pd.read_csv(cla_csv)

    # Classical ladder -- keep mature solvers only (skip ablations).
    # Phase 3 adds `parallel_tempering`; gracefully absent if classical.csv
    # predates the PT integration.
    cla_keep = cla[cla.method.isin([
        "bals", "sa", "ga", "simulated_bifurcation",
        "tabu", "continuous", "exact", "parallel_tempering",
    ])]
    cla_wide = cla_keep.pivot_table(index="instance_id", columns="method",
                                     values="gap").reset_index()
    cla_wide.columns.name = None
    cla_wide = cla_wide.rename(columns={
        "bals": "bals",
        "sa": "sa",
        "ga": "ga",
        "simulated_bifurcation": "bsb",
        "tabu": "tabu",
        "continuous": "continuous",
        "exact": "exact",
        "parallel_tempering": "pt",
    })

    # QAOA ladder -- keep the six headline variants at p=1 and p=3
    qa_keep = qa[qa.method.isin([
        "qaoa_vanilla_p1", "qaoa_warmstart_p1", "qaoa_bals_warm_p1",
        "qaoa_bals_warm_p3", "qaoa_vanilla_p3", "qaoa_warmstart_p3",
    ])]
    qa_wide = qa_keep.pivot_table(index="instance_id", columns="method",
                                   values="gap").reset_index()
    qa_wide.columns.name = None

    merged = cla_wide.merge(qa_wide, on="instance_id", how="inner")
    return merged


# Pairs that appear in the Holm family and on Table III.
# Ordering: (a, b, verbose_name, latex_label)
#
# Convention: negative rank-biserial r means the first (a) solver is
# better (smaller gap).
LADDER_PAIRS = [
    # -------- v1 headline comparisons (kept for traceability) -----------
    ("bals", "sa",      "BALS vs SA",
        r"BALS vs.\ SA"),
    ("bals", "ga",      "BALS vs GA",
        r"BALS vs.\ GA"),
    ("bals", "bsb",     "BALS vs bSB",
        r"BALS vs.\ bSB"),
    ("bals", "qaoa_bals_warm_p1", "BALS vs BALS-warm(p=1)",
        r"BALS vs.\ QAOA-warm $p{=}1$"),
    ("qaoa_bals_warm_p1", "qaoa_bals_warm_p3",
        "BALS-warm(p=1) vs BALS-warm(p=3)",
        r"QAOA-warm $p{=}1$ vs.\ $p{=}3$"),
    ("qaoa_vanilla_p1", "qaoa_bals_warm_p1",
        "QAOA vanilla(p=1) vs BALS-warm(p=1)",
        r"QAOA vanilla vs.\ warm $p{=}1$"),
    # -------- new Phase-2 comparisons that close the v1 ladder gaps -----
    ("bals", "tabu",            "BALS vs tabu",
        r"BALS vs.\ tabu"),
    ("bals", "continuous",      "BALS vs continuous (MILP-round)",
        r"BALS vs.\ MILP-round"),
    ("bals", "exact",           "BALS vs exact",
        r"BALS vs.\ exact"),
    ("qaoa_warmstart_p1", "qaoa_bals_warm_p1",
        "QAOA warmstart(p=1) vs BALS-warm(p=1)",
        r"QAOA Egger-warm vs.\ BALS-warm $p{=}1$"),
    # -------- Phase-3 addition: strengthened classical ladder (R1-M4) -----
    ("bals", "pt",              "BALS vs parallel tempering",
        r"BALS vs.\ PT"),
]


def compare_pairs(merged: pd.DataFrame,
                  pairs=LADDER_PAIRS,
                  delta: float = TOST_DELTA,
                  alpha: float = TOST_ALPHA):
    rows = []
    for col_a, col_b, name, latex_label in pairs:
        if col_a not in merged or col_b not in merged:
            continue
        a = merged[col_a].dropna().to_numpy()
        b = merged[col_b].dropna().to_numpy()
        m = min(len(a), len(b))
        a, b = a[:m], b[:m]
        diffs = a - b
        n_nz = int(np.count_nonzero(diffs))

        try:
            res = stats.wilcoxon(a, b, zero_method="wilcox",
                                 alternative="two-sided")
            W, p_raw = float(res.statistic), float(res.pvalue)
            r = rank_biserial(a, b)
        except ValueError:
            # All ties -- report as a null test
            W, p_raw, r = 0.0, 1.0, 0.0

        med_a, lo_a, hi_a = boot_median(a)
        med_b, lo_b, hi_b = boot_median(b)

        tost = tost_wilcoxon(a, b, delta=delta, alpha=alpha)

        rows.append({
            "comparison": name,
            "label_latex": latex_label,
            "panel": "DJ30",
            "n": len(a),
            "n_nonzero": n_nz,
            "median_a": med_a,
            "median_a_lo": lo_a,
            "median_a_hi": hi_a,
            "median_b": med_b,
            "median_b_lo": lo_b,
            "median_b_hi": hi_b,
            "p_raw": p_raw,
            "W": W,
            "rank_biserial": r,
            "tost_delta": delta,
            "tost_p_lower": tost.p_lower,
            "tost_p_upper": tost.p_upper,
            "tost_p": tost.p_tost,
            "tost_equivalent": tost.equivalent,
        })

    adj = holm_bonferroni([row["p_raw"] for row in rows])
    for row, p_adj in zip(rows, adj):
        row["p_holm"] = float(p_adj)
    return rows


# ---------------------------------------------------------------------------
# LaTeX emission
# ---------------------------------------------------------------------------

def _fmt_p(p: float) -> str:
    if np.isnan(p):
        return "--"
    if p < 1e-4:
        return r"$<\!10^{-4}$"
    if p < 1e-3:
        return r"$<\!10^{-3}$"
    if p < 0.01:
        return f"${p:.3f}$"
    return f"${p:.3f}$"


def _tost_verdict(row) -> str:
    if np.isnan(row["tost_p"]):
        return "n/a"
    if row["tost_equivalent"]:
        return r"equiv.\ ($\delta{=}10^{-3}$)"
    return r"not equiv."


def write_wilcoxon_tex(rows, tex_path: pathlib.Path) -> None:
    preamble = [
        r"\begin{table*}[!tb]",
        r"\centering",
        r"\small",
        r"\caption{Pairwise Wilcoxon signed-rank tests on the DJ30 panel "
        r"($n{=}35$ matched instances).  The Holm--Bonferroni correction "
        r"is applied across the full family of $11$ ladder comparisons "
        r"listed below.  A dash in $p_{\text{raw}}$ indicates a fully-tied "
        r"comparison (all 35 pairs identical); the Holm procedure treats "
        r"such tests as $p{=}1$.  The final column reports the verdict of "
        r"a pre-registered Wilcoxon-based two one-sided tests (TOST) "
        r"equivalence analysis with margin $\delta{=}10^{-3}$ on the "
        r"scale-robust gap $g(\hat z)$ at one-sided $\alpha{=}0.05$.  "
        r"Effect size is the matched-pairs rank-biserial correlation $r$; "
        r"$r<0$ favours the first (left) method.  "
        r"$n_{\ne 0}$ counts non-tied pairs.}",
        r"\label{tab:wilcoxon}",
        r"\begin{tabular}{lccrrrl}",
        r"\toprule",
        (r"Comparison & $n_{\ne 0}$ & $W$ & $p_{\text{raw}}$ "
         r"& $p_{\text{Holm}}$ & $r$ & TOST verdict \\"),
        r"\midrule",
    ]
    lines = []
    for r in rows:
        lines.append(
            f"{r['label_latex']} & "
            f"{r['n_nonzero']} & "
            f"${r['W']:.0f}$ & "
            f"{_fmt_p(r['p_raw'])} & "
            f"{_fmt_p(r['p_holm'])} & "
            f"${r['rank_biserial']:+.2f}$ & "
            f"{_tost_verdict(r)} \\\\"
        )
    postamble = [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text("\n".join(preamble + lines + postamble) + "\n")
    print(f"Wrote {tex_path}")


def write_exact_hit(merged: pd.DataFrame, out_path: pathlib.Path) -> None:
    ex_rows = []
    name_map = {
        "bals": "BALS", "sa": "SA", "ga": "GA", "bsb": "bSB",
        "tabu": "tabu", "continuous": "MILP-round", "exact": "exact",
        "qaoa_vanilla_p1": r"QAOA vanilla $p{=}1$",
        "qaoa_warmstart_p1": r"QAOA Egger-warm $p{=}1$",
        "qaoa_bals_warm_p1": r"QAOA BALS-warm $p{=}1$",
        "qaoa_bals_warm_p3": r"QAOA BALS-warm $p{=}3$",
        "qaoa_vanilla_p3": r"QAOA vanilla $p{=}3$",
        "qaoa_warmstart_p3": r"QAOA Egger-warm $p{=}3$",
    }
    for col in name_map:
        if col not in merged.columns:
            continue
        arr = merged[col].dropna().to_numpy()
        n = len(arr)
        k = int((arr < 1e-6).sum())
        lo, hi = wilson_ci(k, n)
        ex_rows.append({
            "method": col,
            "method_latex": name_map[col],
            "n": n,
            "k_exact": k,
            "rate": k / n if n else np.nan,
            "ci_lo": lo,
            "ci_hi": hi,
        })
    pd.DataFrame(ex_rows).to_csv(out_path, index=False)
    print(f"Wrote {out_path}")
    return ex_rows


# ---------------------------------------------------------------------------
# Synthetic-regime table with CIs
# ---------------------------------------------------------------------------

def build_synth_table(synth_dir: str) -> None:
    synth_path = pathlib.Path(synth_dir) / "synth_all.csv"
    if not synth_path.exists():
        print(f"No synth_all.csv at {synth_path}, skipping synth table")
        return
    df = pd.read_csv(synth_path)
    rows = []
    for regime, reg_df in df.groupby("regime"):
        for method, sub in reg_df.groupby("method"):
            n = len(sub)
            med, lo, hi = boot_median(sub.gap.values)
            k = int((sub.gap.values < 1e-6).sum())
            ci_lo, ci_hi = wilson_ci(k, n)
            rows.append({
                "regime": regime,
                "method": method,
                "n": n,
                "median": med,
                "ci_lo": lo,
                "ci_hi": hi,
                "k_exact": k,
                "exact_rate": k / n,
                "wilson_lo": ci_lo,
                "wilson_hi": ci_hi,
            })
    summary = pd.DataFrame(rows)
    summary.to_csv(pathlib.Path(synth_dir) / "synth_summary.csv", index=False)
    print(f"Wrote {synth_dir}/synth_summary.csv")

    # Build LaTeX table: rows = methods, cols = regimes.  For each cell we
    # show median [lo, hi] \\ exact-hit rate (Wilson 95 %).
    piv = summary.set_index(["method", "regime"])
    method_order = ["BALS", "SA", "GA", "bSB", "QAOA_bals_warm"]
    pretty = {
        "BALS": r"BALS", "SA": r"SA", "GA": r"GA", "bSB": r"bSB",
        "QAOA_bals_warm": r"QAOA BALS-warm $p{=}1$",
    }
    regimes = sorted(summary.regime.unique())
    present_methods = [m for m in method_order if m in summary.method.unique()]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Synthetic-regime summary.  For each (method, regime) "
        r"cell we report median scale-robust gap $g$ with a 95\,\% "
        r"bootstrap CI, and below it the exact-hit rate with a 95\,\% "
        r"Wilson-score CI.  $N_{\text{inst}}$ per regime = "
        + str(int(summary.groupby("regime").n.mean().median())) + r".}",
        r"\label{tab:synth}",
        r"\begin{tabular}{l" + "c" * len(regimes) + r"}",
        r"\toprule",
        r"Method & " + " & ".join(regimes) + r" \\",
        r"\midrule",
    ]
    for m in present_methods:
        med_cells, ex_cells = [], []
        for reg in regimes:
            if (m, reg) in piv.index:
                row = piv.loc[(m, reg)]
                med_cells.append(
                    f"{row['median']:.4f} "
                    f"[{row['ci_lo']:.4f},\\,{row['ci_hi']:.4f}]"
                )
                ex_cells.append(
                    f"{100 * row['exact_rate']:.0f}\\% "
                    f"[{100*row['wilson_lo']:.0f},\\,"
                    f"{100*row['wilson_hi']:.0f}]"
                )
            else:
                med_cells.append("--")
                ex_cells.append("--")
        lines.append(pretty[m] + " & " + " & ".join(med_cells) + r" \\")
        lines.append(r"\quad\emph{(exact-hit)} & "
                     + " & ".join(ex_cells) + r" \\[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    tex_path = pathlib.Path("../paper/tables/tab_synth.tex")
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {tex_path}")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qaoa-csv", default="results/qaoa.csv")
    ap.add_argument("--classical-csv", default="results/classical.csv")
    ap.add_argument("--synth-dir", default="results")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    merged = load_ladder(args.qaoa_csv, args.classical_csv)
    rows = compare_pairs(merged)

    # CSV ledger of every pair, including TOST internals.
    out_csv = pathlib.Path(args.out_dir) / "wilcoxon.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}")

    write_wilcoxon_tex(rows, pathlib.Path("../paper/tables/tab_wilcoxon.tex"))
    write_exact_hit(merged, pathlib.Path(args.out_dir) / "exact_hit_wilson.csv")

    print("\nPairwise Wilcoxon + TOST summary (DJ30 panel):")
    for r in rows:
        eq = "EQUIV" if r["tost_equivalent"] else "diff"
        print(f"  {r['comparison']:<50} "
              f"n_nz={r['n_nonzero']:>2} W={r['W']:.0f} "
              f"p_raw={r['p_raw']:.3g} p_holm={r['p_holm']:.3g} "
              f"r={r['rank_biserial']:+.2f} "
              f"tost({TOST_DELTA:.0e})={r['tost_p']:.3g} [{eq}]")

    build_synth_table(args.synth_dir)


if __name__ == "__main__":
    main()
