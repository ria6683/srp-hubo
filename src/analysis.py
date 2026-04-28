"""Paired-test aggregation + LaTeX table / figure generation."""
from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Paired Wilcoxon
# ---------------------------------------------------------------------------

@dataclass
class PairTest:
    baseline: str
    method: str
    n: int
    median_baseline: float
    median_method: float
    statistic: float
    p_value: float
    alternative: str
    direction: str  # "method_better" or "baseline_better" or "tie"


# ---------------------------------------------------------------------------
# Wilcoxon-based TOST for equivalence
# ---------------------------------------------------------------------------

@dataclass
class TOSTResult:
    """Result of a paired two-one-sided-test of equivalence.

    Equivalence is declared (``equivalent=True``) when BOTH one-sided
    Wilcoxon signed-rank tests reject at level ``alpha``.  ``p_tost`` is
    the larger of the two one-sided p-values: it is the standard TOST
    summary p-value.
    """
    delta: float
    alpha: float
    n: int
    n_nonzero: int
    p_lower: float  # H0: median(a-b) <= -delta  (test requires positive shift)
    p_upper: float  # H0: median(a-b) >= +delta  (test requires negative shift)
    p_tost: float
    equivalent: bool
    median_diff: float


def tost_wilcoxon(a: np.ndarray, b: np.ndarray,
                  delta: float,
                  alpha: float = 0.05) -> TOSTResult:
    """Paired Wilcoxon-based TOST.

    For each direction we shift the paired-difference vector by ``delta``
    and run a one-sided signed-rank test:

      * ``p_upper`` tests whether ``median(a-b) < +delta`` (i.e. ``a`` is
        not *worse* than ``b`` by more than the equivalence margin).
      * ``p_lower`` tests whether ``median(a-b) > -delta`` (i.e. ``a`` is
        not *better* than ``b`` by more than the equivalence margin).

    Equivalence is claimed at level ``alpha`` when both p-values reject.
    ``delta`` is pre-registered; for scale-robust gaps we use
    ``delta = 1e-3`` throughout the paper.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    if len(d) < 3 or delta <= 0.0:
        return TOSTResult(delta=delta, alpha=alpha, n=len(d),
                          n_nonzero=0,
                          p_lower=float("nan"), p_upper=float("nan"),
                          p_tost=float("nan"),
                          equivalent=False,
                          median_diff=float(np.median(d)) if len(d) else float("nan"))

    nz = int(np.count_nonzero(d))
    # Upper test: H0: shift >= +delta vs H1: shift < +delta.
    # We subtract +delta so that "a - b - delta" should be negative under H1.
    d_upper = d - delta
    # Lower test: H0: shift <= -delta vs H1: shift > -delta.
    # We subtract -delta so that "a - b + delta" should be positive under H1.
    d_lower = d + delta

    try:
        p_upper = float(stats.wilcoxon(d_upper, alternative="less",
                                       zero_method="wilcox").pvalue)
    except ValueError:
        p_upper = float("nan")
    try:
        p_lower = float(stats.wilcoxon(d_lower, alternative="greater",
                                       zero_method="wilcox").pvalue)
    except ValueError:
        p_lower = float("nan")

    if np.isnan(p_upper) or np.isnan(p_lower):
        p_tost = float("nan")
        equivalent = False
    else:
        p_tost = float(max(p_upper, p_lower))
        equivalent = (p_upper < alpha) and (p_lower < alpha)

    return TOSTResult(delta=delta, alpha=alpha, n=len(d),
                      n_nonzero=nz,
                      p_lower=p_lower, p_upper=p_upper,
                      p_tost=p_tost, equivalent=equivalent,
                      median_diff=float(np.median(d)))


def wilcoxon_paired(df: pd.DataFrame, metric: str,
                    method: str, baseline: str,
                    alternative: str = "less") -> PairTest:
    """Paired one-sided Wilcoxon signed-rank on (method - baseline).

    `alternative="less"` tests whether `method` is *smaller* (better for a
    minimisation metric) than `baseline`.  Returns raw statistic + median
    comparison + p-value, never swapping signs silently.
    """
    piv = df.pivot(index="instance_id", columns="method", values=metric).dropna(
        subset=[method, baseline]
    )
    if piv.empty or len(piv) < 3:
        return PairTest(baseline, method, 0, np.nan, np.nan, np.nan, np.nan,
                        alternative, "insufficient_data")

    a = piv[method].to_numpy()
    b = piv[baseline].to_numpy()
    differences = a - b
    try:
        res = stats.wilcoxon(differences, alternative=alternative,
                             zero_method="wilcox")
        stat, p = float(res.statistic), float(res.pvalue)
    except ValueError:
        stat, p = np.nan, np.nan

    med_a, med_b = float(np.median(a)), float(np.median(b))
    if np.isnan(p):
        direction = "tie"
    elif med_a < med_b:
        direction = "method_better"
    elif med_a > med_b:
        direction = "baseline_better"
    else:
        direction = "tie"
    return PairTest(baseline, method, len(a), med_b, med_a, stat, p,
                    alternative, direction)


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def summary_table(df: pd.DataFrame, metric: str = "gap") -> pd.DataFrame:
    agg = (df.groupby("method")[metric]
             .agg(["median", "mean", "std", "count",
                   lambda x: x.quantile(0.25),
                   lambda x: x.quantile(0.75),
                   "max"]).reset_index())
    agg.columns = ["method", "median", "mean", "std", "n", "q25", "q75", "max"]
    return agg.sort_values("median").reset_index(drop=True)


def feasibility_table(df: pd.DataFrame) -> pd.DataFrame:
    agg = (df.groupby("method")
             .agg(feasibility_rate=("feasible_95_105",
                                    lambda s: 100 * np.mean(s.astype(float))),
                  median_budget_error=("utilisation",
                                       lambda s: 100 * np.median((s - 1.0).abs())),
                  count=("instance_id", "size"))
             .reset_index())
    return agg.sort_values("feasibility_rate", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# LaTeX helpers
# ---------------------------------------------------------------------------

def _fmt_p(p: float) -> str:
    if np.isnan(p):
        return "--"
    if p < 1e-12:
        return "<1\\mathrm{e}{-12}"
    return f"{p:.2e}"


def summary_to_latex(df: pd.DataFrame, caption: str, label: str,
                     metric: str = "gap") -> str:
    lines = [
        r"\begin{table*}[!tb]", r"\centering", r"\small",
        fr"\caption{{{caption}}}", fr"\label{{{label}}}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Method & Median & Mean & Std. & $Q_{25}$ & $Q_{75}$ & Max & $n$ \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(
            fr"{row['method']} & {row['median']:.3f} & {row['mean']:.3f} & "
            fr"{row['std']:.3f} & {row['q25']:.3f} & {row['q75']:.3f} & "
            fr"{row['max']:.3f} & {int(row['n'])} \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def feasibility_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    lines = [
        r"\begin{table*}[!tb]", r"\centering", r"\small",
        fr"\caption{{{caption}}}", fr"\label{{{label}}}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Method & Feasibility \% & Median $|{\rm util}-1|$ \% & $n$ \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(
            fr"{row['method']} & {row['feasibility_rate']:.1f} & "
            fr"{row['median_budget_error']:.2f} & {int(row['count'])} \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def pairs_to_latex(pairs: list[PairTest], caption: str, label: str) -> str:
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        fr"\caption{{{caption}}}", fr"\label{{{label}}}",
        r"\begin{tabular}{llrrrl}",
        r"\toprule",
        r"Method ($<$) & Baseline & Median (method) & Median (baseline) & $p$-value & Direction \\",
        r"\midrule",
    ]
    for pt in pairs:
        lines.append(
            fr"{pt.method} & {pt.baseline} & {pt.median_method:.3f} & "
            fr"{pt.median_baseline:.3f} & ${_fmt_p(pt.p_value)}$ & "
            fr"{pt.direction.replace('_', ' ')} \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_gap_box(df: pd.DataFrame, out_path: pathlib.Path,
                 metric: str = "gap", methods: list[str] | None = None) -> None:
    """Boxplot of per-method gap with symlog y-axis and classical/quantum
    colour grouping.  Addresses the reviewer's Fig.\\ 3 feedback.
    """
    import matplotlib.pyplot as plt

    data = df.copy()
    if methods:
        data = data[data["method"].isin(methods)]
    order = data.groupby("method")[metric].median().sort_values().index.tolist()

    classical_keys = ("continuous", "bals", "simulated", "tabu", "genetic",
                      "mip", "exact")

    def is_classical(name: str) -> bool:
        n = name.lower()
        return any(k in n for k in classical_keys)

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    box_data = [data.loc[data["method"] == m, metric].to_numpy() for m in order]
    bp = ax.boxplot(box_data, labels=order, showfliers=False,
                    patch_artist=True, medianprops={"color": "black"})
    for patch, name in zip(bp["boxes"], order):
        patch.set_facecolor("#4C72B0" if is_classical(name) else "#DD8452")
        patch.set_alpha(0.75)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_ylabel(f"Normalised gap ({metric}, symlog)")
    ax.set_xlabel("Method")
    ax.set_title("Per-instance gap distribution (blue: classical, orange: QAOA)")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_feasibility_bar(df: pd.DataFrame, out_path: pathlib.Path) -> None:
    """Feasibility-rate plus Q99 absolute budget error, side-by-side.
    Addresses the reviewer's concern that the single-number feasibility
    plot hid the tail.
    """
    import matplotlib.pyplot as plt

    tbl = feasibility_table(df)
    # Augment with Q99 absolute-budget-error
    q99 = (df.groupby("method")["utilisation"]
             .apply(lambda s: 100 * (s - 1.0).abs().quantile(0.99))
             .reset_index())
    q99.columns = ["method", "q99_budget_error"]
    merged = tbl.merge(q99, on="method").sort_values(
        "feasibility_rate", ascending=False).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.6),
                                   gridspec_kw={"wspace": 0.55})
    ax1.barh(merged["method"], merged["feasibility_rate"], color="#4C72B0")
    ax1.set_xlabel("Feasibility rate (%)")
    ax1.set_xlim(0, 100)
    for y, v in enumerate(merged["feasibility_rate"]):
        ax1.text(min(v + 1, 96), y, f"{v:.1f}%", va="center", fontsize=8)
    ax1.grid(axis="x", linestyle=":", alpha=0.4)

    ax2.barh(merged["method"], merged["q99_budget_error"], color="#DD8452")
    ax2.set_xlabel(r"99th pct of $|\mathrm{util}-1|$ (%)")
    ax2.set_xscale("log")
    ax2.set_xlim(left=0.05)
    for y, v in enumerate(merged["q99_budget_error"]):
        ax2.text(v * 1.05, y, f"{v:.1f}", va="center", fontsize=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.4)
    ax2.set_yticklabels([])  # share labels via ax1

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_ablation(df_ablation: pd.DataFrame, out_path: pathlib.Path,
                  metric: str = "gap") -> None:
    import matplotlib.pyplot as plt

    order = ["full", "no_continuous", "no_transfer", "single_start"]
    order = [m for m in order if m in df_ablation["variant"].unique()]
    medians = [df_ablation.loc[df_ablation["variant"] == m, metric].median()
               for m in order]
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    ax.bar(order, medians, color="#55A868")
    ax.set_ylabel(f"Median {metric}")
    ax.set_xlabel("BALS variant")
    ax.set_title("BALS ablation")
    for i, v in enumerate(medians):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_lambda_sensitivity(lam_df: pd.DataFrame, out_path: pathlib.Path) -> None:
    """lam_df columns: instance_id, lam, utilisation, feasible."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for inst, grp in lam_df.groupby("instance_id"):
        ax.plot(grp["lam"], grp["utilisation"], color="#4C72B0", alpha=0.2, lw=0.6)
    agg = lam_df.groupby("lam")["utilisation"].median().reset_index()
    ax.plot(agg["lam"], agg["utilisation"], color="black", lw=2.0,
            label="instance-wise median")
    ax.axhspan(0.95, 1.05, alpha=0.15, color="#DD8452", label="feasibility band")
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"Penalty $\lambda$")
    ax.set_ylabel("Utilisation of ground state")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_size_scaling(df: pd.DataFrame, out_path: pathlib.Path,
                      metric: str = "gap") -> None:
    """Median gap by qubit count, with y-axis symlog-scaled so the
    classical cohort at zero and the QAOA cohort at 10^-2..10^-1 are
    both legible.  Addresses the reviewer's Fig.\\ 5 feedback.
    """
    import matplotlib.pyplot as plt
    agg = df.groupby(["n_qubits", "method"])[metric].median().reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    classical_keys = ("continuous", "bals", "simulated", "tabu", "genetic",
                      "mip", "exact")

    def is_classical(name: str) -> bool:
        n = name.lower()
        return any(k in n for k in classical_keys)

    for method, grp in agg.groupby("method"):
        style = dict(marker="o", lw=1.5)
        style["color"] = "#4C72B0" if is_classical(method) else "#DD8452"
        style["alpha"] = 0.55 if is_classical(method) else 0.95
        ax.plot(grp["n_qubits"], grp[metric], label=method, **style)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlabel("Number of qubits")
    ax.set_ylabel(f"Median {metric} (symlog)")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="best", fontsize=7, ncols=2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Revision-era helpers (MPS scaling, solver-aware, q-sensitivity)
# ---------------------------------------------------------------------------

_SOLVER_AWARE_METHOD_MAP = {
    "QAOA vanilla p=1": r"QAOA vanilla $p{=}1$",
    "QAOA warm-start p=1": r"QAOA warm-start $p{=}1$",
    "QAOA BALS-warm p=1": r"QAOA BALS-warm $p{=}1$",
    "QAOA Dicke+XY_c p=1": r"QAOA Dicke+XY$_c$ $p{=}1$",
}


def _solver_aware_method_label(name: str) -> str:
    return _SOLVER_AWARE_METHOD_MAP.get(name, name.replace("_", r"\_"))


def solver_aware_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    """Compact LaTeX table comparing shared vs solver-aware lambda protocols.
    Reports median raw-objective gap and median feasibility per method under
    each protocol plus the paired delta.
    """
    agg = (df.groupby("method")
             .agg(n=("instance_id", "count"),
                  shared_feas=("shared_feasible",
                               lambda s: 100 * s.astype(float).mean()),
                  sa_feas=("solver_aware_feasible",
                           lambda s: 100 * s.astype(float).mean()),
                  shared_raw=("shared_f_raw", "median"),
                  sa_raw=("solver_aware_f_raw", "median"),
                  delta=("delta_raw", "median"))
             .reset_index()
             .sort_values("sa_raw"))
    lines = [
        r"\begin{table}[!tb]", r"\centering", r"\small",
        fr"\caption{{{caption}}}", fr"\label{{{label}}}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        (r"Method & Feas.\%$_{\lambda^\ast}$ & Feas.\%$_{\lambda^{\text{SA}}}$ "
         r"& Med.\,raw$_{\lambda^\ast}$ & Med.\,raw$_{\lambda^{\text{SA}}}$ "
         r"& $\Delta^{\text{SA}}_{\text{raw}}$ & $n$ \\"),
        r"\midrule",
    ]
    for _, row in agg.iterrows():
        label_str = _solver_aware_method_label(str(row['method']))
        lines.append(
            fr"{label_str} & {row['shared_feas']:.0f} & {row['sa_feas']:.0f} & "
            fr"{row['shared_raw']:.3f} & {row['sa_raw']:.3f} & "
            fr"${row['delta']:+.3f}$ & {int(row['n'])} \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


_MPS_VARIANT_MAP = {
    "vanilla": "vanilla",
    "warmstart": "warm-start",
    "warm-start": "warm-start",
    "bals_warmstart": "BALS-warm",
    "bals-warm": "BALS-warm",
    "dicke_xy": r"Dicke+XY$_c$",
}


def _mps_variant_label(name: str) -> str:
    return _MPS_VARIANT_MAP.get(name, name.replace("_", r"\_"))


def mps_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    """Compact LaTeX table of MPS-QAOA median gap by (n_qubits, variant)."""
    agg = (df.groupby(["n_qubits", "variant", "bond_dim"])
             ["normalised_gap"]
             .median()
             .reset_index()
             .sort_values(["n_qubits", "variant", "bond_dim"]))
    lines = [
        r"\begin{table}[!tb]", r"\centering", r"\small",
        fr"\caption{{{caption}}}", fr"\label{{{label}}}",
        r"\begin{tabular}{rlrr}",
        r"\toprule",
        r"$n_q$ & Variant & $\chi$ & Median $g$ \\",
        r"\midrule",
    ]
    for _, row in agg.iterrows():
        lines.append(
            fr"{int(row['n_qubits'])} & {_mps_variant_label(str(row['variant']))} & "
            fr"{int(row['bond_dim'])} & {row['normalised_gap']:.3f} \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


_QSENS_METHOD_MAP = {
    "QAOA_vanilla": "QAOA vanilla",
    "QAOA_warmstart": "QAOA warm-start",
    "QAOA_bals_warm": "QAOA BALS-warm",
    "QAOA_dicke_xy": r"QAOA Dicke+XY$_c$",
}


def _qsens_method_label(name: str) -> str:
    return _QSENS_METHOD_MAP.get(name, name.replace("_", r"\_"))


def _qsens_config_label(name: str) -> str:
    # e.g. "kurt_dominant" -> "kurt-dominant"; leave other formatting alone
    return name.replace("_", "-")


def q_sensitivity_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    """Summary table for the (q2, q3) sensitivity sweep."""
    agg = (df.groupby(["config", "method"])["normalised_gap"]
             .median()
             .reset_index())
    piv = agg.pivot(index="method", columns="config",
                     values="normalised_gap").fillna(float("nan"))
    cols = sorted(piv.columns)
    lines = [
        r"\begin{table}[!tb]", r"\centering", r"\small",
        fr"\caption{{{caption}}}", fr"\label{{{label}}}",
        r"\begin{tabular}{l" + "r" * len(cols) + r"}",
        r"\toprule",
        r"Method & " + " & ".join(_qsens_config_label(c) for c in cols) + r" \\",
        r"\midrule",
    ]
    for method, row in piv.iterrows():
        cells = [f"{row[c]:.3f}" if not pd.isna(row[c]) else "--" for c in cols]
        lines.append(f"{_qsens_method_label(str(method))} & "
                     + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def plot_mps_scaling(mps_df: pd.DataFrame, qaoa_df: pd.DataFrame,
                      out_path: pathlib.Path) -> None:
    """Scale-push figure: statevector QAOA at n<=12 alongside MPS QAOA at
    n in {14..20}, median normalised gap vs n_qubits, separated by variant.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 3.8))

    # Statevector QAOA (from qaoa.csv): vanilla_p1, warmstart_p1, bals_warm_p1
    sv_map = {"qaoa_vanilla_p1": ("vanilla (SV)", "#4C72B0"),
              "qaoa_warmstart_p1": ("warmstart (SV)", "#DD8452"),
              "qaoa_bals_warm_p1": ("BALS-warm (SV)", "#55A868")}
    for raw_name, (label, colour) in sv_map.items():
        sub = qaoa_df[qaoa_df["method"] == raw_name]
        if sub.empty:
            continue
        agg = sub.groupby("n_qubits")["gap"].median().reset_index()
        ax.plot(agg["n_qubits"], agg["gap"], marker="o", color=colour,
                ls="--", label=label, lw=1.5)

    # MPS QAOA (from mps_scaling.csv)
    mps_colours = {"vanilla": "#4C72B0", "warmstart": "#DD8452",
                   "bals_warmstart": "#55A868"}
    for variant, grp in mps_df.groupby("variant"):
        agg = grp.groupby("n_qubits")["normalised_gap"].median().reset_index()
        colour = mps_colours.get(variant, "#333333")
        ax.plot(agg["n_qubits"], agg["normalised_gap"], marker="s",
                color=colour, ls="-", label=f"{variant} (MPS)", lw=1.5)

    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_xlabel("Number of qubits")
    ax.set_ylabel("Median normalised gap (symlog)")
    ax.set_title("Statevector QAOA vs MPS QAOA ($p=1$) scaling")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="best", fontsize=7, ncols=2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_solver_aware(df: pd.DataFrame, out_path: pathlib.Path) -> None:
    """Grouped bar chart: shared-lambda vs solver-aware median raw objective."""
    import matplotlib.pyplot as plt

    agg = (df.groupby("method")
             .agg(shared_med=("shared_f_raw", "median"),
                  sa_med=("solver_aware_f_raw", "median"))
             .reset_index()
             .sort_values("sa_med"))
    methods = agg["method"].tolist()
    x = np.arange(len(methods))
    width = 0.38

    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.barh(x - width / 2, agg["shared_med"], width, color="#4C72B0",
            label=r"shared $\lambda^\ast$")
    ax.barh(x + width / 2, agg["sa_med"], width, color="#DD8452",
            label=r"solver-aware $\lambda^{\text{SA}}$")
    ax.set_yticks(x, methods)
    ax.set_xlabel("Median raw $f - f^\\star$")
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
