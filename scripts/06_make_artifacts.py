"""Stage 6: build every LaTeX table snippet and figure used by the paper.

    python scripts/06_make_artifacts.py \
        --classical results/classical.csv \
        --qaoa      results/qaoa.csv \
        --lambda    results/lambda_sensitivity.csv \
        --solver-aware results/solver_aware.csv \
        --mps       results/mps_scaling.csv \
        --q-sens    results/q_sensitivity.csv \
        --tables    ../paper/tables \
        --figures   ../paper/figures

Produces table files (``tab_summary_gap.tex``, ``tab_feasibility.tex``,
``tab_pairs.tex``, ``tab_summary_raw_gap.tex``, ``tab_solver_aware.tex``,
``tab_mps_scaling.tex``, ``tab_q_sensitivity.tex``) and figures
(``fig_gap_box.pdf``, ``fig_feasibility.pdf``, ``fig_ablation.pdf``,
``fig_lambda_sweep.pdf``, ``fig_size_scaling.pdf``, ``fig_mps_scaling.pdf``,
``fig_solver_aware.pdf``).
The paper includes them via ``\\input`` / ``\\includegraphics``.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.analysis import (
    feasibility_table, feasibility_to_latex,
    pairs_to_latex, plot_ablation, plot_feasibility_bar, plot_gap_box,
    plot_lambda_sensitivity, plot_size_scaling,
    summary_table, summary_to_latex, wilcoxon_paired,
    mps_to_latex, plot_mps_scaling, solver_aware_to_latex, plot_solver_aware,
    q_sensitivity_to_latex,
)


METHOD_PRETTY = {
    "exact": "Exact",
    "continuous": "Continuous+round",
    "bals": "BALS (full)",
    "bals_no_transfer": "BALS no-transfer",
    "bals_no_continuous": "BALS no-continuous seed",
    "bals_single_start": "BALS single start",
    "sa": "Simulated Annealing",
    "tabu": "Tabu search",
    "ga": "Genetic Algorithm",
    "mip_qrelax": "MIP (quadratic relax)",
    "qaoa_vanilla_p1": "QAOA vanilla $p{=}1$",
    "qaoa_vanilla_p2": "QAOA vanilla $p{=}2$",
    "qaoa_vanilla_p3": "QAOA vanilla $p{=}3$",
    "qaoa_warmstart_p1": "QAOA warm-start $p{=}1$",
    "qaoa_warmstart_p2": "QAOA warm-start $p{=}2$",
    "qaoa_warmstart_p3": "QAOA warm-start $p{=}3$",
    "qaoa_xy_p1": "QAOA XY-ring $p{=}1$",
    "qaoa_xy_p2": "QAOA XY-ring $p{=}2$",
    "qaoa_xy_p3": "QAOA XY-ring $p{=}3$",
    "qaoa_bals_warm_p1": "QAOA BALS-warm $p{=}1$",
    "qaoa_bals_warm_p2": "QAOA BALS-warm $p{=}2$",
    "qaoa_bals_warm_p3": "QAOA BALS-warm $p{=}3$",
    "qaoa_dicke_xy_p1": "QAOA Dicke+XY$_c$ $p{=}1$",
    "qaoa_dicke_xy_p2": "QAOA Dicke+XY$_c$ $p{=}2$",
    "qaoa_dicke_xy_p3": "QAOA Dicke+XY$_c$ $p{=}3$",
    "qaoa_uotila_p3": "Uotila et al.\\ QAOA ($p{=}3$)",
}


def _pretty(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["method"] = df["method"].map(lambda m: METHOD_PRETTY.get(m, m))
    return df


def _write(path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--classical", default="results/classical.csv")
    p.add_argument("--qaoa", default="results/qaoa.csv")
    p.add_argument("--lambda", dest="lam", default="results/lambda_sensitivity.csv")
    p.add_argument("--solver-aware", dest="sa",
                   default="results/solver_aware.csv")
    p.add_argument("--mps", default="results/mps_scaling.csv")
    p.add_argument("--q-sens", dest="qsens",
                   default="results/q_sensitivity.csv")
    p.add_argument("--tables", default="../paper/tables")
    p.add_argument("--figures", default="../paper/figures")
    args = p.parse_args()

    tables = pathlib.Path(args.tables)
    figures = pathlib.Path(args.figures)
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    dfs = []
    classical_path = pathlib.Path(args.classical)
    if classical_path.exists():
        dfs.append(pd.read_csv(classical_path))
    qaoa_path = pathlib.Path(args.qaoa)
    if qaoa_path.exists():
        dfs.append(pd.read_csv(qaoa_path))
    if not dfs:
        raise SystemExit("no result CSVs found")
    df = pd.concat(dfs, ignore_index=True)

    # Exclude the degenerate "exact" row from gap tables (by construction gap=0)
    df_methods = df[df["method"] != "exact"].copy()
    df_pretty = _pretty(df_methods)

    # Summary of normalised gap
    tab = summary_table(df_pretty, metric="gap")
    _write(tables / "tab_summary_gap.tex",
           summary_to_latex(tab,
                            caption=("Normalised scale-robust gap "
                                     "$g(\\hat z)$ across all methods."),
                            label="tab:summary_gap", metric="gap"))

    # Summary of raw gap (f - f*)
    tab_raw = summary_table(df_pretty, metric="raw_gap")
    _write(tables / "tab_summary_raw_gap.tex",
           summary_to_latex(tab_raw,
                            caption=("Raw objective gap "
                                     "$f_\\lambda(\\hat z)-f^\\star$."),
                            label="tab:summary_raw_gap", metric="raw_gap"))

    # Feasibility table
    feas = feasibility_table(df_pretty)
    _write(tables / "tab_feasibility.tex",
           feasibility_to_latex(feas,
                                caption=(r"Feasibility rate "
                                         r"(utilisation $\in [0.95,1.05]$) "
                                         r"and median absolute budget error."),
                                label="tab:feasibility"))

    # Wilcoxon: BALS vs every other *single* baseline at the canonical setting.
    compare = [
        ("BALS (full)", "Continuous+round"),
        ("BALS (full)", "Simulated Annealing"),
        ("BALS (full)", "Tabu search"),
        ("BALS (full)", "Genetic Algorithm"),
        ("BALS (full)", "MIP (quadratic relax)"),
        ("BALS (full)", "QAOA vanilla $p{=}2$"),
        ("BALS (full)", "QAOA warm-start $p{=}2$"),
        ("BALS (full)", "QAOA XY-ring $p{=}2$"),
        ("BALS (full)", "QAOA BALS-warm $p{=}2$"),
        ("BALS (full)", "QAOA Dicke+XY$_c$ $p{=}2$"),
        ("BALS (full)", "Uotila et al.\\ QAOA ($p{=}3$)"),
    ]
    pairs = []
    available = set(df_pretty["method"].unique())
    for method, baseline in compare:
        if method not in available or baseline not in available:
            continue
        pt = wilcoxon_paired(df_pretty, metric="gap", method=method,
                             baseline=baseline, alternative="less")
        pt.method, pt.baseline = method, baseline
        pairs.append(pt)
    _write(tables / "tab_pairs.tex",
           pairs_to_latex(pairs,
                          caption=(r"Paired one-sided Wilcoxon signed-rank "
                                   r"(H$_1$: BALS gap $<$ baseline gap)."),
                          label="tab:pairs"))

    # Figures
    plot_gap_box(df_pretty, figures / "fig_gap_box.pdf")
    plot_feasibility_bar(df_pretty, figures / "fig_feasibility.pdf")
    plot_size_scaling(df_pretty, figures / "fig_size_scaling.pdf")

    # Ablation (BALS only)
    abl_df = df[df["method"].str.startswith("bals")].copy()
    abl_df["variant"] = abl_df["method"].str.replace("bals_", "").replace({"bals": "full"})
    abl_df.loc[abl_df["method"] == "bals", "variant"] = "full"
    plot_ablation(abl_df, figures / "fig_ablation.pdf", metric="gap")

    # Lambda sensitivity
    lam_path = pathlib.Path(args.lam)
    if lam_path.exists():
        lam_df = pd.read_csv(lam_path)
        plot_lambda_sensitivity(lam_df, figures / "fig_lambda_sweep.pdf")

    # Solver-aware comparison (Tier-3 addition)
    sa_path = pathlib.Path(args.sa)
    if sa_path.exists():
        sa_df = pd.read_csv(sa_path)
        _write(tables / "tab_solver_aware.tex",
               solver_aware_to_latex(sa_df,
                                     caption=(r"Shared-$\lambda^\ast$ vs "
                                              r"solver-aware $\lambda^{\text{SA}}$: "
                                              r"median feasibility and raw gap "
                                              r"per method."),
                                     label="tab:solver_aware"))
        plot_solver_aware(sa_df, figures / "fig_solver_aware.pdf")

    # MPS scaling (Tier-3 addition)
    mps_path = pathlib.Path(args.mps)
    if mps_path.exists() and qaoa_path.exists():
        mps_df = pd.read_csv(mps_path)
        qaoa_df = pd.read_csv(qaoa_path)
        _write(tables / "tab_mps_scaling.tex",
               mps_to_latex(mps_df,
                            caption=(r"MPS-QAOA normalised gap by qubit count, "
                                     r"variant and bond dimension $\chi$."),
                            label="tab:mps_scaling"))
        plot_mps_scaling(mps_df, qaoa_df, figures / "fig_mps_scaling.pdf")

    # (q2, q3) sensitivity (Tier-3 addition)
    qsens_path = pathlib.Path(args.qsens)
    if qsens_path.exists():
        qsens_df = pd.read_csv(qsens_path)
        _write(tables / "tab_q_sensitivity.tex",
               q_sensitivity_to_latex(qsens_df,
                                      caption=(r"Median normalised gap under "
                                               r"alternative $(q_2, q_3)$ "
                                               r"weightings."),
                                      label="tab:q_sensitivity"))

    # A handy summary-stats snippet the paper body \inputs.
    bals = df[df["method"] == "bals"]
    feas_rate_bals = 100 * bals["feasible_95_105"].mean() if len(bals) else float('nan')
    median_gap_bals = bals["gap"].median() if len(bals) else float('nan')
    median_budget_err = 100 * (bals["utilisation"] - 1).abs().median() if len(bals) else float('nan')

    # QAOA median gap snippet (best-performing variant at p=1)
    qaoa_methods = [m for m in df["method"].unique() if m.startswith("qaoa_") and "_p1" in m]
    qaoa_p1_medians = {m: df.loc[df["method"] == m, "gap"].median()
                       for m in qaoa_methods}
    if qaoa_p1_medians:
        best_q_p1 = min(qaoa_p1_medians.items(), key=lambda kv: kv[1])
        best_q_name = METHOD_PRETTY.get(best_q_p1[0], best_q_p1[0])
        best_q_gap = best_q_p1[1]
        worst_q_p1 = max(qaoa_p1_medians.items(), key=lambda kv: kv[1])
        worst_q_name = METHOD_PRETTY.get(worst_q_p1[0], worst_q_p1[0])
        worst_q_gap = worst_q_p1[1]
    else:
        best_q_name = worst_q_name = "n/a"
        best_q_gap = worst_q_gap = float("nan")

    # Instance / qubit counts
    n_inst = int(df["instance_id"].nunique())
    n_min = int(df["n_qubits"].min())
    n_max = int(df["n_qubits"].max())
    per_size = int(np.round(n_inst / max(n_max - n_min + 1, 1)))

    snippet = (
        f"\\newcommand{{\\balsFeas}}{{{feas_rate_bals:.1f}\\%}}\n"
        f"\\newcommand{{\\balsMedianGap}}{{{median_gap_bals:.3f}}}\n"
        f"\\newcommand{{\\balsMedianBudgetError}}{{{median_budget_err:.2f}\\%}}\n"
        f"\\newcommand{{\\nInstances}}{{{n_inst}}}\n"
        f"\\newcommand{{\\qubitMin}}{{{n_min}}}\n"
        f"\\newcommand{{\\qubitMax}}{{{n_max}}}\n"
        f"\\newcommand{{\\perSize}}{{{per_size}}}\n"
        f"\\newcommand{{\\bestQaoaPone}}{{{best_q_name}}}\n"
        f"\\newcommand{{\\bestQaoaPoneGap}}{{{best_q_gap:.3f}}}\n"
        f"\\newcommand{{\\worstQaoaPone}}{{{worst_q_name}}}\n"
        f"\\newcommand{{\\worstQaoaPoneGap}}{{{worst_q_gap:.3f}}}\n"
    )
    _write(tables / "snippets.tex", snippet)
    print("All artefacts written under", tables, "and", figures)


if __name__ == "__main__":
    main()
