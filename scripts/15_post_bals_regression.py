"""Stage 15: per-instance regression of QAOA-after-BALS improvement on features.

    python scripts/15_post_bals_regression.py \
        --stats results/instance_stats.csv \
        --qaoa  results/qaoa.csv \
        --out   results/post_bals_regression.csv \
        --summary-json results/post_bals_regression_summary.json

Response variable:  delta = f_lambda(qaoa_bals_warm_p1) - f_lambda(BALS)
                    (positive => QAOA hurts; <=0 => QAOA helps or ties)

Features: everything from InstanceStats except warm_* (saturated at 1.0 in our
regime because BALS recovers f* exactly).

Reports:
  * per-instance table (delta, features)
  * OLS regression R^2 and feature importances (permutation importance)
  * help / hurt / neutral counts at |delta| <= 1e-9 tolerance
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd


FEATURES = [
    "n_qubits", "n_assets", "bits_per_asset", "lam",
    "abs_fstar", "obj_range",
    "spectral_gap_raw", "spectral_gap_norm",
    "degeneracy", "top10_feasible_frac",
    "mu_l2", "sigma_frob", "coskew_frob", "cokurt_frob",
    "kurt_to_var_ratio", "skew_to_var_ratio",
    "budget_utilisation_star", "feasible_fraction",
]


def ols_fit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Plain OLS with intercept. Returns (coefs_including_intercept, R^2)."""
    Xc = np.column_stack([np.ones(len(X)), X])
    # Solve least squares via pinv for stability with collinear features
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    y_pred = Xc @ beta
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return beta, r2


def permutation_importance(X: np.ndarray, y: np.ndarray,
                           feature_names: list[str],
                           n_rep: int = 200, seed: int = 20260418) -> dict:
    """Permutation importance for a plain OLS fit."""
    beta, r2_base = ols_fit(X, y)
    rng = np.random.default_rng(seed)
    imp = {}
    for j, name in enumerate(feature_names):
        drops = []
        for _ in range(n_rep):
            Xp = X.copy()
            rng.shuffle(Xp[:, j])
            _b, r2_perm = ols_fit(Xp, y)
            drops.append(r2_base - r2_perm)
        imp[name] = {
            "mean_r2_drop": float(np.mean(drops)),
            "std_r2_drop": float(np.std(drops)),
        }
    return {"r2_base": r2_base, "importances": imp}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="results/instance_stats.csv")
    ap.add_argument("--qaoa", default="results/qaoa.csv")
    ap.add_argument("--classical", default="results/classical.csv")
    ap.add_argument("--out", default="results/post_bals_regression.csv")
    ap.add_argument("--summary-json",
                    default="results/post_bals_regression_summary.json")
    ap.add_argument("--method", default="qaoa_bals_warm_p1",
                    help="QAOA method to regress against.")
    args = ap.parse_args()

    stats = pd.read_csv(args.stats)
    qaoa = pd.read_csv(args.qaoa)
    classical = pd.read_csv(args.classical)

    qpr = qaoa[qaoa["method"] == args.method].set_index("instance_id")
    bpr = (classical[classical["method"] == "bals"]
           .set_index("instance_id"))

    # delta = f_qaoa - f_bals   (positive => QAOA hurts)
    merged = stats.set_index("instance_id").copy()
    merged["f_lambda_bals"] = bpr["f_lambda"]
    merged["f_lambda_qaoa"] = qpr["f_lambda"]
    merged["raw_gap_bals"] = bpr["raw_gap"]
    merged["raw_gap_qaoa"] = qpr["raw_gap"]
    merged["gap_bals"] = bpr["gap"]
    merged["gap_qaoa"] = qpr["gap"]
    merged["delta_raw"] = merged["f_lambda_qaoa"] - merged["f_lambda_bals"]
    merged["delta_gap"] = merged["gap_qaoa"] - merged["gap_bals"]

    merged = merged.dropna(subset=["delta_raw"])

    # Help / hurt / neutral counts (tolerance-robust)
    tol = 1e-9
    helps = int((merged["delta_raw"] < -tol).sum())
    hurts = int((merged["delta_raw"] > tol).sum())
    neutral = int(merged["delta_raw"].abs().le(tol).sum())
    N = len(merged)

    # Regression: delta_gap ~ features
    y = merged["delta_gap"].to_numpy(dtype=np.float64)
    # Drop features that are constant (degenerate) in this subset
    feat_cols = [c for c in FEATURES if c in merged.columns]
    X_full = merged[feat_cols].to_numpy(dtype=np.float64)
    keep_mask = X_full.std(axis=0) > 1e-15
    kept = [f for f, k in zip(feat_cols, keep_mask) if k]
    X = X_full[:, keep_mask]

    # Standardise features (so permutation / regression comparable)
    X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    beta, r2 = ols_fit(X_std, y)
    pi = permutation_importance(X_std, y, kept)

    # Save per-instance table
    out_df = merged.reset_index()[
        ["instance_id", "n_qubits", "delta_raw", "delta_gap",
         "gap_bals", "gap_qaoa", "raw_gap_bals", "raw_gap_qaoa"]
        + kept
    ]
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out, index=False)

    # Save summary
    summary = {
        "method": args.method,
        "N_instances": N,
        "counts": {"helps": helps, "hurts": hurts, "neutral": neutral,
                   "help_rate": helps / N, "hurt_rate": hurts / N,
                   "neutral_rate": neutral / N},
        "delta_gap_stats": {
            "median": float(merged["delta_gap"].median()),
            "mean": float(merged["delta_gap"].mean()),
            "max": float(merged["delta_gap"].max()),
            "min": float(merged["delta_gap"].min()),
            "std": float(merged["delta_gap"].std()),
        },
        "ols_r2": r2,
        "ols_intercept": float(beta[0]),
        "ols_coefs_standardised": dict(zip(kept, beta[1:].tolist())),
        "permutation_importance": pi["importances"],
    }
    with open(args.summary_json, "w") as fh:
        json.dump(summary, fh, indent=2)

    # Console report
    print(f"Method: {args.method}, N instances: {N}")
    print(f"Helps/Hurts/Neutral: {helps}/{hurts}/{neutral} "
          f"({helps/N:.1%} / {hurts/N:.1%} / {neutral/N:.1%})")
    print(f"delta_gap median={merged['delta_gap'].median():.5f}, "
          f"mean={merged['delta_gap'].mean():.5f}, "
          f"max={merged['delta_gap'].max():.5f}")
    print(f"\nOLS R^2 (delta_gap ~ features): {r2:.4f}")
    print("\nTop permutation-importance features:")
    imp_sorted = sorted(pi["importances"].items(),
                        key=lambda kv: -kv[1]["mean_r2_drop"])
    for name, v in imp_sorted[:8]:
        print(f"  {name:>28s}: R^2 drop = {v['mean_r2_drop']:.4f} "
              f"(± {v['std_r2_drop']:.4f})")

    print(f"\nWrote per-instance table: {out}")
    print(f"Wrote summary JSON:        {args.summary_json}")


if __name__ == "__main__":
    main()
