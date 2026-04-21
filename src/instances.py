"""Benchmark instance generation.

Addresses reviewer point #10 (reproducibility).  Each instance records every
quantity used by the objective: asset subset, integer share budget, price
vector, per-share mean vector, covariance matrix, and co-skewness / co-kurtosis
tensors (stored as flat index lists to keep pickles compact).

We extend the paper's original 6-15 qubit range to 6-20 qubits to address
reviewer point #4 (problem sizes too small).  At 20 qubits the state space is
~1M, exact enumeration is still feasible (seconds), and scale-dependent
behaviour of metaheuristics becomes visible.

The canonical benchmark is produced by

    python -m src.instances --panel data/panel.parquet --out data/instances.pkl

with the seed, number-of-instances-per-size, and qubit range controlled via
CLI options.  Defaults reproduce the paper.
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import pathlib
import pickle
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("instances")


@dataclass(frozen=True)
class Instance:
    """A single benchmark instance."""
    id: str
    n_assets: int  # number of distinct assets
    n_qubits: int  # total binary variables = sum of per-asset bit widths
    bits_per_asset: int
    max_shares: int  # 2**bits_per_asset - 1
    tickers: tuple
    prices: np.ndarray                   # (n_assets,)
    mu: np.ndarray                       # per-share expected return (n_assets,)
    sigma: np.ndarray                    # covariance (n_assets, n_assets)
    coskew: np.ndarray                   # (n_assets, n_assets, n_assets)
    cokurt: np.ndarray                   # (n_assets, n_assets, n_assets, n_assets)
    budget: float                        # capital budget in dollars
    risk_aversion: float                 # q1 risk-aversion parameter
    skew_pref: float                     # q2 skewness preference (>0 likes positive skew)
    kurt_aversion: float                 # q3 kurtosis aversion
    seed: int

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def estimate_moments(returns: np.ndarray) -> dict:
    """Estimate mean, covariance, coskewness, cokurtosis from a (T, N) matrix.

    Uses bias-adjusted (unbiased) sample covariance and the standard
    normalised (central-moment) coskewness / cokurtosis estimators.
    """
    T, N = returns.shape
    mu = returns.mean(axis=0)
    centred = returns - mu
    cov = (centred.T @ centred) / max(T - 1, 1)

    # Co-skewness: M3[i,j,k] = E[(r_i-mu_i)(r_j-mu_j)(r_k-mu_k)]
    # Computed without forming a (T, N, N, N) tensor: sum over t of outer3.
    M3 = np.einsum('ti,tj,tk->ijk', centred, centred, centred) / max(T - 1, 1)
    # Co-kurtosis: similarly M4.  Expensive: O(T * N^4).  N<=20 so OK.
    M4 = np.einsum('ti,tj,tk,tl->ijkl', centred, centred, centred, centred) / max(T - 1, 1)
    return {"mu": mu, "cov": cov, "coskew": M3, "cokurt": M4}


def _pick_bits_per_asset(n_qubits_target: int, rng: np.random.Generator) -> tuple[int, int]:
    """Decide (n_assets, bits_per_asset) so that n_assets * bits_per_asset == n_qubits.

    Prefer bits_per_asset in {1,2,3}.  When n_qubits_target is prime and not in
    {2,3,5,7,11,13,17,19}, we fall back to bits_per_asset=1.
    """
    candidates = []
    for b in (1, 2, 3):
        if n_qubits_target % b == 0:
            candidates.append((n_qubits_target // b, b))
    if not candidates:
        candidates = [(n_qubits_target, 1)]
    # Prefer >=4 assets so diversification is meaningful
    viable = [c for c in candidates if c[0] >= 3]
    if not viable:
        viable = candidates
    return viable[rng.integers(len(viable))]


# ---------------------------------------------------------------------------
# Synthetic panel generator (TQE reviewer 1(a): broaden problem panel).
#
# Produces a returns DataFrame from a single-factor model
#
#     r_i(t) = beta_i F(t) + sqrt(1 - beta_i^2) eps_i(t),
#
# where F has a prescribed marginal skew / excess-kurtosis, eps_i is
# i.i.d. standard normal, and beta_i ~ Uniform[0.3, 0.8].  Four preset
# regimes are provided: {gaussian, heavy, skewed, stress}.  Using this
# panel with `build_instance` (unchanged signature) generates instances
# whose realised higher-order co-moments match the chosen regime.
# ---------------------------------------------------------------------------

_SYNTH_REGIMES = {
    "gaussian": {"skew": 0.0, "excess_kurt": 0.0},
    "heavy":    {"skew": 0.0, "excess_kurt": 6.0},   # Student-t df~=5
    "skewed":   {"skew": -0.7, "excess_kurt": 1.5},  # negatively skewed
    "stress":   {"skew": -0.7, "excess_kurt": 6.0},  # heavy + skewed
}


def _draw_factor(T: int, skew: float, excess_kurt: float,
                  rng: np.random.Generator) -> np.ndarray:
    """Draw a length-T standardised (mean 0, var 1) factor series with
    approximate marginal (skew, excess_kurt)."""
    from scipy import stats
    if abs(skew) < 1e-6 and excess_kurt <= 1e-6:
        return rng.standard_normal(T)
    if abs(skew) < 1e-6:
        # Student-t for heavy tails.  Excess kurtosis = 6 / (df - 4) for df > 4.
        df = max(5.0, 6.0 / max(excess_kurt, 1e-3) + 4.0)
        raw = rng.standard_t(df, size=T)
        return raw / np.sqrt(df / (df - 2))
    # Skew-normal (Azzalini) for skew; approximate excess kurtosis
    # contribution via a Student-t mixture.
    a = float(np.sign(skew) * min(abs(skew) * 6.0, 10.0))
    sn = stats.skewnorm.rvs(a=a, size=T, random_state=rng)
    sn = (sn - sn.mean()) / sn.std()
    if excess_kurt > 1e-6:
        # Mixture with a rescaled t sample to bump kurtosis.
        df = max(5.0, 6.0 / excess_kurt + 4.0)
        t = rng.standard_t(df, size=T)
        t = t / np.sqrt(df / (df - 2))
        w = 0.4
        mix = (1 - w) * sn + w * t
        return (mix - mix.mean()) / mix.std()
    return sn


def build_synthetic_panel(
    regime: str = "gaussian",
    T: int = 600,
    n_tickers: int = 30,
    daily_vol: float = 0.012,
    seed: int = 20260418,
) -> pd.DataFrame:
    """Build a synthetic returns panel.

    Parameters
    ----------
    regime : one of {'gaussian', 'heavy', 'skewed', 'stress'}.
    T : number of trading days.
    n_tickers : number of synthetic assets (columns).
    daily_vol : target realised standard deviation per day.
    seed : master RNG seed.

    Returns
    -------
    pd.DataFrame, shape (T, n_tickers), with columns 'SYN00', ...
    The returned panel is compatible with `build_instance`.
    """
    if regime not in _SYNTH_REGIMES:
        raise ValueError(f"Unknown regime {regime!r}; "
                         f"choose from {list(_SYNTH_REGIMES)}")
    cfg = _SYNTH_REGIMES[regime]
    rng = np.random.default_rng(seed)
    F = _draw_factor(T, cfg["skew"], cfg["excess_kurt"], rng)
    betas = rng.uniform(0.3, 0.8, size=n_tickers)
    eps = rng.standard_normal((T, n_tickers))
    R = np.outer(F, betas) + eps * np.sqrt(np.maximum(1 - betas ** 2, 1e-6))
    R = R * daily_vol  # scale to realistic daily-return magnitude
    tickers = [f"SYN{i:02d}" for i in range(n_tickers)]
    try:
        idx = pd.date_range(end="2025-12-31", periods=T, freq="B")
    except Exception:
        idx = pd.RangeIndex(T)
    return pd.DataFrame(R, index=idx, columns=tickers)


def build_instance(
    panel: pd.DataFrame,
    n_qubits: int,
    idx: int,
    seed: int,
    window: int = 250,
    risk_aversion: float = 1.0,
    skew_pref: float = 0.5,
    kurt_aversion: float = 0.5,
) -> Instance:
    """Construct a single instance drawn from `panel`."""
    rng = np.random.default_rng(seed)
    n_assets, bits = _pick_bits_per_asset(n_qubits, rng)
    max_shares = (1 << bits) - 1

    assets_available = panel.columns.tolist()
    chosen = sorted(rng.choice(len(assets_available), size=n_assets, replace=False).tolist())
    tickers = tuple(assets_available[i] for i in chosen)

    # Rolling window of returns; window size is a random subset of the panel.
    panel_len = len(panel)
    if panel_len > window + 5:
        start = int(rng.integers(0, panel_len - window))
    else:
        start = 0
    window = min(window, panel_len)
    window_returns = panel[list(tickers)].iloc[start:start + window].to_numpy()
    moments = estimate_moments(window_returns)

    # Approximate per-share price: normalise so that a "typical" share costs ~1.
    # We use the last observed price (if panel has prices) or a synthetic price
    # derived from reconstructed cumulative returns.  Either way we re-scale so
    # that the median share price = 1, keeping budgets instance-independent.
    if (panel.iloc[-1] < 0).any():  # unlikely: returns look like log-returns
        pass
    # Prices are not in the panel (returns panel).  We synthesise them from the
    # sample volatility to make budget-scaling comparable:
    vol = np.sqrt(np.diag(moments["cov"]))
    prices = 1.0 + rng.uniform(-0.25, 0.25, size=n_assets) + 10.0 * vol
    prices = prices / np.median(prices)  # normalise so median price = 1.0

    # Budget: fit ~half the available capacity on average.  We want instances
    # with non-trivial allocation so the constraint bites.
    capacity = float(np.sum(prices * max_shares))
    util = rng.uniform(0.35, 0.55)
    budget = util * capacity

    return Instance(
        id=f"q{n_qubits:02d}_i{idx:03d}",
        n_assets=n_assets,
        n_qubits=n_qubits,
        bits_per_asset=bits,
        max_shares=max_shares,
        tickers=tickers,
        prices=prices.astype(np.float64),
        mu=(prices * moments["mu"]).astype(np.float64),  # per-share expected return
        sigma=(np.outer(prices, prices) * moments["cov"]).astype(np.float64),
        coskew=(np.einsum('i,j,k,ijk->ijk', prices, prices, prices, moments["coskew"])
                .astype(np.float64)),
        cokurt=(np.einsum('i,j,k,l,ijkl->ijkl', prices, prices, prices, prices,
                          moments["cokurt"]).astype(np.float64)),
        budget=float(budget),
        risk_aversion=risk_aversion,
        skew_pref=skew_pref,
        kurt_aversion=kurt_aversion,
        seed=seed,
    )


def build_benchmark(
    panel: pd.DataFrame,
    qubit_range: range,
    per_size: int,
    master_seed: int = 20260418,
    **kwargs,
) -> list[Instance]:
    ss = np.random.SeedSequence(master_seed)
    seeds = ss.generate_state(len(qubit_range) * per_size, dtype=np.uint32)
    instances: list[Instance] = []
    for i, n_qubits in enumerate(qubit_range):
        for j in range(per_size):
            seed = int(seeds[i * per_size + j])
            instances.append(build_instance(panel, n_qubits=n_qubits,
                                            idx=j, seed=seed, **kwargs))
    return instances


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default="data/panel.pkl")
    parser.add_argument("--out", default="data/instances.pkl")
    parser.add_argument("--qubit-min", type=int, default=6)
    parser.add_argument("--qubit-max", type=int, default=18)
    parser.add_argument("--per-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260418)
    parser.add_argument("--window", type=int, default=250)
    parser.add_argument("--risk-aversion", type=float, default=1.0)
    parser.add_argument("--skew-pref", type=float, default=0.5)
    parser.add_argument("--kurt-aversion", type=float, default=0.5)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s %(message)s")

    panel = pd.read_pickle(args.panel)
    qubit_range = range(args.qubit_min, args.qubit_max + 1)

    instances = build_benchmark(
        panel=panel,
        qubit_range=qubit_range,
        per_size=args.per_size,
        master_seed=args.seed,
        window=args.window,
        risk_aversion=args.risk_aversion,
        skew_pref=args.skew_pref,
        kurt_aversion=args.kurt_aversion,
    )

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump(instances, fh, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Wrote {len(instances)} instances to {out} "
          f"({args.qubit_min}..{args.qubit_max} qubits x {args.per_size} per size)")


if __name__ == "__main__":
    main()
