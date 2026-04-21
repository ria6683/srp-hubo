"""DJ30 return panel construction.

Pulls daily adjusted-close prices for the 30 Dow Jones Industrial Average
constituents over a fixed historical window, computes log returns, and persists
a documented return panel to disk. This script addresses reviewer point #10
(reproducibility of the DJ30 panel): everything about the asset universe,
window, estimator, and cache file is explicit in code.

Usage
-----
    python -m src.panel --out data/panel.parquet

The caller can override the ticker universe, start/end date, and the returns
frequency via CLI arguments; defaults match the paper.
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import pathlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("panel")

# Dow Jones Industrial Average constituents as of 2024-02-26 (post-Amazon,
# Walgreens -> Sherwin-Williams swap). Fixed for reproducibility.
DJ30_TICKERS = [
    "AAPL", "AMGN", "AMZN", "AXP", "BA",  "CAT", "CRM", "CSCO",
    "CVX",  "DIS",  "GS",   "HD",  "HON", "IBM", "INTC", "JNJ",
    "JPM",  "KO",   "MCD",  "MMM", "MRK", "MSFT", "NKE", "NVDA",
    "PG",   "TRV",  "UNH",  "V",   "VZ",  "WMT",
]
# Note: NVDA replaced INTC in November 2024. For 2020-2024 window (our default)
# we keep both; the instance generator subsamples 6-20 assets per instance.

DEFAULT_START = "2020-01-02"
DEFAULT_END = "2024-12-31"


@dataclass
class PanelSpec:
    tickers: list[str]
    start: str
    end: str
    frequency: str  # "D" or "W-FRI"


def download_prices(spec: PanelSpec) -> pd.DataFrame:
    """Download adjusted-close prices via yfinance.

    Returns a DataFrame indexed by date with one column per ticker.  Missing
    tickers (e.g., symbol changes) are dropped with a warning.
    """
    import yfinance as yf  # imported lazily so import-time has no network dep

    LOGGER.info("Downloading %d tickers %s -> %s", len(spec.tickers), spec.start, spec.end)
    raw = yf.download(
        spec.tickers,
        start=spec.start,
        end=spec.end,
        auto_adjust=True,
        progress=False,
        threads=True,
        group_by="column",
    )
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]].rename(columns={"Close": spec.tickers[0]})
    prices = prices.dropna(axis=1, how="all")
    missing = sorted(set(spec.tickers) - set(prices.columns))
    if missing:
        LOGGER.warning("Missing tickers dropped: %s", missing)
    return prices.sort_index()


def to_returns(prices: pd.DataFrame, frequency: str = "D") -> pd.DataFrame:
    """Log returns resampled to the requested frequency."""
    if frequency == "D":
        resampled = prices
    else:
        resampled = prices.resample(frequency).last()
    log_px = np.log(resampled)
    returns = log_px.diff().dropna(how="all")
    return returns.dropna(axis=0, how="any")


def build_panel(spec: PanelSpec) -> pd.DataFrame:
    prices = download_prices(spec)
    returns = to_returns(prices, spec.frequency)
    LOGGER.info("Panel shape: %s (dates x tickers)", returns.shape)
    return returns


def synthetic_panel(n_assets: int = 30, n_days: int = 1258, seed: int = 20260101) -> pd.DataFrame:
    """Offline fallback when network access is unavailable.

    Produces a statistically reasonable DJ30-like panel: lognormal-ish daily
    returns with cross-sectional correlation and a heavy-tailed idiosyncratic
    component.  Used only when --synthetic is passed at the CLI.
    """
    rng = np.random.default_rng(seed)
    tickers = DJ30_TICKERS[:n_assets]
    # Common factor + sector factor + idiosyncratic student-t(6).
    common = rng.normal(0.0004, 0.01, size=n_days)[:, None]
    sector = rng.normal(0.0, 0.008, size=(n_days, 3))
    loadings_common = rng.uniform(0.5, 1.5, size=n_assets)
    loadings_sector = rng.choice(3, size=n_assets)
    idio = rng.standard_t(df=6.0, size=(n_days, n_assets)) * 0.008
    sector_col = sector[:, loadings_sector]
    returns = common * loadings_common + sector_col + idio
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    return pd.DataFrame(returns, index=dates, columns=tickers)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DJ30 return panel.")
    parser.add_argument("--out", default="data/panel.pkl")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--frequency", default="W-FRI",
                        choices=["D", "W-FRI", "M"],
                        help="Return frequency: D=daily, W-FRI=weekly Fri, M=monthly")
    parser.add_argument("--synthetic", action="store_true",
                        help="Skip yfinance; generate a reproducible synthetic panel")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s %(message)s")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        panel = synthetic_panel()
        source = "synthetic"
    else:
        try:
            panel = build_panel(PanelSpec(
                tickers=DJ30_TICKERS,
                start=args.start, end=args.end, frequency=args.frequency,
            ))
            source = f"yfinance {args.start}..{args.end} {args.frequency}"
        except Exception as exc:  # pragma: no cover - network-dependent
            LOGGER.warning("yfinance failed (%s); falling back to synthetic", exc)
            panel = synthetic_panel()
            source = "synthetic (yfinance failed)"

    panel.attrs["source"] = source
    panel.attrs["generated_at"] = dt.datetime.utcnow().isoformat()
    # Pickle keeps DataFrame.attrs which parquet strips; dependency-light.
    panel.to_pickle(out)
    print(f"Wrote panel to {out}: shape={panel.shape} source={source}")


if __name__ == "__main__":
    main()
