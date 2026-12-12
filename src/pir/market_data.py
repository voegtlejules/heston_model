"""Download option chains from Yahoo Finance and save them as snapshots.

A snapshot is a folder data/raw/<TICKER>_<YYYY-MM-DD>/ containing:
    chain.csv : one row per listed option (all selected maturities)
    meta.json : spot, risk-free rate, date and download settings
Option prices change every minute and Yahoo keeps no history, so every
computation reads a saved snapshot instead of downloading again.
"""
import json
import math
from datetime import date, datetime
from pathlib import Path
import numpy as np

import pandas as pd
import yfinance as yf

from pir.paths import RAW


def fetch_spot(ticker):
    """Last closing price of the underlying."""
    return float(yf.Ticker(ticker).history(period="5d")["Close"].iloc[-1])


def fetch_rate():
    """13-week US T-bill yield (^IRX, in %), converted to a continuous rate."""
    irx = yf.Ticker("^IRX").history(period="5d")["Close"].iloc[-1]
    return math.log(1 + float(irx) / 100)


def fetch_chain(ticker, min_days, max_days, today):
    """All calls and puts for maturities between min_days and max_days."""
    tk = yf.Ticker(ticker)
    frames = []
    for expiry in tk.options:
        days = (date.fromisoformat(expiry) - today).days
        if not min_days <= days <= max_days:
            continue
        chain = tk.option_chain(expiry)
        for kind, df in (("call", chain.calls), ("put", chain.puts)):
            frames.append(df.assign(kind=kind, expiry=expiry, days=days))
    if not frames:
        raise RuntimeError(f"No maturity between {min_days} and {max_days} days for {ticker}")
    cols = ["expiry", "days", "kind", "strike", "bid", "ask", "lastPrice",
            "volume", "openInterest"]
    return pd.concat(frames)[cols].reset_index(drop=True)


def snapshot_folder(ticker, day=None):
    """Folder of the snapshot of `ticker` on `day` (default: today)."""
    day = day or date.today()
    return RAW / f"{ticker.lstrip('^')}_{day.isoformat()}"


def download_snapshot(ticker, min_days=20, max_days=400):
    """Download today's option chain of `ticker` and save it; returns the folder."""
    today = date.today()
    folder = snapshot_folder(ticker, today)
    folder.mkdir(parents=True, exist_ok=True)

    chain = fetch_chain(ticker, min_days, max_days, today)
    meta = {
        "ticker": ticker,
        "date": today.isoformat(),
        "downloaded_at": datetime.now().isoformat(timespec="seconds"),
        "spot": fetch_spot(ticker),
        "rate": fetch_rate(),
        "min_days": min_days,
        "max_days": max_days,
        "n_options": len(chain),
    }
    chain.to_csv(folder / "chain.csv", index=False)
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Snapshot saved to {folder} ({len(chain)} options, "
          f"{chain.expiry.nunique()} maturities, spot = {meta['spot']:.2f})")
    return folder


def load_snapshot(folder):
    """Read a saved snapshot: returns (chain DataFrame, meta dict)."""
    folder = Path(folder)
    chain = pd.read_csv(folder / "chain.csv")
    meta = json.loads((folder / "meta.json").read_text())
    return chain, meta

def historical_vol(folder, ticker, date, window=252):
    """Annualised historical volatility: std of daily log-returns x sqrt(252),
    over the `window` trading days ending at the snapshot date.

    The closing prices are cached in folder/history.csv, so that the figure can be
    reproduced later from exactly the same data.
    """
    path = Path(folder) / "history.csv"
    if path.exists():
        close = pd.read_csv(path, index_col=0)["Close"]
    else:
        end = pd.Timestamp(date) + pd.Timedelta(days=1)  # yfinance's end date is exclusive
        start = end - pd.Timedelta(days=int(window * 1.6))  # calendar days covering `window` sessions
        close = yf.Ticker(ticker).history(start=start, end=end)["Close"]
        close.to_frame("Close").to_csv(path)
    log_ret = np.log(close.to_numpy())
    log_ret = np.diff(log_ret)[-window:]
    return float(log_ret.std(ddof=1) * np.sqrt(252))