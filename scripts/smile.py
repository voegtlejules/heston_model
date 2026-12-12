"""Implied volatility smiles and surface from Yahoo Finance option prices.

Usage:
    python scripts/smile.py                       # today's ^SPX snapshot (downloaded if needed)
    python scripts/smile.py --ticker AAPL         # another underlying
    python scripts/smile.py --snapshot data/raw/SPX_2026-12-05   # reuse a saved snapshot
    python scripts/smile.py --refresh             # force a new download today

The market data is always saved in data/raw/ before any computation, so that the
figures in the report can be reproduced later from exactly the same prices.
"""

import argparse
from pathlib import Path

from pir.paths import FIGURES, PROCESSED
from pir.smile import clean, compute_smiles, plot_smiles, plot_vol_surface
from pir.market_data import download_snapshot, historical_vol, load_snapshot, snapshot_folder

def get_snapshot(ticker, snapshot, refresh, min_days, max_days):
    """Saved snapshot if given or already downloaded today, otherwise a new download."""
    if snapshot:
        return Path(snapshot)
    today_folder = snapshot_folder(ticker)
    if (today_folder / "chain.csv").exists() and not refresh:
        print(f"Using today's saved snapshot: {today_folder}")
        return today_folder
    return download_snapshot(ticker, min_days, max_days)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ticker", default="^SPX")
    parser.add_argument("--snapshot", help="saved snapshot folder to reuse")
    parser.add_argument("--refresh", action="store_true", help="force a new download")
    parser.add_argument("--min-days", type=int, default=5)
    parser.add_argument("--max-days", type=int, default=400)
    parser.add_argument("--n-smiles", type=int, default=5, help="maturities to plot")
    parser.add_argument(
        "--min-points",
        type=int,
        default=20,
        help="drop maturities with fewer valid implied vols",
    )
    parser.add_argument(
        "--price",
        choices=["mid", "last"],
        default="mid",
        help="mid of bid/ask (market open) or last traded price (weekends)",
    )
    parser.add_argument(
        "--otm-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep only OTM options (puts K < F, calls K >= F)",
    )
    parser.add_argument(
        "--x",
        choices=["strike", "logm", "both"],
        default="both",
        help="x-axis: strike K, log-moneyness ln(K/F), or both",
    )
    args = parser.parse_args()

    folder = get_snapshot(
        args.ticker, args.snapshot, args.refresh, args.min_days, args.max_days
    )
    chain, meta = load_snapshot(folder)
    cleaned = clean(chain, meta["spot"], price=args.price)
    smiles = compute_smiles(
        cleaned, meta, min_points=args.min_points, otm_only=args.otm_only
    )
    smiles.to_csv(PROCESSED / f"smiles_{folder.name}.csv", index=False)

    print(
        f"{len(chain)} quotes -> {len(cleaned)} after cleaning -> "
        f"{len(smiles)} implied vols over {smiles.expiry.nunique()} maturities"
    )
    summary = smiles.groupby("days").agg(
        points=("iv", "size"),
        atm_vol=("iv", "median"),
        q_implied=("q_implied", "first"),
    )
    print(summary.round(4).to_string())

    fig_path = FIGURES / f"smile_{folder.name}_{args.x}.png"
    plot_smiles(smiles, meta, args.n_smiles, fig_path, x=args.x)
    print(f"Smiles: {fig_path}")

    sigma_hist = historical_vol(folder, args.ticker, meta["date"])
    print(f"Historical volatility (1 year): {100 * sigma_hist:.2f}%")

    surf_path = FIGURES / f"surface_{folder.name}.png"
    plot_vol_surface(smiles, meta, surf_path, sigma_hist=sigma_hist)
    print(f"Surface: {surf_path}")