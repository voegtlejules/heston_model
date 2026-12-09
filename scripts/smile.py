"""Implied volatility smiles from Yahoo Finance option prices.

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

from pir.market_data import download_snapshot, load_snapshot, snapshot_folder
from pir.paths import FIGURES, PROCESSED
from pir.smile import clean, compute_smiles, plot_smiles
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from scipy.interpolate import interp1d


def get_snapshot(ticker, snapshot, refresh, min_days, max_days):
    """Saved snapshot if given or already downloaded today, otherwise a new download."""
    if snapshot:
        return Path(snapshot)
    today_folder = snapshot_folder(ticker)
    if (today_folder / "chain.csv").exists() and not refresh:
        print(f"Using today's saved snapshot: {today_folder}")
        return today_folder
    return download_snapshot(ticker, min_days, max_days)

def plot_vol_surface(smiles, meta, fig_path):
    S0 = meta["spot"]
    x = np.log(smiles["strike"].values / S0)  
    y = smiles["days"].values / 365.0         
    z = smiles["iv"].values * 100.0          

    xi = np.linspace(np.percentile(x, 2), np.percentile(x, 98), 60)
    yi = np.linspace(y.min(), y.max(), 40)
    X, Y = np.meshgrid(xi, yi)

    Z = griddata((x, y), z, (X, Y), method="linear")

    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(
        X, Y, Z,
        cmap="viridis",
        edgecolor="none",
        alpha=0.9,
        antialiased=True,
    )

    ax.scatter(x, y, z, color="black", s=6, alpha=0.35, label="Quotes marché")

    ax.set_title(f"Surface de volatilité implicite — {meta.get('ticker', '^SPX')} ($S_0 = {S0:.2f}$)")
    ax.set_xlabel("Log-moneyness $\\ln(K/S_0)$")
    ax.set_ylabel("Maturité $T$ (années)")
    ax.set_zlabel("Volatilité implicite $\\sigma_{\\mathrm{imp}}$ (%)")

    ax.view_init(elev=25, azim=-130)

    fig.colorbar(surf, shrink=0.55, aspect=12, pad=0.1, label="IV (%)")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)

def plot_vol_surface2(smiles, meta, fig_path):
    S0 = meta["spot"]
    df = smiles.copy()
    df["logm"] = np.log(df["strike"] / S0)
    df["T"] = df["days"] / 365.0
    df["iv_pct"] = df["iv"] * 100.0

    # 1. On garde les maturités >= 7 jours et une fenêtre propre autour de ATM
    df = df[(df["days"] >= 7) & (df["logm"] >= -0.20) & (df["logm"] <= 0.08)]

    k_grid = np.linspace(-0.18, 0.06, 60)
    maturities = []
    iv_rows = []

    for T_val, group in df.groupby("T"):
        group = group.sort_values("logm").drop_duplicates("logm")
        if len(group) >= 8 and group["logm"].min() <= -0.10 and group["logm"].max() >= 0.02:
            f_interp = interp1d(
                group["logm"], group["iv_pct"],
                kind="linear", bounds_error=False, fill_value="extrapolate"
            )
            maturities.append(T_val)
            iv_rows.append(f_interp(k_grid))

    print(f"Surface 3D : {len(maturities)} maturités retenues.")

    T_grid = np.array(maturities)
    K_mesh, T_mesh = np.meshgrid(k_grid, T_grid)
    Z_mesh = np.array(iv_rows)

    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(
        K_mesh, T_mesh, Z_mesh,
        cmap="viridis",
        edgecolor="k",
        linewidth=0.15,
        alpha=0.92,
        antialiased=True,
    )

    ax.set_title(f"Implied Volatility Surface — {meta.get('ticker', '^SPX')} ($S_0 = {S0:.2f}$)", pad=15)
    ax.set_xlabel("Log-moneyness $\\ln(K/S_0)$", labelpad=10)
    ax.set_ylabel("Maturity $T$ (years)", labelpad=10)
    ax.set_zlabel("Implied Volatility $\\sigma_{\\mathrm{imp}}$ (%)", labelpad=8)

    ax.view_init(elev=28, azim=-55)

    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    fig.colorbar(surf, shrink=0.55, aspect=14, pad=0.08, label="IV (%)")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)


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
    fig_path = FIGURES / f"smile_{folder.name}_{args.x}.png"
    plot_smiles(smiles, meta, args.n_smiles, fig_path, x=args.x)
    surf_path = FIGURES / f"surface_{folder.name}.png"
    plot_vol_surface2(smiles, meta, surf_path)
    print(f"Surface: {surf_path}")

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
    print(f"Figure: {fig_path}")
