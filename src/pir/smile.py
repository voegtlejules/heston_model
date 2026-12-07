"""Implied volatility smiles computed from an option chain."""
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pir.black_scholes import implied_vol


def clean(chain, spot, max_rel_spread=0.3, moneyness=(0.6, 1.3), price="mid"):
    """Keep reliable quotes only.

    price = "mid":  mid of bid and ask (best, needs live quotes: market open);
    price = "last": last traded price, keeping options traded during the last
                    session (fallback when bid/ask are missing, e.g. at weekends).
    One quote is kept per (expiry, kind, strike): on some dates the chain lists two
    contracts with the same strike (e.g. SPX and SPXW); we keep the most traded one.
    """
    if price == "mid":
        c = chain[(chain.bid > 0) & (chain.ask > 0)].copy()
        c["mid"] = (c.bid + c.ask) / 2
        c = c[(c.ask - c.bid) / c.mid <= max_rel_spread]
    elif price == "last":
        c = chain[(chain.lastPrice > 0) & (chain.volume.fillna(0) > 0)].copy()
        c["mid"] = c.lastPrice
    else:
        raise ValueError(f"price must be 'mid' or 'last', got {price!r}")
    c = c[c.strike.between(moneyness[0] * spot, moneyness[1] * spot)]
    c = (c.sort_values("openInterest", ascending=False)
          .drop_duplicates(["expiry", "kind", "strike"])
          .sort_values(["expiry", "kind", "strike"]))
    return c


def implied_forward(chain_T, spot, r, T, n_strikes=5):
    """Forward price F from put-call parity C - P = e^{-rT} (F - K).

    Each strike quoted for both calls and puts gives an estimate K + e^{rT}(C - P);
    we take the median over the n_strikes strikes where |C - P| is smallest
    (closest to the money), which is robust to a single bad quote.
    This absorbs dividends without guessing them.
    """
    calls = chain_T[chain_T.kind == "call"].set_index("strike").mid
    puts = chain_T[chain_T.kind == "put"].set_index("strike").mid
    common = calls.index.intersection(puts.index)
    if len(common) == 0:
        return spot * math.exp(r * T)  # fallback: no dividends
    diff = calls[common] - puts[common]
    near = diff.abs().nsmallest(n_strikes).index
    return float(np.median(near + math.exp(r * T) * diff[near]))


def compute_smiles(chain, meta, min_points=20, otm_only=True):
    """Implied volatility of out-of-the-money options, for every maturity.

    Maturities with fewer than min_points valid implied volatilities are dropped.
    """
    spot, r = meta["spot"], meta["rate"]
    rows = []
    for expiry, cT in chain.groupby("expiry"):
        T = cT.days.iloc[0] / 365
        F = implied_forward(cT, spot, r, T)
        S_eff = F * math.exp(-r * T)  # effective spot S0 e^{-qT}: absorbs the dividends
        # out-of-the-money options only: puts below the forward, calls above
        if otm_only:
            # out-of-the-money options only: puts below the forward, calls above
            otm = cT[((cT.kind == "put") & (cT.strike < F)) |
                     ((cT.kind == "call") & (cT.strike >= F))].copy()
        else:
            otm = cT.copy()  # calls and puts at every strike (for diagnostics)
        otm["iv"] = [implied_vol(m, S_eff, k, r, T, kind)
                     for m, k, kind in zip(otm.mid, otm.strike, otm.kind)]
        otm = otm.dropna(subset=["iv"])
        if len(otm) < min_points:
            continue
        otm["T"], otm["forward"] = T, F
        otm["q_implied"] = r - math.log(F / spot) / T  # for information only
        otm["log_moneyness"] = np.log(otm.strike / F)
        rows.append(otm)
    if not rows:
        raise RuntimeError("No maturity with enough valid quotes: check the snapshot "
                           "(was it downloaded while the market was open?)")
    return pd.concat(rows).sort_values(["days", "strike"]).reset_index(drop=True)


def _draw_smiles(ax, smiles, picks, meta, x):
    """Draw the selected maturities on one axis, against K (x="strike") or ln(K/F)."""
    cmap = plt.get_cmap("viridis")
    for i, d in enumerate(picks):
        s = smiles[smiles.days == d].sort_values("strike")
        xs = s.strike if x == "strike" else s.log_moneyness
        ax.plot(xs, s.iv, "o-", ms=2.5, lw=1, color=cmap(i / max(len(picks) - 1, 1)),
                label=f"T = {d} days")
    if x == "strike":
        ax.axvline(meta["spot"], color="red", lw=1, ls="--", label="Spot $S_0$")
        ax.set_xlabel("Strike $K$")
    else:
        ax.axvline(0, color="red", lw=1, ls="--", label="At the money ($K=F$)")
        ax.set_xlabel(r"Log-moneyness $\ln(K/F)$")
    ax.legend()


def plot_smiles(smiles, meta, n_smiles, out_path, x="strike"):
    """Plot n_smiles maturities spread over the available ones.

    x = "strike" plots against K (with the spot marked), x = "logm" against ln(K/F),
    which makes smiles of different maturities easier to compare,
    x = "both" draws the two panels side by side.
    """
    days = np.sort(smiles.days.unique())
    picks = days[np.unique(np.linspace(0, len(days) - 1,
                                       min(n_smiles, len(days))).round().astype(int))]
    kinds = ["strike", "logm"] if x == "both" else [x]
    fig, axes = plt.subplots(1, len(kinds), figsize=(7 * len(kinds), 4.5),
                             sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        _draw_smiles(ax, smiles, picks, meta, kind)
    axes[0][0].set_ylabel(r"Implied volatility $\hat\sigma$")
    fig.suptitle(f"{meta['ticker'].lstrip('^')} implied volatility smiles, {meta['date']}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)