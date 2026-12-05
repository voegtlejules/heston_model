# scripts/BS_comparaison.py
"""Validation of the Monte Carlo pricer against the Black-Scholes closed form.

Produces:
  - mc_convergence.png : MC estimate with 95% CI vs N, and RMSE vs N (log-log)
  - printed table      : estimate, CI, error for a few N
  - printed coverage   : share of 95% CIs that contain the exact price
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pir.black_scholes import bs_call, mc_call

S0, K, r, sigma, T = 276.59, 275.0, 0.0415, 0.3235, 1.0
SEED = 2026
FIG_PATH = Path(__file__).resolve().parents[1] / "figures" / "mc_convergence.pdf"

exact = bs_call(S0, K, r, sigma, T)
print(f"Black-Scholes closed form: C0 = {exact:.4f}\n")

# --- 1. One run for increasing N: estimate and 95% CI ---
rng = np.random.default_rng(SEED)
Ns = np.unique(np.logspace(2, 6, 25).astype(int))
est, hw = np.array([mc_call(S0, K, r, sigma, T, N, rng) for N in Ns]).T

print(f"{'N':>9} {'MC estimate':>12} {'95% CI':>22} {'error':>8}")
for N in [10**2, 10**3, 10**4, 10**5, 10**6]:
    e, h = mc_call(S0, K, r, sigma, T, N, rng)
    print(f"{N:>9} {e:>12.4f}   [{e - h:8.3f}, {e + h:8.3f}] {e - exact:>8.3f}")

# --- 2. RMSE over independent runs, to show the N^{-1/2} rate ---
n_runs = 200
rmse = np.array(
    [
        np.sqrt(
            np.mean(
                [
                    (mc_call(S0, K, r, sigma, T, N, rng)[0] - exact) ** 2
                    for _ in range(n_runs)
                ]
            )
        )
        for N in Ns[Ns <= 10**5]
    ]
)

# --- 3. Coverage of the 95% confidence interval ---
N_cov, n_cov = 10_000, 1_000
hits = 0
for _ in range(n_cov):
    e, h = mc_call(S0, K, r, sigma, T, N_cov, rng)
    hits += e - h <= exact <= e + h
print(f"\nCoverage at N = {N_cov}: {hits / n_cov:.1%} of the 95% CIs contain C0")

# --- Figure ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

ax1.fill_between(Ns, est - hw, est + hw, alpha=0.25, label="95% confidence interval")
ax1.plot(Ns, est, "o-", ms=3, label="Monte Carlo estimate")
ax1.axhline(exact, color="black", lw=1.2, ls="--", label=f"Closed form ({exact:.2f})")
ax1.set_xscale("log")
ax1.set_xlabel("Number of simulations $N$")
ax1.set_ylabel("Call price $C_0$")
ax1.set_title("Monte Carlo estimate vs closed form")
ax1.legend()

Ns_r = Ns[Ns <= 10**5]
ax2.loglog(Ns_r, rmse, "o-", ms=3, label=f"RMSE over {n_runs} runs")
ax2.loglog(
    Ns_r,
    rmse[0] * np.sqrt(Ns_r[0] / Ns_r),
    "k--",
    lw=1,
    label=r"Slope $-1/2$ ($\propto N^{-1/2}$)",
)
ax2.set_xlabel("Number of simulations $N$")
ax2.set_ylabel("Root mean squared error")
ax2.set_title("Convergence rate")
ax2.legend()

FIG_PATH.parent.mkdir(parents=True, exist_ok=True)  # crée figures/ s'il n'existe pas
fig.tight_layout()
fig.savefig(FIG_PATH)
print(f"\nFigure saved to {FIG_PATH}")
