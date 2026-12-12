# scripts/BS_comparaison.py
"""Validation of the Monte Carlo pricer against the Black-Scholes closed form.

Produces:
  - mc_convergence.png : MC estimate with 95% CI vs N, and RMSE vs N (log-log)
  - printed table      : estimate, CI, error for a few N
  - printed coverage   : share of 95% CIs that contain the exact price
  - printed timings    : computation time of the closed form vs Monte Carlo
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import time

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


# --- 4. Computational cost: closed form vs Monte Carlo ---
def median_time(f, n_repeat):
    """Median wall-clock time of f() over n_repeat calls, in seconds.

    A first untimed call absorbs one-off costs (lazy initialisation, caches).
    """
    f()
    times = []
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        f()
        times.append(time.perf_counter() - t0)
    return np.median(times)


rng_time = np.random.default_rng(SEED + 1)  # separate stream: results above unchanged
t_bs = median_time(lambda: bs_call(S0, K, r, sigma, T), n_repeat=1000)

N_time = np.array([10**2, 10**3, 10**4, 10**5, 10**6])
t_mc = np.array(
    [
        median_time(
            lambda: mc_call(S0, K, r, sigma, T, N, rng_time),
            n_repeat=20 if N <= 10**5 else 5,
        )
        for N in N_time
    ]
)

print(f"\nClosed form: {t_bs * 1e6:.1f} us per price")
print(f"{'N':>9} {'MC time':>12} {'x closed form':>14}")
for N, t in zip(N_time, t_mc):
    print(f"{N:>9} {t * 1e3:>9.3f} ms {t / t_bs:>14.0f}")

# --- Figure ---
fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(11, 4.2))

ax1.fill_between(Ns, est - hw, est + hw, alpha=0.25, label="95% confidence interval")
ax1.plot(Ns, est, "o-", ms=3, label="Monte Carlo estimate")
ax1.axhline(exact, color="black", lw=1.2, ls="--", label=f"Closed form ({exact:.2f})")
ax1.set_xscale("log")
ax1.set_xlabel("Number of simulations $N$")
ax1.set_ylabel("Call price $C_0$")
ax1.set_title("Monte Carlo estimate vs closed form")
ax1.legend()

ax3.loglog(N_time, t_mc * 1e3, "o-", ms=3, label="Monte Carlo")
ax3.axhline(t_bs * 1e3, color="black", lw=1.2, ls="--", label="Closed form")
ax3.set_xlabel("Number of simulations $N$")
ax3.set_ylabel("Computation time per price (ms)")
ax3.set_title("Computational cost")
ax3.legend()

FIG_PATH.parent.mkdir(parents=True, exist_ok=True)  # crée figures/ s'il n'existe pas
fig.tight_layout()
fig.savefig(FIG_PATH)
print(f"\nFigure saved to {FIG_PATH}")
