# src/pir/black_scholes.py
import numpy as np
from scipy.stats import norm

# formule fermée de BS
def bs_call(S0, K, r, sigma, T):
    """Black-Scholes closed-form price of a European call, Eq. (24) at t = 0."""
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

# approche monte carlo pour BS
def mc_call(S0, K, r, sigma, T, N, rng):
    """Monte Carlo price under Q, Eq. (18), with exact simulation of S_T (Eq. (16)).

    Returns the estimate and the half-width of the 95% CI, Eq. (20).
    """
    Z = rng.standard_normal(N)
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    payoff = np.exp(-r * T) * np.maximum(ST - K, 0.0)
    return payoff.mean(), 1.96 * payoff.std(ddof=1) / np.sqrt(N)