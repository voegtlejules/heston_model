# src/pir/black_scholes.py
import numpy as np
from scipy.stats import norm
from pir.brownian import Brownian_path

# formule du prix d'un actif non risqué
def risk_free_asset(S_zero, T, n, r):
    dt = T/n
    S = np.zeros(n+1)
    S[0] = S_zero
    for i in range(1,n+1):
        S[i] = S[0] * np.exp(r * i *  dt)
    return S

# formule du prix d'un actif risqué
def prix_actif_risque(S_zero, T, n, tendance, taux_interet, sigma):
    dt = T/n
    S = np.zeros(n+1)
    S_tilde = np.zeros(n+1)
    S[0] = S_zero
    S_tilde[0] = S_zero
    brownian = Brownian_path(T,n) 
    for i in range(1,n+1):
        S[i] = S[0] * np.exp((tendance - 0.5 * sigma**2) * i * dt + sigma * brownian[i])
    for i in range(1,n+1):
        S_tilde[i] = S_tilde[0] * np.exp((tendance - taux_interet - 0.5 * sigma**2) * i * dt + sigma * brownian[i])
    return S,S_tilde

# calcul de l'actif risqué
def bs_q(r, sigma, T, n, S_zero): 
    dt = T / n
    S_q = np.zeros(n + 1)
    S_q[0] = S_zero
    brownian = Brownian_path(T, n) 
    for i in range(1, n + 1):
        S_q[i] = S_q[0] * np.exp((r - 0.5 * sigma**2) * i * dt + sigma * brownian[i])
    return S_q

def mc_call_pricer(K, T, n, r, sigma, S_zero, n_plot, N_sim=10_000):
    payoffs = np.zeros(N_sim)
    paths_plot = []
    for i in range(N_sim):
        S = bs_q(r,sigma,T,n,S_zero)
        payoffs[i] = np.maximum(S[-1] - K, 0.0)
        if i < n_plot:
            paths_plot.append(S)
    prix_mc = np.exp(-r * T) * np.mean(payoffs)
    erreur_std = np.exp(-r * T) * np.std(payoffs, ddof=1) / np.sqrt(N_sim)
    return prix_mc, 1.96 * erreur_std, np.array(paths_plot)

# formule fermée de BS pour un call européen
def bs_call(S0, K, r, sigma, T):
    """Black-Scholes closed-form price of a European call, Eq. (24) at t = 0."""
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

# formule fermée de BS pour un put européen
def bs_put(S0, K, r, sigma, T):
    """Black-Scholes closed-form price of a European put"""
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)

# approche monte carlo pour BS
def mc_call(S0, K, r, sigma, T, N, rng):
    """Monte Carlo price under Q, Eq. (18), with exact simulation of S_T (Eq. (16)).

    Returns the estimate and the half-width of the 95% CI, Eq. (20).
    """
    Z = rng.standard_normal(N)
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    payoff = np.exp(-r * T) * np.maximum(ST - K, 0.0)
    return payoff.mean(), 1.96 * payoff.std(ddof=1) / np.sqrt(N)

from scipy.optimize import brentq

# computing of the implied volatility of an asset under the BS model for a european call
def implied_vol(price, S0, K, r, T, kind="call"):
    """Invert the Black-Scholes formula in sigma with Brent's method.

    Returns NaN if the price is outside the no-arbitrage bounds (no solution).
    """
    pricer = bs_call if kind == "call" else bs_put
    f = lambda sigma: pricer(S0, K, r, sigma, T) - price
    try:
        return brentq(f, 1e-4, 5.0)
    except ValueError:
        return np.nan