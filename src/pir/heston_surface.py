import numpy as np
from scipy.stats import norm

# Grille fixe partagée entre génération off-line et calibration on-line
K_GRID = np.array([-0.20, -0.12, -0.06, -0.02, 0.00, 0.02, 0.06, 0.12], dtype=float)
T_GRID = np.array([0.05, 0.15, 0.35, 0.75], dtype=float)

# Bornes de l'hypercube des paramètres Heston : [v0, kappa, theta, xi, rho]
PARAM_NAMES = ["v0", "kappa", "theta", "xi", "rho"]
PARAM_LOWER = np.array([0.005, 0.30, 0.005, 0.10, -0.95], dtype=float)
PARAM_UPPER = np.array([0.250, 6.00, 0.250, 1.50, -0.05], dtype=float)


def generate_crn(n_half_paths, n_steps, seed=42):
    """Pré-génère (Z1, Z2) avec variables antithétiques."""
    rng = np.random.default_rng(seed)
    z1_half = rng.standard_normal((n_half_paths, n_steps))
    z2_half = rng.standard_normal((n_half_paths, n_steps))
    return np.vstack([z1_half, -z1_half]), np.vstack([z2_half, -z2_half])


def heston_surface_prices_mc(
    v0, kappa, theta, xi, rho,
    k_grid=K_GRID, T_grid=T_GRID, dt=0.005,
    n_half_paths=15_000, crn=None, rng=None,
):
    """Prix de Calls normalisés (S0=1, r=0) sur (T_grid, k_grid) en une passe MC."""
    step_indices = [int(round(T / dt)) for T in T_grid]
    n_steps = max(step_indices)
    sqrt_dt = np.sqrt(dt)
    sqrt_1_rho2 = np.sqrt(max(1.0 - rho**2, 0.0))

    if crn is not None:
        z1_mat, z2_mat = crn
    else:
        if rng is None:
            rng = np.random.default_rng()
        z1_h = rng.standard_normal((n_half_paths, n_steps))
        z2_h = rng.standard_normal((n_half_paths, n_steps))
        z1_mat = np.vstack([z1_h, -z1_h])
        z2_mat = np.vstack([z2_h, -z2_h])

    n_paths = z1_mat.shape[0]
    x = np.zeros(n_paths, dtype=float)
    v = np.full(n_paths, v0, dtype=float)
    K_vec = np.exp(k_grid)
    step_set = set(step_indices)
    prices = {}

    for step in range(1, n_steps + 1):
        z1 = z1_mat[:, step - 1]
        z2 = rho * z1 + sqrt_1_rho2 * z2_mat[:, step - 1]
        v_pos = np.maximum(v, 0.0)
        sqrt_v_dt = np.sqrt(v_pos) * sqrt_dt
        x += -0.5 * v_pos * dt + sqrt_v_dt * z1
        v += kappa * (theta - v_pos) * dt + xi * sqrt_v_dt * z2

        if step in step_set:
            payoffs = np.maximum(np.exp(x)[:, None] - K_vec[None, :], 0.0)
            prices[step] = payoffs.mean(axis=0)

    return np.array([prices[s] for s in step_indices], dtype=float)


def _bs_iv_grid_newton(prices, k_grid=K_GRID, T_grid=T_GRID, tol=1e-6, max_iter=40):
    """Inversion vectorisée de Black-Scholes (S0=1, r=0, K=exp(k))."""
    K = np.exp(k_grid)[None, :]
    T = T_grid[:, None]
    sqrt_T = np.sqrt(T)
    intrinsic = np.maximum(1.0 - K, 0.0)
    prices_safe = np.clip(prices, intrinsic + 1e-7, 1.0 - 1e-7)

    sigma = np.full_like(prices_safe, 0.25)
    for _ in range(max_iter):
        d1 = (-np.log(K) + 0.5 * sigma**2 * T) / (sigma * sqrt_T)
        d2 = d1 - sigma * sqrt_T
        diff = (norm.cdf(d1) - K * norm.cdf(d2)) - prices_safe
        if np.max(np.abs(diff)) < tol:
            break
        vega = np.maximum(norm.pdf(d1) * sqrt_T, 1e-8)
        sigma = np.clip(sigma - diff / vega, 1e-3, 3.0)
    return sigma


def heston_surface_iv_mc(
    params, k_grid=K_GRID, T_grid=T_GRID, dt=0.005,
    n_half_paths=15_000, crn=None, rng=None,
):
    """Retourne la surface de volatilité implicite aplatie (len(T_grid)*len(K_grid),)."""
    prices = heston_surface_prices_mc(
        *params, k_grid=k_grid, T_grid=T_grid, dt=dt,
        n_half_paths=n_half_paths, crn=crn, rng=rng,
    )
    return _bs_iv_grid_newton(prices, k_grid=k_grid, T_grid=T_grid).ravel()