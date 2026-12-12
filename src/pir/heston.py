import numbers
import numpy as np


def _correlated_normals(rho, n_paths, rng):
    """(Z1, Z2) ~ N(0, 1) with corr(Z1, Z2) = rho, one draw per path."""
    z1 = rng.standard_normal(n_paths)
    z2 = rho * z1 + np.sqrt(1.0 - rho**2) * rng.standard_normal(n_paths)
    return z1, z2


def _check_heston_inputs(S0, T, v0, kappa, theta, xi, rho):
    """Raise ValueError if the market or model inputs are inadmissible."""
    if not S0 > 0:
        raise ValueError(f"S0 must be > 0, got {S0}")
    if not T > 0:
        raise ValueError(f"T must be > 0, got {T}")
    if not v0 >= 0:
        raise ValueError(f"v0 must be >= 0, got {v0}")
    if not kappa > 0:
        raise ValueError(f"kappa must be > 0, got {kappa}")
    if not theta > 0:
        raise ValueError(f"theta must be > 0, got {theta}")
    if not xi >= 0:
        raise ValueError(f"xi must be >= 0, got {xi}")
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"rho must be in [-1, 1], got {rho}")


def _check_int(name, value, minimum):
    """Raise ValueError unless value is an integer >= minimum (numpy integers accepted)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


def _heston_step(x, v, r, kappa, theta, xi, rho, dt, rng):
    """One log-Euler / full-truncation step. Updates x = ln S and v in place."""
    z1, z2 = _correlated_normals(rho, x.shape[0], rng)
    v_pos = np.maximum(v, 0.0)                  # full truncation
    sqrt_v_dt = np.sqrt(v_pos * dt)
    x += (r - 0.5 * v_pos) * dt + sqrt_v_dt * z1
    v += kappa * (theta - v_pos) * dt + xi * sqrt_v_dt * z2


def heston_mc(S0, K, T, r, v0, kappa, theta, xi, rho,
              n_steps=252, n_paths=100_000, seed=None):
    """European call under Heston: log-Euler scheme with full truncation.

    Returns the price and its 95% confidence interval.
    The CI covers the statistical error only, not the discretisation bias.
    """
    _check_heston_inputs(S0, T, v0, kappa, theta, xi, rho)
    if not K > 0:
        raise ValueError(f"K must be > 0, got {K}")
    _check_int("n_steps", n_steps, 1)
    _check_int("n_paths", n_paths, 2)

    rng = np.random.default_rng(seed)
    dt = T / n_steps
    x = np.full(n_paths, np.log(S0), dtype=float)
    v = np.full(n_paths, v0, dtype=float)
    for _ in range(n_steps):
        _heston_step(x, v, r, kappa, theta, xi, rho, dt, rng)
    payoff = np.exp(-r * T) * np.maximum(np.exp(x) - K, 0.0)
    price = payoff.mean()
    half = 1.96 * payoff.std(ddof=1) / np.sqrt(n_paths)
    return price, (price - half, price + half)


def heston_paths(S0, T, r, v0, kappa, theta, xi, rho,
                 n_steps=252, n_paths=5, seed=None):
    """Simulated Heston paths, for plotting.

    Returns (t, S, v): t has shape (n_steps + 1,), S and v have shape (n_paths, n_steps + 1).
    v is the raw scheme variable and can be slightly negative (full truncation).
    """
    _check_heston_inputs(S0, T, v0, kappa, theta, xi, rho)
    _check_int("n_steps", n_steps, 1)
    _check_int("n_paths", n_paths, 1)

    rng = np.random.default_rng(seed)
    dt = T / n_steps
    t = np.linspace(0.0, T, n_steps + 1)
    X = np.empty((n_paths, n_steps + 1))
    V = np.empty((n_paths, n_steps + 1))
    x = np.full(n_paths, np.log(S0), dtype=float)
    v = np.full(n_paths, v0, dtype=float)
    X[:, 0], V[:, 0] = x, v
    for k in range(n_steps):
        _heston_step(x, v, r, kappa, theta, xi, rho, dt, rng)
        X[:, k + 1], V[:, k + 1] = x, v
    return t, np.exp(X), V