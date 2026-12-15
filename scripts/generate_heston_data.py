import time
import numpy as np
from scipy.stats import qmc
from pir.paths import PROCESSED
from pir.heston_surface import K_GRID, T_GRID, PARAM_LOWER, PARAM_UPPER, heston_surface_iv_mc


def main(n_samples: int = 8_000, n_half_paths: int = 12_000, seed: int = 42):
    out_path = PROCESSED / "heston_mc_dataset.npz"
    t0 = time.perf_counter()

    sampler = qmc.LatinHypercube(d=5, seed=seed)
    X_params = qmc.scale(sampler.random(n=n_samples), PARAM_LOWER, PARAM_UPPER)

    n_outputs = len(T_GRID) * len(K_GRID)
    Y_surfaces = np.zeros((n_samples, n_outputs), dtype=np.float64)
    rng = np.random.default_rng(seed)

    for j in range(n_samples):
        Y_surfaces[j] = heston_surface_iv_mc(X_params[j], n_half_paths=n_half_paths, rng=rng)
        if (j + 1) % 500 == 0:
            print(f"[{j + 1}/{n_samples}] surfaces générées ({time.perf_counter() - t0:.1f} s)")

    np.savez(
        out_path,
        X=X_params.astype(np.float32),
        Y=Y_surfaces.astype(np.float32),
        k_grid=K_GRID,
        T_grid=T_GRID,
        param_lower=PARAM_LOWER,
        param_upper=PARAM_UPPER,
    )
    print(f"Dataset sauvegardé : {out_path} ({time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main(n_samples=8_000, n_half_paths=12_000)