import time
import numpy as np
import torch
import torch.nn as nn
from pir.paths import ROOT

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_MODEL_PATH = MODELS_DIR / "heston_mlp.pt"


class HestonSurrogateMLP(nn.Module):
    """Approximant différentiable : Theta normalisé (5) -> Surface IV (32)."""

    def __init__(self, in_dim: int = 5, out_dim: int = 32, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def normalize_params(theta, lower, upper):
    return 2.0 * (theta - lower) / (upper - lower) - 1.0


def denormalize_params(theta_norm, lower, upper):
    return lower + 0.5 * (theta_norm + 1.0) * (upper - lower)


def calibrate_heston_dl(iv_market_flat: np.ndarray, ckpt: dict, n_steps: int = 400, lr: float = 0.04):
    """Phase On-line : calibration par descente de gradient sur l'entrée Theta (poids figés)."""
    model = HestonSurrogateMLP(in_dim=5, out_dim=ckpt["out_dim"], hidden_dim=128)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    lower = torch.tensor(ckpt["param_lower"], dtype=torch.float32)
    upper = torch.tensor(ckpt["param_upper"], dtype=torch.float32)
    target = torch.tensor(iv_market_flat, dtype=torch.float32)

    # Multi-start (3 points initiaux) pour éviter tout minimum local en quelques ms
    u = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 0.0],
         [-0.5, -0.3, -0.5, 0.3, -0.4],
         [0.5, 0.3, 0.5, -0.3, 0.3]],
        dtype=torch.float32,
        requires_grad=True,
    )
    optimizer = torch.optim.Adam([u], lr=lr)

    t0 = time.perf_counter()
    for _ in range(n_steps):
        optimizer.zero_grad()
        pred = model(torch.tanh(u))
        losses = torch.mean((pred - target[None, :]) ** 2, dim=1)
        losses.sum().backward()
        optimizer.step()

    with torch.no_grad():
        pred_final = model(torch.tanh(u))
        final_losses = torch.mean((pred_final - target[None, :]) ** 2, dim=1)
        best_idx = int(torch.argmin(final_losses))
        theta_hat = denormalize_params(torch.tanh(u[best_idx]), lower, upper).numpy()

    elapsed = time.perf_counter() - t0
    return theta_hat, elapsed