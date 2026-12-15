import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split
from pir.paths import PROCESSED
from pir.heston_surface import PARAM_LOWER, PARAM_UPPER
from pir.deep_calibration import HestonSurrogateMLP, normalize_params, DEFAULT_MODEL_PATH


def main(epochs: int = 150, batch_size: int = 256, lr: float = 1e-3):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Entraînement PyTorch sur : {device}")

    data = np.load(PROCESSED / "heston_mc_dataset.npz")
    X_norm = normalize_params(
        data["X"],
        PARAM_LOWER.astype(np.float32),
        PARAM_UPPER.astype(np.float32),
    )
    Y_raw = data["Y"]

    dataset = TensorDataset(torch.tensor(X_norm), torch.tensor(Y_raw))
    n_val = int(0.15 * len(dataset))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = HestonSurrogateMLP(in_dim=5, out_dim=Y_raw.shape[1], hidden_dim=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=10)
    criterion = nn.MSELoss()

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                val_loss += criterion(model(bx), by).item() * bx.size(0)
        val_loss /= n_val
        scheduler.step(val_loss)

        if epoch % 25 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}/{epochs} | Val RMSE (IV) : {np.sqrt(val_loss):.5f}")

    train_time = time.perf_counter() - t0
    torch.save(
        {
            "state_dict": model.state_dict(),
            "out_dim": Y_raw.shape[1],
            "param_lower": PARAM_LOWER,
            "param_upper": PARAM_UPPER,
            "train_time_sec": train_time,
        },
        DEFAULT_MODEL_PATH,
    )
    print(f"Modèle sauvegardé dans {DEFAULT_MODEL_PATH} ({train_time:.2f} s)")


if __name__ == "__main__":
    main()