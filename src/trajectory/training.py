# src/trajectory/training.py
"""
Stage 3b: Train the Bi-LSTM trajectory predictor on sliding-window sequences.

Run from D:\\AeroNexus:
    python -m src.trajectory.training

Inputs (data/processed/trajectory/):
    train_windows.npz, validation_windows.npz  (Xn, yn = standardized)

Outputs:
    models/trajectory/bilstm_traj.pt
    outputs/metrics/m2_bilstm_train_hist.json
"""
import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

DATA_DIR  = "data/processed/trajectory"
MODEL_DIR = "models/trajectory"
MET_DIR   = "outputs/metrics"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(MET_DIR, exist_ok=True)

BATCH_SIZE = 128
LR         = 1e-3
EPOCHS     = 40
PATIENCE   = 5        # small val set -> give it more chances
SEED       = 42


class BiLSTMTraj(nn.Module):
    def __init__(self, in_dim: int = 2, out_dim: int = 2,
                 hidden: int = 64, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden * 2, out_dim)

    def forward(self, x):
        # x: (B, W, in_dim)
        out, _ = self.lstm(x)               # (B, W, 2*hidden)
        return self.head(out[:, -1, :])     # predict single next step (B, 2)


def _load_split(name: str):
    d = np.load(os.path.join(DATA_DIR, f"{name}_windows.npz"))
    return d["Xn"].astype(np.float32), d["yn"].astype(np.float32)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}")

    Xtr, ytr_full = _load_split("train")
    Xva, yva_full = _load_split("validation")
    # Take single-step horizon (first future point) as prediction target
    ytr = ytr_full[:, 0, :]
    yva = yva_full[:, 0, :]

    print(f"[data] Xtr={Xtr.shape}  Xva={Xva.shape}")

    train_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=(device == "cuda"))
    Xva_t = torch.from_numpy(Xva).to(device)
    yva_t = torch.from_numpy(yva).to(device)

    model = BiLSTMTraj(in_dim=Xtr.shape[-1]).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history = []
    t_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optim.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optim.step()
            total_loss += loss.item() * len(xb)
        train_loss = total_loss / len(train_ds)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva_t), yva_t).item()

        history.append({"epoch": epoch, "train": train_loss, "val": val_loss})
        print(f"[ep {epoch:02d}] train={train_loss:.6f}  val={val_loss:.6f}")

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {"state_dict": model.state_dict(),
                 "in_dim": Xtr.shape[-1],
                 "hidden": 64,
                 "layers": 2},
                os.path.join(MODEL_DIR, "bilstm_traj.pt"),
            )
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"[early stop] at epoch {epoch} (best was {best_epoch})")
                break

    elapsed = time.time() - t_start
    summary = {
        "best_val_mse": best_val,
        "best_epoch": best_epoch,
        "total_epochs": len(history),
        "elapsed_seconds": elapsed,
        "history": history,
    }
    with open(os.path.join(MET_DIR, "m2_bilstm_train_hist.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[done] best_val_mse={best_val:.6f} at epoch {best_epoch}")
    print(f"[done] elapsed {elapsed:.1f}s")
    print(f"[done] saved -> {MODEL_DIR}/bilstm_traj.pt")


if __name__ == "__main__":
    main()