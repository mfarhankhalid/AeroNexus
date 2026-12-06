# src/trajectory/evaluation.py
"""
Stage 3c: Evaluate the trained Bi-LSTM on the test set.
Reports RMSE, MAE, and single-step ADE in real geographic units.
Also reports a naive "persistence + velocity" baseline for comparison.
"""
import os
import json
import numpy as np
import torch
from .training import BiLSTMTraj

DATA_DIR  = "data/processed/trajectory"
MODEL_DIR = "models/trajectory"
MET_DIR   = "outputs/metrics"
os.makedirs(MET_DIR, exist_ok=True)


def _load_scaler():
    with open(os.path.join(DATA_DIR, "traj_scaler.json")) as f:
        return json.load(f)


def _denorm(arr, scaler):
    m = np.array(scaler["mean"], np.float32)
    s = np.array(scaler["std"],  np.float32)
    return arr * s + m


def _load_model():
    ckpt = torch.load(os.path.join(MODEL_DIR, "bilstm_traj.pt"),
                      map_location="cpu")
    model = BiLSTMTraj(in_dim=ckpt["in_dim"],
                       hidden=ckpt.get("hidden", 64),
                       layers=ckpt.get("layers", 2))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def main():
    scaler = _load_scaler()
    d = np.load(os.path.join(DATA_DIR, "test_windows.npz"))
    Xn, yn = d["Xn"].astype(np.float32), d["yn"].astype(np.float32)
    X_raw, y_raw = d["X"], d["y"]
    print(f"[eval] test windows: {len(Xn):,}")

    model = _load_model()

    # ---- model prediction ----
    with torch.no_grad():
        pred_n = model(torch.from_numpy(Xn)).cpu().numpy()   # (N, 2) normalized
    true_n = yn[:, 0, :]                                     # (N, 2) normalized

    pred = _denorm(pred_n, scaler)     # (N, 2) lat/lon degrees
    true = _denorm(true_n, scaler)

    # ---- naive baseline: last position + last velocity ----
    last_n = Xn[:, -1, :]                # (N, 2) normalized
    prev_n = Xn[:, -2, :]                # (N, 2) normalized
    delta_n = last_n - prev_n
    baseline_n = last_n + delta_n        # (N, 2) normalized
    baseline = _denorm(baseline_n, scaler)

    # ---- metrics ----
    def _metrics(name, yhat, ytrue):
        err = yhat - ytrue
        rmse = float(np.sqrt((err ** 2).mean()))
        mae  = float(np.abs(err).mean())
        ade  = float(np.linalg.norm(err, axis=-1).mean())    # Euclidean degrees
        lat_rmse = float(np.sqrt((err[:, 0] ** 2).mean()))
        lon_rmse = float(np.sqrt((err[:, 1] ** 2).mean()))
        # Approx km: 1 deg lat ≈ 111 km; 1 deg lon ≈ 111*cos(lat) km
        lat_km = lat_rmse * 111.0
        lon_km = lon_rmse * 111.0 * np.cos(np.radians(true[:, 0].mean()))
        print(f"  [{name}] RMSE={rmse:.6f} deg | MAE={mae:.6f} | "
              f"ADE={ade:.6f} | lat_rmse≈{lat_km:.2f} km | lon_rmse≈{lon_km:.2f} km")
        return {"rmse_deg": rmse, "mae_deg": mae, "ade_deg": ade,
                "lat_rmse_km": lat_km, "lon_rmse_km": lon_km}

    print("\n[eval] metrics (1-step ahead prediction):")
    m_bilstm = _metrics("BiLSTM",   pred,     true)
    m_base   = _metrics("baseline", baseline, true)

    gain = (m_base["rmse_deg"] - m_bilstm["rmse_deg"]) / m_base["rmse_deg"] * 100
    print(f"\n[eval] BiLSTM improvement over naive baseline: {gain:.1f}%")

    out = {
        "n_test": int(len(Xn)),
        "bilstm": {k: float(v) for k, v in m_bilstm.items()},
        "baseline_velocity_persistence": {k: float(v) for k, v in m_base.items()},
        "bilstm_vs_baseline_rmse_gain_pct": float(gain),
    }
    with open(os.path.join(MET_DIR, "m2_bilstm_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[eval] saved -> {MET_DIR}/m2_bilstm_metrics.json")

if __name__ == "__main__":
    main()