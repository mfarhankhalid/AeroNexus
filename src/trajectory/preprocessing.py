# src/trajectory/preprocessing.py
"""
Stage 2: Build sliding-window sequences + Isolation Forest feature matrices
from cleaned parquet files.

Run from D:\\AeroNexus:
    python -m src.trajectory.preprocessing

Outputs (data/processed/trajectory/):
    train_windows.npz / validation_windows.npz / test_windows.npz
        X     : (N, W, 2) raw lat/lon window   (for reference/visualization)
        y     : (N, H, 2) raw lat/lon future   (for reference/visualization)
        Xn    : (N, W, 2) standardized X       (fed to Bi-LSTM)
        yn    : (N, H, 2) standardized y
    train_iso_features.npz / validation_iso_features.npz / test_iso_features.npz
        X     : (N, 5) feature matrix for Isolation Forest
        y     : (N,)   all zeros (normal set has no labeled anomalies)
    anomaly_*_iso_features.npz
        X     : (N, 5)
        y     : (N,)   all ones (synthetic anomaly set is all positives)
    traj_scaler.json
        mean/std of lat/lon over training windows only
"""
import os
import json
import numpy as np
import pandas as pd

IN_DIR  = "data/processed/trajectory"
OUT_DIR = "data/processed/trajectory"

WINDOW  = 20       # past timesteps for Bi-LSTM
HORIZON = 5        # future timesteps to predict
MIN_SEG_LEN = WINDOW + HORIZON

SPLITS    = ["train", "validation", "test"]
ANOMALIES = ["anomaly_departing", "anomaly_landing", "anomaly_manoeuver"]

ISO_FEATURES = ["vel_ms", "vrate_ms", "turn_rate", "alt_rate", "dist_step"]


# ---------------------------------------------------------------- features
def _add_kinematics(df: pd.DataFrame) -> pd.DataFrame:
    """Per-point kinematics for Isolation Forest features."""
    df = df.sort_values(["track_id", "timestamp"]).reset_index(drop=True).copy()

    g = df.groupby("track_id", sort=False)

    df["dt_s"] = g["timestamp"].diff().dt.total_seconds()
    df["dt_s"] = df["dt_s"].replace(0, np.nan).fillna(1.0)

    df["d_lat"]  = g["lat"].diff()
    df["d_lon"]  = g["lon"].diff()
    df["d_alt"]  = g["alt_m"].diff()
    df["d_head"] = g["heading_deg"].diff().abs()

    # shortest angular turn (0..180)
    df["d_head"] = df["d_head"].apply(lambda x: min(x, 360.0 - x) if pd.notna(x) else 0.0)

    df["turn_rate"] = df["d_head"].fillna(0.0) / df["dt_s"]
    df["alt_rate"]  = df["d_alt"].fillna(0.0)  / df["dt_s"]
    df["dist_step"] = np.sqrt(df["d_lat"].fillna(0.0) ** 2 +
                              df["d_lon"].fillna(0.0) ** 2)

    for f in ISO_FEATURES:
        if f not in df.columns:
            df[f] = 0.0
        df[f] = df[f].fillna(0.0).astype(np.float32)

    return df


# ---------------------------------------------------------------- windowing
def _make_windows(df: pd.DataFrame, window: int, horizon: int):
    """Return (X, y, track_ids) with X:(N,W,2), y:(N,H,2)."""
    Xs, ys, tids = [], [], []
    for tid, g in df.groupby("track_id", sort=False):
        g = g.sort_values("timestamp")
        arr = g[["lat", "lon"]].to_numpy(dtype=np.float32)
        n = len(arr)
        if n < window + horizon:
            continue
        for i in range(n - window - horizon + 1):
            Xs.append(arr[i : i + window])
            ys.append(arr[i + window : i + window + horizon])
            tids.append(tid)
    if not Xs:
        return (np.empty((0, window, 2), np.float32),
                np.empty((0, horizon, 2), np.float32),
                [])
    return np.stack(Xs), np.stack(ys), tids


# ---------------------------------------------------------------- scaler
def _fit_scaler(X: np.ndarray) -> dict:
    flat = X.reshape(-1, 2)
    return {
        "mean": flat.mean(axis=0).tolist(),
        "std":  (flat.std(axis=0) + 1e-8).tolist(),
    }


def _apply_scaler(X: np.ndarray, s: dict) -> np.ndarray:
    m  = np.array(s["mean"], dtype=np.float32)
    sd = np.array(s["std"],  dtype=np.float32)
    return ((X - m) / sd).astype(np.float32)


# ---------------------------------------------------------------- pipeline
def process_split(name: str) -> dict:
    path = os.path.join(IN_DIR, f"clean_{name}.parquet")
    df = pd.read_parquet(path)
    df = _add_kinematics(df)

    X, y, tids = _make_windows(df, WINDOW, HORIZON)
    print(f"[{name}] rows={len(df):,}  tracks={df['track_id'].nunique()}  windows={len(X):,}")

    iso_X = df[ISO_FEATURES].to_numpy(dtype=np.float32)
    iso_y = np.zeros(len(df), dtype=np.int8)   # placeholder; real labels come from anomaly files

    return {"df": df, "X": X, "y": y, "tids": tids, "iso_X": iso_X, "iso_y": iso_y}


def process_anomaly(name: str) -> dict:
    path = os.path.join(IN_DIR, f"clean_{name}.parquet")
    df = pd.read_parquet(path)
    df = _add_kinematics(df)
    iso_X = df[ISO_FEATURES].to_numpy(dtype=np.float32)
    iso_y = np.ones(len(df), dtype=np.int8)
    print(f"[{name}] rows={len(df):,}  tracks={df['track_id'].nunique()}  iso_points={len(df):,}")
    return {"df": df, "iso_X": iso_X, "iso_y": iso_y}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    results = {s: process_split(s) for s in SPLITS}

    # fit scaler on TRAIN windows only
    if len(results["train"]["X"]) == 0:
        raise SystemExit("No training windows produced. Reduce WINDOW/HORIZON or check data.")
    scaler = _fit_scaler(results["train"]["X"])
    with open(os.path.join(OUT_DIR, "traj_scaler.json"), "w") as f:
        json.dump(scaler, f, indent=2)
    print(f"\n[scaler] mean={scaler['mean']}  std={scaler['std']}")

    # save windows + iso features for main splits
    for split, r in results.items():
        X, y = r["X"], r["y"]
        Xn = _apply_scaler(X, scaler)
        yn = _apply_scaler(y, scaler)
        np.savez_compressed(
            os.path.join(OUT_DIR, f"{split}_windows.npz"),
            X=X, y=y, Xn=Xn, yn=yn
        )
        np.savez_compressed(
            os.path.join(OUT_DIR, f"{split}_iso_features.npz"),
            X=r["iso_X"], y=r["iso_y"]
        )
        print(f"[{split}] saved windows + iso features  "
              f"(Xn shape={Xn.shape}, iso shape={r['iso_X'].shape})")

    # save anomaly iso features
    for anom in ANOMALIES:
        try:
            r = process_anomaly(anom)
        except FileNotFoundError:
            print(f"[skip] {anom} clean parquet not found")
            continue
        np.savez_compressed(
            os.path.join(OUT_DIR, f"{anom}_iso_features.npz"),
            X=r["iso_X"], y=r["iso_y"]
        )
        print(f"[{anom}] saved iso features  (shape={r['iso_X'].shape})")

    # sanity: standardized train mean/std
    Xn = np.load(os.path.join(OUT_DIR, "train_windows.npz"))["Xn"]
    print(f"\n[sanity] train Xn mean={Xn.mean(axis=(0,1))}  std={Xn.std(axis=(0,1))}")
    print("DONE. Preprocessed arrays are in", OUT_DIR)


if __name__ == "__main__":
    main()