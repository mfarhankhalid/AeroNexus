# src/trajectory/prediction.py
"""
Stage 3d: Frozen prediction interface for Module 2 (Trajectory).
"""
import os
import sys
import json
import numpy as np
import torch
import joblib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.common.schemas import ModuleOutput
from src.trajectory.training import BiLSTMTraj

DATA_DIR  = "data/processed/trajectory"
MODEL_DIR = "models/trajectory"
MET_DIR   = "outputs/metrics"

WINDOW = 20
ISO_FEATURES = ["vel_ms", "vrate_ms", "turn_rate", "alt_rate", "dist_step"]

_SCALER = None
_LSTM   = None
_ISO    = None
_CONF   = None


def _load():
    global _SCALER, _LSTM, _ISO, _CONF
    if _SCALER is None:
        with open(os.path.join(DATA_DIR, "traj_scaler.json")) as f:
            _SCALER = json.load(f)
    if _LSTM is None:
        ckpt = torch.load(os.path.join(MODEL_DIR, "bilstm_traj.pt"),
                          map_location="cpu")
        _LSTM = BiLSTMTraj(in_dim=ckpt["in_dim"],
                           hidden=ckpt.get("hidden", 64),
                           layers=ckpt.get("layers", 2))
        _LSTM.load_state_dict(ckpt["state_dict"])
        _LSTM.eval()
    if _ISO is None:
        _ISO = joblib.load(os.path.join(MODEL_DIR, "iso_forest.joblib"))
    if _CONF is None:
        try:
            with open(os.path.join(MET_DIR, "m2_bilstm_metrics.json")) as f:
                m = json.load(f)
            rmse = float(m.get("bilstm", {}).get("rmse_deg", 0.05))
            _CONF = float(1.0 / (1.0 + rmse))
        except Exception:
            _CONF = 0.5


def _points_to_arrays(seq):
    lat = np.array([float(p.get("lat", p.get("latitude", 0.0))) for p in seq], np.float32)
    lon = np.array([float(p.get("lon", p.get("longitude", 0.0))) for p in seq], np.float32)
    alt = np.array([float(p.get("alt_m", p.get("altitude", 0.0))) for p in seq], np.float32)
    vel = np.array([float(p.get("vel_ms", p.get("groundspeed", 0.0))) for p in seq], np.float32)
    vrt = np.array([float(p.get("vrate_ms", p.get("vertical_rate", 0.0))) for p in seq], np.float32)
    hdg = np.array([float(p.get("heading_deg", p.get("heading_unwrapped", 0.0))) for p in seq], np.float32)
    return lat, lon, alt, vel, vrt, hdg


def _compute_iso_features(lat, lon, alt, vel, vrt, hdg):
    if len(lat) < 2:
        return np.zeros((len(lat), len(ISO_FEATURES)), np.float32)
    d_lat = np.diff(lat, prepend=lat[:1])
    d_lon = np.diff(lon, prepend=lon[:1])
    d_alt = np.diff(alt, prepend=alt[:1])
    d_hdg = np.abs(np.diff(hdg, prepend=hdg[:1]))
    d_hdg = np.minimum(d_hdg, 360.0 - d_hdg)
    dt = 1.0
    return np.stack([vel, vrt, d_hdg / dt, d_alt / dt,
                     np.sqrt(d_lat ** 2 + d_lon ** 2)], axis=1).astype(np.float32)


def _iso_risk(feature_matrix):
    """
    Return (risk_score in [0,1], flagged_bool) for the LAST point.

    Calibration rationale (from the trained model's behaviour on the test set):
        decision_function ≈ +0.20  -> typical normal point (median of test set)
        decision_function ≈  0.00  -> boundary; flagged as anomaly right below
        decision_function ≈ -0.20  -> clearly anomalous

    So we use a logistic centred at 0 with slope ~25, which maps:
        +0.20  ->  ~0.007   (very low risk)
        +0.05  ->  ~0.22
         0.00  ->   0.50    (at the boundary)
        -0.05  ->  ~0.78
        -0.15  ->  ~0.97    (very high risk)
    """
    last = feature_matrix[-1:, :]
    scaled = _ISO["scaler"].transform(last)
    pred = _ISO["iso"].predict(scaled)[0]                        # -1 anomaly, +1 normal
    decision = float(_ISO["iso"].decision_function(scaled)[0])
    risk = float(1.0 / (1.0 + np.exp(25.0 * decision)))          # note: +25, not -25
    return risk, bool(pred == -1)

def predict_trajectory(sequence):
    """sequence: list of dicts, oldest first. Returns ModuleOutput."""
    _load()

    if sequence is None or len(sequence) < WINDOW:
        return ModuleOutput.unavailable(
            module="trajectory",
            model_version="1.0",
            reason=f"need at least {WINDOW} timesteps, got {len(sequence or [])}",
        )

    seq = sequence[-WINDOW:]
    lat, lon, alt, vel, vrt, hdg = _points_to_arrays(seq)

    arr = np.stack([lat, lon], axis=1)
    m = np.array(_SCALER["mean"], np.float32)
    s = np.array(_SCALER["std"],  np.float32)
    arr_n = ((arr - m) / s).astype(np.float32)

    with torch.no_grad():
        pred_n = _LSTM(torch.from_numpy(arr_n[None])).numpy()[0]
    pred_ll = pred_n * s + m
    next_lat, next_lon = float(pred_ll[0]), float(pred_ll[1])

    iso_feats = _compute_iso_features(lat, lon, alt, vel, vrt, hdg)
    anomaly_risk, flagged = _iso_risk(iso_feats)

    expl = [f"BiLSTM next-position estimate: ({next_lat:.4f}, {next_lon:.4f})"]
    expl.append("Isolation Forest flagged current point as anomalous"
                if flagged else "Current point within normal trajectory pattern")

    return ModuleOutput(
        module="trajectory",
        prediction={
            "next_lat": next_lat,
            "next_lon": next_lon,
            "anomaly_flag": flagged,
            "iso_feature_last": {
                name: float(iso_feats[-1, i])
                for i, name in enumerate(ISO_FEATURES)
            },
        },
        risk_score=anomaly_risk,
        confidence=_CONF,
        status="success",
        model_version="1.0",
        explanation=expl,
    )


def predict_trajectory_from_csv(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path)
    rename = {
        "latitude": "lat", "longitude": "lon",
        "altitude": "alt_m", "groundspeed": "vel_ms",
        "vertical_rate": "vrate_ms", "heading_unwrapped": "heading_deg",
    }
    df = df.rename(columns=rename)
    needed = ["lat", "lon", "alt_m", "vel_ms", "vrate_ms", "heading_deg"]
    for c in needed:
        if c not in df.columns:
            df[c] = 0.0

    # Defensive unit conversion for raw OpenSky CSVs
    if df["vel_ms"].abs().max() > 300:
        df["vel_ms"]   = df["vel_ms"]   * 0.514444      # knots -> m/s
    if df["vrate_ms"].abs().max() > 30:
        df["vrate_ms"] = df["vrate_ms"] * 0.00508       # ft/min -> m/s
    if df["alt_m"].abs().max() > 20000:
        df["alt_m"]    = df["alt_m"]    * 0.3048        # feet -> meters

    df = df[needed].tail(WINDOW).reset_index(drop=True)
    return predict_trajectory(df.to_dict(orient="records"))


if __name__ == "__main__":
    print("[smoke] loading last 20 rows from test.csv")
    result = predict_trajectory_from_csv("data/raw/opensky/test.csv")
    print(json.dumps(result.to_dict(), indent=2, default=str))