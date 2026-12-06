# src/trajectory/anomaly.py
"""
Stage 3a: Isolation Forest anomaly detection on per-point kinematic features.

Run from D:\\AeroNexus:
    python -m src.trajectory.anomaly

Inputs (data/processed/trajectory/):
    train_iso_features.npz, validation_iso_features.npz, test_iso_features.npz
    anomaly_departing_iso_features.npz, anomaly_landing_iso_features.npz,
    anomaly_manoeuver_iso_features.npz

Outputs:
    models/trajectory/iso_forest.joblib
    outputs/metrics/m2_iso_metrics.json
"""
import os
import json
import numpy as np
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix,
)

DATA_DIR  = "data/processed/trajectory"
MODEL_DIR = "models/trajectory"
MET_DIR   = "outputs/metrics"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(MET_DIR, exist_ok=True)

CONTAMINATION = 0.03      # ~3.4% of labeled data is anomalous
SEED          = 42


def load_features(name: str):
    p = os.path.join(DATA_DIR, f"{name}_iso_features.npz")
    d = np.load(p, allow_pickle=True)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int8) if d["y"].size else np.zeros(len(X), np.int8)
    return X, y


def main():
    print(f"[iso] contamination={CONTAMINATION}  seed={SEED}")

    X_tr, _        = load_features("train")
    X_va, _        = load_features("validation")
    X_te, _        = load_features("test")

    X_dep, _       = load_features("anomaly_departing")
    X_land, _      = load_features("anomaly_landing")
    X_man, _       = load_features("anomaly_manoeuver")

    print(f"[iso] train points={len(X_tr):,}  val={len(X_va):,}  test={len(X_te):,}")
    print(f"[iso] anomaly points: departing={len(X_dep)}, landing={len(X_land)}, manoeuver={len(X_man)}")

    # ---- fit scaler on TRAIN features only ----
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)

    # ---- fit Isolation Forest on TRAIN (all normal) ----
    iso = IsolationForest(
        n_estimators=300,
        contamination=CONTAMINATION,
        random_state=SEED,
        n_jobs=-1,
    )
    iso.fit(X_tr_s)

    joblib.dump(
        {"scaler": scaler, "iso": iso, "contamination": CONTAMINATION},
        os.path.join(MODEL_DIR, "iso_forest.joblib"),
    )
    print(f"[iso] saved -> {MODEL_DIR}/iso_forest.joblib")

    # ---- Evaluation on labeled anomalies (positives) + normal test (negatives) ----
    # Note: contamination in training controls the decision threshold.
    # We measure how well the model catches the labeled anomaly files
    # against false positives on the normal test set.

    X_pos = np.vstack([X_dep, X_land, X_man])
    y_pos = np.ones(len(X_pos), dtype=np.int8)

    # Sample equal number of negatives from test for balanced metric
    rng = np.random.default_rng(SEED)
    n_neg = min(len(X_te), len(X_pos) * 5)   # 5:1 imbalance is realistic
    neg_idx = rng.choice(len(X_te), size=n_neg, replace=False)
    X_neg = X_te[neg_idx]
    y_neg = np.zeros(len(X_neg), dtype=np.int8)

    X_eval = np.vstack([X_pos, X_neg]).astype(np.float32)
    y_eval = np.concatenate([y_pos, y_neg])

    pred   = iso.predict(scaler.transform(X_eval))       # -1 anomaly, 1 normal
    y_pred = (pred == -1).astype(np.int8)
    y_score = -iso.score_samples(scaler.transform(X_eval))   # higher = more anomalous

    metrics = {
        "contamination": CONTAMINATION,
        "seed": SEED,
        "n_train_points": int(len(X_tr)),
        "n_eval_points": int(len(X_eval)),
        "n_positives": int(y_eval.sum()),
        "n_negatives": int(len(y_eval) - y_eval.sum()),
        "precision": float(precision_score(y_eval, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_eval, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_eval, y_pred, zero_division=0)),
        "roc_auc":   float(roc_auc_score(y_eval, y_score)),
        "confusion_matrix": confusion_matrix(y_eval, y_pred).tolist(),
    }

    # Also report per-anomaly-type recall on each set individually
    for label, Xa in [("departing", X_dep),
                      ("landing",   X_land),
                      ("manoeuver", X_man)]:
        p = iso.predict(scaler.transform(Xa))
        metrics[f"recall_{label}"] = float((p == -1).mean())

    # False positive rate on the full normal test set
    p_te = iso.predict(scaler.transform(X_te))
    metrics["test_false_positive_rate"] = float((p_te == -1).mean())

    with open(os.path.join(MET_DIR, "m2_iso_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n[iso] metrics:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()