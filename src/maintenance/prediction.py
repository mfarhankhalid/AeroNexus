"""M1 prediction module for Remaining Useful Life (RUL) on NASA C-MAPSS datasets.

Loads trained models, computes RUL predictions, calculates independent risk scores
and confidence levels, and returns standardized ModuleOutput objects.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Tuple

import joblib
import numpy as np
import torch
import pandas as pd

from src.common.config import MODELS_DIR, DATA_DIR, OUTPUTS_DIR
from src.common.schemas import ModuleOutput, STATUS_SUCCESS, STATUS_ERROR, STATUS_UNAVAILABLE
from src.common.logging import get_logger
from src.maintenance.training import M1SequentialModel

# Ensure M1SequentialModel can be unpickled if saved from __main__
sys.modules['__main__'].M1SequentialModel = M1SequentialModel

logger = get_logger(__name__)

SUBSETS = ['FD001', 'FD002', 'FD003', 'FD004']
METRICS_FILE = OUTPUTS_DIR / 'metrics' / 'm1_metrics.json'
MAINTENANCE_MODELS_DIR = MODELS_DIR / 'maintenance'
MAINTENANCE_DATA_DIR = DATA_DIR / 'processed' / 'maintenance'

MAX_RUL = 125.0


# ---------------------------------------------------------------- model loading
def _get_best_model_info(dataset_name: str) -> dict:
    """Read m1_metrics.json and return the entry for this dataset."""
    if not METRICS_FILE.exists():
        raise FileNotFoundError(f"Metrics file not found: {METRICS_FILE}")

    with open(METRICS_FILE, 'r') as f:
        metrics_data = json.load(f)

    if isinstance(metrics_data, list):
        info = next((d for d in metrics_data if d.get('dataset') == dataset_name), None)
    elif isinstance(metrics_data, dict):
        if dataset_name in metrics_data:
            info = metrics_data[dataset_name]
        elif 'best_model' in metrics_data:
            info = metrics_data
        else:
            info = None
    else:
        info = None

    if not info:
        raise ValueError(f"No metrics found for dataset {dataset_name}")
    return info


def load_best_model_and_metadata(dataset_name: str) -> Tuple[Any, Any, list]:
    """Load the best trained model, scaler, and active features for a dataset."""
    dataset_name = dataset_name.upper()
    info = _get_best_model_info(dataset_name)
    best_model_name = info.get('best_model')
    if not best_model_name:
        raise ValueError(f"No best model specified for {dataset_name}")

    if best_model_name == 'random_forest':
        model_path = MAINTENANCE_MODELS_DIR / f'rf_{dataset_name.lower()}.joblib'
        model = joblib.load(model_path)
    elif best_model_name == 'xgboost':
        model_path = MAINTENANCE_MODELS_DIR / f'xgb_{dataset_name.lower()}.joblib'
        model = joblib.load(model_path)
    elif best_model_name in ('lstm', 'gru'):
        model_path = MAINTENANCE_MODELS_DIR / f'best_{dataset_name.lower()}.pt'
        if not model_path.exists():
            model_path = MAINTENANCE_MODELS_DIR / f'{best_model_name}_{dataset_name.lower()}.pt'
        model = torch.load(model_path, weights_only=False)
    else:
        raise ValueError(f"Unknown model type: {best_model_name}")

    data_path = MAINTENANCE_DATA_DIR / dataset_name
    scaler = joblib.load(data_path / 'scaler.joblib')
    active_features = joblib.load(data_path / 'active_features.joblib')

    return model, scaler, active_features


# ---------------------------------------------------------------- feature loading
def load_engine_features(dataset_name: str, engine_id: str, cycle: int | None = None,
                         split: str = 'test') -> np.ndarray:
    """Load the feature row for a given engine+cycle from the processed data."""
    dataset_name = dataset_name.upper()
    data_path = MAINTENANCE_DATA_DIR / dataset_name

    candidates = [
        data_path / f'{split}.parquet',
        data_path / f'{split}.csv',
        data_path / 'test.parquet',
        data_path / 'test.csv',
    ]
    df = None
    for p in candidates:
        if p.exists():
            df = pd.read_parquet(p) if p.suffix == '.parquet' else pd.read_csv(p)
            break
    if df is None:
        raise FileNotFoundError(
            f"No {split} data found in {data_path}. Expected one of: "
            f"{[str(p.name) for p in candidates]}"
        )

    engine_col = None
    for c in ('engine_id', 'unit', 'unit_number', 'unit_id'):
        if c in df.columns:
            engine_col = c
            break
    if engine_col is None:
        raise ValueError(f"No engine id column found in {df.columns.tolist()}")

    engine_df = df[df[engine_col].astype(str) == str(engine_id)]
    if engine_df.empty:
        raise ValueError(f"Engine {engine_id} not found in {dataset_name} {split} data")

    cycle_col = None
    for c in ('cycle', 'time', 'time_in_cycles'):
        if c in engine_df.columns:
            cycle_col = c
            break
    if cycle_col:
        engine_df = engine_df.sort_values(cycle_col)

    if cycle is not None and cycle_col:
        match = engine_df[engine_df[cycle_col] == cycle]
        row = match.iloc[[0]] if not match.empty else engine_df.iloc[[-1]]
    else:
        row = engine_df.iloc[[-1]]

    drop = {engine_col, cycle_col, 'RUL', 'rul', 'remaining_useful_life', 'target'}
    feature_cols = [c for c in row.columns if c not in drop]
    return row[feature_cols].to_numpy(dtype=np.float32)


# ---------------------------------------------------------------- risk & confidence
def calculate_risk_and_confidence(model, X_scaled, predicted_rul, dataset_name):
    """
    Risk from RUL proximity to failure; confidence from validation RMSE.

    - risk_score = 1 - (RUL / MAX_RUL)
    - confidence = 1 - (test_rmse / MAX_RUL), clamped to [0.50, 0.99]
    """
    capped_rul = max(0.0, min(predicted_rul, MAX_RUL))
    risk_score = float(1.0 - (capped_rul / MAX_RUL))

    try:
        info = _get_best_model_info(dataset_name)
        best_name = info["best_model"]
        test_rmse = float(info["models"][best_name]["test_rmse"])
        confidence = max(0.50, min(0.99, 1.0 - (test_rmse / MAX_RUL)))
    except Exception:
        confidence = 0.85

    return risk_score, confidence


# ---------------------------------------------------------------- core prediction
def predict_rul(dataset_name: str, features: np.ndarray, metadata: dict) -> ModuleOutput:
    """Predict RUL for a given feature vector."""
    dataset_name = dataset_name.upper()
    try:
        model, scaler, active_features = load_best_model_and_metadata(dataset_name)

        if features.ndim == 1:
            features = features.reshape(1, -1)

        n_expected = scaler.mean_.shape[0] if hasattr(scaler, 'mean_') else features.shape[1]
        if features.shape[1] != n_expected:
            raise ValueError(
                f"Feature count mismatch for {dataset_name}: "
                f"got {features.shape[1]}, expected {n_expected}"
            )

        X_scaled = scaler.transform(features).astype(np.float32)

        if hasattr(model, 'predict'):
            predicted_rul = float(model.predict(X_scaled)[0])
        else:
            model.eval()
            with torch.no_grad():
                X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(0)
                predicted_rul = float(model(X_tensor).item())

        risk_score, confidence = calculate_risk_and_confidence(
            model, X_scaled, predicted_rul, dataset_name
        )

        engine_id = metadata.get('engine_id', 'unknown')
        cycle = metadata.get('cycle', '?')

        try:
            info = _get_best_model_info(dataset_name)
            rmse_used = info["models"][info["best_model"]]["test_rmse"]
            conf_basis = f"1 - test_RMSE({rmse_used:.1f}) / {MAX_RUL:.0f}"
        except Exception:
            conf_basis = "model uncertainty"

        explanation = [
            f"Predicted RUL: {predicted_rul:.1f} cycles",
            f"Risk score: {risk_score:.2f} (1 - RUL/{MAX_RUL:.0f})",
            f"Confidence: {confidence:.2f} ({conf_basis})",
            f"Dataset: {dataset_name}, Engine: {engine_id}, Cycle: {cycle}",
        ]

        return ModuleOutput(
            module='maintenance',
            prediction=round(predicted_rul, 2),
            risk_score=round(risk_score, 4),
            confidence=round(confidence, 4),
            status=STATUS_SUCCESS,
            model_version=f"{dataset_name}_{_get_best_model_info(dataset_name)['best_model']}",
            explanation=explanation,
        )

    except Exception as e:
        logger.error(f"Prediction failed for {dataset_name}: {e}")
        return ModuleOutput.error(
            module='maintenance',
            model_version='unknown',
            reason=f"Prediction failed: {e}",
        )


def predict_rul_for_engine(dataset_name: str, engine_id: str, cycle: int | None = None,
                           split: str = 'test') -> ModuleOutput:
    """Predict RUL for a specific engine/cycle using real data from disk."""
    try:
        features = load_engine_features(dataset_name, engine_id, cycle, split)
        metadata = {'engine_id': engine_id, 'cycle': cycle or 'last'}
        return predict_rul(dataset_name, features, metadata)
    except Exception as e:
        logger.error(f"Engine prediction failed for {dataset_name}/{engine_id}: {e}")
        return ModuleOutput.error(
            module='maintenance',
            model_version='unknown',
            reason=f"Engine prediction failed: {e}",
        )


def predict_rul_for_batch(dataset_name: str, engine_id: str, cycles: list) -> list:
    return [predict_rul_for_engine(dataset_name, engine_id, c) for c in cycles]


# ---------------------------------------------------------------- smoke test
if __name__ == '__main__':
    print("M1 Prediction Module Smoke Test\n")
    for subset in SUBSETS:
        try:
            info = _get_best_model_info(subset)
            print(f"--- {subset} (best model: {info['best_model']}) ---")
            model, scaler, active = load_best_model_and_metadata(subset)
            n_feats = scaler.mean_.shape[0] if hasattr(scaler, 'mean_') else len(active)
            test_features = np.zeros((1, n_feats), dtype=np.float32)
            metadata = {'engine_id': 'TEST_001', 'cycle': 100}
            r = predict_rul(subset, test_features, metadata)
            print(f"  RUL={r.prediction}  risk={r.risk_score}  "
                  f"conf={r.confidence}  status={r.status}")
            for line in r.explanation:
                print(f"    {line}")
        except Exception as e:
            print(f"  {subset}: ERROR — {e}")