"""Tests for Module 4 (Synthetic Readiness Simulation)."""

from src.common.schemas import ModuleOutput
from src.simulation.generator import FEATURE_COLUMNS, OUTPUT_PATH, TARGET_COLUMN, generate_readiness_dataset
from src.simulation.prediction import predict_readiness
from src.simulation.training import METRICS_PATH, MODEL_PATH, train_m4


def test_simulation_dataset_generation():
    df = generate_readiness_dataset()
    assert OUTPUT_PATH.exists()
    assert len(df) >= 100
    for col in FEATURE_COLUMNS:
        assert col in df.columns
    assert TARGET_COLUMN in df.columns


def test_simulation_training_and_prediction():
    metrics = train_m4()
    assert MODEL_PATH.exists()
    assert METRICS_PATH.exists()
    assert "val_rmse" in metrics

    result = predict_readiness({"maintenance_backlog": 0.85, "weather_severity": 0.8})
    validated = ModuleOutput(**result) if isinstance(result, dict) else result
    assert validated.module == "M4_simulation"
    assert 0.0 <= validated.risk_score <= 1.0
    assert 0.0 <= validated.confidence <= 1.0
    assert validated.risk_score != validated.confidence
