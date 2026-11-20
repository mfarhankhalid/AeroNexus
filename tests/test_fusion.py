"""Tests for Central Fusion Engine (normalization, risk_engine, explainability)."""

from src.fusion.explainability import build_fusion_report
from src.fusion.normalization import get_m1_output, get_m2_output, get_m3_output, get_m4_output
from src.fusion.risk_engine import compute_fused_risk


def test_fusion_all_four_modules():
    outputs = [
        get_m1_output(subset="FD001", engine_index=0),
        get_m2_output("Normal Corridor"),
        get_m3_output("Clear Apron View"),
        get_m4_output(),
    ]
    report = build_fusion_report(outputs)
    assert 0.0 <= report["fused_risk_score"] <= 1.0
    assert 0.0 <= report["fused_confidence"] <= 1.0
    assert report["risk_level"] in {"Low", "Moderate", "Elevated", "High"}
    assert len(report["active_modules"]) == 4
    assert len(report["driver_breakdown"]) == 4


def test_fusion_handles_missing_module_gracefully():
    outputs = [
        get_m1_output(subset="FD001", engine_index=0),
        {"module": "M2_trajectory", "status": "unavailable", "risk_score": 0.0, "confidence": 0.0},
        get_m4_output(),
    ]
    summary = compute_fused_risk(outputs)
    assert "M2_trajectory" in summary["missing_modules"]
    assert abs(sum(summary["normalized_weights"].values()) - 1.0) < 1e-4
