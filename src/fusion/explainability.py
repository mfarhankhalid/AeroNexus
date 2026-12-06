"""Aggregated explanations across modules for the fused assessment.

Includes a defensive adapter `build_fusion_report` designed for the 
FastAPI dashboard. It will NEVER crash the server; if a module fails 
validation, it degrades gracefully to "unavailable".
"""
from __future__ import annotations

import logging
from typing import Dict, Optional, Any

from src.common.schemas import ModuleOutput

logger = logging.getLogger(__name__)


# ============================================================
# BASE UTILITIES
# ============================================================

def collect_explanations(module_results: Dict[str, Optional[ModuleOutput]]) -> Dict[str, list]:
    """Return each module's explanation list, keyed by module name."""
    out = {}
    for name, result in module_results.items():
        if result is None:
            out[name] = [f"{name}: no result"]
            continue
        if isinstance(result, dict):
            out[name] = result.get("explanation", [])
        else:
            out[name] = result.explanation or []
    return out


def fusion_summary(fused: dict) -> list[str]:
    """Build a report-ready summary of the fused result."""
    lines = []
    risk = fused.get("overall_risk")
    cat = fused.get("category", "NO_DATA")
    cov = fused.get("coverage", 0.0)
    conf = fused.get("overall_confidence")

    if risk is None:
        lines.append("AeroNexus fusion: no modules available — cannot assess.")
        return lines

    lines.append(f"Overall risk: {risk:.2f} ({cat})")
    lines.append(f"Coverage: {cov*100:.0f}% ({len(fused.get('per_module', {}))}/4 modules)")
    if conf is not None:
        lines.append(f"Overall confidence: {conf:.2f}")
    if fused.get("missing_modules"):
        lines.append(f"Missing: {', '.join(fused['missing_modules'])}")
    lines.extend(fused.get("explanation", []))
    return lines


# ============================================================
# DASHBOARD ADAPTER
# ============================================================

def build_fusion_report(module_results) -> dict:
    """
    Defensive adapter for dashboard/app.py.
    Accepts EITHER a list (m1, m2, m3, m4) OR a dict from the dashboard.
    """
    from src.fusion.risk_engine import fuse

    # 1. Map the list [m1, m2, m3, m4] to the dictionary keys our fusion engine expects
    if isinstance(module_results, list):
        if len(module_results) != 4:
            raise ValueError("build_fusion_report expected exactly 4 modules in the list")
        mapped_results = {
            "maintenance": module_results[0],
            "trajectory":  module_results[1],
            "recognition": module_results[2],
            "simulation":  module_results[3],
        }
    elif isinstance(module_results, dict):
        # If it's already a dict, ensure the keys map correctly
        mapped_results = {
            "maintenance": module_results.get("maintenance", module_results.get("m1")),
            "trajectory":  module_results.get("trajectory", module_results.get("m2")),
            "recognition": module_results.get("recognition", module_results.get("m3")),
            "simulation":  module_results.get("simulation", module_results.get("m4")),
        }
    else:
        raise TypeError(f"Expected list or dict, got {type(module_results)}")

    # 2. Safely convert raw dicts into ModuleOutput objects
    from src.common.schemas import ModuleOutput
    normalized = {}
    
    for name, raw in mapped_results.items():
        try:
            if raw is None:
                normalized[name] = None
                continue

            if isinstance(raw, ModuleOutput):
                normalized[name] = raw
                continue

            if isinstance(raw, dict):
                # Build a validated ModuleOutput, coercing every field to safe types
                normalized[name] = ModuleOutput(
                    module=str(raw.get("module", name)),
                    prediction=raw.get("prediction"),
                    risk_score=float(raw.get("risk_score", 0.0) or 0.0),
                    confidence=float(raw.get("confidence", 0.0) or 0.0),
                    status=str(raw.get("status", "success")),
                    model_version=str(raw.get("model_version", "1.0")),
                    explanation=list(raw.get("explanation", []) or []),
                )
                continue

            normalized[name] = None
        except Exception as e:
            logger.warning(f"build_fusion_report: dropping {name} — {e}")
            normalized[name] = None

    # 3. Run the actual fusion
    try:
        fused = fuse(normalized)
    except Exception as e:
        logger.error(f"fuse() failed: {e}")
        fused = {
            "overall_risk": None,
            "overall_confidence": None,
            "coverage": 0.0,
            "category": "NO_DATA",
            "missing_modules": list(mapped_results.keys()),
            "per_module": {},
            "explanation": [f"Fusion engine error: {e}"],
            "human_review_required": True,
        }

    # 4. Attach explanations safely
    try:
        fused["module_explanations"] = collect_explanations(normalized)
    except Exception:
        fused["module_explanations"] = {}

    return fused