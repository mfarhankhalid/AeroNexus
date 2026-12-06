"""AeroNexus — end-to-end CLI demo.

Run from D:\\AeroNexus:

    python main.py --demo all         # all 4 modules + fusion
    python main.py --demo maintenance --dataset FD001
    python main.py --demo trajectory --csv data/raw/opensky/test.csv
    python main.py --demo recognition --image path/to/aircraft.jpg
    python main.py --demo simulation
    python main.py --demo fusion      # same as 'all'
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make src importable when run as script
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np


def _print_header(title: str):
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def _print_result(result, label: str):
    print(f"\n[{label}]")
    print(f"  module:     {result.module}")
    print(f"  prediction: {result.prediction}")
    print(f"  risk_score: {result.risk_score}")
    print(f"  confidence: {result.confidence}")
    print(f"  status:     {result.status}")
    print(f"  model:      {result.model_version}")
    print(f"  explanation:")
    for line in result.explanation:
        print(f"    • {line}")


# ---------------------------------------------------------------- individual demos
def demo_maintenance(dataset: str = "FD001"):
    _print_header(f"Module 1 — Maintenance (RUL) [{dataset}]")
    from src.maintenance.prediction import (
        predict_rul, load_best_model_and_metadata, _get_best_model_info
    )
    info = _get_best_model_info(dataset)
    print(f"  Best model: {info['best_model']}")
    model, scaler, active = load_best_model_and_metadata(dataset)
    n_feats = scaler.mean_.shape[0] if hasattr(scaler, "mean_") else len(active)
    features = np.zeros((1, n_feats), dtype=np.float32)
    result = predict_rul(dataset, features, {"engine_id": "DEMO-ENGINE", "cycle": 100})
    _print_result(result, f"M1 · {dataset}")
    return result


def demo_trajectory(csv_path: str = "data/raw/opensky/test.csv"):
    _print_header("Module 2 — Trajectory")
    from src.trajectory.prediction import predict_trajectory_from_csv
    print(f"  Input CSV: {csv_path}")
    result = predict_trajectory_from_csv(csv_path)
    _print_result(result, "M2 · trajectory")
    return result


def demo_recognition(image_path: str | None = None):
    _print_header("Module 3 — Recognition")
    from src.recognition.prediction import predict_image
    if image_path is None:
        sample_dir = Path("data/processed/recognition/images/test")
        image_path = str(next(sample_dir.glob("*.jpg")))
    print(f"  Input image: {image_path}")
    result = predict_image(image_path)
    _print_result(result, "M3 · recognition")
    return result


def demo_simulation():
    _print_header("Module 4 — Scenario Simulation")
    from src.simulation.prediction import predict_readiness
    result = predict_readiness({
        "maintenance_backlog": 50.0,
        "technician_availability": 0.5,
        "spare_parts_stock": 0.5,
        "weather_severity": 5.0,
        "schedule_pressure": 0.5,
        "fleet_utilization": 0.5,
    })
    _print_result(result, "M4 · simulation")
    return result


# ---------------------------------------------------------------- fusion demo
def demo_fusion(dataset: str = "FD001",
                trajectory_csv: str = "data/raw/opensky/test.csv",
                image_path: str | None = None):
    _print_header("AeroNexus Fusion — All 4 modules + weighted aggregation")

    from src.fusion.risk_engine import fuse
    from src.fusion.explainability import fusion_summary

    # Run all 4 modules
    print("\n▶ Running M1 Maintenance...")
    m1 = demo_maintenance(dataset)

    print("\n▶ Running M2 Trajectory...")
    m2 = demo_trajectory(trajectory_csv)

    print("\n▶ Running M3 Recognition...")
    m3 = demo_recognition(image_path)

    print("\n▶ Running M4 Simulation...")
    m4 = demo_simulation()

    # Fuse
    _print_header("FUSED RESULT")
    fused = fuse({
        "maintenance": m1,
        "trajectory":  m2,
        "recognition": m3,
        "simulation":  m4,
    })

    print(json.dumps(fused, indent=2))

    print("\n▶ Summary:")
    for line in fusion_summary(fused):
        print(f"   {line}")

    print()
    print("⚠️  ADVISORY ONLY — HUMAN REVIEW REQUIRED")
    return fused


# ---------------------------------------------------------------- CLI
def main():
    parser = argparse.ArgumentParser(description="AeroNexus CLI demo")
    parser.add_argument("--demo", required=True,
                        choices=["all", "maintenance", "trajectory",
                                 "recognition", "simulation", "fusion"],
                        help="Which demo to run")
    parser.add_argument("--dataset", default="FD001",
                        help="C-MAPSS subset for maintenance demo (FD001-FD004)")
    parser.add_argument("--csv", default="data/raw/opensky/test.csv",
                        help="OpenSky CSV for trajectory demo")
    parser.add_argument("--image", default=None,
                        help="Image path for recognition demo (default: random test image)")
    args = parser.parse_args()

    if args.demo == "maintenance":
        demo_maintenance(args.dataset)
    elif args.demo == "trajectory":
        demo_trajectory(args.csv)
    elif args.demo == "recognition":
        demo_recognition(args.image)
    elif args.demo == "simulation":
        demo_simulation()
    elif args.demo in ("all", "fusion"):
        demo_fusion(args.dataset, args.csv, args.image)


if __name__ == "__main__":
    main()