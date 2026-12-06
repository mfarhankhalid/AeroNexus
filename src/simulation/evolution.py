"""Module 4: SHAP evaluation + plots for M4 readiness model."""

import json
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from pathlib import Path

from src.common.config import MODELS_DIR, OUTPUTS_DIR, DATA_DIR
from src.simulation.generator import FEATURE_COLUMNS, TARGET_COLUMN

MODEL_PATH = MODELS_DIR / "simulation" / "xgb_readiness.joblib"
METRICS_PATH = OUTPUTS_DIR / "metrics" / "m4_metrics.json"
PLOT_DIR = Path("outputs/plots/simulation")
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("[eval] loading model + data")
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_DIR / "raw" / "simulation" / "readiness_synthetic.csv")
    X = df[FEATURE_COLUMNS]

    print(f"[eval] running SHAP on {len(X)} samples")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # --- Global summary plot ---
    plt.figure()
    shap.summary_plot(shap_values, X, show=False, plot_size=(10, 6))
    plt.tight_layout()
    summary_path = PLOT_DIR / "shap_summary.png"
    plt.savefig(summary_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[eval] saved {summary_path}")

    # --- Bar plot (global importance) ---
    plt.figure()
    shap.summary_plot(shap_values, X, plot_type="bar", show=False, plot_size=(8, 5))
    plt.tight_layout()
    bar_path = PLOT_DIR / "shap_importance_bar.png"
    plt.savefig(bar_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[eval] saved {bar_path}")

    # --- Waterfall for one sample (first row) ---
    plt.figure()
    shap.plots.waterfall(
        shap.Explanation(
            values=shap_values[0],
            base_values=explainer.expected_value,
            data=X.iloc[0].values,
            feature_names=FEATURE_COLUMNS,
        ),
        show=False,
    )
    plt.tight_layout()
    waterfall_path = PLOT_DIR / "shap_waterfall_sample0.png"
    plt.savefig(waterfall_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[eval] saved {waterfall_path}")

    # --- Summary of metrics ---
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text())
        print(f"\n[eval] === M4 METRICS ===")
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                print(f"  {k}: {v}")

    # --- Feature importance table ---
    print(f"\n[eval] feature importances:")
    imp = sorted(
        zip(FEATURE_COLUMNS, model.feature_importances_),
        key=lambda x: x[1], reverse=True,
    )
    for name, val in imp:
        print(f"  {name:>25s}: {val:.4f}")

    print("\nDONE.")


if __name__ == "__main__":
    main()