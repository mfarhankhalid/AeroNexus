"""Generate a synthetic air-resource readiness dataset for Module 4.

The dataset models the factors that drive the risk that a non-combat air
resource is not ready for a mission. Each row is one simulated resource
assessment. The target ``readiness_risk`` is a weighted combination of the
input factors plus a small amount of noise, so the relationship is easy to
learn but not trivial.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import DATA_DIR

# Number of synthetic assessment rows to generate.
NUM_ROWS = 1000

# Deterministic seed so the dataset is reproducible.
RANDOM_SEED = 42

# Output location for the generated CSV.
OUTPUT_PATH = DATA_DIR / "raw" / "simulation" / "readiness_synthetic.csv"

# Feature columns in the order they appear in the CSV.
FEATURE_COLUMNS = [
    "maintenance_backlog",
    "technician_availability",
    "spare_parts_stock",
    "weather_severity",
    "schedule_pressure",
    "fleet_utilization",
]

# Target column.
TARGET_COLUMN = "readiness_risk"

# Weights describing how much each factor pushes readiness risk up.
# Higher backlog, weather, schedule pressure and fleet utilization raise risk.
# More technicians and more spare parts lower risk.
WEIGHTS = {
    "maintenance_backlog": 0.30,
    "technician_availability": -0.20,
    "spare_parts_stock": -0.20,
    "weather_severity": 0.15,
    "schedule_pressure": 0.10,
    "fleet_utilization": 0.05,
}

# Scale factors used to normalize each raw feature into [0, 1].
FEATURE_RANGES = {
    "maintenance_backlog": 100.0,   # 0-100 percent of overdue maintenance
    "technician_availability": 1.0,  # fraction of available technicians
    "spare_parts_stock": 1.0,        # fraction of required parts in stock
    "weather_severity": 10.0,        # 0-10 weather severity scale
    "schedule_pressure": 1.0,        # fraction of schedule pressure
    "fleet_utilization": 1.0,        # fraction of fleet being used
}


def _sample_features(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Sample the raw input features for n rows using the given RNG."""
    data = {
        "maintenance_backlog": rng.uniform(0.0, 100.0, size=n),
        "technician_availability": rng.uniform(0.2, 1.0, size=n),
        "spare_parts_stock": rng.uniform(0.0, 1.0, size=n),
        "weather_severity": rng.uniform(0.0, 10.0, size=n),
        "schedule_pressure": rng.uniform(0.0, 1.0, size=n),
        "fleet_utilization": rng.uniform(0.0, 1.0, size=n),
    }
    return pd.DataFrame(data)


def _compute_readiness_risk(features: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Compute the target readiness risk from the sampled features.

    Each feature is normalized to [0, 1], multiplied by its weight, summed,
    clipped to [0, 1], and then mixed with a little noise so the model does
    not learn a perfectly deterministic function.
    """
    risk = np.zeros(len(features))
    for column in FEATURE_COLUMNS:
        normalized = features[column] / FEATURE_RANGES[column]
        risk += WEIGHTS[column] * normalized

    # Clip to the valid risk range before adding noise.
    risk = np.clip(risk, 0.0, 1.0)

    # Add small Gaussian noise and clip once more so the target stays in [0, 1].
    noise = rng.normal(0.0, 0.02, size=len(features))
    risk = np.clip(risk + noise, 0.0, 1.0)
    return risk


def generate_readiness_dataset(
    num_rows: int = NUM_ROWS,
    random_seed: int = RANDOM_SEED,
    output_path: Path | str = OUTPUT_PATH,
) -> pd.DataFrame:
    """Generate the synthetic readiness dataset and save it as a CSV.

    Returns the generated DataFrame. The CSV is written to
    ``data/raw/simulation/readiness_synthetic.csv``.
    """
    rng = np.random.default_rng(random_seed)

    features = _sample_features(rng, num_rows)
    target = _compute_readiness_risk(features, rng)

    df = features.copy()
    df[TARGET_COLUMN] = target

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    df = generate_readiness_dataset()
    print(f"Generated {len(df)} rows -> {OUTPUT_PATH}")
    print(df.head())
    print("\nTarget distribution:")
    print(df[TARGET_COLUMN].describe())