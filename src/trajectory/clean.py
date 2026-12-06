# src/trajectory/clean.py
"""
Stage 1: Clean raw OpenSky CSVs, merge all splits, and re-split by aircraft
into a 70 / 10 / 20 train / validation / test partition.

Run from D:\\AeroNexus:
    python -m src.trajectory.clean

Why merge-then-resplit?
    OpenSky ships pre-split CSVs, but we want a specific 70/10/20 ratio.
    We merge all three raw files, then split at the ICAO24 (aircraft) level
    with a fixed seed so no aircraft leaks across train/val/test.
"""
import os
import numpy as np
import pandas as pd

IN_DIR  = "data/raw/opensky"
OUT_DIR = "data/processed/trajectory"
os.makedirs(OUT_DIR, exist_ok=True)

RAW_FILES    = ["train", "validation", "test"]
ANOMALIES    = ["anomaly_departing", "anomaly_landing", "anomaly_manoeuver"]

TRAIN_FRAC = 0.70
VAL_FRAC   = 0.10
TEST_FRAC  = 0.20
SPLIT_SEED = 42

LAT_RANGE   = (-90.0, 90.0)
LON_RANGE   = (-180.0, 180.0)
ALT_RANGE   = (-100.0, 20000.0)
VEL_MAX     = 400.0
MAX_GAP_SEC = 60

FT_TO_M   = 0.3048
KT_TO_MS  = 0.514444
FPM_TO_MS = 0.00508


# ---------------------------------------------------------------- helpers
def _parse_ts(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce")


def _standardize(df: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "altitude":          "alt_m",
        "groundspeed":       "vel_ms",
        "vertical_rate":     "vrate_ms",
        "latitude":          "lat",
        "longitude":         "lon",
        "heading_unwrapped": "heading_deg",
    }
    df = df.rename(columns=rename)

    for col in ["alt_m", "vel_ms", "vrate_ms", "heading_deg"]:
        if col not in df.columns:
            df[col] = np.nan

    df["alt_m"]    = pd.to_numeric(df["alt_m"],    errors="coerce") * FT_TO_M
    df["vel_ms"]   = pd.to_numeric(df["vel_ms"],   errors="coerce") * KT_TO_MS
    df["vrate_ms"] = pd.to_numeric(df["vrate_ms"], errors="coerce") * FPM_TO_MS
    df["lat"]      = pd.to_numeric(df["lat"],      errors="coerce")
    df["lon"]      = pd.to_numeric(df["lon"],      errors="coerce")

    keep = ["timestamp", "icao24", "callsign",
            "lat", "lon", "alt_m", "vel_ms", "vrate_ms", "heading_deg"]
    return df[[c for c in keep if c in df.columns]].copy()


def _drop_bad_rows(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    df = df.dropna(subset=["timestamp", "icao24", "lat", "lon"])
    df = df[df["lat"].between(*LAT_RANGE) & df["lon"].between(*LON_RANGE)]
    df = df[df["alt_m"].fillna(0).between(*ALT_RANGE)]
    df = df[df["vel_ms"].fillna(0) <= VEL_MAX]
    df = df.drop_duplicates(subset=["icao24", "timestamp"])
    print(f"  dropped {n0 - len(df):,} bad/dup rows  ({n0:,} -> {len(df):,})")
    return df


def _fill_heading_from_motion(df: pd.DataFrame) -> pd.DataFrame:
    if "heading_deg" not in df.columns:
        df["heading_deg"] = np.nan
    if df["heading_deg"].notna().all():
        return df

    def _derive(g):
        lat = g["lat"].to_numpy(dtype=float)
        lon = g["lon"].to_numpy(dtype=float)
        dlat = np.diff(lat, prepend=lat[:1])
        dlon = np.diff(lon, prepend=lon[:1])
        heading = (np.degrees(np.arctan2(dlon, dlat)) + 360.0) % 360.0
        return pd.Series(heading, index=g.index, name="heading_deg")

    parts = [_derive(g) for _, g in df.groupby("icao24", sort=False)]
    if not parts:
        return df
    derived = pd.concat(parts).reindex(df.index)
    df["heading_deg"] = df["heading_deg"].fillna(derived)
    return df


def _segment(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["icao24", "timestamp"]).reset_index(drop=True)
    df["dt_s"] = df.groupby("icao24")["timestamp"].diff().dt.total_seconds()
    new_seg = (df["dt_s"].isna()) | (df["dt_s"] > MAX_GAP_SEC) | (df["dt_s"] < 0)
    df["segment_id"] = new_seg.groupby(df["icao24"]).cumsum()
    df["track_id"] = df["icao24"].astype(str) + "_" + df["segment_id"].astype(str)
    return df


def _load_and_clean(name: str, is_anomaly: bool) -> pd.DataFrame:
    path = os.path.join(IN_DIR, f"{name}.csv")
    print(f"\n[{name}] loading {path}")
    raw = pd.read_csv(path)
    df = _standardize(raw)
    df["timestamp"] = _parse_ts(df["timestamp"])
    df = _drop_bad_rows(df)
    df = _fill_heading_from_motion(df)
    df = _segment(df)
    df["is_anomaly"] = 1 if is_anomaly else 0
    return df


# ---------------------------------------------------------------- 70/10/20
def _split_aircraft(df: pd.DataFrame):
    """Split aircraft IDs into train/val/test with a fixed seed."""
    aircraft = np.array(sorted(df["icao24"].dropna().unique()))
    rng = np.random.default_rng(SPLIT_SEED)
    rng.shuffle(aircraft)

    n = len(aircraft)
    n_train = int(round(n * TRAIN_FRAC))
    n_val   = int(round(n * VAL_FRAC))
    n_test  = n - n_train - n_val   # absorb rounding here

    train_ids = aircraft[:n_train]
    val_ids   = aircraft[n_train:n_train + n_val]
    test_ids  = aircraft[n_train + n_val:]

    print(f"\n[split] {n} aircraft total -> "
          f"train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    print(f"[split] target ratio 70/10/20  actual "
          f"{len(train_ids)/n:.2f}/{len(val_ids)/n:.2f}/{len(test_ids)/n:.2f}")

    train_df = df[df["icao24"].isin(train_ids)].copy()
    val_df   = df[df["icao24"].isin(val_ids)].copy()
    test_df  = df[df["icao24"].isin(test_ids)].copy()

    for label, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        rows = len(part)
        tids = part["track_id"].nunique() if "track_id" in part.columns else 0
        print(f"[split] {label}: {rows:,} rows, {tids} tracks")

    return train_df, val_df, test_df


# ---------------------------------------------------------------- main
def main():
    # 1) Load and clean ALL raw files, concat them into one dataframe
    frames = []
    for f in RAW_FILES:
        frames.append(_load_and_clean(f, is_anomaly=False))
    df_all = pd.concat(frames, ignore_index=True)
    print(f"\n[merged] {len(df_all):,} rows from {df_all['icao24'].nunique()} aircraft")

    # 2) Split by aircraft into 70/10/20
    train_df, val_df, test_df = _split_aircraft(df_all)

    # 3) Save split parquets
    for name, part in [("train", train_df),
                       ("validation", val_df),
                       ("test", test_df)]:
        out = os.path.join(OUT_DIR, f"clean_{name}.parquet")
        part.to_parquet(out, index=False)
        print(f"[save] {out}")

    # 4) Save anomaly parquets (unchanged — always all-positive, not split)
    for anom in ANOMALIES:
        if not os.path.exists(os.path.join(IN_DIR, f"{anom}.csv")):
            print(f"[skip] {anom}.csv not found")
            continue
        df = _load_and_clean(anom, is_anomaly=True)
        out = os.path.join(OUT_DIR, f"clean_{anom}.parquet")
        df.to_parquet(out, index=False)
        print(f"[save] {out}  ({len(df):,} rows)")

    # 5) Leakage verification
    tr = set(train_df["icao24"].unique())
    va = set(val_df["icao24"].unique())
    te = set(test_df["icao24"].unique())
    print("\n=== leakage check (must all be 0) ===")
    print(f"  train∩val : {len(tr & va)}")
    print(f"  train∩test: {len(tr & te)}")
    print(f"  val∩test  : {len(va & te)}")
    assert not (tr & va), "train/val leakage!"
    assert not (tr & te), "train/test leakage!"
    assert not (va & te), "val/test leakage!"

    print("\nDONE. 70/10/20 split complete.")


if __name__ == "__main__":
    main()