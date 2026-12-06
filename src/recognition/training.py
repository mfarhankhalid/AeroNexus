# src/recognition/training.py
"""
Stage 3 for Module 3 (Recognition): fine-tune YOLOv8n on MAR20.

Run from D:\\AeroNexus:
    python -m src.recognition.training

Inputs:
    data/processed/recognition/data.yaml
    data/processed/recognition/images/{train,val}/*
    data/processed/recognition/labels/{train,val}/*

Outputs:
    models/recognition/mar20_yolov8n/weights/best.pt     (training output)
    models/recognition/mar20_yolov8n/weights/last.pt
    models/recognition/best.pt                            (copy of best.pt)
    outputs/metrics/m3_training_summary.json
"""
import os
import json
import shutil
import time
from pathlib import Path

from ultralytics import YOLO

DATA_YAML   = "data/processed/recognition/data.yaml"
PROJECT_DIR = "models/recognition"
RUN_NAME    = "mar20_yolov8n"
PRETRAINED  = "yolov8n.pt"

# --- Training hyperparameters (tuned for CPU-only, 1,131 train images) ---
EPOCHS   = 30
IMGSZ    = 416       # 416 (not 640) => ~2.4x faster on CPU
BATCH    = 8
PATIENCE = 8         # early-stopping patience (val mAP)
SEED     = 42
WORKERS  = 2         # CPU Windows: 2 is safe, 4+ causes crashes


def main():
    out_weights = Path(PROJECT_DIR) / RUN_NAME / "weights" / "best.pt"
    out_dir     = Path(PROJECT_DIR) / RUN_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[train] starting YOLOv8n fine-tuning on MAR20")
    print(f"  data:     {DATA_YAML}")
    print(f"  epochs:   {EPOCHS}")
    print(f"  imgsz:    {IMGSZ}")
    print(f"  batch:    {BATCH}")
    print(f"  patience: {PATIENCE}")
    print(f"  output:   {out_dir}")

    t0 = time.time()

    model = YOLO(PRETRAINED)
    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device="cpu",
        workers=WORKERS,
        patience=PATIENCE,
        seed=SEED,
        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        verbose=True,
        # --- augmentation (important on only 1,131 images) ---
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        # --- regularisation ---
        cos_lr=True,
        warmup_epochs=3,
        # --- save ---
        save=True,
        save_period=-1,       # only save final & best
        plots=True,
    )

    elapsed = time.time() - t0

    # Copy best.pt to the standard location used by prediction.py
    final_path = Path(PROJECT_DIR) / "best.pt"
    if out_weights.exists():
        shutil.copy2(out_weights, final_path)
        print(f"[train] copied {out_weights} -> {final_path}")
    else:
        print(f"[train] WARNING: {out_weights} not found")

    # Read ultralytics run summary
    summary = {
        "elapsed_seconds": elapsed,
        "epochs": EPOCHS,
        "imgsz": IMGSZ,
        "batch": BATCH,
        "patience": PATIENCE,
        "seed": SEED,
        "data_yaml": DATA_YAML,
        "run_dir": str(out_dir),
        "best_weights": str(final_path),
    }
    # If ultralytics wrote its own results.csv, extract last-row metrics
    results_csv = out_dir / "results.csv"
    if results_csv.exists():
        try:
            import pandas as pd
            df = pd.read_csv(results_csv)
            last = df.iloc[-1]
            summary["final_epoch"] = int(last["epoch"])
            for key in ("metrics/mAP50(B)",
                        "metrics/mAP50-95(B)",
                        "train/box_loss",
                        "val/box_loss"):
                if key in df.columns:
                    summary[key] = float(last[key])
        except Exception as e:
            print(f"[train] could not parse results.csv: {e}")

    metrics_path = Path("outputs/metrics/m3_training_summary.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[train] saved summary -> {metrics_path}")
    print(f"[train] DONE in {elapsed/60:.1f} minutes")


if __name__ == "__main__":
    main()