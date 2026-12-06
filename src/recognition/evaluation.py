# src/recognition/evaluation.py
"""
Stage 4 for Module 3 (Recognition): full evaluation on the held-out test set.

Run from D:\\AeroNexus:
    python -m src.recognition.evaluation

Inputs:
    models/recognition/best.pt
    data/processed/recognition/data.yaml
    data/processed/recognition/images/test/*.jpg + labels/test/*.txt

Outputs:
    outputs/metrics/m3_metrics.json
    outputs/plots/recognition/eval_*.png   (curves, confusion matrix)
"""
import os
import json
import time
from pathlib import Path
from ultralytics import YOLO

MODEL_PATH  = "models/recognition/best.pt"
DATA_YAML   = "data/processed/recognition/data.yaml"
MET_DIR     = Path("outputs/metrics")
PLOT_DIR    = Path("outputs/plots/recognition")
MET_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print(f"[eval] loading model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    print(f"[eval] running validation on TEST split (held out — never trained on)")
    t0 = time.time()
    results = model.val(
        data=DATA_YAML,
        split="test",
        imgsz=416,
        batch=8,
        project=str(PLOT_DIR.parent.parent / "runs" / "eval"),
        name="m3_test_eval",
        exist_ok=True,
        plots=True,
        save_json=False,
    )
    elapsed = time.time() - t0

    # Aggregate metrics
    m = results.box
    metrics = {
        "model_path":        MODEL_PATH,
        "data_yaml":         DATA_YAML,
        "split":             "test",
        "n_images":          int(m.count) if hasattr(m, "count") else None,
        "mAP50":             float(m.map50),
        "mAP50_95":          float(m.map),
        "mean_precision":    float(m.mp),
        "mean_recall":       float(m.mr),
        "elapsed_seconds":   elapsed,
        "per_class": {},
    }

    # Per-class breakdown
    names = results.names  # {id: name}
    for i, cid in enumerate(sorted(names.keys())):
        try:
            metrics["per_class"][names[cid]] = {
                "class_id":   int(cid),
                "precision":  float(m.p[i]),
                "recall":     float(m.r[i]),
                "mAP50":      float(m.ap50[i]),
                "mAP50_95":   float(m.ap[i]),
                "n_instances": int((results.box.targets["cls"] == cid).sum())
                                if hasattr(results.box, "targets")
                                and "cls" in results.box.targets else None,
            }
        except (IndexError, AttributeError):
            continue

    # Estimate inference latency on a few random test images
    test_images = list((Path("data/processed/recognition/images/test")).glob("*.jpg"))[:20]
    if test_images:
        latencies = []
        for img in test_images:
            t1 = time.time()
            model.predict(source=str(img), imgsz=416, verbose=False)
            latencies.append((time.time() - t1) * 1000)
        metrics["latency_ms_mean"] = float(sum(latencies) / len(latencies))
        metrics["latency_ms_min"]  = float(min(latencies))
        metrics["latency_ms_max"]  = float(max(latencies))

    # Write metrics
    out_path = MET_DIR / "m3_metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[eval] saved -> {out_path}")

    print(f"\n[eval] ===== TEST SET RESULTS =====")
    print(f"  mAP@0.5      = {metrics['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95 = {metrics['mAP50_95']:.4f}")
    print(f"  Precision    = {metrics['mean_precision']:.4f}")
    print(f"  Recall       = {metrics['mean_recall']:.4f}")
    if "latency_ms_mean" in metrics:
        print(f"  Latency      = {metrics['latency_ms_mean']:.1f} ms/img (CPU)")

    print(f"\n[eval] per-class mAP@0.5:")
    for cls, vals in sorted(metrics["per_class"].items()):
        print(f"  {cls:>4s}: {vals['mAP50']:.4f}  (n={vals['n_instances']})")


if __name__ == "__main__":
    main()