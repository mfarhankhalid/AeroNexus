# src/recognition/prediction.py
"""
Stage 5 for Module 3 (Recognition): frozen prediction interface.

Fusion layer and dashboard call this. Do not import ultralytics elsewhere.

Public function:
    predict_image(image_path: str) -> ModuleOutput
"""
import os
import sys
import json
import time
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.common.schemas import ModuleOutput

MODEL_PATH  = "models/recognition/best.pt"
MET_DIR     = Path("outputs/metrics")
PLOT_DIR    = Path("outputs/plots/recognition")

# Class names in the exact alphabetical order used at training time
CLASSES = sorted([
    "A1","A2","A3","A4","A5","A6","A7","A8","A9","A10",
    "A11","A12","A13","A14","A15","A16","A17","A18","A19","A20",
])

_MODEL  = None
_CONF   = None
_METRICS = None


def _load():
    global _MODEL, _CONF, _METRICS
    if _MODEL is None:
        from ultralytics import YOLO
        _MODEL = YOLO(MODEL_PATH)

    if _METRICS is None:
        try:
            with open(MET_DIR / "m3_metrics.json") as f:
                _METRICS = json.load(f)
            _CONF = float(_METRICS.get("mAP50", 0.5))
        except Exception:
            _METRICS = {}
            _CONF = 0.5


def predict_image(image_path: str, conf_threshold: float = 0.25) -> ModuleOutput:
    """
    Run YOLOv8n on one image, return standard ModuleOutput.

    Args:
        image_path: path to any .jpg/.png
        conf_threshold: minimum detection confidence

    Returns:
        ModuleOutput with prediction = list of {class, confidence, bbox}
    """
    _load()

    if not os.path.exists(image_path):
        return ModuleOutput.unavailable(
            module="recognition",
            model_version="1.0",
            reason=f"image not found: {image_path}",
        )

    try:
        results = _MODEL.predict(
            source=image_path,
            imgsz=416,
            conf=conf_threshold,
            verbose=False,
        )
    except Exception as e:
        return ModuleOutput.error(
            module="recognition",
            model_version="1.0",
            reason=f"inference failed: {e}",
        )

    r = results[0]
    detections = []

    if r.boxes is not None and len(r.boxes) > 0:
        boxes_xyxy = r.boxes.xyxy.cpu().numpy()
        confs      = r.boxes.conf.cpu().numpy()
        clss       = r.boxes.cls.cpu().numpy().astype(int)
        for box, conf, cls_id in zip(boxes_xyxy, confs, clss):
            detections.append({
                "class":      CLASSES[cls_id] if cls_id < len(CLASSES) else f"class_{cls_id}",
                "class_id":   int(cls_id),
                "confidence": float(conf),
                "bbox_xyxy":  [float(x) for x in box],
            })

    # Save annotated image for visual verification
    try:
        annotated_dir = PLOT_DIR / "annotated"
        annotated_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        out_img = annotated_dir / f"{stem}_pred.jpg"
        r.save(filename=str(out_img))
    except Exception as e:
        print(f"[recognition] could not save annotated image: {e}")

    # Risk & confidence
    if detections:
        mean_conf = float(np.mean([d["confidence"] for d in detections]))
        n = len(detections)
        classes = [d["class"] for d in detections]
        top = max(detections, key=lambda d: d["confidence"])

        risk = float(1.0 - mean_conf)
        expl = [
            f"Detected {n} object(s)",
            f"Top detection: {top['class']} (conf {top['confidence']:.2f})",
            f"Unique classes: {sorted(set(classes))}",
            f"Mean confidence: {mean_conf:.2f}",
        ]
        status = "success"
    else:
        mean_conf = 0.0
        risk = 1.0     # no detection = max uncertainty
        expl = [f"No detections above confidence threshold {conf_threshold}"]
        status = "no_detection"

    return ModuleOutput(
        module="recognition",
        prediction=detections,
        risk_score=risk,
        confidence=_CONF,       # model-level (mAP50 as proxy)
        status=status,
        model_version="1.0",
        explanation=expl,
    )


# --- smoke test ---
if __name__ == "__main__":
    # Pick a random test image
    test_dir = Path("data/processed/recognition/images/test")
    sample = next(test_dir.glob("*.jpg"), None)
    if sample is None:
        print("[smoke] no test images found")
        sys.exit(1)

    print(f"[smoke] predicting on {sample}")
    result = predict_image(str(sample))
    print(json.dumps(result.to_dict(), indent=2, default=str))