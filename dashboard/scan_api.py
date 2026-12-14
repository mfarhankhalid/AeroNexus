"""
AeroNexus aircraft scanner API  (dashboard/scan_api.py)
"""

import base64
import importlib.util
import logging
import math
import os
import re
import tempfile
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile

logger = logging.getLogger("aeronexus.scan")
router = APIRouter(prefix="/api/scan", tags=["scanner"])

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_IMAGE_MB, MAX_VIDEO_MB = 15, 100
MAX_VIDEO_SAMPLES = 24
MAX_KEYFRAMES = 6
OUTPUT_WIDTH = 1280

BOX_COLOR_FRIENDLY = (238, 211, 34)  # sky cyan
BOX_COLOR_FOREIGN = (94, 63, 244)    # crimson red
BOX_COLOR_DANGER = (11, 158, 245)    # amber warning

CONFIDENCE = float(os.getenv("AERONEXUS_YOLO_CONF", "0.14"))
MIN_BOX_AREA_RATIO = 0.0005
MAX_BOX_AREA_RATIO = 0.92

FOREIGN_WORDS = tuple(
    w.strip().lower()
    for w in os.getenv("AERONEXUS_FOREIGN_CLASSES", "foreign,enemy,hostile,unknown,intruder,unidentified").split(",")
    if w.strip()
)
DANGER_WORDS = tuple(
    w.strip().lower()
    for w in os.getenv("AERONEXUS_DANGER_CLASSES", "danger,distress,emergency,mayday,damaged,smoke,fire,crash").split(",")
    if w.strip()
)

WEIGHT_DIRS = ("outputs", "models", "weights", "runs", "dashboard")
WEIGHT_HINT = re.compile(r"yolo|aircraft|detect|best", re.I)
EXCLUDE_HINT = re.compile(r"cls|classif|m3_recog", re.I)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

UPLOAD_DIR = Path(tempfile.gettempdir()) / "aeronexus_uploads"
UPLOAD_ID = re.compile(r"^[0-9a-f]{32}\.(jpg|jpeg|png|bmp|webp)$")

_model = None
_model_name = "YOLO"
_load_lock = threading.Lock()
_infer_lock = threading.Lock()
_track_history: deque = deque(maxlen=6)


def find_weights() -> Optional[str]:
    spec = os.getenv("AERONEXUS_YOLO_WEIGHTS")
    if spec:
        return spec
    found: List[Path] = [
        p for p in PROJECT_ROOT.glob("*.pt")
        if WEIGHT_HINT.search(p.name) and not EXCLUDE_HINT.search(p.name)
    ]
    for folder in WEIGHT_DIRS:
        base = PROJECT_ROOT / folder
        if base.is_dir():
            found += [
                p for p in base.rglob("*.pt")
                if WEIGHT_HINT.search(str(p.relative_to(PROJECT_ROOT))) and not EXCLUDE_HINT.search(p.name)
            ]
    if not found:
        return "yolov8n.pt"
    found.sort(key=lambda p: (p.parent == PROJECT_ROOT, p.name != "best.pt", -p.stat().st_mtime))
    return str(found[0])


def get_model():
    global _model, _model_name
    with _load_lock:
        if _model is not None:
            return _model
        if importlib.util.find_spec("ultralytics") is None:
            raise HTTPException(status_code=503, detail="The 'ultralytics' package is not installed. Run: pip install ultralytics")
        spec = find_weights()
        try:
            from ultralytics import YOLO

            candidate = YOLO(spec)
            if getattr(candidate, "task", "detect") != "detect":
                logger.warning("Loaded model %s has task=%s; falling back to yolov8n.pt", spec, candidate.task)
                candidate = YOLO("yolov8n.pt")
                spec = "yolov8n.pt"

            _model = candidate
            _model_name = Path(spec).name
            logger.info("Aircraft scanner loaded %s (task=%s, conf=%.2f)", spec, getattr(_model, "task", "detect"), CONFIDENCE)
        except Exception as exc:
            logger.exception("YOLO weights could not be loaded: %s", spec)
            raise HTTPException(status_code=503, detail=f"YOLO weights '{spec}' failed to load: {exc}")
        return _model


def aircraft_class_ids(model) -> Optional[List[int]]:
    names = getattr(model, "names", {}) or {}
    if len(names) >= 70 and str(names.get(4, "")).lower() == "airplane":
        return [4]
    return None


def analyze_visual_distress(frame, box: List[float]) -> Optional[str]:
    """
    Detect fire/explosion or heavy dark smoke plumes trailing the aircraft,
    while ignoring normal aircraft in clear or cloudy skies.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    pad_x, pad_y = bw * 0.25, bh * 0.25
    rx1, ry1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
    rx2, ry2 = min(w, int(x2 + pad_x)), min(h, int(y2 + pad_y))

    roi = frame[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    total_px = float(roi.shape[0] * roi.shape[1])

    # Luminous flame / explosion (handles compressed video colors: S >= 120, V >= 175)
    fire_mask1 = cv2.inRange(hsv, np.array([0, 120, 175]), np.array([24, 255, 255]))
    fire_mask2 = cv2.inRange(hsv, np.array([166, 120, 175]), np.array([180, 255, 255]))
    fire_ratio = float(cv2.countNonZero(cv2.bitwise_or(fire_mask1, fire_mask2))) / total_px

    # Thick dark/soot smoke plume (low saturation S <= 45, dark gray/black 12 <= V <= 75)
    smoke_mask = cv2.inRange(hsv, np.array([0, 0, 12]), np.array([180, 45, 75]))
    smoke_ratio = float(cv2.countNonZero(smoke_mask)) / total_px

    if fire_ratio >= 0.11:
        return f"Fire / explosion detected on aircraft ({fire_ratio * 100:.1f}% flame area)"
    if fire_ratio >= 0.035 and smoke_ratio >= 0.12:
        return "Engine fire and smoke plume detected"
    if smoke_ratio >= 0.28:
        return f"Heavy dark smoke plume trailing aircraft ({smoke_ratio * 100:.1f}% plume area)"
    return None


def analyze_crash_trajectory(cx: float, cy: float, frame_h: int) -> Optional[str]:
    """
    Require sustained downward plunge across 5 consecutive frames (> 30% of screen height)
    so normal hand/camera motion never triggers a false danger call.
    """
    now = time.monotonic()
    if _track_history and (now - _track_history[-1][2]) > 2.0:
        _track_history.clear()

    _track_history.append((cx, cy, now))
    if len(_track_history) < 5 or frame_h <= 0:
        return None

    pts = list(_track_history)[-5:]
    drops = [(pts[i + 1][1] - pts[i][1]) / frame_h for i in range(4)]
    total_drop = (pts[-1][1] - pts[0][1]) / frame_h

    if all(d > 0.05 for d in drops) and total_drop > 0.30:
        return "Severe nose-dive / rapid crash descent detected"
    return None


def classify_detection(frame, label: str, confidence: float, box: List[float], frame_w: int, frame_h: int) -> Dict[str, Any]:
    low = label.lower()
    is_foreign = any(w in low for w in FOREIGN_WORDS)
    in_danger = any(w in low for w in DANGER_WORDS)
    danger_reason = "Distress / damage class detected" if in_danger else None

    if not in_danger and not is_foreign:
        visual_reason = analyze_visual_distress(frame, box)
        if visual_reason:
            in_danger = True
            danger_reason = visual_reason
        else:
            cx = (box[0] + box[2]) / 2.0
            cy = (box[1] + box[3]) / 2.0
            traj_reason = analyze_crash_trajectory(cx, cy, frame_h)
            if traj_reason:
                in_danger = True
                danger_reason = traj_reason

    return {
        "is_foreign": is_foreign,
        "in_danger": in_danger,
        "danger_reason": danger_reason,
    }


def evaluate_frame_threat(detections: List[Dict[str, Any]], frame_w: int, frame_h: int) -> Dict[str, Any]:
    if not detections:
        return {
            "foreign_detected": False,
            "aircraft_in_danger": False,
            "reason": None,
        }

    foreign_list = [d for d in detections if d.get("is_foreign")]
    diag = math.hypot(frame_w, frame_h) or 1.0

    # Imminent mid-air collision check (< 8% of frame diagonal)
    for i in range(len(detections)):
        for j in range(i + 1, len(detections)):
            if detections[i]["confidence"] < 0.25 or detections[j]["confidence"] < 0.25:
                continue
            b1, b2 = detections[i]["box"], detections[j]["box"]
            c1 = ((b1[0] + b1[2]) / 2.0, (b1[1] + b1[3]) / 2.0)
            c2 = ((b2[0] + b2[2]) / 2.0, (b2[1] + b2[3]) / 2.0)
            dist_ratio = math.hypot(c1[0] - c2[0], c1[1] - c2[1]) / diag
            if dist_ratio < 0.08:
                for d in (detections[i], detections[j]):
                    if not d.get("is_foreign"):
                        d["in_danger"] = True
                        d["danger_reason"] = "Imminent mid-air collision proximity detected"

    danger_list = [d for d in detections if d.get("in_danger")]
    reasons = []
    if foreign_list:
        reasons.append(f"{len(foreign_list)} foreign aircraft detected")
    if danger_list:
        reasons.append(danger_list[0].get("danger_reason") or "Aircraft in danger")

    return {
        "foreign_detected": len(foreign_list) > 0,
        "aircraft_in_danger": len(danger_list) > 0,
        "reason": " | ".join(reasons) if reasons else None,
    }


def detect(model, frame) -> List[Dict[str, Any]]:
    if frame is None:
        return []

    h, w = frame.shape[:2]
    frame_area = float(h * w)

    with _infer_lock:
        result = model.predict(
            frame,
            conf=CONFIDENCE,
            iou=0.45,
            classes=aircraft_class_ids(model),
            verbose=False,
        )[0]

    if result.boxes is None or len(result.boxes) == 0:
        return []

    found = []
    for box in result.boxes:
        x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]
        box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_ratio = (box_area / frame_area) if frame_area > 0 else 0.0
        if area_ratio < MIN_BOX_AREA_RATIO or area_ratio > MAX_BOX_AREA_RATIO:
            continue

        conf = round(float(box.conf[0]), 4)
        label = str(model.names[int(box.cls[0])])
        flags = classify_detection(frame, label, conf, [x1, y1, x2, y2], w, h)
        found.append({
            "label": label,
            "confidence": conf,
            "box": [x1, y1, x2, y2],
            "is_foreign": flags["is_foreign"],
            "in_danger": flags["in_danger"],
            "danger_reason": flags["danger_reason"],
        })

    found.sort(key=lambda d: -d["confidence"])
    evaluate_frame_threat(found, w, h)
    return found


def annotate(frame, detections) -> str:
    h, w = frame.shape[:2]
    scale = min(1.0, OUTPUT_WIDTH / w)
    img = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame.copy()
    for d in detections:
        x1, y1, x2, y2 = [int(v * scale) for v in d["box"]]
        if d.get("is_foreign"):
            color = BOX_COLOR_FOREIGN
            tag = "FOREIGN: "
        elif d.get("in_danger"):
            color = BOX_COLOR_DANGER
            tag = "DANGER: "
        else:
            color = BOX_COLOR_FRIENDLY
            tag = ""

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        text = "%s%s %.0f%%" % (tag, d["label"], d["confidence"] * 100)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = max(y1 - th - 8, 0)
        cv2.rectangle(img, (x1, top), (x1 + tw + 8, top + th + 8), color, -1)
        cv2.putText(img, text, (x1 + 4, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 4), 1, cv2.LINE_AA)
    ok, buffer = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(status_code=500, detail="The annotated image could not be encoded.")
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii")


def file_kind(upload: UploadFile) -> str:
    content_type = (upload.content_type or "").lower()
    suffix = Path(upload.filename or "").suffix.lower()
    if content_type.startswith("image/") or suffix in IMAGE_SUFFIXES:
        return "image"
    if content_type.startswith("video/") or suffix in VIDEO_SUFFIXES:
        return "video"
    raise HTTPException(status_code=415, detail="Upload an image (JPG, PNG, WebP) or a video (MP4, MOV, AVI, MKV, WebM).")


def too_big(kind: str, limit_mb: int):
    return HTTPException(status_code=413, detail="That %s is larger than %d MB." % (kind, limit_mb))


def read_image(upload: UploadFile):
    data = upload.file.read(MAX_IMAGE_MB * 1048576 + 1)
    if len(data) > MAX_IMAGE_MB * 1048576:
        raise too_big("image", MAX_IMAGE_MB)
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=422, detail="The image could not be decoded.")
    return data, frame


def store_image(data: bytes, filename: Optional[str]) -> str:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    for old in UPLOAD_DIR.glob("*"):
        try:
            if old.stat().st_mtime < time.time() - 3600:
                old.unlink()
        except OSError:
            pass
    suffix = Path(filename or "").suffix.lower()
    image_id = uuid.uuid4().hex + (suffix if suffix in IMAGE_SUFFIXES else ".jpg")
    (UPLOAD_DIR / image_id).write_bytes(data)
    return image_id


def uploaded_image_path(image_id: str) -> str:
    if not UPLOAD_ID.match(image_id or ""):
        raise HTTPException(status_code=422, detail="recog_image is not a valid upload id.")
    path = UPLOAD_DIR / image_id
    if not path.is_file():
        raise HTTPException(status_code=422, detail="The uploaded image has expired. Choose the image again.")
    return str(path)


def scan_image(model, upload: UploadFile) -> Dict[str, Any]:
    data, frame = read_image(upload)
    found = detect(model, frame)
    height, width = frame.shape[:2]
    threat = evaluate_frame_threat(found, width, height)
    return {
        "kind": "image",
        "image_id": store_image(data, upload.filename),
        "width": width,
        "height": height,
        "count": len(found),
        "max_confidence": max((d["confidence"] for d in found), default=None),
        "detections": found,
        "threat_alert": threat,
        "annotated": annotate(frame, found),
    }


def save_video(upload: UploadFile) -> str:
    limit = MAX_VIDEO_MB * 1048576
    size = 0
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(upload.filename or "").suffix.lower() or ".mp4")
    try:
        with tmp:
            while True:
                chunk = upload.file.read(1 << 20)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    raise too_big("video", MAX_VIDEO_MB)
                tmp.write(chunk)
    except Exception:
        os.unlink(tmp.name)
        raise
    return tmp.name


def scan_video(model, upload: UploadFile) -> Dict[str, Any]:
    path = save_video(upload)
    cap = None
    timeline: List[Dict[str, Any]] = []
    candidates: List[tuple] = []
    any_foreign = False
    any_danger = False
    threat_reasons: List[str] = []

    try:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise HTTPException(status_code=422, detail="The video could not be opened.")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        if total <= 0:
            raise HTTPException(status_code=422, detail="The video has no readable frames.")
        for index in sorted(set(np.linspace(0, total - 1, min(MAX_VIDEO_SAMPLES, total)).astype(int).tolist())):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            found = detect(model, frame)
            threat = evaluate_frame_threat(found, w, h)
            if threat["foreign_detected"]:
                any_foreign = True
            if threat["aircraft_in_danger"]:
                any_danger = True
            if threat["reason"] and threat["reason"] not in threat_reasons:
                threat_reasons.append(threat["reason"])

            top = max((d["confidence"] for d in found), default=None)
            seconds = round(index / fps, 2) if fps > 0 else None
            timeline.append({"frame": index, "time_s": seconds, "count": len(found), "max_confidence": top})
            if found:
                candidates.append((len(found), top, index, seconds, annotate(frame, found), found))
    finally:
        if cap is not None:
            cap.release()
        try:
            os.unlink(path)
        except OSError:
            pass
    if not timeline:
        raise HTTPException(status_code=422, detail="No frames could be read from the video.")
    best = sorted(candidates, key=lambda c: (-c[0], -c[1]))[:MAX_KEYFRAMES]
    best.sort(key=lambda c: c[2])
    return {
        "kind": "video",
        "duration_s": round(total / fps, 1) if fps > 0 else None,
        "frames_total": total,
        "frames_sampled": len(timeline),
        "frames_with_aircraft": len(candidates),
        "peak_count": max(t["count"] for t in timeline),
        "max_confidence": max((t["max_confidence"] for t in timeline if t["max_confidence"] is not None), default=None),
        "threat_alert": {
            "foreign_detected": any_foreign,
            "aircraft_in_danger": any_danger,
            "reason": " | ".join(threat_reasons) if threat_reasons else None,
        },
        "timeline": timeline,
        "keyframes": [
            {
                "frame": c[2],
                "time_s": c[3],
                "count": c[0],
                "image": c[4],
                "detections": c[5],
            }
            for c in best
        ],
    }


@router.get("/status")
def scan_status():
    if importlib.util.find_spec("ultralytics") is None:
        return {"available": False, "reason": "The 'ultralytics' package is not installed. Run: pip install ultralytics"}
    spec = find_weights()
    return {
        "available": True,
        "model": Path(spec).name if spec else "yolov8n.pt",
        "confidence_threshold": CONFIDENCE,
        "max_image_mb": MAX_IMAGE_MB,
        "max_video_mb": MAX_VIDEO_MB,
    }


@router.post("/image")
def upload_image(file: UploadFile = File(...)):
    if file_kind(file) != "image":
        raise HTTPException(status_code=415, detail="M3 needs an image file (JPG, PNG, WebP).")
    data, frame = read_image(file)
    return {"image_id": store_image(data, file.filename), "width": frame.shape[1], "height": frame.shape[0]}


@router.post("")
def scan(file: UploadFile = File(...)):
    kind = file_kind(file)
    model = get_model()
    started = time.perf_counter()
    result = scan_image(model, file) if kind == "image" else scan_video(model, file)
    result["model"] = _model_name
    result["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
    return result