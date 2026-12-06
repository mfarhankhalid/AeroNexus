"""
AeroNexus aircraft scanner API  (dashboard/scan_api.py)

Adds two routes to the dashboard backend:
    GET  /api/scan/status   is a YOLO detector available?
    POST /api/scan          upload an image or a video, get aircraft detections back

Needs:   pip install python-multipart ultralytics opencv-python
Weights: set AERONEXUS_YOLO_WEIGHTS to your trained .pt file (a path, or a name such as
         yolov8n.pt), or put a .pt whose path contains "yolo", "aircraft", "recog",
         "m3" or "detect" in the project root or under outputs/, models/, weights/ or runs/.
Optional: AERONEXUS_YOLO_CONF sets the confidence threshold (default 0.25).

Nothing here invents detections: with no model the API answers 503 with the reason.
"""

import base64
import importlib.util
import logging
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile

logger = logging.getLogger("aeronexus.scan")
router = APIRouter(prefix="/api/scan", tags=["scanner"])

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_IMAGE_MB, MAX_VIDEO_MB = 15, 100
MAX_VIDEO_SAMPLES = 24  # frames analysed per video, spread evenly
MAX_KEYFRAMES = 6  # annotated frames returned to the browser
OUTPUT_WIDTH = 1280
BOX_COLOR = (238, 211, 34)  # BGR, a sky cyan
CONFIDENCE = float(os.getenv("AERONEXUS_YOLO_CONF", "0.25"))
AIRCRAFT_WORDS = ("aircraft", "airplane", "plane", "jet", "helicopter", "airliner")
WEIGHT_DIRS = ("outputs", "models", "weights", "runs", "dashboard")
WEIGHT_HINT = re.compile(r"yolo|aircraft|recog|m3|detect", re.I)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

UPLOAD_DIR = Path(tempfile.gettempdir()) / "aeronexus_uploads"  # images kept for M3, deleted after an hour
UPLOAD_ID = re.compile(r"^[0-9a-f]{32}\.(jpg|jpeg|png|bmp|webp)$")

_model = None
_model_name = "YOLO"
_load_lock = threading.Lock()
_infer_lock = threading.Lock()  # one inference at a time, like PREDICT_LOCK in app.py


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def find_weights() -> Optional[str]:
    spec = os.getenv("AERONEXUS_YOLO_WEIGHTS")
    if spec:
        return spec
    found: List[Path] = [p for p in PROJECT_ROOT.glob("*.pt") if WEIGHT_HINT.search(p.name)]  # e.g. yolov8n.pt next to main.py
    for folder in WEIGHT_DIRS:
        base = PROJECT_ROOT / folder
        if base.is_dir():
            found += [p for p in base.rglob("*.pt") if WEIGHT_HINT.search(str(p.relative_to(PROJECT_ROOT)))]
    if not found:
        return None
    found.sort(key=lambda p: (p.parent == PROJECT_ROOT, p.name != "best.pt", -p.stat().st_mtime))  # your trained model beats a root-level generic one
    return str(found[0])


NO_DETECTOR_HELP = (
    "No YOLO weights found. Set AERONEXUS_YOLO_WEIGHTS to your trained aircraft model (.pt), "
    "or place it under outputs/models/."
)


def get_model():
    global _model, _model_name
    with _load_lock:
        if _model is not None:
            return _model
        if importlib.util.find_spec("ultralytics") is None:
            raise HTTPException(status_code=503, detail="The 'ultralytics' package is not installed. Run: pip install ultralytics")
        spec = find_weights()
        if not spec:
            raise HTTPException(status_code=503, detail=NO_DETECTOR_HELP)
        try:
            from ultralytics import YOLO

            _model = YOLO(spec)
            _model_name = Path(spec).name
            logger.info("Aircraft scanner loaded %s", spec)
        except Exception:
            logger.exception("YOLO weights could not be loaded: %s", spec)
            raise HTTPException(status_code=503, detail="The YOLO weights '%s' could not be loaded. Details are in the server log." % spec)
        return _model


def aircraft_class_ids(model) -> Optional[List[int]]:
    """Generic models (COCO) have an 'airplane' class: keep only that. Custom models keep every class."""
    ids = [int(i) for i, name in model.names.items() if any(w in str(name).lower() for w in AIRCRAFT_WORDS)]
    return ids or None


def detect(model, frame) -> List[Dict[str, Any]]:
    with _infer_lock:
        result = model.predict(frame, conf=CONFIDENCE, classes=aircraft_class_ids(model), verbose=False)[0]
    found = []
    for box in result.boxes:
        x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]
        found.append({"label": str(model.names[int(box.cls[0])]), "confidence": round(float(box.conf[0]), 4), "box": [x1, y1, x2, y2]})
    return sorted(found, key=lambda d: -d["confidence"])


def annotate(frame, detections) -> str:
    """Draw the boxes on a downsized copy and return it as a JPEG data URL."""
    h, w = frame.shape[:2]
    scale = min(1.0, OUTPUT_WIDTH / w)
    img = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame.copy()
    for d in detections:
        x1, y1, x2, y2 = [int(v * scale) for v in d["box"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), BOX_COLOR, 2)
        text = "%s %.0f%%" % (d["label"], d["confidence"] * 100)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = max(y1 - th - 8, 0)
        cv2.rectangle(img, (x1, top), (x1 + tw + 8, top + th + 8), BOX_COLOR, -1)
        cv2.putText(img, text, (x1 + 4, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 4), 1, cv2.LINE_AA)
    ok, buffer = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(status_code=500, detail="The annotated image could not be encoded.")
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii")


# ---------------------------------------------------------------------------
# Upload handling
# ---------------------------------------------------------------------------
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
    """Keep an uploaded image so POST /api/predict can hand its path to the M3 module."""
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
    return {
        "kind": "image",
        "image_id": store_image(data, upload.filename),
        "width": width,
        "height": height,
        "count": len(found),
        "max_confidence": max((d["confidence"] for d in found), default=None),
        "detections": found,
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
            found = detect(model, frame)
            top = max((d["confidence"] for d in found), default=None)
            seconds = round(index / fps, 2) if fps > 0 else None
            timeline.append({"frame": index, "time_s": seconds, "count": len(found), "max_confidence": top})
            if found:
                candidates.append((len(found), top, index, seconds, annotate(frame, found)))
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
        "timeline": timeline,
        "keyframes": [{"frame": c[2], "time_s": c[3], "count": c[0], "image": c[4]} for c in best],
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@router.get("/status")
def scan_status():
    if importlib.util.find_spec("ultralytics") is None:
        return {"available": False, "reason": "The 'ultralytics' package is not installed. Run: pip install ultralytics"}
    spec = find_weights()
    if not spec:
        return {"available": False, "reason": NO_DETECTOR_HELP}
    return {"available": True, "model": Path(spec).name, "max_image_mb": MAX_IMAGE_MB, "max_video_mb": MAX_VIDEO_MB}


@router.post("/image")
def upload_image(file: UploadFile = File(...)):
    """Store an image for the M3 module without running the YOLO scanner."""
    if file_kind(file) != "image":
        raise HTTPException(status_code=415, detail="M3 needs an image file (JPG, PNG, WebP).")
    data, frame = read_image(file)
    return {"image_id": store_image(data, file.filename), "width": frame.shape[1], "height": frame.shape[0]}


@router.post("")
def scan(file: UploadFile = File(...)):
    """A normal 'def' so FastAPI runs the slow detection in a worker thread."""
    kind = file_kind(file)
    model = get_model()  # fails fast with 503 before any heavy work
    started = time.perf_counter()
    result = scan_image(model, file) if kind == "image" else scan_video(model, file)
    result["model"] = _model_name
    result["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
    return result