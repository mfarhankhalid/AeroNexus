"""
AeroNexus dashboard backend  (dashboard/app.py)

AeroNexus is an ACADEMIC, NON-OPERATIONAL decision-support prototype.
It is not an aircraft monitoring, air traffic control or flight safety system.

How one prediction travels through the system
---------------------------------------------
1. The browser (script.js) sends  POST /api/predict  with the control settings.
2. This file checks the request. Bad values are rejected with a clear message.
3. For every module that is switched on, it calls the EXISTING ML function:
       get_m1_output / get_m2_output / get_m3_output / get_m4_output
   A module that is switched off, or that crashes, is replaced by a standard
   "unavailable" dictionary, so the fusion step always receives four modules.
4. The four dictionaries go to the EXISTING build_fusion_report(...).
   This file never calculates a fused risk score or invents a weight.
5. The module results and the fusion report are returned as JSON.
   The browser draws them with Chart.js.

Run from the project root:
    python -m uvicorn dashboard.app:app --reload
Then open http://127.0.0.1:8000
"""

import json
import logging
import math
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------------------------
# Paths are built from this file's location, so the dashboard works no matter
# which folder the terminal is in.
DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent
METRICS_FILE = PROJECT_ROOT / "outputs" / "metrics" / "m1_metrics.json"

# Make the project's "src" package importable even if the server is started
# from another folder.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# 2. EXISTING ML CODE (imported exactly as specified and never modified)
# ---------------------------------------------------------------------------
from src.fusion.normalization import get_m1_output, get_m2_output, get_m3_output, get_m4_output  # noqa: E402
from src.fusion.explainability import build_fusion_report  # noqa: E402
from src.simulation.generator import FEATURE_COLUMNS, FEATURE_RANGES  # noqa: E402
from src.maintenance.preprocessing import load_cmapss_raw  # noqa: E402

# Optional helper. It is only used to tell the browser where the risk-tier
# boundaries are, so module badges use the same tiers as the fusion step.
try:
    from src.fusion.normalization import classify_risk_level  # noqa: E402
except ImportError:
    classify_risk_level = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("aeronexus")

# ---------------------------------------------------------------------------
# 3. ALLOWED VALUES AND SHARED STATE
# ---------------------------------------------------------------------------
ALLOWED_SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
ENGINE_ID_MIN = 1  # the dashboard shows engine IDs 1..100 ...
ENGINE_ID_MAX = 100  # ... and the model expects an index 0..99
ALLOWED_TRAJECTORY_SCENARIOS = ["Normal Corridor", "Minor Route Deviation", "Severe Altitude Anomaly"]
ALLOWED_RECOGNITION_VIEWS = ["Clear Apron View", "Partial Occlusion", "Unscheduled Ramp Occupancy"]

MODULE_KEYS = ("m1", "m2", "m3", "m4")
DEFAULT_MODULE_NAMES = {"m1": "M1", "m2": "M2", "m3": "M3", "m4": "M4"}
REQUIRED_MODULE_KEYS = ("module", "prediction", "risk_score", "confidence", "status", "model_version", "explanation")

# The ML libraries are not always thread-safe, so only one prediction runs at a time.
PREDICT_LOCK = threading.Lock()

# The real "module" names reported by the ML functions (for example "M1_maintenance").
# They are remembered after the first successful call so that a switched-off module
# can be described with the same name the fusion code already knows.
learned_module_names: Dict[str, str] = {}


# ---------------------------------------------------------------------------
# 4. SMALL HELPER FUNCTIONS
# ---------------------------------------------------------------------------
def to_finite_float(value: Any) -> Optional[float]:
    """Return value as a float, or None if it is not a finite number."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def make_json_safe(value: Any) -> Any:
    """
    Convert ML output into plain JSON data.
    NumPy numbers become normal numbers, and NaN or infinity become null,
    because browsers cannot read NaN from JSON.
    """
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [make_json_safe(item) for item in value]
    if hasattr(value, "tolist"):  # NumPy arrays and NumPy scalars
        return make_json_safe(value.tolist())
    if hasattr(value, "item"):
        return make_json_safe(value.item())
    return str(value)


# ---------------------------------------------------------------------------
# 5. FEATURE RANGES (for the M4 sliders)
# ---------------------------------------------------------------------------
def normalize_one_range(raw_range: Any) -> Dict[str, float]:
    """
    FEATURE_RANGES can hold two kinds of values:
      * (low, high) or [low, high]  -> use the smaller as min and the larger as max
      * a single number (upper bound) -> use (0.0, upper)
    Raises ValueError when the range is not usable.
    """
    if isinstance(raw_range, (list, tuple)):
        if len(raw_range) != 2:
            raise ValueError("a range needs exactly two values")
        first, second = to_finite_float(raw_range[0]), to_finite_float(raw_range[1])
        if first is None or second is None:
            raise ValueError("range values must be finite numbers")
        low, high = min(first, second), max(first, second)
    else:
        upper = to_finite_float(raw_range)
        if upper is None:
            raise ValueError("the upper bound must be a finite number")
        low, high = 0.0, upper
    if high <= low:
        raise ValueError("the maximum must be larger than the minimum")
    return {"min": low, "max": high}


def build_feature_range_limits() -> Dict[str, Dict[str, float]]:
    """Normalize and validate the range of every M4 feature once, at start-up."""
    limits: Dict[str, Dict[str, float]] = {}
    for feature_name in FEATURE_COLUMNS:
        try:
            limits[feature_name] = normalize_one_range(FEATURE_RANGES[feature_name])
        except (KeyError, ValueError) as error:
            logger.error("Feature '%s' has no usable range and was left out of the M4 controls: %s", feature_name, error)
    return limits


FEATURE_RANGE_LIMITS = build_feature_range_limits()


# ---------------------------------------------------------------------------
# 6. M1 BENCHMARK METRICS AND RISK BANDS (for /api/config)
# ---------------------------------------------------------------------------
def load_m1_metrics() -> Dict[str, Dict[str, Dict[str, float]]]:
    """
    Read outputs/metrics/m1_metrics.json:
        { "FD001": { "RandomForest": {"test_rmse": 0.0}, ... }, ... }
    Only real numbers are kept. If the file is missing or broken the dashboard
    still starts, and the M1 chart shows an "unavailable" message.
    """
    if not METRICS_FILE.is_file():
        logger.warning("M1 metrics file not found: %s (the benchmark chart will show as unavailable)", METRICS_FILE)
        return {}
    try:
        raw_metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        logger.warning("M1 metrics file could not be read (%s): %s", METRICS_FILE, error)
        return {}
    if not isinstance(raw_metrics, dict):
        logger.warning("M1 metrics file has an unexpected structure (expected a JSON object): %s", METRICS_FILE)
        return {}

    clean_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    for subset in ALLOWED_SUBSETS:
        models = raw_metrics.get(subset)
        if not isinstance(models, dict):
            continue
        clean_models: Dict[str, Dict[str, float]] = {}
        for model_name, values in models.items():
            rmse = to_finite_float(values.get("test_rmse")) if isinstance(values, dict) else None
            if rmse is not None:
                clean_models[str(model_name)] = {"test_rmse": rmse}
        if clean_models:
            clean_metrics[subset] = clean_models
    return clean_metrics


def build_risk_bands() -> List[Dict[str, Any]]:
    """
    Ask the existing classify_risk_level() where each tier starts and ends, for example
    [{"label": "Low", "min": 0.0, "max": 0.25}, ...]. Nothing is hard-coded here.
    Returns an empty list if the function is not available.
    """
    if classify_risk_level is None:
        logger.warning("classify_risk_level not found: module badges will not show risk tiers.")
        return []
    try:
        bands: List[Dict[str, Any]] = []
        band_start = 0.0
        current_label = str(classify_risk_level(0.0))
        for step in range(1, 101):
            score = step / 100
            label = str(classify_risk_level(score))
            if label != current_label:
                bands.append({"label": current_label, "min": band_start, "max": score})
                band_start, current_label = score, label
        bands.append({"label": current_label, "min": band_start, "max": 1.0})
        return bands
    except Exception:
        logger.exception("Could not read the risk tiers from classify_risk_level().")
        return []


RISK_BANDS = build_risk_bands()


# ---------------------------------------------------------------------------
# 7. RUNNING THE ML MODULES SAFELY
# ---------------------------------------------------------------------------
def make_unavailable_output(module_key: str, reason: str) -> Dict[str, Any]:
    """
    Standard dictionary for a module that is switched off or has failed.
    The 0.0 values are neutral placeholders, NOT measurements: the status
    "unavailable" tells the fusion step (and the browser) to ignore them.
    """
    return {
        "module": learned_module_names.get(module_key, DEFAULT_MODULE_NAMES[module_key]),
        "prediction": None,
        "risk_score": 0.0,
        "confidence": 0.0,
        "status": "unavailable",
        "model_version": "N/A",
        "explanation": [reason],
    }


def clean_module_output(raw_output: Any) -> Dict[str, Any]:
    """Check that an ML function returned the seven expected keys and keep exactly those."""
    if not isinstance(raw_output, dict):
        raise ValueError("the module returned %s instead of a dictionary" % type(raw_output).__name__)
    missing_keys = [key for key in REQUIRED_MODULE_KEYS if key not in raw_output]
    if missing_keys:
        raise ValueError("the module output is missing keys: %s" % ", ".join(missing_keys))

    explanation = raw_output["explanation"]
    if isinstance(explanation, str):
        explanation = [explanation]
    elif isinstance(explanation, (list, tuple)):
        explanation = [str(line) for line in explanation]
    else:
        explanation = []

    return {
        "module": str(raw_output["module"]),
        "prediction": raw_output["prediction"],
        "risk_score": raw_output["risk_score"],
        "confidence": raw_output["confidence"],
        "status": str(raw_output["status"]),
        "model_version": raw_output["model_version"],
        "explanation": explanation,
    }


def run_module(module_key: str, call_module) -> Dict[str, Any]:
    """
    Call one ML function. If anything goes wrong, the technical details go to the
    server log and the browser only receives a standard "unavailable" result
    (never a stack trace).
    """
    try:
        with PREDICT_LOCK:
            raw_output = call_module()
        output = clean_module_output(raw_output)
    except Exception:
        logger.exception("Module %s failed while producing a prediction.", module_key.upper())
        return make_unavailable_output(module_key, "This module could not produce a result. Details are in the server log.")
    learned_module_names[module_key] = output["module"]
    return output


# ---------------------------------------------------------------------------
# 8. REQUEST MODEL AND VALIDATION
# ---------------------------------------------------------------------------
class EnabledModules(BaseModel):
    m1: bool = True
    m2: bool = True
    m3: bool = True
    m4: bool = True


class PredictRequest(BaseModel):
    """The exact JSON body that script.js sends to POST /api/predict."""

    subset: str = "FD001"
    engine_id: int = 1
    split: str = "test"
    traj_scenario: str = "Normal Corridor"
    recog_view: str = "Clear Apron View"  # no longer used: M3 now analyses an image file
    recog_image: Optional[str] = None  # id returned by POST /api/scan/image or /api/scan; None = M3's default sample image
    m4_inputs: Dict[str, Any] = {}
    enabled: EnabledModules = EnabledModules()


def reject(message: str) -> None:
    """Stop with HTTP 422 (the request was understood but its values are not valid)."""
    raise HTTPException(status_code=422, detail=message)


def validate_choice(field_name: str, value: str, allowed_values: List[str]) -> None:
    if value not in allowed_values:
        reject("%s must be one of: %s." % (field_name, ", ".join(allowed_values)))


def validate_m4_inputs(raw_inputs: Dict[str, Any], must_be_complete: bool) -> Dict[str, float]:
    """
    Check feature names, numbers and ranges. The result lists the features in the
    same order as FEATURE_COLUMNS, which is the order the model was built with.
    """
    clean_inputs: Dict[str, float] = {}
    for feature_name, raw_value in raw_inputs.items():
        if feature_name not in FEATURE_RANGE_LIMITS:
            reject("m4_inputs contains an unknown feature: '%s'." % feature_name)
        number = to_finite_float(raw_value)
        if number is None:
            reject("m4_inputs['%s'] must be a finite number." % feature_name)
        low, high = FEATURE_RANGE_LIMITS[feature_name]["min"], FEATURE_RANGE_LIMITS[feature_name]["max"]
        tolerance = (high - low) * 1e-9  # forgive tiny floating-point overshoot from the sliders
        if number < low - tolerance or number > high + tolerance:
            reject("m4_inputs['%s'] = %s is outside the allowed range %s to %s." % (feature_name, number, low, high))
        clean_inputs[feature_name] = min(max(number, low), high)

    if must_be_complete:
        # Only features that have a usable range can be sent by the dashboard, so only those are required.
        missing = [name for name in FEATURE_RANGE_LIMITS if name not in clean_inputs]
        if missing:
            reject("m4_inputs is missing values for: %s." % ", ".join(missing))

    return {name: clean_inputs[name] for name in FEATURE_COLUMNS if name in clean_inputs}


def validate_prediction_request(request: PredictRequest) -> Dict[str, float]:
    """Run every check from the specification. Returns the cleaned M4 inputs."""
    validate_choice("subset", request.subset, ALLOWED_SUBSETS)
    if not ENGINE_ID_MIN <= request.engine_id <= ENGINE_ID_MAX:
        reject("engine_id must be a whole number from %d to %d." % (ENGINE_ID_MIN, ENGINE_ID_MAX))
    validate_choice("traj_scenario", request.traj_scenario, ALLOWED_TRAJECTORY_SCENARIOS)
    validate_choice("recog_view", request.recog_view, ALLOWED_RECOGNITION_VIEWS)
    return validate_m4_inputs(request.m4_inputs, must_be_complete=request.enabled.m4)


def resolve_recog_image(image_id: str) -> str:
    """Turn an upload id into a file path. The scanner module owns the upload folder."""
    try:
        try:
            from .scan_api import uploaded_image_path
        except ImportError:
            from scan_api import uploaded_image_path
    except Exception:
        reject("Image upload is not available. Install python-multipart and restart the backend.")
    return uploaded_image_path(image_id)


# ---------------------------------------------------------------------------
# 9. THE FASTAPI APPLICATION
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AeroNexus Dashboard API",
    description="Academic, non-operational decision-support prototype.",
    version="1.0.0",
)


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, error: RequestValidationError):
    """Turn FastAPI's technical validation errors into one readable sentence."""
    problems = []
    for item in error.errors():
        location = ".".join(str(part) for part in item.get("loc", ()) if part != "body")
        message = item.get("msg", "invalid value")
        problems.append("%s: %s" % (location, message) if location else message)
    return JSONResponse(status_code=422, content={"detail": "Invalid request. " + "; ".join(problems)})


@app.exception_handler(Exception)
async def handle_unexpected_error(request: Request, error: Exception):
    """Last safety net: log the details, show the browser a short message."""
    logger.error("Unexpected server error", exc_info=error)
    return JSONResponse(status_code=500, content={"detail": "Unexpected server error. Details are in the server log."})


# --- API routes (registered BEFORE the static-file mount at the bottom) -----
@app.get("/api/health")
def health_check():
    """Tiny endpoint the browser polls to show Online / Offline."""
    return {"status": "online"}


@app.get("/api/config")
def get_dashboard_config():
    """
    Everything the browser needs to build its controls:
      feature_columns  the M4 feature names, straight from FEATURE_COLUMNS
      feature_ranges   {"name": {"min": ..., "max": ...}} for each M4 feature
      m1_metrics       real M1 benchmark values (empty if the file is unavailable)
      risk_bands       tier boundaries read from classify_risk_level() (extra helper)
    """
    return {
        "feature_columns": list(FEATURE_COLUMNS),
        "feature_ranges": FEATURE_RANGE_LIMITS,
        "m1_metrics": load_m1_metrics(),
        "risk_bands": RISK_BANDS,
    }


@app.get("/api/dataset")
def get_dataset_info(subset: str = "FD001", split: str = "test", engine_id: int = 1):
    """
    Return dataset summary and engine sensor degradation trajectory.
    """
    if subset not in ALLOWED_SUBSETS:
        reject(f"subset must be one of: {', '.join(ALLOWED_SUBSETS)}")
    if split not in ["train", "test"]:
        reject("split must be either 'train' or 'test'")

    try:
        train_df, test_df, _ = load_cmapss_raw(dataset_name=subset)
        df = train_df if split == "train" else test_df

        total_engines = int(df["engine_id"].nunique())
        total_rows = len(df)

        # Filter for the selected engine
        engine_df = df[df["engine_id"] == engine_id]
        if engine_df.empty:
            reject(f"engine_id {engine_id} not found in {subset} {split} set.")

        # Top degrading sensors
        sensors = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_12", "sensor_15"]
        available_sensors = [s for s in sensors if s in engine_df.columns]

        trajectory = []
        for _, row in engine_df.iterrows():
            point = {"cycle": int(row["cycle"])}
            for s in available_sensors:
                point[s] = float(row[s])
            trajectory.append(point)

        return {
            "subset": subset,
            "split": split,
            "engine_id": engine_id,
            "total_engines": total_engines,
            "total_rows": total_rows,
            "engine_rows": len(engine_df),
            "trajectory": trajectory
        }
    except Exception as exc:
        logger.exception("Failed to load dataset info.")
        raise HTTPException(status_code=500, detail=f"Failed to load dataset: {str(exc)}")


@app.post("/api/predict")
def predict(request: PredictRequest):
    """
    Run the enabled modules, fuse the four results, and return both.
    This is a normal "def" (not "async def") on purpose: FastAPI runs it in a
    worker thread, so slow ML code does not block the server.
    """
    m4_inputs = validate_prediction_request(request)
    enabled = {"m1": request.enabled.m1, "m2": request.enabled.m2, "m3": request.enabled.m3, "m4": request.enabled.m4}
    disabled_reason = "Module disabled by user."

    # M3 analyses an image the person uploaded earlier (by id), or its own default sample image.
    recog_image_path = resolve_recog_image(request.recog_image) if (enabled["m3"] and request.recog_image) else None

    module_calls = {
        "m1": lambda: get_m1_output(dataset_name=request.subset, engine_id=str(request.engine_id), split=request.split),
        "m2": lambda: get_m2_output(scenario=request.traj_scenario),
        "m3": lambda: get_m3_output(image_path=recog_image_path),
        "m4": lambda: get_m4_output(m4_inputs),
    }

    module_outputs: Dict[str, Dict[str, Any]] = {}
    for module_key in MODULE_KEYS:
        if enabled[module_key]:
            module_outputs[module_key] = run_module(module_key, module_calls[module_key])
        else:
            module_outputs[module_key] = make_unavailable_output(module_key, disabled_reason)

    try:
        fusion_report = build_fusion_report([module_outputs["m1"], module_outputs["m2"], module_outputs["m3"], module_outputs["m4"]])
    except Exception:
        logger.exception("build_fusion_report failed.")
        raise HTTPException(status_code=500, detail="The fusion report could not be generated. Details are in the server log.")

    return JSONResponse(content=make_json_safe({"modules": module_outputs, "fusion": fusion_report}))


# --- Aircraft scanner (image / video upload). Optional: the dashboard still runs without it ---
try:
    try:
        from .scan_api import router as scan_router
    except ImportError:
        from scan_api import router as scan_router  # started from inside the dashboard folder
    app.include_router(scan_router)
except Exception:
    logger.exception("Aircraft scanner API not loaded (pip install python-multipart ultralytics). The rest of the dashboard works.")


# --- Static files: the dashboard page, its CSS and its JavaScript -----------
def send_dashboard_file(file_name: str, media_type: str) -> FileResponse:
    file_path = DASHBOARD_DIR / file_name
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="%s was not found in the dashboard folder." % file_name)
    # "no-cache" makes the browser re-check the file, so edits show up straight away.
    return FileResponse(file_path, media_type=media_type, headers={"Cache-Control": "no-cache"})


@app.get("/", include_in_schema=False)
def serve_dashboard_page():
    return send_dashboard_file("index.html", "text/html")


@app.get("/style.css", include_in_schema=False)
def serve_stylesheet():
    return send_dashboard_file("style.css", "text/css")


@app.get("/script.js", include_in_schema=False)
def serve_script():
    return send_dashboard_file("script.js", "application/javascript")


# Only web assets may be served from the dashboard folder (never app.py).
ALLOWED_STATIC_SUFFIXES = {".html", ".css", ".js", ".map", ".svg", ".png", ".jpg", ".jpeg", ".webp", ".ico", ".woff", ".woff2", ".mp4", ".webm"}


class DashboardStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        if Path(path).suffix.lower() not in ALLOWED_STATIC_SUFFIXES:
            raise HTTPException(status_code=404)
        return await super().get_response(path, scope)


# The root mount comes LAST so it can never intercept an /api/... route.
app.mount("/", DashboardStaticFiles(directory=str(DASHBOARD_DIR)), name="dashboard-static")

logger.info(
    "AeroNexus dashboard ready | project root: %s | M4 features with a valid range: %d of %d | risk tiers found: %d",
    PROJECT_ROOT,
    len(FEATURE_RANGE_LIMITS),
    len(list(FEATURE_COLUMNS)),
    len(RISK_BANDS),
)