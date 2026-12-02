import base64
import functools
import io
import json
import logging
import os
import queue
import re
import socket
import sqlite3
import threading
import time
import uuid
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import psutil
import streamlit as st

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

LOG = logging.getLogger("cybervision")

# =============================================================================
# OPTIONAL DEPENDENCIES
# =============================================================================
try:
    import ollama
    OLLAMA_AVAILABLE = True
except Exception:
    OLLAMA_AVAILABLE = False

try:
    import yara
    YARA_AVAILABLE = True
except Exception:
    YARA_AVAILABLE = False

try:
    from google.cloud import storage
    GCS_AVAILABLE = True
except Exception:
    storage = None
    GCS_AVAILABLE = False

try:
    from google.oauth2 import service_account as gcp_service_account
    GOOGLE_AUTH_AVAILABLE = True
except Exception:
    gcp_service_account = None
    GOOGLE_AUTH_AVAILABLE = False

GCP_AVAILABLE = GCS_AVAILABLE

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
    YOLO_IMPORT_ERROR = ""
except Exception as _yolo_import_exc:
    YOLO_AVAILABLE = False
    YOLO_IMPORT_ERROR = f"{type(_yolo_import_exc).__name__}: {_yolo_import_exc}"

try:
    import av
    from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
    WEBRTC_AVAILABLE = True
except Exception:
    av = None
    VideoProcessorBase = object
    WebRtcMode = None
    webrtc_streamer = None
    WEBRTC_AVAILABLE = False

try:
    import requests
    REQUESTS_AVAILABLE = True
except Exception:
    requests = None
    REQUESTS_AVAILABLE = False


# =============================================================================
# CONFIGURATION (TUNED FOR FASTER STARTUP & HIGHER SENSITIVITY)
# =============================================================================
CONFIG: Dict[str, Any] = {
    "APP_TITLE": "CyberVision",
    "APP_SUBTITLE": "Edge Fire & Smoke AI",
    "VLM_MODEL": "moondream",
    "YOLO_MODEL_PATH": os.path.join(os.path.dirname(os.path.abspath(__file__)), "YOLO_dataset.pt"),
    # Increased fire & smoke sensitivity
    "YOLO_CONFIDENCE": 0.08,
    "YOLO_FIRE_CONFIDENCE": 0.12,
    "YOLO_SMOKE_CONFIDENCE": 0.35,
    "VISUAL_SMOKE_MIN_RATIO": 0.025,
    "VISUAL_SMOKE_MOTION_MIN_RATIO": 0.0015,
    "YOLO_IMAGE_SIZE": 416,
    "YOLO_CPU_THREADS": 2,
    "YOLO_EVERY_N_FRAMES": 1,
    # Faster WebRTC & local sampling for lower startup/detection delay
    "WEBRTC_YOLO_MIN_INTERVAL_SEC": 0.8,
    "WEBRTC_YOLO_RESULT_TTL_SEC": 2.5,
    "WEBRTC_TICK_SEC": 0.20,
    "WEBRTC_SAMPLE_INTERVAL_SEC": 0.20,
    "WEBRTC_ANALYSIS_WIDTH": 416,
    "SNAPSHOT_ANALYSIS_WIDTH": 640,
    "WEBRTC_FRAME_MAX_AGE_SEC": 5.0,
    "CAMERA_CONNECT_HINT_SEC": 6.0,
    "WEBRTC_STALL_WARNING_SEC": 8.0,
    "WEBRTC_AUTO_RECONNECT_AFTER_SEC": 20.0,
    "LOCAL_PIPELINE_INTERVAL_SEC": 0.25,
    "BUSY_FLAG_TIMEOUT_SEC": 4.0,
    "YARA_RULE_PATH": os.path.join(os.path.dirname(os.path.abspath(__file__)), "yara.yar"),
    "DB_FILE": "cybervision_buffer.db",
    "PENDING_UPLOADS_DIR": os.path.join(os.path.dirname(os.path.abspath(__file__)), "pending_cloud_uploads"),
    "LOCAL_ARCHIVE_DIR": os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_hazard_backups"),
    "GCP_BUCKET": "cybervision-forensic-bucket",
    "CAMERA_SOURCES": [0, 1],
    "FRAME_WIDTH": 640,
    "FRAME_HEIGHT": 360,
    "JPEG_QUALITY": 70,
    "ANALYZE_EVERY_N_FRAMES": 6,
    "VISUAL_DETECT_EVERY_N_FRAMES": 1,
    "INFERENCE_TIMEOUT": 2.0,
    "HISTORY_MAX_LEN": 50,
    "CLOUD_UPLOAD_MIN_INTERVAL_SEC": 3.0,
    "CLOUD_WRITE_TIMEOUT_SEC": 8.0,
    "TOAST_DISPLAY_SECONDS": 4.0,
}

BROWSER_MODE_LIVE = "Live camera stream"
BROWSER_MODE_SNAPSHOT = "Take a photo (fallback)"

EMPTY_YOLO_RESULT: Dict[str, Any] = {
    "detected": False,
    "detections": [],
    "highest_confidence": 0.0,
    "classes": [],
    "annotated_frame": None,
}

SEVERITY_STYLE: Dict[str, Dict[str, Any]] = {
    "NORMAL": {
        "label": "NORMAL",
        "color": "#16a34a",
        "bg": "#f0fdf4",
        "score": 0,
    },
    "MEDIUM": {
        "label": "MEDIUM",
        "color": "#ca8a04",
        "bg": "#fefce8",
        "score": 1,
    },
    "HIGH": {
        "label": "HIGH",
        "color": "#ea580c",
        "bg": "#fff7ed",
        "score": 2,
    },
    "CRITICAL": {
        "label": "CRITICAL",
        "color": "#dc2626",
        "bg": "#fef2f2",
        "score": 3,
    },
}


# =============================================================================
# ASYNC QUEUES, LOCKS & SHARED STATE
# =============================================================================
VLM_RESULT_QUEUE: queue.Queue = queue.Queue()
YOLO_RESULT_QUEUE: queue.Queue = queue.Queue()
YOLO_INFERENCE_LOCK = threading.Lock()
RESOURCE_LOAD_LOCK = threading.Lock()
RESOURCE_DOWNSHIFT_HOLD_SEC = 10.0
RESOURCE_LOAD: Dict[str, Any] = {
    "level": 0,
    "cpu": 0.0,
    "ram": 0.0,
    "updated_at": 0.0,
    "cpu_host": 0.0,
    "cpu_process": 0.0,
    "downshift_since": 0.0,
}

CLOUD_STATUS_LOCK = threading.Lock()
CLOUD_STATUS: Dict[str, Any] = {
    "last_error": "",
    "last_success": "",
    "last_sync_at": "",
    "storage_error": "",
    "storage_success": "",
    "updated_at": 0.0,
}
CLOUD_CLIENTS_LOCK = threading.Lock()
CLOUD_CLIENTS: Dict[str, Any] = {
    "storage": None,
    "firestore": None,
}
SYNC_WORKER_LOCK = threading.Lock()
SYNC_WORKER_THREAD: Optional[threading.Thread] = None
_WIFI_CACHE: Dict[str, Any] = {"ok": True, "checked_at": 0.0}


def _update_cloud_status(ok: bool, detail: str, service: str = "general") -> None:
    with CLOUD_STATUS_LOCK:
        CLOUD_STATUS["updated_at"] = time.time()
        ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if service == "storage":
            if ok:
                CLOUD_STATUS["storage_success"] = detail
                CLOUD_STATUS["storage_error"] = ""
            else:
                CLOUD_STATUS["storage_error"] = detail
        if ok:
            CLOUD_STATUS["last_success"] = detail
            if "Uploaded" in detail or "initialized" in detail:
                CLOUD_STATUS["last_sync_at"] = ts_str
            if service == "general" or not CLOUD_STATUS.get("storage_error"):
                CLOUD_STATUS["last_error"] = ""
        else:
            CLOUD_STATUS["last_error"] = detail
            LOG.warning("Cloud sync issue (%s): %s", service, detail)


def get_cloud_runtime_clients() -> Tuple[Optional[Any], Optional[Any]]:
    with CLOUD_CLIENTS_LOCK:
        return CLOUD_CLIENTS.get("storage"), CLOUD_CLIENTS.get("firestore")


def is_cloud_environment() -> bool:
    if os.path.exists("/mount/src"):
        return True
    for var in ("STREAMLIT_SHARING_MODE", "STREAMLIT_RUNTIME_ENV", "IS_CLOUD_RUN", "K_SERVICE"):
        if os.environ.get(var):
            return True
    try:
        return not any(os.path.exists(f"/dev/video{i}") for i in range(4))
    except Exception:
        return False


def is_wifi_connected(timeout: float = 0.4) -> bool:
    now = time.monotonic()
    if now - _WIFI_CACHE["checked_at"] < 3.0:
        return bool(_WIFI_CACHE["ok"])
    try:
        with socket.create_connection(("8.8.8.8", 53), timeout=timeout):
            _WIFI_CACHE.update(ok=True, checked_at=now)
            return True
    except OSError:
        _WIFI_CACHE.update(ok=False, checked_at=now)
        return False


# =============================================================================
# SQLITE OFFLINE-FIRST BUFFER & LOCAL BACKUP
# =============================================================================
def init_db() -> None:
    with sqlite3.connect(CONFIG["DB_FILE"], timeout=15) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=15000")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pending_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_uuid TEXT,
                timestamp REAL,
                severity TEXT,
                description TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hazard_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_uuid TEXT UNIQUE,
                timestamp REAL,
                recorded_at TEXT,
                severity TEXT,
                description TEXT,
                local_image_path TEXT,
                local_json_path TEXT,
                firestore_synced INTEGER DEFAULT 0,
                storage_synced INTEGER DEFAULT 0
            )
            """
        )
        cols = {row[1] for row in conn.execute("PRAGMA table_info(pending_events)").fetchall()}
        if "event_uuid" not in cols:
            conn.execute("ALTER TABLE pending_events ADD COLUMN event_uuid TEXT")

        hist_cols = {row[1] for row in conn.execute("PRAGMA table_info(hazard_history)").fetchall()}
        for col_name, col_def in (
            ("event_uuid", "TEXT"),
            ("timestamp", "REAL"),
            ("recorded_at", "TEXT"),
            ("severity", "TEXT"),
            ("description", "TEXT"),
            ("local_image_path", "TEXT"),
            ("local_json_path", "TEXT"),
            ("firestore_synced", "INTEGER DEFAULT 0"),
            ("storage_synced", "INTEGER DEFAULT 0"),
        ):
            if col_name not in hist_cols:
                conn.execute(f"ALTER TABLE hazard_history ADD COLUMN {col_name} {col_def}")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_hazard_history_event_uuid ON hazard_history(event_uuid)"
        )


def save_event_locally(
    timestamp: float,
    severity: str,
    description: str,
    event_uuid: Optional[str] = None,
    cloud_enabled: bool = True,
    local_image_path: str = "",
    local_json_path: str = "",
) -> None:
    init_db()
    recorded_at = datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(CONFIG["DB_FILE"], timeout=15) as conn:
        conn.execute("PRAGMA busy_timeout=15000")
        conn.execute(
            """
            INSERT OR IGNORE INTO hazard_history
                (event_uuid, timestamp, recorded_at, severity, description, local_image_path, local_json_path)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (event_uuid, timestamp, recorded_at, severity, description, local_image_path, local_json_path),
        )
        if cloud_enabled:
            conn.execute(
                "INSERT INTO pending_events (event_uuid, timestamp, severity, description) VALUES (?, ?, ?, ?)",
                (event_uuid, timestamp, severity, description),
            )


def pending_cloud_counts() -> Tuple[int, int]:
    events = 0
    try:
        init_db()
        with sqlite3.connect(CONFIG["DB_FILE"], timeout=5) as conn:
            events = int(conn.execute("SELECT COUNT(*) FROM pending_events").fetchone()[0])
    except Exception:
        pass
    images = 0
    pending_dir = CONFIG["PENDING_UPLOADS_DIR"]
    if os.path.isdir(pending_dir):
        try:
            images = sum(1 for name in os.listdir(pending_dir) if name.endswith(".jpg"))
        except OSError:
            pass
    return events, images


def read_local_hazard_history(limit: int = 200) -> pd.DataFrame:
    init_db()
    with sqlite3.connect(CONFIG["DB_FILE"], timeout=10) as conn:
        df = pd.read_sql_query(
            """
            SELECT
                recorded_at AS "Time",
                severity AS "Severity",
                description AS "Description",
                CASE WHEN storage_synced = 1 THEN 'Synced' ELSE 'Local / Queued' END AS "GCS Status",
                local_image_path AS "Local Snapshot",
                event_uuid AS "Event ID"
            FROM hazard_history
            ORDER BY rowid DESC
            LIMIT ?
            """,
            conn,
            params=(limit,),
        )
    return df


def sync_cloud_once() -> None:
    if not GCP_AVAILABLE:
        return
    try:
        gcs, _ = get_cloud_runtime_clients()
        if gcs is not None:
            flush_pending_cloud_uploads(gcs)
    except Exception as exc:
        _update_cloud_status(False, f"Background sync error: {type(exc).__name__}: {exc}")


def sync_worker() -> None:
    while True:
        time.sleep(5)
        sync_cloud_once()


def start_sync_thread() -> None:
    global SYNC_WORKER_THREAD
    with SYNC_WORKER_LOCK:
        if SYNC_WORKER_THREAD is not None and SYNC_WORKER_THREAD.is_alive():
            return
        thread = threading.Thread(target=sync_worker, daemon=True, name="cybervision-cloud-sync")
        SYNC_WORKER_THREAD = thread
        thread.start()


# =============================================================================
# PAGE SETUP
# =============================================================================
st.set_page_config(
    page_title="CyberVision",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# SESSION STATE
# =============================================================================
def init_session_state() -> None:
    use_webrtc_default = is_cloud_environment() and WEBRTC_AVAILABLE
    defaults: Dict[str, Any] = {
        "active_page": "Dashboard",
        "camera_running": False,
        "use_webrtc": use_webrtc_default,
        "browser_cam_mode": BROWSER_MODE_LIVE,
        "webrtc_connection_id": 0,
        "webrtc_auto_reconnect_history": [],
        "webrtc_unavailable_on_cloud": is_cloud_environment() and not WEBRTC_AVAILABLE,
        "webrtc_ctx": None,
        "_cam_holder": {},
        "last_snapshot_rgb": None,
        "_last_snapshot_sig": None,
        "camera_started_at": 0.0,
        "frames_received": 0,
        "last_resolution": "",
        "sound_enabled": True,
        "cloud_sync_enabled": True,
        "frames_processed": 0,
        "inference_count": 0,
        "fps": 0.0,
        "last_frame_time": time.time(),
        "last_frame_rgb": None,
        "last_error": "",
        "last_public_notice": "",
        "system_status": "HEALTHY",
        "vlm_context": "ACTIVE",
        "resource_throttle_level": 0,
        "latest_detection": None,
        "latest_vlm_text": "",
        "vlm_in_progress": False,
        "yolo_severity": "NORMAL",
        "yolo_detection": None,
        "yolo_detection_in_progress": False,
        "yolo_detector": None,
        "last_vlm_candidate_frame": None,
        "visual_smoke_streak": 0,
        "visual_fire_streak": 0,
        "visual_prev_frame": None,
        "last_visual_result": None,
        "last_local_pipeline_ts": 0.0,
        "last_local_yolo_result": None,
        "last_cloud_upload_ts": 0.0,
        "last_cloud_hazard_type": "",
        "last_triggered_alert_ts": 0.0,
        "alarm_active": False,
        "active_hazard_toast": None,
        "alert_history": deque(maxlen=CONFIG["HISTORY_MAX_LEN"]),
        "metrics_history": deque(maxlen=CONFIG["HISTORY_MAX_LEN"]),
        "latency_history": deque(maxlen=CONFIG["HISTORY_MAX_LEN"]),
        "_frame_processing_busy": False,
        "_frame_processing_busy_since": 0.0,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    configure_cloud_from_secrets()
    if GCP_AVAILABLE and get_cloud_runtime_clients()[0] is None:
        get_gcp_clients()


# =============================================================================
# STYLING
# =============================================================================
def inject_custom_css() -> None:
    bg = "#fffbf5"
    panel = "#ffffff"
    panel_warm = "#fff7ed"
    text = "#1c1917"
    muted = "#6b7280"
    accent = "#f97316"
    accent_dark = "#c2410c"
    shadow = "0 14px 34px rgba(194,65,12,0.08)"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"], .stApp, button, input, select, textarea,
        [data-testid="stMetricLabel"] {{
            font-family: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
        }}

        [data-testid="stMetricValue"], .video-status-bar b, .status-pill-live {{
            font-family: "JetBrains Mono", "Plus Jakarta Sans", monospace !important;
            letter-spacing: -0.02em;
        }}

        .stApp {{
            background: radial-gradient(circle at top right, #ffedd5 0%, {bg} 42%, #ffffff 100%);
            color: {text};
        }}

        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}

        [data-testid="stAppViewContainer"] > .main .block-container {{
            padding-top: 1.6rem;
            padding-bottom: 1.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 100%;
        }}

        .hero-box {{
            background: {panel};
            border-radius: 22px;
            padding: 1.2rem 1.4rem;
            box-shadow: {shadow};
            margin-bottom: 1rem;
        }}

        .hero-title {{
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: {accent_dark};
            margin: 0;
        }}

        .hero-sub {{
            color: {muted};
            margin-top: 0.25rem;
            font-size: 0.96rem;
        }}

        .card, .status-box {{
            background: {panel};
            border-radius: 18px;
            padding: 1rem 1.1rem;
            box-shadow: {shadow};
            margin-bottom: 0.8rem;
        }}

        .badge {{
            display: inline-block;
            padding: 0.24rem 0.72rem;
            border-radius: 999px;
            font-weight: 800;
            font-size: 0.76rem;
            letter-spacing: 0.04em;
        }}

        .muted {{
            color: {muted};
            font-size: 0.84rem;
        }}

        .hazard-toast {{
            position: fixed;
            top: 22px;
            right: 22px;
            width: 390px;
            max-width: calc(100vw - 32px);
            z-index: 999999;
            background: #dc2626;
            color: #ffffff;
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: 0 22px 45px rgba(220, 38, 38, 0.45);
            border: 2px solid #fecaca;
            animation: pulseAlert 0.9s infinite alternate;
        }}

        .toast-title {{
            font-size: 1.18rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            margin-bottom: 8px;
            text-transform: uppercase;
        }}

        .toast-line {{
            font-size: 0.95rem;
            line-height: 1.38;
            font-weight: 600;
            margin-bottom: 5px;
        }}

        .toast-meta {{
            margin-top: 9px;
            padding-top: 7px;
            border-top: 1px solid rgba(255, 255, 255, 0.28);
            font-size: 0.8rem;
            opacity: 0.95;
        }}

        @keyframes pulseAlert {{
            from {{ transform: scale(1); box-shadow: 0 18px 40px rgba(220, 38, 38, 0.45); }}
            to {{ transform: scale(1.015); box-shadow: 0 24px 55px rgba(220, 38, 38, 0.72); }}
        }}

        [data-testid="stMetric"] {{
            background: {panel};
            border-radius: 16px;
            padding: 0.65rem 0.75rem;
            min-height: 88px;
            height: 100%;
            box-shadow: {shadow};
        }}

        .stButton > button {{
            border-radius: 12px !important;
            border: 1px solid rgba(249,115,22,0.22) !important;
            font-weight: 700 !important;
            transition: all 0.2s ease !important;
        }}

        .stButton > button:hover {{
            border-color: {accent} !important;
            color: {accent_dark} !important;
            transform: translateY(-1px);
        }}

        /* Sidebar & Pinned Bottom-Left Google Account Card */
        section[data-testid="stSidebar"] {{
            background: {panel_warm};
            border-right: none !important;
            box-shadow: 4px 0 24px rgba(194,65,12,0.06);
        }}

        section[data-testid="stSidebar"] > div:first-child {{
            padding-top: 1.2rem;
            padding-bottom: 7.5rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }}

        .st-key-sidebar_bottom_block {{
            position: fixed !important;
            bottom: 0 !important;
            left: 0 !important;
            width: 15.2rem !important;
            max-width: 100% !important;
            background: {panel_warm} !important;
            padding: 0.35rem 1rem 0.95rem 1rem !important;
            z-index: 9999 !important;
            box-sizing: border-box !important;
        }}

        section[data-testid="stSidebar"][aria-expanded="false"] .st-key-sidebar_bottom_block {{
            display: none !important;
        }}

        .brand-block {{
            display: flex;
            align-items: center;
            gap: 0.6rem;
            padding: 0.2rem 0 1.1rem 0;
        }}

        .brand-icon {{
            font-size: 1.7rem;
            line-height: 1;
        }}

        .brand-name {{
            font-weight: 800;
            font-size: 1.15rem;
            letter-spacing: -0.02em;
            color: {accent_dark};
            line-height: 1.1;
        }}

        .brand-subtitle {{
            font-size: 0.65rem;
            color: {muted};
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }}

        .nav-section-label {{
            font-size: 0.68rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: {muted};
            margin: 0.6rem 0 0.5rem 0.1rem;
        }}

        [data-testid="stSidebar"] .stButton > button {{
            justify-content: flex-start !important;
            text-align: left !important;
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            font-weight: 700 !important;
            color: {text} !important;
            padding: 0.5rem 0.7rem !important;
        }}

        [data-testid="stSidebar"] .stButton > button > div {{
            display: flex !important;
            width: 100% !important;
            justify-content: space-between !important;
            align-items: center !important;
        }}

        [data-testid="stSidebar"] .stButton > button:hover {{
            background: rgba(249,115,22,0.10) !important;
            color: {accent_dark} !important;
            transform: none !important;
        }}

        [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, {accent}, {accent_dark}) !important;
            color: #ffffff !important;
            border: none !important;
            box-shadow: 0 8px 18px rgba(249,115,22,0.30) !important;
        }}

        [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
            background: linear-gradient(135deg, {accent_dark}, #9a3412) !important;
            color: #ffffff !important;
        }}

        .sidebar-footer-divider {{
            height: 1px;
            background: rgba(249,115,22,0.18);
            margin: 0.6rem 0 0.75rem 0;
        }}

        .st-key-cpu_metric_normal [data-testid="stMetricDelta"],
        .st-key-cpu_metric_normal [data-testid="stMetricDelta"] span,
        .st-key-cpu_metric_normal [data-testid="stMetricDelta"] svg,
        .st-key-ram_metric_normal [data-testid="stMetricDelta"],
        .st-key-ram_metric_normal [data-testid="stMetricDelta"] span,
        .st-key-ram_metric_normal [data-testid="stMetricDelta"] svg {{
            color: #16a34a !important;
            fill: #16a34a !important;
        }}

        .st-key-cpu_metric_medium [data-testid="stMetricDelta"],
        .st-key-cpu_metric_medium [data-testid="stMetricDelta"] span,
        .st-key-cpu_metric_medium [data-testid="stMetricDelta"] svg,
        .st-key-ram_metric_medium [data-testid="stMetricDelta"],
        .st-key-ram_metric_medium [data-testid="stMetricDelta"] span,
        .st-key-ram_metric_medium [data-testid="stMetricDelta"] svg {{
            color: #eab308 !important;
            fill: #eab308 !important;
        }}

        .st-key-cpu_metric_high [data-testid="stMetricValue"],
        .st-key-ram_metric_high [data-testid="stMetricValue"],
        .st-key-cpu_metric_high [data-testid="stMetricDelta"],
        .st-key-cpu_metric_high [data-testid="stMetricDelta"] span,
        .st-key-cpu_metric_high [data-testid="stMetricDelta"] svg,
        .st-key-ram_metric_high [data-testid="stMetricDelta"],
        .st-key-ram_metric_high [data-testid="stMetricDelta"] span,
        .st-key-ram_metric_high [data-testid="stMetricDelta"] svg {{
            color: #f59e0b !important;
            fill: #f59e0b !important;
        }}

        .st-key-cpu_metric_critical [data-testid="stMetricValue"],
        .st-key-ram_metric_critical [data-testid="stMetricValue"],
        .st-key-cpu_metric_critical [data-testid="stMetricDelta"],
        .st-key-cpu_metric_critical [data-testid="stMetricDelta"] span,
        .st-key-cpu_metric_critical [data-testid="stMetricDelta"] svg,
        .st-key-ram_metric_critical [data-testid="stMetricDelta"],
        .st-key-ram_metric_critical [data-testid="stMetricDelta"] span,
        .st-key-ram_metric_critical [data-testid="stMetricDelta"] svg {{
            color: #dc2626 !important;
            fill: #dc2626 !important;
        }}

        .st-key-severity_metric_normal [data-testid="stMetricValue"],
        .st-key-severity_metric_normal [data-testid="stMetricValue"] * {{
            color: #16a34a !important;
        }}
        .st-key-severity_metric_medium [data-testid="stMetricValue"],
        .st-key-severity_metric_medium [data-testid="stMetricValue"] * {{
            color: #eab308 !important;
        }}
        .st-key-severity_metric_high [data-testid="stMetricValue"],
        .st-key-severity_metric_high [data-testid="stMetricValue"] *,
        .st-key-severity_metric_critical [data-testid="stMetricValue"],
        .st-key-severity_metric_critical [data-testid="stMetricValue"] * {{
            color: #dc2626 !important;
        }}

        .status-footer {{
            display: flex;
            flex-direction: column;
            gap: 0.45rem;
            margin-top: 1rem;
        }}

        .status-row {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.82rem;
            font-weight: 600;
            color: {muted};
        }}

        .status-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            flex-shrink: 0;
            box-shadow: 0 0 0 3px rgba(0,0,0,0.03);
        }}

        .profile-card {{
            display: flex;
            align-items: center;
            gap: 0.6rem;
            padding: 0.55rem 0.6rem;
            border-radius: 14px;
            background: rgba(249,115,22,0.08);
            border: none;
            margin-bottom: 0.45rem;
        }}

        .profile-avatar {{
            width: 34px;
            height: 34px;
            border-radius: 50%;
            object-fit: cover;
            flex-shrink: 0;
        }}

        .profile-avatar-fallback {{
            display: flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(135deg, {accent}, {accent_dark});
            color: #ffffff;
            font-weight: 800;
            font-size: 0.9rem;
        }}

        .profile-text {{
            min-width: 0;
        }}

        .profile-name {{
            font-weight: 800;
            font-size: 0.82rem;
            color: {text};
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}

        .profile-email {{
            font-size: 0.68rem;
            color: {muted};
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}

        .dash-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.35rem 0.1rem 0.9rem 0.1rem;
            flex-wrap: wrap;
            gap: 0.6rem;
        }}

        .dash-header-title {{
            font-weight: 800;
            font-size: 1.35rem;
            letter-spacing: -0.02em;
            color: {text};
            line-height: 1.15;
        }}

        .dash-header-subtitle {{
            font-size: 0.85rem;
            color: {muted};
            font-weight: 500;
        }}

        .status-pill-live {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            border: none;
            font-weight: 800;
            font-size: 0.72rem;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }}

        .status-pill-dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
        }}

        [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stExpander"],
        [data-testid="stExpander"] details {{
            background: transparent !important;
            border: none !important;
            outline: none !important;
            border-radius: 0 !important;
            box-shadow: none !important;
        }}

        .stats-panel-title {{
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: {muted};
            margin-bottom: 0.4rem;
        }}

        .video-status-bar {{
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            padding: 0.5rem 0.2rem 0.1rem 0.2rem;
            font-size: 0.8rem;
        }}

        .video-status-bar b {{
            color: {accent_dark};
        }}

        .st-key-webrtc_transport {{
            width: 100% !important;
        }}

        .st-key-webrtc_transport video {{
            width: 100% !important;
            max-width: 100% !important;
            height: auto !important;
            border-radius: 14px;
            background: #111827;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
# =============================================================================
# AUDIO & NOTIFICATION DISPATCHER
# =============================================================================
@functools.lru_cache(maxsize=4)
def build_beep_wav_base64(duration: float = 0.45, freq: int = 1100, sample_rate: int = 44100) -> str:
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    tone = np.sin(freq * t * 2 * np.pi)
    envelope = np.linspace(1, 0.15, tone.size)
    audio = (tone * envelope * 32767).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())

    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@functools.lru_cache(maxsize=4)
def build_siren_wav_base64(
    duration: float = 1.6,
    low_freq: int = 900,
    high_freq: int = 1500,
    sample_rate: int = 44100,
) -> str:
    segment_len = max(1, int(sample_rate * duration / 4))
    t_seg = np.linspace(0, duration / 4, segment_len, False)

    def tone(freq: int) -> np.ndarray:
        return np.sin(freq * t_seg * 2 * np.pi)

    wave_data = np.concatenate([tone(high_freq), tone(low_freq), tone(high_freq), tone(low_freq)])
    audio = (wave_data * 32767 * 0.9).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())

    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def play_critical_alarm(is_critical: bool) -> None:
    """Plays continuous siren sound while severity remains CRITICAL."""
    st.session_state.alarm_active = bool(is_critical) and st.session_state.sound_enabled

    if not st.session_state.alarm_active:
        return

    siren_b64 = build_siren_wav_base64()
    st.markdown(
        f"""
        <audio autoplay loop style="display:none;">
            <source src="data:audio/wav;base64,{siren_b64}" type="audio/wav">
        </audio>
        """,
        unsafe_allow_html=True,
    )


def dispatch_hazard_alerts(severity_str: str, hazard_title: str) -> None:
    severity_norm = str(severity_str).strip().upper()

    if severity_norm not in ["MEDIUM", "HIGH", "CRITICAL"]:
        return

    now = time.time()
    if now - st.session_state.get("last_triggered_alert_ts", 0) <= 3.0:
        return

    st.session_state.last_triggered_alert_ts = now
    hazard_norm = str(hazard_title).strip().upper()

    if "FIRE" in hazard_norm:
        alert_title = "FIRE DETECTED"
        hazard_word = "fire"
    else:
        alert_title = "SMOKE DETECTED"
        hazard_word = "smoke"

    st.session_state.active_hazard_toast = {
        "severity": severity_norm,
        "alert_title": alert_title,
        "detection_line": f"The system detected clear signs of {hazard_word}.",
        "action_line": "Please evacuate from the area immediately.",
        "checked_time": datetime.now().strftime("%H:%M:%S"),
        "triggered_at": now,
        "beep": severity_norm != "CRITICAL",
    }


def render_custom_hazard_toast() -> None:
    toast_data = st.session_state.get("active_hazard_toast")
    if not toast_data:
        return

    if time.time() - toast_data["triggered_at"] > CONFIG["TOAST_DISPLAY_SECONDS"]:
        return

    audio_html = ""
    if toast_data.get("beep") and st.session_state.sound_enabled:
        beep_id = int(toast_data["triggered_at"] * 1000)
        audio_html = (
            f'<audio id="beep-{beep_id}" autoplay style="display:none;">'
            f'<source src="data:audio/wav;base64,{build_beep_wav_base64()}" type="audio/wav">'
            f"</audio>"
        )

    st.markdown(
        f"""
        <div class="hazard-toast">
            <div class="toast-title">{toast_data['alert_title']}</div>
            <div class="toast-line toast-detection">{toast_data['detection_line']}</div>
            <div class="toast-line toast-action">{toast_data['action_line']}</div>
            <div class="toast-meta">Last checked: {toast_data['checked_time']}</div>
            {audio_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# SYSTEM MONITORING
# =============================================================================
class SystemMonitor:
    @staticmethod
    def get_metrics() -> Dict[str, Any]:
        with RESOURCE_LOAD_LOCK:
            cpu = float(RESOURCE_LOAD["cpu"])
            ram = float(RESOURCE_LOAD["ram"])
        # Re-evaluate the governor using the exact values shown in the dashboard.
        # This makes the visible CPU/RAM readings an authoritative trigger too,
        # rather than relying only on the background sampler's timing.
        level = ResourceGovernor._publish_pressure(cpu, ram, time.monotonic())
        metrics = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "cpu": cpu,
            "ram": ram,
            "throttle_level": level,
        }
        try:
            st.session_state.resource_throttle_level = level
            st.session_state.metrics_history.append(metrics)
        except Exception:
            pass
        return metrics


class ResourceGovernor:
    @staticmethod
    def _publish_pressure(
        cpu: float,
        ram: float,
        sampled_at: float,
        cpu_host: Optional[float] = None,
        cpu_process: Optional[float] = None,
    ) -> int:
        cpu = max(0.0, min(100.0, float(cpu)))
        ram = max(0.0, min(100.0, float(ram)))
        # Enter the strongest throttle tier as soon as either resource reaches 85%.
        # CPU and RAM are evaluated independently; either one can trigger throttling.
        requested = 2 if (cpu >= 85.0 or ram >= 85.0) else (1 if (cpu >= 75.0 or ram >= 80.0) else 0)
        with RESOURCE_LOAD_LOCK:
            previous = int(RESOURCE_LOAD["level"])
            if requested >= previous:
                level = requested
                RESOURCE_LOAD["downshift_since"] = 0.0
            else:
                since = float(RESOURCE_LOAD.get("downshift_since", 0.0))
                if not since:
                    RESOURCE_LOAD["downshift_since"] = sampled_at
                    level = previous
                elif sampled_at - since >= RESOURCE_DOWNSHIFT_HOLD_SEC:
                    level = requested
                    RESOURCE_LOAD["downshift_since"] = 0.0
                else:
                    level = previous
            RESOURCE_LOAD.update(level=level, cpu=cpu, ram=ram, updated_at=sampled_at)
            if cpu_host is not None:
                RESOURCE_LOAD["cpu_host"] = float(cpu_host)
            if cpu_process is not None:
                RESOURCE_LOAD["cpu_process"] = float(cpu_process)
        if level != previous:
            LOG.warning(
                "Adaptive throttling L%d -> L%d; CPU %.2f%%, RAM %.2f%%; "
                "YOLO every %.1fs, pipeline every %.1fs, input %dpx, "
                "WebRTC overlays %s",
                previous,
                level,
                cpu,
                ram,
                (CONFIG["WEBRTC_YOLO_MIN_INTERVAL_SEC"], 3.5, 6.0)[level],
                (0.5, 1.5, 2.5)[level],
                (CONFIG["YOLO_IMAGE_SIZE"], 320, 256)[level],
                "suspended (raw pass-through)" if level == 2 else "enabled",
            )
        return level

    @staticmethod
    def update_from_metrics(metrics: Dict[str, Any]) -> int:
        level = ResourceGovernor._publish_pressure(
            float(metrics.get("cpu", 0.0)),
            float(metrics.get("ram", 0.0)),
            time.monotonic(),
        )
        st.session_state.resource_throttle_level = level
        return level

    @staticmethod
    def check_resource_pressure() -> None:
        level = ResourceGovernor.level()
        st.session_state.resource_throttle_level = level
        st.session_state.system_status = "RESOURCE_PRESSURE" if level else "HEALTHY"
        st.session_state.vlm_context = "REDUCED" if level else "ACTIVE"
        with RESOURCE_LOAD_LOCK:
            cpu, ram = RESOURCE_LOAD["cpu"], RESOURCE_LOAD["ram"]
        st.session_state.last_public_notice = (
            f"Adaptive throttling L{level}: CPU={cpu:.2f}%, RAM={ram:.2f}%. "
            "YOLO, sampling, and analysis frequency are reduced."
            if level
            else ""
        )

    @staticmethod
    def poll_runtime_pressure() -> int:
        return ResourceGovernor.level()

    @staticmethod
    def level() -> int:
        with RESOURCE_LOAD_LOCK:
            return int(RESOURCE_LOAD["level"])

    @staticmethod
    def yolo_interval() -> float:
        return (CONFIG["WEBRTC_YOLO_MIN_INTERVAL_SEC"], 3.5, 1.0e9)[ResourceGovernor.level()]

    @staticmethod
    def pipeline_interval() -> float:
        return (0.5, 1.5, 5.0)[ResourceGovernor.level()]

    @staticmethod
    def sample_interval() -> float:
        return (CONFIG["WEBRTC_SAMPLE_INTERVAL_SEC"], 0.75, 1.5)[ResourceGovernor.level()]

    @staticmethod
    def yolo_result_ttl() -> float:
        return max(CONFIG["WEBRTC_YOLO_RESULT_TTL_SEC"], ResourceGovernor.pipeline_interval() + 1.0)

    @staticmethod
    def yolo_image_size() -> int:
        return (CONFIG["YOLO_IMAGE_SIZE"], 320, 256)[ResourceGovernor.level()]

    @staticmethod
    def recommended_token_budget() -> int:
        return (1024, 256, 128)[ResourceGovernor.level()]


def _allocated_cpu_cores() -> float:
    try:
        allowed = float(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        allowed = float(os.cpu_count() or 1)
    try:
        with open("/sys/fs/cgroup/cpu.max", encoding="utf-8") as cpu_max:
            quota, period = cpu_max.read().split()[:2]
        if quota != "max" and float(period) > 0:
            allowed = min(allowed, float(quota) / float(period))
    except (OSError, ValueError, IndexError):
        try:
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="utf-8") as f:
                quota = float(f.read().strip())
            with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="utf-8") as f:
                period = float(f.read().strip())
            if quota > 0 and period > 0:
                allowed = min(allowed, quota / period)
        except (OSError, ValueError):
            pass
    return max(0.1, allowed)


def _cgroup_memory_percent() -> float:
    candidates = (
        ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.max"),
        ("/sys/fs/cgroup/memory/memory.usage_in_bytes", "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    )
    for usage_path, limit_path in candidates:
        try:
            with open(usage_path, encoding="utf-8") as f:
                usage = float(f.read().strip())
            with open(limit_path, encoding="utf-8") as f:
                raw_limit = f.read().strip()
            if raw_limit == "max":
                continue
            limit = float(raw_limit)
            if 0 < limit < 1e17:
                return max(0.0, min(100.0, 100.0 * usage / limit))
        except (OSError, ValueError):
            continue
    return 0.0


def _resource_monitor_loop() -> None:
    process = psutil.Process(os.getpid())
    cores = _allocated_cpu_cores()
    last_time = time.monotonic()
    try:
        times = process.cpu_times()
        last_used = times.user + times.system
    except (psutil.Error, OSError):
        last_used = 0.0
    while True:
        try:
            host_cpu = float(psutil.cpu_percent(interval=1.0))
            now = time.monotonic()
            times = process.cpu_times()
            used = times.user + times.system
            elapsed = max(now - last_time, 0.001)
            proc_cpu = 100.0 * max(0.0, used - last_used) / (elapsed * cores)
            last_used, last_time = used, now
            ram = max(float(psutil.virtual_memory().percent), _cgroup_memory_percent())
            ResourceGovernor._publish_pressure(
                max(host_cpu, proc_cpu),
                ram,
                now,
                cpu_host=host_cpu,
                cpu_process=proc_cpu,
            )
        except Exception as exc:
            LOG.warning("Resource sampler failed: %s: %s", type(exc).__name__, exc)
            time.sleep(1.0)


@st.cache_resource(show_spinner=False)
def _shared_resource_monitor_state() -> Dict[str, Any]:
    return {
        "lock": threading.Lock(),
        "start_lock": threading.Lock(),
        "load": {
            "level": 0,
            "cpu": 0.0,
            "ram": 0.0,
            "updated_at": 0.0,
            "cpu_host": 0.0,
            "cpu_process": 0.0,
            "downshift_since": 0.0,
        },
        "thread": None,
    }


def start_resource_monitor() -> None:
    global RESOURCE_LOAD, RESOURCE_LOAD_LOCK

    shared = _shared_resource_monitor_state()
    RESOURCE_LOAD = shared["load"]
    RESOURCE_LOAD_LOCK = shared["lock"]

    with shared["start_lock"]:
        worker = shared["thread"]
        if worker is not None and worker.is_alive():
            return

        try:
            host_cpu = float(psutil.cpu_percent(interval=0.05))
            ram = max(float(psutil.virtual_memory().percent), _cgroup_memory_percent())
            ResourceGovernor._publish_pressure(
                host_cpu,
                ram,
                time.monotonic(),
                cpu_host=host_cpu,
                cpu_process=0.0,
            )
        except (psutil.Error, OSError, ValueError) as exc:
            LOG.warning("Initial resource reading failed: %s", exc)

        worker = threading.Thread(
            target=_resource_monitor_loop,
            daemon=True,
            name="cybervision-resource-governor",
        )
        shared["thread"] = worker
        worker.start()


def draw_browser_camera_hud(
    frame_bgr: np.ndarray,
    fps: float,
    yolo_detected: bool,
    inference_count: int,
    severity: str,
    throttle_level: int,
) -> np.ndarray:
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    severity = str(severity or "NORMAL").upper()
    if severity not in SEVERITY_STYLE:
        severity = "NORMAL"
    color = (
        (0, 0, 255)
        if severity == "CRITICAL"
        else (
            (0, 140, 255)
            if severity == "HIGH"
            else (0, 230, 255) if severity == "MEDIUM" else (0, 255, 0)
        )
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    lines = (
        ("CAM_01 [LIVE]", (0, 255, 0)),
        (f"FPS: {fps:.1f} | YOLO: {'DETECTED' if yolo_detected else 'CLEAR'}", (0, 255, 0)),
        (f"INF: {inference_count} | STATUS: {severity}", color),
    )

    step_y = 22
    start_y = 22
    for row, (message, text_color) in enumerate(lines):
        x, y = 10, start_y + row * step_y
        if y >= h:
            break
        font_scale = 0.48 if row == 0 else 0.50
        thickness = 1 if row == 0 else 2
        # Subtle dark outline for readability over bright camera backgrounds
        cv2.putText(frame_bgr, message, (x, y), font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(frame_bgr, message, (x, y), font, font_scale, text_color, thickness, cv2.LINE_AA)
    return frame_bgr

# =============================================================================
# BROWSER CAMERA (WEBRTC)
# =============================================================================
if WEBRTC_AVAILABLE:

    class BrowserCameraProcessor(VideoProcessorBase):
        def __init__(self, detector=None) -> None:
            self._lock = threading.Lock()
            self._detector = detector
            self._latest_frame: Optional[np.ndarray] = None
            self._last_frame_ts = 0.0
            self._last_sample_ts = 0.0
            self._last_sample_attempt_ts = 0.0
            self.frames_received = 0
            self._yolo_result: Optional[Dict[str, Any]] = None
            self._yolo_result_ts = 0.0
            self._yolo_busy = False
            self._last_yolo_start = 0.0
            self._fps = 0.0
            self._last_tick = 0.0
            self._ended = False
            self._analysis_severity = "NORMAL"
            self._inference_count = 0
            self._last_decode_error_log = 0.0
            self._last_render_error_log = 0.0

        def _yolo_worker(self, img: np.ndarray) -> None:
            result = None
            try:
                result = self._detector.detect(img)
            except Exception as exc:
                result = {**EMPTY_YOLO_RESULT, "error": str(exc)}
            finally:
                with self._lock:
                    if result is not None:
                        self._yolo_result = result
                        self._yolo_result_ts = time.monotonic()
                        self._inference_count += 1
                        if result.get("detected"):
                            self._analysis_severity = YOLOFireSmokeDetector.hazard_severity(result)
                    self._yolo_busy = False

        def set_analysis_severity(self, severity: str) -> None:
            with self._lock:
                self._analysis_severity = severity if severity in SEVERITY_STYLE else "NORMAL"

        def recv(self, frame):
            now = time.monotonic()
            throttle_level = ResourceGovernor.poll_runtime_pressure()
            sample_interval = ResourceGovernor.sample_interval()
            with self._lock:
                previous = self._last_tick
                self._last_tick = now
                self._last_frame_ts = now
                self.frames_received += 1
                self._ended = False
                if previous and now > previous:
                    instant_fps = min(120.0, 1.0 / (now - previous))
                    self._fps = instant_fps if not self._fps else (0.85 * self._fps + 0.15 * instant_fps)
                needs_sample = now - self._last_sample_attempt_ts >= sample_interval
                if needs_sample:
                    self._last_sample_attempt_ts = now
                recent = now - self._yolo_result_ts <= ResourceGovernor.yolo_result_ttl()
                yolo = self._yolo_result if recent else None
                hud_severity = self._analysis_severity
                inference_count = self._inference_count

            sample = None
            if needs_sample:
                try:
                    sample = frame.to_ndarray(format="bgr24")
                except Exception as exc:
                    sample = None
                    if now - self._last_decode_error_log >= 15.0:
                        LOG.warning("WebRTC sample decode error: %s: %s", type(exc).__name__, exc)
                        self._last_decode_error_log = now

            start_yolo = False
            if sample is not None:
                with self._lock:
                    self._latest_frame = sample
                    self._last_sample_ts = now
                    if (
                        throttle_level < 2
                        and self._detector is not None
                        and self._detector.available
                        and not self._yolo_busy
                        and now - self._last_yolo_start >= ResourceGovernor.yolo_interval()
                    ):
                        self._yolo_busy = True
                        self._last_yolo_start = now
                        start_yolo = True
                if start_yolo:
                    try:
                        threading.Thread(
                            target=self._yolo_worker,
                            args=(sample,),
                            daemon=True,
                            name="cybervision-yolo",
                        ).start()
                    except RuntimeError as exc:
                        with self._lock:
                            self._yolo_busy = False
                        LOG.warning("YOLO background thread unavailable: %s", exc)

            if throttle_level >= 2:
                return frame

            try:
                out = sample.copy() if sample is not None else frame.to_ndarray(format="bgr24")
                if yolo and yolo.get("detections"):
                    YOLOFireSmokeDetector.draw_boxes_in_place(out, yolo)
                grid_out = construct_3x3_grid({0: out})
                draw_browser_camera_hud(
                    grid_out[:120, :160],
                    self._fps,
                    bool(yolo and yolo.get("detected")),
                    inference_count,
                    hud_severity,
                    ResourceGovernor.level(),
                )
                new_frame = av.VideoFrame.from_ndarray(grid_out, format="bgr24")
                new_frame.pts = frame.pts
                new_frame.time_base = frame.time_base
                return new_frame
            except Exception as exc:
                if now - self._last_render_error_log >= 15.0:
                    LOG.warning("WebRTC HUD/box overlay error: %s: %s", type(exc).__name__, exc)
                    self._last_render_error_log = now
                return frame

        def snapshot(self):
            with self._lock:
                now = time.monotonic()
                if (
                    self._ended
                    or self._latest_frame is None
                    or now - self._last_sample_ts > CONFIG["WEBRTC_FRAME_MAX_AGE_SEC"]
                    or now - self._last_frame_ts > CONFIG["WEBRTC_FRAME_MAX_AGE_SEC"]
                ):
                    return None, None, 0.0
                fresh = now - self._yolo_result_ts <= ResourceGovernor.yolo_result_ttl()
                result = self._yolo_result if fresh else None
                return self._latest_frame.copy(), result, self._fps

        def health(self) -> Dict[str, Any]:
            with self._lock:
                return {
                    "frames_received": self.frames_received,
                    "age_sec": (time.monotonic() - self._last_frame_ts) if self._last_frame_ts else None,
                    "ended": self._ended,
                    "yolo_busy": self._yolo_busy,
                    "inference_count": self._inference_count,
                    "severity": self._analysis_severity,
                }

        def on_ended(self) -> None:
            with self._lock:
                self._ended = True
                self._latest_frame = None
                self._yolo_result = None
            LOG.info("WebRTC track ended after %s received frames", self.frames_received)

else:
    BrowserCameraProcessor = None


def _get_browser_processor():
    processor = (st.session_state.get("_cam_holder") or {}).get("proc")
    if processor is None:
        ctx = st.session_state.get("webrtc_ctx")
        processor = getattr(ctx, "video_processor", None)
    return processor


def _get_secret(name: str) -> Optional[str]:
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets.get(name)
    except Exception:
        return None


def _get_cloudflare_turn_credentials() -> Tuple[Optional[str], Optional[str]]:
    key_id = _get_secret("CLOUDFLARE_TURN_KEY_ID")
    api_token = _get_secret("CLOUDFLARE_TURN_KEY_API_TOKEN")
    return key_id, api_token


def _get_metered_credentials() -> Tuple[Optional[str], Optional[str]]:
    api_key = _get_secret("METERED_API_KEY")
    domain = _get_secret("METERED_DOMAIN")
    return api_key, domain


# =============================================================================
# GOOGLE CLOUD CREDENTIALS
# =============================================================================
def _normalize_service_account(info: dict) -> dict:
    result = dict(info)
    key = result.get("private_key")
    if isinstance(key, str):
        key = key.strip().replace("\\n", "\n")
        if "PASTE_YOUR_NEW_PRIVATE_KEY" in key or "REPLACE_WITH" in key:
            raise ValueError("private_key in secrets.toml still contains placeholder text")
        result["private_key"] = key
    return result


def _get_gcp_service_account_info() -> Optional[dict]:
    raw = _get_secret("GCP_SERVICE_ACCOUNT_JSON")
    if raw:
        try:
            value = json.loads(raw) if isinstance(raw, str) else dict(raw)
            if isinstance(value, dict):
                return _normalize_service_account(value)
        except (ValueError, TypeError) as exc:
            _update_cloud_status(
                False,
                f"GCP_SERVICE_ACCOUNT_JSON is not valid JSON/table: {type(exc).__name__}",
                service="storage",
            )
            return None
    try:
        for key in (
            "gcp_service_account",
            "GCP_SERVICE_ACCOUNT",
            "service_account",
            "google_service_account",
            "google_cloud_service_account",
            "gcp",
        ):
            if key in st.secrets:
                info = st.secrets[key]
                if isinstance(info, str):
                    info = json.loads(info)
                return _normalize_service_account(dict(info))
        if "private_key" in st.secrets and "client_email" in st.secrets:
            return _normalize_service_account(dict(st.secrets))
    except Exception as exc:
        _update_cloud_status(
            False,
            f"Cannot parse GCP service account section: {type(exc).__name__}: {exc}",
            service="storage",
        )
        return None

    local_key_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "service_account.json")
    if os.path.isfile(local_key_path):
        try:
            with open(local_key_path, encoding="utf-8") as keyfile:
                return _normalize_service_account(json.load(keyfile))
        except Exception as exc:
            _update_cloud_status(
                False,
                f"Cannot read local service account file: {type(exc).__name__}: {exc}",
                service="storage",
            )
    return None


def get_gcp_clients() -> Tuple[Optional[Any], Optional[Any]]:
    gcs, _ = get_cloud_runtime_clients()
    if gcs is not None:
        return gcs, None
    if not GCS_AVAILABLE:
        _update_cloud_status(False, "google-cloud-storage is not installed", service="storage")
        return None, None

    try:
        info = _get_gcp_service_account_info()
        if not info:
            raise RuntimeError("No [gcp_service_account] found in Streamlit secrets")
        if not GOOGLE_AUTH_AVAILABLE:
            raise RuntimeError("google-auth is not installed")
        required = ("project_id", "client_email", "private_key", "token_uri")
        missing = [key for key in required if not info.get(key)]
        if missing:
            raise ValueError("Service account is missing: " + ", ".join(missing))
        credentials = gcp_service_account.Credentials.from_service_account_info(info)
        project = str(_get_secret("GCP_PROJECT_ID") or info["project_id"]).strip()
        client = storage.Client(credentials=credentials, project=project)
        with CLOUD_CLIENTS_LOCK:
            CLOUD_CLIENTS["storage"] = client
            CLOUD_CLIENTS["firestore"] = None
        _update_cloud_status(
            True,
            f"Cloud Storage client initialized for project {project}",
            service="storage",
        )
        return client, None
    except Exception as exc:
        _update_cloud_status(
            False,
            f"Google Cloud Storage initialization: {type(exc).__name__}: {exc}",
            service="storage",
        )
        return None, None


def get_cloud_bucket_name() -> str:
    return str(CONFIG["GCP_BUCKET"]).strip()


def configure_cloud_from_secrets() -> None:
    bucket = _get_secret("GCP_BUCKET") or _get_secret("GCS_BUCKET")
    if not bucket:
        try:
            for table_name in ("gcp_service_account", "GCP_SERVICE_ACCOUNT", "gcp"):
                table = st.secrets.get(table_name)
                if table:
                    bucket = table.get("bucket") or table.get("gcp_bucket")
                    if bucket:
                        break
        except Exception:
            pass
    if bucket:
        CONFIG["GCP_BUCKET"] = str(bucket).strip()


STUN_ONLY_ICE_SERVERS = [{"urls": ["stun:stun.l.google.com:19302"]}]
ICE_SERVER_DIAGNOSTICS: Dict[str, str] = {"tier": "unknown", "detail": ""}


def _fetch_cloudflare_ice_servers(key_id: str, api_token: str) -> Optional[list]:
    if not REQUESTS_AVAILABLE:
        ICE_SERVER_DIAGNOSTICS["detail"] = "`requests` package is not installed/importable."
        return None
    try:
        resp = requests.post(
            f"https://rtc.live.cloudflare.com/v1/turn/keys/{key_id}/credentials/generate-ice-servers",
            headers={
                "Authorization": f"Bearer {api_token}",
                "Content-Type": "application/json",
            },
            json={"ttl": 86400},
            timeout=3,
        )
        resp.raise_for_status()
        payload = resp.json()
        ice_servers = payload.get("iceServers") if isinstance(payload, dict) else payload
        if isinstance(ice_servers, dict):
            ice_servers = [ice_servers]
        ice_servers = ice_servers or []

        port_53_pattern = re.compile(r":53(?:\?|$)")
        filtered = []
        for server in ice_servers:
            urls = server.get("urls", [])
            if isinstance(urls, str):
                urls = [urls]
            urls = [u for u in urls if not port_53_pattern.search(u)]
            if urls:
                item = dict(server)
                item["urls"] = urls
                filtered.append(item)
        if not filtered:
            ICE_SERVER_DIAGNOSTICS["detail"] = (
                "Cloudflare returned iceServers but every entry was filtered out."
            )
            return None
        return filtered
    except Exception as exc:
        ICE_SERVER_DIAGNOSTICS["detail"] = f"Cloudflare TURN request failed: {exc}"
        return None


def _fetch_metered_ice_servers(api_key: str, domain: str) -> Optional[list]:
    if not REQUESTS_AVAILABLE:
        ICE_SERVER_DIAGNOSTICS["detail"] = "`requests` package is not installed/importable."
        return None
    try:
        resp = requests.get(
            f"https://{domain}/api/v1/turn/credentials",
            params={"apiKey": api_key},
            timeout=3,
        )
        resp.raise_for_status()
        ice_servers = resp.json()
        return ice_servers or None
    except Exception as exc:
        ICE_SERVER_DIAGNOSTICS["detail"] = f"Metered TURN request failed: {exc}"
        return None


@st.cache_data(ttl=3000, show_spinner=False)
def _cached_ice_servers(
    cf_key_id: Optional[str],
    cf_api_token: Optional[str],
    metered_key: Optional[str],
    metered_domain: Optional[str],
) -> Tuple[list, str, str]:
    if cf_key_id and cf_api_token:
        servers = _fetch_cloudflare_ice_servers(cf_key_id, cf_api_token)
        if servers:
            return servers, "cloudflare", "TURN credentials minted OK."
    if metered_key and metered_domain:
        servers = _fetch_metered_ice_servers(metered_key, metered_domain)
        if servers:
            return servers, "metered", "TURN credentials fetched OK."
    return STUN_ONLY_ICE_SERVERS, "stun-only", "Using STUN fallback."


def get_ice_servers() -> list:
    cf_key_id, cf_api_token = _get_cloudflare_turn_credentials()
    metered_key, metered_domain = _get_metered_credentials()
    servers, tier, detail = _cached_ice_servers(cf_key_id, cf_api_token, metered_key, metered_domain)
    ICE_SERVER_DIAGNOSTICS.update(tier=tier, detail=detail)
    return servers


def _describe_ice_servers(ice_servers: list) -> str:
    urls: list = []
    has_turn_credential = False
    for server in ice_servers:
        server_urls = server.get("urls", [])
        if isinstance(server_urls, str):
            server_urls = [server_urls]
        urls.extend(server_urls)
        if server.get("credential"):
            has_turn_credential = True

    if any("cloudflare.com" in u for u in urls) and has_turn_credential:
        return ":material/check_circle: Browser camera relay: Cloudflare TURN configured."
    if has_turn_credential:
        return ":material/check_circle: Browser camera relay: TURN relay configured."
    return ":material/info: Browser camera relay: STUN only (may fail behind strict networks)."


def render_browser_camera_widget() -> None:
    if not WEBRTC_AVAILABLE:
        st.error(
            "Browser camera mode requires the `streamlit-webrtc` and `av` packages, "
            "which are listed in requirements.txt but failed to import. Check the "
            "deployment logs — this is usually a missing system library (see "
            "packages.txt: libavformat-dev, libavdevice-dev, libgl1)."
        )
        return

    ice_servers = get_ice_servers()
    holder = st.session_state.setdefault("_cam_holder", {})

    detector = st.session_state.get("yolo_detector")
    if detector is None:
        detector = YOLOFireSmokeDetector()
        st.session_state.yolo_detector = detector

    def _processor_factory():
        proc = BrowserCameraProcessor(detector)
        holder["proc"] = proc
        return proc

    with st.container(key="webrtc_transport"):
        ctx = webrtc_streamer(
            key=f"cybervision-browser-camera-v3-{st.session_state.get('webrtc_connection_id', 0)}",
            mode=WebRtcMode.SENDRECV,
            desired_playing_state=True,
            rtc_configuration={"iceServers": ice_servers},
            media_stream_constraints={
                "video": {
                    "width": {"ideal": 320, "max": 320},
                    "height": {"ideal": 240, "max": 240},
                    "frameRate": {"ideal": 15, "max": 15},
                },
                "audio": False,
            },
            video_processor_factory=_processor_factory,
            video_html_attrs={
                "autoPlay": True,
                "controls": False,
                "muted": True,
                "playsInline": True,
                "style": {
                    "width": "100%",
                    "maxWidth": "100%",
                    "borderRadius": "14px",
                },
            },
            async_processing=True,
        )

    st.session_state.webrtc_ctx = ctx

    state = getattr(ctx, "state", None)
    playing = bool(state is not None and getattr(state, "playing", False))
    ice_note = _describe_ice_servers(ice_servers)

    if ice_note.startswith(":material/info:") and not playing:
        st.warning(
            "No TURN relay is configured, so a hosted app usually cannot connect to your "
            "browser camera. Add CLOUDFLARE_TURN_KEY_ID + CLOUDFLARE_TURN_KEY_API_TOKEN "
            "(or METERED_API_KEY + METERED_DOMAIN) to your Streamlit secrets and reboot the app.",
            icon=":material/warning:",
        )


# =============================================================================
# LOCAL CAMERA HANDLING & 8x8 MATRIX
# =============================================================================
@st.cache_resource(show_spinner=False)
def _get_camera_read_executor(n_workers: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=max(1, n_workers))


@st.cache_resource(show_spinner=False)
def get_camera_caps() -> Dict[int, cv2.VideoCapture]:
    caps = {}

    def _init_cam(args):
        idx, src = args
        cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(src)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(src)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return idx, cap
        cap.release()
        return idx, None

    with ThreadPoolExecutor(max_workers=len(CONFIG["CAMERA_SOURCES"])) as executor:
        results = executor.map(_init_cam, enumerate(CONFIG["CAMERA_SOURCES"]))
        for idx, cap in results:
            if cap is not None:
                caps[idx] = cap
    return caps


def release_camera() -> None:
    if st.session_state.get("use_webrtc"):
        return
    try:
        caps = get_camera_caps()
        for cap in caps.values():
            if cap and cap.isOpened():
                cap.release()
        get_camera_caps.clear()
    except Exception:
        pass


def create_blank_tile(width: int = 160, height: int = 120, label: str = "NO CAMERA DETECTED") -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.27 if width <= 180 else 0.45
    text_size = cv2.getTextSize(label, font, font_scale, 1)[0]
    text_x = max(2, (width - text_size[0]) // 2)
    text_y = (height + text_size[1]) // 2

    cv2.putText(frame, label, (text_x, text_y), font, font_scale, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (0, 0), (width - 1, height - 1), (40, 40, 40), 1)
    return frame


_BLANK_TILE_CACHE: Dict[Tuple[int, int, str], np.ndarray] = {}


def get_cached_blank_tile(width: int, height: int, label: str) -> np.ndarray:
    key = (width, height, label)
    tile = _BLANK_TILE_CACHE.get(key)
    if tile is None:
        tile = create_blank_tile(width, height, label)
        _BLANK_TILE_CACHE[key] = tile
    return tile.copy()


def construct_3x3_grid(active_frames: Dict[int, np.ndarray], tile_w: int = 320, tile_h: int = 240) -> np.ndarray:
    rows = []
    for r in range(3):
        row_tiles = []
        for c in range(3):
            idx = r * 3 + c
            cam_key = f"CAM_{idx + 1:02d}"
            if idx in active_frames and active_frames[idx] is not None:
                tile = cv2.resize(active_frames[idx], (tile_w, tile_h))
                if idx != 0:
                    cv2.putText(
                        tile,
                        f"{cam_key} [LIVE]",
                        (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )
                cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), (0, 255, 0), 2)
            else:
                tile = get_cached_blank_tile(tile_w, tile_h, f"{cam_key}: NO CAMERA DETECTED")
            row_tiles.append(tile)
        rows.append(np.hstack(row_tiles))
    return np.vstack(rows)


class VideoCaptureManager:
    @staticmethod
    def capture_local_frames() -> Tuple[Dict[int, np.ndarray], Optional[np.ndarray]]:
        caps = get_camera_caps()
        active_frames = {}
        primary_frame = None

        if not caps:
            st.session_state.last_error = "NO CAMERA DETECTED"
            return {}, None

        def _read_cam(item):
            idx, cap = item
            if cap and cap.isOpened():
                cap.grab()
                ret, frame = cap.retrieve()
                if ret and frame is not None:
                    return idx, frame
            return idx, None

        if len(caps) == 1:
            results = [_read_cam(item) for item in caps.items()]
        else:
            executor = _get_camera_read_executor(len(caps))
            results = list(executor.map(_read_cam, caps.items()))

        for idx, frame in results:
            if frame is not None:
                active_frames[idx] = frame
                if primary_frame is None:
                    primary_frame = cv2.resize(frame, (CONFIG["FRAME_WIDTH"], CONFIG["FRAME_HEIGHT"]))

        return active_frames, primary_frame

    @staticmethod
    def placeholder_frame(message: str, subtext: str = "") -> np.ndarray:
        frame = np.zeros((CONFIG["FRAME_HEIGHT"], CONFIG["FRAME_WIDTH"], 3), dtype=np.uint8)
        frame[:] = (22, 28, 55)

        cv2.putText(frame, message, (55, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 170), 2)

        if subtext:
            cv2.putText(frame, subtext, (55, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)

        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


# =============================================================================
# IMAGE ENCODING
# =============================================================================
def frame_to_base64_jpeg(frame: np.ndarray) -> str:
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), CONFIG["JPEG_QUALITY"]]
    ok, buffer = cv2.imencode(".jpg", frame, encode_param)

    if not ok:
        raise ValueError("Failed to encode frame.")

    return base64.b64encode(buffer).decode("utf-8")


# =============================================================================
# YOLO FIRE & SMOKE DETECTION
# =============================================================================
def get_yolo_debug_info() -> Dict[str, Any]:
    model_path = CONFIG["YOLO_MODEL_PATH"]
    model_dir = os.path.dirname(model_path)

    try:
        dir_listing = os.listdir(model_dir) if os.path.isdir(model_dir) else []
    except Exception as exc:
        dir_listing = [f"<could not list directory: {exc}>"]

    info = {
        "YOLO_AVAILABLE (ultralytics imported)": YOLO_AVAILABLE,
        "ultralytics import error": YOLO_IMPORT_ERROR or "(none)",
        "cwd": os.getcwd(),
        "expected model path": model_path,
        "os.path.exists(model_path)": os.path.exists(model_path),
        "os.path.isfile(model_path)": os.path.isfile(model_path),
        "files in that directory": dir_listing,
        "load_yolo_model() result": None,
        "load exception": "(not attempted)",
    }

    if YOLO_AVAILABLE and os.path.exists(model_path):
        try:
            model = load_yolo_model()
            info["load_yolo_model() result"] = "loaded OK" if model is not None else "returned None"
            info["load exception"] = _yolo_state()["error"] or "(none)"
        except Exception as exc:
            info["load_yolo_model() result"] = "raised an exception"
            info["load exception"] = f"{type(exc).__name__}: {exc}"

    return info


@st.cache_resource(show_spinner=False)
def _yolo_state() -> Dict[str, Any]:
    return {"error": ""}


@st.cache_resource(show_spinner=False)
def load_yolo_model():
    state = _yolo_state()

    if not YOLO_AVAILABLE:
        state["error"] = (
            "The 'ultralytics' package failed to import"
            + (f" ({YOLO_IMPORT_ERROR})" if YOLO_IMPORT_ERROR else "")
            + ". Check it's in requirements.txt and installed in this environment."
        )
        return None

    model_path = CONFIG["YOLO_MODEL_PATH"]
    if not os.path.exists(model_path):
        state["error"] = f"YOLO model file not found at: {model_path}"
        return None

    try:
        try:
            import torch

            torch.set_num_threads(int(CONFIG["YOLO_CPU_THREADS"]))
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        except Exception as thread_exc:
            LOG.debug("Optional torch CPU thread limit unavailable: %s", thread_exc)
        model = YOLO(model_path)
        # Warm up model graph so first live frame has zero inference stall
        try:
            dummy = np.zeros((CONFIG["YOLO_IMAGE_SIZE"], CONFIG["YOLO_IMAGE_SIZE"], 3), dtype=np.uint8)
            model(dummy, imgsz=CONFIG["YOLO_IMAGE_SIZE"], conf=CONFIG["YOLO_CONFIDENCE"], verbose=False, device="cpu")
        except Exception:
            pass
        state["error"] = ""
        return model
    except Exception as exc:
        state["error"] = f"{type(exc).__name__}: {exc}"
        LOG.exception("Failed to load YOLO model")
        return None


def get_yolo_load_error() -> str:
    load_yolo_model()
    return _yolo_state()["error"]


def is_yolo_model_available() -> bool:
    if not YOLO_AVAILABLE:
        return False
    model_path = CONFIG["YOLO_MODEL_PATH"]
    if not os.path.isfile(model_path):
        return False
    return load_yolo_model() is not None


class YOLOFireSmokeDetector:
    def __init__(self) -> None:
        self.model = load_yolo_model()

    @property
    def available(self) -> bool:
        return self.model is not None

    def detect(self, frame: np.ndarray) -> Dict[str, Any]:
        empty = {
            "detected": False,
            "detections": [],
            "highest_confidence": 0.0,
            "classes": [],
            "annotated_frame": frame,
        }

        if frame is None or self.model is None:
            return empty

        try:
            try:
                import torch

                ctx = torch.inference_mode()
            except Exception:
                ctx = nullcontext()

            with YOLO_INFERENCE_LOCK, ctx:
                results = self.model(
                    frame,
                    imgsz=ResourceGovernor.yolo_image_size(),
                    conf=CONFIG["YOLO_CONFIDENCE"],
                    verbose=False,
                    device="cpu",
                )

            if not results:
                return empty

            result = results[0]
            detections = []
            names = result.names if hasattr(result, "names") else self.model.names

            if result.boxes is not None:
                for box in result.boxes:
                    cls_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())

                    if isinstance(names, dict):
                        class_name = str(names.get(cls_id, cls_id)).lower()
                    else:
                        class_name = str(names[cls_id]).lower()

                    if "fire" in class_name:
                        threshold = CONFIG["YOLO_FIRE_CONFIDENCE"]
                    elif "smoke" in class_name:
                        threshold = CONFIG["YOLO_SMOKE_CONFIDENCE"]
                    else:
                        continue
                    if confidence < threshold:
                        continue
                    xyxy = box.xyxy[0].tolist()
                    detections.append(
                        {
                            "class": class_name,
                            "confidence": confidence,
                            "box": [int(v) for v in xyxy],
                        }
                    )

            return {
                "detected": bool(detections),
                "detections": detections,
                "highest_confidence": max(d["confidence"] for d in detections) if detections else 0.0,
                "classes": sorted(set(d["class"] for d in detections)),
                "annotated_frame": frame,
            }

        except Exception as exc:
            empty["error"] = f"YOLO detection issue: {exc}"
            return empty

    def _async_worker(self, frame: np.ndarray) -> None:
        result = self.detect(frame)
        YOLO_RESULT_QUEUE.put(result)

    def trigger_async_detect(self, frame: np.ndarray) -> None:
        if st.session_state.get("yolo_detection_in_progress", False):
            return
        st.session_state.yolo_detection_in_progress = True
        thread = threading.Thread(
            target=self._async_worker,
            args=(frame.copy(),),
            daemon=True,
        )
        thread.start()

    @staticmethod
    def drain_worker_queue() -> None:
        while not YOLO_RESULT_QUEUE.empty():
            try:
                result = YOLO_RESULT_QUEUE.get_nowait()
            except queue.Empty:
                break
            st.session_state.yolo_detection_in_progress = False
            st.session_state.yolo_detection = result
            st.session_state.inference_count += 1
            err = result.get("error")
            if err:
                st.session_state.last_error = err

    @staticmethod
    def draw_boxes_on_frame(frame: np.ndarray, yolo_result: Dict[str, Any]) -> np.ndarray:
        if not yolo_result or not yolo_result.get("detections"):
            return frame
        return YOLOFireSmokeDetector.draw_boxes_in_place(frame.copy(), yolo_result)

    @staticmethod
    def draw_boxes_in_place(annotated: np.ndarray, yolo_result: Dict[str, Any]) -> np.ndarray:
        if not yolo_result or not yolo_result.get("detections"):
            return annotated
        for det in yolo_result["detections"]:
            x1, y1, x2, y2 = det["box"]
            label = f"{det['class']} {det['confidence']:.0%}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(y1 - 8, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )
        return annotated

    @staticmethod
    def hazard_severity(yolo_result: Dict[str, Any]) -> str:
        if not yolo_result.get("detected"):
            return "NORMAL"

        highest = "NORMAL"
        for detection in yolo_result.get("detections", []):
            class_name = detection["class"].lower()
            confidence = detection["confidence"]

            if "fire" in class_name:
                candidate = "CRITICAL" if confidence >= 0.40 else "HIGH"
            elif "smoke" in class_name:
                candidate = "HIGH" if confidence >= 0.25 else "MEDIUM"
            else:
                continue

            if SEVERITY_STYLE[candidate]["score"] > SEVERITY_STYLE[highest]["score"]:
                highest = candidate

        return highest


# =============================================================================
# VISUAL FALLBACK DETECTION (HIGH SENSITIVITY)
# =============================================================================
class VisualFireSmokeDetector:
    @staticmethod
    def detect(frame: np.ndarray, previous_frame: Optional[np.ndarray] = None) -> Dict[str, Any]:
        if frame is None or frame.size == 0:
            return {
                "visual_severity": "NORMAL",
                "visual_keyword": "",
                "fire_ratio": 0.0,
                "smoke_ratio": 0.0,
                "smoke_motion_ratio": 0.0,
            }

        bgr = frame
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)

        b, g, r = cv2.split(bgr)
        h, s, v = cv2.split(hsv)

        lower_skin = np.array([0, 133, 77], dtype=np.uint8)
        upper_skin = np.array([255, 173, 127], dtype=np.uint8)
        skin_mask = cv2.inRange(ycrcb, lower_skin, upper_skin)

        red_or_orange_hue = (h <= 22) | (h >= 168)
        bright_saturated = (s >= 115) & (v >= 160)
        rgb_dominance = (r > 155) & (r > g * 1.15) & (r > b * 1.50) & (g > 40)
        non_skin = skin_mask == 0

        fire_pixels = red_or_orange_hue & bright_saturated & rgb_dominance & non_skin
        fire_mask = fire_pixels.astype(np.uint8) * 255

        kernel = np.ones((3, 3), np.uint8)
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_OPEN, kernel)
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_DILATE, kernel)

        low_saturation = s < 75
        mid_brightness = (v > 65) & (v < 245)
        gray_dominance = (np.abs(r.astype(np.int16) - g.astype(np.int16)) < 32) & (
            np.abs(g.astype(np.int16) - b.astype(np.int16)) < 32
        )

        # Require soft spatial texture as well as a grey appearance. This
        # rejects flat walls, blank backgrounds and large uniform grey objects.
        gray_float = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        local_mean = cv2.GaussianBlur(gray_float, (9, 9), 0)
        local_sq_mean = cv2.GaussianBlur(gray_float * gray_float, (9, 9), 0)
        local_std = np.sqrt(np.maximum(local_sq_mean - local_mean * local_mean, 0.0))
        smoke_texture = local_std >= 2.5
        smoke_pixels = low_saturation & mid_brightness & gray_dominance & smoke_texture
        smoke_mask = smoke_pixels.astype(np.uint8) * 255
        smoke_motion_ratio = 0.0
        if previous_frame is not None and previous_frame.shape == frame.shape:
            diff = cv2.absdiff(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY),
            )
            moving_smoke = (diff > 6) & smoke_pixels
            smoke_motion_ratio = float(np.count_nonzero(moving_smoke)) / max(1, frame.shape[0] * frame.shape[1])

        total_pixels = frame.shape[0] * frame.shape[1]
        fire_ratio = float(cv2.countNonZero(fire_mask)) / total_pixels
        smoke_ratio = float(cv2.countNonZero(smoke_mask)) / total_pixels

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(fire_mask, connectivity=8)

        largest_fire_area = 0
        if num_labels > 1:
            largest_fire_area = int(stats[1:, cv2.CC_STAT_AREA].max())

        largest_fire_ratio = largest_fire_area / total_pixels
        keyword = ""

        if fire_ratio >= 0.025 and largest_fire_ratio >= 0.015:
            severity = "CRITICAL"
            keyword = "visual_fire_critical"
        elif fire_ratio >= 0.008 and largest_fire_ratio >= 0.005:
            severity = "HIGH"
            keyword = "visual_fire_high"
        elif fire_ratio >= 0.002:
            severity = "MEDIUM"
            keyword = "visual_fire_medium"
        # Grey/low-saturation surfaces are common in ordinary scenes. A smoke
        # candidate must occupy a meaningful area AND show temporal movement.
        # A first frame (no previous frame) therefore cannot trigger smoke.
        smoke_motion_fraction = smoke_motion_ratio / max(smoke_ratio, 1e-6)
        smoke_motion_ok = (
            previous_frame is not None
            and smoke_motion_ratio >= CONFIG["VISUAL_SMOKE_MOTION_MIN_RATIO"]
            and 0.01 <= smoke_motion_fraction <= 0.75
        )
        if smoke_motion_ok and smoke_ratio >= 0.20:
            severity = "CRITICAL"
            keyword = "visual_smoke_critical"
        elif smoke_motion_ok and smoke_ratio >= 0.08:
            severity = "HIGH"
            keyword = "visual_smoke_high"
        elif smoke_motion_ok and smoke_ratio >= CONFIG["VISUAL_SMOKE_MIN_RATIO"]:
            severity = "MEDIUM"
            keyword = "visual_smoke_medium"
        else:
            severity = "NORMAL"
            keyword = ""

        return {
            "visual_severity": severity,
            "visual_keyword": keyword,
            "fire_ratio": fire_ratio,
            "smoke_ratio": smoke_ratio,
            "smoke_motion_ratio": smoke_motion_ratio,
        }


# =============================================================================
# OLLAMA VLM INFERENCE
# =============================================================================
class VLMInference:
    @staticmethod
    def _async_worker(frame: np.ndarray, token_budget: int, host: Optional[str]) -> None:
        try:
            image_b64 = frame_to_base64_jpeg(frame)
            client = ollama.Client(host=host) if host else ollama.Client()
            response = client.chat(
                model=CONFIG["VLM_MODEL"],
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Analyze this camera frame for fire and smoke only. "
                            "Return exactly one category: NORMAL, MEDIUM, HIGH, or CRITICAL. "
                            "Use NORMAL when there is no visible fire or smoke. "
                            "Use MEDIUM only for light smoke or unclear early warning. "
                            "Use HIGH for visible flame, burning object, or clear smoke. "
                            "Use CRITICAL only for active fire, heavy smoke, visible flames, explosion, or immediate danger. "
                            "Do not classify people, skin, red clothing, walls, posters, or warm lighting as fire. "
                            "Start with the category, then one short reason."
                        ),
                        "images": [image_b64],
                    }
                ],
                options={
                    "num_ctx": token_budget,
                    "num_predict": 80,
                    "temperature": 0.0,
                },
            )

            text = response.get("message", {}).get("content", "").strip()
            if text:
                VLM_RESULT_QUEUE.put({"success": True, "text": text, "error": ""})
            else:
                VLM_RESULT_QUEUE.put({"success": False, "text": "", "error": "Ollama returned empty response."})
        except Exception as exc:
            VLM_RESULT_QUEUE.put({"success": False, "text": "", "error": f"Ollama backend issue: {exc}"})

    @staticmethod
    def trigger_async_inference(frame: np.ndarray) -> None:
        if not OLLAMA_AVAILABLE:
            st.session_state.last_error = "Ollama Python package is not installed."
            return

        if st.session_state.get("vlm_in_progress", False):
            return

        host = _get_secret("OLLAMA_HOST")
        if is_cloud_environment() and not host:
            return

        st.session_state.vlm_in_progress = True
        token_budget = ResourceGovernor.recommended_token_budget()
        thread = threading.Thread(
            target=VLMInference._async_worker,
            args=(frame.copy(), token_budget, host),
            daemon=True,
        )
        thread.start()

    @staticmethod
    def drain_worker_queue() -> None:
        while not VLM_RESULT_QUEUE.empty():
            try:
                res = VLM_RESULT_QUEUE.get_nowait()
                st.session_state.vlm_in_progress = False
                if res["success"]:
                    st.session_state.latest_vlm_text = res["text"]
                    st.session_state.inference_count += 1
                    st.session_state.last_error = ""
                else:
                    st.session_state.last_error = res["error"]
            except queue.Empty:
                break


# =============================================================================
# YARA VERIFICATION
# =============================================================================
@st.cache_resource(show_spinner=False)
def compile_yara_rules():
    if not YARA_AVAILABLE:
        return None

    if not os.path.exists(CONFIG["YARA_RULE_PATH"]):
        return None

    return yara.compile(filepath=CONFIG["YARA_RULE_PATH"])


class YARAVerifier:
    @staticmethod
    def verify(vlm_text: str, visual_result: Dict[str, Any]) -> Dict[str, Any]:
        yara_severity = "NORMAL"
        matched_rule = "no_yara_match"
        matched_source = "YARA_TEXT"

        if YARA_AVAILABLE and vlm_text:
            try:
                rules = compile_yara_rules()
                matches = rules.match(data=vlm_text.encode("utf-8", errors="ignore")) if rules else []

                if matches:
                    highest_score = -1
                    for match in matches:
                        severity = match.meta.get("severity", "NORMAL")
                        score = SEVERITY_STYLE.get(severity, SEVERITY_STYLE["NORMAL"])["score"]

                        if score > highest_score:
                            highest_score = score
                            yara_severity = severity
                            matched_rule = match.rule

            except Exception:
                yara_severity = "NORMAL"
                matched_rule = "yara_verification_unavailable"
        else:
            matched_rule = "yara_not_installed" if not YARA_AVAILABLE else "no_vlm_text"

        visual_severity = visual_result.get("visual_severity", "NORMAL")
        yara_score = SEVERITY_STYLE[yara_severity]["score"]
        visual_score = SEVERITY_STYLE[visual_severity]["score"]

        if visual_score > yara_score:
            final_severity = visual_severity
            matched_source = "OPENCV_VISUAL_FALLBACK"
            matched_keyword = visual_result.get("visual_keyword", "visual_detection")
        else:
            final_severity = yara_severity
            matched_keyword = matched_rule

        is_hazard = final_severity != "NORMAL"
        confidence = {
            "NORMAL": 0.10,
            "MEDIUM": 0.68,
            "HIGH": 0.85,
            "CRITICAL": 0.94,
        }[final_severity]

        return {
            "severity": final_severity,
            "is_hazard": is_hazard,
            "confidence": confidence,
            "matched_keyword": matched_keyword,
            "matched_source": matched_source,
            "yara_severity": yara_severity,
            "visual_severity": visual_severity,
            "visual_keyword": visual_result.get("visual_keyword", ""),
            "fire_ratio": visual_result.get("fire_ratio", 0.0),
            "smoke_ratio": visual_result.get("smoke_ratio", 0.0),
            "smoke_motion_ratio": visual_result.get("smoke_motion_ratio", 0.0),
            "yara_available": YARA_AVAILABLE,
        }


# =============================================================================
# GOOGLE CLOUD FORENSIC BACKUP & LOCAL BUFFER
# =============================================================================
def _save_local_archive_and_queue(frame: np.ndarray, alert: Dict[str, Any]) -> Tuple[bool, str, str]:
    pending_dir = CONFIG["PENDING_UPLOADS_DIR"]
    archive_dir = CONFIG["LOCAL_ARCHIVE_DIR"]
    try:
        os.makedirs(pending_dir, exist_ok=True)
        os.makedirs(archive_dir, exist_ok=True)
        event_uuid = str(alert["event_id"])
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise ValueError("OpenCV JPEG encoding failed")

        jpg_bytes = buffer.tobytes()
        json_text = json.dumps(alert, ensure_ascii=False, default=str, indent=2)

        archive_img = os.path.join(archive_dir, f"{event_uuid}.jpg")
        archive_json = os.path.join(archive_dir, f"{event_uuid}.json")
        with open(archive_img + ".tmp", "wb") as f:
            f.write(jpg_bytes)
        os.replace(archive_img + ".tmp", archive_img)
        with open(archive_json + ".tmp", "w", encoding="utf-8") as f:
            f.write(json_text)
        os.replace(archive_json + ".tmp", archive_json)

        image_path = os.path.join(pending_dir, f"{event_uuid}.jpg")
        meta_path = os.path.join(pending_dir, f"{event_uuid}.json")
        with open(image_path + ".tmp", "wb") as f:
            f.write(jpg_bytes)
        os.replace(image_path + ".tmp", image_path)
        with open(meta_path + ".tmp", "w", encoding="utf-8") as f:
            f.write(json_text)
        os.replace(meta_path + ".tmp", meta_path)

        return True, archive_img, archive_json
    except Exception as exc:
        _update_cloud_status(False, f"Local backup write: {type(exc).__name__}: {exc}")
        return False, "", ""


def flush_pending_cloud_uploads(client=None) -> None:
    if not GCP_AVAILABLE:
        return
    pending_dir = CONFIG["PENDING_UPLOADS_DIR"]
    if not os.path.isdir(pending_dir):
        return
    if client is None:
        client, _ = get_cloud_runtime_clients()
    if client is None:
        _update_cloud_status(False, "Cloud Storage client not initialized", service="storage")
        return
    bucket_name = get_cloud_bucket_name()
    bucket = client.bucket(bucket_name)
    for filename in sorted(os.listdir(pending_dir)):
        if not filename.endswith(".jpg"):
            continue
        event_uuid = filename[:-4]
        image_path = os.path.join(pending_dir, filename)
        meta_path = os.path.join(pending_dir, event_uuid + ".json")
        if not os.path.isfile(meta_path):
            continue
        try:
            with open(image_path, "rb") as f:
                image_bytes = f.read()
            with open(meta_path, "rb") as f:
                meta_bytes = f.read()
            bucket.blob(f"cybervision_alerts/{event_uuid}.jpg").upload_from_string(
                image_bytes,
                content_type="image/jpeg",
                timeout=CONFIG["CLOUD_WRITE_TIMEOUT_SEC"],
            )
            bucket.blob(f"cybervision_alerts/{event_uuid}.json").upload_from_string(
                meta_bytes,
                content_type="application/json",
                timeout=CONFIG["CLOUD_WRITE_TIMEOUT_SEC"],
            )
            init_db()
            with sqlite3.connect(CONFIG["DB_FILE"], timeout=15) as conn:
                conn.execute("PRAGMA busy_timeout=15000")
                conn.execute("UPDATE hazard_history SET storage_synced=1 WHERE event_uuid=?", (event_uuid,))
                conn.execute("DELETE FROM pending_events WHERE event_uuid=?", (event_uuid,))
            os.remove(image_path)
            os.remove(meta_path)
            _update_cloud_status(True, f"Uploaded image & JSON to '{bucket_name}'", service="storage")
        except Exception as exc:
            _update_cloud_status(
                False,
                f"Cloud Storage ({bucket_name}): {type(exc).__name__}: {exc}",
                service="storage",
            )
            break


def upload_to_google_cloud_async(frame: np.ndarray, alert: Dict[str, Any], cloud_sync_enabled: bool) -> bool:
    event_uuid = uuid.uuid4().hex
    event = {**alert, "event_id": event_uuid, "camera_id": "CAM_01"}

    ok, archive_img, archive_json = _save_local_archive_and_queue(frame, event)
    if not ok:
        return False

    try:
        save_event_locally(
            time.time(),
            event.get("severity", "UNKNOWN"),
            event.get("description", ""),
            event_uuid=event_uuid,
            cloud_enabled=True,
            local_image_path=archive_img,
            local_json_path=archive_json,
        )
    except Exception as exc:
        _update_cloud_status(False, f"SQLite event queue: {type(exc).__name__}: {exc}")
        return False

    gcs, _ = get_cloud_runtime_clients()
    if gcs is None:
        gcs, _ = get_gcp_clients()
    if gcs is not None:
        threading.Thread(target=sync_cloud_once, daemon=True, name="cybervision-upload").start()
    return True


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def determine_hazard_title(latest: Dict[str, Any]) -> str:
    if not latest or latest.get("severity") == "NORMAL":
        return "Environment is Safe"
    hazard_type = str(latest.get("hazard_type", "")).upper()
    if hazard_type == "FIRE":
        return "Fire Detected"
    if hazard_type == "SMOKE":
        return "Smoke Detected"
    candidates = str(latest.get("yolo_classes", "")).lower()
    keyword = str(latest.get("matched_keyword", "")).lower()
    return "Fire Detected" if ("fire" in candidates or "fire" in keyword) else "Smoke Detected"


def resolve_hazard(
    yolo_result: Dict[str, Any],
    verdict: Dict[str, Any],
    smoke_streak: int = 0,
    fire_streak: int = 0,
    snapshot: bool = False,
) -> Tuple[str, str, float, str]:
    detections = yolo_result.get("detections", [])
    yolo_items = []
    for det in detections:
        label = str(det.get("class", "")).lower()
        confidence = float(det.get("confidence", 0))
        if "fire" in label and confidence >= CONFIG["YOLO_FIRE_CONFIDENCE"]:
            severity = "CRITICAL" if confidence >= 0.40 else "HIGH"
            yolo_items.append((SEVERITY_STYLE[severity]["score"], confidence, "FIRE", severity))
        elif "smoke" in label and confidence >= CONFIG["YOLO_SMOKE_CONFIDENCE"]:
            severity = "HIGH" if confidence >= 0.25 else "MEDIUM"
            yolo_items.append((SEVERITY_STYLE[severity]["score"], confidence, "SMOKE", severity))
    if yolo_items:
        _, confidence, hazard_type, severity = max(yolo_items)
        return severity, hazard_type, confidence, "YOLO_DETECTOR"

    visual_sev = verdict.get("visual_severity", "NORMAL")
    visual_type = str(verdict.get("visual_keyword", verdict.get("matched_keyword", ""))).lower()
    if visual_sev != "NORMAL":
        is_fire = "fire" in visual_type
        is_smoke = "smoke" in visual_type
        if is_fire:
            confirmed = snapshot or fire_streak >= 2
        elif is_smoke:
            confirmed = (
                not snapshot
                and smoke_streak >= 3
                and float(verdict.get("smoke_motion_ratio", 0.0))
                >= CONFIG["VISUAL_SMOKE_MOTION_MIN_RATIO"]
            )
        else:
            confirmed = False
        if confirmed and (is_fire or is_smoke):
            return (
                visual_sev,
                "FIRE" if is_fire else "SMOKE",
                float(verdict.get("confidence", 0.0)),
                "OPENCV_VISUAL_FALLBACK",
            )
    return "NORMAL", "", 0.0, "SYSTEM"


# =============================================================================
# DETECTION PIPELINE
# =============================================================================
def run_detection_pipeline(
    frame: np.ndarray,
    sync: bool = False,
    yolo_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if frame is None or frame.size == 0:
        default_alert = {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "description": "NORMAL: Camera stream starting...",
            "success": True,
            "latency": 0.0,
            "verified": False,
            "yolo_detected": False,
            "yolo_classes": "",
            "yolo_confidence": 0.0,
            "severity": "NORMAL",
            "is_hazard": False,
            "confidence": 0.0,
            "matched_keyword": "none",
            "matched_source": "SYSTEM",
            "yara_severity": "NORMAL",
            "visual_severity": "NORMAL",
            "fire_ratio": 0.0,
            "smoke_ratio": 0.0,
            "yara_available": YARA_AVAILABLE,
        }
        play_critical_alarm(False)
        st.session_state.yolo_severity = "NORMAL"
        return {
            "annotated_frame": frame,
            "yolo": {"detected": False, "detections": []},
            "alert": default_alert,
        }

    ResourceGovernor.check_resource_pressure()
    if ResourceGovernor.level() >= 2:
        # Critical pressure: return a safe, non-hazard result without invoking
        # YOLO, OpenCV fallback analysis, or VLM inference.
        st.session_state.yolo_severity = "NORMAL"
        st.session_state.latest_detection = None
        st.session_state.active_hazard_toast = None
        st.session_state.visual_smoke_streak = 0
        st.session_state.visual_fire_streak = 0
        play_critical_alarm(False)
        safe_alert = {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "description": "AI inference paused because CPU/RAM usage reached the critical threshold.",
            "success": True,
            "latency": 0.0,
            "verified": False,
            "yolo_detected": False,
            "yolo_classes": "",
            "yolo_confidence": 0.0,
            "severity": "NORMAL",
            "hazard_type": "",
            "is_hazard": False,
            "confidence": 0.0,
            "matched_keyword": "throttled",
            "matched_source": "RESOURCE_GOVERNOR",
            "yara_severity": "NORMAL",
            "visual_severity": "NORMAL",
            "fire_ratio": 0.0,
            "smoke_ratio": 0.0,
            "smoke_motion_ratio": 0.0,
            "yara_available": YARA_AVAILABLE,
        }
        return {
            "annotated_frame": frame,
            "yolo": dict(EMPTY_YOLO_RESULT),
            "alert": safe_alert,
        }

    start_time = time.time()

    VLMInference.drain_worker_queue()

    yolo_detector = st.session_state.get("yolo_detector")
    if yolo_detector is None:
        yolo_detector = YOLOFireSmokeDetector()
        st.session_state.yolo_detector = yolo_detector

    yolo_detector.drain_worker_queue()

    frame_number = st.session_state.frames_processed

    if yolo_override is not None:
        yolo_result = yolo_override
        st.session_state.yolo_detection = yolo_result
    elif sync:
        yolo_result = yolo_detector.detect(frame)
        st.session_state.yolo_detection = yolo_result
        st.session_state.inference_count += 1
        err = yolo_result.get("error")
        if err:
            st.session_state.last_error = err
    else:
        run_yolo_now = (
            st.session_state.get("yolo_detection") is None
            or frame_number % max(1, CONFIG["YOLO_EVERY_N_FRAMES"] * (1, 2, 3)[ResourceGovernor.level()]) == 0
        )

        if run_yolo_now:
            yolo_detector.trigger_async_detect(frame)

        yolo_result = st.session_state.get("yolo_detection") or {
            "detected": False,
            "detections": [],
            "highest_confidence": 0.0,
            "classes": [],
            "annotated_frame": frame,
        }

    run_visual_now = (
        sync
        or yolo_override is not None
        or st.session_state.get("last_visual_result") is None
        or frame_number % max(1, CONFIG["VISUAL_DETECT_EVERY_N_FRAMES"] * (1 + ResourceGovernor.level())) == 0
    )
    if run_visual_now:
        visual_result = VisualFireSmokeDetector.detect(
            frame, st.session_state.get("visual_prev_frame") if not sync else None
        )
        st.session_state.visual_prev_frame = frame.copy()
        st.session_state.last_visual_result = visual_result
    else:
        visual_result = st.session_state.last_visual_result

    visual_keyword = str(visual_result.get("visual_keyword", ""))
    if run_visual_now:
        st.session_state.visual_smoke_streak = (
            st.session_state.get("visual_smoke_streak", 0) + 1 if "smoke" in visual_keyword else 0
        )
        st.session_state.visual_fire_streak = (
            st.session_state.get("visual_fire_streak", 0) + 1 if "fire" in visual_keyword else 0
        )
    candidate_hazard = bool(yolo_result.get("detected")) or visual_result.get("visual_severity") != "NORMAL"
    analyze_this_frame = candidate_hazard and (
        sync
        or frame_number % max(1, CONFIG["ANALYZE_EVERY_N_FRAMES"] * (1, 2, 3)[ResourceGovernor.level()]) == 0
    )

    if analyze_this_frame:
        VLMInference.trigger_async_inference(frame)

    vlm_text = st.session_state.get("latest_vlm_text", "")
    if not vlm_text:
        vlm_text = "NORMAL: Monitoring active."

    verdict = YARAVerifier.verify(vlm_text if candidate_hazard else "", visual_result)
    severity, hazard_type, confidence, hazard_source = resolve_hazard(
        yolo_result,
        verdict,
        st.session_state.get("visual_smoke_streak", 0),
        st.session_state.get("visual_fire_streak", 0),
        snapshot=sync,
    )
    st.session_state.yolo_severity = severity

    latency = time.time() - start_time
    st.session_state.latency_history.append(latency)

    public_description = vlm_text
    if yolo_result.get("detected"):
        detection_text = ", ".join(f"{d['class']} {d['confidence']:.0%}" for d in yolo_result["detections"])
        public_description = f"YOLO detected: {detection_text}. VLM: {vlm_text}"

    is_hazard = severity != "NORMAL"
    if is_hazard and hazard_source == "OPENCV_VISUAL_FALLBACK":
        public_description = (
            f"Visual analysis suggests {hazard_type.lower()} "
            f"({visual_result.get('visual_keyword', 'visual')}). "
            f"YOLO: no matching object. VLM: {vlm_text}"
        )

    alert = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "description": public_description,
        "success": True,
        "latency": latency,
        "verified": hazard_source == "YOLO_DETECTOR",
        "yolo_detected": bool(yolo_result.get("detected")),
        "yolo_classes": ", ".join(yolo_result.get("classes", [])),
        "yolo_confidence": confidence,
        "severity": severity,
        "hazard_type": hazard_type,
        "is_hazard": is_hazard,
        "confidence": confidence,
        "matched_keyword": verdict.get("matched_keyword", "none"),
        "matched_source": hazard_source,
        "yara_severity": verdict.get("yara_severity", "NORMAL"),
        "visual_severity": visual_result.get("visual_severity", "NORMAL"),
        "fire_ratio": visual_result.get("fire_ratio", 0.0),
        "smoke_ratio": visual_result.get("smoke_ratio", 0.0),
        "smoke_motion_ratio": visual_result.get("smoke_motion_ratio", 0.0),
        "yara_available": YARA_AVAILABLE,
    }

    st.session_state.alert_history.append(alert)
    st.session_state.latest_detection = alert

    if is_hazard:
        hazard_title = determine_hazard_title(alert)
        dispatch_hazard_alerts(severity, hazard_title)

    play_critical_alarm(severity == "CRITICAL")

    if is_hazard:
        now = time.time()
        if (
            now - st.session_state.get("last_cloud_upload_ts", 0.0) >= CONFIG["CLOUD_UPLOAD_MIN_INTERVAL_SEC"]
            or hazard_type != st.session_state.get("last_cloud_hazard_type", "")
        ):
            annotated_backup = YOLOFireSmokeDetector.draw_boxes_on_frame(frame, yolo_result)
            if upload_to_google_cloud_async(
                annotated_backup, dict(alert), bool(st.session_state.cloud_sync_enabled)
            ):
                st.session_state.last_cloud_upload_ts = now
                st.session_state.last_cloud_hazard_type = hazard_type

    return {
        "annotated_frame": yolo_result.get("annotated_frame", frame),
        "yolo": yolo_result,
        "alert": alert,
    }


# =============================================================================
# SIDEBAR
# =============================================================================
def render_sidebar_profile() -> None:
    st.markdown("<div class='sidebar-footer-divider'></div>", unsafe_allow_html=True)

    user_name = getattr(st.user, "name", None) or "Signed in"
    user_email = getattr(st.user, "email", "") or ""
    user_picture = getattr(st.user, "picture", None)

    if user_picture:
        avatar_html = f'<img class="profile-avatar" src="{user_picture}" alt="avatar" />'
    else:
        initial = (user_name or "?")[:1].upper()
        avatar_html = f'<div class="profile-avatar profile-avatar-fallback">{initial}</div>'

    st.markdown(
        f"""
        <div class="profile-card">
            {avatar_html}
            <div class="profile-text">
                <div class="profile-name">{user_name}</div>
                <div class="profile-email">{user_email}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Log out", icon=":material/logout:", use_container_width=True, key="logout_btn"):
        st.logout()


def render_login_page() -> None:
    inject_custom_css()

    st.markdown("<div style='height: 12vh;'></div>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.3, 1])

    with mid:
        st.markdown(
            """
            <div style="text-align:center;">
                <div style="font-size:2.6rem;">🔥</div>
                <div style="font-weight:900; font-size:1.5rem; color:#c2410c; margin-top:0.2rem;">CyberVision</div>
                <div style="font-size:0.7rem; color:#6b7280; font-weight:700; letter-spacing:0.05em; text-transform:uppercase; margin-bottom:1.4rem;">
                    Edge Fire &amp; Smoke AI
                </div>
                <p style="color:#6b7280; font-size:0.9rem; margin-bottom:1.4rem;">
                    Sign in to access the live monitoring dashboard.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("Sign in with Google", icon=":material/login:", use_container_width=True, type="primary"):
            try:
                st.login("google")
            except Exception as exc:
                st.error(
                    "Google sign-in isn't configured yet. Add an [auth] / "
                    "[auth.google] section with your OAuth client credentials to "
                    f".streamlit/secrets.toml (see secrets.toml.example). Details: {exc}"
                )


def render_sidebar_nav() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-block">
                <div class="brand-icon">🔥</div>
                <div>
                    <div class="brand-name">CyberVision</div>
                    <div class="brand-subtitle">Edge Fire &amp; Smoke AI</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cam_running = st.session_state.camera_running
        wifi_online = is_wifi_connected()
        if wifi_online:
            sync_label = "Data synced to cloud"
            sync_color = "#30d158"
        else:
            sync_label = "Data synced locally"
            sync_color = "#ff3b30"

        st.markdown(
            f"""
            <div class="status-footer">
                <div class="status-row">
                    <span class="status-dot" style="background:{'#30d158' if cam_running else '#ff3b30'};"></span>
                    Camera {"running" if cam_running else "stopped"}
                </div>
                <div class="status-row">
                    <span class="status-dot" style="background:{'#30d158' if wifi_online else '#ff3b30'};"></span>
                    Network {"online" if wifi_online else "offline"}
                </div>
                <div class="status-row">
                    <span class="status-dot" style="background:{sync_color};"></span>
                    {sync_label}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div class='sidebar-footer-divider'></div>", unsafe_allow_html=True)
        st.markdown("<div class='nav-section-label'>Workspace</div>", unsafe_allow_html=True)

        nav_items = [
            ("Dashboard", "dashboard"),
            ("Analytics", "bar_chart"),
            ("Data Logs", "table_chart"),
        ]

        for label, icon_name in nav_items:
            is_active = st.session_state.active_page == label
            if st.button(
                label,
                icon=f":material/{icon_name}:",
                key=f"nav_{label.replace(' ', '_').lower()}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.active_page = label
                st.rerun()

        with st.container(key="sidebar_bottom_block"):
            render_sidebar_profile()


def _metric_status_class(value: float) -> str:
    if value >= 90:
        return "critical"
    if value >= 70:
        return "medium"
    return "normal"


def _metric_delta_icon(value: float) -> str:
    if value >= 90:
        return ":material/error:"
    if value >= 70:
        return ":material/warning:"
    return ":material/check_circle:"


def render_dashboard_settings_panel() -> None:
    with st.container():
        st.markdown("<div class='stats-panel-title'>Server Setup</div>", unsafe_allow_html=True)
        st.session_state.browser_cam_mode = BROWSER_MODE_LIVE

        st.session_state.sound_enabled = st.toggle(
            "Alert sound",
            value=st.session_state.sound_enabled,
        )

        timeout_option = st.selectbox(
            "Inference timeout target",
            ["1.0s", "2.0s", "3.0s", "5.0s"],
            index=1,
            key="inference_timeout_select",
        )
        CONFIG["INFERENCE_TIMEOUT"] = float(timeout_option.replace("s", ""))

        render_resource_metrics_panel()


def _render_resource_metrics_body() -> None:
    st.markdown("<div style='height: 0.3rem;'></div>", unsafe_allow_html=True)
    st.markdown("<div class='stats-panel-title'>Resources</div>", unsafe_allow_html=True)

    metrics = SystemMonitor.get_metrics()
    cpu_class = _metric_status_class(metrics["cpu"])
    ram_class = _metric_status_class(metrics["ram"])
    cpu_delta = _metric_delta_icon(metrics["cpu"])
    ram_delta = _metric_delta_icon(metrics["ram"])

    m1, m2 = st.columns(2)
    with m1:
        with st.container(key=f"cpu_metric_{cpu_class}"):
            st.metric("CPU", f"{metrics['cpu']:.2f}%", cpu_delta)
    with m2:
        with st.container(key=f"ram_metric_{ram_class}"):
            st.metric("RAM", f"{metrics['ram']:.2f}%", ram_delta)

    throttle_level = int(metrics.get("throttle_level", ResourceGovernor.level()))
    if throttle_level >= 2:
        st.error(
            f"STRONG THROTTLING ACTIVE\n"
            f"CPU {metrics['cpu']:.2f}% | RAM {metrics['ram']:.2f}%.\n"
            "AI inference is PAUSED; camera preview remains available.",
            icon=":material/speed:",
        )
    elif throttle_level == 1:
        st.warning(
            "Resource throttling active — increased CPU/RAM usage detected.",
            icon=":material/speed:",
        )
    else:
        st.caption("Adaptive throttling: normal operation (Level 0)")

    if st.session_state.latency_history:
        avg_latency = sum(st.session_state.latency_history) / len(st.session_state.latency_history)
        st.metric("Avg Latency", f"{avg_latency * 1000:.0f} ms")
    else:
        st.metric("Avg Latency", "—")


def render_resource_metrics_panel() -> None:
    st.fragment(_render_resource_metrics_body, run_every=2.0)()


def _browser_snapshot_mode() -> bool:
    return bool(
        st.session_state.get("use_webrtc")
        and st.session_state.get("browser_cam_mode") == BROWSER_MODE_SNAPSHOT
    )


def render_dashboard_header() -> None:
    cam_running = st.session_state.camera_running or _browser_snapshot_mode()
    yolo_ready = is_yolo_model_available()

    if cam_running and yolo_ready:
        pill_text, pill_color = "YOLO ACTIVE", "#16a34a"
    elif cam_running:
        pill_text, pill_color = "ACTIVE MODE", "#16a34a"
    else:
        pill_text, pill_color = "STANDBY", "#6b7280"

    st.markdown(
        f"""
        <div class="dash-header">
            <div>
                <div class="dash-header-title">Live Camera Feeds</div>
                <div class="dash-header-subtitle">Real-time AI fire &amp; smoke detection and alerting.</div>
            </div>
            <div class="status-pill-live" style="background:{pill_color}1f; color:{pill_color};">
                <span class="status-pill-dot" style="background:{pill_color};"></span>
                {pill_text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_live_stats_body() -> None:
    latest = st.session_state.get("latest_detection") or {}

    severity = str(st.session_state.get("yolo_severity", "NORMAL")).upper()
    if severity not in SEVERITY_STYLE:
        severity = "NORMAL"

    total = len(st.session_state.alert_history)
    hazards = sum(1 for item in st.session_state.alert_history if item["is_hazard"])
    confidence = latest.get("confidence", 0) * 100 if latest else 0

    with st.container():
        st.markdown("<div class='stats-panel-title'>Active Monitoring</div>", unsafe_allow_html=True)

        r1c1, r1c2 = st.columns(2)
        with r1c1:
            with st.container(key=f"severity_metric_{severity.lower()}"):
                st.metric("Severity", severity)
        r1c2.metric("Confidence", f"{confidence:.0f}%")

        r2c1, r2c2 = st.columns(2)
        frames = (
            st.session_state.get("frames_received", 0)
            if st.session_state.get("use_webrtc")
            else st.session_state.frames_processed
        )
        r2c1.metric("Frames", int(frames))
        r2c2.metric("Hazards", hazards, help=f"{total} total logged events")


def render_live_stats_panel() -> None:
    refresh = 1.0 if st.session_state.get("camera_running") else None
    st.fragment(_render_live_stats_body, run_every=refresh)()


def _render_video_status_bar_body() -> None:
    fps = st.session_state.get("fps", 0.0)
    avg_latency = (
        sum(st.session_state.latency_history) / len(st.session_state.latency_history)
        if st.session_state.latency_history
        else 0.0
    )

    resolution = st.session_state.get("last_resolution") or ""
    if not resolution:
        last_rgb = st.session_state.get("last_frame_rgb")
        if last_rgb is not None:
            resolution = f"{last_rgb.shape[1]}x{last_rgb.shape[0]}"
        else:
            resolution = "1280x960"

    st.markdown(
        f"""
        <div class="video-status-bar muted">
            <span>RESOLUTION: <b>{resolution}</b></span>
            <span>INFERENCE: <b>{avg_latency * 1000:.0f} ms</b></span>
            <span>FPS: <b>{fps:.1f}</b></span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_video_status_bar() -> None:
    refresh = 1.0 if st.session_state.get("camera_running") else None
    st.fragment(_render_video_status_bar_body, run_every=refresh)()


def render_resource_trend_preview() -> None:
    metrics_df = pd.DataFrame(list(st.session_state.metrics_history))
    if metrics_df.empty:
        st.info("No resource metrics yet.")
        return
    metrics_df = metrics_df.set_index("time")
    st.line_chart(metrics_df[["cpu", "ram"]], height=180)


# =============================================================================
# LIVE VIDEO
# =============================================================================
def _show_frame(slot, image, **kwargs) -> None:
    try:
        slot.image(image, width="stretch", **kwargs)
    except Exception:
        slot.image(image, use_container_width=True, **kwargs)


def live_camera_fragment() -> None:
    if st.session_state.get("use_webrtc"):
        st.fragment(_live_webrtc_body, run_every=CONFIG["WEBRTC_TICK_SEC"])()
    else:
        st.fragment(_live_local_camera_body, run_every=0.10)()


def _connection_help_text() -> str:
    tier = ICE_SERVER_DIAGNOSTICS.get("tier", "unknown")
    detail = ICE_SERVER_DIAGNOSTICS.get("detail", "")

    processor = _get_browser_processor()
    if processor is None:
        stage = (
            "the browser has NOT connected to the server yet (no video processor was created, "
            "so the WebRTC handshake never finished)"
        )
    else:
        frames = int(getattr(processor, "frames_received", 0))
        if frames == 0:
            stage = "the connection opened but no frames have arrived yet"
        else:
            stage = f"frames arrived earlier ({frames} total) but stopped"

    return (
        "NO CAMERA DETECTED — "
        + stage
        + ". "
        + f"Relay setup: {tier}{' - ' + detail if detail else ''}. "
        + "Press Reconnect Camera and allow camera access if prompted."
    )


def _busy_flag_active() -> bool:
    if not st.session_state.get("_frame_processing_busy"):
        return False
    since = st.session_state.get("_frame_processing_busy_since", 0.0)
    return (time.time() - since) < CONFIG["BUSY_FLAG_TIMEOUT_SEC"]


def _live_webrtc_body() -> None:
    status_slot = st.empty()
    render_custom_hazard_toast()

    if not st.session_state.get("camera_running", False):
        return

    if _busy_flag_active():
        return

    st.session_state._frame_processing_busy = True
    st.session_state._frame_processing_busy_since = time.time()
    try:
        processor = _get_browser_processor()
        frame, yolo, fps = (None, None, 0.0)
        if processor is not None:
            frame, yolo, fps = processor.snapshot()
            st.session_state.frames_received = int(processor.health().get("frames_received", 0))

        if frame is None:
            st.session_state.fps = 0.0
            waited = time.time() - (st.session_state.get("camera_started_at") or time.time())
            health = processor.health() if processor is not None else {}
            last_age = health.get("age_sec")
            stalled = bool(health.get("ended")) or (
                last_age is not None and last_age >= CONFIG["WEBRTC_STALL_WARNING_SEC"]
            )
            if stalled or waited >= CONFIG["CAMERA_CONNECT_HINT_SEC"]:
                if stalled and last_age is not None and last_age >= CONFIG["WEBRTC_AUTO_RECONNECT_AFTER_SEC"]:
                    now = time.monotonic()
                    history = [
                        x for x in st.session_state.get("webrtc_auto_reconnect_history", []) if now - x < 300
                    ]
                    if len(history) < 2 and (not history or now - history[-1] >= 60):
                        st.session_state.webrtc_auto_reconnect_history = history + [now]
                        st.session_state.webrtc_connection_id += 1
                        st.session_state.get("_cam_holder", {}).clear()
                        st.session_state.webrtc_ctx = None
                        st.session_state.camera_started_at = time.time()
                        st.session_state.fps = 0.0
                        st.session_state.last_pipeline_ts = 0.0
                        LOG.warning("WebRTC stalled for %.1fs; attempting bounded reconnect", last_age)
                        st.rerun()
                no_cam_grid = cv2.cvtColor(construct_3x3_grid({}), cv2.COLOR_BGR2RGB)
                _show_frame(status_slot, no_cam_grid, channels="RGB", output_format="JPEG")
                st.error(_connection_help_text(), icon=":material/warning:")
                if st.button("Reconnect Camera", key="reconnect_browser_camera", type="primary"):
                    st.session_state.webrtc_connection_id += 1
                    st.session_state.get("_cam_holder", {}).clear()
                    st.session_state.webrtc_ctx = None
                    st.session_state.camera_started_at = time.time()
                    st.session_state.last_pipeline_ts = 0.0
                    st.session_state.fps = 0.0
                    st.rerun()
            else:
                status_slot.info("Starting browser camera stream…")
            return

        status_slot.empty()

        tick = time.time()
        st.session_state.fps = fps
        if tick - st.session_state.get("last_pipeline_ts", 0) < ResourceGovernor.pipeline_interval():
            return
        st.session_state.last_pipeline_ts = tick
        st.session_state.last_resolution = "1280x960"
        st.session_state.last_frame_time = tick
        st.session_state.frames_processed += 1

        h, w = frame.shape[:2]
        target_w = min(CONFIG["WEBRTC_ANALYSIS_WIDTH"], w)
        target_h = max(1, int(round(h * target_w / max(w, 1))))
        small = frame if (w == target_w and h == target_h) else cv2.resize(frame, (target_w, target_h))

        run_detection_pipeline(small, yolo_override=yolo or dict(EMPTY_YOLO_RESULT))
        if processor is not None:
            processor.set_analysis_severity(st.session_state.get("yolo_severity", "NORMAL"))
            st.session_state.inference_count = int(processor.health().get("inference_count", 0))
    finally:
        st.session_state._frame_processing_busy = False


def _live_local_camera_body() -> None:
    frame_slot = st.empty()
    status_slot = st.empty()

    def _redraw_last_frame() -> None:
        last = st.session_state.get("last_frame_rgb")
        if last is not None:
            _show_frame(frame_slot, last, channels="RGB", output_format="JPEG")

    render_custom_hazard_toast()

    if not st.session_state.get("camera_running", False):
        return

    if _busy_flag_active():
        _redraw_last_frame()
        return

    st.session_state._frame_processing_busy = True
    st.session_state._frame_processing_busy_since = time.time()
    try:
        active_frames, primary_frame = VideoCaptureManager.capture_local_frames()

        if primary_frame is None and not active_frames:
            no_cam_grid = cv2.cvtColor(construct_3x3_grid({}), cv2.COLOR_BGR2RGB)
            st.session_state.last_frame_rgb = no_cam_grid
            _show_frame(frame_slot, no_cam_grid, channels="RGB", output_format="JPEG")
            status_slot.error("NO CAMERA DETECTED — Check camera connection or permissions.")
            return

        current_time = time.time()
        last_time = st.session_state.get("last_frame_time", current_time)
        fps = 1 / max(current_time - last_time, 0.001)

        st.session_state.fps = fps
        st.session_state.last_frame_time = current_time
        st.session_state.frames_processed += 1

        last_pipeline = st.session_state.get("last_local_pipeline_ts", 0.0)
        pressure = ResourceGovernor.poll_runtime_pressure()
        if pressure >= 2:
            # Keep the camera preview alive, but stop all AI work under critical
            # CPU/RAM pressure. Do not reuse stale hazard boxes or detections.
            yolo_result = dict(EMPTY_YOLO_RESULT)
            st.session_state.yolo_severity = "NORMAL"
            st.session_state.latest_detection = None
            st.session_state.active_hazard_toast = None
            st.session_state.last_local_yolo_result = yolo_result
            st.session_state.last_visual_result = None
            st.session_state.visual_smoke_streak = 0
            st.session_state.visual_fire_streak = 0
            play_critical_alarm(False)
        else:
            analysis_interval = CONFIG["LOCAL_PIPELINE_INTERVAL_SEC"] * (1, 3.0)[pressure]
            if current_time - last_pipeline >= analysis_interval:
                st.session_state.last_local_pipeline_ts = current_time
                pipeline_result = run_detection_pipeline(primary_frame)
                yolo_result = pipeline_result.get("yolo", {})
                st.session_state.last_local_yolo_result = yolo_result
            else:
                yolo_result = st.session_state.get("last_local_yolo_result") or dict(EMPTY_YOLO_RESULT)
                YOLOFireSmokeDetector.drain_worker_queue()
                if st.session_state.get("yolo_detection") is not None:
                    yolo_result = st.session_state.yolo_detection
                    st.session_state.last_local_yolo_result = yolo_result

        if 0 in active_frames and primary_frame is not None:
            active_frames[0] = YOLOFireSmokeDetector.draw_boxes_on_frame(primary_frame, yolo_result)

        display = construct_3x3_grid(active_frames)
        draw_browser_camera_hud(
            display[:120, :160],
            fps,
            bool(yolo_result.get("detected")),
            int(st.session_state.get("inference_count", 0)),
            st.session_state.get("yolo_severity", "NORMAL"),
            pressure,
        )

        display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        st.session_state.last_frame_rgb = display_rgb
        st.session_state.last_resolution = f"{display.shape[1]}x{display.shape[0]}"

        _show_frame(frame_slot, display_rgb, channels="RGB", output_format="JPEG")
        status_slot.empty()
    finally:
        st.session_state._frame_processing_busy = False


def render_snapshot_camera() -> None:
    st.session_state.camera_running = False
    st.session_state.get("_cam_holder", {}).clear()

    st.info(
        "Snapshot mode: allow camera access, press **Take Photo**, and the photo is "
        "analysed for fire and smoke. Take another photo to re-check."
    )

    shot = st.camera_input("Camera", key="snapshot_camera", label_visibility="collapsed")

    render_custom_hazard_toast()

    if shot is not None:
        data = shot.getvalue()
        sig = (len(data), hash(data))

        if st.session_state.get("_last_snapshot_sig") != sig:
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                st.error("Could not read the photo. Try again.")
                return

            h, w = frame.shape[:2]
            target_w = CONFIG["SNAPSHOT_ANALYSIS_WIDTH"]
            if w > target_w:
                frame = cv2.resize(frame, (target_w, max(1, int(round(h * target_w / w)))))

            with st.spinner("Analysing photo..."):
                st.session_state.frames_processed += 1
                result = run_detection_pipeline(frame, sync=True)

            annotated = YOLOFireSmokeDetector.draw_boxes_on_frame(frame, result.get("yolo", {}))
            st.session_state.last_snapshot_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            st.session_state.last_frame_rgb = st.session_state.last_snapshot_rgb
            st.session_state._last_snapshot_sig = sig

    result_rgb = st.session_state.get("last_snapshot_rgb")
    if result_rgb is not None:
        st.markdown("<div class='stats-panel-title'>Analysis result</div>", unsafe_allow_html=True)
        _show_frame(st.empty(), result_rgb, channels="RGB", output_format="JPEG")
        severity = st.session_state.get("yolo_severity", "NORMAL")
        if severity == "NORMAL":
            st.success("No fire or smoke detected in this photo.", icon=":material/check_circle:")
        else:
            st.error(f"Hazard detected — severity {severity}.", icon=":material/dangerous:")


def render_video_feed() -> None:
    if _browser_snapshot_mode():
        render_snapshot_camera()
        return

    _, btn_col1, btn_col2 = st.columns([6, 1, 1])

    with btn_col1:
        if st.button(
            "Start",
            icon=":material/play_arrow:",
            use_container_width=True,
            disabled=st.session_state.camera_running,
            key="start_cam_btn",
        ):
            st.session_state.camera_running = True
            st.session_state.last_error = ""
            st.session_state.last_vlm_candidate_frame = None
            st.session_state.latest_vlm_text = ""
            st.session_state.last_frame_time = time.time()
            st.session_state.camera_started_at = time.time()
            st.session_state.last_frame_rgb = None
            st.session_state.last_resolution = ""
            st.session_state.latest_detection = None
            st.session_state.yolo_severity = "NORMAL"
            st.session_state.yolo_detection = None
            st.session_state.yolo_detection_in_progress = False
            st.session_state.visual_smoke_streak = 0
            st.session_state.visual_fire_streak = 0
            st.session_state.visual_prev_frame = None
            st.session_state.last_visual_result = None
            st.session_state.last_pipeline_ts = 0.0
            st.session_state.last_local_pipeline_ts = 0.0
            st.session_state.last_local_yolo_result = None
            st.session_state.frames_received = 0
            st.session_state.last_cloud_hazard_type = ""
            st.session_state.alarm_active = False
            st.session_state.active_hazard_toast = None
            st.session_state._frame_processing_busy = False
            st.session_state._frame_processing_busy_since = 0.0

            if st.session_state.get("yolo_detector") is None:
                st.session_state.yolo_detector = YOLOFireSmokeDetector()

            st.rerun()

    with btn_col2:
        if st.button(
            "Stop",
            icon=":material/stop:",
            use_container_width=True,
            disabled=not st.session_state.camera_running,
            key="stop_cam_btn",
        ):
            st.session_state.camera_running = False
            st.session_state.yolo_severity = "NORMAL"
            st.session_state.alarm_active = False
            st.session_state.active_hazard_toast = None
            st.session_state._frame_processing_busy = False
            st.session_state._frame_processing_busy_since = 0.0
            st.session_state.get("_cam_holder", {}).clear()
            st.session_state.last_visual_result = None
            st.session_state.visual_prev_frame = None
            release_camera()
            st.rerun()

    if st.session_state.get("webrtc_unavailable_on_cloud"):
        st.error(
            "NO CAMERA DETECTED — This deployment has no local camera device, and the browser-camera "
            "(streamlit-webrtc) packages failed to load."
        )

    if not st.session_state.camera_running:
        video_placeholder = st.empty()
        if st.session_state.get("last_frame_rgb") is not None:
            _show_frame(video_placeholder, st.session_state.last_frame_rgb)
        else:
            _show_frame(
                video_placeholder,
                cv2.cvtColor(construct_3x3_grid({}), cv2.COLOR_BGR2RGB),
            )
        st.info("Camera is stopped. Click Start to begin monitoring.")
        return

    if st.session_state.get("use_webrtc"):
        render_browser_camera_widget()

    live_camera_fragment()


def cloud_write_self_test() -> Dict[str, str]:
    gcs, _ = get_gcp_clients()
    results = {}
    probe_id = uuid.uuid4().hex
    bucket_name = get_cloud_bucket_name()
    if gcs is None:
        with CLOUD_STATUS_LOCK:
            err = CLOUD_STATUS.get("storage_error") or CLOUD_STATUS.get("last_error") or "No client."
        results["Cloud Storage"] = f"Initialization failed: {err}"
    else:
        blob = gcs.bucket(bucket_name).blob(f"cybervision_diagnostics/{probe_id}.txt")
        try:
            blob.upload_from_string(
                b"CyberVision cloud write test",
                content_type="text/plain",
                timeout=8,
            )
            results["Cloud Storage"] = f"Write succeeded to bucket '{bucket_name}'"
            try:
                blob.delete(timeout=8)
            except Exception as exc:
                results["Cloud Storage"] += f"; cleanup failed: {type(exc).__name__}: {str(exc)[:300]}"
        except Exception as exc:
            results["Cloud Storage"] = f"Write failed on '{bucket_name}': {type(exc).__name__}: {str(exc)[:500]}"
    return results


def render_cloud_diagnostics() -> None:
    with st.expander("Cloud Storage & Local Backup Diagnostics", expanded=True):
        events, images = pending_cloud_counts()
        with CLOUD_STATUS_LOCK:
            status = dict(CLOUD_STATUS)
        gcs, _ = get_cloud_runtime_clients()

        c1, c2 = st.columns(2)
        c1.metric("GCS Client", "Connected" if gcs else "Unavailable")
        c2.metric("Pending Queue", f"{events} events / {images} imgs")

        err = status.get("storage_error") or status.get("last_error")
        if err:
            st.error(f"Cloud Sync Error: {str(err)[:600]}")
        if status.get("last_sync_at"):
            st.success(f"Last Cloud Sync: {status['last_sync_at']}")
        elif status.get("storage_success") or status.get("last_success"):
            st.success(f"Last Cloud Sync: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Test Cloud Storage Connection", key="test_cloud_write_btn", use_container_width=True):
                with st.spinner("Testing Google Cloud Storage write access..."):
                    st.session_state["cloud_probe_result"] = cloud_write_self_test()
        with b2:
            if st.button("Sync Pending Queue Now", key="force_sync_now_btn", use_container_width=True):
                with st.spinner("Uploading pending events and images to GCS..."):
                    configure_cloud_from_secrets()
                    get_gcp_clients()
                    sync_cloud_once()
                st.rerun()

        for service, result in st.session_state.get("cloud_probe_result", {}).items():
            if "succeeded" in result:
                st.success(f"{service}: {result}")
            else:
                st.error(f"{service}: {result}")


# =============================================================================
# DATA LOGS (Export Reports & Saved Hazard History)
# =============================================================================
def _build_forensic_display_df() -> Optional[pd.DataFrame]:
    if not st.session_state.alert_history:
        return None

    df = pd.DataFrame(list(st.session_state.alert_history))

    display_cols = [
        "timestamp",
        "severity",
        "matched_source",
        "matched_keyword",
        "yara_severity",
        "visual_severity",
        "confidence",
        "latency",
        "fire_ratio",
        "smoke_ratio",
        "success",
        "description",
        "yolo_detected",
        "yolo_classes",
        "yolo_confidence",
    ]

    display_df = df[display_cols].copy()
    display_df["latency_ms"] = (display_df["latency"] * 1000).round(1)
    display_df["confidence"] = (display_df["confidence"] * 100).round(1).astype(str) + "%"
    display_df = display_df.drop(columns=["latency"])
    return display_df


def render_data_logs_page() -> None:
    display_df = _build_forensic_display_df()

    header_col, export_col, reset_col = st.columns([4, 1.6, 1.2])
    with header_col:
        st.markdown("### Data Logs")
        st.markdown(
            "<p class='muted'>Your Data Management Center.</p>",
            unsafe_allow_html=True,
        )

    with export_col:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        if display_df is None:
            st.button(
                "Export report",
                icon=":material/download:",
                use_container_width=True,
                disabled=True,
                key="export_csv_disabled_btn",
                help="No events logged yet — nothing to export.",
            )
        else:
            st.download_button(
                "Export report",
                icon=":material/download:",
                data=display_df.to_csv(index=False).encode("utf-8"),
                file_name=f"cybervision_forensic_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
                key="download_csv_btn",
                help=f"Download {len(display_df)} logged events as CSV.",
            )

    with reset_col:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        if st.button(
            "Reset logs",
            icon=":material/restart_alt:",
            use_container_width=True,
            key="reset_logs_btn",
            help="Clears in-memory session logs only; SQLite history and pending uploads are preserved",
        ):
            st.session_state.alert_history.clear()
            st.session_state.latency_history.clear()
            st.session_state.latest_detection = None
            st.session_state.yolo_severity = "NORMAL"
            st.toast("Session logs reset; saved SQLite hazard records were preserved.")
            st.rerun()

    render_cloud_diagnostics()

    st.markdown("#### Saved Hazard History")
    try:
        saved_df = read_local_hazard_history()
        if not saved_df.empty:
            st.dataframe(saved_df, use_container_width=True, hide_index=True)
        else:
            st.info("No hazard events saved in local SQLite yet.")
    except Exception as exc:
        st.error(f"Could not read local hazard history: {type(exc).__name__}: {exc}")

    st.markdown("#### Current Session Stream Log")
    if display_df is None:
        st.info("No events logged in current session yet.")
        return

    st.caption(f"{len(display_df)} events ready to export.")
    st.dataframe(display_df.iloc[::-1], use_container_width=True, hide_index=True)


def render_charts() -> None:
    c1, c2 = st.columns(2)
    metrics_df = pd.DataFrame(list(st.session_state.metrics_history))

    if not metrics_df.empty:
        metrics_df = metrics_df.set_index("time")
        with c1:
            st.markdown("#### CPU/RAM Usage")
            st.line_chart(metrics_df[["cpu", "ram"]])
    else:
        c1.info("No resource metrics yet.")

    if st.session_state.alert_history:
        alert_df = pd.DataFrame(list(st.session_state.alert_history))
        severity_counts = (
            alert_df["severity"].value_counts().reindex(["NORMAL", "MEDIUM", "HIGH", "CRITICAL"]).fillna(0)
        )
        with c2:
            st.markdown("#### Severity Distribution")
            st.bar_chart(severity_counts)
    else:
        c2.info("No alert statistics yet.")


def render_analytics_page() -> None:
    st.markdown("### Analytics")
    st.markdown(
        "<p class='muted'>Resource usage trends and hazard severity distribution.</p>",
        unsafe_allow_html=True,
    )
    render_charts()


def _render_critical_system_load_banner() -> None:
    if ResourceGovernor.level() != 2:
        return

    with RESOURCE_LOAD_LOCK:
        cpu = float(RESOURCE_LOAD["cpu"])
        ram = float(RESOURCE_LOAD["ram"])

    st.error(
        f"Critical System Load! CPU: {cpu:.2f}% | RAM: {ram:.2f}%. System throttling.",
        icon=":material/error:",
    )


def render_dashboard_page() -> None:
    st.fragment(_render_critical_system_load_banner, run_every=2.0)()
    render_dashboard_header()

    video_col, stats_col = st.columns([2.6, 1], gap="medium")

    safe_mode = str(st.query_params.get("safe", "")) == "1"

    with video_col:
        with st.container():
            if safe_mode:
                st.info("Safe mode: camera and WebRTC are disabled for diagnostics.")
            else:
                render_video_feed()
            render_video_status_bar()

    with stats_col:
        render_live_stats_panel()
        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
        render_dashboard_settings_panel()

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### Live Trends")
    render_resource_trend_preview()


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    init_session_state()
    start_sync_thread()

    try:
        logged_in = bool(getattr(st.user, "is_logged_in", False))
    except Exception:
        logged_in = False

    if not logged_in:
        render_login_page()
        return

    start_resource_monitor()
    inject_custom_css()

    # Pre-warm YOLO model and ICE/TURN servers in background so camera starts immediately
    if is_yolo_model_available() and st.session_state.get("yolo_detector") is None:
        st.session_state.yolo_detector = YOLOFireSmokeDetector()
    if st.session_state.get("use_webrtc"):
        get_ice_servers()

    if st.session_state.active_page == "Export Reports":
        st.session_state.active_page = "Data Logs"

    render_sidebar_nav()

    page = st.session_state.active_page

    if page == "Dashboard":
        render_dashboard_page()
    elif page == "Analytics":
        render_analytics_page()
    elif page == "Data Logs":
        render_data_logs_page()
    else:
        st.session_state.active_page = "Dashboard"
        render_dashboard_page()


if __name__ == "__main__":
    main()
