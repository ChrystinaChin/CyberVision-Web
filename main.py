import base64
import gc
import io
import json
import os
import queue
import socket
import sqlite3
import threading
import time
import wave
from collections import deque
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import psutil
import streamlit as st

# Initialize psutil counter once globally for non-blocking reads
psutil.cpu_percent(interval=None)

# Must be the absolute first Streamlit command executed
st.set_page_config(
    page_title="CyberVision",
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except Exception:
    YOLO = None
    YOLO_AVAILABLE = False

try:
    import yara
    YARA_AVAILABLE = True
except Exception:
    yara = None
    YARA_AVAILABLE = False

try:
    import ollama
    OLLAMA_AVAILABLE = True
except Exception:
    ollama = None
    OLLAMA_AVAILABLE = False

try:
    from google.oauth2 import service_account

    def get_gcp_credentials():
        if "gcp_service_account" in st.secrets:
            return service_account.Credentials.from_service_account_info(
                dict(st.secrets["gcp_service_account"])
            )
        local_key = r"E:\FYP\project-dc6771c8-2eaf-4371-b74-c5c505d599a4.json"
        if os.path.exists(local_key):
            return service_account.Credentials.from_service_account_file(local_key)
        return None

# GCP Credentials Setup
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = r"E:\FYP\project-dc6771c8-2eaf-4371-b74-c5c505d599a4.json"

# =============================================================================
# CONFIGURATION
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG: Dict[str, Any] = {
    "APP_NAME": "CyberVision",
    "APP_SUBTITLE": "Adaptive Context Optimization at the Edge",
    "VLM_MODEL": "qwen2.5vl:3b",
    "CAMERA_INDEX": 0,
    "CAMERA_SOURCES": [0],  # Primary webcam only; prevents duplicate/phantom camera feeds
    "FRAME_WIDTH": 640,
    "FRAME_HEIGHT": 300,
    "JPEG_QUALITY": 70,
    "FRAME_DELAY_SEC": 0.22,
    "ANALYZE_EVERY_N_FRAMES": 6,
    "CPU_THRESHOLD": 85,
    "RAM_THRESHOLD": 85,
    "ALERT_HISTORY_MAX": 100,
    "METRICS_HISTORY_MAX": 100,
    "LATENCY_HISTORY_MAX": 50,
    "TOAST_DISPLAY_SECONDS": 6.0,
    "YARA_RULE_PATH": "yara.yar",
    "GCP_BUCKET": "cybervision_history",
    "GCP_PROJECT_ID": "project-dc6771c8-2eaf-4371-b74",
    # Absolute paths so the DB and uploads never depend on the launch folder
    "DB_FILE": os.path.join(BASE_DIR, "cybervision_buffer.db"),
    "PENDING_UPLOADS_DIR": os.path.join(BASE_DIR, "pending_gcp_uploads"),
    "YOLO_MODEL_PATH": os.path.join(BASE_DIR, "YOLO_dataset.pt"),
    "YOLO_CONFIDENCE": 0.20,          # fire threshold
    "YOLO_SMOKE_CONFIDENCE": 0.08,    # smoke threshold (lower = more sensitive)
    "YOLO_IMAGE_SIZE": 640,
    # Tiled detection: full frame + left/right overlapping crops (only when imgsz >= TILING_MIN_IMGSZ)
    "YOLO_TILING": True,
    "YOLO_TILING_MIN_IMGSZ": 640,
    "YOLO_TILE_FRACTION": 0.60,   # each crop covers 60% of the width -> 20% centre overlap
    "YOLO_MERGE_IOU": 0.45,       # duplicate-box suppression when merging the 3 views
    "THROTTLE_MIN_INTERVAL": 0.75,
    "THROTTLE_YOLO_IMAGE_SIZE": 320,
}

SEVERITY_STYLE = {
    "NORMAL": {"score": 0, "icon": ":material/normal:", "color": "#30d158"},
    "MEDIUM": {"score": 1, "icon": ":material/warning:", "color": "#ffd60a"},
    "HIGH": {"score": 2, "icon": ":material/error:", "color": "#ff9500"},
    "CRITICAL": {"score": 3, "icon": ":material/dangerous:", "color": "#ff3b30"},
}

VLM_RESULT_QUEUE: queue.Queue = queue.Queue()


# =============================================================================
# OFFLINE SQLITE BUFFER & GCP FIRESTORE SYNC THREAD
# =============================================================================
_DB_LOCK = threading.Lock()
_DB_READY = False


def db_connect() -> sqlite3.Connection:
    """Open the local buffer DB with a long timeout and no WAL side files."""
    conn = sqlite3.connect(CONFIG["DB_FILE"], timeout=30, check_same_thread=False)
    try:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=30000")
    except sqlite3.Error:
        pass
    return conn


def init_db() -> None:
    """Create the table once, under a lock, with retries. Never raises."""
    global _DB_READY
    if _DB_READY:
        return
    with _DB_LOCK:
        if _DB_READY:
            return
        last_exc: Optional[Exception] = None
        for _ in range(3):
            try:
                with db_connect() as conn:
                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS pending_events (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            timestamp REAL,
                            severity TEXT,
                            description TEXT,
                            camera_id TEXT,
                            synced INTEGER DEFAULT 0
                        )
                    """)
                    conn.commit()
                _DB_READY = True
                return
            except sqlite3.Error as exc:
                last_exc = exc
                time.sleep(0.5)
        print(f"[DB] init failed: {last_exc!r}", flush=True)


def save_event_locally(
    timestamp: float,
    severity: str,
    description: str,
    camera_id: str = "CAM_01",
) -> None:
    # Convert float timestamp to a human-readable string format
    formatted_ts = datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")

def init_db() -> None:
    """Create or safely migrate the local hazard database."""
    global _DB_READY

    if _DB_READY:
        return

    with _DB_LOCK:
        if _DB_READY:
            return

        last_exc = None

        for _ in range(3):
            try:
                with db_connect() as conn:

                    # Create table if it does not exist
                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS pending_events (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            timestamp REAL,
                            severity TEXT,
                            description TEXT,
                            camera_id TEXT DEFAULT 'CAM_01',
                            synced INTEGER NOT NULL DEFAULT 0
                        )
                    """)

                    # Inspect existing database columns
                    columns = {
                        row[1]
                        for row in conn.execute(
                            "PRAGMA table_info(pending_events)"
                        ).fetchall()
                    }

                    # Migrate old databases without deleting records
                    if "camera_id" not in columns:
                        conn.execute("""
                            ALTER TABLE pending_events
                            ADD COLUMN camera_id TEXT DEFAULT 'CAM_01'
                        """)

                    if "synced" not in columns:
                        conn.execute("""
                            ALTER TABLE pending_events
                            ADD COLUMN synced INTEGER NOT NULL DEFAULT 0
                        """)

                    # Repair NULL sync statuses
                    conn.execute("""
                        UPDATE pending_events
                        SET synced = 0
                        WHERE synced IS NULL
                    """)

                    conn.commit()

                _DB_READY = True
                print("[DB] Database initialized and migrated successfully.")
                return

            except sqlite3.Error as exc:
                last_exc = exc
                time.sleep(0.5)

        print(f"[DB] Database initialization failed: {last_exc!r}",
              flush=True)

   

def _probe_network(host: str, port: int, timeout: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def is_wifi_connected(host: str = "8.8.8.8", port: int = 53, timeout: float = 2) -> bool:
    if _probe_network(host, port, timeout):
        return True
    return _probe_network("1.1.1.1", 53, timeout)


@st.cache_resource(show_spinner=False)
def get_network_monitor() -> Dict[str, Any]:
    state: Dict[str, Any] = {"online": is_wifi_connected(timeout=1.5), "checked_at": time.time()}

    def _loop() -> None:
        while True:
            time.sleep(3.0)
            try:
                state["online"] = is_wifi_connected(timeout=1.5)
                state["checked_at"] = time.time()
            except Exception:
                pass

    threading.Thread(target=_loop, daemon=True).start()
    return state


def is_network_online() -> bool:
    return bool(get_network_monitor()["online"])


def sync_worker_loop() -> None:
    while True:
        if is_wifi_connected() and GCP_AVAILABLE and firestore is not None:
            try:
                init_db()
                db_client = firestore.Client(project=CONFIG["GCP_PROJECT_ID"], database="cybervision")
                with _DB_LOCK:
                    with db_connect() as conn:
                        cursor = conn.cursor()
                        cursor.execute(
                            "SELECT id, timestamp, severity, description, camera_id "
                            "FROM pending_events WHERE synced = 0"
                        )
                        unsynced_rows = cursor.fetchall()

                        for row in unsynced_rows:
                            event_id, ts, sev, desc, cam_id = row
                            doc_ref = db_client.collection("hazard_events").document(f"event_{event_id}")
                            doc_ref.set({
                                "timestamp": ts,
                                "severity": sev,
                                "description": desc,
                                "camera_id": cam_id,
                                "synced_at": firestore.SERVER_TIMESTAMP
                            })
                            cursor.execute("UPDATE pending_events SET synced = 1 WHERE id = ?", (event_id,))
                        conn.commit()
            except Exception as exc:
                print(f"[GCP sync] Firestore sync failed: {exc!r}", flush=True)

            flush_pending_cloud_uploads()
        time.sleep(10)


def start_sync_thread() -> None:
    if "sync_thread_started" not in st.session_state:
        init_db()  # logs and continues if the DB can't be opened
        sync_thread = threading.Thread(target=sync_worker_loop, daemon=True)
        sync_thread.start()
        st.session_state.sync_thread_started = True


# =============================================================================
# SESSION STATE & THEME
# =============================================================================
def init_session_state() -> None:
    defaults = {
        "dark_mode": False,
        "sound_enabled": True,
        "camera_running": False,
        "last_frame": None,
        "last_frame_rgb": None,
        "frames_processed": 0,
        "last_analyzed_frame": 0,
        "inference_count": 0,
        "alert_history": deque(maxlen=CONFIG["ALERT_HISTORY_MAX"]),
        "metrics_history": deque(maxlen=CONFIG["METRICS_HISTORY_MAX"]),
        "latency_history": deque(maxlen=CONFIG["LATENCY_HISTORY_MAX"]),
        "system_status": "STANDBY",
        "vlm_context": "READY",
        "last_error": "",
        "last_public_notice": "",
        "fps": 0.0,
        "last_frame_time": time.time(),
        "latest_detection": None,
        "yolo_severity": "NORMAL",
        "yolo_detector": None,
        "yolo_detection": None,
        "last_vlm_candidate_frame": None,
        "latest_vlm_text": "",
        "alarm_active": False,
        "vlm_in_progress": False,
        "last_triggered_alert_ts": 0.0,
        "active_hazard_toast": None,
        "active_page": "Dashboard",
        "throttle_active": False,
        "cpu_throttle_active": False,
        "ram_pressure_active": False,
        "last_mem_relief_ts": 0.0,
        "last_detection_run_ts": 0.0,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_data
def inject_custom_css() -> None:
    bg = "#fff7ed"
    panel_warm = "#fff3e6"
    text = "#1f2937"
    muted = "#6b7280"
    accent = "#f97316"
    accent_dark = "#c2410c"
    border = "#fed7aa"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"], .stApp {{
            background-color: {bg} !important;
            background:
                radial-gradient(circle at top left, rgba(249,115,22,0.18), transparent 32%),
                linear-gradient(135deg, {bg} 0%, #ffffff 45%, #fff1e6 100%) !important;
            color: {text} !important;
        }}

        .main .block-container {{
            padding-top: 0.4rem;
            padding-bottom: 1rem;
            max-width: 1600px;
        }}

        div[data-testid="stVerticalBlock"] {{
            gap: 0.55rem !important;
        }}

        [data-testid="stAlert"] {{
            padding: 0.5rem 0.9rem !important;
            margin-bottom: 0 !important;
        }}

        div[data-baseweb="select"] {{
            border-radius: 14px !important;
        }}

        div[data-baseweb="select"] > div {{
            background: rgba(255,255,255,0.95) !important;
            border: 1px solid {border} !important;
            color: {accent_dark} !important;
        }}

        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #ffffff 0%, {panel_warm} 100%) !important;
            border-right: 1px solid {border};
        }}

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {{
            color: {accent_dark} !important;
            font-weight: 900 !important;
        }}

        h1, h2, h3, h4, h5, h6, p, label, span {{
            color: {text};
        }}

        /* Labels / body text: Plus Jakarta Sans */
        html, body, .stApp,
        .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp button, .stApp input, .stApp textarea,
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *,
        [data-baseweb="select"] *, [data-baseweb="tab"],
        .hero-title, .pill, .brand-name, .brand-subtitle, .nav-section-label,
        .stats-panel-title, .dash-header-title, .dash-header-subtitle,
        .status-row, .profile-name, .profile-email, .hazard-toast {{
            font-family: 'Plus Jakarta Sans', sans-serif !important;
        }}

        /* Metric labels (Severity, Confidence, Frames, Hazards, CPU, RAM, Avg Latency):
           Plus Jakarta Sans. Selector is more specific than the generic p/label rule. */
        .stApp div[data-testid="stMetric"] [data-testid="stMetricLabel"],
        .stApp div[data-testid="stMetric"] [data-testid="stMetricLabel"] * {{
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-weight: 600 !important;
        }}

        /* Metric values (percentages, severity, counts, latency): JetBrains Mono */
        .stApp div[data-testid="stMetric"] [data-testid="stMetricValue"],
        .stApp div[data-testid="stMetric"] [data-testid="stMetricValue"] * {{
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 1.3rem !important;
            font-weight: 700 !important;
            line-height: 1.2 !important;
        }}

        .stApp div[data-testid="stMetric"] [data-testid="stMetricDelta"],
        .stApp div[data-testid="stMetric"] [data-testid="stMetricDelta"] * {{
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.75rem !important;
        }}

        .video-status-bar b,
        .status-pill-live,
        .mono-value {{
            font-family: 'JetBrains Mono', monospace !important;
        }}

        .muted {{
            color: {muted};
        }}

        .hero {{
            position: relative;
            padding: 0.45rem 1.1rem;
            background:
                linear-gradient(135deg, rgba(255,255,255,0.96), rgba(255,237,213,0.96)),
                radial-gradient(circle at top right, rgba(249,115,22,0.28), transparent 35%);
            border: 1px solid {border};
            border-radius: 20px;
            margin-bottom: 0.4rem;
            box-shadow: 0 10px 26px rgba(249,115,22,0.13);
            overflow: hidden;
        }}

        .hero-title {{
            font-size: 1.55rem;
            font-weight: 900;
            margin: 0.15rem 0 0 0;
            color: {accent_dark};
            letter-spacing: -0.03em;
        }}

        .pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            background: rgba(249,115,22,0.12);
            border: 1px solid rgba(249,115,22,0.35);
            color: {accent_dark};
            font-weight: 900;
            font-size: 0.7rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }}

        div[data-testid="stMetric"] {{
            background: rgba(255,255,255,0.94);
            border: 1px solid {border};
            border-radius: 12px;
            padding: 0.55rem 0.8rem;
            height: auto;
            min-height: 92px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            box-shadow: 0 6px 14px rgba(249,115,22,0.08);
        }}

        div[data-testid="stMetricValue"] {{
            color: {accent_dark};
            font-weight: 700;
        }}

        div[data-testid="stMetricDelta"] {{
            background: rgba(107, 114, 128, 0.12) !important;
            border-radius: 999px !important;
            padding: 0.05rem 0.5rem !important;
            width: fit-content;
        }}

        div[data-testid="stMetricDelta"],
        div[data-testid="stMetricDelta"] svg,
        div[data-testid="stMetricDelta"] span {{
            color: {muted} !important;
            fill: {muted} !important;
        }}

        .stButton > button {{
            border-radius: 14px;
            font-weight: 800;
            border: 1px solid #fb923c;
            background: linear-gradient(135deg, #fff7ed, #ffedd5);
            color: {accent_dark};
            box-shadow: 0 8px 18px rgba(249,115,22,0.12);
            transition: all 0.18s ease-in-out;
        }}

        .stButton > button:hover {{
            background: linear-gradient(135deg, #fed7aa, #fdba74);
            color: #7c2d12;
            border-color: {accent};
            transform: translateY(-1px);
        }}

        div[data-testid="stElementContainer"]:has(.hazard-toast),
        div[data-testid="stMarkdown"]:has(.hazard-toast),
        div[data-testid="stMarkdownContainer"]:has(.hazard-toast) {{
            opacity: 1 !important;
            filter: none !important;
            transform: none !important;
            transition: none !important;
        }}

        .hazard-toast {{
            position: fixed !important;
            top: 4rem;
            right: 1.1rem;
            z-index: 2147483647 !important;
            opacity: 1 !important;
            isolation: isolate;
            background: #ffffff;
            border: 1px solid {border};
            border-left: 7px solid {accent};
            border-radius: 18px;
            box-shadow: 0 18px 40px rgba(15, 23, 42, 0.22);
            padding: 1.1rem 1.3rem;
            width: auto;
            min-width: 340px;
            max-width: 420px;
        }}

        .hazard-toast .toast-severity {{
            display: flex;
            align-items: center;
            gap: 0.4rem;
            font-weight: 900;
            font-size: 1.15rem;
            color: #1f2937;
        }}

        .hazard-toast .toast-title {{
            font-weight: 700;
            font-size: 0.95rem;
            color: #1f2937;
            margin-top: 0.1rem;
        }}

        .hazard-toast .toast-line {{
            font-weight: 600;
            font-size: 0.92rem;
            line-height: 1.5;
            margin-top: 0.4rem;
            white-space: normal;
            word-break: break-word;
            overflow-wrap: break-word;
        }}

        .hazard-toast .toast-detection {{
            color: #2563eb;
        }}

        .hazard-toast .toast-action {{
            color: #1f2937;
            font-weight: 800;
        }}

        .hazard-toast .toast-meta {{
            color: {muted};
            font-size: 0.8rem;
            margin-top: 0.45rem;
        }}

        .stTabs {{
            margin-top: -0.3rem !important;
        }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 1.2rem !important;
        }}

        .stTabs [data-baseweb="tab-panel"] {{
            padding-top: 0.4rem !important;
        }}

        [data-testid="stSidebarContent"] {{
            display: flex !important;
            flex-direction: column !important;
            height: 100% !important;
        }}

        [data-testid="stSidebar"] div:has(.st-key-sidebar_bottom_block):not(.st-key-sidebar_bottom_block) {{
            display: flex !important;
            flex-direction: column !important;
            flex: 1 1 auto !important;
            min-height: 0 !important;
        }}

        [data-testid="stSidebarUserContent"] {{
            padding-bottom: 0.6rem !important;
        }}

        .st-key-sidebar_bottom_block {{
            margin-top: auto !important;
            flex: 0 0 auto !important;
            position: sticky !important;
            bottom: 0 !important;
            background: {panel_warm} !important;
            padding-top: 0.3rem;
            z-index: 5;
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
            font-weight: 900;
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
            border: 1px solid transparent !important;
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
            border: 1px solid {accent_dark} !important;
            box-shadow: 0 8px 18px rgba(249,115,22,0.30) !important;
        }}

        [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
            background: linear-gradient(135deg, {accent_dark}, #9a3412) !important;
            color: #ffffff !important;
        }}

        .sidebar-footer-divider {{
            border-top: 1px solid {border};
            margin: 1.2rem 0 0.9rem 0;
        }}

        .st-key-cpu_metric_high [data-testid="stMetricValue"],
        .st-key-ram_metric_high [data-testid="stMetricValue"] {{
            color: #ff3b30 !important;
        }}

        .st-key-cpu_metric_high [data-testid="stMetricDelta"],
        .st-key-ram_metric_high [data-testid="stMetricDelta"],
        .st-key-cpu_metric_high [data-testid="stMetricDelta"] span,
        .st-key-ram_metric_high [data-testid="stMetricDelta"] span,
        .st-key-cpu_metric_high [data-testid="stMetricDelta"] svg,
        .st-key-ram_metric_high [data-testid="stMetricDelta"] svg {{
            color: #ff3b30 !important;
            fill: #ff3b30 !important;
        }}
        .st-key-cpu_metric_high [data-testid="stMetricDelta"],
        .st-key-ram_metric_high [data-testid="stMetricDelta"] {{
            background: rgba(255, 59, 48, 0.12) !important;
        }}

        .st-key-cpu_metric_normal [data-testid="stMetricDelta"],
        .st-key-ram_metric_normal [data-testid="stMetricDelta"],
        .st-key-cpu_metric_normal [data-testid="stMetricDelta"] span,
        .st-key-ram_metric_normal [data-testid="stMetricDelta"] span,
        .st-key-cpu_metric_normal [data-testid="stMetricDelta"] svg,
        .st-key-ram_metric_normal [data-testid="stMetricDelta"] svg {{
            color: #16a34a !important;
            fill: #16a34a !important;
        }}
        .st-key-cpu_metric_normal [data-testid="stMetricDelta"],
        .st-key-ram_metric_normal [data-testid="stMetricDelta"] {{
            background: rgba(22, 163, 74, 0.12) !important;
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
            border: 1px solid {border};
            margin-bottom: 0.5rem;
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
            font-weight: 900;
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
            border: 1px solid;
            background: rgba(255,255,255,0.9);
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

        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: transparent !important;
            border: none !important;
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

        .muted {{
            color: {muted};
        }}
        /* ===== Dashboard-only larger fonts ===== */

        /* Section titles: ACTIVE MONITORING / SERVER SETUP / RESOURCES */
        .st-key-dashboard_page .stats-panel-title {{
            font-size: 0.80rem;
        }}

        /* Page header and status pill */
        .st-key-dashboard_page .dash-header-title {{
            font-size: 1.8rem;
        }}
        .st-key-dashboard_page .dash-header-subtitle {{
            font-size: 1.05rem;
        }}
        .st-key-dashboard_page .status-pill-live {{
            font-size: 0.9rem;
        }}

        /* RESOLUTION / INFERENCE / FPS bar */
        .st-key-dashboard_page .video-status-bar {{
            font-size: 0.9rem;
        }}

        /* Metric cards: a little taller and roomier for the bigger text */
        .st-key-dashboard_page div[data-testid="stMetric"] {{
            min-height: 112px;
            padding: 0.7rem 0.85rem;
        }}

        /* Metric labels: Severity, Confidence, Frames, Hazards, CPU, RAM, Avg Latency */
        .st-key-dashboard_page div[data-testid="stMetric"] [data-testid="stMetricLabel"],
        .st-key-dashboard_page div[data-testid="stMetric"] [data-testid="stMetricLabel"] * {{
            font-size: 1rem !important;
        }}

        /* Metric values: NORMAL, 0%, 46.60%, 97.98% */
        .st-key-dashboard_page div[data-testid="stMetric"] [data-testid="stMetricValue"],
        .st-key-dashboard_page div[data-testid="stMetric"] [data-testid="stMetricValue"] * {{
            font-size: 2.2rem !important;
        }}

        /* Small delta chips ("of 0", the CPU/RAM status icons) */
        .st-key-dashboard_page div[data-testid="stMetric"] [data-testid="stMetricDelta"],
        .st-key-dashboard_page div[data-testid="stMetric"] [data-testid="stMetricDelta"] * {{
            font-size: 0.9rem !important;
        }}

        /* "Alert sound" toggle and "Inference timeout target" label */
        .st-key-dashboard_page label p,
        .st-key-dashboard_page [data-testid="stWidgetLabel"] p {{
            font-size: 1.1rem !important;
        }}

        /* The "2.0s" dropdown text */
        .st-key-dashboard_page div[data-baseweb="select"] * {{
            font-size: 1.1rem !important;
        }}

        /* Red warning banners (CPU/RAM pressure) and status messages under the video */
        .st-key-dashboard_page [data-testid="stAlert"] p {{
            font-size: 1.1rem !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# AUDIO & NOTIFICATION DISPATCHER
# =============================================================================
def build_beep_wav_base64(duration: float = 0.35, freq: int = 1050, sample_rate: int = 44100) -> str:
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


def play_alert_sound() -> None:
    if not st.session_state.sound_enabled:
        return

    audio_b64 = build_beep_wav_base64(duration=0.45, freq=1100)
    audio_html = f"""
        <audio autoplay style="display:none;">
            <source src="data:audio/wav;base64,{audio_b64}" type="audio/wav">
        </audio>
    """
    st.markdown(audio_html, unsafe_allow_html=True)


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

    detection_line = f"The system detected clear signs of {hazard_word}."
    action_line = "Please evacuate from the area immediately."
    checked_time = datetime.now().strftime("%H:%M:%S")

    st.session_state.active_hazard_toast = {
        "severity": severity_norm,
        "alert_title": alert_title,
        "detection_line": detection_line,
        "action_line": action_line,
        "checked_time": checked_time,
        "triggered_at": now,
    }

    if severity_norm != "CRITICAL":
        play_alert_sound()


def render_custom_hazard_toast() -> None:
    toast_data = st.session_state.get("active_hazard_toast")
    if not toast_data:
        return

    if time.time() - toast_data["triggered_at"] > CONFIG["TOAST_DISPLAY_SECONDS"]:
        return

    st.markdown(
        f"""
        <div class="hazard-toast">
            <div class="toast-title">{toast_data['alert_title']}</div>
            <div class="toast-line toast-detection">{toast_data['detection_line']}</div>
            <div class="toast-line toast-action">{toast_data['action_line']}</div>
            <div class="toast-meta">Last checked: {toast_data['checked_time']}</div>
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
        try:
            # Non-blocking CPU & RAM reading
            cpu_val = float(psutil.cpu_percent(interval=None))
            ram_val = float(psutil.virtual_memory().percent)

            metrics = {
                "time": datetime.now().strftime("%H:%M:%S"),
                "cpu": cpu_val,
                "ram": ram_val,
            }

            if "metrics_history" in st.session_state:
                st.session_state.metrics_history.append(metrics)
            return metrics
        except Exception:
            return {
                "time": datetime.now().strftime("%H:%M:%S"),
                "cpu": 0.0,
                "ram": 0.0,
            }


class ResourceGovernor:
    @staticmethod
    def evaluate_pressure(metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """CPU and RAM are checked independently, so each can trigger its own protection."""
        metrics = metrics or SystemMonitor.get_metrics()
        cpu_hot = metrics["cpu"] >= CONFIG["CPU_THRESHOLD"]
        ram_hot = metrics["ram"] >= CONFIG["RAM_THRESHOLD"]
        return {
            "cpu": metrics["cpu"],
            "ram": metrics["ram"],
            "cpu_hot": cpu_hot,
            "ram_hot": ram_hot,
            "both": cpu_hot and ram_hot,
            "any": cpu_hot or ram_hot,
        }

    @staticmethod
    def apply_pressure_state(p: Dict[str, Any]) -> None:
        ss = st.session_state
        ss.cpu_throttle_active = p["cpu_hot"]
        ss.ram_pressure_active = p["ram_hot"]
        ss.throttle_active = p["any"]  # kept for existing consumers

        if p["both"]:
            ss.system_status = "CPU_RAM_PRESSURE"
        elif p["cpu_hot"]:
            ss.system_status = "CPU_PRESSURE"
        elif p["ram_hot"]:
            ss.system_status = "RAM_PRESSURE"
        else:
            ss.system_status = "HEALTHY"

        ss.vlm_context = "REDUCED" if p["any"] else "ACTIVE"
        if p["any"]:
            parts = []
            if p["cpu_hot"]:
                parts.append(f"CPU={p['cpu']:.1f}%")
            if p["ram_hot"]:
                parts.append(f"RAM={p['ram']:.1f}%")
            ss.last_public_notice = f"Resource pressure: {', '.join(parts)}. Protections active."

    @staticmethod
    def relieve_memory(min_gap: float = 5.0) -> None:
        """Memory-pressure handling: drop cached frames and force a GC pass."""
        now = time.time()
        if now - st.session_state.get("last_mem_relief_ts", 0.0) < min_gap:
            return
        st.session_state.last_mem_relief_ts = now
        st.session_state.last_vlm_candidate_frame = None
        gc.collect()

    @staticmethod
    def check_resource_pressure() -> None:
        ResourceGovernor.apply_pressure_state(ResourceGovernor.evaluate_pressure())

    @staticmethod
    def recommended_token_budget() -> int:
        metrics = SystemMonitor.get_metrics()
        worst = max(metrics["cpu"], metrics["ram"])

        if worst >= 85:
            return 128
        if worst >= 70:
            return 256
        if worst >= 50:
            return 512

        return 1024


# =============================================================================
# MULTI-CAMERA HANDLING & 3x3 MATRIX
# =============================================================================
@st.cache_resource(show_spinner=False)
def get_camera_caps() -> Dict[int, cv2.VideoCapture]:
    caps = {}
    for idx, src in enumerate(CONFIG["CAMERA_SOURCES"]):
        cap = cv2.VideoCapture(src)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            caps[idx] = cap
        else:
            cap.release()
    return caps


def release_camera() -> None:
    try:
        caps = get_camera_caps()
        for cap in caps.values():
            if cap and cap.isOpened():
                cap.release()
        get_camera_caps.clear()
    except Exception:
        pass


def create_blank_tile(width: int = 320, height: int = 240, label: str = "NO CAMERA DETECTED") -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(label, font, 0.45, 1)[0]
    text_x = (width - text_size[0]) // 2
    text_y = (height + text_size[1]) // 2

    cv2.putText(frame, label, (text_x, text_y), font, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (0, 0), (width - 1, height - 1), (40, 40, 40), 1)
    return frame


def construct_3x3_grid(active_frames: Dict[int, np.ndarray], tile_w: int = 320, tile_h: int = 240) -> np.ndarray:
    tiles = []
    for idx in range(9):
        cam_key = f"CAM_{idx+1:02d}"
        if idx in active_frames and active_frames[idx] is not None:
            tile = cv2.resize(active_frames[idx], (tile_w, tile_h))
            cv2.putText(tile, f"{cam_key} [LIVE]", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), (0, 255, 0), 1)
        else:
            tile = create_blank_tile(tile_w, tile_h, label=f"{cam_key}: NO CAMERA DETECTED")
        tiles.append(tile)

    row1 = np.hstack([tiles[0], tiles[1], tiles[2]])
    row2 = np.hstack([tiles[3], tiles[4], tiles[5]])
    row3 = np.hstack([tiles[6], tiles[7], tiles[8]])

    return np.vstack([row1, row2, row3])


class VideoCaptureManager:
    @staticmethod
    def capture_active_frames() -> Tuple[Dict[int, np.ndarray], Optional[np.ndarray]]:
        caps = get_camera_caps()
        active_frames = {}
        primary_frame = None

        if not caps:
            st.session_state.last_error = "No camera streams open."
            return {}, None

        for idx, cap in list(caps.items()):
            if cap.isOpened():
                for _ in range(2):
                    cap.grab()
                ret, frame = cap.read()
                if ret and frame is not None:
                    active_frames[idx] = frame
                    if primary_frame is None:
                        primary_frame = cv2.resize(frame, (CONFIG["FRAME_WIDTH"], CONFIG["FRAME_HEIGHT"]))

        return active_frames, primary_frame

    @staticmethod
    def placeholder_frame(message: str, subtext: str = "") -> np.ndarray:
        frame = np.zeros(
            (CONFIG["FRAME_HEIGHT"], CONFIG["FRAME_WIDTH"], 3),
            dtype=np.uint8
        )
        frame[:] = (22, 28, 55)

        cv2.putText(
            frame,
            message,
            (55, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 170),
            2,
        )

        if subtext:
            cv2.putText(
                frame,
                subtext,
                (55, 265),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (220, 220, 220),
                1,
            )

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
@st.cache_resource(show_spinner=False)
def load_yolo_model():
    if not YOLO_AVAILABLE:
        return None

    model_path = CONFIG["YOLO_MODEL_PATH"]
    if not os.path.exists(model_path):
        return None

    try:
        return YOLO(model_path)
    except Exception:
        return None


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

    # ------------------------------------------------------------------
    # Tiling helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _min_conf() -> float:
        return min(CONFIG["YOLO_CONFIDENCE"], CONFIG.get("YOLO_SMOKE_CONFIDENCE", CONFIG["YOLO_CONFIDENCE"]))

    @staticmethod
    def _class_conf(class_name: str) -> float:
        if "smoke" in class_name:
            return CONFIG.get("YOLO_SMOKE_CONFIDENCE", CONFIG["YOLO_CONFIDENCE"])
        return CONFIG["YOLO_CONFIDENCE"]

    @staticmethod
    def _box_iom(a: list, b: list) -> float:
        """Intersection over the SMALLER box (catches a box contained in a bigger one)."""
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
        area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
        smaller = min(area_a, area_b)
        return inter / smaller if smaller > 0 else 0.0

    @staticmethod
    def _box_iou(a: list, b: list) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
        area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    @classmethod
    def _merge_detections(cls, detections: list, iou_thr: float) -> list:
        """Class-wise NMS so the same flame seen in 2 views is reported once."""
        merged: list = []
        for class_name in sorted(set(d["class"] for d in detections)):
            is_smoke = "smoke" in class_name
            if is_smoke:
                # Largest first so a whole plume wins over its cropped fragments.
                key = lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])
            else:
                key = lambda d: d["confidence"]
            group = sorted((d for d in detections if d["class"] == class_name), key=key, reverse=True)
            kept: list = []
            for det in group:
                match = None
                for k in kept:
                    if cls._box_iou(det["box"], k["box"]) >= iou_thr or (
                        is_smoke and cls._box_iom(det["box"], k["box"]) >= 0.80
                    ):
                        match = k
                        break
                if match is None:
                    kept.append(det)
                elif is_smoke and det["confidence"] > match["confidence"]:
                    match["confidence"] = det["confidence"]  # keep the best evidence
            merged.extend(kept)
        return merged

    def _parse_result(
        self,
        result: Any,
        x_off: int = 0,
        crop_w: Optional[int] = None,
        cut_side: Optional[str] = None,
        cut_margin: int = 3,
    ) -> list:
        """Convert one Ultralytics result to dicts in FULL-FRAME coordinates.

        cut_side = "right" (left crop) or "left" (right crop) marks the artificial
        edge created by cropping. Boxes touching that edge are truncated objects,
        so they are dropped (the full-frame view or the other crop sees them whole).
        """
        out: list = []
        if result.boxes is None:
            return out
        names = result.names if hasattr(result, "names") else self.model.names

        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            if isinstance(names, dict):
                class_name = str(names.get(cls_id, cls_id)).lower()
            else:
                class_name = str(names[cls_id]).lower()

            if confidence < self._class_conf(class_name):
                continue

            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]

            # Drop truncated FIRE boxes at the crop seam; smoke plumes are large and
            # usually span the seam, so they are kept (duplicates removed in the merge).
            if "smoke" not in class_name:
                if cut_side == "right" and crop_w is not None and x2 >= crop_w - cut_margin:
                    continue
                if cut_side == "left" and x1 <= cut_margin:
                    continue

            out.append({
                "class": class_name,
                "confidence": confidence,
                "box": [x1 + x_off, y1, x2 + x_off, y2],
            })
        return out

    @staticmethod
    def _draw_detections(frame: np.ndarray, detections: list) -> np.ndarray:
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        thickness = max(2, int(round(min(h, w) / 300)))
        font_scale = max(0.45, min(h, w) / 700)
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            x1, x2 = max(0, x1), min(w - 1, x2)
            y1, y2 = max(0, y1), min(h - 1, y2)
            color = (0, 80, 255) if "fire" in det["class"] else (170, 170, 170)  # BGR
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
            label = f"{det['class']} {det['confidence']:.2f}"
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            ty = y1 if y1 - th - base >= 0 else y1 + th + base
            cv2.rectangle(annotated, (x1, ty - th - base), (x1 + tw + 4, ty), color, -1)
            cv2.putText(
                annotated, label, (x1 + 2, ty - base // 2),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA,
            )
        return annotated

    def detect(self, frame: np.ndarray, imgsz: Optional[int] = None) -> Dict[str, Any]:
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
            target_sz = imgsz or CONFIG["YOLO_IMAGE_SIZE"]
            h, w = frame.shape[:2]
            use_tiling = (
                CONFIG.get("YOLO_TILING", True)
                and target_sz >= CONFIG.get("YOLO_TILING_MIN_IMGSZ", 640)
                and w >= 2 * 64  # sanity guard for tiny frames
            )

            detections: list = []

            if use_tiling:
                frac = float(CONFIG.get("YOLO_TILE_FRACTION", 0.60))
                left_w = int(w * frac)
                right_off = int(w * (1.0 - frac))
                views = [
                    frame,
                    np.ascontiguousarray(frame[:, :left_w]),
                    np.ascontiguousarray(frame[:, right_off:]),
                ]
                results = self.model(
                    views,
                    imgsz=target_sz,
                    conf=self._min_conf(),
                    verbose=False,
                    device="cpu",
                )
                if not results:
                    return empty

                detections += self._parse_result(results[0])
                if len(results) > 1:
                    detections += self._parse_result(
                        results[1], x_off=0, crop_w=left_w, cut_side="right"
                    )
                if len(results) > 2:
                    detections += self._parse_result(
                        results[2], x_off=right_off, cut_side="left"
                    )
                detections = self._merge_detections(
                    detections, float(CONFIG.get("YOLO_MERGE_IOU", 0.45))
                )
            else:
                results = self.model(
                    frame,
                    imgsz=target_sz,
                    conf=self._min_conf(),
                    verbose=False,
                    device="cpu",
                )
                if not results:
                    return empty
                detections = self._parse_result(results[0])

            annotated = self._draw_detections(frame, detections) if detections else frame

            return {
                "detected": bool(detections),
                "detections": detections,
                "highest_confidence": (
                    max(d["confidence"] for d in detections)
                    if detections else 0.0
                ),
                "classes": sorted(set(d["class"] for d in detections)),
                "annotated_frame": annotated,
            }

        except Exception as exc:
            st.session_state.last_error = f"YOLO detection issue: {exc}"
            return empty

    @staticmethod
    def hazard_severity(yolo_result: Dict[str, Any]) -> str:
        if not yolo_result.get("detected"):
            return "NORMAL"

        highest = "NORMAL"
        for detection in yolo_result.get("detections", []):
            class_name = detection["class"].lower()
            confidence = detection["confidence"]

            # The YOLO confidence threshold is intentionally low so faint/early
            # smoke is not discarded before verification. Severity remains
            # confidence-aware so a weak detection does not automatically become critical.
            if "fire" in class_name:
                if confidence >= 0.60:
                    candidate = "CRITICAL"
                elif confidence >= 0.30:
                    candidate = "HIGH"
                else:
                    candidate = "MEDIUM"
            elif "smoke" in class_name:
                if confidence >= 0.55:
                    candidate = "HIGH"
                else:
                    candidate = "MEDIUM"
            else:
                continue

            if SEVERITY_STYLE[candidate]["score"] > SEVERITY_STYLE[highest]["score"]:
                highest = candidate

        return highest


# =============================================================================
# VISUAL FALLBACK DETECTION
# =============================================================================
class VisualFireSmokeDetector:
    @staticmethod
    def detect(frame: np.ndarray) -> Dict[str, Any]:
        if frame is None or frame.size == 0:
            return {
                "visual_severity": "NORMAL",
                "visual_keyword": "",
                "fire_ratio": 0.0,
                "smoke_ratio": 0.0,
            }

        bgr = frame
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)

        b, g, r = cv2.split(bgr)
        h, s, v = cv2.split(hsv)

        lower_skin = np.array([0, 133, 77], dtype=np.uint8)
        upper_skin = np.array([255, 173, 127], dtype=np.uint8)
        skin_mask = cv2.inRange(ycrcb, lower_skin, upper_skin)

        red_or_orange_hue = ((h <= 18) | (h >= 172))
        bright_saturated = (s >= 160) & (v >= 200)
        rgb_dominance = (r > 190) & (r > g * 1.25) & (r > b * 1.85) & (g > 60)
        non_skin = skin_mask == 0

        fire_pixels = red_or_orange_hue & bright_saturated & rgb_dominance & non_skin
        fire_mask = fire_pixels.astype(np.uint8) * 255

        kernel = np.ones((5, 5), np.uint8)
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_OPEN, kernel)
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_DILATE, kernel)

        low_saturation = s < 35
        mid_brightness = (v > 110) & (v < 200)
        gray_dominance = (
            (cv2.absdiff(r, g) < 18)
            & (cv2.absdiff(g, b) < 18)
        )

        smoke_pixels = low_saturation & mid_brightness & gray_dominance
        smoke_mask = smoke_pixels.astype(np.uint8) * 255

        total_pixels = frame.shape[0] * frame.shape[1]
        fire_ratio = float(cv2.countNonZero(fire_mask)) / total_pixels
        smoke_ratio = float(cv2.countNonZero(smoke_mask)) / total_pixels

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            fire_mask,
            connectivity=8,
        )

        largest_fire_area = 0
        if num_labels > 1:
            largest_fire_area = int(stats[1:, cv2.CC_STAT_AREA].max())

        largest_fire_ratio = largest_fire_area / total_pixels
        keyword = ""

        if fire_ratio >= 0.050 and largest_fire_ratio >= 0.040:
            severity = "CRITICAL"
            keyword = "visual_fire_critical"
        elif fire_ratio >= 0.025 and largest_fire_ratio >= 0.020:
            severity = "HIGH"
            keyword = "visual_fire_high"
        elif fire_ratio >= 0.010:
            severity = "MEDIUM"
            keyword = "visual_fire_medium"
        elif smoke_ratio >= 0.30:
            severity = "CRITICAL"
            keyword = "visual_smoke_critical"
        elif smoke_ratio >= 0.15:
            severity = "HIGH"
            keyword = "visual_smoke_high"
        elif smoke_ratio >= 0.06:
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
        }


# =============================================================================
# OLLAMA VLM INFERENCE (THREAD-SAFE ASYNC NON-BLOCKING)
# =============================================================================
class VLMInference:
    @staticmethod
    def query_blocking(
        frame: np.ndarray,
        token_budget: int = 1024,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Ask the VLM about ONE frame and wait for the answer.

        Returns {"success": bool, "text": str, "error": str}. Never raises.
        Used by the async worker and by benchmarking, where each test image
        must get its own fresh VLM result.
        """
        if not OLLAMA_AVAILABLE or ollama is None:
            return {"success": False, "text": "", "error": "Ollama Python package is not installed."}

        try:
            image_b64 = frame_to_base64_jpeg(frame)
            client = ollama.Client(timeout=timeout) if timeout else ollama
            response = client.chat(
                model=CONFIG["VLM_MODEL"],
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Analyze this camera frame specifically for FIRE and SMOKE. "
                            "Return exactly one category: NORMAL, MEDIUM, HIGH, or CRITICAL. "
                            "Treat faint, translucent, gray, white, or wispy smoke as valid smoke evidence when it forms a plume or cloud inconsistent with the background. "
                            "Use MEDIUM for light/faint smoke or an early warning. "
                            "Use HIGH for clear smoke, sustained smoke, burning material, or visible flame. "
                            "Use CRITICAL for active flames, heavy smoke, rapid fire spread, explosion, or immediate danger. "
                            "Do not require smoke to be dark or opaque. Do not classify people, skin, red clothing, walls, posters, steam-like background artifacts, or warm lighting as fire. "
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
                return {"success": True, "text": text, "error": ""}
            return {"success": False, "text": "", "error": "Ollama returned empty response."}
        except Exception as exc:
            return {"success": False, "text": "", "error": f"Ollama backend issue: {exc}"}

    @staticmethod
    def _async_worker(frame: np.ndarray, token_budget: int, timeout: Optional[float] = None) -> None:
        VLM_RESULT_QUEUE.put(VLMInference.query_blocking(frame, token_budget, timeout=timeout))

    @staticmethod
    def trigger_async_inference(frame: np.ndarray) -> None:
        if not OLLAMA_AVAILABLE:
            st.session_state.last_error = "Ollama Python package is not installed."
            return

        if st.session_state.get("vlm_in_progress", False):
            return

        # Halt background VLM operations under memory pressure
        if st.session_state.get("ram_pressure_active", False):
            return

        st.session_state.vlm_in_progress = True
        token_budget = ResourceGovernor.recommended_token_budget()
        thread = threading.Thread(
            target=VLMInference._async_worker,
            args=(frame.copy(), token_budget),
            daemon=True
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
        st.session_state.last_error = "hazard_rules.yar not found."
        return None

    return yara.compile(filepath=CONFIG["YARA_RULE_PATH"])


class YARAVerifier:
    @staticmethod
    def verify(
        vlm_text: str,
        visual_result: Dict[str, Any],
        yolo_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        yolo_result = yolo_result or {}
        yara_severity = "NORMAL"
        matched_rule = "no_yara_match"

        if YARA_AVAILABLE and vlm_text:
            try:
                rules = compile_yara_rules()
                matches = rules.match(data=vlm_text.encode("utf-8", errors="ignore")) if rules else []
                if matches:
                    best_score = -1
                    for match in matches:
                        severity = str(match.meta.get("severity", "NORMAL")).upper()
                        score = SEVERITY_STYLE.get(severity, SEVERITY_STYLE["NORMAL"])["score"]
                        if score > best_score:
                            best_score = score
                            yara_severity = severity
                            matched_rule = match.rule
            except Exception:
                yara_severity = "NORMAL"
                matched_rule = "yara_verification_unavailable"

        yolo_severity = YOLOFireSmokeDetector.hazard_severity(yolo_result)
        visual_severity = visual_result.get("visual_severity", "NORMAL")
        yolo_score = SEVERITY_STYLE[yolo_severity]["score"]
        yara_score = SEVERITY_STYLE[yara_severity]["score"]
        visual_score = SEVERITY_STYLE[visual_severity]["score"]

        # YOLO is the primary fire/smoke detector. VLM + YARA verify the
        # visual evidence; neither is allowed to erase a real YOLO detection.
        final_severity = yolo_severity
        matched_source = "YOLO" if yolo_score > 0 else "YARA"
        matched_keyword = "yolo_detection" if yolo_score > 0 else matched_rule

        if yara_score > SEVERITY_STYLE[final_severity]["score"]:
            final_severity = yara_severity
            matched_source = "YOLO+YARA" if yolo_score > 0 else "YARA"
            matched_keyword = matched_rule

        # Visual fallback can raise a result only when YOLO is unavailable.
        if not yolo_result.get("model_available", False) and visual_score > SEVERITY_STYLE[final_severity]["score"]:
            final_severity = visual_severity
            matched_source = "VISUAL_FALLBACK"
            matched_keyword = visual_result.get("visual_keyword", "visual_detection")

        is_hazard = final_severity != "NORMAL"

        # Use actual YOLO confidence where available rather than a fixed
        # severity-to-confidence number. VLM/YARA-only results retain a
        # conservative severity-derived certainty.
        yolo_conf = float(yolo_result.get("highest_confidence", 0.0) or 0.0)
        if yolo_score > 0 and yolo_conf > 0:
            confidence = min(0.99, max(0.15, yolo_conf))
        else:
            confidence = {
                "NORMAL": 0.10,
                "MEDIUM": 0.64,
                "HIGH": 0.82,
                "CRITICAL": 0.92,
            }[final_severity]

        return {
            "severity": final_severity,
            "is_hazard": is_hazard,
            "confidence": confidence,
            "matched_keyword": matched_keyword,
            "matched_source": matched_source,
            "yara_severity": yara_severity,
            "visual_severity": visual_severity,
            "yolo_severity": yolo_severity,
            "fire_ratio": visual_result.get("fire_ratio", 0.0),
            "smoke_ratio": visual_result.get("smoke_ratio", 0.0),
            "yara_available": YARA_AVAILABLE,
        }


# =============================================================================
# GOOGLE CLOUD FORENSIC BACKUP & LOCAL BUFFER
# =============================================================================
def _queue_image_for_later_upload(frame: np.ndarray, alert: Dict[str, Any]) -> None:
    try:
        pending_dir = CONFIG["PENDING_UPLOADS_DIR"]
        os.makedirs(pending_dir, exist_ok=True)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        severity = alert.get("severity", "UNKNOWN")
        base_name = f"{severity}_{stamp}"

        ok, buffer = cv2.imencode(".jpg", frame)
        if not ok:
            return

        with open(os.path.join(pending_dir, f"{base_name}.jpg"), "wb") as f:
            f.write(buffer.tobytes())

        with open(os.path.join(pending_dir, f"{base_name}.json"), "w") as f:
            json.dump(alert, f, default=str)
    except Exception:
        pass


def flush_pending_cloud_uploads() -> None:
    if not GCP_AVAILABLE or storage is None:
        return
    if CONFIG["GCP_BUCKET"] == "your-gcp-bucket-name":
        return

    pending_dir = CONFIG["PENDING_UPLOADS_DIR"]
    if not os.path.isdir(pending_dir):
        return

    try:
        client = storage.Client(project=CONFIG["GCP_PROJECT_ID"])
        bucket = client.bucket(CONFIG["GCP_BUCKET"])
    except Exception as exc:
        print(f"[GCP sync] Storage client failed: {exc!r}", flush=True)
        return

    for filename in sorted(os.listdir(pending_dir)):
        if not filename.endswith(".jpg"):
            continue

        base_name = filename[:-4]
        image_path = os.path.join(pending_dir, filename)
        meta_path = os.path.join(pending_dir, f"{base_name}.json")

        try:
            with open(image_path, "rb") as f:
                image_bytes = f.read()

            bucket.blob(f"cybervision_alerts/{base_name}.jpg").upload_from_string(
                image_bytes, content_type="image/jpeg"
            )

            if os.path.isfile(meta_path):
                with open(meta_path, "r") as f:
                    meta_text = f.read()
                bucket.blob(f"cybervision_alerts/{base_name}.json").upload_from_string(
                    meta_text, content_type="application/json"
                )
                os.remove(meta_path)

            os.remove(image_path)
        except Exception as exc:
            print(f"[GCP sync] Upload of {filename} failed: {exc!r}", flush=True)
            continue


def upload_to_google_cloud_async(frame: np.ndarray, alert: Dict[str, Any]) -> None:
    def _worker():
        save_event_locally(
            time.time(),
            alert.get("severity", "UNKNOWN"),
            alert.get("description", ""),
            camera_id="CAM_01"
        )

        if not GCP_AVAILABLE or storage is None:
            return

        if CONFIG["GCP_BUCKET"] == "your-gcp-bucket-name":
            return

        if not is_wifi_connected():
            _queue_image_for_later_upload(frame, alert)
            return

        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            severity = alert.get("severity", "UNKNOWN")

            image_name = f"cybervision_alerts/{severity}_{timestamp}.jpg"
            log_name = f"cybervision_alerts/{severity}_{timestamp}.json"

            ok, buffer = cv2.imencode(".jpg", frame)
            if not ok:
                return

            client = storage.Client(project=CONFIG["GCP_PROJECT_ID"])
            bucket = client.bucket(CONFIG["GCP_BUCKET"])

            image_blob = bucket.blob(image_name)
            image_blob.upload_from_string(buffer.tobytes(), content_type="image/jpeg")

            log_blob = bucket.blob(log_name)
            log_blob.upload_from_string(str(alert), content_type="application/json")
        except Exception:
            _queue_image_for_later_upload(frame, alert)

    threading.Thread(target=_worker, daemon=True).start()


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def determine_hazard_title(latest: Dict[str, Any]) -> str:
    if not latest or latest.get("severity") == "NORMAL":
        return "Environment is Safe"

    classes = [c.lower() for c in latest.get("yolo_classes", "").split(",") if c.strip()]
    description = latest.get("description", "").lower()
    keyword = str(latest.get("matched_keyword", "")).lower()

    if classes:
        return "Fire Detected" if any("fire" in item for item in classes) else "Smoke Detected"

    has_fire = (
        any("fire" in item for item in classes)
        or "fire" in description
        or "fire" in keyword
        or latest.get("fire_ratio", 0) > 0.010
    )

    has_smoke = (
        any("smoke" in item for item in classes)
        or "smoke" in description
        or "smoke" in keyword
        or latest.get("smoke_ratio", 0) > 0.10
    )

    if has_fire:
        return "Fire Detected"
    if has_smoke:
        return "Smoke Detected"

    if "fire" in description or "fire" in keyword:
        return "Fire Detected"

    return "Smoke Detected"


# =============================================================================
# DETECTION PIPELINE
# =============================================================================
def run_detection_pipeline(
    frame: np.ndarray,
    wait_for_vlm: bool = False,
    vlm_timeout: float = 120.0,
) -> Dict[str, Any]:
    """Run YOLO + visual + VLM + YARA on one frame.

    Live dashboard: wait_for_vlm=False (default). The VLM runs in a background
    thread, so the verdict uses the most recent *earlier* VLM answer.

    Benchmarking: wait_for_vlm=True. Blocks until THIS frame's VLM answer is
    back and never reuses the previous image's text. Note this still raises
    alerts, sounds and cloud uploads; for pure evaluation prefer evaluate_frame().
    """
    if frame is None or frame.size == 0:
        return {
            "annotated_frame": frame,
            "yolo": {"detected": False, "detections": [], "model_available": False},
            "alert": {
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "description": "NORMAL: Camera stream starting...",
                "success": True, "latency": 0.0, "verified": False,
                "yolo_detected": False, "yolo_classes": "", "yolo_confidence": 0.0,
                "severity": "NORMAL", "is_hazard": False, "confidence": 0.0,
                "matched_keyword": "none", "matched_source": "SYSTEM",
                "yara_severity": "NORMAL", "visual_severity": "NORMAL",
                "fire_ratio": 0.0, "smoke_ratio": 0.0, "yara_available": YARA_AVAILABLE,
            },
        }

    start_time = time.time()
    metrics = SystemMonitor.get_metrics()
    pressure = ResourceGovernor.evaluate_pressure(metrics)
    ResourceGovernor.apply_pressure_state(pressure)
    cpu_throttled = pressure["cpu_hot"]
    ram_pressured = pressure["ram_hot"]

    # RAM protection: free cached frames and collect garbage
    if ram_pressured:
        ResourceGovernor.relieve_memory()

    VLMInference.drain_worker_queue()

    # CPU protection: rate-limit detection and reuse the last valid result
    min_interval = CONFIG["THROTTLE_MIN_INTERVAL"] if cpu_throttled else 0.0
    last_run = st.session_state.get("last_detection_run_ts", 0.0)
    if cpu_throttled and not wait_for_vlm and (start_time - last_run) < min_interval:
        cached_yolo = st.session_state.get("yolo_detection") or {
            "detected": False, "detections": [], "model_available": False,
            "annotated_frame": frame, "highest_confidence": 0.0, "classes": [],
        }
        cached_alert = dict(st.session_state.get("latest_detection") or {})
        cached_alert["timestamp"] = datetime.now().strftime("%H:%M:%S")
        cached_alert["throttled"] = True
        return {
            "annotated_frame": cached_yolo.get("annotated_frame", frame),
            "yolo": cached_yolo,
            "alert": cached_alert,
        }

    st.session_state.last_detection_run_ts = start_time
    # A smaller input helps both CPU load and memory use
    yolo_imgsz = (
        CONFIG["THROTTLE_YOLO_IMAGE_SIZE"]
        if (cpu_throttled or ram_pressured)
        else CONFIG["YOLO_IMAGE_SIZE"]
    )

    visual_result = VisualFireSmokeDetector.detect(frame)

    yolo_detector = st.session_state.get("yolo_detector")
    if yolo_detector is None:
        yolo_detector = YOLOFireSmokeDetector()
        st.session_state.yolo_detector = yolo_detector

    yolo_result = yolo_detector.detect(frame, imgsz=yolo_imgsz)
    yolo_result["model_available"] = yolo_detector.available
    st.session_state.yolo_detection = yolo_result

    yolo_severity = yolo_detector.hazard_severity(yolo_result)
    st.session_state.yolo_severity = yolo_severity

    # Trigger Moondream when YOLO sees fire/smoke. If YOLO misses it, the
    # visual smoke signal can also request verification. Periodic VLM checks
    # are intentionally limited to avoid overwhelming the CPU-only laptop.
    candidate_hazard = (
        yolo_result.get("detected", False)
        or visual_result.get("visual_severity", "NORMAL") != "NORMAL"
    )
    frame_number = st.session_state.frames_processed
    # CPU pressure skips the periodic VLM sweep; confirmed candidates are still verified
    periodic_check = (frame_number % 30 == 0) and not cpu_throttled
    analyze_this_frame = candidate_hazard or periodic_check

    vlm_error = ""
    if wait_for_vlm:
        # Evaluation mode: block for THIS frame's VLM result. Clear first so the
        # previous image's text can never leak into this verdict, and do not
        # substitute "NORMAL" if the call fails (that would hide the failure).
        st.session_state.latest_vlm_text = ""
        vlm_res = VLMInference.query_blocking(frame, timeout=vlm_timeout)
        if vlm_res["success"]:
            st.session_state.latest_vlm_text = vlm_res["text"]
            st.session_state.inference_count += 1
            st.session_state.last_error = ""
        else:
            vlm_error = vlm_res["error"]
            st.session_state.last_error = vlm_error
        vlm_text = st.session_state.latest_vlm_text
    else:
        # RAM pressure blocks the VLM entirely (also enforced inside trigger_async_inference)
        if analyze_this_frame and not ram_pressured:
            VLMInference.trigger_async_inference(frame)

        vlm_text = st.session_state.get("latest_vlm_text", "")
        if not vlm_text:
            vlm_text = "NORMAL: Monitoring active."

    verdict = YARAVerifier.verify(vlm_text, visual_result, yolo_result)

    latency = time.time() - start_time
    st.session_state.latency_history.append(latency)

    detection_text = "No YOLO detection"
    if yolo_result.get("detected"):
        detection_text = ", ".join(
            f"{d['class']} {d['confidence']:.0%}"
            for d in yolo_result.get("detections", [])
        )

    vlm_label = vlm_text or (f"UNAVAILABLE ({vlm_error})" if vlm_error else "")
    public_description = f"YOLO: {detection_text}. VLM: {vlm_label}"

    alert = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "description": public_description,
        "success": True,
        "latency": latency,
        "verified": verdict["is_hazard"],
        "yolo_detected": yolo_result.get("detected", False),
        "yolo_classes": ", ".join(yolo_result.get("classes", [])),
        "yolo_confidence": yolo_result.get("highest_confidence", 0.0),
        "vlm_waited": wait_for_vlm,
        "vlm_error": vlm_error,
        **verdict,
    }

    st.session_state.alert_history.append(alert)
    st.session_state.latest_detection = alert

    hazard_title = determine_hazard_title(alert)
    dispatch_hazard_alerts(alert["severity"], hazard_title)
    play_critical_alarm(alert["severity"] == "CRITICAL")

    if verdict["is_hazard"]:
        upload_to_google_cloud_async(frame, alert)

    return {
        "annotated_frame": yolo_result.get("annotated_frame", frame),
        "yolo": yolo_result,
        "alert": alert,
    }


def evaluate_frame(
    frame: np.ndarray,
    wait_for_vlm: bool = True,
    vlm_timeout: float = 120.0,
    yolo_imgsz: Optional[int] = None,
    vlm_token_budget: int = 1024,
) -> Dict[str, Any]:
    """Evaluate ONE image for benchmarking.

    - Waits for this image's own VLM answer (no stale latest_vlm_text).
    - Does not use st.session_state and has no side effects: no alerts, sounds,
      SQLite writes or cloud uploads.
    - Uses a fixed VLM context size so results do not vary with CPU/RAM load.
    - If the VLM fails, vlm_ok is False and vlm_text is "" (never faked as NORMAL).
    """
    visual_result = VisualFireSmokeDetector.detect(frame)

    detector = YOLOFireSmokeDetector()
    yolo_result = detector.detect(frame, imgsz=yolo_imgsz)
    yolo_result["model_available"] = detector.available

    vlm_text, vlm_error, vlm_ok = "", "", False
    vlm_latency = 0.0
    if wait_for_vlm:
        t0 = time.time()
        res = VLMInference.query_blocking(frame, token_budget=vlm_token_budget, timeout=vlm_timeout)
        vlm_latency = time.time() - t0
        vlm_ok = bool(res["success"])
        vlm_text = res["text"] if vlm_ok else ""
        vlm_error = "" if vlm_ok else res["error"]

    verdict = YARAVerifier.verify(vlm_text, visual_result, yolo_result)

    return {
        **verdict,
        "yolo_detected": yolo_result.get("detected", False),
        "yolo_classes": list(yolo_result.get("classes", [])),
        "yolo_confidence": yolo_result.get("highest_confidence", 0.0),
        "yolo_detections": yolo_result.get("detections", []),
        "vlm_text": vlm_text,
        "vlm_ok": vlm_ok,
        "vlm_error": vlm_error,
        "vlm_latency": vlm_latency,
    }


# =============================================================================
# SIDEBAR
# =============================================================================
def render_sidebar_profile() -> None:
    st.markdown("<div class='sidebar-footer-divider'></div>", unsafe_allow_html=True)

    user_name = getattr(st.user, "name", None) or "Signed in"
    user_email = getattr(st.user, "email", "") or ""

    initial = (user_email[:1] if user_email else user_name[:1] or "?").upper()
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
                     @amp;Chrystina Chin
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
                    f".streamlit/secrets.toml. Details: {exc}"
                )


@st.fragment(run_every=3.0)
def render_sidebar_status() -> None:
    cam_running = st.session_state.camera_running
    wifi_online = is_network_online()
    cloud_sync = wifi_online and GCP_AVAILABLE

    st.markdown(
        f"""
        <div class="status-footer">
            <div class="status-row">
                <span class="status-dot" style="background:{'#30d158' if cam_running else '#ff3b30'};"></span>
                Camera {"running" if cam_running else "stopped"}
            </div>
            <div class="status-row">
                <span class="status-dot" style="background:{'#30d158' if wifi_online else '#ffd60a'};"></span>
                Network {"online" if wifi_online else "offline"}
            </div>
            <div class="status-row">
                <span class="status-dot" style="background:{'#30d158' if cloud_sync else '#ffd60a'};"></span>
                Data synced {"to cloud" if cloud_sync else "locally"}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_nav() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-block">
                <div class="brand-icon">🔥</div>
                <div>
                    <div class="brand-name">CyberVision</div>
                    <div class="brand-subtitle"> by Chrystina Chin</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        render_sidebar_status()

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


@st.fragment(run_every=1.0)
def _render_resources_live() -> None:
    metrics = SystemMonitor.get_metrics()
    cpu_high = metrics["cpu"] >= CONFIG["CPU_THRESHOLD"]
    ram_high = metrics["ram"] >= CONFIG["RAM_THRESHOLD"]
    cpu_delta = ":material/high:" if cpu_high else ":material/normal:"
    ram_delta = ":material/high:" if ram_high else ":material/normal:"

    m1, m2 = st.columns(2)
    with m1:
        with st.container(key="cpu_metric_high" if cpu_high else "cpu_metric_normal"):
            st.metric("CPU", f"{metrics['cpu']:.1f}%", cpu_delta)
    with m2:
        with st.container(key="ram_metric_high" if ram_high else "ram_metric_normal"):
            st.metric("RAM", f"{metrics['ram']:.1f}%", ram_delta)

    if st.session_state.latency_history:
        avg_latency = sum(st.session_state.latency_history) / len(st.session_state.latency_history)
        st.metric("Avg Latency", f"{avg_latency * 1000:.0f} ms")
    else:
        st.metric("Avg Latency", "—")


def render_dashboard_settings_panel() -> None:
    with st.container():
        st.markdown("<div class='stats-panel-title'>Server Setup</div>", unsafe_allow_html=True)

        st.session_state.sound_enabled = st.toggle(
            "Alert sound",
            value=st.session_state.sound_enabled,
        )

        timeout_option = st.selectbox(
            "Inference timeout target",
            ["1.0s", "2.0s", "3.0s", "4.0s", "5.0s"],
            index=1,
            key="inference_timeout_select"
        )
        CONFIG["INFERENCE_TIMEOUT"] = float(timeout_option.replace("s", ""))

        st.markdown("<div style='height: 0.3rem;'></div>", unsafe_allow_html=True)
        st.markdown("<div class='stats-panel-title'>Resources</div>", unsafe_allow_html=True)

        _render_resources_live()


# =============================================================================
# DASHBOARD COMPONENTS
# =============================================================================
@st.fragment(run_every=1.0)
def render_dashboard_header() -> None:
    cam_running = st.session_state.camera_running
    yolo_ready = is_yolo_model_available()

    pressure = ResourceGovernor.evaluate_pressure()

    if cam_running and pressure["both"]:
        pill_text, pill_color = "CPU + RAM THROTTLED", "#ff3b30"
    elif cam_running and pressure["cpu_hot"]:
        pill_text, pill_color = "CPU THROTTLED", "#ff3b30"
    elif cam_running and pressure["ram_hot"]:
        pill_text, pill_color = "MEMORY PRESSURE", "#ff3b30"
    elif cam_running and yolo_ready:
        pill_text, pill_color = "ACTIVE MODE", "#30d158"
    elif cam_running:
        pill_text, pill_color = "FALLBACK MODE", "#ffd60a"
    else:
        pill_text, pill_color = "STANDBY", "#eab308"

    st.markdown(
        f"""
        <div class="dash-header">
            <div>
                <div class="dash-header-title">Live Camera Feeds</div>
                <div class="dash-header-subtitle">Real-time AI fire &amp; smoke detection and alerting.</div>
            </div>
            <div class="status-pill-live" style="border-color:{pill_color}66; color:{pill_color};">
                <span class="status-pill-dot" style="background:{pill_color};"></span>
                {pill_text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_live_stats_body() -> None:
    latest = st.session_state.get("latest_detection") or {}

    severity = str((st.session_state.get("latest_detection") or {}).get("severity", st.session_state.get("yolo_severity", "NORMAL"))).upper()
    if severity not in SEVERITY_STYLE:
        severity = "NORMAL"

    total = len(st.session_state.alert_history)
    hazards = sum(1 for item in st.session_state.alert_history if item["is_hazard"])
    confidence = (latest.get("confidence", 0) * 100 if latest else 0)

    with st.container():
        st.markdown("<div class='stats-panel-title'>Active Monitoring</div>", unsafe_allow_html=True)

        r1c1, r1c2 = st.columns(2)
        with r1c1:
            with st.container(key=f"severity_metric_{severity.lower()}"):
                st.metric("Severity", severity)
        r1c2.metric("Confidence", f"{confidence:.0f}%")

        r2c1, r2c2 = st.columns(2)
        r2c1.metric("Frames", st.session_state.frames_processed)
        r2c2.metric("Hazards", hazards, f"of {total}")


def render_live_stats_panel() -> None:
    refresh = 0.5 if st.session_state.get("camera_running") else None
    st.fragment(_render_live_stats_body, run_every=refresh)()


def render_video_status_bar() -> None:
    fps = st.session_state.get("fps", 0.0)
    avg_latency = (
        sum(st.session_state.latency_history) / len(st.session_state.latency_history)
        if st.session_state.latency_history else 0.0
    )
    resolution = f"{CONFIG['FRAME_WIDTH']}x{CONFIG['FRAME_HEIGHT']}"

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


def render_resource_trend_preview() -> None:
    metrics_df = pd.DataFrame(list(st.session_state.metrics_history))
    if metrics_df.empty:
        st.info("No resource metrics yet.")
        return
    metrics_df = metrics_df.set_index("time")
    st.line_chart(metrics_df[["cpu", "ram"]], height=180)


# =============================================================================
# LIVE VIDEO STREAM (FULL-WIDTH 3x3 MATRIX)
# =============================================================================
def render_video_frame(video_placeholder, status_placeholder) -> None:
    render_custom_hazard_toast()

    if not st.session_state.get("camera_running", False):
        if st.session_state.get("last_frame_rgb") is not None:
            video_placeholder.image(st.session_state.last_frame_rgb, use_container_width=True)
        else:
            video_placeholder.image(
                VideoCaptureManager.placeholder_frame("Camera Stopped", "Click Start to begin monitoring."),
                use_container_width=True,
            )
        return

    active_frames, primary_frame = VideoCaptureManager.capture_active_frames()

    if primary_frame is None and not active_frames:
        status_placeholder.error("Camera unavailable.")
        return

    current_time = time.time()
    last_time = st.session_state.get("last_frame_time", current_time)
    fps = 1 / max(current_time - last_time, 0.001)

    st.session_state.fps = fps
    st.session_state.last_frame_time = current_time
    st.session_state.frames_processed += 1

    pipeline_result = run_detection_pipeline(primary_frame)

    if 0 in active_frames and pipeline_result.get("annotated_frame") is not None:
        active_frames[0] = pipeline_result["annotated_frame"]

    grid_matrix = construct_3x3_grid(active_frames)

    severity = st.session_state.get("yolo_severity", "NORMAL")

    yolo_result = pipeline_result.get("yolo", {})
    yolo_status = "DETECTED" if yolo_result.get("detected") else "CLEAR"

    hud_line_1 = f"FPS: {fps:.1f} | YOLO: {yolo_status}"
    hud_line_2 = f"INF: {st.session_state.get('inference_count', 0)} | STATUS: {severity}"

    overlay = grid_matrix.copy()
    cv2.rectangle(overlay, (10, 10), (430, 82), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.50, grid_matrix, 0.50, 0, grid_matrix)

    cv2.putText(grid_matrix, hud_line_1, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 2)
    cv2.putText(grid_matrix, hud_line_2, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 2)

    grid_rgb = cv2.cvtColor(grid_matrix, cv2.COLOR_BGR2RGB)
    st.session_state.last_frame_rgb = grid_rgb

    video_placeholder.image(grid_rgb, channels="RGB", use_container_width=True)

    if not YOLO_AVAILABLE:
        status_placeholder.error("Ultralytics is not installed.")
    elif not is_yolo_model_available():
        status_placeholder.error("YOLO model not found.")
    elif yolo_result.get("detected"):
        detections = ", ".join(f"{d['class']} ({d['confidence']:.0%})" for d in yolo_result.get("detections", []))
        status_placeholder.error(f"YOLO detection: {detections}")
    else:
        status_placeholder.success("Live camera monitoring active...")


@st.fragment(run_every=0.75 if st.session_state.get("throttle_active") else 0.1)
def live_camera_fragment(video_container, status_container):
    render_video_frame(video_container, status_container)


def render_video_feed() -> None:
    header_col, btn_col1, btn_col2 = st.columns([6, 1, 1])

    with btn_col1:
        if st.button("Start", icon=":material/play_arrow:", use_container_width=True, disabled=st.session_state.camera_running, key="start_cam_btn"):
            st.session_state.camera_running = True
            st.session_state.last_error = ""
            st.session_state.last_vlm_candidate_frame = None
            st.session_state.latest_vlm_text = ""
            st.session_state.last_frame_time = time.time()
            st.session_state.latest_detection = None
            st.session_state.yolo_severity = "NORMAL"
            st.session_state.alarm_active = False

            if st.session_state.get("yolo_detector") is None:
                st.session_state.yolo_detector = YOLOFireSmokeDetector()

            st.rerun()

    with btn_col2:
        if st.button("Stop", icon=":material/stop:", use_container_width=True, disabled=not st.session_state.camera_running, key="stop_cam_btn"):
            st.session_state.camera_running = False
            st.session_state.yolo_severity = "NORMAL"
            st.session_state.alarm_active = False
            release_camera()
            st.rerun()

    video_placeholder = st.empty()
    status_placeholder = st.empty()

    if not st.session_state.camera_running:
        if st.session_state.get("last_frame_rgb") is not None:
            video_placeholder.image(st.session_state.last_frame_rgb, use_container_width=True)
        else:
            video_placeholder.image(
                VideoCaptureManager.placeholder_frame("Camera Stopped", "Click Start to begin monitoring."),
                use_container_width=True,
            )
        return

    live_camera_fragment(video_placeholder, status_placeholder)


def _build_forensic_display_df() -> Optional[pd.DataFrame]:
    if not st.session_state.alert_history:
        return None

    df = pd.DataFrame(list(st.session_state.alert_history))

    rename_map = {
        "timestamp": "Time Captured",
        "severity": "Threat Level",
        "description": "Summary",
        "confidence": "Certainty",
        "yolo_classes": "Objects Spotted",
        "matched_source": "Detection Engine",
        "latency": "Response Time (sec)",
    }

    available_cols = [c for c in rename_map.keys() if c in df.columns]
    display_df = df[available_cols].copy()

    if "confidence" in display_df.columns:
        display_df["confidence"] = (display_df["confidence"] * 100).round(0).astype(int).astype(str) + "%"

    if "latency" in display_df.columns:
        display_df["latency"] = display_df["latency"].round(2)

    if "yolo_classes" in display_df.columns:
        display_df["yolo_classes"] = display_df["yolo_classes"].replace("", "None detected")

    display_df = display_df.rename(columns=rename_map)
    return display_df


def _get_saved_hazard_history() -> pd.DataFrame:
    """Read locally persisted hazard events for the Data Logs table."""
    init_db()
    try:
        with _DB_LOCK:
            with db_connect() as conn:
                rows = conn.execute(
                    "SELECT id, timestamp, severity, description, synced FROM pending_events ORDER BY id DESC"
                ).fetchall()
    except Exception as exc:
        st.error(f"Unable to read the local hazard database: {exc}")
        rows = []

    pending_dir = CONFIG["PENDING_UPLOADS_DIR"]
    records = []
    for event_id, timestamp, severity, description, synced in rows:
        stamp = str(timestamp or "")
        snapshot = "—"
        # Offline image backups use a severity_timestamp filename. Match by timestamp
        # where possible; the event row remains visible even when no image was saved.
        if os.path.isdir(pending_dir):
            for filename in os.listdir(pending_dir):
                if filename.lower().endswith(('.jpg', '.jpeg')) and stamp.replace('-', '').replace(':', '').replace(' ', '_')[:8] in filename:
                    snapshot = os.path.join(pending_dir, filename)
                    break
        records.append({
            "Time": stamp,
            "Severity": severity or "—",
            "Description": description or "—",
            "GCS Status": "Synced" if synced else "Pending",
            "Local Snapshot": snapshot,
            "Event ID": str(event_id),
        })
    return pd.DataFrame(records, columns=["Time", "Severity", "Description", "GCS Status", "Local Snapshot", "Event ID"])


def _get_pending_upload_count() -> tuple[int, int]:
    image_count = 0
    event_count = 0
    pending_dir = CONFIG["PENDING_UPLOADS_DIR"]
    if os.path.isdir(pending_dir):
        names = os.listdir(pending_dir)
        image_count = sum(name.lower().endswith(('.jpg', '.jpeg')) for name in names)
        event_count = sum(name.lower().endswith('.json') for name in names)
    try:
        init_db()
        with _DB_LOCK:
            with db_connect() as conn:
                event_count += conn.execute("SELECT COUNT(*) FROM pending_events WHERE synced = 0").fetchone()[0]
    except Exception:
        pass
    return event_count, image_count


def _test_cloud_storage_connection() -> tuple[bool, str]:
    if not GCP_AVAILABLE or storage is None:
        return False, "Google Cloud libraries are unavailable."
    try:
        client = storage.Client(project=CONFIG["GCP_PROJECT_ID"])
        bucket = client.bucket(CONFIG["GCP_BUCKET"])
        if not bucket.exists(timeout=8):
            return False, f"Bucket '{CONFIG['GCP_BUCKET']}' was not found or is not accessible."
        return True, f"Connected to bucket: {CONFIG['GCP_BUCKET']}"
    except Exception as exc:
        return False, f"Cloud connection failed: {exc}"


def _sync_pending_now() -> tuple[bool, str]:
    if not is_wifi_connected():
        return False, "Network is offline. Pending records remain saved locally."
    if not GCP_AVAILABLE or firestore is None:
        return False, "Google Cloud Firestore libraries are unavailable."
    try:
        db_client = firestore.Client(project=CONFIG["GCP_PROJECT_ID"], database="cybervision")
        init_db()
        with _DB_LOCK:
            with db_connect() as conn:
                rows = conn.execute(
                    "SELECT id, timestamp, severity, description, camera_id FROM pending_events WHERE synced = 0"
                ).fetchall()
                for event_id, ts, severity, description, camera_id in rows:
                    db_client.collection("hazard_events").document(f"event_{event_id}").set({
                        "timestamp": ts, "severity": severity, "description": description,
                        "camera_id": camera_id, "synced_at": firestore.SERVER_TIMESTAMP,
                    })
                    conn.execute("UPDATE pending_events SET synced = 1 WHERE id = ?", (event_id,))
                conn.commit()
        flush_pending_cloud_uploads()
        st.session_state.last_cloud_sync = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return True, f"Sync completed. {len(rows)} event(s) uploaded."
    except Exception as exc:
        return False, f"Sync failed: {exc}"


def render_data_logs_page() -> None:
    header_col, export_col, reset_col = st.columns([5.2, 1.6, 1.5])
    with header_col:
        st.markdown("### Data Logs")
    history_df = _get_saved_hazard_history()
    with export_col:
        st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
        csv_data = history_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Export report", data=csv_data,
            file_name=f"cybervision_data_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv", use_container_width=True, key="data_logs_export_btn",
            disabled=history_df.empty,
        )
    with reset_col:
        st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
        if st.button("Reset logs", icon=":material/restart_alt:", use_container_width=True, key="reset_logs_btn"):
            try:
                init_db()
                with _DB_LOCK:
                    with db_connect() as conn:
                        conn.execute("DELETE FROM pending_events")
                        conn.commit()
                st.session_state.alert_history.clear()
                st.session_state.latency_history.clear()
                st.session_state.latest_detection = None
                st.session_state.yolo_severity = "NORMAL"
                st.session_state.last_cloud_sync = ""
                st.success("Local and current-session logs have been reset. Cloud records were not deleted.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not reset logs: {exc}")

    with st.expander("Cloud Storage & Local Backup Diagnostics", expanded=True):
        pending_events, pending_images = _get_pending_upload_count()
        gcs_col, queue_col = st.columns(2)
        with gcs_col:
            st.markdown("**GCS Client**")
            st.markdown(f"<div class='mono-value' style='font-size:1.75rem;font-weight:700'>{'Available' if GCP_AVAILABLE else 'Unavailable'}</div>", unsafe_allow_html=True)
        with queue_col:
            st.markdown("**Pending Queue**")
            st.markdown(f"<div class='mono-value' style='font-size:1.75rem;font-weight:700'>{pending_events} events / {pending_images} imgs</div>", unsafe_allow_html=True)

        last_sync = st.session_state.get("last_cloud_sync") or "Not recorded in this session"
        st.info(f"Last Cloud Sync: {last_sync}")
        test_col, sync_col = st.columns(2)
        with test_col:
            if st.button("Test Cloud Storage Connection", use_container_width=True, key="test_gcs_btn"):
                ok, message = _test_cloud_storage_connection()
                (st.success if ok else st.error)(message)
        with sync_col:
            if st.button("Sync Pending Queue Now", use_container_width=True, key="sync_pending_btn"):
                ok, message = _sync_pending_now()
                (st.success if ok else st.error)(message)
                st.rerun()

    st.markdown("### Saved Hazard History")
    history_df = _get_saved_hazard_history()
    if history_df.empty:
        st.info("No saved hazard events yet.")
    else:
        st.dataframe(history_df, use_container_width=True, hide_index=True)

    st.markdown("### Current Session Stream Log")
    session_df = _build_forensic_display_df()
    if session_df is None or session_df.empty:
        st.info("No events logged in current session yet.")
    else:
        st.dataframe(session_df.iloc[::-1], use_container_width=True, hide_index=True)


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
        severity_counts = alert_df["severity"].value_counts().reindex(["NORMAL", "MEDIUM", "HIGH", "CRITICAL"]).fillna(0)
        with c2:
            st.markdown("#### Severity Distribution")
            st.bar_chart(severity_counts)
    else:
        c2.info("No alert statistics yet.")


def render_analytics_page() -> None:
    st.markdown("### Analytics")
    st.markdown("<p class='muted'>Resource usage trends and hazard severity distribution.</p>", unsafe_allow_html=True)
    render_charts()


@st.fragment(run_every=1.0)
def render_system_load_banner() -> None:
    p = ResourceGovernor.evaluate_pressure()
    if p["both"]:
        st.error(
            f"CPU {p['cpu']:.1f}% and RAM {p['ram']:.1f}% are both over {CONFIG['CPU_THRESHOLD']}%. "
            "CPU throttling and memory protection are both active; the VLM is paused.",
            icon=":material/error:",
        )
    elif p["cpu_hot"]:
        st.error(
            f"CPU {p['cpu']:.1f}% is over the limit. CPU throttling active: "
            "detection rate and YOLO resolution reduced.",
            icon=":material/speed:",
        )
    elif p["ram_hot"]:
        st.error(
            f"RAM {p['ram']:.1f}% is over the limit. Memory protection active."
            "VLM paused and caches cleared. YOLO still running.",
            icon=":material/memory:",
        )


def render_dashboard_page() -> None:
    with st.container(key="dashboard_page"):
        render_system_load_banner()

        render_dashboard_header()

        video_col, stats_col = st.columns([2.6, 1], gap="medium")

        with video_col:
            with st.container():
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

    try:
        google_logged_in = bool(getattr(st.user, "is_logged_in", False))
    except Exception:
        google_logged_in = False

    is_authenticated = google_logged_in or st.session_state.get("dev_authenticated", False)

    if not is_authenticated:
        render_login_page()
        return

    start_sync_thread()
    inject_custom_css()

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