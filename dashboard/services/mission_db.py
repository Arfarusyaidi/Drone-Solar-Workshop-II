"""
mission_db.py - SQLite Persistence, Mission Lifecycle State Machine & Audit Logging
===================================================================================
Uses Python's built-in ``sqlite3`` and ``logging.handlers.RotatingFileHandler`` (zero extra
dependencies) to persist sites, drones, missions, boundaries, waypoints, lifecycle state
transitions, finding reviews, generated reports, and audit logs in:

    outputs/mission_control.db
    outputs/logs/mission_control.log

Automatically migrates any existing JSON files from ``outputs/saved_missions/``
without deleting or overwriting existing Module A/B/C/D outputs.
"""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "outputs"
DB_PATH = OUT_DIR / "mission_control.db"
LOGS_DIR = OUT_DIR / "logs"
LOG_FILE = LOGS_DIR / "mission_control.log"
LEGACY_MISSIONS_DIR = OUT_DIR / "saved_missions"

# Normalized Mission Lifecycle States (Section 12)
MISSION_STATES = (
    "DRAFT",
    "VALIDATING",
    "READY",
    "UPLOADING",
    "SCHEDULED",
    "RUNNING",
    "PAUSED",
    "RETURNING",
    "COMPLETED",
    "ABORTED",
    "FAILED",
)

VALID_TRANSITIONS: Dict[str, Tuple[str, ...]] = {
    "DRAFT": ("VALIDATING", "READY", "FAILED"),
    "VALIDATING": ("READY", "DRAFT", "FAILED"),
    "READY": ("VALIDATING", "UPLOADING", "SCHEDULED", "RUNNING", "DRAFT", "FAILED"),
    "UPLOADING": ("READY", "RUNNING", "FAILED", "ABORTED"),
    "SCHEDULED": ("RUNNING", "READY", "ABORTED"),
    "RUNNING": ("PAUSED", "RETURNING", "COMPLETED", "ABORTED", "FAILED"),
    "PAUSED": ("RUNNING", "RETURNING", "ABORTED", "COMPLETED"),
    "RETURNING": ("COMPLETED", "ABORTED", "FAILED"),
    "COMPLETED": ("READY", "DRAFT"),
    "ABORTED": ("DRAFT", "READY"),
    "FAILED": ("DRAFT", "VALIDATING", "READY"),
}


# --------------------------------------------------------------------------- #
# Centralized Rotating Application Logger (Section 14.3)
# --------------------------------------------------------------------------- #
def get_logger(name: str = "solar_mission_control") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        try:
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
            logger.addHandler(fh)
        except OSError:
            logger.addHandler(logging.NullHandler())
    return logger


def read_recent_logs(max_lines: int = 120) -> List[str]:
    if not LOG_FILE.is_file():
        return []
    try:
        lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-max_lines:]
    except OSError:
        return []


# --------------------------------------------------------------------------- #
# SQLite Schema & Connection
# --------------------------------------------------------------------------- #
_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sites (
    name TEXT PRIMARY KEY,
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    zoom INTEGER NOT NULL DEFAULT 18,
    default_boundary_json TEXT NOT NULL DEFAULT '[]',
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS drones (
    drone_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    model TEXT NOT NULL,
    focal_length_mm REAL NOT NULL DEFAULT 10.0,
    sensor_width_mm REAL NOT NULL DEFAULT 13.2,
    sensor_height_mm REAL NOT NULL DEFAULT 8.8,
    gimbal_yaw_is_absolute INTEGER NOT NULL DEFAULT 0,
    connection_status TEXT NOT NULL DEFAULT 'Offline (Replay Mode)',
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS missions (
    mission_id TEXT PRIMARY KEY,
    site_name TEXT NOT NULL DEFAULT '',
    drone_id TEXT NOT NULL DEFAULT 'SCOUT_01',
    status TEXT NOT NULL DEFAULT 'DRAFT',
    aoi_polygon_json TEXT NOT NULL DEFAULT '[]',
    restricted_zones_json TEXT NOT NULL DEFAULT '[]',
    mission_json TEXT NOT NULL DEFAULT '{}',
    constraints_json TEXT NOT NULL DEFAULT '{}',
    waypoints_json TEXT NOT NULL DEFAULT '[]',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS mission_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mission_id TEXT NOT NULL,
    prev_status TEXT,
    new_status TEXT NOT NULL,
    actor TEXT NOT NULL DEFAULT 'operator',
    message TEXT NOT NULL DEFAULT '',
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS finding_reviews (
    mission_id TEXT NOT NULL,
    catalog_id TEXT NOT NULL,
    review_status TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    engineering_severity TEXT NOT NULL DEFAULT 'Not Assessed',
    maintenance_action TEXT NOT NULL DEFAULT 'None',
    work_order_status TEXT NOT NULL DEFAULT 'None',
    assigned_to TEXT NOT NULL DEFAULT '',
    due_date TEXT NOT NULL DEFAULT '',
    target_lat REAL,
    target_lon REAL,
    condition_label TEXT NOT NULL DEFAULT '',
    ai_confidence REAL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (mission_id, catalog_id)
);

CREATE TABLE IF NOT EXISTS asset_blocks (
    block_id TEXT PRIMARY KEY,
    site_name TEXT NOT NULL DEFAULT '',
    block_name TEXT NOT NULL,
    cluster_id TEXT NOT NULL DEFAULT '',
    inverter_id TEXT NOT NULL DEFAULT '',
    polygon_json TEXT NOT NULL DEFAULT '[]',
    notes TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mission_id TEXT NOT NULL,
    site_name TEXT NOT NULL DEFAULT '',
    format TEXT NOT NULL,
    file_path TEXT NOT NULL,
    summary_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
"""


def _now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


_FINDING_REVIEW_MIGRATIONS: Tuple[Tuple[str, str], ...] = (
    ("engineering_severity", "TEXT NOT NULL DEFAULT 'Not Assessed'"),
    ("maintenance_action", "TEXT NOT NULL DEFAULT 'None'"),
    ("work_order_status", "TEXT NOT NULL DEFAULT 'None'"),
    ("assigned_to", "TEXT NOT NULL DEFAULT ''"),
    ("due_date", "TEXT NOT NULL DEFAULT ''"),
    ("target_lat", "REAL"),
    ("target_lon", "REAL"),
    ("condition_label", "TEXT NOT NULL DEFAULT ''"),
    ("ai_confidence", "REAL"),
)

_DRONE_MIGRATIONS: Tuple[Tuple[str, str], ...] = (
    ("manufacturer", "TEXT NOT NULL DEFAULT ''"),
    ("protocol", "TEXT NOT NULL DEFAULT 'mavlink_v2'"),
    ("export_format", "TEXT NOT NULL DEFAULT 'qgc_plan'"),
    ("video_source", "TEXT NOT NULL DEFAULT 'csi_gstreamer'"),
    ("image_w", "INTEGER NOT NULL DEFAULT 4000"),
    ("image_h", "INTEGER NOT NULL DEFAULT 3000"),
    ("max_speed_mps", "REAL NOT NULL DEFAULT 12.0"),
    ("max_alt_m", "REAL NOT NULL DEFAULT 120.0"),
    ("max_flight_time_min", "INTEGER NOT NULL DEFAULT 30"),
    ("has_rtk", "INTEGER NOT NULL DEFAULT 0"),
    ("has_thermal", "INTEGER NOT NULL DEFAULT 0"),
    ("default_endpoint", "TEXT NOT NULL DEFAULT ''"),
)


def _load_default_drone_profiles() -> List[Dict[str, Any]]:
    import sys

    mod_c_dir = ROOT / "module_c"
    if mod_c_dir.is_dir() and str(mod_c_dir) not in sys.path:
        sys.path.insert(0, str(mod_c_dir))
    import drone_hal as DH

    return DH.list_default_profiles()


def _apply_schema_migrations(conn: sqlite3.Connection) -> None:
    """Idempotently add new columns to existing finding_reviews and drones tables."""
    fr_cols = {r[1] for r in conn.execute("PRAGMA table_info(finding_reviews)").fetchall()}
    for col_name, col_def in _FINDING_REVIEW_MIGRATIONS:
        if col_name not in fr_cols:
            conn.execute(f"ALTER TABLE finding_reviews ADD COLUMN {col_name} {col_def}")
    dr_cols = {r[1] for r in conn.execute("PRAGMA table_info(drones)").fetchall()}
    for col_name, col_def in _DRONE_MIGRATIONS:
        if col_name not in dr_cols:
            conn.execute(f"ALTER TABLE drones ADD COLUMN {col_name} {col_def}")


def init_db(db_path: Path = DB_PATH) -> Path:
    """Initialize SQLite schema, seed default drone profiles, and migrate any legacy JSON records."""
    with _connect(db_path) as conn:
        conn.executescript(_SCHEMA_SQL)
        _apply_schema_migrations(conn)
        # Seed / backfill all verified multi-vendor drone profiles idempotently
        for p in _load_default_drone_profiles():
            conn.execute(
                "INSERT OR IGNORE INTO drones ("
                "drone_id, name, model, manufacturer, protocol, export_format, video_source, "
                "focal_length_mm, sensor_width_mm, sensor_height_mm, image_w, image_h, "
                "gimbal_yaw_is_absolute, max_speed_mps, max_alt_m, max_flight_time_min, "
                "has_rtk, has_thermal, default_endpoint, connection_status, notes"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    p["drone_id"], p["name"], p["model"], p["manufacturer"], p["protocol"],
                    p["export_format"], p["video_source"], float(p["focal_length_mm"]),
                    float(p["sensor_width_mm"]), float(p["sensor_height_mm"]), int(p["image_w"]),
                    int(p["image_h"]), int(p["gimbal_yaw_is_absolute"]), float(p["max_speed_mps"]),
                    float(p["max_alt_m"]), int(p["max_flight_time_min"]), int(p["has_rtk"]),
                    int(p["has_thermal"]), p["default_endpoint"], p["connection_status"], p["notes"],
                ),
            )
            # Backfill newly migrated empty manufacturer field on legacy seeded rows
            conn.execute(
                "UPDATE drones SET manufacturer=?, protocol=?, export_format=?, video_source=?, "
                "image_w=?, image_h=?, max_speed_mps=?, max_alt_m=?, max_flight_time_min=?, "
                "has_rtk=?, has_thermal=?, default_endpoint=? "
                "WHERE drone_id=? AND manufacturer=''",
                (
                    p["manufacturer"], p["protocol"], p["export_format"], p["video_source"],
                    int(p["image_w"]), int(p["image_h"]), float(p["max_speed_mps"]),
                    float(p["max_alt_m"]), int(p["max_flight_time_min"]), int(p["has_rtk"]),
                    int(p["has_thermal"]), p["default_endpoint"], p["drone_id"],
                ),
            )
        conn.commit()
    _migrate_legacy_json(db_path)
    return db_path


def _migrate_legacy_json(db_path: Path) -> None:
    """One-time non-destructive import of saved_missions/*.json into SQLite."""
    if not LEGACY_MISSIONS_DIR.is_dir():
        return
    with _connect(db_path) as conn:
        # Migrate sites
        sf = LEGACY_MISSIONS_DIR / "saved_sites.json"
        if sf.is_file():
            try:
                for s in json.loads(sf.read_text(encoding="utf-8")):
                    if isinstance(s, dict) and s.get("name") and "lat" in s and "lon" in s:
                        conn.execute(
                            "INSERT OR IGNORE INTO sites (name, lat, lon, zoom, default_boundary_json, note, created_at) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (s["name"], float(s["lat"]), float(s["lon"]), int(s.get("zoom", 18)),
                             json.dumps(s.get("default_boundary") or []), str(s.get("note", "")), _now_str()),
                        )
            except Exception:
                pass
        # Migrate finding reviews
        rf = LEGACY_MISSIONS_DIR / "finding_reviews.json"
        if rf.is_file():
            try:
                data = json.loads(rf.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for cid, status in data.items():
                        conn.execute(
                            "INSERT OR IGNORE INTO finding_reviews (mission_id, catalog_id, review_status, notes, updated_at) "
                            "VALUES (?, ?, ?, ?, ?)",
                            ("DEFAULT", str(cid), str(status), "", _now_str()),
                        )
            except Exception:
                pass
        # Migrate mission JSONs
        for p in LEGACY_MISSIONS_DIR.glob("*.json"):
            if p.name in ("saved_sites.json", "finding_reviews.json"):
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(d, dict) and d.get("mission_id") and "mission" in d:
                    conn.execute(
                        "INSERT OR IGNORE INTO missions (mission_id, site_name, drone_id, status, aoi_polygon_json, "
                        "restricted_zones_json, mission_json, constraints_json, waypoints_json, metrics_json, "
                        "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (str(d["mission_id"]), str(d.get("site_name", "")), "SCOUT_01", "READY",
                         json.dumps(d.get("aoi_polygon") or []), json.dumps(d.get("restricted_zones") or []),
                         json.dumps(d.get("mission") or {}), json.dumps(d.get("constraints") or {}),
                         json.dumps(d.get("waypoints") or []), json.dumps(d.get("metrics") or {}),
                         str(d.get("saved_at") or _now_str()), str(d.get("saved_at") or _now_str())),
                    )
            except Exception:
                pass
        conn.commit()


# --------------------------------------------------------------------------- #
# CRUD Operations (Sites, Drones, Missions, Lifecycle, Reviews, Reports)
# --------------------------------------------------------------------------- #
def list_drones(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM drones ORDER BY drone_id").fetchall()
    return [dict(r) for r in rows]


def upsert_drone_profile(
    drone_id: str,
    *,
    name: str,
    model: str,
    manufacturer: str = "Custom",
    protocol: str = "mavlink_v2",
    export_format: str = "qgc_plan",
    video_source: str = "csi_gstreamer",
    focal_length_mm: float = 10.0,
    sensor_width_mm: float = 13.2,
    sensor_height_mm: float = 8.8,
    image_w: int = 4000,
    image_h: int = 3000,
    gimbal_yaw_is_absolute: bool = False,
    max_speed_mps: float = 12.0,
    max_alt_m: float = 120.0,
    max_flight_time_min: int = 30,
    has_rtk: bool = False,
    has_thermal: bool = False,
    default_endpoint: str = "",
    connection_status: str = "Offline (Configured)",
    notes: str = "",
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    """Create or update a custom or vendor drone hardware profile in SQLite."""
    clean_id = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(drone_id).strip().upper()).strip("_")
    if not clean_id:
        raise ValueError("Drone ID cannot be empty.")
    if float(focal_length_mm) <= 0 or float(sensor_width_mm) <= 0 or float(sensor_height_mm) <= 0:
        raise ValueError("Camera focal length and sensor dimensions must be positive.")
    if int(image_w) < 64 or int(image_h) < 64:
        raise ValueError("Image resolution must be at least 64x64.")
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO drones ("
            "drone_id, name, model, manufacturer, protocol, export_format, video_source, "
            "focal_length_mm, sensor_width_mm, sensor_height_mm, image_w, image_h, "
            "gimbal_yaw_is_absolute, max_speed_mps, max_alt_m, max_flight_time_min, "
            "has_rtk, has_thermal, default_endpoint, connection_status, notes"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(drone_id) DO UPDATE SET "
            "name=excluded.name, model=excluded.model, manufacturer=excluded.manufacturer, "
            "protocol=excluded.protocol, export_format=excluded.export_format, video_source=excluded.video_source, "
            "focal_length_mm=excluded.focal_length_mm, sensor_width_mm=excluded.sensor_width_mm, "
            "sensor_height_mm=excluded.sensor_height_mm, image_w=excluded.image_w, image_h=excluded.image_h, "
            "gimbal_yaw_is_absolute=excluded.gimbal_yaw_is_absolute, max_speed_mps=excluded.max_speed_mps, "
            "max_alt_m=excluded.max_alt_m, max_flight_time_min=excluded.max_flight_time_min, "
            "has_rtk=excluded.has_rtk, has_thermal=excluded.has_thermal, default_endpoint=excluded.default_endpoint, "
            "connection_status=excluded.connection_status, notes=excluded.notes",
            (
                clean_id, name.strip() or clean_id, model.strip() or name.strip() or clean_id,
                manufacturer.strip(), protocol.strip(), export_format.strip(), video_source.strip(),
                float(focal_length_mm), float(sensor_width_mm), float(sensor_height_mm),
                int(image_w), int(image_h), int(bool(gimbal_yaw_is_absolute)),
                float(max_speed_mps), float(max_alt_m), int(max_flight_time_min),
                int(bool(has_rtk)), int(bool(has_thermal)), default_endpoint.strip(),
                connection_status.strip(), notes.strip(),
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM drones WHERE drone_id=?", (clean_id,)).fetchone()
    get_logger().info("Saved drone profile '%s' (%s, %s).", clean_id, manufacturer, protocol)
    return dict(row)


def delete_drone_profile(drone_id: str, db_path: Path = DB_PATH) -> bool:
    """Delete a user-registered drone profile (default SCOUT_01 is protected)."""
    clean_id = str(drone_id).strip().upper()
    if clean_id == "SCOUT_01":
        raise ValueError("Default SCOUT_01 profile cannot be deleted.")
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM drones WHERE drone_id=?", (clean_id,))
        conn.commit()
    return cur.rowcount > 0


def list_db_sites(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM sites ORDER BY created_at DESC").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["default_boundary"] = json.loads(d.pop("default_boundary_json", "[]") or "[]")
        out.append(d)
    return out


def upsert_site(name: str, lat: float, lon: float, boundary: Optional[Sequence[Sequence[float]]] = None,
                note: str = "Saved by engineer", zoom: int = 18, db_path: Path = DB_PATH) -> None:
    name = name.strip()
    if not name:
        raise ValueError("Site name cannot be empty.")
    if not (-90.0 <= float(lat) <= 90.0 and -180.0 <= float(lon) <= 180.0):
        raise ValueError(f"Coordinates out of WGS84 range: ({lat}, {lon})")
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO sites (name, lat, lon, zoom, default_boundary_json, note, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(name) DO UPDATE SET lat=excluded.lat, lon=excluded.lon, zoom=excluded.zoom, "
            "default_boundary_json=excluded.default_boundary_json, note=excluded.note",
            (name, round(float(lat), 7), round(float(lon), 7), int(zoom),
             json.dumps(list(boundary or [])), note, _now_str()),
        )
        conn.commit()
    get_logger().info("Saved site '%s' (%.6f, %.6f, %d vertices)", name, lat, lon, len(boundary or []))


def save_mission_record(
    mission_id: str,
    *,
    site_name: str,
    drone_id: str,
    status: str,
    aoi_polygon: Sequence[Sequence[float]],
    restricted_zones: Sequence[Sequence[Sequence[float]]],
    mission: Mapping[str, Any],
    constraints: Optional[Mapping[str, Any]],
    waypoints: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, Any],
    actor: str = "operator",
    event_note: str = "Mission saved",
    db_path: Path = DB_PATH,
) -> None:
    if status not in MISSION_STATES:
        raise ValueError(f"Invalid mission state '{status}' (expected one of {MISSION_STATES})")
    init_db(db_path)
    now = _now_str()
    with _connect(db_path) as conn:
        prev = conn.execute("SELECT status FROM missions WHERE mission_id=?", (mission_id,)).fetchone()
        prev_status = prev["status"] if prev else None
        conn.execute(
            "INSERT INTO missions (mission_id, site_name, drone_id, status, aoi_polygon_json, restricted_zones_json, "
            "mission_json, constraints_json, waypoints_json, metrics_json, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(mission_id) DO UPDATE SET site_name=excluded.site_name, drone_id=excluded.drone_id, "
            "status=excluded.status, aoi_polygon_json=excluded.aoi_polygon_json, "
            "restricted_zones_json=excluded.restricted_zones_json, mission_json=excluded.mission_json, "
            "constraints_json=excluded.constraints_json, waypoints_json=excluded.waypoints_json, "
            "metrics_json=excluded.metrics_json, updated_at=excluded.updated_at",
            (mission_id, site_name, drone_id, status, json.dumps(list(aoi_polygon)),
             json.dumps(list(restricted_zones)), json.dumps(dict(mission)), json.dumps(dict(constraints or {})),
             json.dumps(list(waypoints)), json.dumps(dict(metrics)), now, now),
        )
        conn.execute(
            "INSERT INTO mission_events (mission_id, prev_status, new_status, actor, message, timestamp) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (mission_id, prev_status, status, actor, event_note, now),
        )
        conn.commit()
    get_logger().info("Mission '%s' saved (%s -> %s): %s", mission_id, prev_status, status, event_note)


def transition_mission_state(mission_id: str, new_status: str, *, actor: str = "operator",
                             message: str = "", db_path: Path = DB_PATH) -> Tuple[bool, str]:
    """Validate and record a mission lifecycle transition."""
    if new_status not in MISSION_STATES:
        return False, f"Unknown mission state '{new_status}'."
    init_db(db_path)
    now = _now_str()
    with _connect(db_path) as conn:
        row = conn.execute("SELECT status FROM missions WHERE mission_id=?", (mission_id,)).fetchone()
        if row is None:
            return False, f"Mission '{mission_id}' does not exist."
        prev = row["status"]
        if prev == new_status:
            return True, f"Mission '{mission_id}' is already in state {new_status}."
        allowed = VALID_TRANSITIONS.get(prev, ())
        if new_status not in allowed:
            msg = f"Transition {prev} -> {new_status} is not allowed (allowed from {prev}: {', '.join(allowed)})."
            get_logger().warning("Blocked invalid lifecycle transition for '%s': %s", mission_id, msg)
            return False, msg
        conn.execute("UPDATE missions SET status=?, updated_at=? WHERE mission_id=?", (new_status, now, mission_id))
        conn.execute(
            "INSERT INTO mission_events (mission_id, prev_status, new_status, actor, message, timestamp) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (mission_id, prev, new_status, actor, message or f"State changed {prev} -> {new_status}", now),
        )
        conn.commit()
    get_logger().info("Mission '%s' transitioned %s -> %s (%s)", mission_id, prev, new_status, message)
    return True, f"Transitioned {prev} → {new_status}."


def list_missions(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM missions ORDER BY updated_at DESC").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        out.append({
            "mission_id": d["mission_id"],
            "site_name": d["site_name"],
            "drone_id": d["drone_id"],
            "status": d["status"],
            "saved_at": d["updated_at"],
            "created_at": d["created_at"],
            "aoi_polygon": json.loads(d["aoi_polygon_json"] or "[]"),
            "restricted_zones": json.loads(d["restricted_zones_json"] or "[]"),
            "mission": json.loads(d["mission_json"] or "{}"),
            "constraints": json.loads(d["constraints_json"] or "{}"),
            "waypoints": json.loads(d["waypoints_json"] or "[]"),
            "metrics": json.loads(d["metrics_json"] or "{}"),
        })
    return out


def list_mission_events(mission_id: Optional[str] = None, limit: int = 100, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        if mission_id:
            rows = conn.execute(
                "SELECT * FROM mission_events WHERE mission_id=? ORDER BY id DESC LIMIT ?",
                (mission_id, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM mission_events ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    return [dict(r) for r in rows]


def _row_to_review_dict(r: sqlite3.Row) -> Dict[str, Any]:
    return {
        "mission_id": str(r["mission_id"]),
        "catalog_id": str(r["catalog_id"]),
        "review_status": str(r["review_status"]),
        "notes": str(r["notes"] or ""),
        "engineering_severity": str(r["engineering_severity"] or "Not Assessed"),
        "maintenance_action": str(r["maintenance_action"] or "None"),
        "work_order_status": str(r["work_order_status"] or "None"),
        "assigned_to": str(r["assigned_to"] or ""),
        "due_date": str(r["due_date"] or ""),
        "target_lat": r["target_lat"],
        "target_lon": r["target_lon"],
        "condition_label": str(r["condition_label"] or ""),
        "ai_confidence": r["ai_confidence"],
        "updated_at": str(r["updated_at"]),
    }


def get_finding_reviews(mission_id: str = "DEFAULT", db_path: Path = DB_PATH) -> Dict[str, Dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM finding_reviews WHERE mission_id IN (?, 'DEFAULT') "
            "ORDER BY CASE WHEN mission_id = 'DEFAULT' THEN 0 ELSE 1 END",
            (str(mission_id),),
        ).fetchall()
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        out[str(r["catalog_id"])] = _row_to_review_dict(r)
    return out


def list_all_finding_reviews(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Return every persisted finding review across all missions (used for historical recurrence lookup)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM finding_reviews ORDER BY updated_at DESC").fetchall()
    return [_row_to_review_dict(r) for r in rows]


def upsert_finding_review(
    catalog_id: Any,
    review_status: str,
    *,
    mission_id: str = "DEFAULT",
    notes: str = "",
    engineering_severity: str = "Not Assessed",
    maintenance_action: str = "None",
    work_order_status: str = "None",
    assigned_to: str = "",
    due_date: str = "",
    target_lat: Optional[float] = None,
    target_lon: Optional[float] = None,
    condition_label: str = "",
    ai_confidence: Optional[float] = None,
    db_path: Path = DB_PATH,
) -> None:
    init_db(db_path)
    now = _now_str()
    lat_v = float(target_lat) if target_lat is not None else None
    lon_v = float(target_lon) if target_lon is not None else None
    conf_v = float(ai_confidence) if ai_confidence is not None else None
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO finding_reviews ("
            "mission_id, catalog_id, review_status, notes, engineering_severity, maintenance_action, "
            "work_order_status, assigned_to, due_date, target_lat, target_lon, condition_label, ai_confidence, updated_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(mission_id, catalog_id) DO UPDATE SET "
            "review_status=excluded.review_status, notes=excluded.notes, "
            "engineering_severity=excluded.engineering_severity, maintenance_action=excluded.maintenance_action, "
            "work_order_status=excluded.work_order_status, assigned_to=excluded.assigned_to, "
            "due_date=excluded.due_date, "
            "target_lat=COALESCE(excluded.target_lat, finding_reviews.target_lat), "
            "target_lon=COALESCE(excluded.target_lon, finding_reviews.target_lon), "
            "condition_label=CASE WHEN excluded.condition_label != '' THEN excluded.condition_label ELSE finding_reviews.condition_label END, "
            "ai_confidence=COALESCE(excluded.ai_confidence, finding_reviews.ai_confidence), "
            "updated_at=excluded.updated_at",
            (
                str(mission_id),
                str(catalog_id),
                str(review_status),
                str(notes),
                str(engineering_severity or "Not Assessed"),
                str(maintenance_action or "None"),
                str(work_order_status or "None"),
                str(assigned_to or ""),
                str(due_date or ""),
                lat_v,
                lon_v,
                str(condition_label or ""),
                conf_v,
                now,
            ),
        )
        conn.commit()
    get_logger().info(
        "Review updated: mission=%s target=%s status=%s severity=%s action=%s wo=%s",
        mission_id,
        catalog_id,
        review_status,
        engineering_severity,
        maintenance_action,
        work_order_status,
    )


# --------------------------------------------------------------------------- #
# Engineer-Mapped Solar Farm Asset Blocks (Block Polygon -> Cluster/Inverter)
# --------------------------------------------------------------------------- #
def list_asset_blocks(site_name: Optional[str] = None, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        if site_name:
            rows = conn.execute(
                "SELECT * FROM asset_blocks WHERE site_name=? OR site_name='' ORDER BY block_name",
                (str(site_name),),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM asset_blocks ORDER BY block_name").fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        try:
            poly = json.loads(d.get("polygon_json") or "[]")
        except Exception:
            poly = []
        out.append({
            "block_id": d["block_id"],
            "site_name": d["site_name"],
            "block_name": d["block_name"],
            "cluster_id": d["cluster_id"],
            "inverter_id": d["inverter_id"],
            "polygon": poly,
            "notes": d["notes"],
            "updated_at": d["updated_at"],
        })
    return out


def upsert_asset_block(
    block_id: str,
    block_name: str,
    polygon: Sequence[Sequence[float]],
    *,
    site_name: str = "",
    cluster_id: str = "",
    inverter_id: str = "",
    notes: str = "",
    db_path: Path = DB_PATH,
) -> None:
    init_db(db_path)
    pts = [[float(p[0]), float(p[1])] for p in polygon if len(p) >= 2]
    if len(pts) < 3:
        raise ValueError("An asset block polygon requires at least 3 WGS84 [lat, lon] vertices.")
    now = _now_str()
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO asset_blocks (block_id, site_name, block_name, cluster_id, inverter_id, polygon_json, notes, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(block_id) DO UPDATE SET site_name=excluded.site_name, block_name=excluded.block_name, "
            "cluster_id=excluded.cluster_id, inverter_id=excluded.inverter_id, polygon_json=excluded.polygon_json, "
            "notes=excluded.notes, updated_at=excluded.updated_at",
            (
                str(block_id).strip(),
                str(site_name or "").strip(),
                str(block_name).strip(),
                str(cluster_id or "").strip(),
                str(inverter_id or "").strip(),
                json.dumps(pts),
                str(notes or "").strip(),
                now,
            ),
        )
        conn.commit()
    get_logger().info("Saved asset block '%s' (%s -> %s / %s)", block_id, block_name, cluster_id, inverter_id)


def delete_asset_block(block_id: str, db_path: Path = DB_PATH) -> None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM asset_blocks WHERE block_id=?", (str(block_id),))
        conn.commit()
    get_logger().info("Deleted asset block '%s'", block_id)


def record_report(mission_id: str, site_name: str, fmt: str, file_path: Path,
                  summary: Mapping[str, Any], db_path: Path = DB_PATH) -> None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO reports (mission_id, site_name, format, file_path, summary_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (str(mission_id), str(site_name), str(fmt), str(file_path), json.dumps(dict(summary)), _now_str()),
        )
        conn.commit()
    get_logger().info("Generated %s report for mission '%s' -> %s", fmt, mission_id, file_path)


def list_reports(limit: int = 50, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM reports ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    return [dict(r) for r in rows]


def backup_database(db_path: Path = DB_PATH) -> Path:
    """Create a timestamped backup copy of mission_control.db under outputs/backups/."""
    init_db(db_path)
    bdir = db_path.parent / "backups"
    bdir.mkdir(parents=True, exist_ok=True)
    dst = bdir / f"mission_control_{time.strftime('%Y%m%d_%H%M%S')}.db"
    shutil.copy2(db_path, dst)
    get_logger().info("Database backed up -> %s", dst)
    return dst


def db_health(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Actively probe SQLite readability, integrity, and table counts."""
    try:
        init_db(db_path)
        with _connect(db_path) as conn:
            integ = conn.execute("PRAGMA quick_check;").fetchone()[0]
            counts = {
                tbl: conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                for tbl in ("sites", "drones", "missions", "mission_events", "finding_reviews", "asset_blocks", "reports")
            }
        return {
            "ok": integ == "ok",
            "integrity": integ,
            "path": str(db_path),
            "size_kb": round(db_path.stat().st_size / 1024.0, 1) if db_path.is_file() else 0.0,
            "counts": counts,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "path": str(db_path), "counts": {}}
