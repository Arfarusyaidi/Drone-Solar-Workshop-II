#!/usr/bin/env python3
"""
gcs_rest_api.py - Zero-Dependency Local GCS REST API (OpenAPI 3.1 + Offline /docs)
==================================================================================
Provides a standalone, pure Python 3.10+ standard-library REST API server on the
Ground Control Station (`127.0.0.1:8000` by default) for external clients, crew
apps, CMMS integrations, and exhibition judge curl/browser verification.

Design invariants:
  - 100% pure Python 3.10+ stdlib at import time (verified by AST test).
  - Lazy imports limited strictly to local repo service modules
    (`mission_db`, `pipeline_adapter`, `health_service`, `live_link_service`, `weather_service`).
  - Binds to `127.0.0.1:8000` by default; refuses non-localhost bind without
    `--token` / `SOLAR_SCOUT_API_TOKEN` unless `--allow-unauthenticated-lan` is passed.
  - Offline-safe interactive `/api/v1/docs` explorer with zero external CDN links.

Usage:
    python pipeline/gcs_rest_api.py
    python pipeline/gcs_rest_api.py --host 0.0.0.0 --port 8000 --token <SECRET>
"""

from __future__ import annotations

import argparse
import hmac
import json
import math
import os
import shutil
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
SERVICES_DIR = ROOT / "dashboard" / "services"
DEFAULT_OUT_DIR = ROOT / "outputs"
DEFAULT_DB_PATH = DEFAULT_OUT_DIR / "mission_control.db"

API_VERSION = "1.0.0"
MAX_PATCH_BODY_BYTES = 64 * 1024  # 64 KiB
_MAX_DRAIN_BYTES = 256 * 1024

LOCALHOST_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

REQUIRED_OUTPUT_FILES: Tuple[str, ...] = (
    "module_b_inventory.geojson",
    "module_b_geo_state.json",
    "module_b_mission_constraints.json",
    "packets.jsonl",
    "telemetry_used.csv",
)

ALLOWED_REVIEW_STATUSES: Tuple[str, ...] = (
    "Pending review",
    "Confirmed defect",
    "Maintenance scheduled",
    "False positive",
)

ALLOWED_ENGINEERING_SEVERITIES: Tuple[str, ...] = (
    "Not Assessed",
    "P1 — Critical (Safety / Outage)",
    "P2 — High (Damaged Module)",
    "P3 — Medium (Soiling / Output Loss)",
    "P4 — Low (Monitor)",
)

ALLOWED_MAINTENANCE_ACTIONS: Tuple[str, ...] = (
    "None",
    "Physical & IR Verification",
    "Dispatch Wash Crew",
    "Module Replacement",
    "Electrical String Test",
    "Cleared / No Action",
)

ALLOWED_WORK_ORDER_STATUSES: Tuple[str, ...] = (
    "None",
    "Open",
    "Scheduled",
    "In Progress",
    "Closed",
)

_PATCH_ALLOWED_KEYS = frozenset(
    {
        "mission_id",
        "review_status",
        "notes",
        "engineering_severity",
        "maintenance_action",
        "work_order_status",
        "assigned_to",
        "due_date",
        "target_lat",
        "target_lon",
        "condition_label",
        "ai_confidence",
    }
)


# --------------------------------------------------------------------------- #
# Lazy Local Service Loaders (zero third-party imports in this module)
# --------------------------------------------------------------------------- #
def _ensure_services_path() -> None:
    sdir = str(SERVICES_DIR)
    if SERVICES_DIR.is_dir() and sdir not in sys.path:
        sys.path.insert(0, sdir)


def _load_mission_db() -> Any:
    _ensure_services_path()
    import mission_db  # type: ignore[import-not-found]

    return mission_db


def _load_pipeline_adapter() -> Optional[Any]:
    _ensure_services_path()
    try:
        import pipeline_adapter  # type: ignore[import-not-found]

        return pipeline_adapter
    except Exception:
        return None


def _load_health_service() -> Optional[Any]:
    _ensure_services_path()
    try:
        import health_service  # type: ignore[import-not-found]

        return health_service
    except Exception:
        return None


def _load_live_link_service() -> Optional[Any]:
    _ensure_services_path()
    try:
        import live_link_service  # type: ignore[import-not-found]

        return live_link_service
    except Exception:
        return None


def _load_weather_service() -> Optional[Any]:
    _ensure_services_path()
    try:
        import weather_service  # type: ignore[import-not-found]

        return weather_service
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Pure-Stdlib Data Helpers
# --------------------------------------------------------------------------- #
def _read_json_file(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _missing_outputs(out_dir: Path) -> List[str]:
    pa = _load_pipeline_adapter()
    if pa is not None and hasattr(pa, "missing_outputs"):
        try:
            return list(pa.missing_outputs(out_dir))
        except Exception:
            pass
    return [name for name in REQUIRED_OUTPUT_FILES if not (out_dir / name).is_file()]


def _default_offline_telemetry() -> Dict[str, Any]:
    return {
        "active": False,
        "connected": False,
        "link_state": "OFFLINE",
        "heartbeat_age_s": None,
        "protocol": "offline",
        "endpoint": "",
        "baud": 57600,
        "live_commands_armed": False,
        "has_gps_fix": False,
        "telemetry": {},
        "home_lonlat": None,
        "home_latlon": None,
        "track_lonlat": [],
        "track_latlon": [],
        "track_alt_m": [],
        "distance_flown_m": 0.0,
        "session_elapsed_s": 0.0,
        "effective_agl_m": 0.0,
        "proximity_obstacles": [],
        "last_error": "",
    }


def _get_live_telemetry_snapshot() -> Dict[str, Any]:
    lls = _load_live_link_service()
    if lls is not None and hasattr(lls, "get_live_snapshot"):
        try:
            snap = lls.get_live_snapshot()
            if isinstance(snap, dict):
                return snap
        except Exception:
            pass
    return _default_offline_telemetry()


def _active_mission_id(out_dir: Path, override: Optional[str] = None) -> str:
    if override and override.strip():
        return override.strip()
    summary = _read_json_file(out_dir / "pipeline_summary.json")
    if isinstance(summary, dict) and summary.get("mission_id"):
        return str(summary["mission_id"])
    return "DEFAULT"


def _default_review_dict(catalog_id: Any, mission_id: str) -> Dict[str, Any]:
    return {
        "mission_id": str(mission_id),
        "catalog_id": str(catalog_id),
        "review_status": "Pending review",
        "notes": "",
        "engineering_severity": "Not Assessed",
        "maintenance_action": "None",
        "work_order_status": "None",
        "assigned_to": "",
        "due_date": "",
        "target_lat": None,
        "target_lon": None,
        "condition_label": "",
        "ai_confidence": None,
        "updated_at": "",
    }


def _load_findings(
    out_dir: Path,
    db_path: Path,
    *,
    mission_id: Optional[str] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    active_mid = _active_mission_id(out_dir, mission_id)
    gj = _read_json_file(out_dir / "module_b_inventory.geojson")
    features = gj.get("features", []) if isinstance(gj, dict) else []

    reviews: Dict[str, Dict[str, Any]] = {}
    try:
        mdb = _load_mission_db()
        reviews = mdb.get_finding_reviews(mission_id=active_mid, db_path=db_path)
    except Exception:
        reviews = {}

    findings: List[Dict[str, Any]] = []
    for feat in features:
        if not isinstance(feat, Mapping):
            continue
        props = feat.get("properties")
        if not isinstance(props, Mapping):
            continue
        cid = props.get("catalog_id", feat.get("id"))
        if cid is None:
            continue
        cid_key = str(cid)
        rev = reviews.get(cid_key) or _default_review_dict(cid_key, active_mid)
        findings.append(
            {
                "catalog_id": cid,
                "label": props.get("label") or f"Panel #{cid}",
                "track_id": props.get("track_id"),
                "class_name": props.get("class_name"),
                "panel_condition": props.get("panel_condition"),
                "object_kind": props.get("object_kind"),
                "severity": props.get("severity"),
                "verification_state": props.get("verification_state"),
                "confidence": props.get("confidence"),
                "independent_views": props.get("independent_views"),
                "hits": props.get("hits"),
                "latitude": props.get("latitude"),
                "longitude": props.get("longitude"),
                "position_sigma_m": props.get("position_sigma_m"),
                "width_m": props.get("width_m"),
                "length_m": props.get("length_m"),
                "area_m2": props.get("area_m2"),
                "first_frame": props.get("first_frame"),
                "last_frame": props.get("last_frame"),
                "a_panel_id_candidates": list(props.get("a_panel_id_candidates") or []),
                "geometry": feat.get("geometry"),
                "review": rev,
            }
        )
    findings.sort(key=lambda item: (str(item.get("catalog_id")).zfill(12)))
    return active_mid, findings


def _inventory_centroid(out_dir: Path) -> Tuple[float, float]:
    gj = _read_json_file(out_dir / "module_b_inventory.geojson")
    if isinstance(gj, dict):
        lats: List[float] = []
        lons: List[float] = []
        for feat in gj.get("features", []):
            props = feat.get("properties") if isinstance(feat, Mapping) else None
            if isinstance(props, Mapping):
                lat = props.get("latitude")
                lon = props.get("longitude")
                if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
                    if math.isfinite(lat) and math.isfinite(lon):
                        lats.append(float(lat))
                        lons.append(float(lon))
        if lats and lons:
            return round(sum(lats) / len(lats), 6), round(sum(lons) / len(lons), 6)
    return 2.3137, 102.3190


def _collect_health_payload(out_dir: Path, db_path: Path) -> Dict[str, Any]:
    mdb = _load_mission_db()
    dbh = mdb.db_health(db_path)
    missing_out = _missing_outputs(out_dir)
    live_snap = _get_live_telemetry_snapshot()

    probe_dir = out_dir if out_dir.exists() else ROOT
    usage = shutil.disk_usage(probe_dir)
    free_gb = round(usage.free / (1024 ** 3), 1)
    used_pct = round(100.0 * usage.used / max(usage.total, 1), 1)

    components: Dict[str, Any] = {
        "Database (SQLite Persistence)": {
            "status": "Healthy" if dbh.get("ok") else "Error",
            "detail": (
                f"SQLite quick_check=ok ({dbh.get('size_kb', 0):.1f} KB)"
                if dbh.get("ok")
                else f"DB check failed: {dbh.get('error')}"
            ),
        },
        "Outputs Directory": {
            "status": "Healthy" if not missing_out else "Warning",
            "detail": (
                f"All {len(REQUIRED_OUTPUT_FILES)} pipeline outputs present in {out_dir.name}/"
                if not missing_out
                else f"Missing output file(s): {', '.join(missing_out)}"
            ),
        },
        "Drone / GNSS Link": {
            "status": "Connected" if live_snap.get("connected") else "Offline",
            "detail": f"link_state={live_snap.get('link_state', 'OFFLINE')}",
        },
        "Disk Storage": {
            "status": "Healthy" if free_gb > 5.0 else ("Warning" if free_gb > 1.0 else "Error"),
            "detail": f"{free_gb:.1f} GB free ({used_pct:.0f}% used)",
        },
    }

    # Only enrich with full dashboard health_service when pointing at default repo paths
    # so isolated temp-directory tests never touch baseline outputs/mission_control.db.
    try:
        use_defaults = (
            out_dir.resolve() == DEFAULT_OUT_DIR.resolve()
            and db_path.resolve() == DEFAULT_DB_PATH.resolve()
        )
    except OSError:
        use_defaults = False

    if use_defaults:
        hs = _load_health_service()
        if hs is not None and hasattr(hs, "collect_system_health"):
            try:
                full = hs.collect_system_health()
                if isinstance(full, dict) and isinstance(full.get("components"), dict):
                    components = full["components"]
            except Exception:
                pass

    overall_ok = bool(dbh.get("ok"))
    return {
        "status": "ok" if overall_ok else "degraded",
        "service": "solar-scout-gcs-rest-api",
        "version": API_VERSION,
        "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "database": dbh,
        "outputs": {
            "dir": str(out_dir),
            "inventory_present": (out_dir / "module_b_inventory.geojson").is_file(),
            "missing_files": missing_out,
            "live_frame_present": (out_dir / "latest_frame.jpg").is_file(),
            "live_detections_present": (out_dir / "latest_detections.json").is_file(),
        },
        "live_link": {
            "active": bool(live_snap.get("active", False)),
            "connected": bool(live_snap.get("connected", False)),
            "link_state": str(live_snap.get("link_state", "OFFLINE")),
            "heartbeat_age_s": live_snap.get("heartbeat_age_s"),
        },
        "storage": {
            "free_gb": free_gb,
            "used_pct": used_pct,
        },
        "components": components,
    }


def _collect_status_payload(out_dir: Path, db_path: Path, *, auth_enabled: bool) -> Dict[str, Any]:
    mdb = _load_mission_db()
    dbh = mdb.db_health(db_path)
    live_snap = _get_live_telemetry_snapshot()
    active_mid, findings = _load_findings(out_dir, db_path)

    by_condition: Dict[str, int] = {}
    for item in findings:
        cond = str(item.get("panel_condition") or "unknown")
        by_condition[cond] = by_condition.get(cond, 0) + 1

    frame_path = out_dir / "latest_frame.jpg"
    det_path = out_dir / "latest_detections.json"
    summary = _read_json_file(out_dir / "pipeline_summary.json")
    if not isinstance(summary, dict):
        summary = {}

    return {
        "service": "solar-scout-gcs-rest-api",
        "version": API_VERSION,
        "server_time": round(time.time(), 3),
        "auth_required_for_writes": bool(auth_enabled),
        "out_dir": str(out_dir),
        "db_path": str(db_path),
        "database": {
            "ok": bool(dbh.get("ok")),
            "counts": dbh.get("counts", {}),
        },
        "inventory": {
            "mission_id": active_mid,
            "total_findings": len(findings),
            "by_condition": by_condition,
        },
        "live_link": {
            "active": bool(live_snap.get("active", False)),
            "connected": bool(live_snap.get("connected", False)),
            "link_state": str(live_snap.get("link_state", "OFFLINE")),
            "heartbeat_age_s": live_snap.get("heartbeat_age_s"),
            "protocol": live_snap.get("protocol", "offline"),
            "endpoint": live_snap.get("endpoint", ""),
            "has_gps_fix": bool(live_snap.get("has_gps_fix", False)),
        },
        "live_vision_preview": {
            "frame_available": frame_path.is_file() and frame_path.stat().st_size > 0,
            "detections_available": det_path.is_file() and det_path.stat().st_size > 0,
            "frame_mtime": round(frame_path.stat().st_mtime, 3) if frame_path.is_file() else None,
        },
        "pipeline_summary": {
            "mission_id": summary.get("mission_id"),
            "generated_at": summary.get("generated_at"),
            "geojson_features": summary.get("geojson_features"),
        },
    }


def _fetch_weather_payload(
    out_dir: Path,
    *,
    lat: float,
    lon: float,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    ws = _load_weather_service()
    if ws is None or not hasattr(ws, "fetch_site_weather"):
        return {
            "ok": False,
            "status": "OFFLINE",
            "reason": "weather_service module is unavailable",
            "lat": lat,
            "lon": lon,
            "wind_speed_mps": None,
            "wind_gust_mps": None,
            "precipitation_mm": None,
            "cloud_cover_pct": None,
            "shortwave_radiation_wm2": None,
            "temperature_c": None,
            "fetched_at": None,
            "cached": False,
            "source": "open-meteo",
        }
    try:
        res = ws.fetch_site_weather(lat, lon, force_refresh=force_refresh)
        if isinstance(res, Mapping):
            out = dict(res)
            out.setdefault("lat", lat)
            out.setdefault("lon", lon)
            out.setdefault("source", "open-meteo")
            return out
    except Exception as exc:
        return {
            "ok": False,
            "status": "OFFLINE",
            "reason": f"Weather lookup failed: {exc}",
            "lat": lat,
            "lon": lon,
            "wind_speed_mps": None,
            "wind_gust_mps": None,
            "precipitation_mm": None,
            "cloud_cover_pct": None,
            "shortwave_radiation_wm2": None,
            "temperature_c": None,
            "fetched_at": None,
            "cached": False,
            "source": "open-meteo",
        }
    return {
        "ok": False,
        "status": "OFFLINE",
        "reason": "Weather service returned empty payload",
        "lat": lat,
        "lon": lon,
        "source": "open-meteo",
    }


# --------------------------------------------------------------------------- #
# OpenAPI 3.1.0 Specification & Offline Accessible HTML Explorer
# --------------------------------------------------------------------------- #
def build_openapi_spec(server_url: str = "http://127.0.0.1:8000") -> Dict[str, Any]:
    """Build an OpenAPI 3.1.0 specification covering every Solar Scout Local GCS REST API route."""
    clean_url = str(server_url or "http://127.0.0.1:8000").rstrip("/")
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "Solar Scout AI — Local GCS REST API",
            "version": API_VERSION,
            "description": (
                "Pure Python stdlib Ground Control Station REST API for solar farm inspection "
                "telemetry, weather pre-flight status, live vision preview frames, georeferenced "
                "findings, missions, and SQLite-backed maintenance work orders."
            ),
        },
        "servers": [{"url": clean_url, "description": "Local GCS API server"}],
        "components": {
            "securitySchemes": {
                "BearerAuth": {
                    "type": "http",
                    "scheme": "bearer",
                    "description": (
                        "Optional Bearer token for write endpoints (PATCH /api/v1/work-orders/{id}) "
                        "configured via --token or SOLAR_SCOUT_API_TOKEN."
                    ),
                }
            },
            "schemas": {
                "ErrorResponse": {
                    "type": "object",
                    "required": ["error"],
                    "properties": {"error": {"type": "string"}},
                },
                "WorkOrderPatch": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "mission_id": {"type": "string", "default": "DEFAULT"},
                        "review_status": {"type": "string", "enum": list(ALLOWED_REVIEW_STATUSES)},
                        "engineering_severity": {
                            "type": "string",
                            "enum": list(ALLOWED_ENGINEERING_SEVERITIES),
                        },
                        "maintenance_action": {
                            "type": "string",
                            "enum": list(ALLOWED_MAINTENANCE_ACTIONS),
                        },
                        "work_order_status": {
                            "type": "string",
                            "enum": list(ALLOWED_WORK_ORDER_STATUSES),
                        },
                        "assigned_to": {"type": "string"},
                        "due_date": {"type": "string", "description": "ISO date YYYY-MM-DD"},
                        "notes": {"type": "string"},
                        "target_lat": {"type": ["number", "null"], "minimum": -90, "maximum": 90},
                        "target_lon": {"type": ["number", "null"], "minimum": -180, "maximum": 180},
                        "condition_label": {"type": "string"},
                        "ai_confidence": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
                    },
                },
            },
        },
        "paths": {
            "/api/v1/health": {
                "get": {
                    "summary": "System health probe",
                    "operationId": "getHealth",
                    "responses": {
                        "200": {"description": "Active database, outputs, live link, and disk health"}
                    },
                }
            },
            "/api/v1/status": {
                "get": {
                    "summary": "GCS operational status snapshot",
                    "operationId": "getStatus",
                    "responses": {
                        "200": {"description": "Inventory summary, DB counts, live link, and preview state"}
                    },
                }
            },
            "/api/v1/telemetry": {
                "get": {
                    "summary": "Live MAVLink/HTTP drone telemetry snapshot",
                    "operationId": "getTelemetry",
                    "responses": {
                        "200": {"description": "Honest live link state and telemetry (never fabricates GPS locks)"}
                    },
                }
            },
            "/api/v1/weather": {
                "get": {
                    "summary": "Pre-flight site weather status (offline-safe)",
                    "operationId": "getWeather",
                    "parameters": [
                        {"name": "lat", "in": "query", "schema": {"type": "number", "minimum": -90, "maximum": 90}},
                        {"name": "lon", "in": "query", "schema": {"type": "number", "minimum": -180, "maximum": 180}},
                        {"name": "force_refresh", "in": "query", "schema": {"type": "boolean"}},
                    ],
                    "responses": {
                        "200": {"description": "GO / CAUTION / NO-GO / OFFLINE weather assessment"},
                        "400": {"description": "Invalid latitude or longitude query parameter"},
                    },
                }
            },
            "/api/v1/live/frame.jpg": {
                "get": {
                    "summary": "Latest annotated live camera JPEG frame",
                    "operationId": "getLiveFrame",
                    "responses": {
                        "200": {
                            "description": "JPEG image bytes with Cache-Control: no-store",
                            "content": {"image/jpeg": {"schema": {"type": "string", "format": "binary"}}},
                        },
                        "404": {"description": "No latest_frame.jpg preview available"},
                    },
                }
            },
            "/api/v1/live/detections": {
                "get": {
                    "summary": "Latest live camera detections JSON",
                    "operationId": "getLiveDetections",
                    "responses": {
                        "200": {"description": "Latest detection metadata with Cache-Control: no-store"},
                        "404": {"description": "No latest_detections.json available"},
                    },
                }
            },
            "/api/v1/missions": {
                "get": {
                    "summary": "List persisted inspection missions",
                    "operationId": "listMissions",
                    "responses": {"200": {"description": "List of missions from SQLite"}},
                }
            },
            "/api/v1/missions/{id}": {
                "get": {
                    "summary": "Get mission details and lifecycle audit events",
                    "operationId": "getMission",
                    "parameters": [
                        {"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}
                    ],
                    "responses": {
                        "200": {"description": "Mission record with lifecycle events"},
                        "404": {"description": "Mission not found"},
                    },
                }
            },
            "/api/v1/findings": {
                "get": {
                    "summary": "List georeferenced solar panel findings merged with review state",
                    "operationId": "listFindings",
                    "parameters": [
                        {"name": "mission_id", "in": "query", "schema": {"type": "string"}},
                        {"name": "condition", "in": "query", "schema": {"type": "string"}},
                        {"name": "work_order_status", "in": "query", "schema": {"type": "string"}},
                        {"name": "review_status", "in": "query", "schema": {"type": "string"}},
                    ],
                    "responses": {"200": {"description": "List of georeferenced findings"}},
                }
            },
            "/api/v1/findings/{id}": {
                "get": {
                    "summary": "Get a single finding by catalog_id",
                    "operationId": "getFinding",
                    "parameters": [
                        {"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}
                    ],
                    "responses": {
                        "200": {"description": "Single finding with review metadata"},
                        "404": {"description": "Finding not found"},
                    },
                }
            },
            "/api/v1/work-orders": {
                "get": {
                    "summary": "List persisted engineering reviews and maintenance work orders",
                    "operationId": "listWorkOrders",
                    "parameters": [
                        {"name": "mission_id", "in": "query", "schema": {"type": "string"}},
                        {"name": "status", "in": "query", "schema": {"type": "string"}},
                    ],
                    "responses": {"200": {"description": "Work orders persisted in SQLite"}},
                }
            },
            "/api/v1/work-orders/{id}": {
                "patch": {
                    "summary": "Create or update an engineering review / maintenance work order",
                    "operationId": "patchWorkOrder",
                    "security": [{"BearerAuth": []}],
                    "parameters": [
                        {"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}
                    ],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/WorkOrderPatch"}
                            }
                        },
                    },
                    "responses": {
                        "200": {"description": "Work order updated and persisted in SQLite"},
                        "400": {"description": "Malformed JSON or invalid enum/field value"},
                        "401": {"description": "Missing or invalid Bearer token"},
                        "413": {"description": "Payload exceeds 64 KB limit"},
                    },
                }
            },
            "/api/v1/openapi.json": {
                "get": {
                    "summary": "OpenAPI 3.1.0 machine-readable schema",
                    "operationId": "getOpenApi",
                    "responses": {"200": {"description": "OpenAPI 3.1.0 JSON document"}},
                }
            },
            "/api/v1/docs": {
                "get": {
                    "summary": "Offline-safe interactive HTML API explorer",
                    "operationId": "getDocs",
                    "responses": {
                        "200": {
                            "description": "Self-contained accessible HTML explorer (zero external CDNs)",
                            "content": {"text/html; charset=utf-8": {"schema": {"type": "string"}}},
                        }
                    },
                }
            },
        },
    }


def _render_docs_html(*, auth_enabled: bool) -> str:
    """Return a 100% offline-safe, keyboard-accessible interactive API explorer (zero CDN links)."""
    review_opts = "\n".join(
        f'<option value="{opt}">{opt}</option>' for opt in ALLOWED_REVIEW_STATUSES
    )
    sev_opts = "\n".join(
        f'<option value="{opt}">{opt}</option>' for opt in ALLOWED_ENGINEERING_SEVERITIES
    )
    act_opts = "\n".join(
        f'<option value="{opt}">{opt}</option>' for opt in ALLOWED_MAINTENANCE_ACTIONS
    )
    wo_opts = "\n".join(
        f'<option value="{opt}">{opt}</option>' for opt in ALLOWED_WORK_ORDER_STATUSES
    )
    auth_badge = "Bearer Token Required on PATCH" if auth_enabled else "Localhost Open Mode (No Token Set)"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Solar Scout AI — Local GCS REST API Explorer</title>
  <style>
    :root {{
      --bg: #0b1220;
      --panel: #111c30;
      --panel-alt: #16243d;
      --border: #2a3c5e;
      --text: #eef4ff;
      --muted: #a9bad8;
      --accent: #38bdf8;
      --ok: #22c55e;
      --warn: #f59e0b;
      --danger: #ef4444;
      --focus: #fbbf24;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      font-variant-numeric: tabular-nums;
    }}
    .skip-link {{
      position: absolute;
      left: -999px;
      top: 0;
      background: var(--focus);
      color: #0b1220;
      padding: 0.75rem 1rem;
      font-weight: 700;
      z-index: 100;
    }}
    .skip-link:focus {{ left: 0.75rem; top: 0.75rem; }}
    :focus-visible {{
      outline: 3px solid var(--focus);
      outline-offset: 2px;
    }}
    header {{
      border-bottom: 1px solid var(--border);
      background: var(--panel);
      padding: 1rem 1.5rem;
    }}
    .header-inner {{
      max-width: 1120px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem 1.25rem;
      align-items: center;
      justify-content: space-between;
    }}
    h1 {{
      margin: 0;
      font-size: 1.35rem;
      letter-spacing: 0.01em;
    }}
    .badge {{
      display: inline-block;
      padding: 0.25rem 0.6rem;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--panel-alt);
      color: var(--accent);
    }}
    nav a {{
      color: var(--accent);
      font-weight: 600;
      text-decoration: none;
      padding: 0.5rem 0.75rem;
      border-radius: 6px;
      display: inline-flex;
      align-items: center;
      min-height: 44px;
    }}
    nav a:hover {{ text-decoration: underline; }}
    main {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 1.25rem 1.5rem 3rem;
      display: grid;
      grid-template-columns: minmax(0, 1.1fr) minmax(0, 0.9fr);
      gap: 1.25rem;
    }}
    @media (max-width: 900px) {{
      main {{ grid-template-columns: 1fr; }}
    }}
    section {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1rem 1.25rem;
    }}
    h2 {{
      margin: 0 0 0.75rem;
      font-size: 1.05rem;
      color: var(--accent);
    }}
    .endpoint-list {{
      display: flex;
      flex-direction: column;
      gap: 0.55rem;
    }}
    .endpoint-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem;
      padding: 0.55rem 0.75rem;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
    }}
    .method {{
      display: inline-block;
      min-width: 3.7rem;
      text-align: center;
      padding: 0.2rem 0.45rem;
      border-radius: 5px;
      font-size: 0.75rem;
      font-weight: 700;
      background: #0c4a6e;
      color: #e0f2fe;
    }}
    .method-patch {{
      background: #78350f;
      color: #fef3c7;
    }}
    .path-text {{
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.9rem;
      word-break: break-all;
    }}
    button, input, select, textarea {{
      font: inherit;
      color: var(--text);
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 0.55rem 0.85rem;
      min-height: 44px;
    }}
    button {{
      cursor: pointer;
      background: #0369a1;
      border-color: #0284c7;
      font-weight: 600;
    }}
    button:hover {{ background: #0284c7; }}
    .form-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 0.65rem;
      margin-top: 0.65rem;
    }}
    @media (max-width: 600px) {{
      .form-grid {{ grid-template-columns: 1fr; }}
    }}
    label {{
      display: flex;
      flex-direction: column;
      gap: 0.25rem;
      font-size: 0.85rem;
      color: var(--muted);
    }}
    .full-width {{ grid-column: 1 / -1; }}
    .status-line {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 0.5rem;
      font-size: 0.9rem;
      color: var(--muted);
    }}
    pre {{
      margin: 0;
      padding: 0.85rem;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: auto;
      max-height: 520px;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.84rem;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    #framePreview {{
      display: none;
      width: 100%;
      margin-top: 0.75rem;
      border-radius: 8px;
      border: 1px solid var(--border);
    }}
    @media (prefers-reduced-motion: reduce) {{
      * {{ transition: none !important; animation: none !important; }}
    }}
  </style>
</head>
<body>
  <a class="skip-link" href="#main-content">Skip to main content</a>
  <header>
    <div class="header-inner">
      <div>
        <h1>Solar Scout AI — Local GCS REST API Explorer</h1>
        <span class="badge">OpenAPI 3.1.0 · Offline-Safe · {auth_badge}</span>
      </div>
      <nav aria-label="API documentation links">
        <a href="/api/v1/openapi.json">OpenAPI 3.1 JSON</a>
        <a href="/api/v1/health">Health JSON</a>
      </nav>
    </div>
  </header>

  <main id="main-content">
    <div style="display:flex; flex-direction:column; gap:1.25rem;">
      <section aria-labelledby="get-endpoints-heading">
        <h2 id="get-endpoints-heading">Read Endpoints (Same-Origin Try-Out)</h2>
        <div class="endpoint-list">
          <div class="endpoint-row">
            <div><span class="method">GET</span> <span class="path-text">/api/v1/health</span></div>
            <button type="button" data-endpoint="/api/v1/health">Try it</button>
          </div>
          <div class="endpoint-row">
            <div><span class="method">GET</span> <span class="path-text">/api/v1/status</span></div>
            <button type="button" data-endpoint="/api/v1/status">Try it</button>
          </div>
          <div class="endpoint-row">
            <div><span class="method">GET</span> <span class="path-text">/api/v1/telemetry</span></div>
            <button type="button" data-endpoint="/api/v1/telemetry">Try it</button>
          </div>
          <div class="endpoint-row">
            <div><span class="method">GET</span> <span class="path-text">/api/v1/weather?lat=2.31&amp;lon=102.31</span></div>
            <button type="button" data-endpoint="/api/v1/weather?lat=2.31&amp;lon=102.31">Try it</button>
          </div>
          <div class="endpoint-row">
            <div><span class="method">GET</span> <span class="path-text">/api/v1/missions</span></div>
            <button type="button" data-endpoint="/api/v1/missions">Try it</button>
          </div>
          <div class="endpoint-row">
            <div><span class="method">GET</span> <span class="path-text">/api/v1/findings</span></div>
            <button type="button" data-endpoint="/api/v1/findings">Try it</button>
          </div>
          <div class="endpoint-row">
            <div><span class="method">GET</span> <span class="path-text">/api/v1/work-orders</span></div>
            <button type="button" data-endpoint="/api/v1/work-orders">Try it</button>
          </div>
          <div class="endpoint-row">
            <div><span class="method">GET</span> <span class="path-text">/api/v1/live/detections</span></div>
            <button type="button" data-endpoint="/api/v1/live/detections">Try it</button>
          </div>
          <div class="endpoint-row">
            <div><span class="method">GET</span> <span class="path-text">/api/v1/live/frame.jpg</span></div>
            <button type="button" data-image="/api/v1/live/frame.jpg">Preview JPEG</button>
          </div>
          <div class="endpoint-row">
            <div><span class="method">GET</span> <span class="path-text">/api/v1/openapi.json</span></div>
            <button type="button" data-endpoint="/api/v1/openapi.json">Try it</button>
          </div>
        </div>
      </section>

      <section aria-labelledby="patch-work-order-heading">
        <h2 id="patch-work-order-heading"><span class="method method-patch">PATCH</span> Update Work Order</h2>
        <form id="patchForm">
          <div class="form-grid">
            <label>
              Catalog / Finding ID
              <input id="woCatalogId" name="catalog_id" value="1" required>
            </label>
            <label>
              Mission ID
              <input id="woMissionId" name="mission_id" value="DEFAULT">
            </label>
            <label>
              Review Status
              <select id="woReviewStatus" name="review_status">{review_opts}</select>
            </label>
            <label>
              Engineering Severity
              <select id="woSeverity" name="engineering_severity">{sev_opts}</select>
            </label>
            <label>
              Maintenance Action
              <select id="woAction" name="maintenance_action">{act_opts}</select>
            </label>
            <label>
              Work Order Status
              <select id="woStatus" name="work_order_status">{wo_opts}</select>
            </label>
            <label>
              Assigned Crew
              <input id="woAssigned" name="assigned_to" placeholder="e.g. Field Team A">
            </label>
            <label>
              Due Date (YYYY-MM-DD)
              <input id="woDueDate" name="due_date" placeholder="2027-01-06">
            </label>
            <label class="full-width">
              Notes
              <input id="woNotes" name="notes" placeholder="Field inspection note">
            </label>
            <label class="full-width">
              Optional Bearer Token (sent in Authorization header)
              <input id="apiToken" type="password" autocomplete="off" placeholder="Leave blank if server has no token">
            </label>
            <div class="full-width">
              <button type="submit">Send PATCH /api/v1/work-orders/{{id}}</button>
            </div>
          </div>
        </form>
      </section>
    </div>

    <section aria-labelledby="response-heading">
      <h2 id="response-heading">Response Output</h2>
      <div class="status-line">
        <span id="reqLabel">Ready — choose an endpoint</span>
        <strong id="statusCode"></strong>
      </div>
      <pre id="responseBody" aria-live="polite">{{}}</pre>
      <img id="framePreview" alt="Latest live solar inspection preview frame">
    </section>
  </main>

  <script>
    const reqLabel = document.getElementById("reqLabel");
    const statusCode = document.getElementById("statusCode");
    const responseBody = document.getElementById("responseBody");
    const framePreview = document.getElementById("framePreview");

    async function callGet(path) {{
      framePreview.style.display = "none";
      reqLabel.textContent = "GET " + path;
      statusCode.textContent = "Loading...";
      try {{
        const res = await fetch(path, {{ cache: "no-store" }});
        statusCode.textContent = "HTTP " + res.status;
        const text = await res.text();
        try {{
          responseBody.textContent = JSON.stringify(JSON.parse(text), null, 2);
        }} catch (_) {{
          responseBody.textContent = text;
        }}
      }} catch (err) {{
        statusCode.textContent = "ERROR";
        responseBody.textContent = String(err);
      }}
    }}

    async function loadFrame(path) {{
      reqLabel.textContent = "GET " + path;
      statusCode.textContent = "Loading...";
      try {{
        const res = await fetch(path, {{ cache: "no-store" }});
        statusCode.textContent = "HTTP " + res.status;
        if (!res.ok) {{
          framePreview.style.display = "none";
          responseBody.textContent = await res.text();
          return;
        }}
        const blob = await res.blob();
        framePreview.src = URL.createObjectURL(blob);
        framePreview.style.display = "block";
        responseBody.textContent = JSON.stringify({{ content_type: res.headers.get("content-type"), bytes: blob.size }}, null, 2);
      }} catch (err) {{
        statusCode.textContent = "ERROR";
        responseBody.textContent = String(err);
      }}
    }}

    document.querySelectorAll("button[data-endpoint]").forEach((btn) => {{
      btn.addEventListener("click", () => callGet(btn.getAttribute("data-endpoint")));
    }});
    document.querySelectorAll("button[data-image]").forEach((btn) => {{
      btn.addEventListener("click", () => loadFrame(btn.getAttribute("data-image")));
    }});

    document.getElementById("patchForm").addEventListener("submit", async (evt) => {{
      evt.preventDefault();
      framePreview.style.display = "none";
      const cid = encodeURIComponent(document.getElementById("woCatalogId").value.trim());
      const path = "/api/v1/work-orders/" + cid;
      const payload = {{
        mission_id: document.getElementById("woMissionId").value.trim() || "DEFAULT",
        review_status: document.getElementById("woReviewStatus").value,
        engineering_severity: document.getElementById("woSeverity").value,
        maintenance_action: document.getElementById("woAction").value,
        work_order_status: document.getElementById("woStatus").value,
        assigned_to: document.getElementById("woAssigned").value,
        due_date: document.getElementById("woDueDate").value,
        notes: document.getElementById("woNotes").value
      }};
      const headers = {{ "Content-Type": "application/json" }};
      const tok = document.getElementById("apiToken").value.trim();
      if (tok) {{
        headers["Authorization"] = "Bearer " + tok;
      }}
      reqLabel.textContent = "PATCH " + path;
      statusCode.textContent = "Sending...";
      try {{
        const res = await fetch(path, {{
          method: "PATCH",
          headers,
          body: JSON.stringify(payload),
          cache: "no-store"
        }});
        statusCode.textContent = "HTTP " + res.status;
        const text = await res.text();
        try {{
          responseBody.textContent = JSON.stringify(JSON.parse(text), null, 2);
        }} catch (_) {{
          responseBody.textContent = text;
        }}
      }} catch (err) {{
        statusCode.textContent = "ERROR";
        responseBody.textContent = String(err);
      }}
    }});
  </script>
</body>
</html>
"""


# --------------------------------------------------------------------------- #
# Security & Validation Helpers
# --------------------------------------------------------------------------- #
def validate_bind_security(
    host: str,
    api_token: Optional[str],
    allow_unauthenticated_lan: bool,
) -> Tuple[bool, str]:
    """Refuse non-localhost bind without an API token unless explicitly overridden."""
    norm_host = str(host or "127.0.0.1").strip().lower()
    if norm_host in LOCALHOST_HOSTS:
        return True, "localhost bind permitted"
    if api_token and str(api_token).strip():
        return True, "non-localhost bind protected by Bearer token"
    if allow_unauthenticated_lan:
        return True, "non-localhost bind explicitly allowed via --allow-unauthenticated-lan"
    return (
        False,
        f"Refusing to bind non-localhost interface '{host}' without authentication. "
        "Provide --token / SOLAR_SCOUT_API_TOKEN or pass --allow-unauthenticated-lan explicitly.",
    )


def _validate_and_merge_work_order_patch(
    catalog_id: str,
    body: Mapping[str, Any],
    *,
    out_dir: Path,
    db_path: Path,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not body:
        return None, "Request body must contain at least one updatable field."

    unknown_keys = sorted(set(body.keys()) - _PATCH_ALLOWED_KEYS)
    if unknown_keys:
        return None, f"Unknown field(s): {', '.join(unknown_keys)}"

    if "mission_id" in body and body["mission_id"] is not None:
        if not isinstance(body["mission_id"], str) or not body["mission_id"].strip():
            return None, "mission_id must be a non-empty string."
        mission_id = body["mission_id"].strip()
    else:
        mission_id = "DEFAULT"

    # Load existing record if present to support partial PATCH updates cleanly
    existing: Dict[str, Any] = _default_review_dict(catalog_id, mission_id)
    try:
        mdb = _load_mission_db()
        cur_map = mdb.get_finding_reviews(mission_id=mission_id, db_path=db_path)
        if catalog_id in cur_map:
            existing.update(cur_map[catalog_id])
    except Exception:
        pass

    def _validate_enum(field: str, allowed: Sequence[str], default_val: str) -> Tuple[Optional[str], Optional[str]]:
        if field not in body:
            return default_val, None
        val = body[field]
        if not isinstance(val, str) or val not in allowed:
            return None, f"Invalid {field} '{val}'. Allowed values: {', '.join(allowed)}"
        return val, None

    review_status, err = _validate_enum("review_status", ALLOWED_REVIEW_STATUSES, existing["review_status"])
    if err:
        return None, err

    engineering_severity, err = _validate_enum(
        "engineering_severity", ALLOWED_ENGINEERING_SEVERITIES, existing["engineering_severity"]
    )
    if err:
        return None, err

    maintenance_action, err = _validate_enum(
        "maintenance_action", ALLOWED_MAINTENANCE_ACTIONS, existing["maintenance_action"]
    )
    if err:
        return None, err

    work_order_status, err = _validate_enum(
        "work_order_status", ALLOWED_WORK_ORDER_STATUSES, existing["work_order_status"]
    )
    if err:
        return None, err

    str_fields: Dict[str, str] = {}
    for key in ("notes", "assigned_to", "due_date", "condition_label"):
        if key in body:
            val = body[key]
            if val is None:
                str_fields[key] = ""
            elif isinstance(val, str):
                str_fields[key] = val
            else:
                return None, f"Field '{key}' must be a string."
        else:
            str_fields[key] = str(existing.get(key) or "")

    def _validate_num(field: str, lo: float, hi: float, default_val: Any) -> Tuple[Optional[float], Optional[str]]:
        if field not in body:
            return (float(default_val) if default_val is not None else None), None
        val = body[field]
        if val is None:
            return None, None
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None, f"Field '{field}' must be a number."
        fval = float(val)
        if not math.isfinite(fval) or not (lo <= fval <= hi):
            return None, f"Field '{field}' must be between {lo} and {hi}."
        return fval, None

    target_lat, err = _validate_num("target_lat", -90.0, 90.0, existing.get("target_lat"))
    if err:
        return None, err
    target_lon, err = _validate_num("target_lon", -180.0, 180.0, existing.get("target_lon"))
    if err:
        return None, err
    ai_confidence, err = _validate_num("ai_confidence", 0.0, 1.0, existing.get("ai_confidence"))
    if err:
        return None, err

    # Backfill geolocation/condition metadata from GeoJSON if available and still unset
    if target_lat is None or target_lon is None or not str_fields["condition_label"]:
        gj = _read_json_file(out_dir / "module_b_inventory.geojson")
        if isinstance(gj, dict):
            for feat in gj.get("features", []):
                props = feat.get("properties") if isinstance(feat, Mapping) else None
                if isinstance(props, Mapping) and str(props.get("catalog_id", feat.get("id"))) == catalog_id:
                    if target_lat is None and isinstance(props.get("latitude"), (int, float)):
                        target_lat = float(props["latitude"])
                    if target_lon is None and isinstance(props.get("longitude"), (int, float)):
                        target_lon = float(props["longitude"])
                    if not str_fields["condition_label"] and props.get("panel_condition"):
                        str_fields["condition_label"] = str(props["panel_condition"])
                    if ai_confidence is None and isinstance(props.get("confidence"), (int, float)):
                        ai_confidence = float(props["confidence"])
                    break

    return {
        "mission_id": mission_id,
        "catalog_id": catalog_id,
        "review_status": review_status,
        "engineering_severity": engineering_severity,
        "maintenance_action": maintenance_action,
        "work_order_status": work_order_status,
        "notes": str_fields["notes"],
        "assigned_to": str_fields["assigned_to"],
        "due_date": str_fields["due_date"],
        "condition_label": str_fields["condition_label"],
        "target_lat": target_lat,
        "target_lon": target_lon,
        "ai_confidence": ai_confidence,
    }, None


# --------------------------------------------------------------------------- #
# HTTP Server & Request Handler
# --------------------------------------------------------------------------- #
class _GcsThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _make_handler(
    *,
    out_dir: Path,
    db_path: Path,
    api_token: Optional[str],
    cors_origin: Optional[str],
):
    clean_token = str(api_token).strip() if api_token else ""
    clean_cors = str(cors_origin).strip() if cors_origin else ""

    class GcsRestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _add_common_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if clean_cors:
                self.send_header("Access-Control-Allow-Origin", clean_cors)
                self.send_header("Access-Control-Allow-Methods", "GET, PATCH, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
                if clean_cors != "*":
                    self.send_header("Vary", "Origin")

        def _send_bytes(
            self,
            status: int,
            body: bytes,
            content_type: str,
            *,
            extra_headers: Optional[Mapping[str, str]] = None,
            close_conn: bool = False,
        ) -> None:
            if close_conn:
                self.close_connection = True
            self.send_response(int(status))
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self._add_common_headers()
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            if close_conn:
                self.send_header("Connection", "close")
            self.end_headers()
            if body:
                self.wfile.write(body)

        def _send_json(
            self,
            status: int,
            payload: Mapping[str, Any],
            *,
            extra_headers: Optional[Mapping[str, str]] = None,
            close_conn: bool = False,
        ) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(
                status,
                raw,
                "application/json; charset=utf-8",
                extra_headers=extra_headers,
                close_conn=close_conn,
            )

        def _server_base_url(self) -> str:
            host_hdr = self.headers.get("Host")
            if host_hdr:
                return f"http://{host_hdr}"
            host, port = self.server.server_address[:2]
            return f"http://{host}:{port}"

        def _check_bearer_auth(self) -> bool:
            if not clean_token:
                return True
            auth = self.headers.get("Authorization", "")
            parts = auth.split(" ", 1)
            if len(parts) != 2 or parts[0].lower() != "bearer":
                return False
            return hmac.compare_digest(parts[1].strip(), clean_token)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self.send_header("Allow", "GET, PATCH, OPTIONS")
            self._add_common_headers()
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)

            try:
                if path == "/":
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "service": "solar-scout-gcs-rest-api",
                            "version": API_VERSION,
                            "docs": "/api/v1/docs",
                            "openapi": "/api/v1/openapi.json",
                        },
                    )
                    return

                if path == "/api/v1/health":
                    self._send_json(HTTPStatus.OK, _collect_health_payload(out_dir, db_path))
                    return

                if path == "/api/v1/status":
                    self._send_json(
                        HTTPStatus.OK,
                        _collect_status_payload(out_dir, db_path, auth_enabled=bool(clean_token)),
                    )
                    return

                if path == "/api/v1/telemetry":
                    self._send_json(HTTPStatus.OK, _get_live_telemetry_snapshot())
                    return

                if path == "/api/v1/weather":
                    def_lat, def_lon = _inventory_centroid(out_dir)
                    try:
                        lat = float(qs["lat"][0]) if "lat" in qs else def_lat
                        lon = float(qs["lon"][0]) if "lon" in qs else def_lon
                    except (ValueError, IndexError):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "lat and lon must be valid numbers"})
                        return
                    if not (math.isfinite(lat) and -90.0 <= lat <= 90.0 and math.isfinite(lon) and -180.0 <= lon <= 180.0):
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "lat must be in [-90, 90] and lon must be in [-180, 180]"},
                        )
                        return
                    force = str((qs.get("force_refresh") or ["false"])[0]).lower() in ("1", "true", "yes")
                    self._send_json(
                        HTTPStatus.OK,
                        _fetch_weather_payload(out_dir, lat=lat, lon=lon, force_refresh=force),
                    )
                    return

                if path == "/api/v1/live/frame.jpg":
                    frame_path = out_dir / "latest_frame.jpg"
                    if not frame_path.is_file():
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "live preview frame not available"})
                        return
                    data = frame_path.read_bytes()
                    if not data:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "live preview frame is empty"})
                        return
                    self._send_bytes(HTTPStatus.OK, data, "image/jpeg")
                    return

                if path == "/api/v1/live/detections":
                    det_path = out_dir / "latest_detections.json"
                    if not det_path.is_file():
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "live detections not available"})
                        return
                    parsed_det = _read_json_file(det_path)
                    if parsed_det is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "live detections JSON unreadable"})
                        return
                    raw_det = json.dumps(parsed_det, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(HTTPStatus.OK, raw_det, "application/json; charset=utf-8")
                    return

                if path == "/api/v1/missions":
                    mdb = _load_mission_db()
                    missions = mdb.list_missions(db_path=db_path)
                    self._send_json(HTTPStatus.OK, {"count": len(missions), "missions": missions})
                    return

                if path.startswith("/api/v1/missions/"):
                    mid = unquote(path[len("/api/v1/missions/"):]).strip()
                    if not mid or "/" in mid:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "mission not found"})
                        return
                    mdb = _load_mission_db()
                    missions = mdb.list_missions(db_path=db_path)
                    match = next((m for m in missions if str(m.get("mission_id")) == mid), None)
                    if match is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"mission not found: {mid}"})
                        return
                    events = mdb.list_mission_events(mission_id=mid, db_path=db_path)
                    payload = dict(match)
                    payload["events"] = events
                    self._send_json(HTTPStatus.OK, payload)
                    return

                if path == "/api/v1/findings":
                    mid_q = (qs.get("mission_id") or [None])[0]
                    cond_q = (qs.get("condition") or [None])[0]
                    wo_q = (qs.get("work_order_status") or [None])[0]
                    rev_q = (qs.get("review_status") or [None])[0]
                    active_mid, findings = _load_findings(out_dir, db_path, mission_id=mid_q)
                    if cond_q:
                        findings = [
                            f for f in findings
                            if str(f.get("panel_condition") or "").lower() == cond_q.strip().lower()
                        ]
                    if wo_q:
                        findings = [
                            f for f in findings
                            if str((f.get("review") or {}).get("work_order_status") or "").lower() == wo_q.strip().lower()
                        ]
                    if rev_q:
                        findings = [
                            f for f in findings
                            if str((f.get("review") or {}).get("review_status") or "").lower() == rev_q.strip().lower()
                        ]
                    self._send_json(
                        HTTPStatus.OK,
                        {"count": len(findings), "mission_id": active_mid, "findings": findings},
                    )
                    return

                if path.startswith("/api/v1/findings/"):
                    fid = unquote(path[len("/api/v1/findings/"):]).strip()
                    if not fid or "/" in fid:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "finding not found"})
                        return
                    mid_q = (qs.get("mission_id") or [None])[0]
                    _, findings = _load_findings(out_dir, db_path, mission_id=mid_q)
                    match = next((f for f in findings if str(f.get("catalog_id")) == fid), None)
                    if match is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"finding not found: {fid}"})
                        return
                    self._send_json(HTTPStatus.OK, match)
                    return

                if path == "/api/v1/work-orders":
                    mdb = _load_mission_db()
                    rows = mdb.list_all_finding_reviews(db_path=db_path)
                    mid_q = (qs.get("mission_id") or [None])[0]
                    status_q = (qs.get("status") or [None])[0]
                    if mid_q:
                        rows = [r for r in rows if str(r.get("mission_id")) == mid_q.strip()]
                    if status_q:
                        rows = [
                            r for r in rows
                            if str(r.get("work_order_status") or "").lower() == status_q.strip().lower()
                        ]
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "count": len(rows),
                            "work_orders": rows,
                            "allowed_values": {
                                "review_status": list(ALLOWED_REVIEW_STATUSES),
                                "engineering_severity": list(ALLOWED_ENGINEERING_SEVERITIES),
                                "maintenance_action": list(ALLOWED_MAINTENANCE_ACTIONS),
                                "work_order_status": list(ALLOWED_WORK_ORDER_STATUSES),
                            },
                        },
                    )
                    return

                if path == "/api/v1/openapi.json":
                    self._send_json(HTTPStatus.OK, build_openapi_spec(server_url=self._server_base_url()))
                    return

                if path == "/api/v1/docs":
                    html_doc = _render_docs_html(auth_enabled=bool(clean_token)).encode("utf-8")
                    self._send_bytes(HTTPStatus.OK, html_doc, "text/html; charset=utf-8")
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown endpoint: {path}"})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"internal server error: {exc}"})

        def do_PATCH(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/")

            if not path.startswith("/api/v1/work-orders/"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown PATCH endpoint: {path}"})
                return

            catalog_id = unquote(path[len("/api/v1/work-orders/"):]).strip()
            if not catalog_id or "/" in catalog_id:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "valid catalog_id path parameter required"})
                return

            # Read Content-Length up front so we can drain cleanly on rejection if small
            raw_len_hdr = self.headers.get("Content-Length")
            try:
                content_length = int(raw_len_hdr) if raw_len_hdr is not None else -1
            except ValueError:
                content_length = -1

            if not self._check_bearer_auth():
                if 0 < content_length <= _MAX_DRAIN_BYTES:
                    try:
                        self.rfile.read(content_length)
                    except OSError:
                        pass
                self._send_json(
                    HTTPStatus.UNAUTHORIZED,
                    {"error": "unauthorized: valid Authorization: Bearer <token> required"},
                    extra_headers={"WWW-Authenticate": "Bearer"},
                    close_conn=True,
                )
                return

            if content_length < 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "valid Content-Length header required"})
                return

            if content_length > MAX_PATCH_BODY_BYTES:
                if content_length <= _MAX_DRAIN_BYTES:
                    try:
                        self.rfile.read(content_length)
                    except OSError:
                        pass
                self._send_json(
                    413,
                    {"error": f"payload exceeds maximum allowed size of {MAX_PATCH_BODY_BYTES} bytes"},
                    close_conn=True,
                )
                return

            raw = self.rfile.read(content_length) if content_length > 0 else b""
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON payload: {exc}"})
                return

            if not isinstance(body, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON payload must be an object"})
                return

            merged, err = _validate_and_merge_work_order_patch(
                catalog_id,
                body,
                out_dir=out_dir,
                db_path=db_path,
            )
            if err or merged is None:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": err or "invalid work order payload"})
                return

            try:
                mdb = _load_mission_db()
                mdb.upsert_finding_review(
                    merged["catalog_id"],
                    merged["review_status"],
                    mission_id=merged["mission_id"],
                    notes=merged["notes"],
                    engineering_severity=merged["engineering_severity"],
                    maintenance_action=merged["maintenance_action"],
                    work_order_status=merged["work_order_status"],
                    assigned_to=merged["assigned_to"],
                    due_date=merged["due_date"],
                    target_lat=merged["target_lat"],
                    target_lon=merged["target_lon"],
                    condition_label=merged["condition_label"],
                    ai_confidence=merged["ai_confidence"],
                    db_path=db_path,
                )
                saved_map = mdb.get_finding_reviews(mission_id=merged["mission_id"], db_path=db_path)
                saved = saved_map.get(merged["catalog_id"], merged)
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"failed to persist work order: {exc}"})
                return

            self._send_json(HTTPStatus.OK, {"status": "updated", "work_order": saved})

    return GcsRestHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    out_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
    api_token: Optional[str] = None,
    cors_origin: Optional[str] = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer for the Local GCS REST API."""
    resolved_out = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    resolved_db = Path(db_path) if db_path is not None else (resolved_out / "mission_control.db")
    handler_cls = _make_handler(
        out_dir=resolved_out,
        db_path=resolved_db,
        api_token=api_token,
        cors_origin=cors_origin,
    )
    return _GcsThreadingHTTPServer((host, int(port)), handler_cls)


# --------------------------------------------------------------------------- #
# CLI Entrypoint
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Solar Scout AI — Pure-stdlib Local GCS REST API (OpenAPI 3.1 + offline /api/v1/docs)"
    )
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    ap.add_argument(
        "--token",
        default=None,
        help="Optional Bearer token for write endpoints (defaults to SOLAR_SCOUT_API_TOKEN env var)",
    )
    ap.add_argument("--cors-origin", default=None, help="Optional Access-Control-Allow-Origin value")
    ap.add_argument("--out-dir", default=None, help="Outputs directory (default: outputs/)")
    ap.add_argument("--db-path", default=None, help="SQLite database path (default: <out-dir>/mission_control.db)")
    ap.add_argument(
        "--allow-unauthenticated-lan",
        action="store_true",
        help="Explicitly allow binding to a non-localhost interface without a Bearer token",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    effective_token = args.token if args.token is not None else os.environ.get("SOLAR_SCOUT_API_TOKEN")
    if effective_token is not None:
        effective_token = effective_token.strip() or None

    allowed, reason = validate_bind_security(args.host, effective_token, bool(args.allow_unauthenticated_lan))
    if not allowed:
        print(f"[GCS-REST] ERROR: {reason}", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUT_DIR
    db_path = Path(args.db_path) if args.db_path else (out_dir / "mission_control.db")
    server = create_server(
        host=args.host,
        port=args.port,
        out_dir=out_dir,
        db_path=db_path,
        api_token=effective_token,
        cors_origin=args.cors_origin,
    )
    bind_host, bind_port = server.server_address[:2]
    auth_mode = "Bearer token enabled" if effective_token else "unauthenticated"
    print(
        f"[GCS-REST] Serving Solar Scout API on http://{bind_host}:{bind_port} "
        f"({auth_mode}, docs=http://{bind_host}:{bind_port}/api/v1/docs)"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[GCS-REST] Server stopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
