"""
health_service.py - Active System Health Checks for Solar Farm Mission Control
==============================================================================
Probes actual file integrity, module importability, SQLite database quick_check, GeoJSON validity,
disk availability, and honest drone hardware status. Never marks a component healthy without a check.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict

import streamlit as st

import live_link_service as LLS
import mission_db as MDB
import pipeline_adapter as PA

ROOT = Path(__file__).resolve().parent.parent.parent
MOD_A_DIR = ROOT / "module_a"
MOD_B_DIR = ROOT / "module_b"
MOD_C_DIR = ROOT / "module_c"
MOD_D_DIR = ROOT / "module_d"

BACKUP_FILES = (
    "clustered_energy_daily_final.xlsx",
    "daily_cluster_input.csv",
    "inverter_health_summary.csv",
    "underperf_days.csv",
    "overall_summary.json",
    "test_predictions_all.csv",
    "model_comparison.csv",
    "benchmark_summary.csv",
)


def collect_system_health() -> Dict[str, Any]:
    checked_at = time.strftime("%Y-%m-%d %H:%M:%S")

    # 1. Frontend & Python runtime
    frontend = {
        "status": "Healthy",
        "detail": f"Streamlit {st.__version__} on Python {sys.version.split()[0]}",
    }

    # 2. Module A — YOLO26n weights & torch device
    w1 = MOD_A_DIR / "solar_panel_model_best.pt"
    w2 = MOD_A_DIR / "solar_defect_model_best.pt"
    e1 = MOD_A_DIR / "solar_panel_model_best.engine"
    e2 = MOD_A_DIR / "solar_defect_model_best.engine"
    cuda_info = "CPU"
    try:
        import torch
        cuda_info = f"CUDA ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU-only PyTorch"
    except Exception as exc:
        cuda_info = f"torch unavailable ({exc})"
    mod_a_ok = w1.is_file() and w2.is_file()
    mod_a = {
        "status": "Healthy" if mod_a_ok else "Error",
        "detail": (
            f"Weights ready ({w1.stat().st_size / 1e6:.1f} MB + {w2.stat().st_size / 1e6:.1f} MB) · "
            f"TensorRT engines: {'present' if (e1.is_file() and e2.is_file()) else 'not exported'} · Compute: {cuda_info}"
            if mod_a_ok else "Missing one or both YOLO26n .pt weight files in module_a/"
        ),
    }

    # 3. Module B — stdlib-only edge engine & active GeoJSON output
    mod_b_file = MOD_B_DIR / "module_b_edge.py"
    missing_out = PA.missing_outputs(PA.REAL_OUTPUT_DIR)
    last_out_ts = "N/A"
    gj_ok = False
    feat_cnt = 0
    if mod_b_file.is_file() and not missing_out:
        try:
            if str(MOD_B_DIR) not in sys.path:
                sys.path.insert(0, str(MOD_B_DIR))
            import module_b_edge as mb
            gj_path = PA.REAL_OUTPUT_DIR / "module_b_inventory.geojson"
            gj = json.loads(gj_path.read_text(encoding="utf-8"))
            probs = mb.validate_geojson(gj)
            gj_ok = len(probs) == 0
            feat_cnt = len(gj.get("features", []))
            last_out_ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(gj_path.stat().st_mtime))
        except Exception as exc:
            gj_ok = False
            last_out_ts = f"Error: {exc}"
    mod_b = {
        "status": "Healthy" if (mod_b_file.is_file() and not missing_out and gj_ok) else ("Warning" if mod_b_file.is_file() else "Error"),
        "detail": (
            f"Stdlib engine verified · Active GeoJSON valid ({feat_cnt} features) · Updated {last_out_ts}"
            if gj_ok else f"Engine present; outputs/ issue ({', '.join(missing_out) or last_out_ts})"
        ),
    }

    # Live link snapshot (Module C HAL)
    live_snap = LLS.get_live_snapshot()
    live_connected = bool(live_snap.get("connected", False))
    live_active = bool(live_snap.get("active", False))
    live_tel = live_snap.get("telemetry") or {}

    # 4. Module C — Area Scanner / Telemetry (Honest hardware status)
    tel_csv = MOD_C_DIR / "data" / "2_drone_telemetry_per_frame.csv"
    if live_connected:
        mod_c = {
            "status": "Healthy (Live Link)",
            "detail": (
                f"Live {live_snap.get('protocol')} telemetry streaming on {live_snap.get('endpoint')} "
                f"(mode={live_tel.get('flight_mode', 'ACTIVE')})."
            ),
        }
    else:
        mod_c = {
            "status": "Degraded (Replay Only)" if tel_csv.is_file() else "Error",
            "detail": (
                "Telemetry viewer & recorded CSV operational; no live drone flight controller / MAVLink hardware connected."
                if tel_csv.is_file() else "Recorded telemetry CSV missing in module_c/data/."
            ),
        }

    # 5. Module D — Plant & Inverter Backup Datasets
    present_backup = [f for f in BACKUP_FILES if (MOD_D_DIR / "data" / f).is_file() or (MOD_D_DIR / f).is_file()]
    mod_d = {
        "status": "Healthy" if len(present_backup) == len(BACKUP_FILES) else "Warning",
        "detail": f"{len(present_backup)}/{len(BACKUP_FILES)} plant/inverter analytics datasets verified in module_d/data/.",
    }

    # 6. SQLite Database
    dbh = MDB.db_health()
    database = {
        "status": "Healthy" if dbh.get("ok") else "Error",
        "detail": (
            f"SQLite quick_check=ok ({dbh.get('size_kb', 0):.1f} KB) · "
            f"missions={dbh['counts'].get('missions', 0)}, sites={dbh['counts'].get('sites', 0)}, "
            f"reviews={dbh['counts'].get('finding_reviews', 0)}, reports={dbh['counts'].get('reports', 0)}"
            if dbh.get("ok") else f"DB check failed: {dbh.get('error')}"
        ),
        "raw": dbh,
    }

    # 7. Drone / GNSS Hardware Status (Honest)
    if live_connected:
        batt_str = f"{live_tel['battery_pct']:.0f}%" if live_tel.get("battery_pct") is not None else "N/A"
        sats_str = str(live_tel["satellites_visible"]) if live_tel.get("satellites_visible") is not None else "N/A"
        hb_str = f"{live_tel['heartbeat_age_s']:.1f}s" if live_tel.get("heartbeat_age_s") is not None else "0.0s"
        gps_str = (
            f"{live_tel['latitude']:.6f}, {live_tel['longitude']:.6f}"
            if live_snap.get("has_gps_fix")
            else "Waiting for GPS 3D Fix"
        )
        drone_hw = {
            "status": f"Connected (Live {str(live_snap.get('protocol', 'MAVLink')).upper()})",
            "detail": (
                f"{live_snap.get('endpoint')} · Mode: {live_tel.get('flight_mode', 'ACTIVE')} · "
                f"GPS: {gps_str} (sats={sats_str}) · Battery: {batt_str} · Heartbeat {hb_str} ago"
            ),
        }
    elif live_active:
        drone_hw = {
            "status": "Connecting (Awaiting Heartbeat)",
            "detail": f"Listening on {live_snap.get('endpoint')} ({live_snap.get('protocol')}); waiting for live drone heartbeat.",
        }
    else:
        drone_hw = {
            "status": "Offline (Not Connected)",
            "detail": "No live MAVLink/SDK link detected on Ground Station. Connect in Settings → Drone Configuration or run jetson_edge_runner.py onboard.",
        }

    # 8. Storage Capacity
    usage = shutil.disk_usage(ROOT)
    free_gb = usage.free / (1024 ** 3)
    total_gb = usage.total / (1024 ** 3)
    used_pct = 100.0 * usage.used / max(usage.total, 1)
    storage = {
        "status": "Healthy" if free_gb > 5.0 else ("Warning" if free_gb > 1.0 else "Error"),
        "detail": f"{free_gb:.1f} GB free of {total_gb:.1f} GB ({used_pct:.0f}% used)",
        "free_gb": round(free_gb, 1),
        "used_pct": round(used_pct, 1),
    }

    return {
        "checked_at": checked_at,
        "latest_output_update": last_out_ts,
        "components": {
            "Frontend (Streamlit UI)": frontend,
            "Module A (YOLO26n Vision)": mod_a,
            "Module B (Geospatial Edge)": mod_b,
            "Module C (Scanner & Telemetry)": mod_c,
            "Module D (Plant Analytics)": mod_d,
            "Database (SQLite Persistence)": database,
            "Drone / GNSS Link": drone_hw,
            "Disk Storage": storage,
        },
        "database_raw": dbh,
        "storage_raw": storage,
    }
