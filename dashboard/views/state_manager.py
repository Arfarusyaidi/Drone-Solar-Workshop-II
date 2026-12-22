"""
state_manager.py — Centralized Session State, Cached Loaders & Operational Alert Engine
========================================================================================
Ensures consistent session_state initialization across all pages, caches system health
probes cleanly, computes flight route progress metrics from telemetry, and derives
truthful operational alerts strictly from real system outputs (never fabricated).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st

import health_service as HS
import mission_control_view as MC
import mission_db as MDB
from views.design_system import MODE_LEGACY, MODE_LIVE, MODE_LIVE_TELEMETRY, MODE_REAL, PAGE_OVERVIEW, active_theme_type
from views.helpers import condition_label, fmt_duration, is_defect_class


def init_app_state(telemetry_csv: Path, mission_seed: Optional[Mapping[str, Any]] = None) -> None:
    """Initialize all shared dashboard session-state keys in one centralized place."""
    MDB.init_db()
    MC.init_control_state(telemetry_csv, mission_seed=mission_seed)

    defaults: Dict[str, Any] = {
        "nav_page": PAGE_OVERVIEW,
        "data_source_mode": MODE_REAL,
        "playback_delay": 0.6,
        "playing": False,
        "health_refresh_nonce": 0,
        "plan_site_name": "UTeM Solar Farm (Recorded Flight Site)",
        "plan_drone_id": "SCOUT_01",
        "map_default_layer": "satellite",
        "map_default_zoom": 19,
        "map_show_aoi": True,
        "map_show_restricted": True,
        "map_show_coverage": True,
        "map_show_blocks": True,
        "pref_confirm_actions": True,
        "pref_coord_decimals": 6,
        "pref_alert_filter": "All",
        "hud_view_mode": "Tactical 3D HUD",
        "hud_theme": "light",
        "hud_3d_enabled": True,
        "hud_terrain_exaggeration": 1.3,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


@st.cache_data(ttl="30s", max_entries=4, show_spinner=False)
def get_cached_health(refresh_nonce: int = 0) -> Dict[str, Any]:
    """Cached wrapper around health_service.collect_system_health() so header renders instantaneously."""
    _ = refresh_nonce
    return HS.collect_system_health()


def invalidate_health_cache() -> None:
    get_cached_health.clear()
    st.session_state["health_refresh_nonce"] = int(st.session_state.get("health_refresh_nonce", 0)) + 1


def summarize_health(health: Mapping[str, Any]) -> Tuple[str, str, int, int]:
    """Return (short_label, badge_color, healthy_count, total_count) from health_service output."""
    comps = health.get("components") or {}
    total = len(comps)
    if total == 0:
        return ("Unknown", "gray", 0, 0)
    healthy = 0
    errors = 0
    for info in comps.values():
        s = str(info.get("status", "")).lower()
        if "healthy" in s:
            healthy += 1
        elif "error" in s or "failed" in s:
            errors += 1
    if errors > 0:
        return (f"{errors} Error · {healthy}/{total} OK", "red", healthy, total)
    if healthy == total:
        return (f"All {total}/{total} Healthy", "green", healthy, total)
    return (f"{healthy}/{total} Healthy", "orange", healthy, total)


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    rlat1, rlon1 = math.radians(lat1), math.radians(lon1)
    rlat2, rlon2 = math.radians(lat2), math.radians(lon2)
    dlat, dlon = rlat2 - rlat1, rlon2 - rlon1
    h = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2) ** 2
    return 2.0 * 6_371_000.0 * math.asin(min(1.0, math.sqrt(max(0.0, h))))


def compute_route_distances(tel_df: pd.DataFrame, view_frame: int) -> Dict[str, float]:
    """Compute cumulative completed, remaining, and total telemetry track distances in metres (vectorized)."""
    if tel_df is None or len(tel_df) < 2:
        return {"completed_m": 0.0, "remaining_m": 0.0, "total_m": 0.0}
    lats = pd.to_numeric(tel_df["Telemetry_Lat"], errors="coerce").to_numpy(dtype=np.float64)
    lons = pd.to_numeric(tel_df["Telemetry_Lon"], errors="coerce").to_numpy(dtype=np.float64)
    fidxs = pd.to_numeric(tel_df["Frame_Index"], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(lats) & np.isfinite(lons) & np.isfinite(fidxs)
    if valid.sum() < 2:
        return {"completed_m": 0.0, "remaining_m": 0.0, "total_m": 0.0}
    lats = np.radians(lats[valid])
    lons = np.radians(lons[valid])
    fidxs = fidxs[valid]
    dlat = lats[1:] - lats[:-1]
    dlon = lons[1:] - lons[:-1]
    h = np.sin(dlat * 0.5) ** 2 + np.cos(lats[:-1]) * np.cos(lats[1:]) * (np.sin(dlon * 0.5) ** 2)
    segs = 2.0 * 6_371_000.0 * np.arcsin(np.minimum(1.0, np.sqrt(np.maximum(0.0, h))))
    done_mask = fidxs[1:] <= float(view_frame)
    completed_m = float(segs[done_mask].sum())
    remaining_m = float(segs[~done_mask].sum())
    return {
        "completed_m": round(completed_m, 1),
        "remaining_m": round(remaining_m, 1),
        "total_m": round(completed_m + remaining_m, 1),
    }


def decimate_coord_path(coords: Sequence[Sequence[float]], max_pts: int = 600) -> List[List[float]]:
    """Downsample dense flight polylines while preserving exact start, turn corners, and current/end position."""
    n = len(coords)
    if n <= max_pts or max_pts < 4:
        return [list(c) for c in coords]
    keep = {0, n - 1}
    # Preserve sharp heading turns (lawnmower swath corners)
    for i in range(1, n - 1):
        ax, ay = coords[i][0] - coords[i - 1][0], coords[i][1] - coords[i - 1][1]
        bx, by = coords[i + 1][0] - coords[i][0], coords[i + 1][1] - coords[i][1]
        na = math.hypot(ax, ay)
        nb = math.hypot(bx, by)
        if na > 1e-9 and nb > 1e-9:
            cos_t = (ax * bx + ay * by) / (na * nb)
            if cos_t < 0.92:  # > ~23 deg heading change
                keep.add(i)
    budget = max(2, max_pts - len(keep))
    for k in range(budget):
        keep.add(int(round(k * (n - 1) / max(1, budget - 1))))
    ordered = sorted(keep)
    if len(ordered) > max_pts:
        idxs = [ordered[int(round(i * (len(ordered) - 1) / (max_pts - 1)))] for i in range(max_pts)]
        idxs[0], idxs[-1] = 0, n - 1
        ordered = sorted(set(idxs))
    return [list(coords[i]) for i in ordered]


def build_operational_alerts(
    *,
    mode: str,
    data_ready: bool,
    data_missing_msg: Optional[str],
    cat_df: pd.DataFrame,
    view_frame: int,
    real: bool,
    geo_state: Optional[Mapping[str, Any]],
    pipeline_warnings: Sequence[str],
    health: Optional[Mapping[str, Any]] = None,
    live_snapshot: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, str]]:
    """Assemble truthful operational alerts from live pipeline outputs, planner state, and health probes."""
    alerts: List[Dict[str, str]] = []

    # 1. Pipeline execution or missing-data errors
    gen_err = st.session_state.get("_gen_error")
    if gen_err:
        alerts.append({
            "severity": "critical",
            "category": "Processing Error",
            "title": "Pipeline execution error",
            "detail": str(gen_err),
        })
    if not data_ready and data_missing_msg:
        alerts.append({
            "severity": "warning",
            "category": "Data Source",
            "title": "Active data source awaiting input",
            "detail": str(data_missing_msg),
        })

    # 2. Module B processing / rejected packet warnings
    for w in pipeline_warnings or []:
        alerts.append({
            "severity": "warning",
            "category": "Processing",
            "title": "Module B pipeline warning",
            "detail": str(w),
        })
    proc_stats = ((geo_state or {}).get("statistics") or {}).get("processing") or {}
    rej = int(proc_stats.get("rejected_invalid_packet", 0) or 0)
    if rej > 0:
        alerts.append({
            "severity": "warning",
            "category": "Processing",
            "title": f"{rej} invalid detection packet(s) rejected",
            "detail": "Module B schema gate discarded malformed packets before georeferencing.",
        })

    # 3. Mission planner restricted-zone warning
    plan_res = st.session_state.get("plan_result")
    if isinstance(plan_res, Mapping) and plan_res.get("ok"):
        rz_check = plan_res.get("restricted_check") or {}
        if rz_check.get("ok") is False:
            wp_bad = rz_check.get("waypoint_violations") or []
            seg_bad = rz_check.get("segment_violations") or []
            alerts.append({
                "severity": "critical",
                "category": "Mission Safety",
                "title": "Planned route intersects restricted zone",
                "detail": (
                    f"{len(wp_bad)} waypoint(s) and {len(seg_bad)} segment(s) violate active no-fly zones. "
                    "Edit the route on Plan Mission before launching."
                ),
            })

    # 4. Detected anomalies up to current frame
    if data_ready and cat_df is not None and not cat_df.empty:
        vis = (
            cat_df[pd.to_numeric(cat_df["First_Frame"], errors="coerce") <= view_frame]
            if (real and "First_Frame" in cat_df.columns)
            else cat_df
        )
        damaged_ids: List[str] = []
        soiled_ids: List[str] = []
        for r in vis.to_dict("records"):
            cond = condition_label(r)
            cid = str(r.get("Catalog_ID"))
            if cond == "Damaged":
                damaged_ids.append(f"#{cid}")
            elif cond == "Dirty or soiled":
                soiled_ids.append(f"#{cid}")
            elif is_defect_class(r.get("Class_Name"), r.get("Panel_Condition")):
                soiled_ids.append(f"#{cid}")
        if damaged_ids:
            sample = ", ".join(damaged_ids[:6]) + ("…" if len(damaged_ids) > 6 else "")
            alerts.append({
                "severity": "critical",
                "category": "Anomaly Detected",
                "title": f"{len(damaged_ids)} damaged panel candidate(s) detected",
                "detail": (
                    f"Targets {sample} flagged as damaged by Module A visual RGB classification "
                    "(verify physically or with IR inspection before maintenance dispatch)."
                ),
            })
        if soiled_ids:
            sample = ", ".join(soiled_ids[:6]) + ("…" if len(soiled_ids) > 6 else "")
            alerts.append({
                "severity": "warning",
                "category": "Anomaly Detected",
                "title": f"{len(soiled_ids)} soiled / anomaly candidate(s) detected",
                "detail": f"Targets {sample} flagged for surface soiling or anomaly review in Inspection Findings.",
            })

    # 5. Operating mode / Simulation clarity alert
    if mode == MODE_LEGACY:
        alerts.append({
            "severity": "warning",
            "category": "Operating Mode",
            "title": "Simulation mode active (legacy CSV replay)",
            "detail": "Displayed telemetry and targets come from archived simulated CSV datasets, not live flight data.",
        })

    # 6. Drone connection, staleness & battery honesty alerts
    ls = live_snapshot if isinstance(live_snapshot, Mapping) else {}
    link_state = str(ls.get("link_state") or "OFFLINE")
    if ls.get("active"):
        hb_age = ls.get("heartbeat_age_s")
        if link_state == "LINK_LOST":
            alerts.append({
                "severity": "critical",
                "category": "Drone Link",
                "title": "Live drone communication lost",
                "detail": (
                    f"No MAVLink/HTTP heartbeat received for {hb_age}s on {ls.get('endpoint', '')}. "
                    "Vehicle marker is frozen at last valid GPS position and live flight commands are locked."
                ),
            })
        elif link_state == "STALE":
            alerts.append({
                "severity": "warning",
                "category": "Drone Link",
                "title": "Live drone telemetry stale",
                "detail": (
                    f"Last heartbeat was {hb_age}s ago (> 3 s). "
                    "Live flight commands are locked until fresh heartbeats resume."
                ),
            })
        elif link_state == "AWAITING_HEARTBEAT":
            alerts.append({
                "severity": "info",
                "category": "Drone Link",
                "title": "Listening for live drone heartbeat",
                "detail": f"Transport open on {ls.get('endpoint', '')}; waiting for autopilot HEARTBEAT packets.",
            })
        elif not ls.get("has_gps_fix"):
            lt = ls.get("telemetry") or {}
            alerts.append({
                "severity": "warning",
                "category": "GNSS",
                "title": "Waiting for 3D GPS fix",
                "detail": (
                    f"Connected ({lt.get('autopilot_type', 'MAVLink')}, sats={lt.get('satellites_visible', 0)}). "
                    "Drone marker is suppressed until a valid 3D GPS lock is reported."
                ),
            })
    elif mode == MODE_LIVE_TELEMETRY:
        alerts.append({
            "severity": "info",
            "category": "Drone Link",
            "title": "Live telemetry standby — connect a vehicle link",
            "detail": "Connect via the inline Quick-Connect panel on Mission Control or Settings → Drone Configuration.",
        })
    else:
        drone_status = ((health or {}).get("components") or {}).get("Drone / GNSS Link", {}).get("status", "Offline")
        if "offline" in str(drone_status).lower() or "disconnect" in str(drone_status).lower():
            alerts.append({
                "severity": "info",
                "category": "Drone Link",
                "title": "Drone autopilot disconnected (ground-station mode)",
                "detail": "No live MAVLink link detected. Flight replay and mission planning remain fully operational; hardware flight controls are locked.",
            })
        alerts.append({
            "severity": "info",
            "category": "Battery Telemetry",
            "title": "Battery telemetry not available in recorded stream",
            "detail": "The active telemetry schema logs pose and gimbal angles without live battery voltage/SoC frames.",
        })

    # 7. Storage or DB component errors from health probe
    for cname, cinfo in ((health or {}).get("components") or {}).items():
        st_txt = str(cinfo.get("status", "")).lower()
        if "error" in st_txt:
            alerts.append({
                "severity": "critical",
                "category": "System Health",
                "title": f"{cname} reported Error",
                "detail": str(cinfo.get("detail", "Check System Health for diagnostics.")),
            })

    return alerts


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial compass bearing (0..360 deg, 0=North) from (lat1, lon1) to (lat2, lon2)."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    y = math.sin(dlon) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlon)
    if abs(x) < 1e-12 and abs(y) < 1e-12:
        return 0.0
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def build_altitude_profile(
    tel_df: Optional[pd.DataFrame],
    view_frame: int,
    max_points: int = 120,
) -> Dict[str, Any]:
    """Extract a real AGL altitude series and active frame cursor index from telemetry."""
    if tel_df is None or tel_df.empty or "Telemetry_Alt_AGL_m" not in tel_df.columns:
        return {"values": [], "cursor_idx": 0, "min": 0.0, "max": 0.0}

    frames = pd.to_numeric(tel_df["Frame_Index"], errors="coerce")
    alts = pd.to_numeric(tel_df["Telemetry_Alt_AGL_m"], errors="coerce")
    valid = frames.notna() & alts.notna()
    if not valid.any():
        return {"values": [], "cursor_idx": 0, "min": 0.0, "max": 0.0}

    f_list = [int(x) for x in frames[valid].tolist()]
    a_list = [round(float(x), 2) for x in alts[valid].tolist()]
    n = len(a_list)
    if n > max_points and max_points >= 2:
        idxs = [int(round(i * (n - 1) / (max_points - 1))) for i in range(max_points)]
        f_list = [f_list[i] for i in idxs]
        a_list = [a_list[i] for i in idxs]

    cursor_idx = min(range(len(f_list)), key=lambda i: abs(f_list[i] - int(view_frame)))
    return {
        "values": a_list,
        "cursor_idx": int(cursor_idx),
        "min": float(min(a_list)),
        "max": float(max(a_list)),
    }


def build_waypoint_milestones(
    tel_df: Optional[pd.DataFrame],
    planned_waypoints: Optional[Sequence[Mapping[str, Any]]],
    view_frame: int,
    max_nodes: int = 7,
) -> List[Dict[str, Any]]:
    """Build clickable LAUNCH -> WP1..WPn -> RTB milestones anchored to actual telemetry frames."""
    if tel_df is None or tel_df.empty:
        return []

    rows: List[Tuple[int, float, float]] = []
    for r in tel_df.itertuples():
        try:
            rows.append((int(float(r.Frame_Index)), float(r.Telemetry_Lat), float(r.Telemetry_Lon)))
        except Exception:
            continue
    if not rows:
        return []

    raw_nodes: List[Tuple[int, float, float]] = []
    valid_wps = [
        wp for wp in (planned_waypoints or [])
        if isinstance(wp, Mapping) and wp.get("lat") is not None and wp.get("lon") is not None
    ]

    if len(valid_wps) >= 2:
        k = min(max_nodes, len(valid_wps))
        pick_idxs = [int(round(i * (len(valid_wps) - 1) / max(1, k - 1))) for i in range(k)]
        for wi in pick_idxs:
            wp = valid_wps[wi]
            wlat, wlon = float(wp["lat"]), float(wp["lon"])
            nearest = min(rows, key=lambda item: _haversine_m(item[1], item[2], wlat, wlon))
            raw_nodes.append((nearest[0], wlat, wlon))
    else:
        k = min(max_nodes, len(rows))
        if k == 1:
            raw_nodes = [rows[0]]
        else:
            pick_idxs = [int(round(i * (len(rows) - 1) / (k - 1))) for i in range(k)]
            seen_pos = set()
            for pi in pick_idxs:
                if pi not in seen_pos:
                    seen_pos.add(pi)
                    raw_nodes.append(rows[pi])

    total = len(raw_nodes)
    # Determine active milestone: latest milestone with frame_index <= view_frame
    active_idx = 0
    for idx, (fidx, _la, _lo) in enumerate(raw_nodes):
        if fidx <= int(view_frame):
            active_idx = idx
    if total > 1 and int(view_frame) >= rows[-1][0]:
        active_idx = total - 1

    milestones: List[Dict[str, Any]] = []
    for idx, (fidx, lat, lon) in enumerate(raw_nodes):
        if idx == 0:
            label = "LAUNCH"
        elif idx == total - 1:
            label = "RTB"
        else:
            label = f"WP{idx}"
        state = "done" if idx < active_idx else ("active" if idx == active_idx else "upcoming")
        milestones.append(
            {
                "label": label,
                "frame_index": int(fidx),
                "lat": float(lat),
                "lon": float(lon),
                "state": state,
            }
        )
    return milestones


def build_safety_envelope_polygon_latlon(
    lat: float,
    lon: float,
    *,
    yaw_deg: float = 0.0,
    rx_fwd_m: float = 1.2,
    rx_back_m: float = 1.2,
    ry_m: float = 1.2,
    num_pts: int = 32,
) -> List[List[float]]:
    """
    Project the drone's anisotropic XY safety envelope (forward braking + lateral core)
    into exact WGS84 `[lat, lon]` points using `module_b_edge.LocalFrame` (sole geo source of truth).
    """
    import module_b_edge as mod_b

    lf = mod_b.LocalFrame(float(lat), float(lon))
    yr = math.radians(float(yaw_deg))
    # NED yaw: 0=North (+N), 90=East (+E); forward = (cos(y), sin(y)) in (N, E), right = (-sin(y), cos(y))
    fn, fe = math.cos(yr), math.sin(yr)
    rn, re = -math.sin(yr), math.cos(yr)
    pts: List[List[float]] = []
    n = max(12, int(num_pts))
    for i in range(n):
        th = 2.0 * math.pi * i / n
        cf, sf = math.cos(th), math.sin(th)
        fwd = cf * (float(rx_fwd_m) if cf >= 0.0 else float(rx_back_m))
        lat_m = sf * float(ry_m)
        north_m = fwd * fn + lat_m * rn
        east_m = fwd * fe + lat_m * re
        p_lat, p_lon = lf.to_ll(north_m, east_m)
        pts.append([round(float(p_lat), 7), round(float(p_lon), 7)])
    return pts


def build_circle_ring_latlon(lat: float, lon: float, radius_m: float, *, num_pts: int = 20) -> List[List[float]]:
    """Project an obstacle keepout circle into WGS84 `[lat, lon]` via `module_b_edge.LocalFrame`."""
    import module_b_edge as mod_b

    lf = mod_b.LocalFrame(float(lat), float(lon))
    r = max(0.15, float(radius_m))
    n = max(10, int(num_pts))
    pts: List[List[float]] = []
    for i in range(n):
        th = 2.0 * math.pi * i / n
        p_lat, p_lon = lf.to_ll(r * math.cos(th), r * math.sin(th))
        pts.append([round(float(p_lat), 7), round(float(p_lon), 7)])
    return pts


def build_hud_payload(
    *,
    mode: str,
    tel_df: pd.DataFrame,
    current_tel: pd.Series,
    row_pos: int,
    view_frame: int,
    min_frame: int,
    max_frame: int,
    t_now: float,
    t_end: float,
    progress_pct: float,
    playing: bool,
    drone_connected: bool,
    route_dist: Mapping[str, float],
    targets: Sequence[Mapping[str, Any]],
    defect_cnt: int,
    selected_target_id: Any,
    aoi_poly_latlon: Sequence[Sequence[float]],
    restricted_zones_latlon: Sequence[Sequence[Sequence[float]]],
    planned_waypoints: Sequence[Mapping[str, Any]],
    aircraft_id: str = "SCOUT-01",
    hud_theme: str = "dark",
    view3d: bool = True,
    exaggeration: float = 1.3,
    default_layer: str = "satellite",
    default_zoom: int = 19,
    follow_drone: bool = False,
    source_badge: Optional[str] = None,
    live_snapshot: Optional[Mapping[str, Any]] = None,
    live_only: bool = False,
    fallback_center: Optional[Tuple[float, float]] = None,
    safety_envelope_latlon: Optional[Sequence[Sequence[float]]] = None,
    obstacles_3d: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Assemble the complete, honest JSON payload for the 3D Tactical UAV HUD component."""
    snap = live_snapshot if isinstance(live_snapshot, Mapping) else {}
    link_state = str(snap.get("link_state") or ("LIVE" if snap.get("connected") else "OFFLINE"))
    has_live_gps = bool(snap.get("has_gps_fix", False))
    is_live_hw = bool(live_only or (drone_connected and snap.get("connected")))
    live_tel = (snap.get("telemetry") or {}) if snap.get("active") else {}
    is_sim = (mode == MODE_LEGACY) and not is_live_hw

    if live_only:
        if link_state == "LIVE" and has_live_gps:
            mode_badge = {"label": "LIVE DRONE", "tone": "green"}
        elif link_state == "LIVE":
            mode_badge = {"label": "NO GPS FIX", "tone": "orange"}
        elif link_state == "STALE":
            mode_badge = {"label": "LINK STALE", "tone": "orange"}
        elif link_state == "LINK_LOST":
            mode_badge = {"label": "LINK LOST", "tone": "red"}
        elif link_state == "AWAITING_HEARTBEAT":
            mode_badge = {"label": "LISTENING", "tone": "blue"}
        else:
            mode_badge = {"label": "OFFLINE", "tone": "orange"}
    elif is_live_hw:
        mode_badge = {"label": "LIVE DRONE", "tone": "green"}
    elif is_sim:
        mode_badge = {"label": "SIMULATION", "tone": "orange"}
    elif source_badge == "SYNTHETIC BENCHMARK":
        mode_badge = {"label": "SYNTHETIC BENCHMARK", "tone": "orange"}
    elif mode == MODE_LIVE:
        mode_badge = {"label": "LIVE INFERENCE", "tone": "blue"}
    elif mode == MODE_REAL:
        mode_badge = {"label": "REAL PIPELINE", "tone": "green"}
    else:
        mode_badge = {"label": "RECORDED REPLAY", "tone": "blue"}

    fb_lat, fb_lon = fallback_center if fallback_center else (2.2000, 102.2500)
    drone_valid = True
    drone_stale = False
    if live_only:
        if has_live_gps and link_state in ("LIVE", "STALE"):
            lat = float(live_tel["latitude"])
            lon = float(live_tel["longitude"])
            alt = float(snap.get("effective_agl_m", live_tel.get("altitude_m") or 0.0))
            yaw = float(live_tel.get("yaw", 0.0))
            pitch = float(live_tel.get("gimbal_pitch", -90.0))
            drone_valid = True
            drone_stale = link_state != "LIVE"
        else:
            lat, lon = float(fb_lat), float(fb_lon)
            alt = float(snap.get("effective_agl_m", live_tel.get("altitude_m") or 0.0))
            yaw = float(live_tel.get("yaw", 0.0))
            pitch = float(live_tel.get("gimbal_pitch", -90.0))
            drone_valid = False
            drone_stale = True
    else:
        lat = float(current_tel.get("Telemetry_Lat", fb_lat))
        lon = float(current_tel.get("Telemetry_Lon", fb_lon))
        alt = float(current_tel.get("Telemetry_Alt_AGL_m", 0.0))
        yaw = float(current_tel.get("Drone_Yaw_deg", 0.0))
        pitch = float(current_tel.get("Gimbal_Pitch_deg", -45.0))

    completed_sub = tel_df[tel_df["Frame_Index"] <= view_frame] if not tel_df.empty else tel_df
    remaining_sub = tel_df[tel_df["Frame_Index"] >= view_frame] if not tel_df.empty else tel_df
    if live_only:
        completed_path = decimate_coord_path(list(snap.get("track_lonlat") or []), max_pts=600)
        remaining_path = []
    elif is_live_hw and snap.get("track_lonlat"):
        completed_path = decimate_coord_path(list(snap["track_lonlat"]), max_pts=600)
        remaining_path = []
    else:
        completed_path = decimate_coord_path(
            [[float(r.Telemetry_Lon), float(r.Telemetry_Lat)] for r in completed_sub.itertuples()],
            max_pts=600,
        )
        remaining_path = decimate_coord_path(
            [[float(r.Telemetry_Lon), float(r.Telemetry_Lat)] for r in remaining_sub.itertuples()],
            max_pts=600,
        )
    planned_route = [
        [float(wp["lon"]), float(wp["lat"])]
        for wp in (planned_waypoints or [])
        if isinstance(wp, Mapping) and wp.get("lat") is not None and wp.get("lon") is not None
    ]
    aoi_lonlat = [[float(p[1]), float(p[0])] for p in (aoi_poly_latlon or []) if len(p) >= 2]
    rz_lonlat = [
        [[float(p[1]), float(p[0])] for p in zone if len(p) >= 2]
        for zone in (restricted_zones_latlon or [])
        if len(zone) >= 3
    ]

    hud_targets: List[Dict[str, Any]] = []
    for t in targets or []:
        poly_ll = t.get("polygon")
        poly_lonlat = (
            [[float(p[1]), float(p[0])] for p in poly_ll if len(p) >= 2]
            if isinstance(poly_ll, (list, tuple))
            else None
        )
        hud_targets.append(
            {
                "catalog_id": t.get("catalog_id"),
                "lat": float(t["lat"]),
                "lon": float(t["lon"]),
                "condition": t.get("condition", "Normal"),
                "class_name": t.get("class_name", ""),
                "confidence": t.get("confidence"),
                "polygon_lonlat": poly_lonlat,
            }
        )

    if live_only:
        milestones = []
        valid_wps = [
            wp for wp in (planned_waypoints or [])
            if isinstance(wp, Mapping) and wp.get("lat") is not None and wp.get("lon") is not None
        ]
        if valid_wps:
            k = min(7, len(valid_wps))
            pick_idxs = [int(round(i * (len(valid_wps) - 1) / max(1, k - 1))) for i in range(k)]
            for idx, wi in enumerate(pick_idxs):
                wp = valid_wps[wi]
                lbl = "LAUNCH" if idx == 0 else ("RTB" if idx == k - 1 else f"WP{idx}")
                milestones.append({
                    "label": lbl,
                    "frame_index": idx,
                    "lat": float(wp["lat"]),
                    "lon": float(wp["lon"]),
                    "state": "upcoming",
                })
        raw_alts = [float(a) for a in (snap.get("track_alt_m") or [])]
        if len(raw_alts) > 120:
            idxs = [int(round(i * (len(raw_alts) - 1) / 119)) for i in range(120)]
            raw_alts = [raw_alts[i] for i in idxs]
        alt_profile = {
            "values": raw_alts,
            "cursor_idx": max(0, len(raw_alts) - 1),
            "min": float(min(raw_alts)) if raw_alts else 0.0,
            "max": float(max(raw_alts)) if raw_alts else 0.0,
        }
    else:
        milestones = build_waypoint_milestones(tel_df, planned_waypoints, view_frame)
        alt_profile = build_altitude_profile(tel_df, view_frame)

    next_wp = "RTB"
    bearing = yaw
    for m in milestones:
        if m["state"] == "upcoming":
            next_wp = m["label"]
            dist_next = _haversine_m(lat, lon, m["lat"], m["lon"])
            if dist_next > 0.5:
                bearing = _bearing_deg(lat, lon, m["lat"], m["lon"])
            break
    else:
        if milestones:
            next_wp = milestones[-1]["label"]

    is_done = view_frame >= max_frame and max_frame > min_frame
    if live_only:
        hb_age = snap.get("heartbeat_age_s")
        fmode = str(live_tel.get("flight_mode") or link_state)
        state_txt = fmode if link_state == "LIVE" else link_state
        phase_txt = str(live_tel.get("camera_mode") or "LIVE")
        callout_status = f"LIVE · {fmode}" if link_state == "LIVE" else link_state.replace("_", " ")
        last_tel_txt = (
            f"{str(live_tel.get('autopilot_type') or 'MAVLINK')} · {hb_age:.1f}s ago"
            if hb_age is not None
            else ("Listening…" if snap.get("active") else "Disconnected")
        )
    else:
        state_txt = "EN ROUTE" if playing else ("COMPLETED" if is_done else "PAUSED")
        phase_txt = "RETURN" if progress_pct >= 92.0 else ("LAUNCH" if view_frame <= min_frame else "SURVEY")
        callout_status = (
            ("ON PATROL (SIM)" if is_sim else "ON SURVEY")
            if playing
            else ("COMPLETED" if is_done else ("PAUSED (SIM)" if is_sim else "PAUSED"))
        )
        last_tel_txt = f"t={t_now:.1f}s · F{view_frame}/{max_frame}"

    # Strict honest telemetry policy: real live hardware first, else SIM (if legacy), else honest N/A
    if is_live_hw:
        batt_pct = live_tel.get("battery_pct")
        batt_v = live_tel.get("battery_voltage_v")
        batt_txt = (
            f"{float(batt_pct):.0f}% ({float(batt_v):.1f}V)"
            if (batt_pct is not None and batt_v is not None)
            else (f"{float(batt_pct):.0f}%" if batt_pct is not None else "N/A")
        )
        cmd_armed = bool(snap.get("live_commands_armed", False)) and (link_state == "LIVE")
        fmode = str(live_tel.get("flight_mode") or (link_state if live_only else "CONNECTED"))
        rf_agl = live_tel.get("rangefinder_agl_m")
        cam_mode = str(live_tel.get("camera_mode") or "NADIR")
        extra_hor = f" · RF {float(rf_agl):.1f}m" if rf_agl is not None else ""
        avionics = {
            "battery": batt_txt,
            "rc_override": "ARMED" if cmd_armed else "LOCKED (READ-ONLY)",
            "rc_active": cmd_armed,
            "control_mode": fmode,
            "ctrl_active": link_state == "LIVE",
            "roll_deg": round(float(live_tel.get("roll", 0.0)), 1),
            "horizon_caption": f"GIMBAL {pitch:.0f}° · {cam_mode}{extra_hor}",
            "switches": {
                "NAV": has_live_gps and (link_state == "LIVE"),
                "ALT": alt > 0.5 and (link_state == "LIVE"),
                "SPD": float(live_tel.get("ground_speed_mps") or 0.0) > 0.2,
                "HDG": link_state == "LIVE",
                "RTL": "RTL" in fmode.upper() or "RETURN" in fmode.upper(),
            },
            "switch_tooltip": f"Live telemetry ({snap.get('protocol', 'mavlink')} · {link_state})",
        }
        proto_lbl = str(snap.get("protocol", "MAVLINK")).upper()
        if link_state == "LIVE":
            rf_link, rf_state = f"LIVE {proto_lbl}", "ok"
        elif link_state == "STALE":
            rf_link, rf_state = f"STALE ({snap.get('heartbeat_age_s', '?')}s)", "warn"
        elif link_state == "LINK_LOST":
            rf_link, rf_state = "LINK LOST", "err"
        elif link_state == "AWAITING_HEARTBEAT":
            rf_link, rf_state = "LISTENING", "off"
        else:
            rf_link, rf_state = "OFFLINE", "off"
    elif is_sim:
        sim_batt = max(35, int(round(96.0 - 0.38 * progress_pct)))
        roll_deg = 0.0
        if len(tel_df) >= 2 and row_pos > 0:
            prev_yaw = float(tel_df.iloc[row_pos - 1].get("Drone_Yaw_deg", yaw))
            dyaw = ((yaw - prev_yaw + 180.0) % 360.0) - 180.0
            roll_deg = max(-18.0, min(18.0, dyaw * 0.45))
        avionics: Dict[str, Any] = {
            "battery": f"{sim_batt}% (SIM)",
            "rc_override": "INACTIVE (SIM)",
            "rc_active": False,
            "control_mode": "AUTO (SIM)",
            "ctrl_active": True,
            "roll_deg": round(roll_deg, 1),
            "horizon_caption": f"PITCH {pitch:.0f}° · ROLL {roll_deg:+.0f}° (SIM)",
            "switches": {
                "NAV": True,
                "ALT": True,
                "SPD": not is_done,
                "HDG": not is_done,
                "RTL": progress_pct >= 92.0,
            },
            "switch_tooltip": "Simulated flight mode indicator (SIM)",
        }
        rf_link = "STRONG (SIM)"
        rf_state = "ok"
    else:
        avionics = {
            "battery": "N/A",
            "rc_override": "LOCKED",
            "rc_active": False,
            "control_mode": "REPLAY",
            "ctrl_active": False,
            "roll_deg": 0.0,
            "horizon_caption": f"PITCH {pitch:.0f}° · ROLL N/A",
            "switches": {
                "NAV": False,
                "ALT": False,
                "SPD": False,
                "HDG": False,
                "RTL": False,
            },
            "switch_tooltip": "Module C autopilot disconnected — read-only telemetry",
        }
        rf_link = "CONNECTED" if drone_connected else "OFFLINE"
        rf_state = "ok" if drone_connected else "off"

    if live_only:
        flown_m = float(snap.get("distance_flown_m", 0.0))
        elapsed_s = float(snap.get("session_elapsed_s", 0.0))
        spd_mps = float(live_tel.get("ground_speed_mps") or 0.0)
        rem_m = 0.0
        comp_m = flown_m
        tot_m = flown_m
        mission_block = {
            "progress_pct": 100.0 if (link_state == "LIVE" and has_live_gps) else 0.0,
            "state": state_txt,
            "phase": phase_txt,
            "next_wp": next_wp if milestones else "LIVE",
            "remaining_m": rem_m,
            "remaining_text": f"{spd_mps:.1f} m/s",
            "distance_text": f"{flown_m:,.1f} m flown",
            "bearing_deg": round(float(bearing), 1),
            "elapsed_text": fmt_duration(elapsed_s),
        }
    else:
        rem_m = float(route_dist.get("remaining_m", 0.0))
        comp_m = float(route_dist.get("completed_m", 0.0))
        tot_m = float(route_dist.get("total_m", 0.0))
        mission_block = {
            "progress_pct": round(float(progress_pct), 1),
            "state": state_txt,
            "phase": phase_txt,
            "next_wp": next_wp,
            "remaining_m": rem_m,
            "remaining_text": f"{rem_m:,.1f} m",
            "distance_text": f"{comp_m:,.0f} / {tot_m:,.0f} m",
            "bearing_deg": round(float(bearing), 1),
            "elapsed_text": f"{fmt_duration(t_now)} / {fmt_duration(t_end)}",
        }

    return {
        "theme": "light" if str(hud_theme).lower() == "light" else "dark",
        "view3d": bool(view3d),
        "exaggeration": float(exaggeration),
        "default_layer": "osm" if str(default_layer).lower() == "osm" else "satellite",
        "zoom": float(min(20, max(15, int(default_zoom)))),
        "follow_drone": bool(follow_drone),
        "sim": bool(is_sim),
        "mode_badge": mode_badge,
        "playing": bool(playing),
        "frame": int(view_frame),
        "min_frame": int(min_frame),
        "max_frame": int(max_frame),
        "drone": {
            "lat": lat,
            "lon": lon,
            "alt": alt,
            "yaw": yaw,
            "pitch": pitch,
            "valid": bool(drone_valid),
            "stale": bool(drone_stale),
        },
        "completed_path": completed_path,
        "remaining_path": remaining_path,
        "planned_route": planned_route,
        "aoi": aoi_lonlat,
        "restricted_zones": rz_lonlat,
        "safety_envelope_lonlat": [
            [float(p[1]), float(p[0])] for p in (safety_envelope_latlon or []) if len(p) >= 2
        ],
        "obstacles_3d": [
            {
                "id": o.get("id", "obs"),
                "kind": o.get("kind", "point"),
                "lat": float(o["lat"]),
                "lon": float(o["lon"]),
                "radius_m": float(o.get("radius_m", 0.08)),
                "ring_lonlat": [
                    [float(p[1]), float(p[0])] for p in (o.get("ring_latlon") or []) if len(p) >= 2
                ],
            }
            for o in (obstacles_3d or [])
            if o.get("lat") is not None and o.get("lon") is not None
        ],
        "targets": hud_targets,
        "selected_target_id": selected_target_id,
        "milestones": milestones,
        "altitude_profile": alt_profile,
        "callout": {
            "aircraft_id": str(aircraft_id or "SCOUT-01").replace("_", "-"),
            "status": callout_status,
            "last_telemetry": last_tel_txt,
            "rf_link": rf_link,
            "rf_state": rf_state,
            "targets_summary": (
                f"{len(hud_targets)} synced panels · {int(defect_cnt)} anomalies"
                if live_only
                else f"{len(hud_targets)} panels · {int(defect_cnt)} anomalies"
            ),
        },
        "mission": mission_block,
        "avionics": avionics,
    }
