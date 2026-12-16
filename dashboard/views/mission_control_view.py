"""
mission_control_view.py - User input & automation controls for Module A -> module_b
===================================================================================
Exposes all mission planning, camera calibration, solar-array geometry, AI confidence thresholds,
custom telemetry CSV / EXIF GPS ingestion, live YOLO26n -> ModuleBEdge execution, and single-detection
georeferencing probes in the Mission Control dashboard.

Contains zero geospatial maths: every validation, GSD/footprint/spacing calculation, survey-plan check,
AOI gate, and ground projection calls ``run_current_pipeline`` -> ``module_b/module_b_edge.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st

import module_a_pipeline as mod_a
import pipeline_adapter as PA
import run_current_pipeline as rcp

AOI_AUTO = "Auto-fit to telemetry"
AOI_CENTRE = "Target centre + dimensions"
AOI_POLYGON = "Custom polygon ([lat, lon])"

ALT_FIXED = "Fixed altitude (m AGL)"
ALT_GSD = "Target GSD (cm/px)"

POSE_EXIF = "Auto-extract EXIF / DJI XMP (fallback to CSV)"
POSE_CSV = "Pair with telemetry CSV"


def _default_polygon_df(lat0: float, lon0: float, dlat: float = 0.00045, dlon: float = 0.00045) -> pd.DataFrame:
    return pd.DataFrame([
        {"latitude": round(lat0 - dlat, 7), "longitude": round(lon0 - dlon, 7)},
        {"latitude": round(lat0 - dlat, 7), "longitude": round(lon0 + dlon, 7)},
        {"latitude": round(lat0 + dlat, 7), "longitude": round(lon0 + dlon, 7)},
        {"latitude": round(lat0 + dlat, 7), "longitude": round(lon0 - dlon, 7)},
    ])


def init_control_state(default_telemetry_path: Path, mission_seed: Optional[Mapping[str, Any]] = None) -> None:
    """Seed operator input defaults once per session from the active mission or recorded telemetry."""
    if st.session_state.get("_mc_initialized"):
        return
    lat0, lon0, alt0 = 2.2000, 102.2500, 25.0
    if default_telemetry_path.is_file():
        try:
            rows = mod_a.load_telemetry(default_telemetry_path)
            lat0 = round(sum(r["Telemetry_Lat"] for r in rows) / len(rows), 6)
            lon0 = round(sum(r["Telemetry_Lon"] for r in rows) / len(rows), 6)
            alt0 = round(sum(r["Telemetry_Alt_AGL_m"] for r in rows) / len(rows), 2)
        except Exception:
            pass

    m = dict(mission_seed or {})
    aoi = m.get("aoi") or {}
    surv = m.get("survey") or {}
    cam = m.get("camera") or {}
    arr = m.get("solar_array") or {}
    proc = m.get("processing") or {}

    t_lat = float(aoi.get("target_lat") if aoi.get("target_lat") is not None else lat0)
    t_lon = float(aoi.get("target_lon") if aoi.get("target_lon") is not None else lon0)
    init_alt = float(surv.get("altitude_m") or alt0)
    init_fl = float(cam.get("focal_length_mm") or 10.0)
    init_sw = float(cam.get("sensor_width_mm") or 13.2)
    init_iw = int(cam.get("image_w") or 640)
    init_ih = int(cam.get("image_h") or 640)
    mod_b = mod_a.load_mod_b_module()
    init_cam = mod_b.CameraIntrinsics(init_fl, init_sw, round(init_sw * init_ih / max(init_iw, 1), 4), init_iw, init_ih)
    default_gsd_cm = round(max(init_cam.gsd_nadir_xy(init_alt)) * 100.0, 2)
    defaults: Dict[str, Any] = {
        "mc_mission_id": str(m.get("mission_id") or "REAL_001"),
        "mc_aoi_mode": AOI_AUTO,
        "mc_aoi_margin_m": 40.0,
        "mc_target_lat": t_lat,
        "mc_target_lon": t_lon,
        "mc_area_width_m": float(aoi.get("area_width_m") or 100.0),
        "mc_area_length_m": float(aoi.get("area_length_m") or 120.0),
        "mc_grid_heading_deg": float(aoi.get("grid_heading_deg") or 0.0),
        "mc_poly_seed": _default_polygon_df(t_lat, t_lon),
        "mc_poly_ver": 0,
        "mc_alt_mode": ALT_GSD if surv.get("target_gsd_cm_px") is not None else ALT_FIXED,
        "mc_altitude_m": init_alt,
        "mc_target_gsd_cm_px": float(surv.get("target_gsd_cm_px") or default_gsd_cm),
        "mc_alt_min_m": min(5.0, float(surv.get("altitude_min_m") or 5.0)),
        "mc_alt_max_m": float(surv.get("altitude_max_m") or 120.0),
        "mc_fwd_overlap": float(surv.get("forward_overlap") if surv.get("forward_overlap") is not None else 0.80),
        "mc_side_overlap": float(surv.get("side_overlap") if surv.get("side_overlap") is not None else 0.70),
        "mc_speed_mps": float(surv.get("drone_speed_mps") or 3.0),
        "mc_fps": float(surv.get("camera_fps") or 10.0),
        "mc_exposure_ms": float((surv.get("exposure_s") or 0.001) * 1000.0),
        "mc_max_blur_px": float(surv.get("max_motion_blur_px") or 0.5),
        "mc_min_panel_px": int(surv.get("min_panel_pixels") or 30),
        "mc_focal_mm": float(cam.get("focal_length_mm") or 10.0),
        "mc_sensor_w_mm": float(cam.get("sensor_width_mm") or 13.2),
        "mc_lock_square_px": True,
        "mc_sensor_h_mm": float(cam.get("sensor_height_mm") or 13.2),
        "mc_image_w": int(cam.get("image_w") or 640),
        "mc_image_h": int(cam.get("image_h") or 640),
        "mc_img_x_across": bool(cam.get("image_x_across_track", True)),
        "mc_gimbal_yaw_abs": False,
        "mc_panel_w_m": float(arr.get("panel_width_m") or 1.0),
        "mc_panel_l_m": float(arr.get("panel_length_m") or 1.7),
        "mc_pitch_x_m": float(arr.get("panel_pitch_x_m") or 1.15),
        "mc_pitch_y_m": float(arr.get("panel_pitch_y_m") or 1.85),
        "mc_use_tilt": arr.get("panel_tilt_deg") is not None,
        "mc_tilt_deg": float(arr.get("panel_tilt_deg") or 15.0),
        "mc_mount_h_m": float(arr.get("mount_height_m") or 0.0),
        "mc_model1_conf": float(mod_a.MODEL1_CONF),
        "mc_cond_conf": float(mod_a.CONDITION_CONF),
        "mc_tracker_mode": "auto",
        "mc_override_min_hits": False,
        "mc_min_hits": 2,
        "mc_min_det_conf": float(proc.get("min_detection_conf") if proc.get("min_detection_conf") is not None else 0.25),
        "mc_min_gimbal_pitch": float(proc.get("min_gimbal_pitch_deg") if proc.get("min_gimbal_pitch_deg") is not None else -25.0),
        "mc_min_scene_conf": float(proc.get("min_scene_conf") if proc.get("min_scene_conf") is not None else 0.50),
        "mc_pre_gate": False,
        "mc_pose_source": POSE_EXIF,
        "mc_save_live_to_disk": True,
        "mc_pad_mixed_aspect": False,
        "mc_probe_lat": t_lat,
        "mc_probe_lon": t_lon,
        "mc_probe_alt": float(surv.get("altitude_m") or alt0),
        "mc_probe_yaw": 0.0,
        "mc_probe_pitch": 0.0,
        "mc_probe_roll": 0.0,
        "mc_probe_gimbal_pitch": -90.0,
        "mc_probe_x1": 240.0,
        "mc_probe_y1": 220.0,
        "mc_probe_x2": 360.0,
        "mc_probe_y2": 410.0,
        "_mc_initialized": True,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def apply_mission_json_to_state(raw: Mapping[str, Any]) -> None:
    """Populate session-state widget values from an imported mission_target.json (call inside a callback)."""
    st.session_state["mc_mission_id"] = str(raw.get("mission_id") or st.session_state.get("mc_mission_id", "REAL_001"))
    aoi = raw.get("aoi") or {}
    if aoi.get("polygon"):
        st.session_state["mc_aoi_mode"] = AOI_POLYGON
        pts = [
            {"latitude": float(p["lat"] if isinstance(p, Mapping) else p[0]),
             "longitude": float(p["lon"] if isinstance(p, Mapping) else p[1])}
            for p in aoi["polygon"]
        ]
        st.session_state["mc_poly_seed"] = pd.DataFrame(pts)
        st.session_state["mc_poly_ver"] = int(st.session_state.get("mc_poly_ver", 0)) + 1
    elif aoi.get("target_lat") is not None and aoi.get("area_width_m") is not None:
        st.session_state["mc_aoi_mode"] = AOI_CENTRE
        st.session_state["mc_target_lat"] = float(aoi["target_lat"])
        st.session_state["mc_target_lon"] = float(aoi["target_lon"])
        st.session_state["mc_area_width_m"] = float(aoi["area_width_m"])
        st.session_state["mc_area_length_m"] = float(aoi["area_length_m"])
    if aoi.get("grid_heading_deg") is not None:
        st.session_state["mc_grid_heading_deg"] = float(aoi["grid_heading_deg"])

    surv = raw.get("survey") or {}
    if surv.get("target_gsd_cm_px") is not None:
        st.session_state["mc_alt_mode"] = ALT_GSD
        st.session_state["mc_target_gsd_cm_px"] = float(surv["target_gsd_cm_px"])
    elif surv.get("altitude_m") is not None:
        st.session_state["mc_alt_mode"] = ALT_FIXED
        st.session_state["mc_altitude_m"] = float(surv["altitude_m"])
    for src, dst in (("altitude_min_m", "mc_alt_min_m"), ("altitude_max_m", "mc_alt_max_m"),
                     ("forward_overlap", "mc_fwd_overlap"), ("side_overlap", "mc_side_overlap"),
                     ("drone_speed_mps", "mc_speed_mps"), ("camera_fps", "mc_fps"),
                     ("max_motion_blur_px", "mc_max_blur_px")):
        if surv.get(src) is not None:
            st.session_state[dst] = float(surv[src])
    if surv.get("exposure_s") is not None:
        st.session_state["mc_exposure_ms"] = float(surv["exposure_s"]) * 1000.0
    if surv.get("min_panel_pixels") is not None:
        st.session_state["mc_min_panel_px"] = int(surv["min_panel_pixels"])

    cam = raw.get("camera") or {}
    for src, dst in (("focal_length_mm", "mc_focal_mm"), ("sensor_width_mm", "mc_sensor_w_mm"),
                     ("sensor_height_mm", "mc_sensor_h_mm")):
        if cam.get(src) is not None:
            st.session_state[dst] = float(cam[src])
    if cam.get("sensor_height_mm") is not None and cam.get("image_w") and cam.get("image_h"):
        expected_h = float(cam.get("sensor_width_mm", 13.2)) * float(cam["image_h"]) / float(cam["image_w"])
        st.session_state["mc_lock_square_px"] = abs(float(cam["sensor_height_mm"]) - expected_h) < 0.02
    for src, dst in (("image_w", "mc_image_w"), ("image_h", "mc_image_h")):
        if cam.get(src) is not None:
            st.session_state[dst] = int(cam[src])
    if cam.get("image_x_across_track") is not None:
        st.session_state["mc_img_x_across"] = bool(cam["image_x_across_track"])

    arr = raw.get("solar_array") or {}
    for src, dst in (("panel_width_m", "mc_panel_w_m"), ("panel_length_m", "mc_panel_l_m"),
                     ("panel_pitch_x_m", "mc_pitch_x_m"), ("panel_pitch_y_m", "mc_pitch_y_m"),
                     ("mount_height_m", "mc_mount_h_m")):
        if arr.get(src) is not None:
            st.session_state[dst] = float(arr[src])
    st.session_state["mc_use_tilt"] = arr.get("panel_tilt_deg") is not None
    if arr.get("panel_tilt_deg") is not None:
        st.session_state["mc_tilt_deg"] = float(arr["panel_tilt_deg"])

    proc = raw.get("processing") or {}
    for src, dst in (("min_detection_conf", "mc_min_det_conf"), ("min_gimbal_pitch_deg", "mc_min_gimbal_pitch"),
                     ("min_scene_conf", "mc_min_scene_conf")):
        if proc.get(src) is not None:
            st.session_state[dst] = float(proc[src])


def collect_user_config(poly_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Assemble current session-state inputs into:
    - ``standalone_mission``: complete mission_target.json dict for validation/constraints/export.
    - ``mission_overrides``: dict merged into ``run_current_pipeline.run`` / ``run_live``.
    - ``runner_kwargs``: direct keyword arguments for ``run_current_pipeline``."""
    s = st.session_state
    mission_id = str(s.get("mc_mission_id", "REAL_001")).strip() or "REAL_001"
    aoi_mode = s.get("mc_aoi_mode", AOI_AUTO)
    heading = float(s.get("mc_grid_heading_deg", 0.0))

    poly_source = poly_df if poly_df is not None else s.get("mc_poly_seed")
    poly_vertices: Optional[List[List[float]]] = None
    if isinstance(poly_source, pd.DataFrame) and not poly_source.empty:
        clean_pts = []
        for row in poly_source.itertuples():
            try:
                la, lo = float(row.latitude), float(row.longitude)
                if np.isfinite(la) and np.isfinite(lo):
                    clean_pts.append([la, lo])
            except (AttributeError, TypeError, ValueError):
                continue
        if clean_pts:
            poly_vertices = clean_pts

    centre_aoi = {
        "target_lat": float(s.get("mc_target_lat", 2.2)),
        "target_lon": float(s.get("mc_target_lon", 102.25)),
        "area_width_m": float(s.get("mc_area_width_m", 100.0)),
        "area_length_m": float(s.get("mc_area_length_m", 120.0)),
        "grid_heading_deg": heading,
        "polygon": None,
    }
    if aoi_mode == AOI_POLYGON:
        active_aoi = {"target_lat": None, "target_lon": None, "area_width_m": None, "area_length_m": None,
                      "grid_heading_deg": heading, "polygon": poly_vertices or []}
        override_aoi: Dict[str, Any] = dict(active_aoi)
    elif aoi_mode == AOI_CENTRE:
        active_aoi = dict(centre_aoi)
        override_aoi = dict(centre_aoi)
    else:
        active_aoi = dict(centre_aoi)
        override_aoi = {"grid_heading_deg": heading}

    alt_mode = s.get("mc_alt_mode", ALT_FIXED)
    survey = {
        "altitude_m": float(s.get("mc_altitude_m", 25.0)) if alt_mode == ALT_FIXED else None,
        "target_gsd_cm_px": float(s.get("mc_target_gsd_cm_px", 1.0)) if alt_mode == ALT_GSD else None,
        "altitude_min_m": float(s.get("mc_alt_min_m", 5.0)),
        "altitude_max_m": float(s.get("mc_alt_max_m", 120.0)),
        "forward_overlap": float(s.get("mc_fwd_overlap", 0.80)),
        "side_overlap": float(s.get("mc_side_overlap", 0.70)),
        "drone_speed_mps": float(s.get("mc_speed_mps", 3.0)),
        "camera_fps": float(s.get("mc_fps", 10.0)),
        "exposure_s": round(float(s.get("mc_exposure_ms", 1.0)) / 1000.0, 6),
        "max_motion_blur_px": float(s.get("mc_max_blur_px", 0.5)),
        "min_panel_pixels": int(s.get("mc_min_panel_px", 30)),
    }

    iw = max(16, int(s.get("mc_image_w", 640)))
    ih = max(16, int(s.get("mc_image_h", 640)))
    sw = float(s.get("mc_sensor_w_mm", 13.2))
    lock_sq = bool(s.get("mc_lock_square_px", True))
    sh = round(sw * ih / iw, 4) if lock_sq else float(s.get("mc_sensor_h_mm", 8.8))
    camera = {
        "focal_length_mm": float(s.get("mc_focal_mm", 10.0)),
        "sensor_width_mm": sw,
        "sensor_height_mm": sh,
        "image_w": iw,
        "image_h": ih,
        "cx": None,
        "cy": None,
        "image_x_across_track": bool(s.get("mc_img_x_across", True)),
    }
    solar_array = {
        "panel_width_m": float(s.get("mc_panel_w_m", 1.0)),
        "panel_length_m": float(s.get("mc_panel_l_m", 1.7)),
        "panel_pitch_x_m": float(s.get("mc_pitch_x_m", 1.15)),
        "panel_pitch_y_m": float(s.get("mc_pitch_y_m", 1.85)),
        "panel_tilt_deg": float(s.get("mc_tilt_deg", 15.0)) if s.get("mc_use_tilt") else None,
        "mount_height_m": float(s.get("mc_mount_h_m", 0.0)),
    }
    processing = {
        "min_detection_conf": float(s.get("mc_min_det_conf", 0.25)),
        "min_gimbal_pitch_deg": float(s.get("mc_min_gimbal_pitch", -25.0)),
        "min_scene_conf": float(s.get("mc_min_scene_conf", 0.50)),
    }

    standalone = {
        "mission_id": mission_id,
        "aoi": active_aoi,
        "survey": survey,
        "camera": camera,
        "solar_array": solar_array,
        "processing": processing,
    }
    overrides = {
        "mission_id": mission_id,
        "aoi": override_aoi,
        "survey": survey,
        "camera": camera,
        "solar_array": solar_array,
        "processing": processing,
    }
    min_hits = int(s.get("mc_min_hits", 2)) if s.get("mc_override_min_hits") else None
    runner_kwargs = {
        "mission_id": mission_id,
        "mission_overrides": overrides,
        "lock_square_pixels": lock_sq,
        "aoi_margin_m": float(s.get("mc_aoi_margin_m", 40.0)),
        "model1_conf": float(s.get("mc_model1_conf", mod_a.MODEL1_CONF)),
        "condition_conf": float(s.get("mc_cond_conf", mod_a.CONDITION_CONF)),
        "mode": str(s.get("mc_tracker_mode", "auto")),
        "min_hits": min_hits,
        "pre_gate": bool(s.get("mc_pre_gate", False)),
        "gimbal_yaw_is_absolute": bool(s.get("mc_gimbal_yaw_abs", False)),
    }
    return {"standalone_mission": standalone, "mission_overrides": overrides, "runner_kwargs": runner_kwargs}


def build_pose_seed_df(files: Sequence[Any], telemetry_rows: Sequence[Mapping[str, float]], *,
                       prefer_exif: bool = True) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build one editable DronePose row per uploaded image, auto-filling EXIF GPS / DJI XMP tags when present
    and falling back to paired telemetry CSV rows for any missing fields."""
    paired_idx = mod_a.pair_indices(len(files), len(telemetry_rows))
    rows: List[Dict[str, Any]] = []
    exif_gps_count = 0
    xmp_att_count = 0
    focal_lengths: List[float] = []
    raw_timestamps: List[Optional[float]] = []
    metas: List[Dict[str, Any]] = []

    for f in files:
        try:
            meta = mod_a.extract_image_metadata(f.getvalue())
        except Exception:
            meta = {}
        metas.append(meta)
        if meta.get("focal_length_mm"):
            focal_lengths.append(float(meta["focal_length_mm"]))
        raw_timestamps.append(meta.get("timestamp"))

    valid_ts = [t for t in raw_timestamps if isinstance(t, (int, float))]
    t_base = min(valid_ts) if valid_ts else None

    prev_t = -1.0
    for idx, (f, ti, meta) in enumerate(zip(files, paired_idx, metas)):
        r = telemetry_rows[ti]
        has_gps = prefer_exif and ("latitude" in meta and "longitude" in meta)
        has_xmp = prefer_exif and ("gimbal_pitch" in meta or "yaw" in meta)
        if has_gps:
            exif_gps_count += 1
        if has_xmp:
            xmp_att_count += 1

        if prefer_exif and t_base is not None and isinstance(meta.get("timestamp"), (int, float)):
            t_s = round(float(meta["timestamp"]) - t_base, 3)
        else:
            t_s = float(r["Timestamp_s"])
        if t_s <= prev_t:
            t_s = round(prev_t + 0.5, 3)
        prev_t = t_s

        src = ("EXIF + DJI XMP" if (has_gps and has_xmp) else
               ("EXIF GPS + CSV attitude" if has_gps else "Telemetry CSV"))
        rows.append({
            "image": f.name,
            "source": src,
            "timestamp_s": t_s,
            "latitude": float(meta["latitude"]) if has_gps else float(r["Telemetry_Lat"]),
            "longitude": float(meta["longitude"]) if has_gps else float(r["Telemetry_Lon"]),
            "altitude_m": float(meta["altitude_m"]) if (prefer_exif and "altitude_m" in meta) else float(r["Telemetry_Alt_AGL_m"]),
            "yaw": float(meta["yaw"]) if (prefer_exif and "yaw" in meta) else float(r["Drone_Yaw_deg"]),
            "pitch": float(meta["pitch"]) if (prefer_exif and "pitch" in meta) else float(r["Drone_Pitch_deg"]),
            "roll": float(meta["roll"]) if (prefer_exif and "roll" in meta) else float(r["Drone_Roll_deg"]),
            "gimbal_yaw": float(meta["gimbal_yaw"]) if (prefer_exif and "gimbal_yaw" in meta) else float(r["Gimbal_Yaw_deg"]),
            "gimbal_pitch": float(meta["gimbal_pitch"]) if (prefer_exif and "gimbal_pitch" in meta) else float(r["Gimbal_Pitch_deg"]),
            "gimbal_roll": float(meta["gimbal_roll"]) if (prefer_exif and "gimbal_roll" in meta) else float(r["Gimbal_Roll_deg"]),
        })

    info = {
        "exif_gps_count": exif_gps_count,
        "xmp_attitude_count": xmp_att_count,
        "detected_focal_mm": focal_lengths[0] if focal_lengths else None,
        "first_size": (metas[0].get("width"), metas[0].get("height")) if metas else (None, None),
    }
    return pd.DataFrame(rows), info


def execute_live_inference(files: Sequence[Any], pose_df: pd.DataFrame, *,
                           engine_getter: Callable[[], mod_a.ModuleAInference],
                           runner_kwargs: Mapping[str, Any], pad_mixed_aspect: bool,
                           save_to_disk: bool) -> PA.PipelineData:
    """Decode uploaded images, run YOLO26n cascade -> ModuleBEdge with user settings, and build PipelineData."""
    import cv2
    raw_images: List[Tuple[str, Any]] = []
    for f in files:
        bgr = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"'{f.name}' is not a readable image")
        raw_images.append((f.name, bgr))

    prepared, _ = rcp.prepare_live_images(raw_images, pad_mixed_aspect=pad_mixed_aspect)
    shown = {i: cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) for i, (_, bgr) in enumerate(prepared)}

    epoch = mod_a.DEFAULT_EPOCH_S
    poses = [
        {"latitude": float(r.latitude), "longitude": float(r.longitude), "altitude_m": float(r.altitude_m),
         "yaw": float(r.yaw), "pitch": float(r.pitch), "roll": float(r.roll),
         "gimbal_yaw": float(r.gimbal_yaw), "gimbal_pitch": float(r.gimbal_pitch), "gimbal_roll": float(r.gimbal_roll),
         "timestamp": epoch + float(r.timestamp_s)}
        for r in pose_df.itertuples()
    ]
    if any(b["timestamp"] <= a["timestamp"] for a, b in zip(poses, poses[1:])):
        raise ValueError("timestamp_s must strictly increase from one row to the next")

    out_dir = PA.REAL_OUTPUT_DIR if save_to_disk else None
    kw = dict(runner_kwargs)
    kw["mission_id"] = str(kw.get("mission_id") or "LIVE_001")
    eng, packets, summary = rcp.run_live(
        raw_images, poses, engine=engine_getter(), pad_mixed_aspect=pad_mixed_aspect,
        save_to_dir=out_dir, **kw,
    )
    src = f"live inference ({len(raw_images)} image(s)" + (", saved to outputs/)" if save_to_disk else ")")
    return PA.build_pipeline_data(
        source=src, packets=packets, geojson=eng.geojson(), geo_state=eng.geo_state(),
        constraints=eng.generate_mission_constraints(), events=list(eng.recent_events),
        summary=summary, telemetry=PA.telemetry_from_poses(poses), images=shown, mission=eng.mission,
    )


def render_mission_control_section(*, default_telemetry_path: Path,
                                   engine_getter: Callable[[], mod_a.ModuleAInference],
                                   on_real_updated: Callable[[], None],
                                   focus_live_first: bool = False,
                                   include_live_panel: bool = True) -> None:
    """Full-width user input workspace for Mission Planning, AI & Edge Thresholds, Custom Telemetry,
    Live Image Inference, and Single-Detection Georeferencing."""
    st.subheader("Mission planner, AI cascade & edge geospatial controls")
    st.caption("Configure target AOI, drone camera & survey constraints, YOLO26n thresholds, custom telemetry CSV / EXIF poses, "
               "and execute Module A → module_b.")

    # Optional telemetry CSV & mission JSON uploaders shared across batch and live runs
    with st.container(border=True):
        st.markdown("**1. Mission preset & custom telemetry / batch inputs**")
        u1, u2, u3 = st.columns(3)
        with u1:
            mission_file = st.file_uploader("Import mission_target.json (optional)", type=["json"], key="mc_mission_upload")
            if mission_file is not None:
                def _load_preset() -> None:
                    try:
                        parsed = json.loads(mission_file.getvalue().decode("utf-8-sig"))
                        apply_mission_json_to_state(parsed)
                        st.session_state["mc_preset_msg"] = f"Loaded mission preset '{parsed.get('mission_id', mission_file.name)}'."
                        st.session_state.pop("mc_preset_err", None)
                    except Exception as exc:
                        st.session_state["mc_preset_err"] = f"Invalid mission JSON: {exc}"
                st.button("Load JSON into controls", icon=":material/upload_file:", on_click=_load_preset,
                          key="mc_apply_json_btn", width="stretch")
        with u2:
            custom_tel_file = st.file_uploader(
                "Custom flight telemetry CSV (optional)",
                type=["csv"],
                key="mc_custom_tel_csv",
                help="Supports Module C columns (Telemetry_Lat, ...) or autopilot logs (lat, lon, alt, yaw, gimbal_pitch, timestamp_s).",
            )
        with u3:
            custom_res_file = st.file_uploader(
                "Custom Module A batch results JSON (optional)",
                type=["json"],
                key="mc_custom_results_json",
                help="Optional replacement for module_a/module_a_all_results.json when running batch mode.",
            )
        if st.session_state.get("mc_preset_msg"):
            st.success(st.session_state["mc_preset_msg"])
        if st.session_state.get("mc_preset_err"):
            st.error(st.session_state["mc_preset_err"], title="Mission preset error")

    # Resolve active telemetry rows (uploaded CSV or default recorded CSV)
    tel_error = None
    try:
        active_tel_rows = (mod_a.load_telemetry(custom_tel_file.getvalue())
                           if custom_tel_file is not None else mod_a.load_telemetry(default_telemetry_path))
    except Exception as exc:
        tel_error = str(exc)
        active_tel_rows = mod_a.load_telemetry(default_telemetry_path)
    if tel_error:
        st.error(f"Custom telemetry CSV rejected ({tel_error}). Falling back to default recorded telemetry.",
                 title="Telemetry CSV format error")

    if include_live_panel and focus_live_first:
        _render_live_panel(active_tel_rows, engine_getter=engine_getter, on_real_updated=on_real_updated)

    # 2. Mission, AOI, Survey, Camera, Solar Array & AI Settings
    poly_edited: Optional[pd.DataFrame] = None
    with st.container(border=True):
        st.markdown("**2. Target AOI, survey flight parameters, camera calibration & AI gates**")
        c_id, c_aoi = st.columns([1, 2.2])
        with c_id:
            st.text_input("Mission ID", key="mc_mission_id", persist_state="session")
        with c_aoi:
            aoi_mode = st.segmented_control(
                "AOI definition mode",
                options=[AOI_AUTO, AOI_CENTRE, AOI_POLYGON],
                key="mc_aoi_mode",
                persist_state="session",
            )
        if aoi_mode == AOI_AUTO:
            a1, a2 = st.columns(2)
            a1.number_input("Auto-AOI padding around drone poses (m)", min_value=5.0, max_value=1000.0, step=5.0,
                            key="mc_aoi_margin_m", persist_state="session")
            a2.number_input("Solar grid heading (° clockwise from North)", min_value=0.0, max_value=359.9, step=1.0,
                            key="mc_grid_heading_deg", persist_state="session")
        elif aoi_mode == AOI_CENTRE:
            a1, a2, a3, a4, a5 = st.columns(5)
            a1.number_input("Target latitude (°)", min_value=-90.0, max_value=90.0, format="%.6f", step=0.0001,
                            key="mc_target_lat", persist_state="session")
            a2.number_input("Target longitude (°)", min_value=-180.0, max_value=180.0, format="%.6f", step=0.0001,
                            key="mc_target_lon", persist_state="session")
            a3.number_input("Area width across heading (m)", min_value=5.0, max_value=5000.0, step=5.0,
                            key="mc_area_width_m", persist_state="session")
            a4.number_input("Area length along heading (m)", min_value=5.0, max_value=5000.0, step=5.0,
                            key="mc_area_length_m", persist_state="session")
            a5.number_input("Grid heading (° CW from N)", min_value=0.0, max_value=359.9, step=1.0,
                            key="mc_grid_heading_deg", persist_state="session")
        else:
            st.number_input("Grid heading (° clockwise from North)", min_value=0.0, max_value=359.9, step=1.0,
                            key="mc_grid_heading_deg", persist_state="session")
            poly_edited = st.data_editor(
                st.session_state["mc_poly_seed"],
                key=f"mc_poly_editor_{st.session_state.get('mc_poly_ver', 0)}",
                num_rows="dynamic",
                hide_index=True,
                column_config={
                    "latitude": st.column_config.NumberColumn("Latitude (°)", min_value=-90.0, max_value=90.0, format="%.7f", required=True),
                    "longitude": st.column_config.NumberColumn("Longitude (°)", min_value=-180.0, max_value=180.0, format="%.7f", required=True),
                },
                alt="Editable list of AOI polygon boundary coordinates in WGS84 latitude and longitude",
            )

        st.divider()
        col_surv, col_cam, col_ai = st.columns(3)

        with col_surv:
            st.markdown("**Survey & flight envelope**")
            alt_mode = st.segmented_control("Altitude control", [ALT_FIXED, ALT_GSD], key="mc_alt_mode",
                                            persist_state="session")
            if alt_mode == ALT_GSD:
                st.number_input("Target GSD (cm/px)", min_value=0.1, max_value=25.0, step=0.1, format="%.2f",
                                key="mc_target_gsd_cm_px", persist_state="session")
            else:
                st.number_input("Survey altitude AGL (m)", min_value=1.5, max_value=400.0, step=1.0, format="%.1f",
                                key="mc_altitude_m", persist_state="session")
            s1, s2 = st.columns(2)
            s1.number_input("Min altitude (m)", min_value=1.0, max_value=390.0, step=1.0, key="mc_alt_min_m",
                            persist_state="session")
            s2.number_input("Max altitude (m)", min_value=2.0, max_value=500.0, step=5.0, key="mc_alt_max_m",
                            persist_state="session")
            o1, o2 = st.columns(2)
            o1.slider("Forward overlap", 0.10, 0.95, step=0.05, key="mc_fwd_overlap", persist_state="session")
            o2.slider("Side overlap", 0.10, 0.95, step=0.05, key="mc_side_overlap", persist_state="session")
            v1, v2 = st.columns(2)
            v1.number_input("Drone speed (m/s)", min_value=0.1, max_value=30.0, step=0.5, key="mc_speed_mps",
                            persist_state="session")
            v2.number_input("Camera capture rate (FPS)", min_value=0.2, max_value=60.0, step=0.5, key="mc_fps",
                            persist_state="session")
            e1, e2 = st.columns(2)
            e1.number_input("Shutter exposure (ms)", min_value=0.05, max_value=50.0, step=0.1, format="%.2f",
                            key="mc_exposure_ms", persist_state="session")
            e2.number_input("Min panel pixels", min_value=8, max_value=200, step=2, key="mc_min_panel_px",
                            persist_state="session")

        with col_cam:
            st.markdown("**Camera & solar array specs**")
            k1, k2 = st.columns(2)
            k1.number_input("Focal length (mm)", min_value=1.0, max_value=200.0, step=0.5, format="%.2f",
                            key="mc_focal_mm", persist_state="session")
            k2.number_input("Sensor width (mm)", min_value=1.0, max_value=60.0, step=0.2, format="%.2f",
                            key="mc_sensor_w_mm", persist_state="session")
            lock_sq = st.toggle("Lock square pixels to image aspect ratio", key="mc_lock_square_px",
                                persist_state="session")
            if not lock_sq:
                st.number_input("Sensor height (mm)", min_value=1.0, max_value=60.0, step=0.2, format="%.2f",
                                key="mc_sensor_h_mm", persist_state="session")
            im1, im2 = st.columns(2)
            im1.number_input("Planning / batch image W (px)", min_value=64, max_value=12000, step=64,
                             key="mc_image_w", persist_state="session")
            im2.number_input("Planning / batch image H (px)", min_value=64, max_value=12000, step=64,
                             key="mc_image_h", persist_state="session")
            st.toggle("Image X axis across flight track (landscape)", key="mc_img_x_across", persist_state="session")
            st.toggle("Gimbal yaw is world-frame compass bearing", key="mc_gimbal_yaw_abs", persist_state="session")

            p1, p2 = st.columns(2)
            p1.number_input("Panel width (m)", min_value=0.1, max_value=10.0, step=0.05, format="%.2f",
                            key="mc_panel_w_m", persist_state="session")
            p2.number_input("Panel length (m)", min_value=0.1, max_value=10.0, step=0.05, format="%.2f",
                            key="mc_panel_l_m", persist_state="session")
            px1, px2 = st.columns(2)
            px1.number_input("Row pitch X (m)", min_value=0.1, max_value=15.0, step=0.05, format="%.2f",
                             key="mc_pitch_x_m", persist_state="session")
            px2.number_input("Row pitch Y (m)", min_value=0.1, max_value=15.0, step=0.05, format="%.2f",
                             key="mc_pitch_y_m", persist_state="session")
            t1, t2 = st.columns(2)
            t1.number_input("Mount height AGL (m)", min_value=0.0, max_value=20.0, step=0.1, format="%.2f",
                            key="mc_mount_h_m", persist_state="session")
            use_tilt = t2.toggle("Specify panel tilt", key="mc_use_tilt", persist_state="session")
            if use_tilt:
                st.number_input("Panel tilt angle (°)", min_value=0.0, max_value=80.0, step=1.0,
                                key="mc_tilt_deg", persist_state="session")

        with col_ai:
            st.markdown("**Module A AI & Module B edge gates**")
            st.slider("Model 1 panel detection conf (`solar_panel_model_best.pt`)", 0.05, 0.95, step=0.05,
                      key="mc_model1_conf", persist_state="session")
            st.slider("Model 2 condition classification cutoff (`solar_defect_model_best.pt`)", 0.10, 0.95, step=0.05,
                      key="mc_cond_conf", persist_state="session")
            st.segmented_control("Module B tracker mode", ["auto", "batch", "flight"], key="mc_tracker_mode",
                                 persist_state="session",
                                 help="'batch' sets min_hits=1 for non-overlapping stills; 'flight' requires >=2 hits.")
            if st.toggle("Custom tracker min_hits override", key="mc_override_min_hits", persist_state="session"):
                st.number_input("Tracker min_hits", min_value=1, max_value=10, step=1, key="mc_min_hits",
                                persist_state="session")
            st.slider("Module B min detection conf gate", 0.05, 0.95, step=0.05, key="mc_min_det_conf",
                      persist_state="session")
            st.slider("Max gimbal pitch gate (°; -90 = nadir, 0 = horizon)", -90.0, 0.0, step=1.0,
                      key="mc_min_gimbal_pitch", persist_state="session")
            st.toggle(
                "Pre-gate frames via ModuleBEdge.should_capture_or_detect(pose)",
                key="mc_pre_gate",
                persist_state="session",
                help="Closed-loop edge gating: checks AOI footprint intersection and gimbal pitch in Module B before running YOLO.",
            )

    cfg = collect_user_config(poly_df=poly_edited)
    plan_eval = rcp.evaluate_mission_plan(cfg["standalone_mission"])

    # 3. Live module_b validation, constraints, and batch runner
    with st.container(border=True):
        st.markdown("**3. Live `module_b` mission validation, survey constraints & batch execution**")
        if not plan_eval["valid"]:
            for err in plan_eval["errors"]:
                st.error(f"`{err['code']}` — {err['message']}", title="Mission validation error (module_b)")
        else:
            sv = plan_eval["constraints"]["survey"]
            pv = plan_eval["constraints"]["panel_visibility"]
            est = sv["estimate"]
            if plan_eval["warnings"]:
                for w in plan_eval["warnings"]:
                    st.warning(f"`{w['code']}` — {w['message']}", title="Survey advisory (module_b)")
            else:
                st.success("Mission parameters pass all Module B camera, overlap, blur, and panel-pixel checks.",
                           title="Mission validated")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Resolved altitude / GSD", f"{sv['altitude_agl_m']:.1f} m · {sv['gsd_cm_px']:.2f} cm/px")
            m2.metric("Ground footprint", f"{sv['footprint_across_m']:.1f} × {sv['footprint_along_m']:.1f} m")
            m3.metric("Line / trigger spacing", f"{sv['line_spacing_m']:.2f} m · {sv['trigger_spacing_m']:.2f} m")
            m4.metric("Panel visibility", f"{pv['min_side_px']:.1f} px min side")

            m5, m6, m7, m8 = st.columns(4)
            m5.metric("Estimated flight lines", f"{est['flight_lines']}")
            m6.metric("Survey distance / time", f"{est['distance_m']:.0f} m · {est['duration_s']:.0f} s")
            m7.metric("Max speed (overlap)", f"{sv['max_speed_for_forward_overlap_mps']:.2f} m/s")
            m8.metric("Max speed (motion blur)", f"{sv['max_speed_for_motion_blur_mps']:.2f} m/s")

        with st.container(horizontal=True):
            run_batch_clicked = st.button(
                "Apply settings & run batch pipeline (Module A → Module B)",
                type="primary",
                icon=":material/play_arrow:",
                disabled=not plan_eval["valid"],
                key="mc_run_batch_btn",
            )
            st.download_button(
                "Download mission_target.json",
                icon=":material/download:",
                data=json.dumps(cfg["standalone_mission"], indent=2).encode("utf-8"),
                file_name="mission_target.json",
                mime="application/json",
                key="mc_dl_mission_json",
            )
            if plan_eval["constraints"]:
                st.download_button(
                    "Download module_b_mission_constraints.json",
                    icon=":material/tune:",
                    data=json.dumps(plan_eval["constraints"], indent=2).encode("utf-8"),
                    file_name="module_b_mission_constraints.json",
                    mime="application/json",
                    key="mc_dl_constraints_json",
                )

        if run_batch_clicked:
            try:
                res_input: Any = rcp.DEFAULT_RESULTS
                if custom_res_file is not None:
                    res_input = json.loads(custom_res_file.getvalue().decode("utf-8-sig"))
                img_sz = (int(st.session_state["mc_image_w"]), int(st.session_state["mc_image_h"]))
                with st.spinner("Running Module A results + user configuration through module_b..."):
                    summary = rcp.run(
                        results_json=res_input,
                        telemetry_csv=active_tel_rows,
                        out_dir=PA.REAL_OUTPUT_DIR,
                        image_size=img_sz,
                        **cfg["runner_kwargs"],
                    )
                on_real_updated()
                st.session_state["mc_batch_ok"] = (
                    f"Pipeline updated outputs/: {summary['geojson_features']} georeferenced objects "
                    f"({summary['rejected_invalid_packet']} invalid packets)."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Batch pipeline execution failed: {exc}", title="Pipeline error")

        if st.session_state.get("mc_batch_ok"):
            st.success(st.session_state["mc_batch_ok"], title="Batch pipeline output ready")

    if include_live_panel and not focus_live_first:
        _render_live_panel(active_tel_rows, engine_getter=engine_getter, on_real_updated=on_real_updated,
                           cfg_override=cfg, plan_valid=plan_eval["valid"])

    # 5. Interactive Single-Detection Georeferencing & Capture-Gate Tester
    with st.expander("Interactive pose & pixel-box georeferencing probe (ModuleBEdge.should_capture_or_detect + georeference_detection)"):
        st.caption("Test how module_b gates a candidate DronePose and projects a pixel bounding box onto WGS84 coordinates "
                   "under your active mission, camera, and solar-array settings.")
        g1, g2, g3, g4 = st.columns(4)
        g1.number_input("Drone latitude (°)", min_value=-90.0, max_value=90.0, format="%.6f", key="mc_probe_lat")
        g2.number_input("Drone longitude (°)", min_value=-180.0, max_value=180.0, format="%.6f", key="mc_probe_lon")
        g3.number_input("Drone altitude AGL (m)", min_value=1.0, max_value=500.0, step=1.0, key="mc_probe_alt")
        g4.number_input("Gimbal pitch (°)", min_value=-90.0, max_value=10.0, step=1.0, key="mc_probe_gimbal_pitch")

        g5, g6, g7 = st.columns(3)
        g5.number_input("Drone yaw (°)", min_value=-180.0, max_value=360.0, step=1.0, key="mc_probe_yaw")
        g6.number_input("Drone pitch (°)", min_value=-45.0, max_value=45.0, step=0.5, key="mc_probe_pitch")
        g7.number_input("Drone roll (°)", min_value=-45.0, max_value=45.0, step=0.5, key="mc_probe_roll")

        b1, b2, b3, b4 = st.columns(4)
        b1.number_input("BBox X1 (px)", min_value=0.0, max_value=12000.0, step=10.0, key="mc_probe_x1")
        b2.number_input("BBox Y1 (px)", min_value=0.0, max_value=12000.0, step=10.0, key="mc_probe_y1")
        b3.number_input("BBox X2 (px)", min_value=1.0, max_value=12000.0, step=10.0, key="mc_probe_x2")
        b4.number_input("BBox Y2 (px)", min_value=1.0, max_value=12000.0, step=10.0, key="mc_probe_y2")

        if st.button("Run Module B georeference probe", icon=":material/my_location:",
                     disabled=not plan_eval["valid"], key="mc_run_probe_btn"):
            pose = {
                "latitude": float(st.session_state["mc_probe_lat"]),
                "longitude": float(st.session_state["mc_probe_lon"]),
                "altitude_m": float(st.session_state["mc_probe_alt"]),
                "yaw": float(st.session_state["mc_probe_yaw"]),
                "pitch": float(st.session_state["mc_probe_pitch"]),
                "roll": float(st.session_state["mc_probe_roll"]),
                "gimbal_yaw": 0.0,
                "gimbal_pitch": float(st.session_state["mc_probe_gimbal_pitch"]),
                "gimbal_roll": 0.0,
                "timestamp": mod_a.DEFAULT_EPOCH_S,
            }
            bbox = [
                float(st.session_state["mc_probe_x1"]), float(st.session_state["mc_probe_y1"]),
                float(st.session_state["mc_probe_x2"]), float(st.session_state["mc_probe_y2"]),
            ]
            try:
                st.session_state["mc_probe_result"] = rcp.test_single_georeference(
                    cfg["standalone_mission"], pose, bbox,
                    gimbal_yaw_is_absolute=bool(st.session_state.get("mc_gimbal_yaw_abs", False)),
                )
            except Exception as exc:
                st.error(f"Georeference probe error: {exc}")

        probe_res = st.session_state.get("mc_probe_result")
        if probe_res:
            ok = probe_res["should_capture_or_detect"]
            if ok:
                st.success("should_capture_or_detect(pose) = True (camera footprint intersects AOI and passes gimbal gate).")
            else:
                st.warning(f"should_capture_or_detect(pose) = False (gate reason: `{probe_res['gate_reason']}`).")
            gr = probe_res["georeference"]
            if gr.get("valid"):
                ctr = gr["center"]
                p1, p2, p3, p4 = st.columns(4)
                p1.metric("Projected center", f"{ctr['latitude']:.6f}, {ctr['longitude']:.6f}")
                p2.metric("Projected size (W × L)", f"{gr['width_m']:.2f} × {gr['length_m']:.2f} m")
                p3.metric("Ground area", f"{gr['area_m2']:.2f} m²")
                p4.metric("1-sigma pos uncertainty", f"±{gr['position_sigma_m'] * 100:.1f} cm")
                st.json(gr)
            else:
                st.error(f"Projection rejected by Module B: `{gr.get('reason')}`")


def _render_live_panel(telemetry_rows: Sequence[Mapping[str, float]], *,
                       engine_getter: Callable[[], mod_a.ModuleAInference],
                       on_real_updated: Callable[[], None],
                       cfg_override: Optional[Dict[str, Any]] = None,
                       plan_valid: bool = True) -> None:
    """Full-width Live Image Inference uploader, EXIF/CSV pose table editor, and YOLO26n -> ModuleBEdge runner."""
    with st.container(border=True):
        st.markdown("**Live aerial image inference (`solar_panel_model_best.pt` → `solar_defect_model_best.pt` → `module_b`)**")
        st.caption("Upload one or more real solar-farm images. EXIF GPS and DJI XMP attitude/gimbal tags are extracted automatically "
                   "when embedded in the photos; any missing fields are prefilled from the active telemetry CSV and remain editable.")

        files = st.file_uploader(
            "Upload real aerial solar images",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
            accept_multiple_files=True,
            key="mc_live_files",
        )
        p_col1, p_col2, p_col3 = st.columns([1.6, 1, 1])
        with p_col1:
            pose_src = st.segmented_control(
                "Pose initialization source",
                options=[POSE_EXIF, POSE_CSV],
                key="mc_pose_source",
                persist_state="session",
            )
        with p_col2:
            save_disk = st.toggle("Save outputs to outputs/", key="mc_save_live_to_disk",
                                  persist_state="session")
        with p_col3:
            pad_mixed = st.toggle("Pad mixed-aspect test images", key="mc_pad_mixed_aspect",
                                  persist_state="session")

        if files:
            sig = (tuple((f.name, len(f.getvalue())) for f in files), pose_src == POSE_EXIF,
                   len(telemetry_rows), float(telemetry_rows[0]["Telemetry_Lat"]))
            if st.session_state.get("_mc_pose_sig") != sig:
                seed_df, meta_info = build_pose_seed_df(files, telemetry_rows, prefer_exif=(pose_src == POSE_EXIF))
                st.session_state["_mc_pose_sig"] = sig
                st.session_state["_mc_pose_seed"] = seed_df
                st.session_state["_mc_pose_info"] = meta_info
                st.session_state["_mc_pose_ver"] = int(st.session_state.get("_mc_pose_ver", 0)) + 1

            info = st.session_state.get("_mc_pose_info") or {}
            st.caption(
                f"Prepared {len(files)} image(s) · EXIF GPS found in **{info.get('exif_gps_count', 0)}/{len(files)}** · "
                f"DJI XMP attitude/gimbal found in **{info.get('xmp_attitude_count', 0)}/{len(files)}**."
            )
            det_fl = info.get("detected_focal_mm")
            if det_fl and abs(float(st.session_state.get("mc_focal_mm", 10.0)) - float(det_fl)) > 0.05:
                def _apply_exif_fl() -> None:
                    st.session_state["mc_focal_mm"] = float(det_fl)
                st.button(f"Use EXIF focal length ({det_fl:.2f} mm) in camera config",
                          icon=":material/photo_camera:", on_click=_apply_exif_fl, key="mc_use_exif_fl_btn")

            # Optional batch apply for altitude / gimbal pitch across all uploaded images
            with st.expander("Batch-adjust altitude or gimbal pitch across all uploaded rows"):
                ba1, ba2, ba3 = st.columns([1, 1, 1], vertical_alignment="bottom")
                bulk_alt = ba1.number_input("Uniform altitude AGL (m)", min_value=1.0, max_value=500.0,
                                            value=float(st.session_state.get("mc_altitude_m", 25.0)),
                                            step=1.0, key="mc_bulk_alt_val")
                bulk_gp = ba2.number_input("Uniform gimbal pitch (°)", min_value=-90.0, max_value=0.0,
                                           value=-90.0, step=1.0, key="mc_bulk_gp_val")

                def _apply_bulk_pose() -> None:
                    df_cur = st.session_state["_mc_pose_seed"].copy()
                    df_cur["altitude_m"] = float(st.session_state["mc_bulk_alt_val"])
                    df_cur["gimbal_pitch"] = float(st.session_state["mc_bulk_gp_val"])
                    st.session_state["_mc_pose_seed"] = df_cur
                    st.session_state["_mc_pose_ver"] = int(st.session_state.get("_mc_pose_ver", 0)) + 1

                ba3.button("Apply to all rows", icon=":material/done_all:", on_click=_apply_bulk_pose,
                           key="mc_apply_bulk_pose_btn", width="stretch")

            pose_ver = int(st.session_state.get("_mc_pose_ver", 0))
            edited_poses = st.data_editor(
                st.session_state["_mc_pose_seed"],
                key=f"mc_pose_editor_{pose_ver}",
                hide_index=True,
                disabled=["image", "source"],
                column_config={
                    "image": st.column_config.TextColumn("Image", pinned=True),
                    "source": st.column_config.TextColumn("Pose source"),
                    "timestamp_s": st.column_config.NumberColumn("Time (s)", min_value=0.0, format="%.2f", required=True),
                    "latitude": st.column_config.NumberColumn("Latitude (°)", min_value=-90.0, max_value=90.0, format="%.7f", required=True),
                    "longitude": st.column_config.NumberColumn("Longitude (°)", min_value=-180.0, max_value=180.0, format="%.7f", required=True),
                    "altitude_m": st.column_config.NumberColumn("Alt AGL (m)", min_value=0.6, max_value=1000.0, format="%.2f", required=True),
                    "yaw": st.column_config.NumberColumn("Yaw (°)", format="%.1f"),
                    "pitch": st.column_config.NumberColumn("Pitch (°)", format="%.1f"),
                    "roll": st.column_config.NumberColumn("Roll (°)", format="%.1f"),
                    "gimbal_yaw": st.column_config.NumberColumn("Gimbal yaw (°)", format="%.1f"),
                    "gimbal_pitch": st.column_config.NumberColumn("Gimbal pitch (°)", min_value=-90.0, max_value=15.0, format="%.1f"),
                    "gimbal_roll": st.column_config.NumberColumn("Gimbal roll (°)", format="%.1f"),
                },
                alt="Editable drone telemetry pose table with one GPS and attitude row per uploaded image",
            )

            if st.button("Run YOLO26n cascade (Module A) → ModuleBEdge (Module B)", type="primary",
                         icon=":material/rocket_launch:", disabled=not plan_valid, key="mc_run_live_btn"):
                cfg_now = cfg_override or collect_user_config()
                try:
                    with st.spinner("Running two-stage YOLO26n cascade and module_b georeferencing / tracking..."):
                        live_ctx = execute_live_inference(
                            files,
                            edited_poses,
                            engine_getter=engine_getter,
                            runner_kwargs=cfg_now["runner_kwargs"],
                            pad_mixed_aspect=pad_mixed,
                            save_to_disk=save_disk,
                        )
                    st.session_state["live_data"] = live_ctx
                    st.session_state.pop("live_error", None)
                    st.session_state["frame_slider"] = 0
                    if save_disk:
                        on_real_updated()
                    st.session_state["mc_live_ok"] = (
                        f"Processed {len(files)} image(s): {len(live_ctx.det_df)} panel detections → "
                        f"{len(live_ctx.cat_df)} georeferenced catalog targets."
                    )
                    st.rerun()
                except Exception as exc:
                    st.session_state["live_error"] = str(exc)

        if st.session_state.get("live_error"):
            st.error(st.session_state["live_error"], title="Live inference error")
        if st.session_state.get("mc_live_ok"):
            st.success(st.session_state["mc_live_ok"], title="Live inference complete")
