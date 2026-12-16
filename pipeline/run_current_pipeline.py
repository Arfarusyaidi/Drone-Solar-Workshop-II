#!/usr/bin/env python3
"""
run_current_pipeline.py - connect REAL Module A, user inputs, and telemetry to module_b
=========================================================================================

    Real Images (-> YOLO26n cascade) OR module_a_all_results.json
    + Recorded / User-Uploaded Telemetry CSV OR EXIF / Manual DronePose
    + User Mission / AOI / Survey / Camera / Solar-Array / Gate Settings
        -> module_a/module_a_pipeline.py          stream_to_module_b() / packets.jsonl (schema "1.0")
        -> module_b/module_b_edge.py              ModuleBEdge (validate, constraints, georeference, track, verify, grid)
        -> outputs/                               GeoJSON, geo-state, constraints, events, packets, mission, summary

Nothing synthetic is created. ``module_b/examples/`` (SyntheticFarm self-test files)
are never written to.

Usage
    python pipeline/run_current_pipeline.py                                           # results JSON + recorded telemetry
    python pipeline/run_current_pipeline.py --images img1.jpg img2.jpg --pre-gate     # direct Module A -> Module B stream
    python pipeline/run_current_pipeline.py --mission my_mission.json --conf 0.30     # custom mission + YOLO threshold
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "pipeline", ROOT / "module_b", ROOT / "module_a"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import module_a_pipeline as mod_a          # noqa: E402
import module_b_edge as mod_b              # noqa: E402  (standard library only)

DEFAULT_RESULTS = ROOT / "module_a" / "module_a_all_results.json"
DEFAULT_TELEMETRY = ROOT / "module_c" / "data" / "2_drone_telemetry_per_frame.csv"
DEFAULT_OUT = ROOT / "outputs"
AOI_MARGIN_M = 40.0
BATCH_MAX_FRAMES = 10          # up to this many frames = "small non-overlapping batch" in auto mode
OUTPUT_FILES = ("module_b_inventory.geojson", "module_b_geo_state.json", "module_b_mission_constraints.json",
                "module_b_events.jsonl", "module_b_events.jsonl.1", "packets.jsonl", "mission.json",
                "pipeline_summary.json", "telemetry_used.csv")
TELEMETRY_COLUMNS = ("Frame_Index", "Timestamp_s", "True_Lat", "True_Lon", "True_Alt_AGL_m", "Telemetry_Lat",
                     "Telemetry_Lon", "Telemetry_Alt_AGL_m", "Drone_Yaw_deg", "Drone_Pitch_deg", "Drone_Roll_deg",
                     "Gimbal_Yaw_deg", "Gimbal_Pitch_deg", "Gimbal_Roll_deg")


# --------------------------------------------------------------------------- #
# Mission configuration: auto-derived baseline + user overrides -> Module B
# --------------------------------------------------------------------------- #
def _metres(lat: float, lon: float, lat0: float, lon0: float) -> Tuple[float, float]:
    f = mod_b.LocalFrame(lat0, lon0)
    return f.to_ne(lat, lon)


def build_mission(poses: Sequence[Mapping[str, float]], image_size: Tuple[int, int], mission_id: str,
                  margin_m: float = AOI_MARGIN_M) -> Dict[str, Any]:
    """Baseline mission dict derived from real drone poses and real image size."""
    lats, lons = [float(p["latitude"]) for p in poses], [float(p["longitude"]) for p in poses]
    lat0, lon0 = 0.5 * (min(lats) + max(lats)), 0.5 * (min(lons) + max(lons))
    ns, es = zip(*[_metres(la, lo, lat0, lon0) for la, lo in zip(lats, lons)])
    length = max(60.0, (max(ns) - min(ns)) + 2 * margin_m)
    width = max(60.0, (max(es) - min(es)) + 2 * margin_m)
    alts = [float(p["altitude_m"]) for p in poses]
    ts = [float(p["timestamp"]) for p in poses]
    dists = [math.hypot(*[a - b for a, b in zip(_metres(float(poses[i]["latitude"]), float(poses[i]["longitude"]), lat0, lon0),
                                                _metres(float(poses[i - 1]["latitude"]), float(poses[i - 1]["longitude"]), lat0, lon0))])
             for i in range(1, len(poses))]
    dts = [ts[i] - ts[i - 1] for i in range(1, len(ts)) if ts[i] > ts[i - 1]]
    speed = statistics.median([d / dt_s for d, dt_s in zip(dists, dts)]) if dists and dts else 3.0
    w, h = int(image_size[0]), int(image_size[1])
    sensor_w = 13.2
    return {
        "mission_id": mission_id,
        "aoi": {"target_lat": lat0, "target_lon": lon0, "area_width_m": round(width, 1),
                "area_length_m": round(length, 1), "grid_heading_deg": 0.0, "polygon": None},
        "survey": {"altitude_m": round(statistics.mean(alts), 2),
                   "altitude_min_m": max(1.0, round(min(alts) * 0.5, 1)),
                   "altitude_max_m": round(max(alts) * 2 + 10, 1),
                   "drone_speed_mps": round(max(speed, 0.1), 3),
                   "camera_fps": round(1.0 / statistics.median(dts), 3) if dts else 10.0},
        "camera": {"focal_length_mm": 10.0, "sensor_width_mm": sensor_w,
                   "sensor_height_mm": round(sensor_w * h / w, 4), "image_w": w, "image_h": h},
    }


def merge_mission(base: Mapping[str, Any], overrides: Optional[Mapping[str, Any]], *,
                  image_size: Tuple[int, int], lock_square_pixels: bool = True) -> Dict[str, Any]:
    """Merge user-supplied mission settings onto the pose-derived baseline while keeping camera image_w/image_h
    aligned with the actual processed image aspect ratio."""
    merged = mod_b.normalize_mission(base)
    user_surv: Mapping[str, Any] = {}
    user_cam: Mapping[str, Any] = {}
    if overrides:
        clean_over: Dict[str, Any] = {}
        for k, v in overrides.items():
            if isinstance(v, Mapping):
                clean_over[k] = {sk: sv for sk, sv in v.items()}
            elif v is not None:
                clean_over[k] = v
        user_surv = overrides.get("survey") if isinstance(overrides.get("survey"), Mapping) else {}
        user_cam = overrides.get("camera") if isinstance(overrides.get("camera"), Mapping) else {}
        merged = mod_b._deep_merge(merged, clean_over)
        # If user gave an explicit polygon, clear centre width/length warning unless user also explicitly passed them
        user_aoi = overrides.get("aoi") if isinstance(overrides.get("aoi"), Mapping) else {}
        if user_aoi.get("polygon") and "area_width_m" not in user_aoi:
            merged["aoi"]["area_width_m"] = None
            merged["aoi"]["area_length_m"] = None

    w, h = int(image_size[0]), int(image_size[1])
    merged["camera"]["image_w"] = w
    merged["camera"]["image_h"] = h
    sw = float(merged["camera"]["sensor_width_mm"])
    if lock_square_pixels or not user_cam.get("sensor_height_mm"):
        merged["camera"]["sensor_height_mm"] = round(sw * h / w, 4)

    # Ensure altitude bounds enclose user altitude when user edited altitude_m without editing min/max limits
    surv = merged["survey"]
    if surv.get("target_gsd_cm_px") is None and isinstance(surv.get("altitude_m"), (int, float)):
        alt = float(surv["altitude_m"])
        if "altitude_min_m" not in user_surv and alt < float(surv["altitude_min_m"]):
            surv["altitude_min_m"] = max(1.0, round(alt * 0.5, 1))
        if "altitude_max_m" not in user_surv and alt > float(surv["altitude_max_m"]):
            surv["altitude_max_m"] = round(alt * 1.5 + 10.0, 1)
    return merged


def evaluate_mission_plan(mission: Mapping[str, Any], *,
                          test_plan: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Validate a user mission configuration via module_b and compute survey constraints + optional flight-plan check.
    Performs zero geospatial maths here: all calculations come from mod_b_edge."""
    norm = mod_b.normalize_mission(mission)
    issues = mod_b.validate_mission(norm)
    errors = [i for i in issues if i["level"] == "error"]
    warnings = [i for i in issues if i["level"] == "warning"]
    constraints = None
    survey_check = None
    if not errors:
        constraints = mod_b.generate_mission_constraints(norm)
        cam = mod_b.camera_from_mission(norm)
        sv = constraints["survey"]
        plan_in = test_plan or {}
        try:
            survey_check = mod_b.check_survey_plan(
                cam,
                altitude_m=float(plan_in.get("altitude_m") or sv["altitude_agl_m"]),
                line_spacing_m=float(plan_in.get("line_spacing_m") or sv["line_spacing_m"]),
                speed_mps=float(plan_in.get("speed_mps") or sv["configured_speed_mps"]),
                fps=float(plan_in.get("fps") or sv["configured_fps"]),
                target_size_m=float(plan_in.get("target_size_m") or min(norm["solar_array"]["panel_width_m"],
                                                                         norm["solar_array"]["panel_length_m"])),
                min_pixels_on_target=float(plan_in.get("min_pixels_on_target") or norm["survey"].get("min_panel_pixels", 30)),
                exposure_s=float(norm["survey"]["exposure_s"]) if norm["survey"].get("exposure_s") else None,
                max_blur_px=float(norm["survey"].get("max_motion_blur_px", 0.5)),
                image_x_across_track=bool(norm["camera"].get("image_x_across_track", True)),
            )
        except ValueError as exc:
            survey_check = {"ok": False, "metrics": {}, "warnings": [str(exc)]}
    return {
        "normalized_mission": norm,
        "issues": issues,
        "errors": errors,
        "warnings": warnings,
        "valid": len(errors) == 0,
        "constraints": constraints,
        "survey_check": survey_check,
    }


def test_single_georeference(mission: Mapping[str, Any], pose: Mapping[str, Any], bbox: Sequence[float], *,
                             gimbal_yaw_is_absolute: bool = False) -> Dict[str, Any]:
    """Run ModuleBEdge.should_capture_or_detect(pose) and ModuleBEdge.georeference_detection(bbox, pose) for interactive testing."""
    eng = mod_b.ModuleBEdge(mission, gimbal_yaw_is_absolute=gimbal_yaw_is_absolute)
    dp = mod_b.DronePose.from_dict(pose, default_timestamp=float(pose.get("timestamp") or mod_a.DEFAULT_EPOCH_S))
    gate_reason, _ = eng._gate(dp)
    capture_ok = eng.should_capture_or_detect(dp)
    det = {"bbox": [float(v) for v in bbox[:4]], "confidence": 0.90, "class_id": 0, "class_name": "solar_panel"}
    georef = eng.georeference_detection(det, dp)
    return {"should_capture_or_detect": capture_ok, "gate_reason": gate_reason, "georeference": georef}


# --------------------------------------------------------------------------- #
# Tracker selection & core packet processing
# --------------------------------------------------------------------------- #
def choose_mode(mode: str, n_frames: int) -> str:
    if mode in ("batch", "flight"):
        return mode
    return "batch" if n_frames <= BATCH_MAX_FRAMES else "flight"


def tracker_for(mode: str, mission: Mapping[str, Any], *,
                min_hits_override: Optional[int] = None) -> Tuple[mod_b.TrackerConfig, Dict[str, Any]]:
    """TrackerConfig for the data set, and a plain-language description of every deviation from Module B defaults."""
    full = mod_b.normalize_mission(mission)
    arr, pr = full["solar_array"], full["processing"]
    mpitch = min(float(arr["panel_pitch_x_m"]), float(arr["panel_pitch_y_m"]))
    hits = int(min_hits_override) if min_hits_override is not None else (1 if mode == "batch" else 2)
    cfg = mod_b.TrackerConfig(geo_gate_m=min(1.0, max(0.15, 0.35 * mpitch)),
                              min_hits=max(1, hits),
                              max_active_tracks=int(pr["max_active_tracks"]),
                              max_obs_per_track=int(pr["max_obs_per_track"]))
    why = (f"operator override min_hits={cfg.min_hits}" if min_hits_override is not None else
           ("small batch of separate stills: min_hits=1 so single-view detections are kept (they stay 'tentative')"
            if mode == "batch" else "overlapping frame stream: Module B defaults kept (min_hits=2)"))
    note = {"mode": mode, "min_hits": cfg.min_hits, "geo_gate_m": round(cfg.geo_gate_m, 3),
            "max_misses": cfg.max_misses, "why": why}
    return cfg, note


def _count(items: Iterable[Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for i in items:
        out[str(i)] = out.get(str(i), 0) + 1
    return out


def _summarize_engine(eng: mod_b.ModuleBEdge, packets: Sequence[Mapping[str, Any]],
                      ingest_results: Sequence[Mapping[str, Any]], tracker_note: Mapping[str, Any],
                      notes: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    gj = eng.geojson()
    problems = mod_b.validate_geojson(gj)
    st = eng.stats
    frame_results = [
        {"frame_id": pk["frame_id"], "image_id": (pk.get("module_a") or {}).get("image_id"),
         "panels_in": len(pk["detections"]), "status": r["status"], "reason": r.get("reason"),
         "detections_used": r.get("detections_used"), "new_tracks": r.get("new_tracks")}
        for pk, r in zip(packets, ingest_results)
    ]
    return {
        "generated_at": time.time(), "mission_id": eng.mission["mission_id"], "tracker": dict(tracker_note),
        "mission_warnings": eng.mission_warnings, "frames": frame_results,
        "module_b_stats": dict(st), "rejected_invalid_packet": st["rejected_invalid_packet"],
        "geojson_problems": problems, "geojson_features": len(gj["features"]),
        "inventory": {"panels": sum(1 for f in gj["features"] if f["properties"]["object_kind"] == "panel"),
                      "defects": sum(1 for f in gj["features"] if f["properties"]["object_kind"] == "defect"),
                      "by_class": _count(f["properties"]["class_name"] for f in gj["features"]),
                      "by_verification": _count(f["properties"]["verification_state"] for f in gj["features"])},
        **(dict(notes) if notes else {}),
    }


def _export_outputs(eng: mod_b.ModuleBEdge, packets: Sequence[Mapping[str, Any]], summary: Mapping[str, Any],
                    out_dir: Path, telemetry_rows: Optional[Sequence[Mapping[str, float]]] = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    eng.export_mission_constraints(out_dir / "module_b_mission_constraints.json")
    eng.export_geojson(out_dir / "module_b_inventory.geojson")
    eng.export_geo_state(out_dir / "module_b_geo_state.json")
    eng._close_event_log()
    mod_a.write_jsonl(out_dir / "packets.jsonl", packets)
    mod_b.atomic_write_text(out_dir / "mission.json", mod_b.dumps_strict(eng.mission, indent=2) + "\n")
    mod_b.atomic_write_text(out_dir / "pipeline_summary.json", mod_b.dumps_strict(summary, indent=2) + "\n")
    if telemetry_rows is not None:
        write_telemetry_csv(out_dir / "telemetry_used.csv", telemetry_rows)


def write_telemetry_csv(path: Path, rows: Sequence[Mapping[str, float]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(TELEMETRY_COLUMNS))
        w.writeheader()
        for r in rows:
            out_row = {}
            for k in TELEMETRY_COLUMNS:
                v = r.get(k, math.nan)
                out_row[k] = "" if (v is None or (isinstance(v, float) and not math.isfinite(v))) else v
            w.writerow(out_row)
    return path


def process_packets(packets: Sequence[Dict[str, Any]], mission: Dict[str, Any], out_dir: Path, *, mode: str = "auto",
                    min_hits: Optional[int] = None, gimbal_yaw_is_absolute: bool = False,
                    notes: Optional[Dict[str, Any]] = None, write: bool = True,
                    telemetry_rows: Optional[Sequence[Mapping[str, float]]] = None
                    ) -> Tuple[mod_b.ModuleBEdge, Dict[str, Any]]:
    """Feed packets into ModuleBEdge. Returns (engine, summary). With write=True all outputs go to out_dir."""
    out_dir = Path(out_dir)
    mode = choose_mode(mode, len(packets))
    cfg, tracker_note = tracker_for(mode, mission, min_hits_override=min_hits)
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in OUTPUT_FILES:
            (out_dir / name).unlink(missing_ok=True)
    eng = mod_b.ModuleBEdge(mission, tracker_config=cfg, gimbal_yaw_is_absolute=gimbal_yaw_is_absolute,
                            event_log_path=(out_dir / "module_b_events.jsonl") if write else None)
    ingest_results = [eng.ingest_packet(pk) for pk in packets]
    eng.finalize_inventory()
    summary = _summarize_engine(eng, packets, ingest_results, tracker_note, notes=notes)
    if write:
        _export_outputs(eng, packets, summary, out_dir, telemetry_rows=telemetry_rows)
    return eng, summary


# --------------------------------------------------------------------------- #
# Entry points used by the CLI and by the dashboard
# --------------------------------------------------------------------------- #
def _image_size_from_results(results: Sequence[Mapping[str, Any]], images_dir: Optional[Path],
                             override: Optional[Tuple[int, int]]) -> Tuple[Tuple[int, int], str]:
    if override:
        return override, "configured by operator"
    if images_dir and images_dir.is_dir():
        from PIL import Image
        for r in results:
            for p in images_dir.glob(f"{r['image_id']}.*"):
                with Image.open(p) as im:
                    return (int(im.width), int(im.height)), f"read from {p.name}"
    mx = max((max(d["bounding_box"][2], d["bounding_box"][3]) for r in results for d in r.get("detections", [])), default=0)
    if mx > 640:
        raise ValueError(f"bounding boxes reach {mx}px but the image size is unknown: pass image_size (WxH) or images_dir")
    return (640, 640), (f"ASSUMED 640x640 (Roboflow/YOLO export size; largest box coordinate is {mx}px). "
                        "The original images are not in the repository - supply image_size or images_dir if different")


def _camera_note(mission: Mapping[str, Any], user_overrides: Optional[Mapping[str, Any]]) -> str:
    cam = mission["camera"]
    ucam = (user_overrides or {}).get("camera") if isinstance((user_overrides or {}).get("camera"), Mapping) else {}
    if ucam.get("focal_length_mm") or ucam.get("sensor_width_mm"):
        return (f"operator camera parameters: focal_length={cam['focal_length_mm']} mm, "
                f"sensor={cam['sensor_width_mm']}x{cam['sensor_height_mm']} mm")
    return "focal length 10 mm and sensor width 13.2 mm are Module B defaults, not a measured calibration"


def run(results_json: Union[Path, Sequence[Mapping[str, Any]]] = DEFAULT_RESULTS,
        telemetry_csv: Union[Path, bytes, Sequence[Mapping[str, float]]] = DEFAULT_TELEMETRY,
        out_dir: Path = DEFAULT_OUT, *,
        images: Optional[Sequence[Path]] = None, images_dir: Optional[Path] = None,
        image_size: Optional[Tuple[int, int]] = None, mode: str = "auto", min_hits: Optional[int] = None,
        mission_id: str = "REAL_001", mission_overrides: Optional[Mapping[str, Any]] = None,
        lock_square_pixels: bool = True, aoi_margin_m: float = AOI_MARGIN_M,
        model1_conf: float = mod_a.MODEL1_CONF, condition_conf: float = mod_a.CONDITION_CONF,
        pre_gate: bool = False, gimbal_yaw_is_absolute: bool = False,
        engine: Optional["mod_a.ModuleAInference"] = None) -> Dict[str, Any]:
    """Run batch results OR real image paths through Module A -> module_b and write outputs/."""
    if isinstance(telemetry_csv, (str, Path, bytes, bytearray)):
        tel = mod_a.load_telemetry(telemetry_csv)
        tel_label = str(telemetry_csv) if isinstance(telemetry_csv, (str, Path)) else "uploaded telemetry CSV"
    else:
        tel = mod_a.normalize_telemetry_rows(list(telemetry_csv))
        tel_label = "operator telemetry table"

    out_dir = Path(out_dir)
    if images:
        from PIL import Image
        ordered = sorted([Path(p) for p in images], key=lambda p: mod_a._natural_key(p.name))
        if not ordered:
            raise ValueError("no images supplied")
        with Image.open(ordered[0]) as im0:
            size = (int(im0.width), int(im0.height))
        idx = mod_a.pair_indices(len(ordered), len(tel))
        poses = [mod_a.pose_from_row(tel[ti]) for ti in idx]
        fids = [int(tel[ti]["Frame_Index"]) for ti in idx]
        base_mission = build_mission(poses, size, mission_id, margin_m=aoi_margin_m)
        mission = merge_mission(base_mission, mission_overrides, image_size=size, lock_square_pixels=lock_square_pixels)
        resolved_mode = choose_mode(mode, len(ordered))
        cfg, tracker_note = tracker_for(resolved_mode, mission, min_hits_override=min_hits)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in OUTPUT_FILES:
            (out_dir / name).unlink(missing_ok=True)
        eng_b = mod_b.ModuleBEdge(mission, tracker_config=cfg, gimbal_yaw_is_absolute=gimbal_yaw_is_absolute,
                                  event_log_path=out_dir / "module_b_events.jsonl")
        items = [(p.name, p) for p in ordered]
        packets, ingest_results = mod_a.stream_to_module_b(
            items, poses, engine_b=eng_b, engine_a=engine, frame_ids=fids,
            conf=model1_conf, condition_conf=condition_conf, pre_gate=pre_gate,
        )
        notes = {
            "module_a_source": f"direct stream: solar_panel_model_best.pt (conf={model1_conf}) -> solar_defect_model_best.pt (cond>={condition_conf})",
            "image_size": list(size), "image_size_source": "read from the images",
            "telemetry_source": tel_label, "telemetry_frames_paired": fids,
            "telemetry_pairing": "images paired with poses evenly across the telemetry stream in natural frame order",
            "timestamps": f"Timestamp_s + epoch {mod_a.DEFAULT_EPOCH_S:.0f} s (Module B requires > 0)",
            "pre_gate_should_capture_or_detect": pre_gate,
            "camera_note": _camera_note(mission, mission_overrides),
        }
        summary = _summarize_engine(eng_b, packets, ingest_results, tracker_note, notes=notes)
        _export_outputs(eng_b, packets, summary, out_dir, telemetry_rows=tel)
        return summary

    if isinstance(results_json, (str, Path)):
        results = json.loads(Path(results_json).read_text(encoding="utf-8"))
        res_name = Path(results_json).name
    else:
        results = list(results_json)
        res_name = "uploaded Module A results JSON"
    size, size_src = _image_size_from_results(results, images_dir, image_size)
    packets = mod_a.results_json_to_packets(results, tel, image_size=size, mission_id=mission_id,
                                            source=res_name, fallback_floor=model1_conf)
    if not packets:
        raise ValueError("no Module A packets to process")
    poses = [p["drone_pose"] for p in packets]
    base_mission = build_mission(poses, (int(size[0]), int(size[1])), mission_id, margin_m=aoi_margin_m)
    mission = merge_mission(base_mission, mission_overrides, image_size=(int(size[0]), int(size[1])),
                            lock_square_pixels=lock_square_pixels)
    if pre_gate:
        probe = mod_b.ModuleBEdge(mission, gimbal_yaw_is_absolute=gimbal_yaw_is_absolute)
        gated_packets: List[Dict[str, Any]] = []
        for pk in packets:
            if not probe.should_capture_or_detect(pk["drone_pose"]):
                gated_packets.append(mod_a.build_unprocessed_packet(
                    frame_id=pk["frame_id"], timestamp=pk["timestamp"], pose=pk["drone_pose"],
                    image_size=(int(size[0]), int(size[1])), mission_id=mission["mission_id"],
                    image_id=str((pk.get("module_a") or {}).get("image_id", pk["frame_id"])),
                    source=f"{res_name} (pre-gated by ModuleBEdge.should_capture_or_detect)"))
            else:
                pk_copy = dict(pk)
                pk_copy["mission_id"] = mission["mission_id"]
                gated_packets.append(pk_copy)
        packets = gated_packets
    else:
        for pk in packets:
            pk["mission_id"] = mission["mission_id"]
    paired = [p["frame_id"] for p in packets]
    notes = {
        "module_a_source": f"batch adapter: {res_name}",
        "image_size": list(size), "image_size_source": size_src,
        "telemetry_source": tel_label, "telemetry_frames_paired": paired,
        "telemetry_pairing": ("images are paired with poses evenly over the telemetry stream in natural frame order; "
                              "batch JSON has no capture timestamps, so pairing is by order"),
        "timestamps": f"Timestamp_s + epoch {mod_a.DEFAULT_EPOCH_S:.0f} s (Module B requires > 0)",
        "pre_gate_should_capture_or_detect": pre_gate,
        "camera_note": _camera_note(mission, mission_overrides),
    }
    _, summary = process_packets(packets, mission, out_dir, mode=mode, min_hits=min_hits,
                                 gimbal_yaw_is_absolute=gimbal_yaw_is_absolute, notes=notes, write=True,
                                 telemetry_rows=tel)
    return summary


def _pad_image_to_aspect(bgr_img: Any, target_aspect: float) -> Any:
    """Pad bottom or right with zeros (top-left origin preserved) so width / height matches target_aspect."""
    import cv2
    h, w = bgr_img.shape[:2]
    cur = w / max(h, 1)
    if abs(cur / target_aspect - 1.0) <= 0.008:
        return bgr_img
    if cur < target_aspect:
        new_w = int(round(h * target_aspect))
        return cv2.copyMakeBorder(bgr_img, 0, 0, 0, max(0, new_w - w), cv2.BORDER_CONSTANT, value=(0, 0, 0))
    new_h = int(round(w / target_aspect))
    return cv2.copyMakeBorder(bgr_img, 0, max(0, new_h - h), 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def poses_to_telemetry_rows(poses: Sequence[Mapping[str, float]]) -> List[Dict[str, float]]:
    t0 = float(poses[0]["timestamp"]) if poses else 0.0
    return [
        {"Frame_Index": float(i), "Timestamp_s": round(float(p["timestamp"]) - t0, 4),
         "True_Lat": math.nan, "True_Lon": math.nan, "True_Alt_AGL_m": math.nan,
         "Telemetry_Lat": float(p["latitude"]), "Telemetry_Lon": float(p["longitude"]),
         "Telemetry_Alt_AGL_m": float(p["altitude_m"]), "Drone_Yaw_deg": float(p.get("yaw", 0.0)),
         "Drone_Pitch_deg": float(p.get("pitch", 0.0)), "Drone_Roll_deg": float(p.get("roll", 0.0)),
         "Gimbal_Yaw_deg": float(p.get("gimbal_yaw", 0.0)), "Gimbal_Pitch_deg": float(p.get("gimbal_pitch", -90.0)),
         "Gimbal_Roll_deg": float(p.get("gimbal_roll", 0.0))}
        for i, p in enumerate(poses)
    ]


def prepare_live_images(images: Sequence[Tuple[str, Any]], *, pad_mixed_aspect: bool = False
                        ) -> Tuple[List[Tuple[str, Any]], int]:
    """Validate (or optionally right/bottom-pad) uploaded images so all frames match one camera aspect ratio."""
    if not images:
        raise ValueError("at least one image is required")
    prepared: List[Tuple[str, Any]] = []
    w0, h0 = int(images[0][1].shape[1]), int(images[0][1].shape[0])
    target_aspect = w0 / max(h0, 1)
    padded_count = 0
    for name, img in images:
        ih, iw = int(img.shape[0]), int(img.shape[1])
        if abs((iw / max(ih, 1)) / target_aspect - 1.0) > 0.01:
            if not pad_mixed_aspect:
                raise ValueError(
                    f"Image '{name}' ({iw}x{ih}) has a different aspect ratio from '{images[0][0]}' ({w0}x{h0}). "
                    "Module B models one camera sensor per mission; enable 'Pad mixed-aspect test images' if testing assorted crops."
                )
            img = _pad_image_to_aspect(img, target_aspect)
            padded_count += 1
        prepared.append((name, img))
    return prepared, padded_count


def run_live(images: Sequence[Tuple[str, Any]], poses: Sequence[Dict[str, float]], *,
             engine: Optional["mod_a.ModuleAInference"] = None, mode: str = "auto", min_hits: Optional[int] = None,
             mission_id: str = "LIVE_001", mission_overrides: Optional[Mapping[str, Any]] = None,
             lock_square_pixels: bool = True, aoi_margin_m: float = AOI_MARGIN_M,
             model1_conf: float = mod_a.MODEL1_CONF, condition_conf: float = mod_a.CONDITION_CONF,
             pre_gate: bool = False, gimbal_yaw_is_absolute: bool = False,
             pad_mixed_aspect: bool = False, save_to_dir: Optional[Path] = None):
    """Live image inference used by the dashboard: real images + one DronePose per image + user mission/AI config
    -> Module A YOLO26n cascade -> module_b ModuleBEdge.
    Optionally writes all generated artifacts to ``save_to_dir`` (e.g. ``outputs/``).
    Returns ``(engine_b, packets, summary)``."""
    if len(images) != len(poses) or not images:
        raise ValueError("need one pose per image (and at least one image)")
    engine = engine or mod_a.ModuleAInference()
    prepared, padded_count = prepare_live_images(images, pad_mixed_aspect=pad_mixed_aspect)

    primary_size = (int(prepared[0][1].shape[1]), int(prepared[0][1].shape[0]))
    base_mission = build_mission(poses, primary_size, mission_id, margin_m=aoi_margin_m)
    mission = merge_mission(base_mission, mission_overrides, image_size=primary_size,
                            lock_square_pixels=lock_square_pixels)
    resolved_mode = choose_mode(mode, len(prepared))
    cfg, tracker_note = tracker_for(resolved_mode, mission, min_hits_override=min_hits)
    out_dir = Path(save_to_dir) if save_to_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname in OUTPUT_FILES:
            (out_dir / fname).unlink(missing_ok=True)
    eng_b = mod_b.ModuleBEdge(
        mission, tracker_config=cfg, gimbal_yaw_is_absolute=gimbal_yaw_is_absolute,
        event_log_path=(out_dir / "module_b_events.jsonl") if out_dir is not None else None,
    )
    packets, ingest_results = mod_a.stream_to_module_b(
        prepared, poses, engine_b=eng_b, engine_a=engine, frame_ids=list(range(len(prepared))),
        conf=model1_conf, condition_conf=condition_conf, pre_gate=pre_gate,
    )
    size_note = "read from the uploaded images"
    if padded_count:
        size_note += f" ({padded_count} image(s) right/bottom padded to match primary {primary_size[0]}x{primary_size[1]} aspect ratio)"
    notes = {
        "module_a_source": (f"live inference on {len(packets)} uploaded image(s), device {engine.device} "
                            f"(Model 1 conf={model1_conf}, Model 2 condition>={condition_conf})"),
        "image_size": list(primary_size),
        "image_size_source": size_note,
        "telemetry_pairing": "poses entered / EXIF-extracted / CSV-paired by operator, one per image",
        "pre_gate_should_capture_or_detect": pre_gate,
        "camera_note": _camera_note(mission, mission_overrides),
    }
    summary = _summarize_engine(eng_b, packets, ingest_results, tracker_note, notes=notes)
    if out_dir is not None:
        _export_outputs(eng_b, packets, summary, out_dir, telemetry_rows=poses_to_telemetry_rows(poses))
    return eng_b, packets, summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Real Module A -> module_b pipeline runner with user configuration")
    ap.add_argument("--results", default=str(DEFAULT_RESULTS))
    ap.add_argument("--telemetry", default=str(DEFAULT_TELEMETRY))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--mission", default=None, help="optional mission_target.json user config to apply")
    ap.add_argument("--images", nargs="+", default=None, help="run the real .pt models on these images instead")
    ap.add_argument("--images-dir", default=None, help="folder with the original images (to read their real size)")
    ap.add_argument("--image-size", default=None, help="WxH of the original images, e.g. 640x640")
    ap.add_argument("--mode", choices=("auto", "batch", "flight"), default="auto")
    ap.add_argument("--min-hits", type=int, default=None, help="override TrackerConfig.min_hits")
    ap.add_argument("--mission-id", default="REAL_001")
    ap.add_argument("--conf", type=float, default=mod_a.MODEL1_CONF, help="Model 1 panel detection confidence threshold")
    ap.add_argument("--condition-conf", type=float, default=mod_a.CONDITION_CONF,
                    help="Model 2 condition classification confidence threshold")
    ap.add_argument("--min-det-conf", type=float, default=None, help="Module B processing.min_detection_conf")
    ap.add_argument("--min-gimbal-pitch", type=float, default=None, help="Module B processing.min_gimbal_pitch_deg")
    ap.add_argument("--focal-mm", type=float, default=None, help="camera focal length in mm")
    ap.add_argument("--sensor-w-mm", type=float, default=None, help="camera sensor width in mm")
    ap.add_argument("--altitude-m", type=float, default=None, help="survey altitude AGL in m")
    ap.add_argument("--target-gsd", type=float, default=None, help="target GSD in cm/px (overrides altitude_m)")
    ap.add_argument("--forward-overlap", type=float, default=None)
    ap.add_argument("--side-overlap", type=float, default=None)
    ap.add_argument("--speed-mps", type=float, default=None)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--panel-w", type=float, default=None)
    ap.add_argument("--panel-l", type=float, default=None)
    ap.add_argument("--pitch-x", type=float, default=None)
    ap.add_argument("--pitch-y", type=float, default=None)
    ap.add_argument("--pre-gate", action="store_true",
                    help="use ModuleBEdge.should_capture_or_detect(pose) before running YOLO")
    ap.add_argument("--gimbal-yaw-abs", action="store_true", help="treat gimbal yaw as world-frame compass bearing")
    a = ap.parse_args(argv)

    overrides: Dict[str, Any] = {}
    if a.mission:
        overrides = json.loads(Path(a.mission).read_text(encoding="utf-8"))
    if a.mission_id and "mission_id" not in overrides:
        overrides["mission_id"] = a.mission_id
    cam_over = dict(overrides.get("camera") or {})
    if a.focal_mm is not None:
        cam_over["focal_length_mm"] = a.focal_mm
    if a.sensor_w_mm is not None:
        cam_over["sensor_width_mm"] = a.sensor_w_mm
    if cam_over:
        overrides["camera"] = cam_over
    surv_over = dict(overrides.get("survey") or {})
    for flag_v, key in ((a.altitude_m, "altitude_m"), (a.target_gsd, "target_gsd_cm_px"),
                        (a.forward_overlap, "forward_overlap"), (a.side_overlap, "side_overlap"),
                        (a.speed_mps, "drone_speed_mps"), (a.fps, "camera_fps")):
        if flag_v is not None:
            surv_over[key] = flag_v
    if surv_over:
        overrides["survey"] = surv_over
    arr_over = dict(overrides.get("solar_array") or {})
    for flag_v, key in ((a.panel_w, "panel_width_m"), (a.panel_l, "panel_length_m"),
                        (a.pitch_x, "panel_pitch_x_m"), (a.pitch_y, "panel_pitch_y_m")):
        if flag_v is not None:
            arr_over[key] = flag_v
    if arr_over:
        overrides["solar_array"] = arr_over
    proc_over = dict(overrides.get("processing") or {})
    if a.min_det_conf is not None:
        proc_over["min_detection_conf"] = a.min_det_conf
    if a.min_gimbal_pitch is not None:
        proc_over["min_gimbal_pitch_deg"] = a.min_gimbal_pitch
    if proc_over:
        overrides["processing"] = proc_over

    size = tuple(int(v) for v in a.image_size.lower().split("x")) if a.image_size else None
    s = run(
        Path(a.results), Path(a.telemetry), Path(a.out),
        images=[Path(p) for p in a.images] if a.images else None,
        images_dir=Path(a.images_dir) if a.images_dir else None,
        image_size=size, mode=a.mode, min_hits=a.min_hits, mission_id=overrides.get("mission_id", a.mission_id),
        mission_overrides=overrides or None, model1_conf=a.conf, condition_conf=a.condition_conf,
        pre_gate=a.pre_gate, gimbal_yaw_is_absolute=a.gimbal_yaw_abs,
    )
    print(f"module A source : {s['module_a_source']}")
    print(f"image size      : {s['image_size']} ({s['image_size_source']})")
    print(f"tracker         : {s['tracker']}")
    for f in s["frames"]:
        print(f"  frame {f['frame_id']:>3} {str(f['image_id'])[:28]:<28} in={f['panels_in']:>2} -> {f['status']} {f['reason'] or ''} "
              f"used={f['detections_used']} new_tracks={f['new_tracks']}")
    print(f"rejected_invalid_packet = {s['rejected_invalid_packet']}")
    print(f"validate_geojson problems = {s['geojson_problems']}")
    print(f"inventory       : {s['inventory']}")
    print(f"outputs in      : {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
