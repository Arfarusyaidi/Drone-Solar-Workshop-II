"""
pipeline_adapter.py - Module D data adapter (reshaping only, no geospatial maths)
==================================================================================
Turns the files written by ``run_current_pipeline.py`` (``outputs/``) - or the live in-memory results of a
ModuleBEdge run - into the DataFrames / dicts that the dashboard views expect:

    module_a_view.render_module_a_section(frame_dets, cum_dets, frame_idx)       <- ``det_df``
    module_b_view.render_module_b_section(cat_df, gt_df, tel_df, frame_idx, ...) <- ``cat_df`` / ``gt_df`` / ``tel_df``
    module_c_view.render_module_c_section(tel_df, frame_idx)                     <- ``tel_df`` (unchanged view)

Every number shown comes from Module A / Module B output. Where the real pipeline has no value (for example there is
no surveyed ground truth, so no true position error) the column is NaN or absent - nothing is invented.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
REAL_OUTPUT_DIR = ROOT / "outputs"
DATASETS_DIR = REAL_OUTPUT_DIR / "datasets"
LEGACY_FILES = {
    "ground_truth": "1_ground_truth_targets.csv",
    "telemetry": "2_drone_telemetry_per_frame.csv",
    "detections": "3_raw_detections_per_frame.csv",
    "catalog": "4_master_inventory_catalog.csv",
}
REQUIRED_OUTPUTS = ("module_b_inventory.geojson", "module_b_geo_state.json", "module_b_mission_constraints.json",
                    "packets.jsonl", "telemetry_used.csv")
TELEMETRY_COLUMNS = ["Frame_Index", "Timestamp_s", "True_Lat", "True_Lon", "True_Alt_AGL_m", "Telemetry_Lat",
                     "Telemetry_Lon", "Telemetry_Alt_AGL_m", "Drone_Yaw_deg", "Drone_Pitch_deg", "Drone_Roll_deg",
                     "Gimbal_Yaw_deg", "Gimbal_Pitch_deg", "Gimbal_Roll_deg"]
CONDITION_LABEL = {"Normal": "Normal", "Dirty or soiled": "Dirty or soiled", "Damaged": "Damaged", None: "Uncertain"}


@dataclass
class PipelineData:
    """Everything the dashboard needs for the real-data modes."""
    source: str
    tel_df: pd.DataFrame
    det_df: pd.DataFrame
    cat_df: pd.DataFrame
    gt_df: pd.DataFrame
    polygons: pd.DataFrame
    geo_state: Dict[str, Any]
    constraints: Dict[str, Any]
    events: List[Dict[str, Any]]
    summary: Dict[str, Any]
    packets: List[Dict[str, Any]]
    image_size: tuple = (640, 640)
    images: Dict[int, Any] = field(default_factory=dict)       # frame_id -> RGB image (live mode only)
    warnings: List[str] = field(default_factory=list)
    mission: Dict[str, Any] = field(default_factory=dict)
    geojson_raw: Dict[str, Any] = field(default_factory=dict)
    packet_by_frame: Dict[int, Dict[str, Any]] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# File readers
# --------------------------------------------------------------------------- #
def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def output_signature(out_dir: Path = REAL_OUTPUT_DIR) -> tuple:
    """Changes whenever the pipeline writes new output (used as a cache key)."""
    return tuple((n, (out_dir / n).stat().st_mtime_ns if (out_dir / n).exists() else 0) for n in REQUIRED_OUTPUTS)


def missing_outputs(out_dir: Path = REAL_OUTPUT_DIR) -> List[str]:
    return [n for n in REQUIRED_OUTPUTS if not (out_dir / n).exists()]


def list_output_profiles() -> List[Dict[str, Any]]:
    """Return baseline `outputs/` plus any valid benchmark dataset profiles under `outputs/datasets/*`."""
    profiles: List[Dict[str, Any]] = [
        {
            "id": "default",
            "label": "Default pipeline output (outputs/)",
            "path": REAL_OUTPUT_DIR,
            "dataset_kind": "real_pipeline",
        }
    ]
    if DATASETS_DIR.is_dir():
        for sub in sorted(DATASETS_DIR.iterdir()):
            if not sub.is_dir() or missing_outputs(sub):
                continue
            label = f"Dataset: {sub.name}"
            dkind = "real_pipeline"
            sp = sub / "pipeline_summary.json"
            if sp.is_file():
                try:
                    sm = _read_json(sp)
                    dkind = str(sm.get("dataset_kind") or "real_pipeline")
                    if sm.get("dataset_label"):
                        label = str(sm["dataset_label"])
                    elif sm.get("geojson_features") is not None:
                        label = f"{sub.name} ({sm['geojson_features']} targets)"
                except Exception:
                    pass
            profiles.append({"id": sub.name, "label": label, "path": sub, "dataset_kind": dkind})
    return profiles


def resolve_output_dir(profile_id: Optional[str]) -> Path:
    """Resolve a dataset profile ID safely to its output directory (falls back to `outputs/`)."""
    if not profile_id or profile_id == "default":
        return REAL_OUTPUT_DIR
    cand = (DATASETS_DIR / str(profile_id)).resolve()
    try:
        cand.relative_to(DATASETS_DIR.resolve())
    except ValueError:
        return REAL_OUTPUT_DIR
    if cand.is_dir() and not missing_outputs(cand):
        return cand
    return REAL_OUTPUT_DIR


def load_pipeline_output(out_dir: Path = REAL_OUTPUT_DIR) -> PipelineData:
    """Load outputs/ or a dataset profile directory (raises FileNotFoundError listing missing files)."""
    out_dir = Path(out_dir)
    miss = missing_outputs(out_dir)
    if miss:
        raise FileNotFoundError(f"{out_dir} is missing: {', '.join(miss)}")
    geojson = _read_json(out_dir / "module_b_inventory.geojson")
    summary_path = out_dir / "pipeline_summary.json"
    mission_path = out_dir / "mission.json"
    summary = _read_json(summary_path) if summary_path.exists() else {}
    src_lbl = str(summary.get("dataset_label") or f"real pipeline output ({out_dir.name}/)")
    return build_pipeline_data(
        source=src_lbl,
        packets=_read_jsonl(out_dir / "packets.jsonl"), geojson=geojson,
        geo_state=_read_json(out_dir / "module_b_geo_state.json"),
        constraints=_read_json(out_dir / "module_b_mission_constraints.json"),
        events=_read_jsonl(out_dir / "module_b_events.jsonl"),
        summary=summary,
        telemetry=pd.read_csv(out_dir / "telemetry_used.csv"),
        mission=_read_json(mission_path) if mission_path.exists() else {})


# --------------------------------------------------------------------------- #
# Builders (shared by file mode and live mode)
# --------------------------------------------------------------------------- #
def _normalize_detection(d: Any) -> Optional[Dict[str, Any]]:
    """Accept both schema-1.0 detection forms: dict, or compact list
    [x1, y1, x2, y2, confidence, class_id, class_name, (panel_id)]."""
    if isinstance(d, Mapping):
        return dict(d)
    if isinstance(d, (list, tuple)) and len(d) >= 7:
        return {
            "bbox": [float(d[0]), float(d[1]), float(d[2]), float(d[3])],
            "confidence": float(d[4]),
            "class_id": d[5],
            "class_name": str(d[6]),
            "panel_id": d[7] if len(d) > 7 else None,
        }
    return None


def packets_to_det_df(packets: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """One row per Module A detection, in the column layout module_a_view expects, plus Module A's own fields."""
    rows = []
    for pk in packets:
        meta = {m["panel_id"]: m for m in (pk.get("module_a") or {}).get("detections", [])
                if isinstance(m, Mapping) and "panel_id" in m}
        for i, raw in enumerate(pk.get("detections", [])):
            d = _normalize_detection(raw)
            if d is None:
                continue
            m = meta.get(d.get("panel_id"), {})
            x1, y1, x2, y2 = d["bbox"]
            cond = CONDITION_LABEL.get(m.get("condition"), "Uncertain")
            rows.append({
                "Frame_Index": int(pk["frame_id"]), "Detection_Index": i, "Image_ID": (pk.get("module_a") or {}).get("image_id"),
                "Target_Name": d.get("panel_id"), "Class_Name": d["class_name"], "Condition": cond,
                "Module_A_Status": m.get("status", "Uncertain"),
                "Confidence": d["confidence"],                         # the confidence Module B received
                "Condition_Confidence": m.get("condition_confidence"), "Model1_Confidence": m.get("model1_confidence"),
                "Confidence_Source": m.get("confidence_source"), "Condition_Detail": m.get("condition_detail"),
                "BBox_X1_px": x1, "BBox_Y1_px": y1, "BBox_X2_px": x2, "BBox_Y2_px": y2,
            })
    cols = ["Frame_Index", "Detection_Index", "Image_ID", "Target_Name", "Class_Name", "Condition", "Module_A_Status",
            "Confidence", "Condition_Confidence", "Model1_Confidence", "Confidence_Source", "Condition_Detail",
            "BBox_X1_px", "BBox_Y1_px", "BBox_X2_px", "BBox_Y2_px"]
    return pd.DataFrame(rows, columns=cols)


_COLOUR = {"normal": [96, 165, 250, 190], "dirty_soiled": [251, 191, 36, 200], "damaged": [239, 68, 68, 210],
           "unknown": [148, 163, 184, 190]}


def geojson_to_frames(geojson: Mapping[str, Any]) -> tuple:
    """GeoJSON inventory -> (cat_df in the module_b_view layout, polygon DataFrame for the map)."""
    cats, polys = [], []
    for f in geojson.get("features", []):
        p = f["properties"]
        sigma_cm = p.get("position_sigma_m")
        cats.append({
            "Catalog_ID": p["catalog_id"], "Track_ID": p.get("track_id"), "Class_Name": p["class_name"],
            "Panel_Condition": p.get("panel_condition"), "Object_Kind": p.get("object_kind"), "Severity": p.get("severity"),
            "Verification_State": p.get("verification_state"), "Confidence": p.get("confidence"),
            "Independent_Views": p.get("independent_views"), "Hits": p.get("hits"),
            "Estimated_Latitude": p["latitude"], "Estimated_Longitude": p["longitude"],
            "Width_m": p.get("width_m"), "Length_m": p.get("length_m"), "Area_m2": p.get("area_m2"),
            "First_Frame": p.get("first_frame"), "Last_Frame": p.get("last_frame"),
            # no surveyed ground truth in the real pipeline -> no true error; Module B's a-priori sigma is shown separately
            "Position_Error_cm": math.nan,
            "Position_Sigma_cm": None if sigma_cm is None else round(sigma_cm * 100.0, 1),
            "Matched_Truth_Target": p.get("label"),
            "A_Panel_IDs": ",".join(p.get("a_panel_id_candidates") or []),
        })
        ring = f["geometry"]["coordinates"][0]
        polys.append({
            "Catalog_ID": p["catalog_id"], "polygon": ring, "label": p.get("label"), "Class_Name": p["class_name"],
            "Severity": p.get("severity"), "Matched_Truth_Target": p.get("verification_state"),
            "First_Frame": p.get("first_frame"), "color": _COLOUR.get(p.get("panel_condition"), _COLOUR["unknown"]),
            "Panel_Condition": p.get("panel_condition"),
        })
    cat_cols = ["Catalog_ID", "Track_ID", "Class_Name", "Panel_Condition", "Object_Kind", "Severity", "Verification_State",
                "Confidence", "Independent_Views", "Hits", "Estimated_Latitude", "Estimated_Longitude", "Width_m",
                "Length_m", "Area_m2", "First_Frame", "Last_Frame", "Position_Error_cm", "Position_Sigma_cm",
                "Matched_Truth_Target", "A_Panel_IDs"]
    cat = pd.DataFrame(cats, columns=cat_cols).sort_values("Catalog_ID").reset_index(drop=True) if cats else pd.DataFrame(columns=cat_cols)
    poly = pd.DataFrame(polys, columns=["Catalog_ID", "polygon", "label", "Class_Name", "Severity", "Matched_Truth_Target",
                                        "First_Frame", "color", "Panel_Condition"])
    return cat, poly


def build_pipeline_data(*, source: str, packets: Sequence[Mapping[str, Any]], geojson: Mapping[str, Any],
                        geo_state: Mapping[str, Any], constraints: Mapping[str, Any], events: Sequence[Mapping[str, Any]],
                        summary: Mapping[str, Any], telemetry: pd.DataFrame, images: Optional[Dict[int, Any]] = None,
                        mission: Optional[Mapping[str, Any]] = None) -> PipelineData:
    cat, poly = geojson_to_frames(geojson)
    tel = telemetry.copy()
    missing = [c for c in TELEMETRY_COLUMNS if c not in tel.columns]
    if missing:
        raise ValueError(f"telemetry is missing columns {missing} required by Module C")
    tel = tel.sort_values("Frame_Index").reset_index(drop=True)
    size = (640, 640)
    if packets:
        size = (int(packets[0]["image"]["width"]), int(packets[0]["image"]["height"]))
    stats = (geo_state.get("statistics") or {}).get("processing") or {}
    warns = []
    if stats.get("rejected_invalid_packet"):
        warns.append(f"Module B rejected {stats['rejected_invalid_packet']} invalid packet(s)")
    pkt_list = list(packets)
    pkt_index = {int(p["frame_id"]): p for p in pkt_list if "frame_id" in p}
    return PipelineData(source=source, tel_df=tel, det_df=packets_to_det_df(pkt_list), cat_df=cat,
                        gt_df=pd.DataFrame({"Info": ["No surveyed ground truth exists for real data."]}),
                        polygons=poly, geo_state=dict(geo_state), constraints=dict(constraints), events=list(events),
                        summary=dict(summary), packets=pkt_list, image_size=size, images=images or {},
                        warnings=warns, mission=dict(mission or {}), geojson_raw=dict(geojson),
                        packet_by_frame=pkt_index)


def telemetry_from_poses(poses: Sequence[Mapping[str, float]], t0: Optional[float] = None) -> pd.DataFrame:
    """Module C table for live mode: the user-entered poses. True_* columns are NaN because nothing measures them."""
    t0 = poses[0]["timestamp"] if t0 is None else t0
    rows = []
    for i, p in enumerate(poses):
        rows.append({"Frame_Index": i, "Timestamp_s": p["timestamp"] - t0, "True_Lat": math.nan, "True_Lon": math.nan,
                     "True_Alt_AGL_m": math.nan, "Telemetry_Lat": p["latitude"], "Telemetry_Lon": p["longitude"],
                     "Telemetry_Alt_AGL_m": p["altitude_m"], "Drone_Yaw_deg": p["yaw"], "Drone_Pitch_deg": p["pitch"],
                     "Drone_Roll_deg": p["roll"], "Gimbal_Yaw_deg": p["gimbal_yaw"], "Gimbal_Pitch_deg": p["gimbal_pitch"],
                     "Gimbal_Roll_deg": p["gimbal_roll"]})
    return pd.DataFrame(rows, columns=TELEMETRY_COLUMNS)


def load_legacy_csv(folder: Path, telemetry_csv: Optional[Path] = None):
    """Legacy fallback: the four recorded/synthetic CSV tables. Returns (gt, tel, det, cat)."""
    gt = pd.read_csv(folder / LEGACY_FILES["ground_truth"])
    tel_path = Path(telemetry_csv) if telemetry_csv is not None else (folder / LEGACY_FILES["telemetry"])
    if not tel_path.is_file():
        tel_path = ROOT / "module_c" / "data" / LEGACY_FILES["telemetry"]
    tel = pd.read_csv(tel_path).sort_values("Frame_Index").reset_index(drop=True)
    det = pd.read_csv(folder / LEGACY_FILES["detections"]).sort_values(["Frame_Index", "Detection_Index"]).reset_index(drop=True)
    cat = pd.read_csv(folder / LEGACY_FILES["catalog"]).sort_values("Catalog_ID").reset_index(drop=True)
    return gt, tel, det, cat


def frame_packet(data: PipelineData, frame_idx: int) -> Optional[Dict[str, Any]]:
    if data.packet_by_frame:
        return data.packet_by_frame.get(int(frame_idx))
    return next((p for p in data.packets if int(p["frame_id"]) == int(frame_idx)), None)
