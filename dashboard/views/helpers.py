"""Shared formatting, operational categorization, and map-target helpers (presentation only, zero coordinate maths)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

NORMAL_CLASSES = {"panel", "solar_panel", "normal", "clean"}
REVIEW_OPTIONS = ["Pending review", "Confirmed defect", "Maintenance scheduled", "False positive"]
FINDING_CATEGORIES = [
    "Normal panels",
    "Damaged panels",
    "Possible hotspots",
    "Electrical equipment",
    "Other anomalies",
]


def is_defect_class(class_name: Any, condition: Any = None) -> bool:
    c = str(condition or class_name or "").strip().lower()
    if any(k in c for k in ("damag", "dirty", "soil", "hot", "crack", "dust")):
        return True
    return str(class_name or "").strip().lower() not in NORMAL_CLASSES


def condition_label(row: Mapping[str, Any]) -> str:
    pc = row.get("Panel_Condition")
    if isinstance(pc, str) and pc.strip():
        mapping = {"normal": "Normal", "dirty_soiled": "Dirty or soiled", "damaged": "Damaged", "unknown": "Uncertain"}
        return mapping.get(pc.strip().lower(), pc)
    cn = str(row.get("Class_Name", "")).strip().lower()
    if cn in NORMAL_CLASSES:
        return "Normal"
    if "dirty" in cn or "soil" in cn:
        return "Dirty or soiled"
    if "damag" in cn or "hot" in cn:
        return "Damaged"
    return str(row.get("Class_Name", "Unknown"))


def finding_category(row: Mapping[str, Any]) -> str:
    """Classify a Module A/B detection into one of the 5 standard operator categories without fabricating thermal claims."""
    cn = str(row.get("Class_Name", "")).strip().lower()
    pc = str(row.get("Panel_Condition", "")).strip().lower()
    combined = f"{cn} {pc}".strip()

    if any(k in combined for k in ("hotspot", "hot_spot", "thermal")):
        return "Possible hotspots"
    if any(k in combined for k in ("inverter", "combiner", "transformer", "junction", "cable", "electrical", "substation")):
        return "Electrical equipment"
    if any(k in combined for k in ("damag", "crack", "shatter", "broken", "burn")):
        return "Damaged panels"
    if pc == "normal" or (not pc and cn in NORMAL_CLASSES):
        return "Normal panels"
    return "Other anomalies"


def build_frame_timestamp_map(tel_df: Optional[pd.DataFrame]) -> Dict[int, str]:
    """Build an O(1) Frame_Index -> formatted timestamp lookup dictionary in a single pass."""
    if tel_df is None or tel_df.empty or "Frame_Index" not in tel_df.columns or "Timestamp_s" not in tel_df.columns:
        return {}
    f_ser = pd.to_numeric(tel_df["Frame_Index"], errors="coerce")
    t_ser = pd.to_numeric(tel_df["Timestamp_s"], errors="coerce")
    out: Dict[int, str] = {}
    for fv, tv in zip(f_ser.tolist(), t_ser.tolist()):
        if pd.notna(fv) and pd.notna(tv):
            fi = int(fv)
            if fi not in out:
                out[fi] = f"t = {float(tv):.1f}s (Frame {fi})"
    return out


def frame_timestamp_str(tel_df: Optional[pd.DataFrame], frame_idx: Any) -> str:
    """Look up the actual recorded telemetry timestamp for a detection's frame index."""
    if tel_df is None or tel_df.empty or "Frame_Index" not in tel_df.columns or "Timestamp_s" not in tel_df.columns:
        return "Not available"
    fnum = pd.to_numeric(frame_idx, errors="coerce")
    if pd.isna(fnum):
        return "Not available"
    match = tel_df[pd.to_numeric(tel_df["Frame_Index"], errors="coerce") == int(fnum)]
    if match.empty:
        return "Not available"
    ts = pd.to_numeric(match.iloc[0]["Timestamp_s"], errors="coerce")
    if pd.isna(ts):
        return "Not available"
    return f"t = {float(ts):.1f}s (Frame {int(fnum)})"


def fmt_duration(seconds: float) -> str:
    s = max(0, int(round(float(seconds))))
    return f"{s // 60:02d}:{s % 60:02d}"


def build_map_targets(
    cat_df: pd.DataFrame,
    polygons: Optional[pd.DataFrame],
    *,
    frame_idx: Optional[int],
    real: bool,
    target_filter: str,
) -> List[Dict[str, Any]]:
    """Convert Module B catalog rows + GeoJSON polygon rings into map payload dicts (exact Module B coords)."""
    if cat_df is None or cat_df.empty:
        return []
    poly_lookup: Dict[str, List[List[float]]] = {}
    if polygons is not None and not polygons.empty:
        for r in polygons.itertuples():
            ring = getattr(r, "polygon", None)
            if isinstance(ring, (list, tuple)) and len(ring) >= 3:
                poly_lookup[str(r.Catalog_ID)] = [[float(p[1]), float(p[0])] for p in ring]

    out: List[Dict[str, Any]] = []
    for row in cat_df.to_dict("records"):
        lat = pd.to_numeric(row.get("Estimated_Latitude"), errors="coerce")
        lon = pd.to_numeric(row.get("Estimated_Longitude"), errors="coerce")
        if pd.isna(lat) or pd.isna(lon):
            continue
        if real and frame_idx is not None:
            ff = pd.to_numeric(row.get("First_Frame"), errors="coerce")
            if pd.notna(ff) and int(ff) > int(frame_idx):
                continue
        is_def = is_defect_class(row.get("Class_Name"), row.get("Panel_Condition"))
        if target_filter == "Defects & soiled only" and not is_def:
            continue
        if target_filter == "Normal panels only" and is_def:
            continue

        cid = row.get("Catalog_ID")
        w_m = pd.to_numeric(row.get("Width_m"), errors="coerce")
        l_m = pd.to_numeric(row.get("Length_m"), errors="coerce")
        size_txt = f"{float(w_m):.2f} × {float(l_m):.2f} m" if (pd.notna(w_m) and pd.notna(l_m)) else ""
        conf = pd.to_numeric(row.get("Confidence"), errors="coerce")
        sig = pd.to_numeric(row.get("Position_Sigma_cm"), errors="coerce")
        out.append(
            {
                "catalog_id": cid,
                "lat": float(lat),
                "lon": float(lon),
                "condition": condition_label(row),
                "class_name": str(row.get("Class_Name", "")),
                "verification": str(row.get("Verification_State") or ("simulated" if not real else "tentative")),
                "confidence": None if pd.isna(conf) else float(conf),
                "size_text": size_txt,
                "sigma_cm": None if pd.isna(sig) else float(sig),
                "polygon": poly_lookup.get(str(cid)),
            }
        )
    return out


def compute_ground_speed(tel_df: pd.DataFrame, row_pos: int) -> float:
    if len(tel_df) < 2 or row_pos <= 0:
        return 0.0
    a = tel_df.iloc[row_pos - 1]
    b = tel_df.iloc[row_pos]
    dt = float(b["Timestamp_s"]) - float(a["Timestamp_s"])
    if dt <= 1e-6:
        return 0.0
    lat1, lon1 = math.radians(float(a["Telemetry_Lat"])), math.radians(float(a["Telemetry_Lon"]))
    lat2, lon2 = math.radians(float(b["Telemetry_Lat"])), math.radians(float(b["Telemetry_Lon"]))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    dist = 2 * 6_371_000.0 * math.asin(min(1.0, math.sqrt(max(0.0, h))))
    return dist / dt
