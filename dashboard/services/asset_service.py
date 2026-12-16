"""
asset_service.py — Solar Farm Asset Intelligence, Coverage & Historical Recurrence Service
==========================================================================================
Pure read-only presentation & engineering-intelligence helpers connecting existing Module B
and Module D outputs without modifying any core module logic or inventing fake coordinates:

  * compute_coverage_footprints() — projects real camera ground-footprint polygons from recorded
    telemetry poses & mission intrinsics using Module B's DirectGeoreferencer.
  * load_inverter_inventory()     — loads Module D's 336 real SCADA Cluster/Inverter health rows.
  * tag_targets_with_blocks()     — assigns engineer-mapped SQLite Block / Inverter IDs to panels
    inside real site block polygons via ray-casting point-in-polygon (falls back honestly to
    Module B's spatial cluster ID or 'Unmapped').
  * resolve_original_image()      — finds raw RGB source photos when available on disk or in live
    session memory for side-by-side Original vs Annotated inspection review.
  * find_historical_recurrences() — matches WGS84 panel locations across historical SQLite reviews
    and archived dataset inventories within a configurable geodesic radius.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd
import streamlit as st

import mission_db as MDB
import module_b_edge as mod_b
import pipeline_adapter as PA

ROOT = Path(__file__).resolve().parent.parent.parent
INVERTER_CSV = ROOT / "module_d" / "data" / "inverter_health_summary.csv"


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    rlat1, rlon1 = math.radians(lat1), math.radians(lon1)
    rlat2, rlon2 = math.radians(lat2), math.radians(lon2)
    dlat, dlon = rlat2 - rlat1, rlon2 - rlon1
    h = math.sin(dlat * 0.5) ** 2 + math.cos(rlat1) * math.cos(rlat2) * (math.sin(dlon * 0.5) ** 2)
    return 2.0 * 6_371_000.0 * math.asin(min(1.0, math.sqrt(max(0.0, h))))


def _point_in_latlon_poly(lat: float, lon: float, poly: Sequence[Sequence[float]]) -> bool:
    """Ray-casting point-in-polygon check on WGS84 [lat, lon] ring."""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        yi, xi = float(poly[i][0]), float(poly[i][1])
        yj, xj = float(poly[j][0]), float(poly[j][1])
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


# --------------------------------------------------------------------------- #
# 1. Real Camera Ground-Footprint Inspection Coverage (read-only Module B math)
# --------------------------------------------------------------------------- #
def compute_coverage_footprints(
    tel_df: Optional[pd.DataFrame],
    mission: Optional[Mapping[str, Any]],
    *,
    max_polys: int = 75,
) -> List[List[List[float]]]:
    """Project real UAV camera ground footprints (WGS84 [[lat, lon], ...]) from telemetry + mission intrinsics."""
    if tel_df is None or tel_df.empty or not mission:
        return []
    try:
        norm = mod_b.normalize_mission(mission)
        cam = mod_b.camera_from_mission(norm)
        aoi = mod_b.AOI.from_mission(norm)
        georef = mod_b.DirectGeoreferencer(cam, aoi.frame)
    except Exception:
        return []

    n = len(tel_df)
    if n <= max_polys:
        sample_idxs = list(range(n))
    else:
        sample_idxs = [int(round(i * (n - 1) / (max_polys - 1))) for i in range(max_polys)]

    footprints: List[List[List[float]]] = []
    for idx in sample_idxs:
        r = tel_df.iloc[idx]
        try:
            lat = float(r["Telemetry_Lat"])
            lon = float(r["Telemetry_Lon"])
            alt = float(r["Telemetry_Alt_AGL_m"])
            if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(alt) and alt > 1.0):
                continue
            pose = mod_b.DronePose(
                latitude=lat,
                longitude=lon,
                altitude_m=alt,
                yaw=float(r.get("Drone_Yaw_deg", 0.0)),
                pitch=float(r.get("Drone_Pitch_deg", 0.0)),
                roll=float(r.get("Drone_Roll_deg", 0.0)),
                gimbal_yaw=float(r.get("Gimbal_Yaw_deg", 0.0)),
                gimbal_pitch=float(r.get("Gimbal_Pitch_deg", -90.0)),
                gimbal_roll=float(r.get("Gimbal_Roll_deg", 0.0)),
                timestamp=float(r.get("Timestamp_s", idx)),
            )
            g = georef.frame_geom(pose)
            fp_ne = georef.footprint_polygon(g, 0.05)
            if fp_ne and len(fp_ne) >= 3:
                ring_ll = [list(aoi.frame.to_ll(ne[0], ne[1])) for ne in fp_ne]
                footprints.append([[round(p[0], 7), round(p[1], 7)] for p in ring_ll])
        except Exception:
            continue
    return footprints


# --------------------------------------------------------------------------- #
# 2. Module D Real SCADA Inverter Inventory (336 inverters across 13 clusters)
# --------------------------------------------------------------------------- #
@st.cache_data(ttl="5m", max_entries=4, show_spinner=False)
def load_inverter_inventory() -> Dict[str, Any]:
    """Load real Module D SCADA inverter health records & cluster rollups (never invents GPS)."""
    if not INVERTER_CSV.is_file():
        return {"available": False, "raw_df": pd.DataFrame(), "cluster_df": pd.DataFrame(), "clusters": [], "inverters": []}
    try:
        df = pd.read_csv(INVERTER_CSV)
    except Exception:
        return {"available": False, "raw_df": pd.DataFrame(), "cluster_df": pd.DataFrame(), "clusters": [], "inverters": []}
    if df.empty or not {"Cluster", "Inverter"}.issubset(df.columns):
        return {"available": False, "raw_df": pd.DataFrame(), "cluster_df": pd.DataFrame(), "clusters": [], "inverters": []}

    df["Point_Anomaly_Count"] = pd.to_numeric(df.get("Point_Anomaly_Count"), errors="coerce").fillna(0).astype(int)
    df["Underperf_Days"] = pd.to_numeric(df.get("Underperf_Days"), errors="coerce").fillna(0).astype(int)

    rows = []
    for cl, grp in df.groupby("Cluster", sort=True):
        top = grp.sort_values(["Underperf_Days", "Point_Anomaly_Count"], ascending=False).iloc[0]
        rows.append({
            "Cluster": str(cl),
            "Inverters": int(len(grp)),
            "Inverters_With_Underperf": int((grp["Underperf_Days"] > 0).sum()),
            "Total_Underperf_Days": int(grp["Underperf_Days"].sum()),
            "Total_Point_Anomalies": int(grp["Point_Anomaly_Count"].sum()),
            "Top_Priority_Inverter": f"{top['Inverter']} ({int(top['Underperf_Days'])}d underperf)",
        })
    cluster_df = pd.DataFrame(rows).sort_values(["Total_Underperf_Days", "Total_Point_Anomalies"], ascending=False).reset_index(drop=True)
    clusters = sorted(df["Cluster"].astype(str).unique().tolist())
    inverters = sorted(df["Inverter"].astype(str).unique().tolist())
    return {
        "available": True,
        "raw_df": df,
        "cluster_df": cluster_df,
        "clusters": clusters,
        "inverters": inverters,
        "total_inverters": int(len(df)),
        "total_clusters": len(clusters),
        "underperf_inverters": int((df["Underperf_Days"] > 0).sum()),
    }


# --------------------------------------------------------------------------- #
# 3. Block / Inverter Tagging for Geolocated Panels
# --------------------------------------------------------------------------- #
def tag_targets_with_blocks(
    cat_df: pd.DataFrame,
    asset_blocks: Sequence[Mapping[str, Any]],
) -> Dict[str, Dict[str, str]]:
    """Map Catalog_ID -> {block_name, cluster_id, inverter_id, asset_group} using engineer-mapped block polygons."""
    out: Dict[str, Dict[str, str]] = {}
    if cat_df is None or cat_df.empty:
        return out
    valid_blocks = [b for b in (asset_blocks or []) if len(b.get("polygon") or []) >= 3]
    for r in cat_df[["Catalog_ID", "Estimated_Latitude", "Estimated_Longitude"]].to_dict("records"):
        cid = str(r["Catalog_ID"])
        lat = pd.to_numeric(r.get("Estimated_Latitude"), errors="coerce")
        lon = pd.to_numeric(r.get("Estimated_Longitude"), errors="coerce")
        matched = None
        if pd.notna(lat) and pd.notna(lon) and valid_blocks:
            la, lo = float(lat), float(lon)
            for blk in valid_blocks:
                if _point_in_latlon_poly(la, lo, blk["polygon"]):
                    matched = blk
                    break
        if matched:
            bname = str(matched.get("block_name") or "Mapped Block")
            cl_id = str(matched.get("cluster_id") or "")
            inv_id = str(matched.get("inverter_id") or "")
            grp_lbl = f"{bname}" + (f" · {inv_id}" if inv_id else (f" · {cl_id}" if cl_id else ""))
            out[cid] = {
                "block_name": bname,
                "cluster_id": cl_id,
                "inverter_id": inv_id,
                "asset_group": grp_lbl,
            }
        else:
            out[cid] = {
                "block_name": "Unmapped",
                "cluster_id": "",
                "inverter_id": "",
                "asset_group": "Unmapped block",
            }
    return out


# --------------------------------------------------------------------------- #
# 4. Side-by-Side Original RGB Source Image Evidence Resolver
# --------------------------------------------------------------------------- #
def resolve_original_image(
    *,
    frame_idx: int,
    image_id: Optional[str],
    live_images: Mapping[int, Any],
    active_out_dir: Optional[Path] = None,
) -> Tuple[Optional[Any], str]:
    """Locate original RGB image (numpy RGB array or PIL image) when archived on disk or in live session memory."""
    if live_images and frame_idx in live_images:
        return live_images[frame_idx], "Live uploaded RGB frame (session memory)"

    if active_out_dir is not None and image_id:
        raw_dir = Path(active_out_dir) / "raw_images"
        if raw_dir.is_dir():
            stem = str(image_id)
            # Strip leading frame prefix (e.g. "0012_hf_aidm-solar-park_0012_flip_h") and augmentation suffix
            candidates = [stem]
            if "_" in stem and stem.split("_", 1)[0].isdigit():
                candidates.append(stem.split("_", 1)[1])
            expanded: List[str] = []
            for c in candidates:
                expanded.append(c)
                for suf in ("_flip_h", "_flip_v", "_rot180"):
                    if c.endswith(suf):
                        expanded.append(c[: -len(suf)])
            exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
            for cand in expanded:
                for ext in exts:
                    p = raw_dir / f"{cand}{ext}"
                    if p.is_file():
                        try:
                            from PIL import Image
                            with Image.open(p) as im:
                                rgb = im.convert("RGB").copy()
                            return rgb, f"Archived source photo (`{p.name}`)"
                        except Exception:
                            return None, f"Could not decode source image `{p.name}`"

    return None, "Raw RGB photo not archived for this batch dataset (only Module A bounding boxes stored)."


# --------------------------------------------------------------------------- #
# 5. WGS84 Historical Inspection Recurrence Matcher
# --------------------------------------------------------------------------- #
@st.cache_data(ttl="60s", max_entries=8, show_spinner=False)
def _load_archived_geojson_points() -> List[Dict[str, Any]]:
    """Index georeferenced targets across all local pipeline profiles for fast recurrence lookup."""
    indexed: List[Dict[str, Any]] = []
    for prof in PA.list_output_profiles():
        pdir = Path(prof["path"])
        gj_path = pdir / "module_b_inventory.geojson"
        if not gj_path.is_file():
            continue
        try:
            gj = json.loads(gj_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        mid = str((gj.get("metadata") or {}).get("mission_id") or prof["id"])
        gen_ts = (gj.get("metadata") or {}).get("generated_at")
        date_txt = pd.to_datetime(gen_ts, unit="s").strftime("%Y-%m-%d %H:%M") if gen_ts else "Archived"
        for f in gj.get("features") or []:
            props = f.get("properties") or {}
            la, lo = props.get("latitude"), props.get("longitude")
            if la is None or lo is None:
                continue
            indexed.append({
                "mission_id": mid,
                "profile_id": prof["id"],
                "date": date_txt,
                "catalog_id": str(props.get("catalog_id", "")),
                "lat": float(la),
                "lon": float(lo),
                "condition": str(props.get("panel_condition") or props.get("class_name") or "unknown"),
                "verification": str(props.get("verification_state") or "n/a"),
                "source": "Archived inventory",
            })
    return indexed


def find_historical_recurrences(
    lat: Optional[float],
    lon: Optional[float],
    *,
    current_mission_id: str,
    radius_m: float = 1.5,
    db_path: Path = MDB.DB_PATH,
) -> List[Dict[str, Any]]:
    """Find prior inspection findings or archived detections within `radius_m` of (lat, lon)."""
    if lat is None or lon is None or not (math.isfinite(float(lat)) and math.isfinite(float(lon))):
        return []
    t_lat, t_lon = float(lat), float(lon)
    matches: List[Dict[str, Any]] = []
    seen_keys = set()

    # 1. Historical engineer-reviewed records persisted in SQLite
    for rev in MDB.list_all_finding_reviews(db_path=db_path):
        if str(rev.get("mission_id")) == str(current_mission_id):
            continue
        r_lat, r_lon = rev.get("target_lat"), rev.get("target_lon")
        if r_lat is None or r_lon is None:
            continue
        d = _haversine_m(t_lat, t_lon, float(r_lat), float(r_lon))
        if d <= radius_m:
            k = (str(rev["mission_id"]), str(rev["catalog_id"]))
            seen_keys.add(k)
            matches.append({
                "Mission": str(rev["mission_id"]),
                "Date": str(rev.get("updated_at") or "Unknown"),
                "Target": f"#{rev['catalog_id']}",
                "Condition": str(rev.get("condition_label") or "Reviewed"),
                "Severity": str(rev.get("engineering_severity") or "Not Assessed"),
                "Review Status": str(rev.get("review_status") or "Reviewed"),
                "Action": str(rev.get("maintenance_action") or "None"),
                "Distance (m)": round(d, 2),
                "Source": "SQLite review history",
            })

    # 2. Other archived GeoJSON inventories (different mission_id)
    for pt in _load_archived_geojson_points():
        if str(pt["mission_id"]) == str(current_mission_id):
            continue
        # Fast lat/lon bounding box pre-filter (~0.0001 deg ~ 11 m)
        if abs(pt["lat"] - t_lat) > 0.00015 or abs(pt["lon"] - t_lon) > 0.00015:
            continue
        d = _haversine_m(t_lat, t_lon, pt["lat"], pt["lon"])
        if d <= radius_m:
            k = (str(pt["mission_id"]), str(pt["catalog_id"]))
            if k in seen_keys:
                continue
            seen_keys.add(k)
            matches.append({
                "Mission": str(pt["mission_id"]),
                "Date": str(pt["date"]),
                "Target": f"#{pt['catalog_id']}",
                "Condition": str(pt["condition"]),
                "Severity": "Not Assessed",
                "Review Status": f"Detected ({pt['verification']})",
                "Action": "None",
                "Distance (m)": round(d, 2),
                "Source": f"Profile `{pt['profile_id']}`",
            })

    matches.sort(key=lambda x: (x["Distance (m)"], x["Date"]))
    return matches[:15]
