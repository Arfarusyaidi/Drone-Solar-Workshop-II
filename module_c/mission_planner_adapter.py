"""
mission_planner_adapter.py - Thin integration adapter for map-based Mission Planning & SQLite Persistence
=========================================================================================================
Bridges the interactive geographical map UI to the existing completed modules without duplicating
georeferencing, tracking, or AI inference:

  Map-drawn AOI [lat, lon] + Survey Parameters
      -> module_b/module_b_edge.py  (validate_mission, generate_mission_constraints, check_survey_plan, AOI, LocalFrame)
      -> Preview Lawnmower Waypoints derived strictly from Module B's line_spacing_m & AOI
      -> Restricted-zone waypoint AND route-segment intersection validation
      -> SQLite persistence (mission_db.py) + Module C-ready exports (mission_target.json, constraints, .plan)
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from xml.sax.saxutils import escape as _xml_escape

import mission_db as MDB
import module_a_pipeline as mod_a
import run_current_pipeline as rcp

ROOT = Path(__file__).resolve().parent.parent
MISSIONS_DIR = ROOT / "outputs" / "saved_missions"


def default_sites(telemetry_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    lat0, lon0 = 2.2000, 102.2500
    if telemetry_path and telemetry_path.is_file():
        try:
            rows = mod_a.load_telemetry(telemetry_path)
            lat0 = round(sum(r["Telemetry_Lat"] for r in rows) / len(rows), 6)
            lon0 = round(sum(r["Telemetry_Lon"] for r in rows) / len(rows), 6)
        except Exception:
            pass
    dlat, dlon = 0.00045, 0.00055
    return [
        {
            "name": "UTeM Solar Farm (Recorded Flight Site)",
            "lat": lat0,
            "lon": lon0,
            "zoom": 18,
            "default_boundary": [
                [round(lat0 - dlat, 7), round(lon0 - dlon, 7)],
                [round(lat0 - dlat, 7), round(lon0 + dlon, 7)],
                [round(lat0 + dlat, 7), round(lon0 + dlon, 7)],
                [round(lat0 + dlat, 7), round(lon0 - dlon, 7)],
            ],
            "note": "Primary site from recorded telemetry (2_drone_telemetry_per_frame.csv).",
        },
        {
            "name": "Melaka Utility PV Field (Demo Coordinates)",
            "lat": 2.3138,
            "lon": 102.3210,
            "zoom": 18,
            "default_boundary": [
                [2.31335, 102.32045],
                [2.31335, 102.32155],
                [2.31425, 102.32155],
                [2.31425, 102.32045],
            ],
            "note": "Secondary reference coordinates near UTeM Durian Tunggal campus.",
        },
    ]


def load_saved_sites(telemetry_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    base = default_sites(telemetry_path)
    seen = {s["name"] for s in base}
    for s in MDB.list_db_sites():
        if s.get("name") not in seen:
            base.append(s)
            seen.add(s["name"])
    return base


def save_site(
    name: str,
    lat: float,
    lon: float,
    boundary: Optional[List[List[float]]] = None,
    note: str = "Saved by engineer",
) -> List[Dict[str, Any]]:
    MDB.upsert_site(name, lat, lon, boundary=boundary, note=note)
    return MDB.list_db_sites()


def parse_coordinate_query(query: str, sites: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    q = (query or "").strip()
    if not q:
        return None
    m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)\s*$", q)
    if m:
        lat, lon = float(m.group(1)), float(m.group(2))
        if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
            return {"name": f"Coordinates ({lat:.5f}, {lon:.5f})", "lat": lat, "lon": lon, "zoom": 18}
    low = q.lower()
    for s in sites:
        if low in str(s.get("name", "")).lower():
            return dict(s)
    return None


def check_restricted_zones(
    waypoints: Sequence[Mapping[str, Any]],
    restricted_zones: Sequence[Sequence[Sequence[float]]],
) -> Dict[str, Any]:
    mod_b = mod_a.load_mod_b_module()
    if not waypoints or not restricted_zones:
        return {"ok": True, "waypoint_violations": [], "segment_violations": []}
    frame = mod_b.LocalFrame(float(waypoints[0]["lat"]), float(waypoints[0]["lon"]))
    wp_ne = [frame.to_ne(float(w["lat"]), float(w["lon"])) for w in waypoints]
    rz_polys_ne = [
        [frame.to_ne(float(p[0]), float(p[1])) for p in rz]
        for rz in restricted_zones
        if len(rz) >= 3
    ]
    if not rz_polys_ne:
        return {"ok": True, "waypoint_violations": [], "segment_violations": []}

    wp_bad: List[int] = []
    seg_bad: List[Tuple[int, int]] = []
    for idx, (n, e) in enumerate(wp_ne):
        if any(mod_b.point_in_polygon(n, e, poly) for poly in rz_polys_ne):
            wp_bad.append(idx + 1)

    for i in range(len(wp_ne) - 1):
        a, b = wp_ne[i], wp_ne[i + 1]
        mid = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
        crossed = False
        for poly in rz_polys_ne:
            if mod_b.point_in_polygon(mid[0], mid[1], poly):
                crossed = True
                break
            m = len(poly)
            for j in range(m):
                if mod_b._seg_intersect(a, b, poly[j], poly[(j + 1) % m]):
                    crossed = True
                    break
            if crossed:
                break
        if crossed:
            seg_bad.append((i + 1, i + 2))

    return {
        "ok": (not wp_bad) and (not seg_bad),
        "waypoint_violations": wp_bad,
        "segment_violations": seg_bad,
    }


def _clip_line_to_polygon_ne(
    poly_ne: Sequence[Tuple[float, float]],
    an: float,
    ae: float,
    cn: float,
    ce: float,
    c_val: float,
) -> List[Tuple[float, float]]:
    a_hits: List[float] = []
    n = len(poly_ne)
    for i in range(n):
        n1, e1 = poly_ne[i]
        n2, e2 = poly_ne[(i + 1) % n]
        c1 = n1 * cn + e1 * ce
        c2 = n2 * cn + e2 * ce
        if (c1 <= c_val < c2) or (c2 <= c_val < c1):
            t = (c_val - c1) / (c2 - c1)
            ni = n1 + t * (n2 - n1)
            ei = e1 + t * (e2 - e1)
            a_hits.append(ni * an + ei * ae)
    a_hits.sort()
    segments: List[Tuple[float, float]] = []
    for k in range(0, len(a_hits) - 1, 2):
        if a_hits[k + 1] - a_hits[k] > 0.25:
            segments.append((a_hits[k], a_hits[k + 1]))
    return segments


def run_avoidance_preview(
    mission: Mapping[str, Any],
    waypoints: Sequence[Mapping[str, Any]],
    *,
    restricted_zones: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    include_inventory_demo: bool = False,
    export_outputs: bool = True,
    max_steps: int = 1200,
) -> Dict[str, Any]:
    """Run Module C reactive 3D obstacle avoidance simulation on a planned route.
    Avoids drawn restricted no-fly zones by default; set `include_inventory_demo=True`
    to run a synthetic demo treating inventory polygons as obstacles."""
    mod_c_dir = ROOT / "module_c"
    if mod_c_dir.is_dir() and str(mod_c_dir) not in sys.path:
        sys.path.insert(0, str(mod_c_dir))
    try:
        import sim_test as st_sim

        if hasattr(st_sim, "run_module_c_simulation"):
            return st_sim.run_module_c_simulation(
                mission=mission,
                waypoints=waypoints,
                restricted_zones=restricted_zones,
                include_inventory_as_obstacles=bool(include_inventory_demo),
                max_steps=int(max_steps),
                export_outputs=bool(export_outputs),
            )
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": False, "error": "run_module_c_simulation not found"}


def generate_route_from_constraints(
    mission: Mapping[str, Any],
    restricted_zones: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    *,
    run_sim: bool = False,
    include_inventory_demo: bool = False,
) -> Dict[str, Any]:
    mod_b = mod_a.load_mod_b_module()
    plan_eval = rcp.evaluate_mission_plan(mission)
    if not plan_eval["valid"]:
        return {
            "ok": False,
            "errors": plan_eval["errors"],
            "warnings": plan_eval["warnings"],
            "constraints": None,
            "survey_check": None,
            "restricted_check": {"ok": True, "waypoint_violations": [], "segment_violations": []},
            "waypoints": [],
            "metrics": {},
            "mission": plan_eval["normalized_mission"],
        }

    norm = plan_eval["normalized_mission"]
    constraints = plan_eval["constraints"]
    sv = constraints["survey"]
    aoi = mod_b.AOI.from_mission(norm)
    frame = aoi.frame
    heading = aoi.heading_deg
    an, ae = mod_b.bearing_to_unit(heading)
    cn, ce = mod_b.bearing_to_unit(heading + 90.0)

    line_sp = max(0.5, float(sv["line_spacing_m"]))
    alt_m = round(float(sv["altitude_agl_m"]), 2)
    speed_mps = max(0.1, float(sv["configured_speed_mps"]))

    c_vals = [n * cn + e * ce for n, e in aoi.poly]
    c_min, c_max = min(c_vals), max(c_vals)
    span_c = c_max - c_min
    if span_c <= line_sp:
        sweep_cs = [0.5 * (c_min + c_max)]
    else:
        n_lines = max(1, int(math.ceil(span_c / line_sp)))
        step = span_c / n_lines
        sweep_cs = [c_min + (i + 0.5) * step for i in range(n_lines)]

    waypoints: List[Dict[str, Any]] = []
    for idx, cv in enumerate(sweep_cs):
        segs = _clip_line_to_polygon_ne(aoi.poly, an, ae, cn, ce, cv)
        if not segs:
            continue
        a_lo, a_hi = segs[0][0], segs[-1][1]
        ends = (a_lo, a_hi) if (idx % 2 == 0) else (a_hi, a_lo)
        for av in ends:
            n_m = av * an + cv * cn
            e_m = av * ae + cv * ce
            lat, lon = frame.to_ll(n_m, e_m)
            waypoints.append(
                {
                    "wp_index": len(waypoints) + 1,
                    "lat": round(lat, 7),
                    "lon": round(lon, 7),
                    "altitude_m": alt_m,
                    "action": "WAYPOINT",
                }
            )

    if waypoints:
        waypoints[0]["action"] = "TAKEOFF"
        if len(waypoints) > 1:
            waypoints[-1]["action"] = "RTH_LAND"

    rz_check = check_restricted_zones(waypoints, restricted_zones or [])
    warnings = list(plan_eval["warnings"])
    if not rz_check["ok"]:
        parts = []
        if rz_check["waypoint_violations"]:
            parts.append(f"waypoint(s) {rz_check['waypoint_violations']} fall inside a restricted zone")
        if rz_check["segment_violations"]:
            segs_txt = ", ".join(f"WP{a}→WP{b}" for a, b in rz_check["segment_violations"][:6])
            parts.append(f"route segment(s) {segs_txt} cross a restricted zone")
        warnings.append(
            {
                "level": "warning",
                "code": "restricted_zone_violation",
                "message": "; ".join(parts) + ". Edit waypoints or boundary before launching.",
            }
        )

    metrics = compute_waypoint_metrics(
        waypoints, aoi_area_m2=aoi.area_m2, speed_mps=speed_mps, constraints=constraints
    )
    sim_out = (
        run_avoidance_preview(
            norm,
            waypoints,
            restricted_zones=restricted_zones,
            include_inventory_demo=include_inventory_demo,
            export_outputs=True,
        )
        if run_sim
        else None
    )
    MDB.get_logger().info(
        "Generated route for mission '%s': %d waypoints, %.1f m2, rz_ok=%s",
        norm.get("mission_id"),
        len(waypoints),
        aoi.area_m2,
        rz_check["ok"],
    )
    return {
        "ok": True,
        "errors": [],
        "warnings": warnings,
        "constraints": constraints,
        "survey_check": plan_eval["survey_check"],
        "restricted_check": rz_check,
        "waypoints": waypoints,
        "metrics": metrics,
        "mission": norm,
        "aoi_polygon": aoi.polygon_ll(),
        "module_c_sim": sim_out,
    }


def compute_waypoint_metrics(
    waypoints: Sequence[Mapping[str, Any]],
    *,
    aoi_area_m2: float,
    speed_mps: float,
    constraints: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    mod_b = mod_a.load_mod_b_module()
    dist_m = 0.0
    if len(waypoints) >= 2:
        frame = mod_b.LocalFrame(float(waypoints[0]["lat"]), float(waypoints[0]["lon"]))
        pts = [frame.to_ne(float(w["lat"]), float(w["lon"])) for w in waypoints]
        for a, b in zip(pts, pts[1:]):
            dist_m += math.hypot(b[0] - a[0], b[1] - a[1])
    speed = max(0.1, float(speed_mps))
    sv = (constraints or {}).get("survey") or {}
    trig_sp = float(sv["trigger_spacing_m"]) if sv.get("trigger_spacing_m") is not None else None
    est_imgs = (
        max(len(waypoints), int(math.ceil(dist_m / trig_sp)) + 1)
        if (trig_sp and trig_sp > 0 and dist_m > 0)
        else (len(waypoints) if waypoints else None)
    )
    return {
        "survey_area_m2": round(float(aoi_area_m2), 1),
        "estimated_route_distance_m": round(dist_m, 1),
        "waypoint_count": len(waypoints),
        "estimated_duration_s": round(dist_m / speed, 1) if dist_m > 0 else 0.0,
        "estimated_image_count": est_imgs,
        "expected_coverage_pct": 100.0 if (waypoints and aoi_area_m2 > 0) else 0.0,
        "altitude_agl_m": round(float(waypoints[0]["altitude_m"]), 2)
        if waypoints
        else sv.get("altitude_agl_m"),
        "gsd_cm_px": round(float(sv["gsd_cm_px"]), 2) if sv.get("gsd_cm_px") is not None else None,
        "line_spacing_m": round(float(sv["line_spacing_m"]), 2)
        if sv.get("line_spacing_m") is not None
        else None,
        "trigger_spacing_m": round(trig_sp, 2) if trig_sp is not None else None,
        "speed_mps": round(speed, 2),
        "forward_overlap": sv.get("forward_overlap"),
        "side_overlap": sv.get("side_overlap"),
        "takeoff": [float(waypoints[0]["lat"]), float(waypoints[0]["lon"])] if waypoints else None,
        "rth": [float(waypoints[-1]["lat"]), float(waypoints[-1]["lon"])] if waypoints else None,
    }


def export_qgc_plan(
    mission_id: str,
    waypoints: Sequence[Mapping[str, Any]],
    speed_mps: float = 3.0,
    restricted_zones: Optional[Sequence[Sequence[Sequence[float]]]] = None,
) -> Dict[str, Any]:
    items = []
    for i, wp in enumerate(waypoints):
        cmd = 22 if i == 0 else (20 if wp.get("action") == "RTH_LAND" else 16)
        items.append(
            {
                "AMSLAltAboveTerrain": None,
                "Altitude": float(wp["altitude_m"]),
                "AltitudeMode": 1,
                "autoContinue": True,
                "command": cmd,
                "doJumpId": i + 1,
                "frame": 3,
                "params": [0, 0, 0, None, float(wp["lat"]), float(wp["lon"]), float(wp["altitude_m"])],
                "type": "SimpleItem",
            }
        )
    geo_polys = [
        {"inclusion": False, "polygon": [[float(p[0]), float(p[1])] for p in rz], "version": 1}
        for rz in (restricted_zones or [])
        if len(rz) >= 3
    ]
    home = (
        [float(waypoints[0]["lat"]), float(waypoints[0]["lon"]), float(waypoints[0]["altitude_m"])]
        if waypoints
        else [0, 0, 0]
    )
    return {
        "fileType": "Plan",
        "geoFence": {"circles": [], "polygons": geo_polys, "version": 2},
        "groundStation": "Solar Farm Mission Control (Module B Constraints -> Module C Export)",
        "mission": {
            "cruiseSpeed": float(speed_mps),
            "firmwareType": 12,
            "globalPlanAltitudeMode": 1,
            "hoverSpeed": float(speed_mps),
            "items": items,
            "plannedHomePosition": home,
            "vehicleType": 2,
            "version": 2,
        },
        "rallyPoints": {"points": [], "version": 2},
        "version": 1,
        "metadata": {"mission_id": mission_id, "exported_at": time.time()},
    }


def export_kml_plan(
    mission_id: str,
    waypoints: Sequence[Mapping[str, Any]],
    restricted_zones: Optional[Sequence[Sequence[Sequence[float]]]] = None,
) -> str:
    """Export waypoints & restricted no-fly zones as KML 2.2 (Autel Explorer, Parrot, Google Earth)."""
    mid = _xml_escape(str(mission_id or "MISSION_001"))
    coord_lines = [
        f"{float(wp['lon']):.7f},{float(wp['lat']):.7f},{float(wp.get('altitude_m', 20.0)):.2f}"
        for wp in waypoints
    ]
    placemarks: List[str] = []
    if coord_lines:
        placemarks.append(
            "    <Placemark>\n"
            f"      <name>{mid} Survey Route</name>\n"
            "      <Style><LineStyle><color>ffeb6325</color><width>3</width></LineStyle></Style>\n"
            "      <LineString><altitudeMode>relativeToGround</altitudeMode>\n"
            f"        <coordinates>{' '.join(coord_lines)}</coordinates>\n"
            "      </LineString>\n"
            "    </Placemark>"
        )
    for i, wp in enumerate(waypoints):
        act = _xml_escape(str(wp.get("action", "WAYPOINT")))
        placemarks.append(
            "    <Placemark>\n"
            f"      <name>WP{i + 1} ({act})</name>\n"
            "      <Point><altitudeMode>relativeToGround</altitudeMode>"
            f"<coordinates>{float(wp['lon']):.7f},{float(wp['lat']):.7f},{float(wp.get('altitude_m', 20.0)):.2f}</coordinates>"
            "</Point>\n"
            "    </Placemark>"
        )
    for idx, rz in enumerate(restricted_zones or []):
        if len(rz) < 3:
            continue
        ring = list(rz)
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        rz_coords = " ".join(f"{float(p[1]):.7f},{float(p[0]):.7f},0" for p in ring)
        placemarks.append(
            "    <Placemark>\n"
            f"      <name>Restricted Zone {idx + 1}</name>\n"
            "      <Style><PolyStyle><color>662626dc</color></PolyStyle><LineStyle><color>ff2626dc</color><width>2</width></LineStyle></Style>\n"
            "      <Polygon><outerBoundaryIs><LinearRing><coordinates>"
            f"{rz_coords}</coordinates></LinearRing></outerBoundaryIs></Polygon>\n"
            "    </Placemark>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n'
        "  <Document>\n"
        f"    <name>{mid}</name>\n"
        + "\n".join(placemarks)
        + "\n  </Document>\n</kml>\n"
    )


def export_waypoint_csv(
    waypoints: Sequence[Mapping[str, Any]],
    speed_mps: float = 3.0,
    gimbal_pitch_deg: float = -90.0,
) -> str:
    """Export waypoints in Litchi / generic CSV autopilot format."""
    buf = io.StringIO()
    cols = [
        "wp_index",
        "latitude",
        "longitude",
        "altitude(m)",
        "heading(deg)",
        "curvesize(m)",
        "rotationdir",
        "gimbalmode",
        "gimbalpitchangle",
        "speed(m/s)",
        "action",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for i, wp in enumerate(waypoints):
        writer.writerow(
            {
                "wp_index": i + 1,
                "latitude": f"{float(wp['lat']):.7f}",
                "longitude": f"{float(wp['lon']):.7f}",
                "altitude(m)": f"{float(wp.get('altitude_m', 20.0)):.2f}",
                "heading(deg)": "0",
                "curvesize(m)": "0.0",
                "rotationdir": "0",
                "gimbalmode": "2",
                "gimbalpitchangle": f"{float(gimbal_pitch_deg):.1f}",
                "speed(m/s)": f"{float(speed_mps):.2f}",
                "action": str(wp.get("action", "WAYPOINT")),
            }
        )
    return buf.getvalue()


def export_dji_wpml_kmz(
    mission_id: str,
    waypoints: Sequence[Mapping[str, Any]],
    speed_mps: float = 3.0,
    gimbal_pitch_deg: float = -90.0,
    drone_model: str = "M3E",
) -> bytes:
    """Export waypoints as a DJI Pilot 2 WPML 1.0.2 KMZ archive (`wpmz/template.kml` + `wpmz/waylines.wpml`)."""
    mid = _xml_escape(str(mission_id or "MISSION_001"))
    now_ms = int(time.time() * 1000)
    spd = max(0.5, min(15.0, float(speed_mps)))
    g_pitch = float(gimbal_pitch_deg)
    enum_map = {"M3E": (77, 0), "M3T": (77, 1), "M30T": (67, 1), "M350": (89, 0)}
    drone_enum, sub_enum = enum_map.get(str(drone_model).upper(), (77, 0))
    first_alt = float(waypoints[0].get("altitude_m", 20.0)) if waypoints else 20.0

    mission_cfg = (
        "    <wpml:missionConfig>\n"
        "      <wpml:flyToWaylineMode>safely</wpml:flyToWaylineMode>\n"
        "      <wpml:finishAction>goHome</wpml:finishAction>\n"
        "      <wpml:exitOnRCLost>executeLostAction</wpml:exitOnRCLost>\n"
        "      <wpml:executeRCLostAction>goBack</wpml:executeRCLostAction>\n"
        f"      <wpml:takeOffSecurityHeight>{max(15.0, first_alt):.1f}</wpml:takeOffSecurityHeight>\n"
        f"      <wpml:globalTransitionalSpeed>{spd:.2f}</wpml:globalTransitionalSpeed>\n"
        "      <wpml:droneInfo>\n"
        f"        <wpml:droneEnumValue>{drone_enum}</wpml:droneEnumValue>\n"
        f"        <wpml:droneSubEnumValue>{sub_enum}</wpml:droneSubEnumValue>\n"
        "      </wpml:droneInfo>\n"
        "    </wpml:missionConfig>\n"
    )

    pm_blocks: List[str] = []
    for i, wp in enumerate(waypoints):
        lat = float(wp["lat"])
        lon = float(wp["lon"])
        alt = float(wp.get("altitude_m", first_alt))
        pm_blocks.append(
            "      <Placemark>\n"
            f"        <Point><coordinates>{lon:.7f},{lat:.7f}</coordinates></Point>\n"
            f"        <wpml:index>{i}</wpml:index>\n"
            f"        <wpml:executeHeight>{alt:.2f}</wpml:executeHeight>\n"
            f"        <wpml:waypointSpeed>{spd:.2f}</wpml:waypointSpeed>\n"
            "        <wpml:waypointHeadingParam>\n"
            "          <wpml:waypointHeadingMode>followWayline</wpml:waypointHeadingMode>\n"
            "        </wpml:waypointHeadingParam>\n"
            "        <wpml:waypointTurnParam>\n"
            "          <wpml:waypointTurnMode>toPointAndStopWithDiscontinuityCurvature</wpml:waypointTurnMode>\n"
            "          <wpml:waypointTurnDampingDist>0</wpml:waypointTurnDampingDist>\n"
            "        </wpml:waypointTurnParam>\n"
            f"        <wpml:gimbalPitchAngle>{g_pitch:.1f}</wpml:gimbalPitchAngle>\n"
            "      </Placemark>"
        )

    waylines_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="http://www.dji.com/wpmz/1.0.2">\n'
        "  <Document>\n"
        f"    <wpml:author>Drone-Solar-Workshop-II</wpml:author>\n"
        f"    <wpml:createTime>{now_ms}</wpml:createTime>\n"
        f"    <wpml:updateTime>{now_ms}</wpml:updateTime>\n"
        + mission_cfg
        + "    <Folder>\n"
        "      <wpml:templateId>0</wpml:templateId>\n"
        "      <wpml:waylineId>0</wpml:waylineId>\n"
        "      <wpml:executeHeightMode>relativeToStartPoint</wpml:executeHeightMode>\n"
        f"      <wpml:autoFlightSpeed>{spd:.2f}</wpml:autoFlightSpeed>\n"
        + "\n".join(pm_blocks)
        + "\n    </Folder>\n"
        "  </Document>\n"
        "</kml>\n"
    )

    template_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="http://www.dji.com/wpmz/1.0.2">\n'
        "  <Document>\n"
        f"    <name>{mid}</name>\n"
        f"    <wpml:author>Drone-Solar-Workshop-II</wpml:author>\n"
        f"    <wpml:createTime>{now_ms}</wpml:createTime>\n"
        f"    <wpml:updateTime>{now_ms}</wpml:updateTime>\n"
        + mission_cfg
        + "    <Folder>\n"
        "      <wpml:templateType>waypoint</wpml:templateType>\n"
        "      <wpml:templateId>0</wpml:templateId>\n"
        "      <wpml:waylineCoordinateSysParam>\n"
        "        <wpml:coordinateMode>WGS84</wpml:coordinateMode>\n"
        "        <wpml:heightMode>relativeToStartPoint</wpml:heightMode>\n"
        "      </wpml:waylineCoordinateSysParam>\n"
        f"      <wpml:autoFlightSpeed>{spd:.2f}</wpml:autoFlightSpeed>\n"
        + "\n".join(pm_blocks)
        + "\n    </Folder>\n"
        "  </Document>\n"
        "</kml>\n"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("wpmz/template.kml", template_xml.encode("utf-8"))
        zf.writestr("wpmz/waylines.wpml", waylines_xml.encode("utf-8"))
    return buf.getvalue()


def save_mission_plan(
    plan: Mapping[str, Any],
    *,
    site_name: str = "",
    drone_id: str = "SCOUT_01",
    restricted_zones: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    status: str = "READY",
) -> Path:
    mission = plan.get("mission") or {}
    mid = (
        re.sub(r"[^A-Za-z0-9_.-]+", "_", str(mission.get("mission_id") or "MISSION_001")).strip("_")
        or "MISSION_001"
    )
    MDB.save_mission_record(
        mid,
        site_name=site_name or mid,
        drone_id=drone_id,
        status=status,
        aoi_polygon=plan.get("aoi_polygon") or [],
        restricted_zones=restricted_zones or [],
        mission=mission,
        constraints=plan.get("constraints"),
        waypoints=plan.get("waypoints") or [],
        metrics=plan.get("metrics") or {},
        event_note=f"Saved mission plan ({len(plan.get('waypoints') or [])} waypoints)",
    )
    MISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = MISSIONS_DIR / f"{mid}.json"
    path.write_text(
        json.dumps(
            {
                "mission_id": mid,
                "site_name": site_name or mid,
                "drone_id": drone_id,
                "status": status,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "mission": mission,
                "constraints": plan.get("constraints"),
                "waypoints": list(plan.get("waypoints") or []),
                "metrics": plan.get("metrics") or {},
                "aoi_polygon": plan.get("aoi_polygon") or [],
                "restricted_zones": list(restricted_zones or []),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def list_saved_missions() -> List[Dict[str, Any]]:
    return MDB.list_missions()


def load_finding_reviews(mission_id: str = "DEFAULT") -> Dict[str, str]:
    raw = MDB.get_finding_reviews(mission_id)
    return {k: v["review_status"] for k, v in raw.items()}


def save_finding_review(
    catalog_id: Any, status: str, *, mission_id: str = "DEFAULT", notes: str = ""
) -> Dict[str, str]:
    MDB.upsert_finding_review(catalog_id, status, mission_id=mission_id, notes=notes)
    return load_finding_reviews(mission_id)