from __future__ import annotations

import csv
import importlib
import json
import math
import random
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass
class TelemetrySnapshot:
    frame_index: int = 0
    timestamp_s: float = 0.0
    lat: float | None = None
    lon: float | None = None
    alt_agl_m: float = 3.0
    yaw_deg: float = 0.0
    mode: str = "NOMINAL"


@dataclass
class GeoJSONZone:
    feature_id: str
    geometry_type: str
    properties: dict[str, Any]
    rings_lonlat: list[list[list[float]]]


@dataclass
class SimStepRecord:
    step: int
    pos_enu: tuple[float, float, float]
    latlon: tuple[float, float]
    mode: str
    matched_zone_ids: list[str]
    nearest_m: float | None
    orb_touching_ids: list[str]
    telemetry: TelemetrySnapshot


@dataclass
class SimRunResult:
    workshop_root: Path
    zones: list[GeoJSONZone]
    ref_lat: float | None
    ref_lon: float | None
    nominal_waypoints: list[tuple[float, float, float]]
    records: list[SimStepRecord]
    detour_history: list[Any]
    exported_files: dict[str, Path] = field(default_factory=dict)
    reached_final_waypoint: bool = False
    overpass_steps: int = 0
    blocked_steps: int = 0
    max_plan_ms: float = 0.0


def _log(level: str, msg: str) -> None:
    print(f"[{level}] {msg}")


def find_workshop_root(start_path: Path | None = None) -> Path:
    anchor = (start_path or Path(__file__)).resolve()
    search_starts = [anchor if anchor.is_dir() else anchor.parent, Path.cwd().resolve()]

    for base in search_starts:
        for candidate in (base, *base.parents):
            if (candidate / "module_b" / "module_b_edge.py").is_file():
                return candidate.resolve()

    return Path(__file__).resolve().parent.parent.resolve()


def _ensure_module_b_on_syspath(workshop_root: Path) -> None:
    for mod_dir in (
        workshop_root / "module_b",
        workshop_root / "module_c",
        workshop_root,
    ):
        if mod_dir.is_dir() and str(mod_dir) not in sys.path:
            sys.path.insert(0, str(mod_dir))


def _import_module_b_edge(workshop_root: Path | None = None):
    root = workshop_root or find_workshop_root()
    _ensure_module_b_on_syspath(root)
    return importlib.import_module("module_b_edge")


def check_module_b_edge(workshop_root: Path, module_name: str = "module_b_edge") -> None:
    _ensure_module_b_on_syspath(workshop_root)
    try:
        mod = importlib.import_module(module_name)
        _log("INFO", f"Imported '{module_name}' from {getattr(mod, '__file__', 'unknown')}")
    except Exception as exc:
        _log("WARN", f"Could not import '{module_name}': {exc}")


def restricted_zones_to_geojson_zones(
    restricted_zones: Sequence[Sequence[Sequence[float]]] | None,
) -> list[GeoJSONZone]:
    """Convert Plan Mission restricted zones ([lat, lon] rings) to GeoJSONZone ([lon, lat]) obstacles."""
    zones: list[GeoJSONZone] = []
    for idx, rz in enumerate(restricted_zones or []):
        if len(rz) < 3:
            continue
        ring_lonlat = [[float(pt[1]), float(pt[0])] for pt in rz]
        if ring_lonlat[0] != ring_lonlat[-1]:
            ring_lonlat.append(list(ring_lonlat[0]))
        zones.append(
            GeoJSONZone(
                feature_id=f"restricted_zone_{idx}",
                geometry_type="Polygon",
                properties={"source": "restricted_zone", "keepout_column": True},
                rings_lonlat=[ring_lonlat],
            )
        )
    return zones


def load_geojson_from_output(workshop_root: Path, relative_geojson: Path) -> list[GeoJSONZone]:
    target_path = (workshop_root / relative_geojson).resolve()
    if not target_path.exists() or not target_path.is_file():
        _log("ALERT", f"GeoJSON file NOT FOUND: {target_path}")
        return []

    _log("INFO", f"Reading GeoJSON file: {target_path}")
    try:
        raw = json.loads(target_path.read_text(encoding="utf-8"))
    except Exception as exc:
        _log("ERROR", f"Failed to parse GeoJSON file '{target_path}': {exc}")
        return []

    if not isinstance(raw, dict):
        _log("ERROR", "GeoJSON payload is not a JSON object.")
        return []

    raw_type = raw.get("type")
    if raw_type == "FeatureCollection":
        features = raw.get("features", [])
    elif raw_type == "Feature":
        features = [raw]
    else:
        _log("ALERT", f"Unsupported or missing GeoJSON root type: {raw_type!r}")
        return []

    zones: list[GeoJSONZone] = []
    for idx, feat in enumerate(features):
        if not isinstance(feat, dict):
            continue
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates")
        props = feat.get("properties") or {}
        feat_id = str(feat.get("id") or props.get("id") or props.get("name") or f"feature_{idx}")

        if not coords:
            continue

        if gtype == "Polygon":
            rings = [[[float(pt[0]), float(pt[1])] for pt in ring] for ring in coords]
            zones.append(GeoJSONZone(feat_id, gtype, props, rings))
        elif gtype == "MultiPolygon":
            for poly_idx, poly in enumerate(coords):
                rings = [[[float(pt[0]), float(pt[1])] for pt in ring] for ring in poly]
                zones.append(GeoJSONZone(f"{feat_id}_poly{poly_idx}", gtype, props, rings))

    if not zones:
        _log("ALERT", "GeoJSON loaded, but 0 valid Polygon/MultiPolygon features were parsed.")
    else:
        _log("INFO", f"Loaded {len(zones)} GeoJSON polygon zone(s).")
    return zones


@lru_cache(maxsize=64)
def _cached_local_frame(ref_lat: float, ref_lon: float):
    """Return module_b_edge.LocalFrame (WGS84 radii of curvature — sole geo source of truth)."""
    mod_b = _import_module_b_edge()
    return mod_b.LocalFrame(float(ref_lat), float(ref_lon))


def latlon_to_local_enu_m(lat: float, lon: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    north_m, east_m = _cached_local_frame(ref_lat, ref_lon).to_ne(float(lat), float(lon))
    return float(east_m), float(north_m)


def local_enu_m_to_latlon(east_m: float, north_m: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    lat, lon = _cached_local_frame(ref_lat, ref_lon).to_ll(float(north_m), float(east_m))
    return float(lat), float(lon)


def _point_in_ring_lonlat(lon: float, lat: float, ring: list[list[float]]) -> bool:
    if len(ring) < 3:
        return False
    inside = False
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i][0], ring[i][1]
        x2, y2 = ring[(i + 1) % n][0], ring[(i + 1) % n][1]
        dy = y2 - y1
        if abs(dy) <= 1e-12:
            dy = 1e-12
        if ((y1 > lat) != (y2 > lat)) and (lon < (x2 - x1) * (lat - y1) / dy + x1):
            inside = not inside
    return inside


def point_in_zone_lonlat(lon: float, lat: float, zone: GeoJSONZone) -> bool:
    if not zone.rings_lonlat:
        return False
    outer = zone.rings_lonlat[0]
    holes = zone.rings_lonlat[1:]
    if not _point_in_ring_lonlat(lon, lat, outer):
        return False
    return not any(_point_in_ring_lonlat(lon, lat, hole) for hole in holes)


def nearest_zone_distance_m(
    lat: float, lon: float, zones: list[GeoJSONZone]
) -> tuple[float | None, GeoJSONZone | None]:
    if not zones:
        return None, None

    best_dist = float("inf")
    best_zone: GeoJSONZone | None = None

    for zone in zones:
        for ring in zone.rings_lonlat:
            for pt in ring:
                z_lon, z_lat = pt[0], pt[1]
                dx, dy = latlon_to_local_enu_m(lat, lon, z_lat, z_lon)
                d = math.hypot(dx, dy)
                if d < best_dist:
                    best_dist = d
                    best_zone = zone

    return (None if math.isinf(best_dist) else best_dist), best_zone


def compute_zones_bbox_enu(
    zones: list[GeoJSONZone], ref_lat: float, ref_lon: float
) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for zone in zones:
        if not zone.rings_lonlat:
            continue
        for pt in zone.rings_lonlat[0]:
            ex, ny = latlon_to_local_enu_m(float(pt[1]), float(pt[0]), ref_lat, ref_lon)
            xs.append(ex)
            ys.append(ny)
    if not xs or not ys:
        return (-10.0, 10.0, -10.0, 10.0)
    return (min(xs), max(xs), min(ys), max(ys))


def build_through_obstacle_waypoints(
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
    margin_m: float = 25.0,
    pad_m: float = 4.0,
    drone_alt_m: float = 3.0,
) -> list[tuple[float, float, float]]:
    x_lo = min_x - pad_m
    x_hi = max_x + pad_m
    y_lo = min_y - pad_m
    y_hi = max_y + pad_m
    mid_x = 0.5 * (x_lo + x_hi)
    mid_y = 0.5 * (y_lo + y_hi)

    return [
        (x_hi, mid_y, drone_alt_m),
        (x_lo, mid_y, drone_alt_m),
        (mid_x, y_hi, drone_alt_m),
        (mid_x, y_lo, drone_alt_m),
    ]


def waypoints_from_planner_dicts(
    planner_wps: Sequence[Mapping[str, Any]],
    ref_lat: float,
    ref_lon: float,
    default_alt_m: float = 3.0,
) -> list[tuple[float, float, float]]:
    out: list[tuple[float, float, float]] = []
    for wp in planner_wps:
        if "lat" not in wp or "lon" not in wp:
            continue
        ex, ny = latlon_to_local_enu_m(float(wp["lat"]), float(wp["lon"]), ref_lat, ref_lon)
        alt = float(wp.get("altitude_m", wp.get("alt_m", default_alt_m)))
        out.append((ex, ny, alt))
    return out


def load_waypoints_from_mission_files(
    workshop_root: Path,
    ref_lat: float | None = None,
    ref_lon: float | None = None,
    default_alt_m: float = 3.0,
) -> tuple[list[tuple[float, float, float]], float | None, float | None, list[GeoJSONZone]]:
    """
    Load waypoints and restricted zones from the newest saved mission JSON
    in outputs/saved_missions/*.json or QGroundControl plan in outputs/*.plan.
    """
    saved_dir = workshop_root / "outputs" / "saved_missions"
    plan_files = (
        sorted(saved_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if saved_dir.is_dir()
        else []
    )
    qgc_files = sorted((workshop_root / "outputs").glob("*.plan"), key=lambda p: p.stat().st_mtime, reverse=True)

    raw_wps: list[dict[str, Any]] = []
    extra_zones: list[GeoJSONZone] = []
    source_desc: str | None = None

    if plan_files:
        source_desc = str(plan_files[0])
        try:
            data = json.loads(plan_files[0].read_text(encoding="utf-8"))
        except Exception as exc:
            _log("ERROR", f"Failed to read saved mission '{source_desc}': {exc}")
            data = {}
        raw_wps = list(data.get("waypoints") or [])
        for idx, rz in enumerate(data.get("restricted_zones") or []):
            if len(rz) >= 3:
                ring_lonlat = [[float(pt[1]), float(pt[0])] for pt in rz]
                extra_zones.append(
                    GeoJSONZone(
                        feature_id=f"restricted_zone_{idx + 1}",
                        geometry_type="Polygon",
                        properties={"source": "mission_planner_restricted_zone"},
                        rings_lonlat=[ring_lonlat],
                    )
                )
    elif qgc_files:
        source_desc = str(qgc_files[0])
        try:
            data = json.loads(qgc_files[0].read_text(encoding="utf-8"))
        except Exception as exc:
            _log("ERROR", f"Failed to read QGC plan '{source_desc}': {exc}")
            data = {}
        for item in (data.get("mission") or {}).get("items") or []:
            params = item.get("params") or []
            if len(params) >= 7 and params[4] is not None and params[5] is not None:
                raw_wps.append(
                    {
                        "lat": float(params[4]),
                        "lon": float(params[5]),
                        "altitude_m": float(params[6] if params[6] is not None else default_alt_m),
                    }
                )
        for idx, poly_obj in enumerate(((data.get("geoFence") or {}).get("polygons") or [])):
            if not poly_obj.get("inclusion", True) and len(poly_obj.get("polygon") or []) >= 3:
                ring_lonlat = [[float(pt[1]), float(pt[0])] for pt in poly_obj["polygon"]]
                extra_zones.append(
                    GeoJSONZone(
                        feature_id=f"geofence_excl_{idx + 1}",
                        geometry_type="Polygon",
                        properties={"source": "qgc_geofence"},
                        rings_lonlat=[ring_lonlat],
                    )
                )

    if not raw_wps:
        return [], ref_lat, ref_lon, extra_zones

    if ref_lat is None or ref_lon is None:
        ref_lat = float(raw_wps[0]["lat"])
        ref_lon = float(raw_wps[0]["lon"])
        _log("INFO", f"Using first mission waypoint as ENU origin: lat={ref_lat:.6f}, lon={ref_lon:.6f}")

    enu_wps = waypoints_from_planner_dicts(
        raw_wps, ref_lat=ref_lat, ref_lon=ref_lon, default_alt_m=default_alt_m
    )
    if source_desc and enu_wps:
        _log("INFO", f"Loaded {len(enu_wps)} mission waypoint(s) from {source_desc}")
    return enu_wps, ref_lat, ref_lon, extra_zones


def generate_cluttered_obstacle_zones(
    ref_lat: float,
    ref_lon: float,
    *,
    count: int = 30,
    seed: int = 42,
    corridor_len_m: float = 90.0,
    corridor_half_w_m: float = 20.0,
    min_size_m: float = 1.2,
    max_size_m: float = 3.0,
    keepout_column: bool = False,
) -> list[GeoJSONZone]:
    """Deterministically generate small random obstacle polygons scattered across a test corridor
    (starts at (0,0) -> (corridor_len_m, 0) in ENU), keeping clear of start/goal endpoints."""
    rng = random.Random(int(seed))
    zones: list[GeoJSONZone] = []
    for idx in range(int(count)):
        cx = rng.uniform(10.0, max(15.0, corridor_len_m - 10.0))
        cy = rng.uniform(-corridor_half_w_m, corridor_half_w_m)
        hw = 0.5 * rng.uniform(min_size_m, max_size_m)
        hl = 0.5 * rng.uniform(min_size_m, max_size_m)
        corners_enu = [
            (cx - hw, cy - hl),
            (cx + hw, cy - hl),
            (cx + hw, cy + hl),
            (cx - hw, cy + hl),
            (cx - hw, cy - hl),
        ]
        ring_lonlat: list[list[float]] = []
        for ex, ny in corners_enu:
            la, lo = local_enu_m_to_latlon(ex, ny, ref_lat, ref_lon)
            ring_lonlat.append([lo, la])
        zones.append(
            GeoJSONZone(
                feature_id=f"clutter_obs_{idx:02d}",
                geometry_type="Polygon",
                properties={"source": "clutter_demo", "keepout_column": bool(keepout_column)},
                rings_lonlat=[ring_lonlat],
            )
        )
    return zones


@dataclass
class MissionSimConfig:
    geojson_rel_path: Path = Path("outputs") / "module_b_inventory.geojson"
    obstacle_geojson_path: Path | None = None
    restricted_zones: list[list[list[float]]] = field(default_factory=list)
    extra_zones: list[GeoJSONZone] = field(default_factory=list)
    include_inventory_as_obstacles: bool = False
    origin_lat: float | None = None
    origin_lon: float | None = None
    obstacle_height_m: float = 5.0
    drone_alt_m: float = 12.0
    orb_radius_m: float = 3.0
    clearance_radius_m: float = 0.5
    grid_res_m: float = 0.75
    side_preference: int = 1
    step_m: float = 1.0
    max_steps: int = 1200
    export_outputs: bool = True
    planner_waypoints: list[dict[str, Any]] = field(default_factory=list)
    obstacles_3d: list[Any] = field(default_factory=list)
    envelope_3d: Any = None
    legs_xy_alt: list[tuple[float, float, float]] = field(
        default_factory=lambda: [
            (0.0, 120.0, 20.0),
            (119.9, 120.0, 20.0),
            (119.9, 120.0, 25.0),
        ]
    )


def export_sim_outputs(sim_result: SimRunResult, out_dir: Path | None = None) -> dict[str, Path]:
    target_dir = (out_dir or (sim_result.workshop_root / "outputs")).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    tel_csv_path = target_dir / "sim_3d_telemetry_per_frame.csv"
    fieldnames = [
        "Frame_Index",
        "Timestamp_s",
        "Telemetry_Lat",
        "Telemetry_Lon",
        "True_Lat",
        "True_Lon",
        "Telemetry_Alt_AGL_m",
        "True_Alt_AGL_m",
        "Drone_Yaw_deg",
        "Drone_Pitch_deg",
        "Drone_Roll_deg",
        "Gimbal_Yaw_deg",
        "Gimbal_Pitch_deg",
        "Gimbal_Roll_deg",
        "Mode",
        "Pos_X_m",
        "Pos_Y_m",
        "Nearest_Zone_m",
        "Orb_Touching_Count",
    ]

    with tel_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        prev_pos = None
        for rec in sim_result.records:
            px, py, pz = rec.pos_enu
            yaw_deg = 0.0
            if prev_pos is not None:
                dx, dy = px - prev_pos[0], py - prev_pos[1]
                if math.hypot(dx, dy) > 1e-6:
                    yaw_deg = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
            prev_pos = (px, py, pz)
            lat, lon = rec.latlon
            writer.writerow(
                {
                    "Frame_Index": rec.step,
                    "Timestamp_s": rec.telemetry.timestamp_s,
                    "Telemetry_Lat": f"{lat:.7f}",
                    "Telemetry_Lon": f"{lon:.7f}",
                    "True_Lat": f"{lat:.7f}",
                    "True_Lon": f"{lon:.7f}",
                    "Telemetry_Alt_AGL_m": f"{pz:.3f}",
                    "True_Alt_AGL_m": f"{pz:.3f}",
                    "Drone_Yaw_deg": f"{yaw_deg:.2f}",
                    "Drone_Pitch_deg": "0.00",
                    "Drone_Roll_deg": "0.00",
                    "Gimbal_Yaw_deg": f"{yaw_deg:.1f}",
                    "Gimbal_Pitch_deg": "-90.0",
                    "Gimbal_Roll_deg": "0.0",
                    "Mode": rec.mode,
                    "Pos_X_m": f"{px:.3f}",
                    "Pos_Y_m": f"{py:.3f}",
                    "Nearest_Zone_m": "" if rec.nearest_m is None else f"{rec.nearest_m:.3f}",
                    "Orb_Touching_Count": len(rec.orb_touching_ids),
                }
            )

    summary_path = target_dir / "sim_3d_detour_summary.json"
    obstacle_polys_enu: list[dict[str, Any]] = []
    if sim_result.ref_lat is not None and sim_result.ref_lon is not None:
        for z in sim_result.zones:
            if not z.rings_lonlat:
                continue
            pts_enu = [
                list(latlon_to_local_enu_m(float(pt[1]), float(pt[0]), sim_result.ref_lat, sim_result.ref_lon))
                for pt in z.rings_lonlat[0]
            ]
            obstacle_polys_enu.append(
                {
                    "id": z.feature_id,
                    "keepout_column": bool((z.properties or {}).get("keepout_column", False)),
                    "points_enu": [[round(p[0], 3), round(p[1], 3)] for p in pts_enu],
                }
            )
    summary_payload = {
        "ref_lat": sim_result.ref_lat,
        "ref_lon": sim_result.ref_lon,
        "nominal_waypoints": [list(w) for w in sim_result.nominal_waypoints],
        "total_steps": len(sim_result.records),
        "reached_final_waypoint": bool(sim_result.reached_final_waypoint),
        "overpass_steps": int(sim_result.overpass_steps),
        "blocked_steps": int(sim_result.blocked_steps),
        "max_plan_ms": round(float(sim_result.max_plan_ms), 3),
        "obstacle_count": len(sim_result.zones),
        "obstacles_enu": obstacle_polys_enu,
        "final_pos_enu": list(sim_result.records[-1].pos_enu) if sim_result.records else None,
        "detours": [
            {
                "obstacle_ids": getattr(d, "obstacle_ids", []),
                "side": getattr(d, "side", ""),
                "reason": getattr(d, "reason", ""),
                "plan_time_ms": round(float(getattr(d, "plan_time_ms", 0.0)), 3),
                "detour_waypoints": [list(w) for w in getattr(d, "detour_waypoints", [])],
                "rejoin_point": list(getattr(d, "rejoin_point", ())),
            }
            for d in sim_result.detour_history
        ],
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return {"telemetry_csv": tel_csv_path, "detour_summary_json": summary_path}


def run_sim_test(config: MissionSimConfig | None = None) -> SimRunResult:
    cfg = config or MissionSimConfig()
    _log("INFO", "Starting sim_test.py simulation brain with reactive_avoidance.py")

    workshop_root = find_workshop_root()
    _log("INFO", f"Resolved repository root: {workshop_root}")
    check_module_b_edge(workshop_root, "module_b_edge")

    # Obstacles: restricted no-fly zones + extra_zones + optional obstacle GeoJSON (+ optional demo inventory)
    zones: list[GeoJSONZone] = restricted_zones_to_geojson_zones(cfg.restricted_zones)
    if cfg.extra_zones:
        zones.extend(cfg.extra_zones)
    if cfg.obstacle_geojson_path is not None:
        zones.extend(load_geojson_from_output(workshop_root, Path(cfg.obstacle_geojson_path)))
    if cfg.include_inventory_as_obstacles:
        zones.extend(load_geojson_from_output(workshop_root, cfg.geojson_rel_path))

    ref_lat = cfg.origin_lat
    ref_lon = cfg.origin_lon
    if (ref_lat is None or ref_lon is None) and cfg.planner_waypoints:
        ref_lat = float(cfg.planner_waypoints[0]["lat"])
        ref_lon = float(cfg.planner_waypoints[0]["lon"])
        _log("INFO", f"Using first planner waypoint as ENU origin: lat={ref_lat:.6f}, lon={ref_lon:.6f}")

    from reactive_avoidance import LocalObstacleMap3D, ReactiveGeoJsonPlanner

    obs_map_3d = None
    if cfg.obstacles_3d:
        obs_map_3d = LocalObstacleMap3D()
        obs_map_3d.ingest_observations(cfg.obstacles_3d)

    extra_zones: list[GeoJSONZone] = []
    if cfg.planner_waypoints:
        if ref_lat is None or ref_lon is None:
            ref_lat = float(cfg.planner_waypoints[0]["lat"])
            ref_lon = float(cfg.planner_waypoints[0]["lon"])
        nominal_wps = waypoints_from_planner_dicts(
            cfg.planner_waypoints, ref_lat=ref_lat, ref_lon=ref_lon, default_alt_m=cfg.drone_alt_m
        )
    else:
        file_wps, ref_lat, ref_lon, extra_zones = load_waypoints_from_mission_files(
            workshop_root=workshop_root,
            ref_lat=ref_lat,
            ref_lon=ref_lon,
            default_alt_m=cfg.drone_alt_m,
        )
        if extra_zones:
            zones = zones + extra_zones

        if (ref_lat is None or ref_lon is None) and zones and zones[0].rings_lonlat[0]:
            ref_lon = zones[0].rings_lonlat[0][0][0]
            ref_lat = zones[0].rings_lonlat[0][0][1]
            _log("INFO", f"Using first obstacle vertex as local ENU origin: lat={ref_lat:.6f}, lon={ref_lon:.6f}")

        if len(file_wps) >= 2:
            nominal_wps = file_wps
        else:
            min_x, max_x, min_y, max_y = compute_zones_bbox_enu(zones, ref_lat or 0.0, ref_lon or 0.0)
            nominal_wps = build_through_obstacle_waypoints(
                min_x=min_x,
                max_x=max_x,
                min_y=min_y,
                max_y=max_y,
                margin_m=25.0,
                drone_alt_m=cfg.drone_alt_m,
            )

    if not zones:
        _log("INFO", "No obstacle or restricted zones supplied; simulation will fly nominal route cleanly.")

    if ref_lat is None or ref_lon is None:
        _log("ALERT", "Missing reference (lat, lon) origin.")
        return SimRunResult(
            workshop_root=workshop_root,
            zones=zones,
            ref_lat=None,
            ref_lon=None,
            nominal_waypoints=[],
            records=[],
            detour_history=[],
        )

    if len(nominal_wps) < 2:
        _log("ALERT", "Fewer than 2 nominal waypoints available.")
        return SimRunResult(
            workshop_root=workshop_root,
            zones=zones,
            ref_lat=ref_lat,
            ref_lon=ref_lon,
            nominal_waypoints=nominal_wps,
            records=[],
            detour_history=[],
        )

    max_wp_alt = max(w[2] for w in nominal_wps)
    has_keepout_column = any(z.properties.get("keepout_column") for z in zones) or cfg.include_inventory_as_obstacles
    effective_obs_h = max(float(cfg.obstacle_height_m), max_wp_alt + 2.0) if has_keepout_column else float(cfg.obstacle_height_m)

    planner = ReactiveGeoJsonPlanner(
        ref_lat=ref_lat,
        ref_lon=ref_lon,
        obstacle_height_m=effective_obs_h,
        orb_radius_m=cfg.orb_radius_m,
        safety_margin_m=cfg.clearance_radius_m,
        grid_res_m=cfg.grid_res_m,
        side_preference=cfg.side_preference,
        zones=zones,
        envelope_3d=cfg.envelope_3d,
        obstacle_map_3d=obs_map_3d,
    )

    _log(
        "INFO",
        f"Through-obstacle sim | obs_h={effective_obs_h:.1f}m | "
        f"wp_alt_range=({min(w[2] for w in nominal_wps):.1f}..{max_wp_alt:.1f}m) | "
        f"orb_keepout={(cfg.orb_radius_m + cfg.clearance_radius_m):.1f}m",
    )

    wp_idx = 1
    pos = nominal_wps[0]
    target = nominal_wps[wp_idx]
    records: list[SimStepRecord] = []

    q_lat0, q_lon0 = local_enu_m_to_latlon(pos[0], pos[1], ref_lat, ref_lon)
    hits0 = [z.feature_id for z in zones if point_in_zone_lonlat(q_lon0, q_lat0, z)]
    near0, _ = nearest_zone_distance_m(q_lat0, q_lon0, zones)
    init_orb = planner.scan_orb(pos)
    records.append(
        SimStepRecord(
            step=0,
            pos_enu=pos,
            latlon=(q_lat0, q_lon0),
            mode="START",
            matched_zone_ids=hits0,
            nearest_m=near0,
            orb_touching_ids=list(init_orb.touching_zone_ids),
            telemetry=TelemetrySnapshot(
                frame_index=0, timestamp_s=0.0, lat=q_lat0, lon=q_lon0, alt_agl_m=pos[2], mode="START"
            ),
        )
    )

    reached_final = False
    overpass_steps = 0
    blocked_steps = 0
    consec_blocked = 0

    for step in range(1, cfg.max_steps + 1):
        seg_start_pt = nominal_wps[wp_idx - 1]

        while wp_idx + 1 < len(nominal_wps):
            tx, ty, _ = target
            sx, sy, _ = seg_start_pt
            seg_dx, seg_dy = tx - sx, ty - sy
            rel_dx, rel_dy = pos[0] - tx, pos[1] - ty
            passed_target = (rel_dx * seg_dx + rel_dy * seg_dy) > 0.0 and math.dist(
                pos, nominal_wps[wp_idx + 1]
            ) < math.dist(pos, target)
            if math.dist(pos, target) <= cfg.step_m * 1.1 or passed_target:
                wp_idx += 1
                seg_start_pt = nominal_wps[wp_idx - 1]
                target = nominal_wps[wp_idx]
                planner._planned_wps.clear()
                planner._in_detour = False
                planner.active_detour = None
            else:
                break

        next_pos, mode, triggered, orb_state = planner.plan_step(
            pos=pos,
            nominal_target=target,
            step_m=cfg.step_m,
            seg_start=seg_start_pt,
        )

        if triggered is not None:
            _log(
                "ALERT",
                f"Step {step}: {triggered.reason} -> {mode} "
                f"wps={[(round(w[0], 1), round(w[1], 1)) for w in triggered.detour_waypoints[:4]]} "
                f"rejoin=({triggered.rejoin_point[0]:.1f}, {triggered.rejoin_point[1]:.1f})",
            )
        elif orb_state.is_touching:
            _log(
                "ALERT",
                f"Step {step}: LiDAR orb touching zones={orb_state.touching_zone_ids[:5]} -> {mode} "
                f"at ({next_pos[0]:.1f}, {next_pos[1]:.1f})",
            )

        pos = next_pos
        q_lat, q_lon = local_enu_m_to_latlon(pos[0], pos[1], ref_lat, ref_lon)
        hit_ids = [z.feature_id for z in zones if point_in_zone_lonlat(q_lon, q_lat, z)]
        nearest_m, _ = nearest_zone_distance_m(q_lat, q_lon, zones)

        tel = TelemetrySnapshot(
            frame_index=step,
            timestamp_s=float(step),
            lat=q_lat,
            lon=q_lon,
            alt_agl_m=pos[2],
            mode=mode,
        )
        records.append(
            SimStepRecord(
                step=step,
                pos_enu=pos,
                latlon=(q_lat, q_lon),
                mode=mode,
                matched_zone_ids=hit_ids,
                nearest_m=nearest_m,
                orb_touching_ids=list(orb_state.touching_zone_ids),
                telemetry=tel,
            )
        )

        if mode == "VERTICAL_OVERPASS":
            overpass_steps += 1
        if mode == "BLOCKED_NO_FLY":
            blocked_steps += 1
            consec_blocked += 1
        else:
            consec_blocked = 0

        if consec_blocked >= 5:
            _log("ALERT", f"Step {step}: Corridor sealed by no-fly zone; stopping simulation cleanly (BLOCKED_NO_FLY).")
            break

        if wp_idx == len(nominal_wps) - 1 and math.dist(pos, target) <= cfg.step_m * 1.1:
            reached_final = True
            _log(
                "INFO",
                f"Step {step}: Reached final waypoint at ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}m).",
            )
            break

    result = SimRunResult(
        workshop_root=workshop_root,
        zones=zones,
        ref_lat=ref_lat,
        ref_lon=ref_lon,
        nominal_waypoints=nominal_wps,
        records=records,
        detour_history=list(planner.detour_history),
        reached_final_waypoint=reached_final,
        overpass_steps=overpass_steps,
        blocked_steps=blocked_steps,
        max_plan_ms=float(planner.max_plan_ms),
    )
    if cfg.export_outputs:
        result.exported_files = export_sim_outputs(result)
        _log(
            "INFO",
            f"Exported simulation outputs -> {result.exported_files['telemetry_csv'].name}, "
            f"{result.exported_files['detour_summary_json'].name}",
        )
    return result


def run_module_c_simulation(
    mission: Mapping[str, Any] | None = None,
    waypoints: Sequence[Mapping[str, Any]] | None = None,
    *,
    restricted_zones: Sequence[Sequence[Sequence[float]]] | None = None,
    extra_zones: Sequence[GeoJSONZone] | None = None,
    ref_lat: float | None = None,
    ref_lon: float | None = None,
    geojson_rel_path: Path = Path("outputs") / "module_b_inventory.geojson",
    obstacle_geojson_path: Path | None = None,
    include_inventory_as_obstacles: bool = False,
    drone_alt_m: float | None = None,
    obstacle_height_m: float = 5.0,
    orb_radius_m: float = 3.0,
    clearance_radius_m: float = 0.5,
    step_m: float = 1.0,
    max_steps: int = 1200,
    export_outputs: bool = True,
    obstacles_3d: Sequence[Any] | None = None,
    envelope_3d: Any = None,
) -> dict[str, Any]:
    resolved_alt: float | None = float(drone_alt_m) if drone_alt_m is not None else None
    if resolved_alt is None and isinstance(mission, Mapping):
        survey = mission.get("survey") or {}
        alt_val = survey.get("altitude_m") if survey.get("altitude_m") is not None else survey.get("altitude_agl_m")
        if alt_val is not None:
            resolved_alt = float(alt_val)
    if resolved_alt is None:
        resolved_alt = 12.0

    cfg = MissionSimConfig(
        geojson_rel_path=Path(geojson_rel_path),
        obstacle_geojson_path=Path(obstacle_geojson_path) if obstacle_geojson_path is not None else None,
        restricted_zones=[[[float(p[0]), float(p[1])] for p in rz] for rz in (restricted_zones or []) if len(rz) >= 3],
        extra_zones=list(extra_zones or []),
        include_inventory_as_obstacles=bool(include_inventory_as_obstacles),
        origin_lat=ref_lat,
        origin_lon=ref_lon,
        obstacle_height_m=float(obstacle_height_m),
        drone_alt_m=resolved_alt,
        orb_radius_m=float(orb_radius_m),
        clearance_radius_m=float(clearance_radius_m),
        step_m=float(step_m),
        max_steps=int(max_steps),
        export_outputs=bool(export_outputs),
        planner_waypoints=[dict(w) for w in (waypoints or [])],
        obstacles_3d=list(obstacles_3d or []),
        envelope_3d=envelope_3d,
    )
    sim_res = run_sim_test(cfg)

    telemetry_rows: list[dict[str, Any]] = []
    prev_pos = None
    for rec in sim_res.records:
        px, py, pz = rec.pos_enu
        yaw_deg = 0.0
        if prev_pos is not None:
            dx, dy = px - prev_pos[0], py - prev_pos[1]
            if math.hypot(dx, dy) > 1e-6:
                yaw_deg = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
        prev_pos = (px, py, pz)
        lat, lon = rec.latlon
        telemetry_rows.append(
            {
                "Frame_Index": rec.step,
                "Timestamp_s": rec.telemetry.timestamp_s,
                "Telemetry_Lat": lat,
                "Telemetry_Lon": lon,
                "True_Lat": lat,
                "True_Lon": lon,
                "Telemetry_Alt_AGL_m": pz,
                "True_Alt_AGL_m": pz,
                "Drone_Yaw_deg": yaw_deg,
                "Drone_Pitch_deg": 0.0,
                "Drone_Roll_deg": 0.0,
                "Gimbal_Yaw_deg": yaw_deg,
                "Gimbal_Pitch_deg": -90.0,
                "Gimbal_Roll_deg": 0.0,
                "Mode": rec.mode,
                "Pos_X_m": px,
                "Pos_Y_m": py,
                "Nearest_Zone_m": rec.nearest_m,
                "Orb_Touching_Count": len(rec.orb_touching_ids),
            }
        )

    detour_waypoints_ll: list[list[float]] = []
    if sim_res.ref_lat is not None and sim_res.ref_lon is not None:
        for det in sim_res.detour_history:
            for wx, wy, _ in getattr(det, "detour_waypoints", []):
                dlat, dlon = local_enu_m_to_latlon(wx, wy, sim_res.ref_lat, sim_res.ref_lon)
                detour_waypoints_ll.append([round(dlat, 7), round(dlon, 7)])

    return {
        "ok": len(sim_res.records) > 0,
        "reached_final_waypoint": bool(sim_res.reached_final_waypoint),
        "overpass_steps": int(sim_res.overpass_steps),
        "blocked_steps": int(sim_res.blocked_steps),
        "max_plan_ms": float(sim_res.max_plan_ms),
        "sim_result": sim_res,
        "telemetry_rows": telemetry_rows,
        "detour_history": sim_res.detour_history,
        "detour_waypoints_ll": detour_waypoints_ll,
        "nominal_waypoints": sim_res.nominal_waypoints,
        "obstacle_count": len(sim_res.zones),
        "resolved_altitude_m": resolved_alt,
        "exported_files": sim_res.exported_files,
    }


def run_cluttered_obstacle_demo(
    *,
    count: int = 30,
    seed: int = 42,
    corridor_len_m: float = 95.0,
    drone_alt_m: float = 3.0,
    obstacle_height_m: float = 6.0,
    export_outputs: bool = True,
    obstacles_3d: Sequence[Any] | None = None,
    envelope_3d: Any = None,
) -> dict[str, Any]:
    """Run a reproducible cluttered small-obstacle stress demo (no rotation traps)."""
    ref_lat, ref_lon = 2.2000, 102.2500
    end_lat, end_lon = local_enu_m_to_latlon(corridor_len_m, 0.0, ref_lat, ref_lon)
    wps = [
        {"wp_index": 1, "lat": ref_lat, "lon": ref_lon, "altitude_m": drone_alt_m, "action": "TAKEOFF"},
        {"wp_index": 2, "lat": end_lat, "lon": end_lon, "altitude_m": drone_alt_m, "action": "RTH_LAND"},
    ]
    zones = generate_cluttered_obstacle_zones(
        ref_lat,
        ref_lon,
        count=count,
        seed=seed,
        corridor_len_m=corridor_len_m,
        corridor_half_w_m=18.0,
        keepout_column=False,
    )
    return run_module_c_simulation(
        mission={"mission_id": f"CLUTTER_DEMO_{count}", "survey": {"altitude_m": drone_alt_m}},
        waypoints=wps,
        extra_zones=zones,
        ref_lat=ref_lat,
        ref_lon=ref_lon,
        drone_alt_m=drone_alt_m,
        obstacle_height_m=obstacle_height_m,
        orb_radius_m=2.2,
        clearance_radius_m=0.5,
        step_m=1.0,
        max_steps=600,
        export_outputs=export_outputs,
    )


def run_thin_pole_gauntlet_demo(
    *,
    corridor_len_m: float = 60.0,
    drone_alt_m: float = 10.0,
    export_outputs: bool = False,
) -> dict[str, Any]:
    """
    Stress-test tall thin poles (0.08–0.12 m radius, 30–35 m tall, incl. one dead-center)
    and small unknown 3D obstacles using `SafetyEnvelope3D` + `LocalObstacleMap3D`.
    """
    from reactive_avoidance import Obstacle3D, SafetyEnvelope3D

    ref_lat, ref_lon = 2.2000, 102.2500
    end_lat, end_lon = local_enu_m_to_latlon(corridor_len_m, 0.0, ref_lat, ref_lon)
    wps = [
        {"wp_index": 1, "lat": ref_lat, "lon": ref_lon, "altitude_m": drone_alt_m, "action": "TAKEOFF"},
        {"wp_index": 2, "lat": end_lat, "lon": end_lon, "altitude_m": drone_alt_m, "action": "RTH_LAND"},
    ]
    obstacles = [
        # Dead-center tall ultra-thin utility pole (radius 8 cm, 35 m tall)
        Obstacle3D("tall_pole_center", "pole", 16.0, 0.0, 0.0, 35.0, radius_m=0.08, top_unknown=True, persistent=True, source="demo"),
        # Staggered tall thin poles
        Obstacle3D("tall_pole_left", "pole", 28.0, 1.4, 0.0, 30.0, radius_m=0.10, top_unknown=True, persistent=True, source="demo"),
        Obstacle3D("tall_pole_right", "pole", 38.0, -1.2, 0.0, 32.0, radius_m=0.09, top_unknown=True, persistent=True, source="demo"),
        # Small unknown floating / hanging debris obstacles right near flight altitude
        Obstacle3D("small_clutter_1", "point", 47.0, 0.3, drone_alt_m - 0.15, drone_alt_m + 0.15, radius_m=0.15, persistent=True, source="demo"),
        Obstacle3D("small_clutter_2", "point", 51.0, -0.4, drone_alt_m - 0.15, drone_alt_m + 0.15, radius_m=0.12, persistent=True, source="demo"),
    ]
    env = SafetyEnvelope3D(rx_base_m=1.2, ry_base_m=1.2, rz_up_m=0.6, rz_down_m=1.0, tall_pole_extra_xy_m=0.25)
    res = run_module_c_simulation(
        mission={"mission_id": "THIN_POLE_GAUNTLET", "survey": {"altitude_m": drone_alt_m}},
        waypoints=wps,
        ref_lat=ref_lat,
        ref_lon=ref_lon,
        drone_alt_m=drone_alt_m,
        orb_radius_m=1.2,
        clearance_radius_m=0.25,
        step_m=0.8,
        max_steps=400,
        export_outputs=export_outputs,
        obstacles_3d=obstacles,
        envelope_3d=env,
    )
    # Compute exact minimum surface clearance to every 3D pole/obstacle across the full flight
    min_clear_m = float("inf")
    max_dz_m = 0.0
    for rec in res["sim_result"].records:
        px, py, pz = rec.pos_enu
        max_dz_m = max(max_dz_m, abs(pz - drone_alt_m))
        for obs in obstacles:
            d_surf = obs.surface_distance_to((px, py, pz))
            if d_surf < min_clear_m:
                min_clear_m = d_surf
    res["min_3d_surface_clearance_m"] = round(min_clear_m, 3) if not math.isinf(min_clear_m) else None
    res["max_alt_deviation_m"] = round(max_dz_m, 3)
    res["obstacles_3d_count"] = len(obstacles)
    return res


if __name__ == "__main__":
    if "--scenario" in sys.argv:
        idx = sys.argv.index("--scenario")
        scen = sys.argv[idx + 1] if idx + 1 < len(sys.argv) else ""
        if scen == "thin_pole_gauntlet":
            out = run_thin_pole_gauntlet_demo(export_outputs=False)
            _log(
                "INFO",
                f"Thin-pole gauntlet complete | reached={out['reached_final_waypoint']} | "
                f"min_clearance={out['min_3d_surface_clearance_m']}m | "
                f"max_alt_dev={out['max_alt_deviation_m']}m | detours={len(out['detour_history'])} | "
                f"max_plan_ms={out['max_plan_ms']:.1f}ms",
            )
            sys.exit(0 if out["reached_final_waypoint"] else 1)
    run_sim_test(MissionSimConfig())