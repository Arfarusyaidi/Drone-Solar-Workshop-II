#!/usr/bin/env python3
"""
obstacle_perception_3d.py — Universal Hardware-Agnostic 3D Obstacle Perception Adapters
========================================================================================
Normalizes ANY obstacle sensor into class-agnostic 3D local-ENU obstacle observations
(`Obstacle3D`-compatible dicts) for `module_c/reactive_avoidance.py:LocalObstacleMap3D`.

Supported Hardware / Sensor Modalities
  1. Depth / RGB-D Cameras (Intel RealSense D435i, OAK-D, RDK X5 MIPI Stereo, ToF)
     - 3x3 valid-neighbor speckle gate (>= 2 neighbors) removes 1-px noise while preserving
       2-pixel-wide poles and wires.
     - Conservative 2nd-nearest order-statistic min-pooling (`np.partition(..., kth=1)`) —
       NEVER bilinear/area mean downsampling (which washes thin poles into background).
     - Upper-FOV truncation tagging (`top_clipped=True`) so tall poles are never climbed blindly.
     - Optional RGB Sobel vertical-edge + stereo invalid-hole thin-structure booster.
  2. 3D LiDAR & Point Clouds (Livox Mid-360, Ouster, Velodyne, Gazebo/SITL clouds)
     - Direct gravity-aligned BODY_FRD -> local ENU transform + ground-plane rejection.
  3. 2D LiDAR Laser Scans (RPLIDAR A1/S2, YDLIDAR, Hokuyo)
     - Preserves single-beam thin-pole returns with conservative angular-width inflation.
  4. Rangefinder / Ultrasonic / Radar Sector Rings & MAVLink OBSTACLE_DISTANCE
     - Arbitrary `(azimuth_deg, elevation_deg, range_m)` beams normalized to 3D ENU.
  5. Monocular RGB Camera + Relative/Metric Depth (Depth Anything V2 / MiDaS / BPU)
     - Automatic scale-uncertainty inflation (`+0.35 m` extra margin) for metric-less monocular cues.

Coordinate Conventions
  - Input sensor frame: `BODY_FRD` (`+X` forward, `+Y` right, `+Z` down) or camera optical
    (`+x` right, `+y` down, `+z` forward).
  - Output map frame: Local `ENU` (`+X` East, `+Y` North, `+Z` Up), matching
    `module_c/reactive_avoidance.py` and `module_c/sim_test.py`.
  - Drone yaw: NED compass degrees (`0°` = North / `+Y_enu`, `90°` = East / `+X_enu`, CW+).
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def _rotation_body_frd_to_enu(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """
    Return 3x3 rotation matrix mapping `BODY_FRD` (`+x` fwd, `+y` right, `+z` down)
    into gravity-aligned local `ENU` (`+E`, `+N`, `+U`).
    """
    r = math.radians(float(roll_deg))
    p = math.radians(float(pitch_deg))
    y = math.radians(float(yaw_deg))

    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)

    # Aerospace ZYX rotation: BODY_FRD -> World NED (N, E, D)
    r_frd_to_ned = np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )
    # NED (N, E, D) -> ENU (E, N, U)
    ned_to_enu = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    return ned_to_enu @ r_frd_to_ned


def body_frd_points_to_enu(
    pts_frd: np.ndarray,
    *,
    drone_pos_enu: Tuple[float, float, float],
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> np.ndarray:
    """Transform an `(N, 3)` array of `BODY_FRD` points into local `ENU` metres."""
    arr = np.asarray(pts_frd, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    arr = arr.reshape(-1, 3)
    rot = _rotation_body_frd_to_enu(roll_deg, pitch_deg, yaw_deg)
    origin = np.array([float(drone_pos_enu[0]), float(drone_pos_enu[1]), float(drone_pos_enu[2])], dtype=np.float64)
    return (arr @ rot.T) + origin


def _speckle_filter_depth(
    depth_m: np.ndarray,
    *,
    min_range_m: float,
    max_range_m: float,
    min_valid_neighbors: int = 2,
) -> np.ndarray:
    """
    3x3 valid-neighbor speckle gate (pure NumPy, no median blur that erases 2-px poles).
    A valid depth pixel survives iff at least `min_valid_neighbors` of its 8 neighbors are
    valid and within `0.45 m` depth consistency. Kills isolated 1-px flying pixels while
    preserving 2-pixel-wide poles and cables 100% intact.
    """
    d = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d >= float(min_range_m)) & (d <= float(max_range_m))
    if not np.any(valid):
        return np.full_like(d, np.nan, dtype=np.float32)

    h, w = d.shape
    padded_v = np.pad(valid, 1, mode="constant", constant_values=False)
    padded_d = np.pad(np.where(valid, d, 0.0), 1, mode="constant", constant_values=0.0)

    consistent_nbrs = np.zeros((h, w), dtype=np.int16)
    center_d = np.where(valid, d, 0.0)
    tol = np.maximum(0.35, 0.08 * center_d)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nv = padded_v[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            nd = padded_d[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            consistent_nbrs += (nv & (np.abs(nd - center_d) <= tol)).astype(np.int16)

    keep = valid & (consistent_nbrs >= int(min_valid_neighbors))
    return np.where(keep, d, np.nan).astype(np.float32)


def extract_from_depth_image(
    depth_m: np.ndarray,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    drone_pos_enu: Tuple[float, float, float],
    alt_agl_m: float,
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    tile_px: int = 4,
    min_range_m: float = 0.35,
    max_range_m: float = 12.0,
    ground_clearance_m: float = 0.35,
    base_point_radius_m: float = 0.08,
    rgb_bgr: Optional[np.ndarray] = None,
    source: str = "depth_rgbd",
    timestamp_s: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Universal Depth / RGB-D Adapter (RealSense D435i, OAK-D, MIPI Stereo, ToF).

    Uses 3x3 speckle filtering + **2nd-nearest order-statistic min-pooling** per tile
    (NEVER mean/bilinear downsampling) so thin poles spanning only 2 pixels at 5–10 m
    are guaranteed to survive into `LocalObstacleMap3D`.
    """
    ts = time.time() if timestamp_s is None else float(timestamp_s)
    d_clean = _speckle_filter_depth(depth_m, min_range_m=min_range_m, max_range_m=max_range_m, min_valid_neighbors=2)
    h, w = d_clean.shape
    t = max(2, int(tile_px))
    th, tw = h // t, w // t
    if th == 0 or tw == 0:
        return []

    crop = d_clean[: th * t, : tw * t]
    # Reshape to (th, tw, t*t) and replace NaN with +inf so order-statistic picks nearest valid depths
    blocks = crop.reshape(th, t, tw, t).transpose(0, 2, 1, 3).reshape(th, tw, t * t)
    valid_counts = np.sum(np.isfinite(blocks), axis=2)
    filled = np.where(np.isfinite(blocks), blocks, np.inf)

    # 2nd-nearest valid depth (kth=1) rejects single outliers while keeping >=2-px thin poles
    kth = 1 if (t * t) >= 2 else 0
    part = np.partition(filled, kth=kth, axis=2)
    tile_depth = part[:, :, kth]
    # Fall back to nearest valid if tile has >=2 valid pixels overall (already guaranteed by speckle gate)
    use_tile = (valid_counts >= 2) & np.isfinite(tile_depth) & (tile_depth <= max_range_m)

    # Locate the exact pixel inside each surviving tile that gave the conservative depth
    ys_idx, xs_idx = np.nonzero(use_tile)
    observations: List[Dict[str, Any]] = []

    if ys_idx.size > 0:
        z_cam = tile_depth[ys_idx, xs_idx].astype(np.float64)
        u_px = (xs_idx.astype(np.float64) + 0.5) * t
        v_px = (ys_idx.astype(np.float64) + 0.5) * t
        top_clipped = ys_idx <= 1  # Obstacle hits top edge of camera FOV -> may continue higher!

        # Camera optical (+x right, +y down, +z forward) -> BODY_FRD (+x forward, +y right, +z down)
        x_frd = z_cam
        y_frd = (u_px - float(cx)) * z_cam / max(1.0, float(fx))
        z_frd = (v_px - float(cy)) * z_cam / max(1.0, float(fy))
        pts_frd = np.stack([x_frd, y_frd, z_frd], axis=1)

        pts_enu = body_frd_points_to_enu(
            pts_frd,
            drone_pos_enu=drone_pos_enu,
            roll_deg=roll_deg,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
        )

        # Ground-plane rejection using drone's altitude AGL (rangefinder/EKF)
        ground_z_enu = float(drone_pos_enu[2]) - max(0.0, float(alt_agl_m))
        min_obs_z = ground_z_enu + float(ground_clearance_m)
        above_ground = pts_enu[:, 2] >= min_obs_z

        # Conservative pixel angular width radius scaled by depth
        px_rad = t / max(1.0, float(fx))
        for i in np.nonzero(above_ground)[0]:
            dist_m = float(z_cam[i])
            r_m = max(float(base_point_radius_m), 0.5 * dist_m * px_rad)
            observations.append(
                {
                    "kind": "point",
                    "x": float(pts_enu[i, 0]),
                    "y": float(pts_enu[i, 1]),
                    "z": float(pts_enu[i, 2]),
                    "radius_m": round(r_m, 3),
                    "top_clipped": bool(top_clipped[i]),
                    "source": source,
                    "timestamp_s": ts,
                }
            )

    # Optional RGB vertical-edge + stereo invalid-hole booster for sub-pixel wires/poles
    if rgb_bgr is not None and rgb_bgr.ndim == 3 and rgb_bgr.shape[:2] == depth_m.shape:
        observations.extend(
            _extract_rgb_edge_depth_hole_cues(
                rgb_bgr=rgb_bgr,
                raw_depth_m=depth_m,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                drone_pos_enu=drone_pos_enu,
                alt_agl_m=alt_agl_m,
                roll_deg=roll_deg,
                pitch_deg=pitch_deg,
                yaw_deg=yaw_deg,
                max_range_m=max_range_m,
                ground_clearance_m=ground_clearance_m,
                timestamp_s=ts,
            )
        )

    return observations


def _extract_rgb_edge_depth_hole_cues(
    *,
    rgb_bgr: np.ndarray,
    raw_depth_m: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    drone_pos_enu: Tuple[float, float, float],
    alt_agl_m: float,
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    max_range_m: float,
    ground_clearance_m: float,
    timestamp_s: float,
) -> List[Dict[str, Any]]:
    """
    Detect vertical high-contrast RGB edges coinciding with stereo invalid-depth holes
    flanked by distant background depth (common stereo failure mode on thin poles/wires).
    Emits conservative caution obstacle points along the vertical edge column.
    """
    gray = (0.114 * rgb_bgr[:, :, 0] + 0.587 * rgb_bgr[:, :, 1] + 0.299 * rgb_bgr[:, :, 2]).astype(np.float32)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    strong_vert_edge = gx > 32.0
    raw_d = np.asarray(raw_depth_m, dtype=np.float32)
    depth_hole = (~np.isfinite(raw_d)) | (raw_d <= 0.05)

    # Look for columns where strong vertical edges overlap invalid depth holes over >= 15% of frame height
    h, w = raw_d.shape
    overlap = strong_vert_edge & depth_hole
    col_hits = np.sum(overlap, axis=0)
    cand_cols = np.nonzero(col_hits >= max(12, int(0.15 * h)))[0]
    if cand_cols.size == 0:
        return []

    ground_z_enu = float(drone_pos_enu[2]) - max(0.0, float(alt_agl_m))
    min_obs_z = ground_z_enu + float(ground_clearance_m)
    out: List[Dict[str, Any]] = []
    # Subsample columns by 4 px to avoid flooding
    for col in cand_cols[::4]:
        # Check neighboring columns for distant background (> 6 m) to avoid mistaking sky/shadow for thin poles
        left_c = max(0, int(col) - 4)
        right_c = min(w - 1, int(col) + 4)
        flank = np.concatenate([raw_d[:, left_c], raw_d[:, right_c]])
        valid_flank = flank[np.isfinite(flank) & (flank > 0.35)]
        if valid_flank.size < 8:
            continue
        bg_med = float(np.median(valid_flank))
        if bg_med < 5.0:
            continue
        # Conservative caution distance = min(bg_med * 0.45, max_range_m * 0.5, 4.5 m)
        caution_d = min(4.5, bg_med * 0.45, max_range_m * 0.5)
        rows = np.nonzero(overlap[:, col])[0]
        top_clipped = int(rows[0]) <= 6
        for r_idx in rows[:: max(4, len(rows) // 6)]:
            y_frd = (float(col) - float(cx)) * caution_d / max(1.0, float(fx))
            z_frd = (float(r_idx) - float(cy)) * caution_d / max(1.0, float(fy))
            pt_enu = body_frd_points_to_enu(
                np.array([[caution_d, y_frd, z_frd]], dtype=np.float64),
                drone_pos_enu=drone_pos_enu,
                roll_deg=roll_deg,
                pitch_deg=pitch_deg,
                yaw_deg=yaw_deg,
            )[0]
            if pt_enu[2] >= min_obs_z:
                out.append(
                    {
                        "kind": "point",
                        "x": float(pt_enu[0]),
                        "y": float(pt_enu[1]),
                        "z": float(pt_enu[2]),
                        "radius_m": 0.20,
                        "top_clipped": top_clipped,
                        "source": "rgb_edge_hole_caution",
                        "timestamp_s": timestamp_s,
                    }
                )
    return out


def extract_from_pointcloud_3d(
    points_frd: np.ndarray,
    *,
    drone_pos_enu: Tuple[float, float, float],
    alt_agl_m: float,
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    min_range_m: float = 0.25,
    max_range_m: float = 15.0,
    ground_clearance_m: float = 0.35,
    point_radius_m: float = 0.06,
    source: str = "lidar_3d",
    timestamp_s: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Universal 3D LiDAR / Point-Cloud Adapter (Livox Mid-360, Ouster, Velodyne, Gazebo/SITL).
    Preserves every raw point above ground with zero coarse-voxel averaging.
    """
    ts = time.time() if timestamp_s is None else float(timestamp_s)
    arr = np.asarray(points_frd, dtype=np.float64)
    if arr.size == 0:
        return []
    arr = arr.reshape(-1, 3)
    finite = np.all(np.isfinite(arr), axis=1)
    arr = arr[finite]
    if arr.shape[0] == 0:
        return []
    dists = np.linalg.norm(arr, axis=1)
    keep_r = (dists >= float(min_range_m)) & (dists <= float(max_range_m))
    arr = arr[keep_r]
    if arr.shape[0] == 0:
        return []

    pts_enu = body_frd_points_to_enu(
        arr,
        drone_pos_enu=drone_pos_enu,
        roll_deg=roll_deg,
        pitch_deg=pitch_deg,
        yaw_deg=yaw_deg,
    )
    ground_z_enu = float(drone_pos_enu[2]) - max(0.0, float(alt_agl_m))
    above = pts_enu[:, 2] >= (ground_z_enu + float(ground_clearance_m))
    pts_enu = pts_enu[above]

    return [
        {
            "kind": "point",
            "x": float(p[0]),
            "y": float(p[1]),
            "z": float(p[2]),
            "radius_m": float(point_radius_m),
            "top_clipped": False,
            "source": source,
            "timestamp_s": ts,
        }
        for p in pts_enu
    ]


def extract_from_2d_laserscan(
    angles_rad: Sequence[float],
    ranges_m: Sequence[float],
    *,
    drone_pos_enu: Tuple[float, float, float],
    alt_agl_m: float,
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    min_range_m: float = 0.20,
    max_range_m: float = 15.0,
    beam_divergence_rad: float = 0.0175,  # ~1 deg
    assume_tall_vertical: bool = True,
    source: str = "lidar_2d",
    timestamp_s: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Universal 2D LiDAR Adapter (RPLIDAR A1/S2, YDLIDAR, Hokuyo).
    Angle `0 rad` = forward (`+X_frd`), positive clockwise (`+Y_frd` right).
    Preserves single-beam thin-pole returns with zero angular averaging; optionally
    marks 2D hits with `top_clipped=True` because a 2D planar scanner cannot see above its plane.
    """
    ts = time.time() if timestamp_s is None else float(timestamp_s)
    ang = np.asarray(angles_rad, dtype=np.float64)
    rng = np.asarray(ranges_m, dtype=np.float64)
    n = min(ang.size, rng.size)
    if n == 0:
        return []
    ang, rng = ang[:n], rng[:n]
    valid = np.isfinite(ang) & np.isfinite(rng) & (rng >= float(min_range_m)) & (rng <= float(max_range_m))
    if not np.any(valid):
        return []
    ang, rng = ang[valid], rng[valid]

    pts_frd = np.stack([rng * np.cos(ang), rng * np.sin(ang), np.zeros_like(rng)], axis=1)
    pts_enu = body_frd_points_to_enu(
        pts_frd,
        drone_pos_enu=drone_pos_enu,
        roll_deg=roll_deg,
        pitch_deg=pitch_deg,
        yaw_deg=yaw_deg,
    )
    ground_z_enu = float(drone_pos_enu[2]) - max(0.0, float(alt_agl_m))
    min_obs_z = ground_z_enu + 0.25

    out: List[Dict[str, Any]] = []
    for i in range(pts_enu.shape[0]):
        if pts_enu[i, 2] < min_obs_z:
            continue
        r_m = max(0.08, 0.5 * float(rng[i]) * float(beam_divergence_rad))
        out.append(
            {
                "kind": "point",
                "x": float(pts_enu[i, 0]),
                "y": float(pts_enu[i, 1]),
                "z": float(pts_enu[i, 2]),
                "radius_m": round(r_m, 3),
                "top_clipped": bool(assume_tall_vertical),
                "source": source,
                "timestamp_s": ts,
            }
        )
    return out


def extract_from_range_sectors(
    beams: Sequence[Tuple[float, float, float]],
    *,
    drone_pos_enu: Tuple[float, float, float],
    alt_agl_m: float,
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    min_range_m: float = 0.20,
    max_range_m: float = 15.0,
    beam_half_angle_deg: float = 2.0,
    source: str = "range_ring",
    timestamp_s: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Universal Rangefinder / Ultrasonic / mmWave Radar / MAVLink Proximity Adapter.
    `beams`: sequence of `(azimuth_deg_cw_from_fwd, elevation_deg_up, range_m)`.
    """
    ts = time.time() if timestamp_s is None else float(timestamp_s)
    pts_frd_list: List[List[float]] = []
    radii: List[float] = []
    tan_half = math.tan(math.radians(max(0.5, float(beam_half_angle_deg))))

    for az_deg, el_deg, r_m in beams or []:
        if not (math.isfinite(az_deg) and math.isfinite(el_deg) and math.isfinite(r_m)):
            continue
        if r_m < min_range_m or r_m > max_range_m:
            continue
        az = math.radians(float(az_deg))
        el = math.radians(float(el_deg))
        c_el = math.cos(el)
        xf = r_m * c_el * math.cos(az)
        yr = r_m * c_el * math.sin(az)
        zd = -r_m * math.sin(el)  # FRD +z is down
        pts_frd_list.append([xf, yr, zd])
        radii.append(max(0.10, r_m * tan_half))

    if not pts_frd_list:
        return []

    pts_enu = body_frd_points_to_enu(
        np.array(pts_frd_list, dtype=np.float64),
        drone_pos_enu=drone_pos_enu,
        roll_deg=roll_deg,
        pitch_deg=pitch_deg,
        yaw_deg=yaw_deg,
    )
    ground_z_enu = float(drone_pos_enu[2]) - max(0.0, float(alt_agl_m))
    out: List[Dict[str, Any]] = []
    for i in range(pts_enu.shape[0]):
        if pts_enu[i, 2] < ground_z_enu + 0.25:
            continue
        out.append(
            {
                "kind": "point",
                "x": float(pts_enu[i, 0]),
                "y": float(pts_enu[i, 1]),
                "z": float(pts_enu[i, 2]),
                "radius_m": round(radii[i], 3),
                "top_clipped": False,
                "source": source,
                "timestamp_s": ts,
            }
        )
    return out


def extract_from_monocular_depth(
    depth_est_m: np.ndarray,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    drone_pos_enu: Tuple[float, float, float],
    alt_agl_m: float,
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    scale_uncertainty_margin_m: float = 0.35,
    tile_px: int = 8,
    min_range_m: float = 0.40,
    max_range_m: float = 10.0,
    rgb_bgr: Optional[np.ndarray] = None,
    timestamp_s: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Universal Single-RGB Monocular Depth Adapter (e.g., Depth Anything V2 / MiDaS ONNX/BPU).
    Adds automatic `scale_uncertainty_margin_m` (+0.35 m default) to every obstacle radius
    to stay conservative when no metric stereo/LiDAR sensor is attached.
    """
    obs = extract_from_depth_image(
        depth_est_m,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        drone_pos_enu=drone_pos_enu,
        alt_agl_m=alt_agl_m,
        roll_deg=roll_deg,
        pitch_deg=pitch_deg,
        yaw_deg=yaw_deg,
        tile_px=tile_px,
        min_range_m=min_range_m,
        max_range_m=max_range_m,
        base_point_radius_m=0.10 + max(0.0, float(scale_uncertainty_margin_m)),
        rgb_bgr=rgb_bgr,
        source="monocular_rgb_depth",
        timestamp_s=timestamp_s,
    )
    return obs


class UniversalObstacleIngestor:
    """
    Hardware-agnostic multi-sensor fusion helper feeding any combination of sensors
    into a `LocalObstacleMap3D` instance.
    """

    def __init__(self, obstacle_map: Any) -> None:
        self.obstacle_map = obstacle_map

    def ingest_depth(self, depth_m: np.ndarray, **kwargs: Any) -> int:
        obs = extract_from_depth_image(depth_m, **kwargs)
        return int(self.obstacle_map.ingest_observations(obs, now_ts=kwargs.get("timestamp_s")))

    def ingest_pointcloud_3d(self, points_frd: np.ndarray, **kwargs: Any) -> int:
        obs = extract_from_pointcloud_3d(points_frd, **kwargs)
        return int(self.obstacle_map.ingest_observations(obs, now_ts=kwargs.get("timestamp_s")))

    def ingest_2d_laserscan(self, angles_rad: Sequence[float], ranges_m: Sequence[float], **kwargs: Any) -> int:
        obs = extract_from_2d_laserscan(angles_rad, ranges_m, **kwargs)
        return int(self.obstacle_map.ingest_observations(obs, now_ts=kwargs.get("timestamp_s")))

    def ingest_range_sectors(self, beams: Sequence[Tuple[float, float, float]], **kwargs: Any) -> int:
        obs = extract_from_range_sectors(beams, **kwargs)
        return int(self.obstacle_map.ingest_observations(obs, now_ts=kwargs.get("timestamp_s")))

    def ingest_monocular_depth(self, depth_est_m: np.ndarray, **kwargs: Any) -> int:
        obs = extract_from_monocular_depth(depth_est_m, **kwargs)
        return int(self.obstacle_map.ingest_observations(obs, now_ts=kwargs.get("timestamp_s")))
