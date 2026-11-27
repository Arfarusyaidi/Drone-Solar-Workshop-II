#!/usr/bin/env python3
"""
MODULE B - Video Tracking and Dimensional Map Projection
=========================================================
Autonomous drone solar-farm inspection system (UTeM Final Year Project).

Inputs  (per video frame)
    * Module A detections : [x1, y1, x2, y2, confidence, class_id, class_name]
    * Drone telemetry     : lat, lon, altitude_AGL, drone yaw/pitch/roll,
                            gimbal yaw/pitch/roll (all angles in DEGREES), timestamp

Outputs
    * Persistent tracks with stable IDs (compensated for camera ego-motion)
    * Metric size (width, length in metres) of every panel / defect
    * WGS84 latitude / longitude of every target (direct georeferencing)
    * Spatially de-duplicated master catalog of unique physical objects
    * GeoJSON inventory

Direct georeferencing chain (all implemented in pure Python, ZYX Euler)
    1. d_cam  = normalize(K^-1 [u v 1]^T)                    (camera frame)
    2. d_body = R_gimbal  d_cam,   R_gimbal   = Rz(g_yaw) Ry(g_pitch) Rx(g_roll)
    3. d_NED  = R_attitude d_body, R_attitude = Rz(yaw)   Ry(pitch)   Rx(roll)
    4. t = altitude / d_NED_z  (only if d_NED_z > 1e-6)  ->  North = t d_x, East = t d_y
    5. lat = lat0 + North/R * 180/pi ;  lon = lon0 + East/(R cos(lat0)) * 180/pi

CONVENTION NOTE (important - read once)
    The camera frame is +X right, +Y down, +Z forward (optical axis), but the
    body / NED frames are X-forward, Y-right, Z-down. Applying R_gimbal directly
    to a +Z-forward vector would make a gimbal pitch of 0 deg look straight down.
    To keep real telemetry conventions (gimbal pitch 0 = horizon, -90 = nadir)
    a fixed camera->body axis permutation C is applied between step 1 and 2:

        body_x = cam_z (forward),  body_y = cam_x (right),  body_z = cam_y (down)

    Set `camera_axis_remap=False` on DirectGeoreferencer to get the literal
    "R_gimbal * d_cam" behaviour (then 0/0/0 angles mean "camera looks down").

    Gimbal angles are treated as RELATIVE to the airframe by default. DJI-style
    telemetry often reports gimbal yaw in the world frame; set
    `gimbal_yaw_is_absolute=True` in that case.

Dependencies: Python 3.10+ standard library only. If NumPy + SciPy happen to be
installed, SciPy's Hungarian solver is used automatically for track association
(pure-Python fallback otherwise).
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import html as _html_mod
import json
import logging
import math
import random
import sys
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

__all__ = [
    "CameraIntrinsics", "DronePose", "Detection", "DirectGeoreferencer",
    "TrackState", "TrackerConfig", "Track", "ModuleB_Tracker", "TrackedTarget",
    "SpatialDeduplicator", "ModuleB_Engine", "TargetDestination",
    "haversine_m", "validate_geojson_file",
    "AgentAction", "AgenticSupervisor",
]

logger = logging.getLogger("module_b")

# --------------------------------------------------------------------------- #
# Constants & type aliases
# --------------------------------------------------------------------------- #
EARTH_RADIUS_M: float = 6_371_000.0
MIN_DOWN_COMPONENT: float = 1e-6          # ray must point at least this far downward
_BIG_COST: float = 1e6                    # "forbidden pairing" cost (finite for SciPy)

Vec3 = Tuple[float, float, float]
Mat3 = Tuple[Vec3, Vec3, Vec3]
BBox = Tuple[float, float, float, float]  # x1, y1, x2, y2 (pixels)
LatLon = Tuple[float, float]

# Optional acceleration hook (never required).
try:  # pragma: no cover - depends on environment
    # pyrefly: ignore[missing-import]
    import numpy as _np
    # pyrefly: ignore[missing-import]
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except Exception:  # noqa: BLE001
    _np = None
    _scipy_lsa = None


# --------------------------------------------------------------------------- #
# Pure-Python linear algebra helpers (3x3 only)
# --------------------------------------------------------------------------- #
def _mat_mul(a: Mat3, b: Mat3) -> Mat3:
    return tuple(  # type: ignore[return-value]
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def _mat_vec(m: Mat3, v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _transpose(m: Mat3) -> Mat3:
    return tuple(tuple(m[j][i] for j in range(3)) for i in range(3))  # type: ignore[return-value]


def _normalize(v: Vec3) -> Optional[Vec3]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < 1e-15 or not math.isfinite(n):
        return None
    return (v[0] / n, v[1] / n, v[2] / n)


def rot_x(a: float) -> Mat3:
    """Right-handed rotation about X by `a` radians (roll)."""
    c, s = math.cos(a), math.sin(a)
    return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))


def rot_y(a: float) -> Mat3:
    """Right-handed rotation about Y by `a` radians (pitch)."""
    c, s = math.cos(a), math.sin(a)
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def rot_z(a: float) -> Mat3:
    """Right-handed rotation about Z by `a` radians (yaw)."""
    c, s = math.cos(a), math.sin(a)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def euler_zyx(yaw_deg: float, pitch_deg: float, roll_deg: float) -> Mat3:
    """R = Rz(yaw) * Ry(pitch) * Rx(roll), angles in degrees."""
    return _mat_mul(
        _mat_mul(rot_z(math.radians(yaw_deg)), rot_y(math.radians(pitch_deg))),
        rot_x(math.radians(roll_deg)),
    )


def _median(values: Sequence[float]) -> float:
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


# --------------------------------------------------------------------------- #
# Geodesy helpers
# --------------------------------------------------------------------------- #
def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float,
                radius_m: float = EARTH_RADIUS_M) -> float:
    """Great-circle distance in metres between two WGS84 points (degrees)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2.0) ** 2
    return 2.0 * radius_m * math.asin(min(1.0, math.sqrt(a)))


# --------------------------------------------------------------------------- #
# Optional-accelerated assignment solver (Hungarian / Kuhn-Munkres)
# --------------------------------------------------------------------------- #
def _hungarian(cost: List[List[float]]) -> List[int]:
    """Min-cost assignment for an n x m matrix with n <= m. Returns col per row."""
    n, m = len(cost), len(cost[0])
    inf = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], inf, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assign = [-1] * n
    for j in range(1, m + 1):
        if p[j]:
            assign[p[j] - 1] = j - 1
    return assign


def solve_assignment(cost: List[List[float]]) -> List[Tuple[int, int]]:
    """Optimal (row, col) pairs minimising total cost (rectangular allowed)."""
    if not cost or not cost[0]:
        return []
    if _scipy_lsa is not None and _np is not None:  # pragma: no cover
        rows, cols = _scipy_lsa(_np.asarray(cost, dtype=float))
        return [(int(r), int(c)) for r, c in zip(rows, cols)]
    n, m = len(cost), len(cost[0])
    if n <= m:
        return [(i, j) for i, j in enumerate(_hungarian(cost)) if j >= 0]
    transposed = [[cost[i][j] for i in range(n)] for j in range(m)]
    return [(i, j) for j, i in enumerate(_hungarian(transposed)) if i >= 0]


# --------------------------------------------------------------------------- #
# 1. CameraIntrinsics
# --------------------------------------------------------------------------- #
@dataclass
class CameraIntrinsics:
    """Pinhole camera defined by physical lens/sensor parameters.

    fx = (f_mm / sensor_w_mm) * image_w,   fy = (f_mm / sensor_h_mm) * image_h
    The principal point defaults to the image centre.
    """

    focal_length_mm: float
    sensor_width_mm: float
    sensor_height_mm: float
    image_w: int
    image_h: int
    cx: float = math.nan
    cy: float = math.nan

    def __post_init__(self) -> None:
        for name in ("focal_length_mm", "sensor_width_mm", "sensor_height_mm", "image_w", "image_h"):
            val = getattr(self, name)
            if not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"CameraIntrinsics.{name} must be a positive finite number, got {val!r}")
        if math.isnan(self.cx):
            self.cx = self.image_w / 2.0
        if math.isnan(self.cy):
            self.cy = self.image_h / 2.0

    # -- derived quantities ------------------------------------------------- #
    @property
    def fx(self) -> float:
        return (self.focal_length_mm / self.sensor_width_mm) * self.image_w

    @property
    def fy(self) -> float:
        return (self.focal_length_mm / self.sensor_height_mm) * self.image_h

    @property
    def K(self) -> Mat3:
        """Camera matrix [[fx,0,cx],[0,fy,cy],[0,0,1]]."""
        return ((self.fx, 0.0, self.cx), (0.0, self.fy, self.cy), (0.0, 0.0, 1.0))

    @property
    def K_inv(self) -> Mat3:
        """Closed-form inverse of K (upper-triangular, so no general inversion needed)."""
        fx, fy = self.fx, self.fy
        return ((1.0 / fx, 0.0, -self.cx / fx), (0.0, 1.0 / fy, -self.cy / fy), (0.0, 0.0, 1.0))

    def gsd_nadir(self, altitude_m: float) -> float:
        """Nadir GSD [m/px] = (alt * sensor_w) / (f * image_w)."""
        return (altitude_m * self.sensor_width_mm) / (self.focal_length_mm * self.image_w)

    def gsd_nadir_xy(self, altitude_m: float) -> Tuple[float, float]:
        """Nadir GSD along image X and Y axes [m/px]."""
        return (
            (altitude_m * self.sensor_width_mm) / (self.focal_length_mm * self.image_w),
            (altitude_m * self.sensor_height_mm) / (self.focal_length_mm * self.image_h),
        )

    # -- geometry ----------------------------------------------------------- #
    def pixel_to_camera_ray(self, u: float, v: float) -> Vec3:
        """d_cam = normalize(K^-1 [u v 1]^T)  (+X right, +Y down, +Z forward)."""
        ray = _mat_vec(self.K_inv, (u, v, 1.0))
        out = _normalize(ray)
        # K_inv * [u,v,1] always has z = 1, so normalisation cannot fail for finite input.
        return out if out is not None else (0.0, 0.0, 1.0)

    def camera_to_pixel(self, p_cam: Vec3) -> Optional[Tuple[float, float]]:
        """Project a camera-frame point to pixels (None if behind the camera)."""
        if p_cam[2] <= 1e-9:
            return None
        return (self.fx * p_cam[0] / p_cam[2] + self.cx, self.fy * p_cam[1] / p_cam[2] + self.cy)

    # -- persistence -------------------------------------------------------- #
    def to_dict(self) -> Dict[str, Any]:
        return {
            "focal_length_mm": self.focal_length_mm, "sensor_width_mm": self.sensor_width_mm,
            "sensor_height_mm": self.sensor_height_mm, "image_w": self.image_w,
            "image_h": self.image_h, "cx": self.cx, "cy": self.cy,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CameraIntrinsics":
        allowed = ("focal_length_mm", "sensor_width_mm", "sensor_height_mm", "image_w", "image_h", "cx", "cy")
        return cls(**{k: data[k] for k in allowed if k in data})

    def to_json(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "CameraIntrinsics":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- #
# 2. DronePose
# --------------------------------------------------------------------------- #
@dataclass
class DronePose:
    """Per-frame telemetry (Module C stream). ALL ANGLES IN DEGREES. altitude_m is AGL."""

    latitude: float
    longitude: float
    altitude_m: float
    yaw: float = 0.0            # heading, 0 = North, +clockwise (East = 90)
    pitch: float = 0.0          # +nose up
    roll: float = 0.0           # +right wing down
    gimbal_yaw: float = 0.0
    gimbal_pitch: float = -90.0  # 0 = horizon, -90 = nadir
    gimbal_roll: float = 0.0
    timestamp: float = 0.0
    battery_pct: Optional[float] = None
    flight_status: str = "active"

    def is_valid(self) -> bool:
        vals = (self.latitude, self.longitude, self.altitude_m, self.yaw, self.pitch, self.roll,
                self.gimbal_yaw, self.gimbal_pitch, self.gimbal_roll)
        return (all(math.isfinite(x) for x in vals) and self.altitude_m > 0.0
                and -90.0 <= self.latitude <= 90.0 and -180.0 <= self.longitude <= 180.0)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DronePose":
        """Build a DronePose from a Module C telemetry dict."""
        return cls(
            latitude=float(data.get("latitude", data.get("lat", 0.0))),
            longitude=float(data.get("longitude", data.get("lon", 0.0))),
            altitude_m=float(data.get("altitude_m", data.get("altitude", data.get("alt", 0.0)))),
            yaw=float(data.get("yaw", 0.0)),
            pitch=float(data.get("pitch", 0.0)),
            roll=float(data.get("roll", 0.0)),
            gimbal_yaw=float(data.get("gimbal_yaw", 0.0)),
            gimbal_pitch=float(data.get("gimbal_pitch", -90.0)),
            gimbal_roll=float(data.get("gimbal_roll", 0.0)),
            timestamp=float(data.get("timestamp", 0.0)),
            battery_pct=float(data["battery_pct"]) if data.get("battery_pct") is not None else None,
            flight_status=str(data.get("flight_status", "active")),
        )


# --------------------------------------------------------------------------- #
# Detection (Module A output)
# --------------------------------------------------------------------------- #
_DEFAULT_CLASS_IDS: Dict[str, int] = {
    "panel": 0, "solar_panel": 0, "normal": 0, "clean": 0,
    "hotspot": 1, "hot_spot": 1, "damaged": 2, "crack": 2,
    "dirty": 3, "soiled": 3, "dust": 3, "soiling": 3,
}


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str
    candidate_id: Optional[Union[int, str]] = None

    @property
    def bbox(self) -> BBox:
        return (self.x1, self.y1, self.x2, self.y2)

    @classmethod
    def coerce(cls, raw: Union["Detection", Sequence[Any], Mapping[str, Any]]) -> "Detection":
        """Accept a Detection, a 7-sequence [x1,y1,x2,y2,conf,cls_id,cls_name], or a Module A dict.

        Module A dict keys supported:
          - coords: (x1, y1, x2, y2) OR bbox / pixel_coordinates: [x1, y1, x2, y2] or dict
          - class: class_name / class, optional class_id (inferred if omitted)
          - confidence: float
          - candidate_id / panel_id_candidate: optional candidate ID from Module A
        """
        if isinstance(raw, Detection):
            return raw
        cand_id: Optional[Union[int, str]] = None
        if isinstance(raw, Mapping):
            coords = raw.get("pixel_coordinates") or raw.get("bbox")
            if isinstance(coords, Mapping):
                x1, y1, x2, y2 = coords["x1"], coords["y1"], coords["x2"], coords["y2"]
            elif coords is not None:
                x1, y1, x2, y2 = coords[:4]
            else:
                x1, y1, x2, y2 = raw["x1"], raw["y1"], raw["x2"], raw["y2"]
            conf = raw["confidence"]
            cname = str(raw.get("class_name", raw.get("class", "panel")))
            if "class_id" in raw and raw["class_id"] is not None:
                cid = int(raw["class_id"])
            else:
                cid = _DEFAULT_CLASS_IDS.get(cname.strip().lower(), 1)
            cand_id = raw.get("panel_id_candidate", raw.get("candidate_id"))
        else:
            if len(raw) < 7:
                raise ValueError(f"Detection needs 7 fields, got {len(raw)}: {raw!r}")
            x1, y1, x2, y2, conf, cid, cname = raw[:7]
            if len(raw) >= 8:
                cand_id = raw[7]
        x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
        return cls(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2),
                   float(conf), int(cid), str(cname), cand_id)


# --------------------------------------------------------------------------- #
# 3. DirectGeoreferencer
# --------------------------------------------------------------------------- #
class DirectGeoreferencer:
    """Pixel -> WGS84 direct georeferencing by ray / flat-ground-plane intersection."""

    # camera (X right, Y down, Z fwd) -> body FRD (X fwd, Y right, Z down)
    _CAM_TO_BODY: Mat3 = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))

    def __init__(self, camera: CameraIntrinsics, *, camera_axis_remap: bool = True,
                 gimbal_yaw_is_absolute: bool = False, earth_radius_m: float = EARTH_RADIUS_M,
                 max_ground_range_m: Optional[float] = None) -> None:
        self.camera = camera
        self.camera_axis_remap = camera_axis_remap
        self.gimbal_yaw_is_absolute = gimbal_yaw_is_absolute
        self.earth_radius_m = earth_radius_m
        self.max_ground_range_m = max_ground_range_m

    # -- rotations ---------------------------------------------------------- #
    def rotation_gimbal(self, pose: DronePose) -> Mat3:
        """R_gimbal = Rz(g_yaw) Ry(g_pitch) Rx(g_roll)."""
        g_yaw = pose.gimbal_yaw - (pose.yaw if self.gimbal_yaw_is_absolute else 0.0)
        return euler_zyx(g_yaw, pose.gimbal_pitch, pose.gimbal_roll)

    def rotation_attitude(self, pose: DronePose) -> Mat3:
        """R_attitude = Rz(heading) Ry(pitch) Rx(roll)."""
        return euler_zyx(pose.yaw, pose.pitch, pose.roll)

    def rotation_camera_to_ned(self, pose: DronePose) -> Mat3:
        """Full chain  d_NED = R_att * R_gimbal * [C] * d_cam  (associativity: identical to staged use)."""
        r = _mat_mul(self.rotation_attitude(pose), self.rotation_gimbal(pose))
        return _mat_mul(r, self._CAM_TO_BODY) if self.camera_axis_remap else r

    def camera_ray_ned(self, u: float, v: float, pose: DronePose, rot: Optional[Mat3] = None) -> Vec3:
        """Steps 1-3: unit ray of pixel (u, v) expressed in the local NED frame."""
        rot = rot if rot is not None else self.rotation_camera_to_ned(pose)
        d_cam = self.camera.pixel_to_camera_ray(u, v)
        return _mat_vec(rot, d_cam)

    # -- local frame <-> geodetic (step 5 and its inverse) ------------------- #
    def ned_to_gps(self, ref_lat: float, ref_lon: float, north_m: float, east_m: float) -> LatLon:
        r = self.earth_radius_m
        lat = ref_lat + (north_m / r) * (180.0 / math.pi)
        cos_lat = math.cos(math.radians(ref_lat))
        if abs(cos_lat) < 1e-9:  # at the poles longitude offset is undefined
            return lat, ref_lon
        lon = ref_lon + (east_m / (r * cos_lat)) * (180.0 / math.pi)
        return lat, lon

    def gps_to_ned(self, ref_lat: float, ref_lon: float, lat: float, lon: float) -> Tuple[float, float]:
        r = self.earth_radius_m
        north = math.radians(lat - ref_lat) * r
        east = math.radians(lon - ref_lon) * r * math.cos(math.radians(ref_lat))
        return north, east

    # -- pixel -> ground ----------------------------------------------------- #
    def pixel_to_ground_ned(self, u: float, v: float, pose: DronePose,
                            rot: Optional[Mat3] = None) -> Optional[Tuple[float, float]]:
        """Steps 1-4: (North_m, East_m) of the ground point seen at pixel (u, v), or None."""
        if not (math.isfinite(u) and math.isfinite(v)) or not pose.is_valid():
            return None
        d = self.camera_ray_ned(u, v, pose, rot)
        if d[2] <= MIN_DOWN_COMPONENT:       # ray parallel to / pointing away from the ground
            return None
        t = pose.altitude_m / d[2]            # P_drone = [0,0,-alt]; solve -alt + t*d_z = 0
        north, east = t * d[0], t * d[1]
        if self.max_ground_range_m is not None and math.hypot(north, east) > self.max_ground_range_m:
            return None
        return north, east

    def pixel_to_gps(self, u: float, v: float, drone_pose: DronePose,
                     rot: Optional[Mat3] = None) -> Optional[LatLon]:
        """Full 5-step direct georeferencing. Returns (lat, lon) or None (no ground hit)."""
        ne = self.pixel_to_ground_ned(u, v, drone_pose, rot)
        if ne is None:
            return None
        return self.ned_to_gps(drone_pose.latitude, drone_pose.longitude, ne[0], ne[1])

    def gps_to_pixel(self, lat: float, lon: float, pose: DronePose,
                     rot: Optional[Mat3] = None) -> Optional[Tuple[float, float]]:
        """Inverse mapping: project a ground point (Down = 0) into the image of `pose`."""
        if not pose.is_valid():
            return None
        rot = rot if rot is not None else self.rotation_camera_to_ned(pose)
        north, east = self.gps_to_ned(pose.latitude, pose.longitude, lat, lon)
        v_ned = (north, east, pose.altitude_m)               # drone is at Down = -alt, ground at 0
        v_cam = _mat_vec(_transpose(rot), v_ned)              # rotations are orthonormal
        return self.camera.camera_to_pixel(v_cam)

    # -- bounding boxes ------------------------------------------------------ #
    @staticmethod
    def bbox_corner_pixels(bbox: BBox) -> Tuple[Tuple[float, float], ...]:
        x1, y1, x2, y2 = bbox
        return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))      # TL, TR, BR, BL

    def bbox_to_footprint(self, bbox: BBox, drone_pose: DronePose,
                          rot: Optional[Mat3] = None) -> Optional[Tuple[LatLon, LatLon, LatLon, LatLon]]:
        """Georeference all four bbox corners [TL, TR, BR, BL]; None if any misses the ground."""
        rot = rot if rot is not None else self.rotation_camera_to_ned(drone_pose)
        pts: List[LatLon] = []
        for (u, v) in self.bbox_corner_pixels(bbox):
            g = self.pixel_to_gps(u, v, drone_pose, rot)
            if g is None:
                return None
            pts.append(g)
        return (pts[0], pts[1], pts[2], pts[3])

    def bbox_to_dimensions(self, bbox: BBox, drone_pose: DronePose,
                           rot: Optional[Mat3] = None) -> Tuple[float, float]:
        """Oblique-corrected (width_m, length_m) = (Haversine(TL,TR), Haversine(TL,BL)).

        Falls back to nadir-GSD scaling when a corner ray does not hit the ground.
        """
        fp = self.bbox_to_footprint(bbox, drone_pose, rot)
        if fp is not None:
            tl, tr, _, bl = fp
            return (haversine_m(tl[0], tl[1], tr[0], tr[1], self.earth_radius_m),
                    haversine_m(tl[0], tl[1], bl[0], bl[1], self.earth_radius_m))
        gx, gy = self.camera.gsd_nadir_xy(max(drone_pose.altitude_m, 0.0))
        return ((bbox[2] - bbox[0]) * gx, (bbox[3] - bbox[1]) * gy)


# --------------------------------------------------------------------------- #
# Severity model (assumption: Module B is given class names only)
# --------------------------------------------------------------------------- #
DEFAULT_SEVERITY: Dict[str, int] = {
    "panel": 0, "solar_panel": 0, "clean": 0, "normal": 0,
    "dust": 1, "soiling": 1, "dirty": 1, "soiled": 1, "dirty or soiled": 1,
    "bird_drop": 1, "bird_droppings": 1, "vegetation": 1,
    "shading": 2, "snail_trail": 2, "delamination": 2,
    "crack": 3, "cell_crack": 3, "cracked": 3, "damaged": 4,
    "hotspot": 4, "hot_spot": 4, "diode_failure": 4,
    "broken": 5, "broken_glass": 5, "burn": 5, "burnt": 5,
}


# --------------------------------------------------------------------------- #
# Tracked target (public output record)
# --------------------------------------------------------------------------- #
class TrackState(str, Enum):
    ACTIVE = "active"
    LOST = "lost"
    DEAD = "dead"


@dataclass(frozen=True)
class TrackedTarget:
    track_id: int
    class_id: int
    class_name: str
    state: TrackState
    confidence: float               # best observed confidence
    mean_confidence: float
    severity: int
    latitude: float
    longitude: float
    width_m: float
    length_m: float
    bbox_px: BBox                   # most recent pixel bbox
    footprint: Tuple[LatLon, ...]   # TL, TR, BR, BL ground corners (lat, lon)
    first_frame: int
    last_frame: int
    first_timestamp: float
    last_timestamp: float
    hits: int
    observed_frames: frozenset = field(default_factory=frozenset)
    catalog_id: Optional[int] = None
    merged_track_ids: Tuple[int, ...] = ()

    @property
    def area_m2(self) -> float:
        return self.width_m * self.length_m

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id, "catalog_id": self.catalog_id, "class_id": self.class_id,
            "class_name": self.class_name, "state": self.state.value,
            "confidence": round(self.confidence, 4), "mean_confidence": round(self.mean_confidence, 4),
            "severity": self.severity, "latitude": self.latitude, "longitude": self.longitude,
            "width_m": round(self.width_m, 4), "length_m": round(self.length_m, 4),
            "area_m2": round(self.area_m2, 4), "first_frame": self.first_frame,
            "last_frame": self.last_frame, "first_timestamp": self.first_timestamp,
            "last_timestamp": self.last_timestamp, "hits": self.hits,
            "merged_track_ids": list(self.merged_track_ids or (self.track_id,)),
        }

    def to_geojson_feature(self, geometry: str = "polygon") -> Dict[str, Any]:
        """GeoJSON (RFC 7946) feature; coordinates are [lon, lat]; exterior ring is CCW."""
        if geometry == "polygon" and len(self.footprint) == 4:
            ring = [[lo, la] for (la, lo) in self.footprint]
            area2 = sum(ring[i][0] * ring[(i + 1) % 4][1] - ring[(i + 1) % 4][0] * ring[i][1] for i in range(4))
            if area2 < 0:                       # clockwise -> reverse to satisfy right-hand rule
                ring.reverse()
            ring.append(list(ring[0]))
            geom: Dict[str, Any] = {"type": "Polygon", "coordinates": [ring]}
        else:
            geom = {"type": "Point", "coordinates": [self.longitude, self.latitude]}
        return {"type": "Feature", "id": self.catalog_id if self.catalog_id is not None else self.track_id,
                "geometry": geom, "properties": self.to_dict()}


# --------------------------------------------------------------------------- #
# Georeferenced detection (internal)
# --------------------------------------------------------------------------- #
@dataclass
class GeoDetection:
    detection: Detection
    lat: float
    lon: float
    footprint: Tuple[LatLon, ...]
    width_m: float
    length_m: float


# --------------------------------------------------------------------------- #
# 4. Multi-object tracker
# --------------------------------------------------------------------------- #
@dataclass
class TrackerConfig:
    max_misses: int = 3             # consecutive missed frames tolerated before a track is DEAD
    iou_threshold: float = 0.10     # min IoU(predicted bbox, detection) for a valid pair
    geo_gate_m: float = 1.0         # max ground distance (m) between track and detection
    w_geo: float = 0.5              # cost weights
    w_iou: float = 0.5
    class_aware: bool = True        # panels and defects overlap spatially -> never merge classes
    use_motion_compensation: bool = True  # project track footprint into the current frame
    min_hits: int = 2               # tracks seen fewer times are treated as noise in the inventory


@dataclass
class Observation:
    frame_idx: int
    timestamp: float
    bbox: BBox
    confidence: float
    class_id: int
    class_name: str
    lat: float
    lon: float
    width_m: float
    length_m: float
    footprint: Tuple[LatLon, ...]


class Track:
    """One persistent physical object followed through the video."""

    def __init__(self, track_id: int) -> None:
        self.track_id = track_id
        self.state = TrackState.ACTIVE
        self.observations: List[Observation] = []
        self.misses = 0
        self.hits = 0
        self._w = 0.0
        self._wlat = 0.0
        self._wlon = 0.0
        self._class_votes: Dict[int, List[Any]] = {}

    # -- properties --------------------------------------------------------- #
    @property
    def last(self) -> Observation:
        return self.observations[-1]

    @property
    def lat(self) -> float:
        return self._wlat / self._w

    @property
    def lon(self) -> float:
        return self._wlon / self._w

    @property
    def class_id(self) -> int:
        return max(self._class_votes.items(), key=lambda kv: kv[1][0])[0]

    # -- updates ------------------------------------------------------------ #
    def update(self, frame_idx: int, timestamp: float, gd: GeoDetection) -> None:
        d = gd.detection
        self.observations.append(Observation(frame_idx, timestamp, d.bbox, d.confidence, d.class_id,
                                             d.class_name, gd.lat, gd.lon, gd.width_m, gd.length_m,
                                             gd.footprint))
        w = max(d.confidence, 1e-3)
        self._w += w
        self._wlat += w * gd.lat
        self._wlon += w * gd.lon
        vote = self._class_votes.setdefault(d.class_id, [0.0, d.class_name])
        vote[0] += w
        self.hits += 1
        self.misses = 0
        self.state = TrackState.ACTIVE

    def mark_missed(self, max_misses: int) -> None:
        self.misses += 1
        self.state = TrackState.DEAD if self.misses > max_misses else TrackState.LOST

    # -- export ------------------------------------------------------------- #
    def to_target(self, severity_of: Callable[[str], int]) -> TrackedTarget:
        obs = self.observations
        best = max(obs, key=lambda o: o.confidence)
        lat, lon = self.lat, self.lon
        # re-centre the best footprint on the fused position so Point and Polygon agree
        c_lat = sum(p[0] for p in best.footprint) / len(best.footprint)
        c_lon = sum(p[1] for p in best.footprint) / len(best.footprint)
        footprint = tuple((p[0] + lat - c_lat, p[1] + lon - c_lon) for p in best.footprint)
        cid = self.class_id
        cname = self._class_votes[cid][1]
        return TrackedTarget(
            track_id=self.track_id, class_id=cid, class_name=cname, state=self.state,
            confidence=best.confidence, mean_confidence=sum(o.confidence for o in obs) / len(obs),
            severity=severity_of(cname), latitude=lat, longitude=lon,
            width_m=_median([o.width_m for o in obs]), length_m=_median([o.length_m for o in obs]),
            bbox_px=self.last.bbox, footprint=footprint,
            first_frame=obs[0].frame_idx, last_frame=obs[-1].frame_idx,
            first_timestamp=obs[0].timestamp, last_timestamp=obs[-1].timestamp,
            hits=self.hits, observed_frames=frozenset(o.frame_idx for o in obs),
        )


def _iou(a: BBox, b: BBox) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 1e-12 else 0.0


class ModuleB_Tracker:
    """Ego-motion-aware MOT: image-plane IoU (after motion compensation) + ground-plane proximity.

    Because the drone moves, IoU between a track's *old* pixel box and a *new* detection collapses.
    We therefore re-project each track's ground footprint into the current frame (using the current
    pose) before computing IoU, and additionally gate on geographic distance, which is independent
    of camera motion. Pairings are solved globally with the Hungarian algorithm.
    """

    def __init__(self, georeferencer: DirectGeoreferencer, config: Optional[TrackerConfig] = None) -> None:
        self.georef = georeferencer
        self.cfg = config or TrackerConfig()
        self._tracks: Dict[int, Track] = {}
        self._next_id = 1

    # -- access ------------------------------------------------------------- #
    @property
    def tracks(self) -> List[Track]:
        return list(self._tracks.values())

    @property
    def live_tracks(self) -> List[Track]:
        return [t for t in self._tracks.values() if t.state != TrackState.DEAD]

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    # -- prediction --------------------------------------------------------- #
    def _predict_bbox(self, track: Track, pose: DronePose, rot: Mat3) -> Optional[BBox]:
        if not self.cfg.use_motion_compensation:
            return track.last.bbox
        us, vs = [], []
        for (lat, lon) in track.last.footprint:
            px = self.georef.gps_to_pixel(lat, lon, pose, rot)
            if px is None:
                return None
            us.append(px[0])
            vs.append(px[1])
        box = (min(us), min(vs), max(us), max(vs))
        cam = self.georef.camera
        if box[2] < 0 or box[3] < 0 or box[0] > cam.image_w or box[1] > cam.image_h:
            return None         # predicted outside the image -> rely on geo distance only
        return box

    # -- main step ---------------------------------------------------------- #
    def update(self, frame_idx: int, geo_dets: List[GeoDetection], pose: Optional[DronePose],
               timestamp: float = 0.0) -> List[Track]:
        cfg = self.cfg
        live = self.live_tracks
        matches: List[Tuple[int, int]] = []

        if live and geo_dets and pose is not None:
            rot = self.georef.rotation_camera_to_ned(pose)
            cost = [[_BIG_COST] * len(geo_dets) for _ in live]
            any_valid = False
            for i, trk in enumerate(live):
                pred: Optional[BBox] = None
                pred_ready = False
                t_cls = trk.class_id
                for j, gd in enumerate(geo_dets):
                    if cfg.class_aware and gd.detection.class_id != t_cls:
                        continue
                    dist = haversine_m(trk.lat, trk.lon, gd.lat, gd.lon, self.georef.earth_radius_m)
                    if dist > cfg.geo_gate_m:
                        continue
                    if not pred_ready:
                        pred, pred_ready = self._predict_bbox(trk, pose, rot), True
                    iou = _iou(pred, gd.detection.bbox) if pred is not None else None
                    if iou is not None and iou < cfg.iou_threshold:
                        continue
                    cost[i][j] = (cfg.w_geo * (dist / cfg.geo_gate_m)
                                  + cfg.w_iou * (1.0 - (iou if iou is not None else 0.5)))
                    any_valid = True
            if any_valid:
                matches = [(i, j) for (i, j) in solve_assignment(cost) if cost[i][j] < _BIG_COST]

        matched_t = {i for i, _ in matches}
        matched_d = {j for _, j in matches}
        observed: List[Track] = []

        for i, j in matches:
            live[i].update(frame_idx, timestamp, geo_dets[j])
            observed.append(live[i])
        for i, trk in enumerate(live):
            if i not in matched_t:
                trk.mark_missed(cfg.max_misses)
                if trk.state == TrackState.DEAD:
                    logger.debug("track %d -> DEAD at frame %d", trk.track_id, frame_idx)
        for j, gd in enumerate(geo_dets):
            if j not in matched_d:
                trk = Track(self._next_id)
                self._next_id += 1
                trk.update(frame_idx, timestamp, gd)
                self._tracks[trk.track_id] = trk
                observed.append(trk)
        return observed


# --------------------------------------------------------------------------- #
# 5. Spatial deduplication
# --------------------------------------------------------------------------- #
class SpatialDeduplicator:
    """Collapse tracks that are the same physical object seen in different passes / after ID breaks.

    Algorithm: greedy *seed* clustering (NOT single-linkage, which would chain whole rows of
    closely spaced panels). Seeds are visited by (severity desc, confidence desc); each seed
    absorbs unclaimed targets within `distance_threshold_m` of the SEED itself. The seed (best
    detection) is the catalog representative.

    Safeguards:
      * class_aware          - a hotspot inside a panel never merges with that panel
      * respect_cooccurrence - two tracks seen in the same frame are distinct objects
      * frame_window         - optional sliding window: only merge tracks whose observation
                               intervals are at most this many frames apart (None = post-mission)

    Note: choose a threshold clearly below the panel centre-to-centre pitch (2.0-2.5 m suits
    ~2 m+ spacing; reduce it for densely packed arrays).
    """

    def __init__(self, distance_threshold_m: float = 2.0, *, class_aware: bool = True,
                 respect_cooccurrence: bool = True, frame_window: Optional[int] = None,
                 earth_radius_m: float = EARTH_RADIUS_M) -> None:
        if distance_threshold_m <= 0:
            raise ValueError("distance_threshold_m must be > 0")
        self.threshold = distance_threshold_m
        self.class_aware = class_aware
        self.respect_cooccurrence = respect_cooccurrence
        self.frame_window = frame_window
        self.radius = earth_radius_m

    def _frame_gap(self, a: TrackedTarget, b: TrackedTarget) -> int:
        return max(0, max(a.first_frame, b.first_frame) - min(a.last_frame, b.last_frame))

    def deduplicate(self, targets: Iterable[TrackedTarget]) -> List[TrackedTarget]:
        items = list(targets)
        n = len(items)
        if n == 0:
            return []
        lat0 = sum(t.latitude for t in items) / n
        kx = self.radius * math.cos(math.radians(lat0)) * math.pi / 180.0
        ky = self.radius * math.pi / 180.0
        cell = self.threshold
        grid: Dict[Tuple[int, int], List[int]] = {}
        keys: List[Tuple[int, int]] = []
        for idx, t in enumerate(items):
            key = (math.floor(t.longitude * kx / cell), math.floor(t.latitude * ky / cell))
            keys.append(key)
            grid.setdefault(key, []).append(idx)

        order = sorted(range(n), key=lambda i: (-items[i].severity, -items[i].confidence, items[i].track_id))
        consumed = [False] * n
        catalog: List[TrackedTarget] = []

        for seed in order:
            if consumed[seed]:
                continue
            consumed[seed] = True
            s = items[seed]
            members = [seed]
            cands: List[Tuple[float, int]] = []
            kx0, ky0 = keys[seed]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in grid.get((kx0 + dx, ky0 + dy), ()):
                        if consumed[j]:
                            continue
                        o = items[j]
                        if self.class_aware and o.class_id != s.class_id:
                            continue
                        if self.frame_window is not None and self._frame_gap(s, o) > self.frame_window:
                            continue
                        d = haversine_m(s.latitude, s.longitude, o.latitude, o.longitude, self.radius)
                        if d <= self.threshold:
                            cands.append((d, j))
            for _, j in sorted(cands):
                if self.respect_cooccurrence and any(items[j].observed_frames & items[m].observed_frames
                                                     for m in members):
                    continue
                consumed[j] = True
                members.append(j)
            group = [items[m] for m in members]
            frames = frozenset().union(*(g.observed_frames for g in group))
            catalog.append(replace(
                s,
                hits=sum(g.hits for g in group),
                first_frame=min(g.first_frame for g in group),
                last_frame=max(g.last_frame for g in group),
                first_timestamp=min(g.first_timestamp for g in group),
                last_timestamp=max(g.last_timestamp for g in group),
                observed_frames=frames,
                merged_track_ids=tuple(sorted(g.track_id for g in group)),
            ))

        catalog.sort(key=lambda t: (t.first_frame, t.track_id))
        return [replace(t, catalog_id=i) for i, t in enumerate(catalog, start=1)]


# --------------------------------------------------------------------------- #
# 6. Engine (public API)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TargetDestination:
    """Mission waypoint exported from Module B to Module C (Automated Drone Controller)."""

    latitude: float
    longitude: float
    altitude_m: float = 12.0
    label: str = "inspection_target"
    priority: int = 1
    catalog_id: Optional[int] = None
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "latitude": self.latitude,
            "longitude": self.longitude,
            "altitude_m": self.altitude_m,
            "label": self.label,
            "priority": self.priority,
            "catalog_id": self.catalog_id,
            "reason": self.reason,
        }


class ModuleB_Engine:
    """High-level orchestrator: georeference -> track -> deduplicate -> export."""

    def __init__(self, camera: CameraIntrinsics, tracker_config: Optional[TrackerConfig] = None, *,
                 severity_map: Optional[Mapping[str, int]] = None, camera_axis_remap: bool = True,
                 gimbal_yaw_is_absolute: bool = False, min_confidence: float = 0.0,
                 max_ground_range_m: Optional[float] = None) -> None:
        self.camera = camera
        self.georef = DirectGeoreferencer(camera, camera_axis_remap=camera_axis_remap,
                                          gimbal_yaw_is_absolute=gimbal_yaw_is_absolute,
                                          max_ground_range_m=max_ground_range_m)
        self.tracker = ModuleB_Tracker(self.georef, tracker_config)
        self.severity_map = {k.lower(): int(v) for k, v in (severity_map or DEFAULT_SEVERITY).items()}
        self.min_confidence = min_confidence
        self.inventory: Optional[List[TrackedTarget]] = None
        self.flight_path: List[DronePose] = []
        self.target_destinations: List[TargetDestination] = []
        self.stats = {"frames": 0, "detections_in": 0, "rejected_low_conf": 0, "rejected_no_ground_hit": 0}

    def severity_of(self, class_name: str) -> int:
        return self.severity_map.get(class_name.strip().lower(), 1)

    def reset(self) -> None:
        self.tracker.reset()
        self.inventory = None
        self.flight_path.clear()
        self.target_destinations.clear()
        for k in self.stats:
            self.stats[k] = 0

    # -- per frame ----------------------------------------------------------- #
    def _georeference(self, det: Detection, pose: DronePose, rot: Mat3) -> Optional[GeoDetection]:
        cu, cv = 0.5 * (det.x1 + det.x2), 0.5 * (det.y1 + det.y2)
        center = self.georef.pixel_to_gps(cu, cv, pose, rot)
        if center is None:
            return None
        fp = self.georef.bbox_to_footprint(det.bbox, pose, rot)
        if fp is not None:
            tl, tr, _, bl = fp
            r = self.georef.earth_radius_m
            width, length = haversine_m(*tl, *tr, r), haversine_m(*tl, *bl, r)
            return GeoDetection(det, center[0], center[1], fp, width, length)
        # corner above the horizon: nadir-GSD size and a nominal heading-aligned footprint
        gx, gy = self.camera.gsd_nadir_xy(pose.altitude_m)
        width, length = (det.x2 - det.x1) * gx, (det.y2 - det.y1) * gy
        yaw = math.radians(pose.yaw)
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        corners = []
        for (dn, de) in ((length / 2, -width / 2), (length / 2, width / 2),
                         (-length / 2, width / 2), (-length / 2, -width / 2)):
            n_ = dn * cy_ - de * sy_
            e_ = dn * sy_ + de * cy_
            corners.append(self.georef.ned_to_gps(center[0], center[1], n_, e_))
        return GeoDetection(det, center[0], center[1], tuple(corners), width, length)

    def process_frame(self, frame_idx: int,
                      detections: Sequence[Union[Detection, Sequence[Any], Mapping[str, Any]]],
                      drone_pose: DronePose) -> List[TrackedTarget]:
        """Ingest one frame; returns the targets observed in this frame (with stable track IDs)."""
        self.stats["frames"] += 1
        self.inventory = None
        if not drone_pose.is_valid():
            logger.warning("frame %d: invalid drone pose - frame treated as empty", frame_idx)
            self.tracker.update(frame_idx, [], None, drone_pose.timestamp)
            return []
        self.flight_path.append(drone_pose)
        rot = self.georef.rotation_camera_to_ned(drone_pose)
        geo: List[GeoDetection] = []
        for raw in detections:
            det = Detection.coerce(raw)
            self.stats["detections_in"] += 1
            if det.confidence < self.min_confidence:
                self.stats["rejected_low_conf"] += 1
                continue
            gd = self._georeference(det, drone_pose, rot)
            if gd is None:
                self.stats["rejected_no_ground_hit"] += 1
                logger.debug("frame %d: detection above horizon / no ground hit: %s", frame_idx, det)
                continue
            geo.append(gd)
        observed = self.tracker.update(frame_idx, geo, drone_pose, drone_pose.timestamp)
        return [t.to_target(self.severity_of) for t in observed]

    def ingest_module_a_results(
        self,
        payload: Mapping[str, Any],
        drone_pose: Optional[DronePose] = None,
    ) -> List[TrackedTarget]:
        """Ingest a structured Module A output packet.

        Accepts dicts produced by Module A ("Export panel ID candidate, class,
        confidence, pixel coordinates" -> "Sends Results to Module B"), with keys:
          - ``frame_idx`` (int, optional, defaults to current frame count)
          - ``detections`` or ``results`` (list of Detection-compatible dicts/tuples)
          - ``telemetry`` or ``drone_pose`` (optional dict if *drone_pose* is not passed)
        """
        frame_idx = int(payload.get("frame_idx", self.stats["frames"]))
        dets = payload.get("detections", payload.get("results", ()))
        if drone_pose is None:
            raw_pose = payload.get("telemetry") or payload.get("drone_pose")
            if raw_pose is None:
                raise ValueError("ingest_module_a_results requires drone_pose or payload['telemetry']")
            drone_pose = raw_pose if isinstance(raw_pose, DronePose) else DronePose.from_dict(raw_pose)
        return self.process_frame(frame_idx, dets, drone_pose)

    # -- post processing ----------------------------------------------------- #
    def finalize_inventory(self, dedup_threshold_m: float = 2.0, *, class_aware: bool = True,
                           respect_cooccurrence: bool = True, frame_window: Optional[int] = None,
                           min_hits: Optional[int] = None) -> List[TrackedTarget]:
        """Build the master catalog of unique physical panels / defects."""
        mh = self.tracker.cfg.min_hits if min_hits is None else min_hits
        targets = [t.to_target(self.severity_of) for t in self.tracker.tracks if t.hits >= mh]
        dedup = SpatialDeduplicator(dedup_threshold_m, class_aware=class_aware,
                                    respect_cooccurrence=respect_cooccurrence, frame_window=frame_window,
                                    earth_radius_m=self.georef.earth_radius_m)
        self.inventory = dedup.deduplicate(targets)
        logger.info("inventory: %d raw tracks (%d kept after min_hits=%d) -> %d unique objects",
                    len(self.tracker.tracks), len(targets), mh, len(self.inventory))
        return self.inventory

    def export_geojson(self, output_path: Union[str, Path], *, targets: Optional[List[TrackedTarget]] = None,
                       geometry: str = "polygon") -> Path:
        """Write the inventory as a GeoJSON FeatureCollection (geometry: 'polygon' or 'point')."""
        if geometry not in ("polygon", "point"):
            raise ValueError("geometry must be 'polygon' or 'point'")
        if targets is None:
            targets = self.inventory if self.inventory is not None else self.finalize_inventory()
        fc = {
            "type": "FeatureCollection",
            "metadata": {"generator": "module_b_georeferencing_tracker", "crs": "WGS84 (EPSG:4326)",
                         "feature_count": len(targets)},
            "features": [t.to_geojson_feature(geometry) for t in targets],
        }
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(fc, indent=2), encoding="utf-8")
        return out

    # -- Excel export -------------------------------------------------------- #
    def export_excel(self, output_path: Union[str, Path], *,
                     targets: Optional[List[TrackedTarget]] = None,
                     fmt: str = "auto") -> Path:
        """Export the inventory to an Excel-compatible file.

        Parameters
        ----------
        output_path : path
            Destination file. The extension determines the format unless
            *fmt* is set explicitly.
        targets : list[TrackedTarget], optional
            Targets to export.  Defaults to the current inventory (runs
            ``finalize_inventory()`` first if needed).
        fmt : ``'auto'`` | ``'csv'`` | ``'xls'``
            * ``'csv'``  — plain CSV (UTF-8 with BOM so Excel opens it
              correctly with accented characters).
            * ``'xls'``  — XML Spreadsheet 2003 (``.xls``), a styled
              multi-sheet workbook that opens natively in Microsoft
              Excel, LibreOffice Calc and Google Sheets.  **No
              third-party libraries are required** (uses the Office
              XML schema, not the binary BIFF format).
            * ``'auto'`` — picks the format from the file extension
              (``.csv`` → csv, anything else → xls).

        Returns
        -------
        Path
            The path that was written.
        """
        if targets is None:
            targets = self.inventory if self.inventory is not None else self.finalize_inventory()
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        if fmt == "auto":
            fmt = "csv" if out.suffix.lower() == ".csv" else "xls"

        # -- build tabular data ------------------------------------------------
        inventory_header = [
            "Catalog_ID", "Track_ID", "Class_ID", "Class_Name", "State",
            "Severity", "Max_Confidence", "Mean_Confidence",
            "Latitude", "Longitude",
            "Width_m", "Length_m", "Area_m2",
            "BBox_X1_px", "BBox_Y1_px", "BBox_X2_px", "BBox_Y2_px",
            "First_Frame", "Last_Frame",
            "First_Timestamp_s", "Last_Timestamp_s",
            "Hits", "Merged_Track_IDs",
            "Footprint_TL_Lat", "Footprint_TL_Lon",
            "Footprint_TR_Lat", "Footprint_TR_Lon",
            "Footprint_BR_Lat", "Footprint_BR_Lon",
            "Footprint_BL_Lat", "Footprint_BL_Lon",
        ]

        def _target_row(t: TrackedTarget) -> List[Any]:
            merged = "+".join(str(i) for i in t.merged_track_ids) if t.merged_track_ids else str(t.track_id)
            row: List[Any] = [
                t.catalog_id, t.track_id, t.class_id, t.class_name, t.state.value,
                t.severity, round(t.confidence, 4), round(t.mean_confidence, 4),
                t.latitude, t.longitude,
                round(t.width_m, 4), round(t.length_m, 4), round(t.area_m2, 4),
                round(t.bbox_px[0], 2), round(t.bbox_px[1], 2),
                round(t.bbox_px[2], 2), round(t.bbox_px[3], 2),
                t.first_frame, t.last_frame,
                round(t.first_timestamp, 2), round(t.last_timestamp, 2),
                t.hits, merged,
            ]
            # footprint corners TL, TR, BR, BL
            if len(t.footprint) == 4:
                for lat, lon in t.footprint:
                    row.extend([lat, lon])
            else:
                row.extend([""] * 8)
            return row

        inventory_rows = [_target_row(t) for t in targets]

        # -- summary sheet data ------------------------------------------------
        summary_header = ["Metric", "Value"]
        total = len(targets)
        classes: Dict[str, int] = {}
        for t in targets:
            classes[t.class_name] = classes.get(t.class_name, 0) + 1
        summary_rows: List[List[Any]] = [
            ["Total objects", total],
            ["Total tracks (before dedup)", len(self.tracker.tracks)],
            ["Frames processed", self.stats.get("frames", 0)],
            ["Detections received", self.stats.get("detections_in", 0)],
            ["Rejected (low confidence)", self.stats.get("rejected_low_conf", 0)],
            ["Rejected (no ground hit)", self.stats.get("rejected_no_ground_hit", 0)],
        ]
        for cls_name, cnt in sorted(classes.items()):
            summary_rows.append([f"Class '{cls_name}' count", cnt])
        if targets:
            lats = [t.latitude for t in targets]
            lons = [t.longitude for t in targets]
            summary_rows.extend([
                ["Latitude range", f"{min(lats):.8f}  to  {max(lats):.8f}"],
                ["Longitude range", f"{min(lons):.8f}  to  {max(lons):.8f}"],
                ["GSD at median alt (cm/px)", round(self.camera.gsd_nadir(30.0) * 100, 3)],
            ])

        # =====================================================================
        if fmt == "csv":
            with open(out, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(inventory_header)
                w.writerows(inventory_rows)
            logger.info("exported %d targets to CSV: %s", total, out)
            return out

        # =====================================================================
        # XML Spreadsheet 2003  (.xls) — multi-sheet, styled, no dependencies
        # =====================================================================
        def _xml_escape(val: Any) -> Tuple[str, str]:
            """Return (cell_type, escaped_value) for an XML Spreadsheet cell."""
            if val is None or val == "":
                return "String", ""
            if isinstance(val, (int, float)):
                return "Number", str(val)
            s = str(val)
            try:
                float(s)
                return "Number", s
            except ValueError:
                return "String", _html_mod.escape(s)

        def _build_sheet_xml(name: str, header: List[str], rows: List[List[Any]]) -> str:
            parts: List[str] = [f'<Worksheet ss:Name="{_html_mod.escape(name)}"><Table>']
            # header row
            parts.append("<Row>")
            for h in header:
                parts.append(f'<Cell ss:StyleID="Header"><Data ss:Type="String">'
                             f'{_html_mod.escape(str(h))}</Data></Cell>')
            parts.append("</Row>")
            # data rows
            for row in rows:
                parts.append("<Row>")
                for cell in row:
                    ct, cv = _xml_escape(cell)
                    parts.append(f'<Cell ss:StyleID="Data"><Data ss:Type="{ct}">{cv}</Data></Cell>')
                parts.append("</Row>")
            parts.append("</Table></Worksheet>")
            return "\n".join(parts)

        sheets_xml = [
            _build_sheet_xml("Inventory", inventory_header, inventory_rows),
            _build_sheet_xml("Summary", summary_header, summary_rows),
        ]

        xml_doc = "\n".join([
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<?mso-application progid="Excel.Sheet"?>',
            '<Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet"',
            ' xmlns:o="urn:schemas-microsoft-com:office:office"',
            ' xmlns:x="urn:schemas-microsoft-com:office:excel"',
            ' xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet"',
            ' xmlns:html="http://www.w3.org/TR/REC-html40">',
            '<Styles>',
            ' <Style ss:ID="Header">',
            '  <Font ss:Bold="1" ss:Color="#FFFFFF" ss:Size="10"/>',
            '  <Interior ss:Color="#1F4E79" ss:Pattern="Solid"/>',
            '  <Alignment ss:Horizontal="Center" ss:Vertical="Center"/>',
            '  <Borders>',
            '   <Border ss:Position="Bottom" ss:LineStyle="Continuous" ss:Weight="1" ss:Color="#FFFFFF"/>',
            '  </Borders>',
            ' </Style>',
            ' <Style ss:ID="Data">',
            '  <Alignment ss:Vertical="Center"/>',
            '  <Borders>',
            '   <Border ss:Position="Bottom" ss:LineStyle="Continuous" ss:Weight="1" ss:Color="#D9E2F3"/>',
            '  </Borders>',
            ' </Style>',
            '</Styles>',
            *sheets_xml,
            '</Workbook>',
        ])

        out.write_text(xml_doc, encoding="utf-8")
        logger.info("exported %d targets to Excel XML workbook: %s", total, out)
        return out

    # -- Map visualization (GeoJSON -> Folium / Leaflet HTML) ---------------- #
    def export_folium_map(
        self,
        output_path: Union[str, Path],
        *,
        targets: Optional[List[TrackedTarget]] = None,
        title: str = "Module B — Solar Farm Inspection Map",
    ) -> Path:
        """Pin georeferenced panels & defects on an interactive map (GeoJSON -> Folium/Leaflet).

        Uses ``folium`` if installed; otherwise generates a zero-dependency
        interactive Leaflet HTML map with the exact same GeoJSON layers,
        severity color coding, popups, and drone flight trajectory.
        """
        if targets is None:
            targets = self.inventory if self.inventory is not None else self.finalize_inventory()
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        if targets:
            center_lat = sum(t.latitude for t in targets) / len(targets)
            center_lon = sum(t.longitude for t in targets) / len(targets)
        elif self.flight_path:
            center_lat = sum(p.latitude for p in self.flight_path) / len(self.flight_path)
            center_lon = sum(p.longitude for p in self.flight_path) / len(self.flight_path)
        else:
            center_lat, center_lon = 0.0, 0.0

        def _sev_color(sev: int) -> str:
            if sev <= 0:
                return "#2e7d32"   # normal / panel (green)
            if sev == 1:
                return "#f59e0b"   # dirty / soiled (amber)
            if sev <= 3:
                return "#ef6c00"   # moderate damage / crack (orange)
            return "#d32f2f"       # hotspot / critical damage (red)

        fc = {
            "type": "FeatureCollection",
            "metadata": {"generator": "module_b_georeferencing_tracker", "crs": "WGS84 (EPSG:4326)",
                         "feature_count": len(targets)},
            "features": [t.to_geojson_feature("polygon") for t in targets],
        }
        flight_coords = [[p.latitude, p.longitude] for p in self.flight_path]

        try:
            import folium  # type: ignore[import-not-found]
            m = folium.Map(location=[center_lat, center_lon], zoom_start=20, max_zoom=23, tiles="OpenStreetMap")
            folium.GeoJson(
                fc,
                name="Footprints",
                style_function=lambda feat: {
                    "fillColor": _sev_color(int(feat["properties"].get("severity", 0))),
                    "color": _sev_color(int(feat["properties"].get("severity", 0))),
                    "weight": 2,
                    "fillOpacity": 0.45,
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["catalog_id", "class_name", "severity", "confidence", "width_m", "length_m"],
                    aliases=["Catalog ID:", "Class:", "Severity:", "Confidence:", "Width (m):", "Length (m):"],
                ),
            ).add_to(m)
            for t in targets:
                col = _sev_color(t.severity)
                popup_html = (
                    f"<b>Cat#{t.catalog_id} — {t.class_name}</b><br>"
                    f"Severity: {t.severity} | Conf: {t.confidence:.2f}<br>"
                    f"Size: {t.width_m:.2f} m × {t.length_m:.2f} m<br>"
                    f"GPS: {t.latitude:.7f}, {t.longitude:.7f}"
                )
                folium.CircleMarker(
                    location=[t.latitude, t.longitude],
                    radius=5 if t.severity == 0 else 7,
                    color=col,
                    fill=True,
                    fill_color=col,
                    fill_opacity=0.9,
                    popup=folium.Popup(popup_html, max_width=260),
                ).add_to(m)
            if len(flight_coords) >= 2:
                folium.PolyLine(flight_coords, color="#1565c0", weight=2.5, dash_array="6", tooltip="Drone Path").add_to(m)
            folium.LayerControl().add_to(m)
            m.save(str(out))
            logger.info("exported Folium map (%d targets) to %s", len(targets), out)
            return out
        except ImportError:
            pass

        # Pure-Python interactive Leaflet HTML fallback (zero external packages)
        fc_json = json.dumps(fc)
        flight_json = json.dumps(flight_coords)
        title_esc = _html_mod.escape(title)
        html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title_esc}</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html, body, #map {{ height: 100%; margin: 0; font-family: system-ui, -apple-system, sans-serif; }}
  .legend {{ background: #fff; padding: 10px 14px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.2); font-size: 13px; line-height: 1.6; }}
  .dot {{ display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 6px; vertical-align: middle; }}
</style>
</head>
<body>
<div id="map"></div>
<script>
  const fc = {fc_json};
  const flightPath = {flight_json};
  const map = L.map('map').setView([{center_lat:.8f}, {center_lon:.8f}], 20);
  L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
    maxZoom: 23,
    attribution: '&copy; OpenStreetMap contributors'
  }}).addTo(map);

  function sevColor(sev) {{
    if (sev <= 0) return '#2e7d32';
    if (sev === 1) return '#f59e0b';
    if (sev <= 3) return '#ef6c00';
    return '#d32f2f';
  }}

  const geoLayer = L.geoJSON(fc, {{
    style: (feat) => {{
      const c = sevColor(feat.properties.severity || 0);
      return {{ color: c, fillColor: c, weight: 2, fillOpacity: 0.45 }};
    }},
    onEachFeature: (feat, layer) => {{
      const p = feat.properties;
      layer.bindPopup(
        `<b>Cat#${{p.catalog_id ?? p.track_id}} — ${{p.class_name}}</b><br>` +
        `Severity: ${{p.severity}} | Conf: ${{p.confidence}}<br>` +
        `Size: ${{p.width_m}} m &times; ${{p.length_m}} m<br>` +
        `GPS: ${{p.latitude.toFixed(7)}}, ${{p.longitude.toFixed(7)}}`
      );
      L.circleMarker([p.latitude, p.longitude], {{
        radius: p.severity > 0 ? 6 : 4,
        color: sevColor(p.severity || 0),
        fillColor: sevColor(p.severity || 0),
        fillOpacity: 0.9,
      }}).bindPopup(layer.getPopup()).addTo(map);
    }}
  }}).addTo(map);

  if (flightPath.length >= 2) {{
    L.polyline(flightPath, {{ color: '#1565c0', weight: 2.5, dashArray: '6 4' }})
      .bindTooltip('Drone Flight Path').addTo(map);
  }}
  if (fc.features.length > 0) {{
    map.fitBounds(geoLayer.getBounds().pad(0.25));
  }}

  const legend = L.control({{ position: 'bottomright' }});
  legend.onAdd = function() {{
    const div = L.DomUtil.create('div', 'legend');
    div.innerHTML =
      '<b>{title_esc}</b><br>' +
      '<span class="dot" style="background:#2e7d32"></span>Normal / Panel (Sev 0)<br>' +
      '<span class="dot" style="background:#f59e0b"></span>Dirty / Soiled (Sev 1)<br>' +
      '<span class="dot" style="background:#ef6c00"></span>Crack / Moderate (Sev 2-3)<br>' +
      '<span class="dot" style="background:#d32f2f"></span>Hotspot / Damaged (Sev 4-5)<br>' +
      '<span class="dot" style="background:#1565c0"></span>Drone Trajectory';
    return div;
  }};
  legend.addTo(map);
</script>
</body>
</html>
"""
        out.write_text(html_doc, encoding="utf-8")
        logger.info("exported Leaflet HTML map (%d targets) to %s", len(targets), out)
        return out

    # -- Pipeline interfaces (Module B <-> Module C & Module D) -------------- #
    def build_target_destinations(
        self,
        *,
        supervisor: Optional["AgenticSupervisor"] = None,
        targets: Optional[List[TrackedTarget]] = None,
    ) -> List[TargetDestination]:
        """Build Module B target destinations to send to Module C (Automated Drone Controller)."""
        if targets is None:
            targets = self.inventory if self.inventory is not None else self.finalize_inventory()
        dests: List[TargetDestination] = []
        if supervisor is not None:
            reinspect = supervisor.plan_reinspection()
            for wp in reinspect.get("waypoints", []):
                dests.append(TargetDestination(
                    latitude=float(wp["latitude"]),
                    longitude=float(wp["longitude"]),
                    altitude_m=float(wp["altitude_m"]),
                    label=f"reinspect_{wp['class']}_cat{wp['catalog_id']}",
                    priority=int(wp["priority"]),
                    catalog_id=wp.get("catalog_id"),
                    reason="; ".join(wp.get("reasons", ())),
                ))
        else:
            for t in targets:
                if t.severity >= 3 or t.mean_confidence < 0.65:
                    prio = 3 if t.severity >= 4 else (2 if t.severity >= 3 else 1)
                    dests.append(TargetDestination(
                        latitude=t.latitude,
                        longitude=t.longitude,
                        altitude_m=5.0 if prio >= 2 else 8.0,
                        label=f"reinspect_{t.class_name}_cat{t.catalog_id}",
                        priority=prio,
                        catalog_id=t.catalog_id,
                        reason=f"severity={t.severity}, mean_conf={t.mean_confidence:.2f}",
                    ))
            dests.sort(key=lambda d: -d.priority)
        self.target_destinations = dests
        return dests

    def export_target_destinations(
        self,
        output_path: Union[str, Path],
        *,
        supervisor: Optional["AgenticSupervisor"] = None,
        targets: Optional[List[TrackedTarget]] = None,
    ) -> Path:
        """Export target destination waypoints JSON for Module C."""
        dests = self.build_target_destinations(supervisor=supervisor, targets=targets)
        payload = {
            "source_module": "Module B",
            "target_module": "Module C",
            "waypoint_count": len(dests),
            "waypoints": [d.to_dict() for d in dests],
        }
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    def build_module_d_payload(
        self,
        *,
        supervisor: Optional["AgenticSupervisor"] = None,
        targets: Optional[List[TrackedTarget]] = None,
        expected_panels: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Integrate Module B geolocation mapping + Module A targets/defects + Module C
        telemetry stream into a single structured payload for Module D (Mission Monitor).
        """
        if targets is None:
            targets = self.inventory if self.inventory is not None else self.finalize_inventory()

        last_pose = self.flight_path[-1] if self.flight_path else None
        panels = [t for t in targets if t.severity == 0]
        defects = [t for t in targets if t.severity > 0]

        alerts: List[Dict[str, Any]] = []
        for d in defects:
            if d.severity >= 3:
                alerts.append({
                    "level": "CRITICAL" if d.severity >= 4 else "WARNING",
                    "catalog_id": d.catalog_id,
                    "class_name": d.class_name,
                    "severity": d.severity,
                    "latitude": d.latitude,
                    "longitude": d.longitude,
                    "message": f"{d.class_name} (severity {d.severity}) detected at ({d.latitude:.7f}, {d.longitude:.7f})",
                })

        if supervisor is not None:
            analysis = supervisor.run_post_mission_analysis()
            coverage = analysis["coverage"]
            health = analysis["health"]
            defect_summary = analysis["defect_summary"]
            anomalies = analysis["anomalies"]
            reinspection = analysis["reinspection_plan"]
            report_md = analysis["report"]
            if defect_summary.get("alert"):
                alerts.append({"level": "HIGH", "message": defect_summary["alert"]})
        else:
            cov_pct = round(100.0 * len(panels) / expected_panels, 1) if expected_panels else None
            coverage = {
                "total_objects_found": len(targets),
                "panels_found": len(panels),
                "defects_found": len(defects),
                "expected_panels": expected_panels,
                "coverage_pct": cov_pct,
            }
            health = {"total_tracks": len(self.tracker.tracks), "frames_processed": self.stats["frames"]}
            defect_summary = {"total_defects": len(defects), "total_panels": len(panels)}
            anomalies = []
            reinspection = {"total_waypoints": 0, "waypoints": []}
            report_md = None

        return {
            "source_module": "Module B",
            "target_module": "Module D",
            "generated_at": _dt.datetime.now().isoformat(),
            "drone_telemetry": {
                "latest_pose": {
                    "latitude": last_pose.latitude,
                    "longitude": last_pose.longitude,
                    "altitude_m": last_pose.altitude_m,
                    "yaw": last_pose.yaw,
                    "battery_pct": last_pose.battery_pct,
                    "flight_status": last_pose.flight_status,
                    "timestamp": last_pose.timestamp,
                } if last_pose else None,
                "trajectory": [[p.latitude, p.longitude, p.altitude_m] for p in self.flight_path],
            },
            "targets_and_defects": {
                "summary": defect_summary,
                "items": [t.to_dict() for t in targets],
            },
            "geolocation_mapping": {
                "type": "FeatureCollection",
                "metadata": {"generator": "module_b_georeferencing_tracker", "crs": "WGS84 (EPSG:4326)",
                             "feature_count": len(targets)},
                "features": [t.to_geojson_feature("polygon") for t in targets],
            },
            "mission_status": {
                "coverage_monitoring": coverage,
                "progress_tracking": dict(self.stats),
                "equipment_status": health,
                "anomalies": anomalies,
                "reinspection_plan": reinspection,
            },
            "alerts": {
                "alert_needed": len(alerts) > 0,
                "alert_count": len(alerts),
                "notifications": alerts,
            },
            "inspection_report_markdown": report_md,
        }

    def export_module_d_payload(
        self,
        output_path: Union[str, Path],
        *,
        supervisor: Optional["AgenticSupervisor"] = None,
        targets: Optional[List[TrackedTarget]] = None,
        expected_panels: Optional[int] = None,
    ) -> Path:
        """Write the integrated Module D mission dashboard & alert payload to JSON."""
        payload = self.build_module_d_payload(
            supervisor=supervisor, targets=targets, expected_panels=expected_panels
        )
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out


# --------------------------------------------------------------------------- #
# 7. Agentic AI Supervisor
# --------------------------------------------------------------------------- #
_agent_logger = logging.getLogger("module_b.agent")


@dataclass
class AgentAction:
    """Record of a single observe → reason → act step taken by the agent."""

    timestamp: str
    phase: str            # "realtime" or "post_mission"
    tool: str             # name of the tool/function invoked
    observation: str      # what the agent observed
    reasoning: str        # why it decided to act
    action: str           # what it did
    result: Any = None    # tool return value (kept for audit trail)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp, "phase": self.phase, "tool": self.tool,
            "observation": self.observation, "reasoning": self.reasoning,
            "action": self.action, "result": str(self.result)[:200],
        }


class AgenticSupervisor:
    """Agentic AI supervisor that wraps ModuleB_Engine with an autonomous
    observe → reason → act loop.

    The agent monitors tracking health in real time and performs comprehensive
    post-mission analysis, generating maintenance recommendations and
    re-inspection plans — all without human intervention.

    Two operational modes
    ---------------------
    1. **Real-time mode** (`observe_frame`): lightweight rule-based triggers
       called after every ``process_frame()``. Detects tracking degradation
       and autonomously adjusts ``TrackerConfig`` parameters.
    2. **Post-mission mode** (`run_post_mission_analysis`): comprehensive
       analysis after ``finalize_inventory()``. Uses tool functions to build
       a full inspection report with defect diagnosis, coverage analysis,
       anomaly cross-checks, and re-inspection waypoints.

    The agent's reasoning can be driven by an external LLM (Claude / Gemini
    via callback) or by the built-in rule-based expert system (default).
    Every decision is recorded as an ``AgentAction`` for full auditability.

    Pipeline position (from your unified diagram)
    -----------------------------------------------
    Module C (drone) → Module A (AI detection) → **Module B Engine**
    → **AgenticSupervisor** (this layer) → Module D (dashboard/alerts)

    The supervisor sits between the Engine's outputs and Module D's inputs,
    enriching the data with AI-generated insights, quality flags, and
    actionable maintenance recommendations that Module D can display on
    the mission dashboard.
    """

    def __init__(self, engine: "ModuleB_Engine", *,
                 expected_panel_count: Optional[int] = None,
                 llm_callback: Optional[Callable[[str], str]] = None) -> None:
        self.engine = engine
        self.expected_panel_count = expected_panel_count
        self.llm_callback = llm_callback      # Optional: send prompt, get response text
        self.actions: List[AgentAction] = []
        self._frame_history: List[Dict[str, Any]] = []
        self._param_adjustments: List[Dict[str, Any]] = []
        self._zero_track_alerted: bool = False

    # ======================================================================= #
    # TOOL 1: Tracking Health Monitor
    # ======================================================================= #
    def get_tracking_health(self) -> Dict[str, Any]:
        """Observe the tracker's current health metrics.

        Returns a dict with fragmentation rate, average track lifespan,
        new-track creation rate, and ID stability indicators.
        """
        tracker = self.engine.tracker
        all_tracks = tracker.tracks
        if not all_tracks:
            return {"total_tracks": 0, "live_tracks": 0, "fragmentation_rate": 0.0,
                    "avg_lifespan_frames": 0.0, "avg_hits": 0.0, "short_lived_pct": 0.0,
                    "dead_tracks": 0, "status": "no_data"}

        live = [t for t in all_tracks if t.state != TrackState.DEAD]
        dead = [t for t in all_tracks if t.state == TrackState.DEAD]
        lifespans = [t.last.frame_idx - t.observations[0].frame_idx + 1 for t in all_tracks if t.observations]
        avg_lifespan = sum(lifespans) / len(lifespans) if lifespans else 0.0
        short_lived = sum(1 for t in all_tracks if t.hits < self.engine.tracker.cfg.min_hits)
        n_frames = max(self.engine.stats.get("frames", 1), 1)
        frag_rate = len(all_tracks) / max(n_frames, 1)

        health = {
            "total_tracks": len(all_tracks), "live_tracks": len(live),
            "dead_tracks": len(dead), "fragmentation_rate": round(frag_rate, 3),
            "avg_lifespan_frames": round(avg_lifespan, 1),
            "avg_hits": round(sum(t.hits for t in all_tracks) / len(all_tracks), 1),
            "short_lived_pct": round(100.0 * short_lived / len(all_tracks), 1) if all_tracks else 0.0,
            "frames_processed": n_frames,
        }
        # Assess overall status
        if health["fragmentation_rate"] > 2.0:
            health["status"] = "critical"
        elif health["short_lived_pct"] > 40:
            health["status"] = "degraded"
        else:
            health["status"] = "healthy"
        return health

    # ======================================================================= #
    # TOOL 2: Coverage Analysis
    # ======================================================================= #
    def get_coverage_analysis(self, expected_panels: Optional[int] = None) -> Dict[str, Any]:
        """Analyze spatial coverage — how many expected objects were actually found.

        Uses the inventory (or raw tracks if inventory not finalized) to compute
        coverage percentage and identify spatial gaps.
        """
        ep = expected_panels or self.expected_panel_count
        targets = self.engine.inventory or []
        panels = [t for t in targets if t.severity == 0]
        defects = [t for t in targets if t.severity > 0]

        result: Dict[str, Any] = {
            "total_objects_found": len(targets),
            "panels_found": len(panels),
            "defects_found": len(defects),
            "expected_panels": ep,
        }

        if ep and ep > 0:
            result["coverage_pct"] = round(100.0 * len(panels) / ep, 1)
            result["missing_count"] = max(0, ep - len(panels))
            if result["coverage_pct"] < 90:
                result["status"] = "incomplete"
                result["recommendation"] = "Re-inspection recommended: coverage below 90%"
            elif result["coverage_pct"] < 100:
                result["status"] = "partial_gaps"
                result["recommendation"] = "Minor gaps detected — verify missed panels"
            else:
                result["status"] = "complete"
                result["recommendation"] = "Full coverage achieved"
        else:
            result["coverage_pct"] = None
            result["status"] = "unknown"
            result["recommendation"] = "Set expected_panel_count for coverage analysis"

        # Spatial extent
        if targets:
            lats = [t.latitude for t in targets]
            lons = [t.longitude for t in targets]
            result["spatial_extent"] = {
                "lat_min": min(lats), "lat_max": max(lats),
                "lon_min": min(lons), "lon_max": max(lons),
                "span_north_m": round(haversine_m(min(lats), min(lons), max(lats), min(lons)), 1),
                "span_east_m": round(haversine_m(min(lats), min(lons), min(lats), max(lons)), 1),
            }
        return result

    # ======================================================================= #
    # TOOL 3: Defect Summary & Spatial Clustering
    # ======================================================================= #
    def get_defect_summary(self) -> Dict[str, Any]:
        """Summarize defects by class and severity, with spatial clustering analysis."""
        targets = self.engine.inventory or []
        defects = [t for t in targets if t.severity > 0]

        by_class: Dict[str, int] = {}
        by_severity: Dict[int, int] = {}
        for d in defects:
            by_class[d.class_name] = by_class.get(d.class_name, 0) + 1
            by_severity[d.severity] = by_severity.get(d.severity, 0) + 1

        total_panels = sum(1 for t in targets if t.severity == 0)
        defect_rate = round(100.0 * len(defects) / max(total_panels, 1), 1)

        # Identify spatial clusters of defects (defects within 3 m of each other)
        clusters: List[List[int]] = []
        assigned = set()
        for i, d1 in enumerate(defects):
            if i in assigned:
                continue
            cluster = [i]
            assigned.add(i)
            for j, d2 in enumerate(defects):
                if j in assigned:
                    continue
                if haversine_m(d1.latitude, d1.longitude, d2.latitude, d2.longitude) < 3.0:
                    cluster.append(j)
                    assigned.add(j)
            if len(cluster) > 1:
                clusters.append(cluster)

        result: Dict[str, Any] = {
            "total_defects": len(defects),
            "total_panels": total_panels,
            "defect_rate_pct": defect_rate,
            "by_class": by_class,
            "by_severity": by_severity,
            "spatial_clusters": len(clusters),
        }
        if defect_rate > 10:
            result["alert"] = "HIGH: Defect rate exceeds 10% threshold (IEC 62446-3)"
            result["priority"] = "high"
        elif defect_rate > 5:
            result["alert"] = "MODERATE: Defect rate between 5-10%"
            result["priority"] = "medium"
        else:
            result["alert"] = None
            result["priority"] = "low"
        return result

    # ======================================================================= #
    # TOOL 4: Adaptive Parameter Adjustment
    # ======================================================================= #
    def adjust_tracker_params(self, **kwargs: Any) -> Dict[str, Any]:
        """Dynamically adjust TrackerConfig parameters mid-mission.

        Accepted keyword arguments match TrackerConfig fields:
        max_misses, iou_threshold, geo_gate_m, w_geo, w_iou, min_hits.
        Returns the old and new values for each changed parameter.
        """
        cfg = self.engine.tracker.cfg
        changes: Dict[str, Any] = {}
        for key, new_val in kwargs.items():
            if hasattr(cfg, key):
                old_val = getattr(cfg, key)
                if old_val != new_val:
                    setattr(cfg, key, new_val)
                    changes[key] = {"old": old_val, "new": new_val}
                    _agent_logger.info("agent adjusted %s: %s -> %s", key, old_val, new_val)
        self._param_adjustments.append({"frame": self.engine.stats.get("frames", 0), "changes": changes})
        return changes

    # ======================================================================= #
    # TOOL 5: Flag Targets for Manual Review
    # ======================================================================= #
    def flag_targets_for_review(self, catalog_ids: List[int], reason: str = "") -> Dict[str, Any]:
        """Mark specific catalog targets as needing human verification.

        Adds a 'flagged_for_review' annotation to the targets' metadata.
        Module D can read these flags on the dashboard.
        """
        flagged = []
        targets = self.engine.inventory or []
        for t in targets:
            if t.catalog_id in catalog_ids:
                flagged.append({"catalog_id": t.catalog_id, "class": t.class_name,
                                "lat": t.latitude, "lon": t.longitude, "reason": reason})
        return {"flagged_count": len(flagged), "targets": flagged}

    # ======================================================================= #
    # TOOL 6: Cross-Check Anomalies
    # ======================================================================= #
    def cross_check_anomalies(self) -> List[Dict[str, Any]]:
        """Identify logical inconsistencies in the inventory.

        Checks for:
        - Isolated defects with no neighboring panels
        - Impossible physical dimensions (too large or too small)
        - Tracks with very low hit count relative to their frame span
        - Duplicate positions (deduplication may have missed)
        """
        targets = self.engine.inventory or []
        anomalies: List[Dict[str, Any]] = []

        for t in targets:
            # Check 1: Impossible dimensions
            if t.severity == 0:  # panel
                if t.width_m < 0.3 or t.width_m > 3.0 or t.length_m < 0.3 or t.length_m > 5.0:
                    anomalies.append({
                        "catalog_id": t.catalog_id, "type": "impossible_dimensions",
                        "detail": f"Panel {t.width_m:.2f}m x {t.length_m:.2f}m outside expected range",
                        "severity": "warning",
                    })

            # Check 2: Very low observation ratio
            frame_span = t.last_frame - t.first_frame + 1
            if frame_span > 5 and t.hits / frame_span < 0.3:
                anomalies.append({
                    "catalog_id": t.catalog_id, "type": "low_observation_ratio",
                    "detail": f"Only {t.hits} hits across {frame_span} frames ({100*t.hits/frame_span:.0f}%)",
                    "severity": "info",
                })

            # Check 3: Very low confidence
            if t.mean_confidence < 0.5:
                anomalies.append({
                    "catalog_id": t.catalog_id, "type": "low_confidence",
                    "detail": f"Mean confidence {t.mean_confidence:.2f} below 0.50 threshold",
                    "severity": "warning",
                })

        # Check 4: Nearby duplicate positions (potential dedup miss)
        for i, t1 in enumerate(targets):
            for j, t2 in enumerate(targets):
                if j <= i or t1.class_id != t2.class_id:
                    continue
                d = haversine_m(t1.latitude, t1.longitude, t2.latitude, t2.longitude)
                if d < 0.3:  # less than 30 cm apart — suspicious
                    anomalies.append({
                        "catalog_id": t1.catalog_id, "type": "potential_duplicate",
                        "detail": f"Cat#{t1.catalog_id} and Cat#{t2.catalog_id} only {d*100:.0f}cm apart",
                        "severity": "warning",
                    })

        return anomalies

    # ======================================================================= #
    # TOOL 7: Re-Inspection Planner
    # ======================================================================= #
    def plan_reinspection(self) -> Dict[str, Any]:
        """Generate GPS waypoints for Module C to revisit problematic areas.

        Targets for re-inspection:
        - Low-confidence detections (mean_confidence < 0.65)
        - Tracks that were fragmented and re-merged (len(merged_track_ids) > 1)
        - High-severity defects needing closer inspection
        """
        targets = self.engine.inventory or []
        waypoints: List[Dict[str, Any]] = []

        for t in targets:
            reasons: List[str] = []
            priority = 0

            if t.mean_confidence < 0.65:
                reasons.append(f"low confidence ({t.mean_confidence:.2f})")
                priority = max(priority, 1)

            if len(t.merged_track_ids) > 1:
                reasons.append(f"fragmented track (merged {len(t.merged_track_ids)} tracks)")
                priority = max(priority, 1)

            if t.severity >= 3:
                reasons.append(f"high-severity defect (sev={t.severity}, class={t.class_name})")
                priority = max(priority, 2)

            if t.severity >= 4:
                reasons.append("critical defect — close-up inspection required")
                priority = max(priority, 3)

            if reasons:
                waypoints.append({
                    "catalog_id": t.catalog_id,
                    "latitude": t.latitude,
                    "longitude": t.longitude,
                    "altitude_m": 5.0 if priority >= 2 else 8.0,  # lower for critical
                    "priority": priority,
                    "reasons": reasons,
                    "class": t.class_name,
                })

        waypoints.sort(key=lambda w: -w["priority"])
        return {
            "total_waypoints": len(waypoints),
            "critical": sum(1 for w in waypoints if w["priority"] >= 3),
            "high": sum(1 for w in waypoints if w["priority"] == 2),
            "routine": sum(1 for w in waypoints if w["priority"] <= 1),
            "waypoints": waypoints,
        }

    # ======================================================================= #
    # TOOL 8: Generate Inspection Report (Markdown)
    # ======================================================================= #
    def generate_inspection_report(self) -> str:
        """Generate a structured Markdown inspection report with AI-driven
        defect diagnosis, maintenance recommendations, and priority levels.

        This report is designed to be consumed by Module D's dashboard or
        exported directly for solar farm asset managers.
        """
        targets = self.engine.inventory or []
        health = self.get_tracking_health()
        coverage = self.get_coverage_analysis()
        defect_sum = self.get_defect_summary()
        anomalies = self.cross_check_anomalies()
        reinspect = self.plan_reinspection()

        # Defect diagnosis with maintenance recommendations
        _DIAGNOSIS: Dict[str, Dict[str, str]] = {
            "hotspot":       {"cause": "Bypass diode failure or cell-level shunting",
                              "action": "Replace bypass diode or entire module",
                              "priority": "HIGH — risk of fire if left unattended"},
            "hot_spot":      {"cause": "Bypass diode failure or cell-level shunting",
                              "action": "Replace bypass diode or entire module",
                              "priority": "HIGH — risk of fire if left unattended"},
            "crack":         {"cause": "Mechanical stress (hail, transport, thermal cycling)",
                              "action": "Schedule module replacement at next maintenance window",
                              "priority": "MEDIUM — progressive power loss"},
            "cell_crack":    {"cause": "Micro-crack from thermal stress or handling damage",
                              "action": "Monitor with EL imaging; replace if spreading",
                              "priority": "MEDIUM"},
            "dust":          {"cause": "Environmental soiling (sand, pollen, industrial fallout)",
                              "action": "Schedule cleaning with demineralized water",
                              "priority": "LOW — 2-5% power loss typical"},
            "soiling":       {"cause": "Persistent organic/mineral deposit",
                              "action": "Professional cleaning with approved agents",
                              "priority": "LOW"},
            "bird_drop":     {"cause": "Avian droppings causing localized shading and hotspot risk",
                              "action": "Clean affected panels; install bird deterrents if recurring",
                              "priority": "LOW-MEDIUM"},
            "bird_droppings": {"cause": "Avian droppings causing localized shading",
                              "action": "Clean affected panels; install bird deterrents",
                              "priority": "LOW-MEDIUM"},
            "snail_trail":   {"cause": "Moisture ingress through cell micro-cracks + silver oxidation",
                              "action": "Monitor progression; replace module if area > 10%",
                              "priority": "MEDIUM — indicates underlying micro-cracks"},
            "delamination":  {"cause": "EVA encapsulant degradation from UV/thermal cycling",
                              "action": "Replace module — structural integrity compromised",
                              "priority": "HIGH — moisture ingress risk"},
            "broken":        {"cause": "Physical breakage (impact, storm, vandalism)",
                              "action": "Immediate replacement — safety hazard",
                              "priority": "IMMEDIATE"},
            "broken_glass":  {"cause": "Shattered front glass from impact or thermal shock",
                              "action": "Immediate replacement — electrical and safety hazard",
                              "priority": "IMMEDIATE"},
            "burn":          {"cause": "Severe localized heating (arc fault or diode failure)",
                              "action": "Disconnect and replace immediately",
                              "priority": "IMMEDIATE — fire risk"},
            "vegetation":    {"cause": "Plant growth causing persistent shading",
                              "action": "Clear vegetation; install ground cover or herbicide barrier",
                              "priority": "LOW"},
            "shading":       {"cause": "External shading (trees, structures, adjacent rows)",
                              "action": "Trim vegetation or adjust row spacing if possible",
                              "priority": "LOW-MEDIUM"},
        }

        ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines: List[str] = [
            f"# Module B — Autonomous Inspection Report",
            f"",
            f"**Generated:** {ts}  ",
            f"**Generator:** AgenticSupervisor (Module B Georeferencing Tracker)  ",
            f"**CRS:** WGS84 (EPSG:4326)  ",
            f"",
            f"---",
            f"",
            f"## 1. Mission Summary",
            f"",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Frames processed | {self.engine.stats.get('frames', 0)} |",
            f"| Detections received | {self.engine.stats.get('detections_in', 0)} |",
            f"| Rejected (low confidence) | {self.engine.stats.get('rejected_low_conf', 0)} |",
            f"| Rejected (no ground hit) | {self.engine.stats.get('rejected_no_ground_hit', 0)} |",
            f"| Total objects cataloged | {len(targets)} |",
            f"| Panels found | {coverage.get('panels_found', 'N/A')} |",
            f"| Defects found | {coverage.get('defects_found', 'N/A')} |",
            f"| Coverage | {coverage.get('coverage_pct', 'N/A')}% |",
            f"",
            f"## 2. Tracking Health",
            f"",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Raw track count | {health['total_tracks']} |",
            f"| Fragmentation rate | {health['fragmentation_rate']} tracks/frame |",
            f"| Average track lifespan | {health['avg_lifespan_frames']} frames |",
            f"| Short-lived tracks | {health['short_lived_pct']}% |",
            f"| Tracking status | **{health['status'].upper()}** |",
            f"",
        ]

        # Agent actions log
        if self._param_adjustments:
            lines.extend([
                f"### Agent Parameter Adjustments",
                f"",
            ])
            for adj in self._param_adjustments:
                for param, vals in adj.get("changes", {}).items():
                    lines.append(f"- Frame {adj['frame']}: `{param}` {vals['old']} → {vals['new']}")
            lines.append("")

        # Defect table
        defects = [t for t in targets if t.severity > 0]
        if defects:
            lines.extend([
                f"## 3. Defect Diagnosis & Maintenance Recommendations",
                f"",
                f"| Cat# | Class | Severity | Latitude | Longitude | Size (m) | Confidence | Root Cause | Action | Priority |",
                f"|------|-------|----------|----------|-----------|----------|------------|------------|--------|----------|",
            ])
            for d in sorted(defects, key=lambda x: -x.severity):
                diag = _DIAGNOSIS.get(d.class_name.lower(), {
                    "cause": "Unknown — manual inspection required",
                    "action": "Schedule visual/thermal inspection",
                    "priority": "MEDIUM"
                })
                lines.append(
                    f"| {d.catalog_id} | {d.class_name} | {d.severity} | "
                    f"{d.latitude:.7f} | {d.longitude:.7f} | "
                    f"{d.width_m:.2f}×{d.length_m:.2f} | {d.confidence:.2f} | "
                    f"{diag['cause']} | {diag['action']} | {diag['priority']} |"
                )
            lines.extend([
                f"",
                f"**Defect rate:** {defect_sum['defect_rate_pct']}%  ",
            ])
            if defect_sum.get("alert"):
                lines.append(f"**⚠ Alert:** {defect_sum['alert']}  ")
            lines.append("")
        else:
            lines.extend([
                f"## 3. Defect Diagnosis",
                f"",
                f"No defects detected. All panels appear healthy.  ",
                f"",
            ])

        # Anomalies
        if anomalies:
            lines.extend([
                f"## 4. Anomaly Cross-Check",
                f"",
                f"The agent identified {len(anomalies)} anomal{'y' if len(anomalies) == 1 else 'ies'}:",
                f"",
            ])
            for a in anomalies:
                icon = "⚠️" if a["severity"] == "warning" else "ℹ️"
                lines.append(f"- {icon} **Cat#{a['catalog_id']}** [{a['type']}]: {a['detail']}")
            lines.append("")
        else:
            lines.extend([
                f"## 4. Anomaly Cross-Check",
                f"",
                f"No anomalies detected. Inventory is consistent.  ",
                f"",
            ])

        # Re-inspection plan
        if reinspect["total_waypoints"] > 0:
            lines.extend([
                f"## 5. Re-Inspection Plan for Module C",
                f"",
                f"**Total waypoints:** {reinspect['total_waypoints']} "
                f"(Critical: {reinspect['critical']}, High: {reinspect['high']}, "
                f"Routine: {reinspect['routine']})",
                f"",
                f"| # | Cat# | Class | Latitude | Longitude | Alt(m) | Priority | Reasons |",
                f"|---|------|-------|----------|-----------|--------|----------|---------|",
            ])
            for i, wp in enumerate(reinspect["waypoints"][:20], 1):
                reasons_str = "; ".join(wp["reasons"])
                prio_label = {0: "Routine", 1: "Routine", 2: "High", 3: "Critical"}.get(wp["priority"], "?")
                lines.append(
                    f"| {i} | {wp['catalog_id']} | {wp['class']} | "
                    f"{wp['latitude']:.7f} | {wp['longitude']:.7f} | "
                    f"{wp['altitude_m']} | {prio_label} | {reasons_str} |"
                )
            lines.append("")
        else:
            lines.extend([
                f"## 5. Re-Inspection Plan",
                f"",
                f"No re-inspection needed. All targets have sufficient confidence and coverage.  ",
                f"",
            ])

        # Agent decision log
        if self.actions:
            lines.extend([
                f"## 6. Agent Decision Log (Audit Trail)",
                f"",
                f"| # | Phase | Tool | Observation | Reasoning | Action |",
                f"|---|-------|------|-------------|-----------|--------|",
            ])
            for i, a in enumerate(self.actions, 1):
                lines.append(
                    f"| {i} | {a.phase} | {a.tool} | {a.observation[:60]} | "
                    f"{a.reasoning[:60]} | {a.action[:60]} |"
                )
            lines.append("")

        lines.extend([
            f"---",
            f"",
            f"*Report generated autonomously by Module B AgenticSupervisor.*  ",
            f"*All coordinates are WGS84 (EPSG:4326). Dimensions in metres.*  ",
        ])

        return "\n".join(lines)

    # ======================================================================= #
    # REAL-TIME MODE: Called after every process_frame()
    # ======================================================================= #
    def observe_frame(self, frame_idx: int) -> List[AgentAction]:
        """Real-time agent loop — called after each ``engine.process_frame()``.

        Monitors tracking health indicators and autonomously adjusts parameters
        when degradation is detected. Returns the actions taken (if any).
        """
        ts = _dt.datetime.now().isoformat()
        new_actions: List[AgentAction] = []
        health = self.get_tracking_health()
        self._frame_history.append({"frame": frame_idx, "health": health})

        # Rule 1: Excessive track fragmentation → widen geo gate
        if health["fragmentation_rate"] > 2.0 and self.engine.tracker.cfg.geo_gate_m < 2.5:
            old_gate = self.engine.tracker.cfg.geo_gate_m
            new_gate = min(old_gate * 1.5, 3.0)
            changes = self.adjust_tracker_params(geo_gate_m=new_gate)
            act = AgentAction(
                timestamp=ts, phase="realtime", tool="adjust_tracker_params",
                observation=f"Fragmentation rate {health['fragmentation_rate']:.1f} exceeds threshold 2.0",
                reasoning="High fragmentation indicates geo-distance gating is too tight for current GPS noise",
                action=f"Widened geo_gate_m: {old_gate} → {new_gate}",
                result=changes,
            )
            new_actions.append(act)
            _agent_logger.info("frame %d: %s", frame_idx, act.action)

        # Rule 2: Many short-lived tracks → increase max_misses
        if (health["short_lived_pct"] > 50 and len(self._frame_history) > 10
                and self.engine.tracker.cfg.max_misses < 6):
            old_mm = self.engine.tracker.cfg.max_misses
            new_mm = min(old_mm + 2, 8)
            changes = self.adjust_tracker_params(max_misses=new_mm)
            act = AgentAction(
                timestamp=ts, phase="realtime", tool="adjust_tracker_params",
                observation=f"{health['short_lived_pct']:.0f}% of tracks are short-lived (< min_hits)",
                reasoning="Detector is intermittently missing objects; increasing tolerance before killing tracks",
                action=f"Increased max_misses: {old_mm} → {new_mm}",
                result=changes,
            )
            new_actions.append(act)
            _agent_logger.info("frame %d: %s", frame_idx, act.action)

        # Rule 3: Zero detections for 3 consecutive frames after detections started -> alert once per episode
        if health["live_tracks"] > 0:
            self._zero_track_alerted = False
        elif (not self._zero_track_alerted
              and self.engine.stats.get("detections_in", 0) > 0
              and len(self._frame_history) >= 3):
            last3 = self._frame_history[-3:]
            if all(h["health"]["live_tracks"] == 0 for h in last3):
                self._zero_track_alerted = True
                act = AgentAction(
                    timestamp=ts, phase="realtime", tool="alert",
                    observation="Zero live tracks for 3 consecutive frames",
                    reasoning="Camera may be obscured, lens flare, or Module A failure",
                    action="Logged alert: potential sensor/detector failure — Module D should notify operator",
                )
                new_actions.append(act)
                _agent_logger.warning("frame %d: ALERT — %s", frame_idx, act.observation)

        self.actions.extend(new_actions)
        return new_actions

    # ======================================================================= #
    # POST-MISSION MODE: Comprehensive analysis after finalize_inventory()
    # ======================================================================= #
    def run_post_mission_analysis(self) -> Dict[str, Any]:
        """Comprehensive post-mission analysis — the agent's main reasoning loop.

        Runs after ``engine.finalize_inventory()``. Calls all tool functions,
        cross-checks results, and produces a full inspection report with
        maintenance recommendations and re-inspection waypoints.

        If an ``llm_callback`` is configured, the agent sends a structured
        prompt to the LLM for enhanced natural-language diagnosis. Otherwise,
        the built-in rule-based expert system is used.

        Returns
        -------
        dict
            Keys: ``report`` (Markdown string), ``health``, ``coverage``,
            ``defect_summary``, ``anomalies``, ``reinspection_plan``,
            ``actions`` (list of AgentAction dicts), ``flagged_targets``.
        """
        ts = _dt.datetime.now().isoformat()

        # Step 1: Gather observations from all tools
        health = self.get_tracking_health()
        coverage = self.get_coverage_analysis()
        defect_sum = self.get_defect_summary()
        anomalies = self.cross_check_anomalies()
        reinspect = self.plan_reinspection()

        self.actions.append(AgentAction(
            timestamp=ts, phase="post_mission", tool="get_tracking_health",
            observation=f"Status={health['status']}, {health['total_tracks']} tracks, "
                        f"frag={health['fragmentation_rate']}",
            reasoning="Assess overall tracking quality for the completed mission",
            action="Collected tracking health metrics",
            result=health,
        ))
        self.actions.append(AgentAction(
            timestamp=ts, phase="post_mission", tool="get_coverage_analysis",
            observation=f"Coverage={coverage.get('coverage_pct', '?')}%, "
                        f"panels={coverage['panels_found']}",
            reasoning="Determine if the flight path covered all expected panels",
            action=coverage.get("recommendation", "Analysis complete"),
            result=coverage,
        ))
        self.actions.append(AgentAction(
            timestamp=ts, phase="post_mission", tool="get_defect_summary",
            observation=f"{defect_sum['total_defects']} defects, rate={defect_sum['defect_rate_pct']}%",
            reasoning="Categorize defects for maintenance planning",
            action=defect_sum.get("alert") or "Defect summary compiled",
            result=defect_sum,
        ))

        # Step 2: Flag suspicious targets
        flag_ids: List[int] = []
        for a in anomalies:
            if a["severity"] == "warning":
                flag_ids.append(a["catalog_id"])
        flagged = {}
        if flag_ids:
            flagged = self.flag_targets_for_review(flag_ids, reason="Agent anomaly cross-check")
            self.actions.append(AgentAction(
                timestamp=ts, phase="post_mission", tool="flag_targets_for_review",
                observation=f"{len(anomalies)} anomalies found, {len(flag_ids)} warnings",
                reasoning="Targets with anomalies should be manually verified by the operator",
                action=f"Flagged {flagged['flagged_count']} targets for human review",
                result=flagged,
            ))

        # Step 3: LLM-enhanced reasoning (if available)
        llm_insight = None
        if self.llm_callback is not None:
            prompt = (
                "You are an expert solar PV inspection engineer. Analyze this drone inspection data "
                "and provide a brief executive summary with key findings and recommendations.\n\n"
                f"Tracking Health: {json.dumps(health, indent=2)}\n"
                f"Coverage: {json.dumps(coverage, indent=2, default=str)}\n"
                f"Defect Summary: {json.dumps(defect_sum, indent=2)}\n"
                f"Anomalies: {json.dumps(anomalies, indent=2)}\n"
                f"Re-inspection Plan: {reinspect['total_waypoints']} waypoints "
                f"({reinspect['critical']} critical)\n"
            )
            try:
                llm_insight = self.llm_callback(prompt)
                self.actions.append(AgentAction(
                    timestamp=ts, phase="post_mission", tool="llm_analysis",
                    observation="Sent structured observation to LLM for enhanced diagnosis",
                    reasoning="LLM can provide natural-language executive summary and nuanced diagnosis",
                    action="Received LLM insight",
                    result=llm_insight[:200] if llm_insight else None,
                ))
            except Exception as exc:  # noqa: BLE001
                _agent_logger.warning("LLM callback failed: %s — using rule-based fallback", exc)

        # Step 4: Generate the report
        report = self.generate_inspection_report()
        if llm_insight:
            report += f"\n\n## 7. AI Executive Summary (LLM)\n\n{llm_insight}\n"

        self.actions.append(AgentAction(
            timestamp=ts, phase="post_mission", tool="generate_inspection_report",
            observation=f"Report generated: {len(report)} characters",
            reasoning="Compile all analysis into a single actionable document for Module D / asset managers",
            action="Inspection report ready",
        ))

        return {
            "report": report,
            "health": health,
            "coverage": coverage,
            "defect_summary": defect_sum,
            "anomalies": anomalies,
            "reinspection_plan": reinspect,
            "flagged_targets": flagged,
            "actions": [a.to_dict() for a in self.actions],
        }

    # ======================================================================= #
    # Export helpers
    # ======================================================================= #
    def export_report(self, output_path: Union[str, Path]) -> Path:
        """Run post-mission analysis and save the Markdown report to a file."""
        result = self.run_post_mission_analysis()
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(result["report"], encoding="utf-8")
        _agent_logger.info("inspection report saved to %s", out)
        return out

    def export_actions_log(self, output_path: Union[str, Path]) -> Path:
        """Export the agent's decision log as JSON for auditability."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([a.to_dict() for a in self.actions], indent=2), encoding="utf-8")
        return out


# --------------------------------------------------------------------------- #
# GeoJSON validator
# --------------------------------------------------------------------------- #
def validate_geojson_file(path: Union[str, Path]) -> List[str]:
    """Return a list of problems (empty list == valid)."""
    errs: List[str] = []
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [f"cannot parse JSON: {exc}"]
    if data.get("type") != "FeatureCollection":
        errs.append("top-level type is not FeatureCollection")
    feats = data.get("features")
    if not isinstance(feats, list):
        return errs + ["'features' missing or not a list"]

    def check_pos(pos: Any, where: str) -> None:
        if (not isinstance(pos, list) or len(pos) < 2 or not all(isinstance(x, (int, float)) for x in pos[:2])):
            errs.append(f"{where}: bad position {pos!r}")
        elif not (-180 <= pos[0] <= 180 and -90 <= pos[1] <= 90):
            errs.append(f"{where}: lon/lat out of range {pos[:2]} (is the order [lon, lat]?)")

    for i, f in enumerate(feats):
        where = f"feature[{i}]"
        if f.get("type") != "Feature":
            errs.append(f"{where}: type != Feature")
        g = f.get("geometry") or {}
        if g.get("type") == "Point":
            check_pos(g.get("coordinates"), where)
        elif g.get("type") == "Polygon":
            ring = (g.get("coordinates") or [[]])[0]
            if len(ring) < 4 or ring[0] != ring[-1]:
                errs.append(f"{where}: polygon ring not closed / too short")
            for pos in ring:
                check_pos(pos, where)
        else:
            errs.append(f"{where}: unsupported geometry {g.get('type')!r}")
        props = f.get("properties") or {}
        for key in ("class_name", "latitude", "longitude", "width_m", "length_m", "confidence"):
            if key not in props:
                errs.append(f"{where}: property '{key}' missing")
    return errs


# =========================================================================== #
# Self-test harness
# =========================================================================== #
def _check(name: str, ok: bool, detail: str, results: List[bool]) -> None:
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<52s} {detail}")


def run_geometry_checks() -> bool:
    """Closed-form checks of the ray casting (independent of the simulator below)."""
    print("\n=== 1. Direct-georeferencing geometry checks (closed-form expectations) ===")
    cam = CameraIntrinsics(8.8, 13.2, 9.9, 4000, 3000)
    geo = DirectGeoreferencer(cam)
    lat0, lon0, alt = 2.3138, 102.3190, 30.0
    res: List[bool] = []

    def pose(**kw: float) -> DronePose:
        base = dict(latitude=lat0, longitude=lon0, altitude_m=alt, gimbal_pitch=-90.0)
        base.update(kw)
        return DronePose(**base)  # type: ignore[arg-type]

    # A. nadir, principal point -> directly below
    p = pose()
    ne = geo.pixel_to_ground_ned(cam.cx, cam.cy, p)
    _check("A. nadir centre pixel lands under the drone", ne is not None and math.hypot(*ne) < 1e-6,
           f"N,E = {ne}", res)

    # B. nadir off-centre: right -> East, up in image -> North (heading North)
    du, dv = 200.0, -300.0
    ne = geo.pixel_to_ground_ned(cam.cx + du, cam.cy + dv, p)
    exp_e, exp_n = du / cam.fx * alt, -dv / cam.fy * alt
    _check("B. nadir off-centre pixel (pinhole closed form)",
           ne is not None and abs(ne[0] - exp_n) < 1e-6 and abs(ne[1] - exp_e) < 1e-6,
           f"got ({ne[0]:.4f},{ne[1]:.4f}) exp ({exp_n:.4f},{exp_e:.4f})" if ne else "None", res)

    # C. gimbal -45 deg, heading North -> hits alt metres ahead
    ne = geo.pixel_to_ground_ned(cam.cx, cam.cy, pose(gimbal_pitch=-45.0))
    _check("C. gimbal -45 deg: centre ray hits alt metres North",
           ne is not None and abs(ne[0] - alt) < 1e-6 and abs(ne[1]) < 1e-6,
           f"N,E = ({ne[0]:.4f},{ne[1]:.4f})" if ne else "None", res)

    # D. heading East (90) with gimbal -45 -> alt metres East
    ne = geo.pixel_to_ground_ned(cam.cx, cam.cy, pose(gimbal_pitch=-45.0, yaw=90.0))
    _check("D. yaw 90 deg + gimbal -45: centre ray hits alt metres East",
           ne is not None and abs(ne[1] - alt) < 1e-6 and abs(ne[0]) < 1e-6,
           f"N,E = ({ne[0]:.4f},{ne[1]:.4f})" if ne else "None", res)

    # E. positive roll (right wing down), nadir gimbal -> camera sees the LEFT (West) side
    ne = geo.pixel_to_ground_ned(cam.cx, cam.cy, pose(roll=10.0))
    exp = -alt * math.tan(math.radians(10.0))
    _check("E. roll +10 deg shifts footprint West by alt*tan(10)",
           ne is not None and abs(ne[1] - exp) < 1e-6, f"E = {ne[1]:.4f} exp {exp:.4f}" if ne else "None", res)

    # F. ray parallel to the ground -> None, never an exception / division by zero
    r1 = geo.pixel_to_gps(cam.cx, cam.cy, pose(gimbal_pitch=0.0))
    r2 = geo.pixel_to_gps(cam.cx, 5.0, pose(gimbal_pitch=-20.0))   # top of image looks above the horizon
    _check("F. horizon / sky rays return None safely", r1 is None and r2 is None, f"{r1}, {r2}", res)

    # G. pixel -> GPS -> pixel round trip on an oblique, rolled, yawed pose
    pz = pose(gimbal_pitch=-60.0, yaw=37.0, pitch=2.0, roll=-3.0, gimbal_yaw=5.0)
    worst = 0.0
    for (u, v) in ((100, 2000), (2000, 1500), (3900, 2900), (500, 2500)):
        g = geo.pixel_to_gps(u, v, pz)
        back = geo.gps_to_pixel(*g, pz) if g else None
        worst = max(worst, math.hypot(back[0] - u, back[1] - v) if back else 1e9)
    _check("G. pixel->GPS->pixel round trip", worst < 1e-3, f"max error {worst:.2e} px", res)

    # H. NED -> WGS84 consistency against Haversine (100 m N + 60 m E => 116.62 m)
    lat, lon = geo.ned_to_gps(lat0, lon0, 100.0, 60.0)
    hd = haversine_m(lat0, lon0, lat, lon)
    _check("H. NED->WGS84 vs Haversine (100 N, 60 E)", abs(hd - math.hypot(100, 60)) < 0.05,
           f"{hd:.3f} m vs {math.hypot(100, 60):.3f} m", res)

    # I. oblique-corrected dimensions on a nadir view equal GSD scaling
    bb = (1000.0, 1000.0, 1200.0, 1150.0)
    w, l = geo.bbox_to_dimensions(bb, p)
    gx, gy = cam.gsd_nadir_xy(alt)
    _check("I. nadir bbox dims equal px * GSD", abs(w - 200 * gx) < 1e-3 and abs(l - 150 * gy) < 1e-3,
           f"w={w:.4f} (exp {200 * gx:.4f}), l={l:.4f} (exp {150 * gy:.4f}); GSD={cam.gsd_nadir(alt) * 100:.3f} cm/px", res)

    # J. camera calibration JSON round trip + K * K_inv = I
    tmp = Path("module_b_camera_calibration.json")
    cam.to_json(tmp)
    cam2 = CameraIntrinsics.from_json(tmp)
    prod = _mat_mul(cam.K, cam.K_inv)
    ident_ok = all(abs(prod[i][j] - (1.0 if i == j else 0.0)) < 1e-12 for i in range(3) for j in range(3))
    _check("J. K*K_inv = I and calibration JSON round trip", ident_ok and cam2 == cam, f"saved {tmp}", res)
    return all(res)


def _simulate_and_track(
    motion_compensation: bool,
    seed: int = 11,
    expected_panel_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Synthetic 30-frame northbound survey over a 4 x 5 panel block + one hotspot defect."""
    rng = random.Random(seed)
    cam = CameraIntrinsics(8.8, 13.2, 9.9, 4000, 3000)
    lat0, lon0 = 2.3138, 102.3190
    truth = DirectGeoreferencer(cam)

    # Ground truth: 4 columns (E-W pitch 1.1 m) x 5 rows (N-S pitch 2.0 m); panel 1.0 m x 1.7 m
    gt: List[Dict[str, Any]] = []
    for r in range(5):
        for c in range(4):
            gt.append(dict(name=f"P{r}{c}", cls=(0, "panel"), n=r * 2.0, e=(c - 1.5) * 1.1, w=1.0, l=1.7))
    gt.append(dict(name="HOT", cls=(1, "hotspot"), n=4.2, e=-0.65, w=0.25, l=0.25))  # on panel P21
    for g in gt:
        g["corners_ne"] = [(g["n"] + g["l"] / 2, g["e"] - g["w"] / 2), (g["n"] + g["l"] / 2, g["e"] + g["w"] / 2),
                           (g["n"] - g["l"] / 2, g["e"] + g["w"] / 2), (g["n"] - g["l"] / 2, g["e"] - g["w"] / 2)]
        g["lat"], g["lon"] = truth.ned_to_gps(lat0, lon0, g["n"], g["e"])
        g["corners"] = [truth.ned_to_gps(lat0, lon0, n, e) for n, e in g["corners_ne"]]

    # Flight: northbound at 12 m AGL, 1.0 m between frames, gimbal -80 deg, attitude jitter
    n_frames = 30
    true_poses: List[DronePose] = []
    tele_poses: List[DronePose] = []
    for k in range(n_frames):
        n_m, e_m = -14.0 + 1.0 * k, 0.3 * math.sin(k / 3.0)
        la, lo = truth.ned_to_gps(lat0, lon0, n_m, e_m)
        tp = DronePose(la, lo, 12.0 + 0.1 * math.sin(k / 2.0), yaw=rng.uniform(-0.5, 0.5),
                       pitch=rng.uniform(-0.5, 0.5), roll=rng.uniform(-0.5, 0.5),
                       gimbal_pitch=-80.0, timestamp=k * 0.5)
        true_poses.append(tp)
        # telemetry = truth + sensor noise (RTK-grade GPS ~5 cm, IMU ~0.1 deg)
        nl, nn = truth.ned_to_gps(la, lo, rng.gauss(0, 0.05), rng.gauss(0, 0.05))
        tele_poses.append(replace(tp, latitude=nl, longitude=nn, altitude_m=tp.altitude_m + rng.gauss(0, 0.05),
                                  yaw=tp.yaw + rng.gauss(0, 0.1), pitch=tp.pitch + rng.gauss(0, 0.1),
                                  roll=tp.roll + rng.gauss(0, 0.1)))

    # Render detections from the TRUE poses
    frames: List[List[Tuple[int, BBox]]] = []
    for tp in true_poses:
        rot = truth.rotation_camera_to_ned(tp)
        dets: List[Tuple[int, BBox]] = []
        for gi, g in enumerate(gt):
            px = [truth.gps_to_pixel(la, lo, tp, rot) for la, lo in g["corners"]]
            if any(p_ is None for p_ in px):
                continue
            us, vs = [p_[0] for p_ in px], [p_[1] for p_ in px]  # type: ignore[index]
            if min(us) < 10 or min(vs) < 10 or max(us) > cam.image_w - 10 or max(vs) > cam.image_h - 10:
                continue
            dets.append((gi, (min(us), min(vs), max(us), max(vs))))
        frames.append(dets)

    # Forced dropout: panel P22 vanishes for 5 middle frames (> max_misses=3) -> its track must break
    victim = next(i for i, g in enumerate(gt) if g["name"] == "P22")
    vis = [k for k, d in enumerate(frames) if any(gi == victim for gi, _ in d)]
    drop = set(vis[3:7]) if len(vis) >= 10 else set()   # 4 consecutive misses > max_misses (3)

    engine = ModuleB_Engine(cam, TrackerConfig(max_misses=3, use_motion_compensation=motion_compensation))
    supervisor = AgenticSupervisor(engine, expected_panel_count=expected_panel_count) if expected_panel_count else None
    n_det_total = 0
    for k, dets in enumerate(frames):
        raw = []
        for gi, (x1, y1, x2, y2) in dets:
            if (gi == victim and k in drop) or rng.random() < 0.04:      # forced + random misses
                continue
            nz = lambda: rng.gauss(0, 1.5)  # noqa: E731  (1.5 px detector jitter)
            cid, cname = gt[gi]["cls"]
            raw.append([x1 + nz(), y1 + nz(), x2 + nz(), y2 + nz(), rng.uniform(0.6, 0.98), cid, cname])
        n_det_total += len(raw)
        engine.process_frame(k, raw, tele_poses[k])
        if supervisor is not None:
            supervisor.observe_frame(k)
    catalog = engine.finalize_inventory(dedup_threshold_m=0.9)
    return dict(engine=engine, catalog=catalog, gt=gt, victim=victim, drop=drop, detections=n_det_total,
                n_frames=n_frames, supervisor=supervisor)


def run_tracking_demo(output_geojson: Path) -> bool:
    print("\n=== 2. Synthetic survey: tracking + georeferencing + de-duplication ===")
    res: List[bool] = []
    run = _simulate_and_track(motion_compensation=True, expected_panel_count=20)
    engine: ModuleB_Engine = run["engine"]
    catalog: List[TrackedTarget] = run["catalog"]
    gt: List[Dict[str, Any]] = run["gt"]
    cam = engine.camera
    print(f"  frames={run['n_frames']}  detections fed={run['detections']}  "
          f"GSD@12m nadir={cam.gsd_nadir(12.0) * 100:.3f} cm/px  "
          f"forced-dropout frames for P22={sorted(run['drop'])}")

    # match catalog <-> ground truth (nearest unused same-class object within 0.5 m)
    used: set = set()
    rows = []
    errs: List[Tuple[int, float, float, float]] = []   # (class_id, pos_m, rel_w, rel_l)
    for t in catalog:
        best, best_d = None, 1e9
        for gi, g in enumerate(gt):
            if gi in used or g["cls"][0] != t.class_id:
                continue
            d = haversine_m(t.latitude, t.longitude, g["lat"], g["lon"])
            if d < best_d:
                best, best_d = gi, d
        matched = best is not None and best_d < 0.5
        if matched:
            used.add(best)
            errs.append((t.class_id, best_d, abs(t.width_m - gt[best]["w"]) / gt[best]["w"],
                         abs(t.length_m - gt[best]["l"]) / gt[best]["l"]))
        rows.append((t, gt[best]["name"] if matched else "?", best_d))

    print("\n  Cat  Class     Conf  Sev   Latitude      Longitude     W(m)   L(m)  Hits Frames  Tracks   Truth  Err(cm)")
    print("  " + "-" * 112)
    for t, name, d in rows:
        tracks = "+".join(str(i) for i in t.merged_track_ids)
        print(f"  {t.catalog_id:>3}  {t.class_name:<9s} {t.confidence:>4.2f}  {t.severity:>3}  "
              f"{t.latitude:>11.7f}  {t.longitude:>12.7f}  {t.width_m:>5.2f}  {t.length_m:>5.2f}  "
              f"{t.hits:>4}  {t.first_frame:>2}-{t.last_frame:<2}  {tracks:<7s}  {name:<5s} {d * 100:>6.1f}")

    n_expected = len(gt)
    victim_name = gt[run["victim"]]["name"]
    victim_row = next((t for t, name, _ in rows if name == victim_name), None)
    mean_pos = sum(e[1] for e in errs) / max(len(errs), 1)
    max_pos = max((e[1] for e in errs), default=1e9)
    mw = max((e[2] for e in errs if e[0] == 0), default=1e9)
    ml = max((e[3] for e in errs if e[0] == 0), default=1e9)
    print()
    _check("forced dropout scenario actually triggered", len(run["drop"]) >= 4,
           f"{victim_name} hidden in frames {sorted(run['drop'])}", res)
    _check("catalog size equals ground truth (20 panels + 1 hotspot)", len(catalog) == n_expected,
           f"{len(catalog)} vs {n_expected}", res)
    _check("every catalog entry matched a distinct true object", len(used) == n_expected,
           f"{len(used)} matched", res)
    _check("position error mean < 15 cm, max < 40 cm", mean_pos < 0.15 and max_pos < 0.40,
           f"mean {mean_pos * 100:.1f} cm, max {max_pos * 100:.1f} cm", res)
    _check("panel dimensions within 8 % of 1.0 x 1.7 m", mw < 0.08 and ml < 0.08,
           f"max rel. err width {mw * 100:.1f} %, length {ml * 100:.1f} %", res)
    _check("broken track (forced dropout) re-merged by de-duplication",
           victim_row is not None and len(victim_row.merged_track_ids) >= 2,
           f"{victim_name} catalog entry merges tracks {victim_row.merged_track_ids if victim_row else None}", res)
    _check("hotspot kept separate from the panel beneath it",
           sum(1 for t in catalog if t.class_name == "hotspot") == 1, "class-aware clustering", res)

    # Ego-motion ablation
    print("\n  Ego-motion ablation (same data, same seed):")
    nomc = _simulate_and_track(motion_compensation=False)
    raw_on, raw_off = len(engine.tracker.tracks), len(nomc["engine"].tracker.tracks)
    print(f"    raw tracks WITH footprint re-projection : {raw_on:>3}  -> catalog {len(catalog)}")
    print(f"    raw tracks WITHOUT (plain last-bbox IoU) : {raw_off:>3}  -> catalog {len(nomc['catalog'])}")
    _check("motion compensation reduces ID fragmentation", raw_on < raw_off, f"{raw_on} < {raw_off}", res)

    # GeoJSON
    out = engine.export_geojson(output_geojson)
    problems = validate_geojson_file(out)
    n_feat = len(json.loads(out.read_text(encoding="utf-8"))["features"])
    _check("GeoJSON written and valid (RFC 7946 structure)", not problems and n_feat == len(catalog),
           f"{out} ({n_feat} features) {problems[:2] if problems else ''}", res)

    # Excel export
    xls_out = engine.export_excel(output_geojson.with_suffix(".xls"))
    csv_out = engine.export_excel(output_geojson.with_suffix(".csv"), fmt="csv")
    _check("Excel .xls workbook exported", xls_out.exists() and xls_out.stat().st_size > 100,
           f"{xls_out} ({xls_out.stat().st_size:,} bytes)", res)
    _check("Excel-compatible CSV exported", csv_out.exists() and csv_out.stat().st_size > 100,
           f"{csv_out} ({csv_out.stat().st_size:,} bytes)", res)

    # Pipeline exports & AgenticSupervisor checks
    print("\n=== 3. Pipeline integration & Agentic AI Supervisor checks ===")
    # Check Module A dict / candidate ID ingestion
    mod_a_det = Detection.coerce({
        "panel_id_candidate": "cand_P01",
        "class": "Dirty or soiled",
        "confidence": 0.91,
        "pixel_coordinates": [100, 200, 300, 400],
    })
    _check("Module A packet coercion (candidate ID & condition)",
           mod_a_det.candidate_id == "cand_P01" and engine.severity_of(mod_a_det.class_name) == 1,
           f"cand={mod_a_det.candidate_id}, sev={engine.severity_of(mod_a_det.class_name)}", res)

    # Folium / Leaflet HTML map ("Pin it on the map!")
    map_out = engine.export_folium_map(output_geojson.with_name("module_b_map.html"))
    map_text = map_out.read_text(encoding="utf-8")
    _check("Interactive map HTML exported (GeoJSON -> Map)",
           map_out.exists() and "FeatureCollection" in map_text,
           f"{map_out} ({map_out.stat().st_size:,} bytes)", res)

    # AgenticSupervisor real-time (observed per frame) + post-mission analysis
    supervisor: AgenticSupervisor = run["supervisor"]
    analysis = supervisor.run_post_mission_analysis()
    _check("AgenticSupervisor coverage & defect analysis",
           analysis["coverage"]["coverage_pct"] == 100.0 and analysis["defect_summary"]["total_defects"] == 1,
           f"cov={analysis['coverage']['coverage_pct']}%, defects={analysis['defect_summary']['total_defects']}", res)

    # Re-inspection target destinations -> Module C
    dest_out = engine.export_target_destinations(
        output_geojson.with_name("module_b_target_destinations.json"), supervisor=supervisor
    )
    dest_data = json.loads(dest_out.read_text(encoding="utf-8"))
    _check("Module B -> Module C target destinations exported",
           dest_data["waypoint_count"] >= 2,
           f"{dest_out} ({dest_data['waypoint_count']} waypoints)", res)

    # Integrated Mission Data -> Module D
    mod_d_out = engine.export_module_d_payload(
        output_geojson.with_name("module_d_mission_payload.json"), supervisor=supervisor
    )
    mod_d_data = json.loads(mod_d_out.read_text(encoding="utf-8"))
    _check("Module B -> Module D mission payload & alerts exported",
           mod_d_data["alerts"]["alert_needed"] and mod_d_data["geolocation_mapping"]["metadata"]["feature_count"] == len(catalog),
           f"{mod_d_out} ({mod_d_data['alerts']['alert_count']} alerts)", res)

    report_out = output_geojson.with_name("module_b_inspection_report.md")
    report_out.write_text(analysis["report"], encoding="utf-8")
    actions_out = supervisor.export_actions_log(output_geojson.with_name("module_b_agent_actions.json"))
    _check("Agentic report & audit trail exported",
           report_out.exists() and actions_out.exists() and len(supervisor.actions) >= 4,
           f"{report_out.name}, {actions_out.name} ({len(supervisor.actions)} actions)", res)

    return all(res)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Module B self-test (georeferencing + tracking + dedup).")
    ap.add_argument("--output", default="module_b_inventory.geojson", help="GeoJSON output path")
    ap.add_argument("--verbose", action="store_true", help="enable debug logging")
    ap.add_argument("--pure-python", action="store_true", help="ignore NumPy/SciPy even if installed")
    args = ap.parse_args(argv)
    if args.pure_python:
        global _np, _scipy_lsa
        _np, _scipy_lsa = None, None
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    print("MODULE B self-test  |  solver:", "SciPy Hungarian" if _scipy_lsa else "pure-Python Hungarian")
    ok1 = run_geometry_checks()
    ok2 = run_tracking_demo(Path(args.output))
    print("\nRESULT:", "ALL CHECKS PASSED" if (ok1 and ok2) else "SOME CHECKS FAILED")
    return 0 if (ok1 and ok2) else 1


if __name__ == "__main__":
    sys.exit(main())
