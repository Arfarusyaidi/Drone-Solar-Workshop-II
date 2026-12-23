#!/usr/bin/env python3
"""
MODULE B (EDGE) - Geospatial Intelligence, Tracking and Spatial Analysis
=========================================================================
Autonomous drone solar-farm inspection system (UTeM Final Year Project).

Runs onboard a companion computer (Raspberry Pi / Jetson Nano class). Python 3.10+, STANDARD
LIBRARY ONLY, no network, no third-party packages.

Role in the unified pipeline (strict boundaries)
    Module A  detects panels / conditions in images           -> sends JSON packets to B
    Module B  (this file) georeferences, tracks, verifies, analyses the array, writes map data
    Module C  plans and flies the route, owns the drone         <- B sends mission constraints
    Module D  mission monitoring and the map dashboard (Folium) <- B writes GeoJSON / state JSON
    Module B never plans a route, never runs image inference, never draws a map.

Everything crosses module boundaries as plain JSON (dicts / lists / numbers / strings).

COORDINATE CONVENTIONS (read once)
    WGS84 latitude / longitude in degrees. GeoJSON order is [longitude, latitude].
    Heading / bearing: degrees CLOCKWISE from TRUE NORTH (East = 90).
    Altitude: metres above ground level (AGL). Angles in telemetry: DEGREES.
    Local frame ("NE"): metres North / East of the mission reference point. Built from WGS84
    ellipsoid radii of curvature at the reference latitude (a spherical Earth would add ~0.56 %
    north-south scale error at 2 deg latitude, i.e. ~0.5 m per 100 m).

    Camera frame : +X right, +Y down, +Z forward (optical axis). Pixel (u, v), origin top-left.
    Body frame   : FRD  (X forward, Y right, Z down), attached to the airframe.
    NED frame    : X north, Y east, Z down.
    Camera -> body fixed axis permutation C:  body_x = cam_z, body_y = cam_x, body_z = cam_y.
    Euler order  : ZYX (yaw about Z, then pitch about Y, then roll about X):  R = Rz(yaw) Ry(pitch) Rx(roll).
    Drone yaw    : 0 = North, + clockwise. Pitch + = nose up. Roll + = right wing down.
    Gimbal       : pitch 0 = horizon, -90 = straight down (nadir). Gimbal yaw/roll are RELATIVE to the
                   airframe by default; set gimbal_yaw_is_absolute=True for world-frame gimbal yaw
                   (then the drone yaw is subtracted).
    Chain        : d_NED = R_attitude * R_gimbal * C * normalize(K^-1 [u v 1]^T)
    Ground hit   : t = (altitude - mount_height) / d_down ;  North = t d_N ,  East = t d_E
                   (flat ground assumption; no terrain model).

NOT VERIFIED ON DRONE HARDWARE. All tests in this file use synthetic data. Positional accuracy on
a real flight is limited by the drone's GPS / attitude / timing, not by decimal places.
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import logging
import math
import os
import random
import sys
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import (Any, Callable, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union)

logger = logging.getLogger("module_b_edge")

SCHEMA_VERSION = "1.0"
WGS84_A = 6_378_137.0
WGS84_E2 = 0.00669437999014
SCENE_CLASSES = ("solar_grid", "partial_solar", "non_solar")
CLASSIFICATION_METHODS = ("yolo_cls", "mobilenetv3_int8", "cv_grid_fft", "tile_grid")

Vec3 = Tuple[float, float, float]
Mat3 = Tuple[Vec3, Vec3, Vec3]
BBox = Tuple[float, float, float, float]
NE = Tuple[float, float]
LatLon = Tuple[float, float]


# --------------------------------------------------------------------------- #
# Strict JSON helpers (never emit NaN / Infinity)
# --------------------------------------------------------------------------- #
def jsonable(obj: Any) -> Any:
    """Recursively convert to strict-JSON-safe primitives: non-finite floats become None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    if isinstance(obj, Mapping):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset, collections.deque)):
        return [jsonable(v) for v in obj]
    return str(obj)


def dumps_strict(obj: Any, indent: Optional[int] = None) -> str:
    return json.dumps(jsonable(obj), indent=indent, allow_nan=False, ensure_ascii=False,
                      separators=(",", ":") if indent is None else None)


def atomic_write_text(path: Union[str, Path], text: str) -> Path:
    """Write via temp file + fsync + os.replace so a power cut never leaves a half-written file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)
    return p


# --------------------------------------------------------------------------- #
# 3x3 linear algebra (pure Python)
# --------------------------------------------------------------------------- #
def _mat_mul(a: Mat3, b: Mat3) -> Mat3:
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))  # type: ignore


def _mat_vec(m: Mat3, v: Vec3) -> Vec3:
    return (m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2])


def _transpose(m: Mat3) -> Mat3:
    return tuple(tuple(m[j][i] for j in range(3)) for i in range(3))  # type: ignore


def rot_x(a: float) -> Mat3:
    c, s = math.cos(a), math.sin(a)
    return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))


def rot_y(a: float) -> Mat3:
    c, s = math.cos(a), math.sin(a)
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def rot_z(a: float) -> Mat3:
    c, s = math.cos(a), math.sin(a)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def euler_zyx(yaw_deg: float, pitch_deg: float, roll_deg: float) -> Mat3:
    """R = Rz(yaw) * Ry(pitch) * Rx(roll), angles in degrees."""
    return _mat_mul(_mat_mul(rot_z(math.radians(yaw_deg)), rot_y(math.radians(pitch_deg))),
                    rot_x(math.radians(roll_deg)))


def median(values: Sequence[float]) -> float:
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def bearing_to_unit(bearing_deg: float) -> NE:
    """Unit vector (north, east) of a compass bearing."""
    b = math.radians(bearing_deg)
    return math.cos(b), math.sin(b)


# --------------------------------------------------------------------------- #
# Local metric frame around a reference point
# --------------------------------------------------------------------------- #
class LocalFrame:
    """North/East metres around (lat0, lon0) using WGS84 radii of curvature (or a sphere if
    `radius` is given). Accurate to well under a millimetre per 100 m for areas of a few km."""

    __slots__ = ("lat0", "lon0", "kn", "ke")

    def __init__(self, lat0: float, lon0: float, radius: Optional[float] = None) -> None:
        self.lat0, self.lon0 = lat0, lon0
        phi = math.radians(lat0)
        if radius is None:
            s = math.sin(phi)
            w = math.sqrt(1.0 - WGS84_E2 * s * s)
            m_rad = WGS84_A * (1.0 - WGS84_E2) / (w ** 3)     # meridional radius of curvature
            n_rad = WGS84_A / w                                # prime-vertical radius
        else:
            m_rad = n_rad = radius
        self.kn = m_rad * math.pi / 180.0                      # metres per degree of latitude
        self.ke = n_rad * math.cos(phi) * math.pi / 180.0      # metres per degree of longitude

    def to_ne(self, lat: float, lon: float) -> NE:
        return (lat - self.lat0) * self.kn, wrap180(lon - self.lon0) * self.ke

    def to_ll(self, n: float, e: float) -> LatLon:
        return self.lat0 + n / self.kn, self.lon0 + e / self.ke


EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float, radius_m: float = EARTH_RADIUS_M) -> float:
    """Great-circle distance on a sphere (kept for API compatibility; the engine uses LocalFrame)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2.0) ** 2
    return 2.0 * radius_m * math.asin(min(1.0, math.sqrt(a)))


# --------------------------------------------------------------------------- #
# Planar geometry helpers (local metres)
# --------------------------------------------------------------------------- #
def polygon_area(poly: Sequence[NE]) -> float:
    """Signed area in the (east, north) plane: positive for counter-clockwise rings."""
    a = 0.0
    for i in range(len(poly)):
        n1, e1 = poly[i]
        n2, e2 = poly[(i + 1) % len(poly)]
        a += e1 * n2 - e2 * n1
    return 0.5 * a


def point_in_polygon(n: float, e: float, poly: Sequence[NE]) -> bool:
    """Ray casting (boundary counts as inside for points exactly on a vertex is not guaranteed)."""
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        ni, ei = poly[i]
        nj, ej = poly[j]
        if (ei > e) != (ej > e) and n < (nj - ni) * (e - ei) / (ej - ei) + ni:
            inside = not inside
        j = i
    return inside


def _seg_intersect(a: NE, b: NE, c: NE, d: NE) -> bool:
    def orient(p: NE, q: NE, r: NE) -> float:
        return (q[1] - p[1]) * (r[0] - p[0]) - (q[0] - p[0]) * (r[1] - p[1])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def polygons_intersect(p: Sequence[NE], q: Sequence[NE]) -> bool:
    """True if two simple polygons overlap (any vertex inside the other, or any edges cross)."""
    if any(point_in_polygon(n, e, q) for n, e in p) or any(point_in_polygon(n, e, p) for n, e in q):
        return True
    for i in range(len(p)):
        for j in range(len(q)):
            if _seg_intersect(p[i], p[(i + 1) % len(p)], q[j], q[(j + 1) % len(q)]):
                return True
    return False


def polygon_is_simple(poly: Sequence[NE]) -> bool:
    n = len(poly)
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            if _seg_intersect(poly[i], poly[(i + 1) % n], poly[j], poly[(j + 1) % n]):
                return False
    return True


def bbox_of(points: Iterable[NE]) -> Tuple[float, float, float, float]:
    ns, es = [], []
    for n, e in points:
        ns.append(n)
        es.append(e)
    return min(ns), min(es), max(ns), max(es)


class GridIndex:
    """Uniform hash grid for radius queries; keeps neighbour searches O(1) per point."""

    __slots__ = ("cell", "cells", "pts")

    def __init__(self, cell_m: float) -> None:
        self.cell = max(float(cell_m), 1e-6)
        self.cells: Dict[Tuple[int, int], List[int]] = {}
        self.pts: List[NE] = []

    def add(self, n: float, e: float) -> int:
        idx = len(self.pts)
        self.pts.append((n, e))
        self.cells.setdefault((math.floor(n / self.cell), math.floor(e / self.cell)), []).append(idx)
        return idx

    def near(self, n: float, e: float, r: float) -> List[int]:
        reach = int(math.ceil(r / self.cell))
        cn, ce = math.floor(n / self.cell), math.floor(e / self.cell)
        out: List[int] = []
        r2 = r * r
        for dn in range(-reach, reach + 1):
            for de in range(-reach, reach + 1):
                for j in self.cells.get((cn + dn, ce + de), ()):
                    pn, pe = self.pts[j]
                    if (pn - n) ** 2 + (pe - e) ** 2 <= r2:
                        out.append(j)
        return out


# --------------------------------------------------------------------------- #
# Assignment solver (Hungarian / Kuhn-Munkres, pure Python)
# --------------------------------------------------------------------------- #
def _hungarian(cost: List[List[float]]) -> List[int]:
    """Min-cost assignment for an n x m matrix with n <= m. Returns the column of each row."""
    n, m = len(cost), len(cost[0])
    inf = float("inf")
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    p, way = [0] * (m + 1), [0] * (m + 1)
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
    """Optimal (row, col) pairs minimising total cost; rectangular matrices allowed."""
    if not cost or not cost[0]:
        return []
    n, m = len(cost), len(cost[0])
    if n <= m:
        return [(i, j) for i, j in enumerate(_hungarian(cost)) if j >= 0]
    tr = [[cost[i][j] for i in range(n)] for j in range(m)]
    return [(i, j) for j, i in enumerate(_hungarian(tr)) if i >= 0]


# --------------------------------------------------------------------------- #
# CameraIntrinsics
# --------------------------------------------------------------------------- #
@dataclass
class CameraIntrinsics:
    """Pinhole camera from physical lens / sensor parameters.
    fx = f/sensor_w * image_w ; fy = f/sensor_h * image_h ; principal point defaults to the centre."""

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
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"CameraIntrinsics.{name} must be a positive finite number, got {val!r}")
        if self.cx is None or (isinstance(self.cx, float) and math.isnan(self.cx)):
            self.cx = self.image_w / 2.0
        if self.cy is None or (isinstance(self.cy, float) and math.isnan(self.cy)):
            self.cy = self.image_h / 2.0

    @property
    def fx(self) -> float:
        return (self.focal_length_mm / self.sensor_width_mm) * self.image_w

    @property
    def fy(self) -> float:
        return (self.focal_length_mm / self.sensor_height_mm) * self.image_h

    @property
    def K(self) -> Mat3:
        return ((self.fx, 0.0, self.cx), (0.0, self.fy, self.cy), (0.0, 0.0, 1.0))

    @property
    def K_inv(self) -> Mat3:
        fx, fy = self.fx, self.fy
        return ((1.0 / fx, 0.0, -self.cx / fx), (0.0, 1.0 / fy, -self.cy / fy), (0.0, 0.0, 1.0))

    def gsd_nadir_xy(self, altitude_m: float) -> Tuple[float, float]:
        """Nadir ground sample distance [m/px] along image X and Y."""
        return ((altitude_m * self.sensor_width_mm) / (self.focal_length_mm * self.image_w),
                (altitude_m * self.sensor_height_mm) / (self.focal_length_mm * self.image_h))

    def gsd_nadir(self, altitude_m: float) -> float:
        return self.gsd_nadir_xy(altitude_m)[0]

    def half_diagonal_fov_deg(self) -> float:
        d = math.hypot(self.sensor_width_mm, self.sensor_height_mm) / 2.0
        return math.degrees(math.atan2(d, self.focal_length_mm))

    def pixel_to_camera_ray(self, u: float, v: float) -> Vec3:
        r = _mat_vec(self.K_inv, (u, v, 1.0))
        n = math.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2)
        return (r[0] / n, r[1] / n, r[2] / n)

    def camera_to_pixel(self, p: Vec3) -> Optional[Tuple[float, float]]:
        if p[2] <= 1e-9:
            return None
        return (self.fx * p[0] / p[2] + self.cx, self.fy * p[1] / p[2] + self.cy)

    def scaled(self, new_w: int, new_h: int) -> "CameraIntrinsics":
        sx, sy = new_w / self.image_w, new_h / self.image_h
        return CameraIntrinsics(self.focal_length_mm, self.sensor_width_mm, self.sensor_height_mm,
                                new_w, new_h, self.cx * sx, self.cy * sy)

    def to_dict(self) -> Dict[str, Any]:
        return {"focal_length_mm": self.focal_length_mm, "sensor_width_mm": self.sensor_width_mm,
                "sensor_height_mm": self.sensor_height_mm, "image_w": self.image_w, "image_h": self.image_h,
                "cx": self.cx, "cy": self.cy}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CameraIntrinsics":
        keys = ("focal_length_mm", "sensor_width_mm", "sensor_height_mm", "image_w", "image_h", "cx", "cy")
        return cls(**{k: data[k] for k in keys if k in data and data[k] is not None})


# --------------------------------------------------------------------------- #
# DronePose and Detection
# --------------------------------------------------------------------------- #
@dataclass
class DronePose:
    """Telemetry for one instant. ALL ANGLES IN DEGREES. altitude_m is above ground level."""

    latitude: float
    longitude: float
    altitude_m: float
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    gimbal_yaw: float = 0.0
    gimbal_pitch: float = -90.0
    gimbal_roll: float = 0.0
    timestamp: float = 0.0

    def is_valid(self) -> bool:
        vals = (self.latitude, self.longitude, self.altitude_m, self.yaw, self.pitch, self.roll,
                self.gimbal_yaw, self.gimbal_pitch, self.gimbal_roll, self.timestamp)
        try:
            return (all(isinstance(x, (int, float)) and math.isfinite(x) for x in vals) and self.altitude_m > 0.0
                    and -90.0 <= self.latitude <= 90.0 and -180.0 <= self.longitude <= 180.0)
        except TypeError:
            return False

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], default_timestamp: float = 0.0) -> "DronePose":
        def f(key: str, default: float) -> float:
            v = d.get(key, default)
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else math.nan
        ts = d.get("timestamp")
        return cls(f("latitude", math.nan), f("longitude", math.nan), f("altitude_m", math.nan),
                   f("yaw", 0.0), f("pitch", 0.0), f("roll", 0.0), f("gimbal_yaw", 0.0),
                   f("gimbal_pitch", -90.0), f("gimbal_roll", 0.0),
                   float(ts) if isinstance(ts, (int, float)) and math.isfinite(ts) and ts > 0 else default_timestamp)

    def to_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in ("latitude", "longitude", "altitude_m", "yaw", "pitch", "roll",
                                              "gimbal_yaw", "gimbal_pitch", "gimbal_roll", "timestamp")}


@dataclass(frozen=True)
class Detection:
    """One Module A detection: [x1, y1, x2, y2, confidence, class_id, class_name] in original pixels."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str
    a_panel_id: Optional[str] = None      # Module A "panel ID candidate" (kept separate from B's IDs)

    @property
    def bbox(self) -> BBox:
        return (self.x1, self.y1, self.x2, self.y2)

    @classmethod
    def coerce(cls, raw: Any) -> "Detection":
        """Accept a Detection, the 7-element list, or an object dict ({x1..} or {"bbox": [...]}).
        Raises ValueError for malformed input."""
        if isinstance(raw, Detection):
            return raw
        pid = None
        if isinstance(raw, Mapping):
            if "bbox" in raw:
                x1, y1, x2, y2 = raw["bbox"][:4]
            else:
                x1, y1, x2, y2 = raw["x1"], raw["y1"], raw["x2"], raw["y2"]
            conf, cid, cname = raw["confidence"], raw["class_id"], raw["class_name"]
            pid = raw.get("panel_id", raw.get("panel_id_candidate"))
        else:
            if not isinstance(raw, (list, tuple)) or len(raw) < 7:
                raise ValueError(f"detection needs 7 fields, got {raw!r}")
            x1, y1, x2, y2, conf, cid, cname = raw[:7]
        vals = [float(x1), float(y1), float(x2), float(y2), float(conf)]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("non-finite detection value")
        return cls(min(vals[0], vals[2]), min(vals[1], vals[3]), max(vals[0], vals[2]), max(vals[1], vals[3]),
                   vals[4], int(cid), str(cname), None if pid is None else str(pid))


# =========================================================================== #
# DIRECT GEOREFERENCING
# =========================================================================== #
MIN_DEPRESSION_DEG = 3.0       # rays shallower than this below the horizon are not intersected with the ground


@dataclass
class ErrorBudget:
    """A-priori 1-sigma error sources used to estimate position uncertainty. These are ASSUMED
    values for a typical consumer drone; replace them with your autopilot's reported accuracy."""

    gps_sigma_m: float = 1.5
    attitude_sigma_deg: float = 0.7
    gimbal_sigma_deg: float = 0.3
    altitude_sigma_m: float = 1.0
    pixel_sigma_px: float = 2.0


class FrameGeom:
    """Geometry that is identical for every detection in one frame; built once per accepted frame."""

    __slots__ = ("pose", "rot", "rot_t", "A", "n0", "e0", "alt_eff", "min_sin", "extra_sigma")

    def __init__(self, pose: DronePose, rot: Mat3, A: Mat3, n0: float, e0: float, alt_eff: float, min_sin: float):
        self.pose, self.rot, self.rot_t, self.A = pose, rot, _transpose(rot), A
        self.n0, self.e0, self.alt_eff, self.min_sin = n0, e0, alt_eff, min_sin
        self.extra_sigma = 0.0            # added position uncertainty, e.g. from delayed telemetry


class DirectGeoreferencer:
    """Pixel -> camera ray -> body -> NED -> ground plane -> WGS84 (see module docstring)."""

    _CAM_TO_BODY: Mat3 = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))

    def __init__(self, camera: CameraIntrinsics, *, camera_axis_remap: bool = True,
                 gimbal_yaw_is_absolute: bool = False, frame: Optional[LocalFrame] = None,
                 panel_mount_height_m: float = 0.0, min_depression_deg: float = MIN_DEPRESSION_DEG,
                 max_ground_range_m: Optional[float] = None, error_budget: Optional[ErrorBudget] = None) -> None:
        self.camera = camera
        self.camera_axis_remap = camera_axis_remap
        self.gimbal_yaw_is_absolute = gimbal_yaw_is_absolute
        self.frame = frame
        self.mount_h = max(0.0, panel_mount_height_m)
        self.min_sin = math.sin(math.radians(min_depression_deg))
        self.max_range = max_ground_range_m
        self.budget = error_budget or ErrorBudget()
        self.counters = {"rotation_builds": 0, "ground_rays": 0}

    # -- rotations ------------------------------------------------------------ #
    def rotation_gimbal(self, pose: DronePose) -> Mat3:
        g_yaw = pose.gimbal_yaw - (pose.yaw if self.gimbal_yaw_is_absolute else 0.0)
        return euler_zyx(g_yaw, pose.gimbal_pitch, pose.gimbal_roll)

    def rotation_attitude(self, pose: DronePose) -> Mat3:
        return euler_zyx(pose.yaw, pose.pitch, pose.roll)

    def rotation_camera_to_ned(self, pose: DronePose) -> Mat3:
        r = _mat_mul(self.rotation_attitude(pose), self.rotation_gimbal(pose))
        return _mat_mul(r, self._CAM_TO_BODY) if self.camera_axis_remap else r

    def camera_ray_ned(self, u: float, v: float, pose: DronePose, rot: Optional[Mat3] = None) -> Vec3:
        rot = rot if rot is not None else self.rotation_camera_to_ned(pose)
        return _mat_vec(rot, self.camera.pixel_to_camera_ray(u, v))

    # -- per-frame precomputation ------------------------------------------------- #
    def make_frame_geom(self, pose: DronePose, frame: Optional[LocalFrame] = None) -> Optional[FrameGeom]:
        """Build the rotation matrices once per frame. None if the pose is unusable."""
        if not pose.is_valid():
            return None
        alt_eff = pose.altitude_m - self.mount_h
        if alt_eff <= 0.5:
            return None
        self.counters["rotation_builds"] += 1
        rot = self.rotation_camera_to_ned(pose)
        fr = frame or self.frame
        n0, e0 = fr.to_ne(pose.latitude, pose.longitude) if fr is not None else (0.0, 0.0)
        return FrameGeom(pose, rot, _mat_mul(rot, self.camera.K_inv), n0, e0, alt_eff, self.min_sin)

    # -- ground intersection (fast path, local metres) --------------------------------- #
    def ground_point(self, g: FrameGeom, u: float, v: float) -> Optional[Tuple[float, float, float, float]]:
        """(north, east, slant_range, sin_depression) of the ground point seen at pixel (u, v), in the
        frame's local NE coordinates; None if the ray does not hit the ground plane steeply enough."""
        A = g.A
        dx = A[0][0] * u + A[0][1] * v + A[0][2]
        dy = A[1][0] * u + A[1][1] * v + A[1][2]
        dz = A[2][0] * u + A[2][1] * v + A[2][2]
        if dz <= 0.0:
            return None
        norm = math.sqrt(dx * dx + dy * dy + dz * dz)
        sin_dep = dz / norm
        if sin_dep < g.min_sin:
            return None
        t = g.alt_eff / dz
        if self.max_range is not None and t * math.hypot(dx, dy) > self.max_range:
            return None
        self.counters["ground_rays"] += 1
        return g.n0 + t * dx, g.e0 + t * dy, t * norm, sin_dep

    def project_ne(self, g: FrameGeom, n: float, e: float) -> Optional[Tuple[float, float]]:
        """Inverse: project a point on the object plane (local NE) into the image of this frame."""
        r = g.rot_t
        vn, ve, vd = n - g.n0, e - g.e0, g.alt_eff
        xc = r[0][0] * vn + r[0][1] * ve + r[0][2] * vd
        yc = r[1][0] * vn + r[1][1] * ve + r[1][2] * vd
        zc = r[2][0] * vn + r[2][1] * ve + r[2][2] * vd
        if zc <= 1e-9:
            return None
        cam = self.camera
        return cam.fx * xc / zc + cam.cx, cam.fy * yc / zc + cam.cy

    def sigma_position(self, slant_m: float, sin_dep: float) -> float:
        """A-priori 1-sigma horizontal position error [m] from the ErrorBudget (NOT a measured accuracy)."""
        b = self.budget
        s = max(sin_dep, 0.2)
        ang = math.radians(math.hypot(b.attitude_sigma_deg, b.gimbal_sigma_deg))
        e_ang = slant_m * ang / s
        e_pix = slant_m * b.pixel_sigma_px / self.camera.fx / s
        e_alt = b.altitude_sigma_m * math.sqrt(max(0.0, 1.0 - s * s)) / s
        return math.sqrt(b.gps_sigma_m ** 2 + e_ang ** 2 + e_pix ** 2 + e_alt ** 2)

    def footprint_polygon(self, g: FrameGeom, margin_frac: float = 0.0) -> Optional[List[NE]]:
        """Ground polygon (local NE) seen by the image, TL,TR,BR,BL. Corners whose ray would miss the
        ground (horizon / sky) are pulled toward the image centre until the ray hits, so the result is
        the visible ground area, not an invented one. `margin_frac` shrinks the image border."""
        cam = self.camera
        mx, my = margin_frac * cam.image_w, margin_frac * cam.image_h
        centre = (cam.image_w / 2.0, cam.image_h / 2.0)
        if self.ground_point(g, *centre) is None:
            return None
        poly: List[NE] = []
        for (u, v) in ((mx, my), (cam.image_w - mx, my), (cam.image_w - mx, cam.image_h - my), (mx, cam.image_h - my)):
            hit = self.ground_point(g, u, v)
            if hit is None:
                lo, hi = 0.0, 1.0                       # s=0 is the centre (valid), s=1 the corner (invalid)
                for _ in range(24):
                    mid = 0.5 * (lo + hi)
                    if self.ground_point(g, centre[0] + mid * (u - centre[0]), centre[1] + mid * (v - centre[1])):
                        lo = mid
                    else:
                        hi = mid
                hit = self.ground_point(g, centre[0] + lo * (u - centre[0]), centre[1] + lo * (v - centre[1]))
                if hit is None:
                    return None
            poly.append((hit[0], hit[1]))
        return poly

    # -- preserved public conversions (WGS84 in / out) ---------------------------------- #
    def pixel_to_ground_ned(self, u: float, v: float, pose: DronePose, rot: Optional[Mat3] = None) -> Optional[NE]:
        """(North_m, East_m) of the ground point at pixel (u, v) relative to the drone, or None."""
        if not (math.isfinite(u) and math.isfinite(v)) or not pose.is_valid():
            return None
        d = self.camera_ray_ned(u, v, pose, rot)
        if d[2] <= 0.0 or d[2] < self.min_sin:
            return None
        t = (pose.altitude_m - self.mount_h) / d[2]
        n, e = t * d[0], t * d[1]
        if self.max_range is not None and math.hypot(n, e) > self.max_range:
            return None
        return n, e

    def pixel_to_gps(self, u: float, v: float, drone_pose: DronePose, rot: Optional[Mat3] = None) -> Optional[LatLon]:
        ne = self.pixel_to_ground_ned(u, v, drone_pose, rot)
        if ne is None:
            return None
        return LocalFrame(drone_pose.latitude, drone_pose.longitude).to_ll(ne[0], ne[1])

    def gps_to_pixel(self, lat: float, lon: float, pose: DronePose, rot: Optional[Mat3] = None) -> Optional[Tuple[float, float]]:
        if not pose.is_valid():
            return None
        rot = rot if rot is not None else self.rotation_camera_to_ned(pose)
        n, e = LocalFrame(pose.latitude, pose.longitude).to_ne(lat, lon)
        v_cam = _mat_vec(_transpose(rot), (n, e, pose.altitude_m - self.mount_h))
        return self.camera.camera_to_pixel(v_cam)

    @staticmethod
    def bbox_corner_pixels(bbox: BBox) -> Tuple[Tuple[float, float], ...]:
        x1, y1, x2, y2 = bbox
        return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))            # TL, TR, BR, BL

    def bbox_to_footprint(self, bbox: BBox, drone_pose: DronePose, rot: Optional[Mat3] = None):
        """Four ground corners (lat, lon) [TL, TR, BR, BL], or None if any corner misses the ground."""
        rot = rot if rot is not None else self.rotation_camera_to_ned(drone_pose)
        pts = []
        for (u, v) in self.bbox_corner_pixels(bbox):
            g = self.pixel_to_gps(u, v, drone_pose, rot)
            if g is None:
                return None
            pts.append(g)
        return tuple(pts)

    def bbox_to_dimensions(self, bbox: BBox, drone_pose: DronePose, rot: Optional[Mat3] = None) -> Optional[Tuple[float, float]]:
        """(width_m, length_m) from the four ground corners, or None when a corner misses the ground.
        (The previous version silently fell back to nadir GSD here; that invented numbers, so it is gone.)"""
        rot = rot if rot is not None else self.rotation_camera_to_ned(drone_pose)
        corners = []
        for (u, v) in self.bbox_corner_pixels(bbox):
            ne = self.pixel_to_ground_ned(u, v, drone_pose, rot)
            if ne is None:
                return None
            corners.append(ne)
        tl, tr, _, bl = corners
        return math.hypot(tl[0] - tr[0], tl[1] - tr[1]), math.hypot(tl[0] - bl[0], tl[1] - bl[1])


@dataclass
class GeoDet:
    """A detection with its georeferenced result (internal record)."""

    det: Detection
    n: float
    e: float
    corners: Tuple[NE, NE, NE, NE]          # TL, TR, BR, BL in local NE metres
    width_m: float
    length_m: float
    sigma_m: float
    slant_m: float
    off_nadir_deg: float
    truncated: bool


def georeference_bbox(georef: DirectGeoreferencer, g: FrameGeom, det: Detection,
                      image_w: float, image_h: float, max_size_m: float = 25.0) -> Tuple[Optional[GeoDet], Optional[str]]:
    """Georeference one detection. Returns (GeoDet, None) or (None, reason). Never invents a position."""
    cu, cv = 0.5 * (det.x1 + det.x2), 0.5 * (det.y1 + det.y2)
    c = georef.ground_point(g, cu, cv)
    if c is None:
        return None, "no_ground_hit"
    pts = []
    for (u, v) in DirectGeoreferencer.bbox_corner_pixels(det.bbox):
        p = georef.ground_point(g, u, v)
        if p is None:
            return None, "corner_no_ground_hit"
        pts.append((p[0], p[1]))
    tl, tr, br, bl = pts
    w, l = math.hypot(tl[0] - tr[0], tl[1] - tr[1]), math.hypot(tl[0] - bl[0], tl[1] - bl[1])
    if not (w > 0.0 and l > 0.0) or max(w, l) > max_size_m:
        return None, "implausible_size"
    trunc = det.x1 <= 2.0 or det.y1 <= 2.0 or det.x2 >= image_w - 2.0 or det.y2 >= image_h - 2.0
    off = math.degrees(math.acos(max(-1.0, min(1.0, c[3]))))
    sigma = math.hypot(georef.sigma_position(c[2], c[3]), g.extra_sigma)
    return GeoDet(det, c[0], c[1], (tl, tr, br, bl), w, l, sigma, c[2], 90.0 - off, trunc), None


# =========================================================================== #
# SURVEY MATHS (camera footprint, GSD, overlap, speed limits) - Module B's part of mission planning
# =========================================================================== #
def _pos(name: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {v!r}")
    return float(v)


def ground_footprint_m(camera: CameraIntrinsics, altitude_m: float, *, image_x_across_track: bool = True) -> Tuple[float, float]:
    """Nadir image footprint as (across_track_m, along_track_m). `image_x_across_track=True` means the
    image's X (long) side is perpendicular to the flight direction (normal landscape mounting)."""
    gx, gy = camera.gsd_nadir_xy(_pos("altitude_m", altitude_m))
    w, h = gx * camera.image_w, gy * camera.image_h
    return (w, h) if image_x_across_track else (h, w)


def altitude_for_gsd(camera: CameraIntrinsics, gsd_cm_px: float) -> float:
    """Height [m] at which one pixel covers `gsd_cm_px` cm (coarser image axis governs)."""
    return (_pos("gsd_cm_px", gsd_cm_px) / 100.0) / max(camera.gsd_nadir_xy(1.0))


def altitude_for_target_pixels(camera: CameraIntrinsics, target_size_m: float, min_pixels: float) -> float:
    """Highest altitude at which an object of `target_size_m` still spans `min_pixels` pixels."""
    return altitude_for_gsd(camera, 100.0 * _pos("target_size_m", target_size_m) / _pos("min_pixels", min_pixels))


def check_survey_plan(camera: CameraIntrinsics, *, altitude_m: float, line_spacing_m: float, speed_mps: float,
                      fps: float, target_size_m: float = 0.15, min_pixels_on_target: float = 20.0,
                      exposure_s: Optional[float] = None, max_blur_px: float = 0.5, min_side_overlap: float = 0.20,
                      tracker_min_hits: int = 2, image_x_across_track: bool = True) -> Dict[str, Any]:
    """Survey-plan validation: will imagery taken with this plan be usable by Module A and Module B?
    Module C passes its own plan (plain numbers); the answer is {"ok", "metrics", "warnings"}.
    Raises ValueError for non-positive inputs."""
    alt, spacing = _pos("altitude_m", altitude_m), _pos("line_spacing_m", line_spacing_m)
    speed, rate = _pos("speed_mps", speed_mps), _pos("fps", fps)
    across, along = ground_footprint_m(camera, alt, image_x_across_track=image_x_across_track)
    gsd = max(camera.gsd_nadir_xy(alt))
    px_target = target_size_m / gsd
    side = 1.0 - spacing / across
    frame_spacing = speed / rate
    frames_seen = along / frame_spacing
    blur = speed * exposure_s / gsd if exposure_s else None
    need = 2 * max(1, int(tracker_min_hits))
    warns: List[str] = []
    if px_target < min_pixels_on_target:
        warns.append(f"Too high: a {target_size_m} m target spans only {px_target:.1f} px (need {min_pixels_on_target:g}); "
                     f"fly at or below {altitude_for_target_pixels(camera, target_size_m, min_pixels_on_target):.1f} m.")
    if side < min_side_overlap:
        warns.append(f"Side overlap {side:.2f} is below {min_side_overlap:.2f}: gaps between passes are likely "
                     f"(maximum line spacing {across * (1 - min_side_overlap):.1f} m).")
    if frames_seen < need:
        warns.append(f"Each object stays in view for only {frames_seen:.1f} frames; tracking needs at least {need}. "
                     f"Fly slower than {along / need * rate:.1f} m/s or raise the frame rate.")
    if blur is not None and blur > max_blur_px:
        warns.append(f"Motion blur {blur:.2f} px exceeds {max_blur_px} px: slow down or shorten the exposure.")
    metrics = {"gsd_cm_px": gsd * 100.0, "pixels_on_target": px_target, "footprint_across_m": across,
               "footprint_along_m": along, "side_overlap": side, "forward_overlap": 1.0 - frame_spacing / along,
               "frames_per_object": frames_seen, "motion_blur_px": blur}
    return {"ok": not warns, "metrics": metrics, "warnings": warns}


# =========================================================================== #
# MISSION CONFIGURATION, AOI AND CONSTRAINTS
# =========================================================================== #
DEFAULT_MISSION: Dict[str, Any] = {
    "mission_id": "MISSION_001",
    "aoi": {"target_lat": None, "target_lon": None, "area_width_m": None, "area_length_m": None,
            "grid_heading_deg": 0.0, "polygon": None},
    "survey": {"altitude_m": 30.0, "target_gsd_cm_px": None, "forward_overlap": 0.80, "side_overlap": 0.70,
               "drone_speed_mps": 3.0, "camera_fps": 10.0, "exposure_s": 0.001,
               "altitude_min_m": 10.0, "altitude_max_m": 50.0, "max_motion_blur_px": 0.5,
               "min_panel_pixels": 30},
    "camera": {"focal_length_mm": 10.0, "sensor_width_mm": 13.2, "sensor_height_mm": 8.8,
               "image_w": 4000, "image_h": 3000, "cx": None, "cy": None, "image_x_across_track": True},
    "solar_array": {"panel_width_m": 1.0, "panel_length_m": 1.7, "panel_pitch_x_m": 1.15, "panel_pitch_y_m": 1.85,
                    "panel_tilt_deg": None, "mount_height_m": 0.0},
    "processing": {"min_scene_conf": 0.5, "min_gimbal_pitch_deg": -25.0, "max_detections_per_frame": 300,
                   "max_active_tracks": 3000, "max_obs_per_track": 12, "max_telemetry_skew_s": 0.25,
                   "min_detection_conf": 0.25},
}


def _deep_merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> Dict[str, Any]:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def normalize_mission(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Fill defaults. Unknown keys are kept (forward compatibility)."""
    return _deep_merge(DEFAULT_MISSION, raw)


def camera_from_mission(mission: Mapping[str, Any]) -> CameraIntrinsics:
    c = mission["camera"]
    return CameraIntrinsics.from_dict({k: c.get(k) for k in ("focal_length_mm", "sensor_width_mm",
                                                              "sensor_height_mm", "image_w", "image_h", "cx", "cy")})


def _parse_polygon(poly: Any) -> List[LatLon]:
    """Accepts [[lat, lon], ...] or [{"lat":..,"lon":..}, ...]. Raises ValueError on bad input."""
    pts: List[LatLon] = []
    if not isinstance(poly, (list, tuple)):
        raise ValueError("polygon must be a list of [lat, lon] pairs")
    for p in poly:
        if isinstance(p, Mapping):
            lat, lon = p.get("lat", p.get("latitude")), p.get("lon", p.get("longitude"))
        else:
            if not isinstance(p, (list, tuple)) or len(p) < 2:
                raise ValueError(f"bad polygon vertex {p!r}")
            lat, lon = p[0], p[1]
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (lat, lon)):
            raise ValueError(f"non-numeric polygon vertex {p!r}")
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f"vertex {p!r} out of range (polygon vertices are [lat, lon]; are they swapped?)")
        pts.append((float(lat), float(lon)))
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()                                              # drop a closing duplicate vertex
    return pts


class AOI:
    """Area of interest in local metres, always stored counter-clockwise in the (east, north) plane."""

    def __init__(self, poly_ne: Sequence[NE], frame: LocalFrame, *, mode: str, heading_deg: float,
                 target_ll: LatLon) -> None:
        poly = list(poly_ne)
        if polygon_area(poly) < 0:
            poly.reverse()
        self.poly: List[NE] = poly
        self.frame = frame
        self.mode = mode
        self.heading_deg = heading_deg % 360.0
        self.target_ll = target_ll
        self.bbox = bbox_of(poly)                              # (min_n, min_e, max_n, max_e)
        self.area_m2 = abs(polygon_area(poly))

    @classmethod
    def from_mission(cls, mission: Mapping[str, Any]) -> "AOI":
        a = mission["aoi"]
        heading = float(a.get("grid_heading_deg") or 0.0)
        if a.get("polygon"):
            ll = _parse_polygon(a["polygon"])
            if len(ll) < 3:
                raise ValueError("AOI polygon needs at least 3 distinct vertices")
            frame = LocalFrame(sum(p[0] for p in ll) / len(ll), sum(p[1] for p in ll) / len(ll))
            tgt = (a["target_lat"], a["target_lon"]) if a.get("target_lat") is not None else frame.to_ll(0.0, 0.0)
            return cls([frame.to_ne(*p) for p in ll], frame, mode="polygon", heading_deg=heading, target_ll=tgt)
        for k in ("target_lat", "target_lon", "area_width_m", "area_length_m"):
            if a.get(k) is None:
                raise ValueError(f"aoi.{k} is required when no polygon is given")
        lat, lon = float(a["target_lat"]), float(a["target_lon"])
        w, l = _pos("aoi.area_width_m", a["area_width_m"]), _pos("aoi.area_length_m", a["area_length_m"])
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("aoi target coordinates out of range")
        frame = LocalFrame(lat, lon)
        an, ae = bearing_to_unit(heading)                      # along the grid heading (length axis)
        cn, ce = bearing_to_unit(heading + 90.0)               # across (width axis, to the right of heading)
        corners = [(sa * l / 2 * an + sc * w / 2 * cn, sa * l / 2 * ae + sc * w / 2 * ce)
                   for sa, sc in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        return cls(corners, frame, mode="centre", heading_deg=heading, target_ll=(lat, lon))

    @classmethod
    def from_bounds(cls, obj: Any, heading_deg: float = 0.0) -> "AOI":
        """Build an AOI from an AOI, an AOI dict (with 'polygon_latlon' or 'bbox'), or a
        (min_lat, min_lon, max_lat, max_lon) tuple."""
        if isinstance(obj, AOI):
            return obj
        if isinstance(obj, Mapping):
            if obj.get("polygon_latlon"):
                ll = _parse_polygon(obj["polygon_latlon"])
            else:
                bb = obj.get("bbox", obj)
                ll = [(bb["min_lat"], bb["min_lon"]), (bb["min_lat"], bb["max_lon"]),
                      (bb["max_lat"], bb["max_lon"]), (bb["max_lat"], bb["min_lon"])]
            heading_deg = float(obj.get("grid_heading_deg", heading_deg))
        else:
            a, b_, c, d = obj
            ll = [(a, b_), (a, d), (c, d), (c, b_)]
        frame = LocalFrame(sum(p[0] for p in ll) / len(ll), sum(p[1] for p in ll) / len(ll))
        return cls([frame.to_ne(*p) for p in ll], frame, mode="polygon", heading_deg=heading_deg, target_ll=frame.to_ll(0, 0))

    def contains_ne(self, n: float, e: float) -> bool:
        b = self.bbox
        return b[0] <= n <= b[2] and b[1] <= e <= b[3] and point_in_polygon(n, e, self.poly)

    def contains_ll(self, lat: float, lon: float) -> bool:
        return self.contains_ne(*self.frame.to_ne(lat, lon))

    def polygon_ll(self) -> List[List[float]]:
        return [list(self.frame.to_ll(n, e)) for n, e in self.poly]

    def bbox_ll(self) -> Dict[str, float]:
        s, w = self.frame.to_ll(self.bbox[0], self.bbox[1])
        n, e = self.frame.to_ll(self.bbox[2], self.bbox[3])
        return {"min_lat": s, "min_lon": w, "max_lat": n, "max_lon": e}

    def extents_along_across(self) -> Tuple[float, float]:
        """(extent along the grid heading, extent across it) in metres."""
        an, ae = bearing_to_unit(self.heading_deg)
        cn, ce = bearing_to_unit(self.heading_deg + 90.0)
        a = [n * an + e * ae for n, e in self.poly]
        c = [n * cn + e * ce for n, e in self.poly]
        return max(a) - min(a), max(c) - min(c)

    def to_dict(self) -> Dict[str, Any]:
        return {"mode": self.mode, "grid_heading_deg": self.heading_deg, "target": list(self.target_ll),
                "polygon_latlon": self.polygon_ll(), "bbox": self.bbox_ll(), "area_m2": self.area_m2,
                "polygon_closed_geojson_lonlat": [[p[1], p[0]] for p in self.polygon_ll() + [self.polygon_ll()[0]]]}


def validate_mission(mission: Mapping[str, Any]) -> List[Dict[str, str]]:
    """Return a list of {level: 'error'|'warning', code, message}. An empty error list means usable."""
    issues: List[Dict[str, str]] = []

    def add(level: str, code: str, msg: str) -> None:
        issues.append({"level": level, "code": code, "message": msg})

    s, c, arr, a, pr = (mission.get(k, {}) for k in ("survey", "camera", "solar_array", "aoi", "processing"))
    try:
        cam = camera_from_mission(mission)
    except (ValueError, TypeError, KeyError) as exc:
        add("error", "camera_invalid", str(exc))
        cam = None
    else:
        if not (0 <= cam.cx <= cam.image_w and 0 <= cam.cy <= cam.image_h):
            add("error", "principal_point", "principal point (cx, cy) lies outside the image")
    aoi = None
    try:
        aoi = AOI.from_mission(mission)
        if aoi.area_m2 <= 0:
            add("error", "aoi_empty", "AOI has zero area")
        if not polygon_is_simple(aoi.poly):
            add("error", "aoi_self_intersecting", "AOI polygon edges cross each other")
    except (ValueError, TypeError) as exc:
        add("error", "aoi_invalid", str(exc))
    if a.get("polygon") and a.get("area_width_m") is not None:
        add("warning", "aoi_both_formats", "both polygon and centre/width/length are given; the polygon is used")

    for k in ("forward_overlap", "side_overlap"):
        v = s.get(k)
        if not isinstance(v, (int, float)) or not (0.0 <= v < 0.99):
            add("error", f"{k}_range", f"survey.{k} must be in [0, 0.99), got {v!r}")
    for k in ("drone_speed_mps", "camera_fps", "exposure_s", "altitude_min_m", "altitude_max_m"):
        v = s.get(k)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0:
            add("error", f"{k}_positive", f"survey.{k} must be a positive number, got {v!r}")
    lo, hi = s.get("altitude_min_m"), s.get("altitude_max_m")
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and lo >= hi:
        add("error", "altitude_range", "survey.altitude_min_m must be smaller than altitude_max_m")
    for k in ("panel_width_m", "panel_length_m", "panel_pitch_x_m", "panel_pitch_y_m"):
        v = arr.get(k)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0:
            add("error", f"{k}_positive", f"solar_array.{k} must be a positive number, got {v!r}")
    try:
        if arr["panel_pitch_x_m"] < arr["panel_width_m"] or arr["panel_pitch_y_m"] < arr["panel_length_m"]:
            add("error", "panels_overlap", "panel pitch is smaller than the panel size, so panels would overlap")
    except (KeyError, TypeError):
        pass
    if not (-90.0 <= pr.get("min_gimbal_pitch_deg", -25.0) <= 0.0):
        add("error", "gimbal_gate", "processing.min_gimbal_pitch_deg must be between -90 and 0")
    if not (0.0 <= pr.get("min_scene_conf", 0.5) <= 1.0):
        add("error", "scene_conf", "processing.min_scene_conf must be within [0, 1]")
    if any(i["level"] == "error" for i in issues) or cam is None:
        return issues

    alt = _resolve_altitude(mission, cam, issues)
    if alt is None:
        return issues
    across, along = ground_footprint_m(cam, alt, image_x_across_track=bool(c.get("image_x_across_track", True)))
    gx, gy = cam.gsd_nadir_xy(alt)
    gsd = max(gx, gy)
    fps, speed = float(s["camera_fps"]), float(s["drone_speed_mps"])
    fwd_actual = 1.0 - (speed / fps) / along
    trig = along * (1.0 - s["forward_overlap"])
    v_trig = trig * fps
    v_blur = float(s.get("max_motion_blur_px", 0.5)) * gsd / float(s["exposure_s"])
    if speed > v_trig + 1e-9:
        add("warning", "speed_overlap", f"at {speed} m/s and {fps} fps the forward overlap is {fwd_actual:.2f}, "
            f"below the requested {s['forward_overlap']:.2f}; maximum speed for the requested overlap is {v_trig:.2f} m/s")
    if speed > v_blur:
        add("warning", "motion_blur", f"motion blur at {speed} m/s is {speed * s['exposure_s'] / gsd:.2f} px; "
            f"keep it below {s.get('max_motion_blur_px', 0.5)} px (maximum speed {v_blur:.2f} m/s)")
    if abs(gx / gy - 1.0) > 0.02:
        add("warning", "non_square_pixels", f"sensor size and image size imply non-square pixels (GSD {gx * 100:.2f} x {gy * 100:.2f} cm/px, "
            f"{abs(gx / gy - 1) * 100:.0f} % apart). Check sensor_width_mm / sensor_height_mm against image_w / image_h "
            "(e.g. a 4:3 image needs a 4:3 sensor area); georeferenced sizes use the values as given.")
    pw = min(arr["panel_width_m"], arr["panel_length_m"]) / gsd
    if pw < 8:
        add("error", "panel_too_small", f"the smaller panel side spans only {pw:.1f} px at {alt:.1f} m; detection is not feasible")
    elif pw < s.get("min_panel_pixels", 30):
        add("warning", "panel_pixels", f"the smaller panel side spans {pw:.1f} px at {alt:.1f} m "
            f"(recommended at least {s.get('min_panel_pixels', 30)})")
    if aoi is not None:
        ext_a, ext_c = aoi.extents_along_across()
        if across > ext_c and along > ext_a:
            add("warning", "footprint_larger_than_aoi", "one image footprint is larger than the whole AOI")
    min_hits = 2
    frames_in_view = along / max(speed / fps, 1e-9)
    if frames_in_view < 2 * min_hits:
        add("warning", "tracking_frames", f"an object stays in view for only {frames_in_view:.1f} frames; tracking needs at least {2 * min_hits}")
    return issues


def _resolve_altitude(mission: Mapping[str, Any], cam: CameraIntrinsics, issues: List[Dict[str, str]]) -> Optional[float]:
    s = mission["survey"]
    lo, hi = float(s["altitude_min_m"]), float(s["altitude_max_m"])
    gsd_t = s.get("target_gsd_cm_px")
    if gsd_t is not None:
        if not isinstance(gsd_t, (int, float)) or gsd_t <= 0:
            issues.append({"level": "error", "code": "target_gsd", "message": "survey.target_gsd_cm_px must be positive"})
            return None
        need = altitude_for_gsd(cam, gsd_t)
        if need < lo:
            issues.append({"level": "error", "code": "gsd_unreachable", "message":
                           f"GSD {gsd_t} cm/px needs {need:.1f} m, below the minimum altitude {lo} m"})
            return None
        if need > hi:
            issues.append({"level": "warning", "code": "gsd_better_than_needed", "message":
                           f"GSD {gsd_t} cm/px allows {need:.1f} m; limited to {hi} m, so the GSD will be finer"})
            return hi
        if s.get("altitude_m") is not None and abs(s["altitude_m"] - need) > 0.5:
            issues.append({"level": "warning", "code": "gsd_overrides_altitude", "message":
                           f"target_gsd_cm_px takes precedence: using {need:.1f} m instead of altitude_m={s['altitude_m']}"})
        return need
    alt = s.get("altitude_m")
    if not isinstance(alt, (int, float)) or isinstance(alt, bool) or alt <= 0:
        issues.append({"level": "error", "code": "altitude", "message": "survey.altitude_m must be positive when no target GSD is given"})
        return None
    if not (lo <= alt <= hi):
        issues.append({"level": "error", "code": "altitude_outside_limits", "message": f"altitude {alt} m is outside [{lo}, {hi}] m"})
        return None
    return float(alt)


def generate_mission_constraints(mission: Mapping[str, Any]) -> Dict[str, Any]:
    """Camera-driven survey constraints and the AOI for Module C. Module B does NOT plan the route.

    line_spacing    = footprint_across * (1 - side_overlap)
    trigger_spacing = footprint_along  * (1 - forward_overlap)
    Raises ValueError when the mission contains errors (the message lists them)."""
    m = normalize_mission(mission)
    issues = validate_mission(m)
    errors = [i for i in issues if i["level"] == "error"]
    if errors:
        raise ValueError("invalid mission: " + "; ".join(f"{i['code']}: {i['message']}" for i in errors))
    cam, aoi, s, arr = camera_from_mission(m), AOI.from_mission(m), m["survey"], m["solar_array"]
    alt = _resolve_altitude(m, cam, [])
    assert alt is not None
    across, along = ground_footprint_m(cam, alt, image_x_across_track=bool(m["camera"].get("image_x_across_track", True)))
    gx, gy = cam.gsd_nadir_xy(alt)
    gsd = max(gx, gy)
    fps, speed = float(s["camera_fps"]), float(s["drone_speed_mps"])
    line_sp, trig_sp = across * (1.0 - s["side_overlap"]), along * (1.0 - s["forward_overlap"])
    ext_a, ext_c = aoi.extents_along_across()
    n_lines = 1 if ext_c <= across else int(math.ceil((ext_c - across) / line_sp)) + 1
    dist = n_lines * ext_a + (n_lines - 1) * line_sp
    return jsonable({
        "schema_version": SCHEMA_VERSION, "mission_id": m["mission_id"], "generated_by": "module_b_edge",
        "generated_at": time.time(), "coordinate_system": "WGS84 (EPSG:4326)",
        "conventions": {"heading": "degrees clockwise from true north", "altitude": "metres above ground level (AGL)",
                        "length_axis": "AOI length runs along grid_heading_deg; width runs across it (to the right)",
                        "polygon_order": "counter-clockwise, vertices are [lat, lon]"},
        "target": {"lat": aoi.target_ll[0], "lon": aoi.target_ll[1]},
        "aoi": aoi.to_dict(),
        "camera": cam.to_dict(),
        "survey": {
            "altitude_agl_m": alt, "gsd_cm_px": gsd * 100.0, "gsd_x_cm_px": gx * 100.0, "gsd_y_cm_px": gy * 100.0,
            "footprint_across_m": across, "footprint_along_m": along,
            "forward_overlap": s["forward_overlap"], "side_overlap": s["side_overlap"],
            "line_spacing_m": line_sp, "trigger_spacing_m": trig_sp,
            "max_speed_for_forward_overlap_mps": trig_sp * fps,
            "max_speed_for_motion_blur_mps": float(s.get("max_motion_blur_px", 0.5)) * gsd / float(s["exposure_s"]),
            "configured_speed_mps": speed, "configured_fps": fps,
            "actual_forward_overlap_at_configured_speed": 1.0 - (speed / fps) / along,
            "motion_blur_px_at_configured_speed": speed * float(s["exposure_s"]) / gsd,
            "frames_in_view_per_object": along / (speed / fps),
            "estimate": {"flight_lines": n_lines, "distance_m": dist, "duration_s": dist / speed,
                         "images_at_configured_fps": dist / speed * fps, "images_at_trigger_spacing": dist / trig_sp},
        },
        "panel_visibility": {"min_side_px": min(arr["panel_width_m"], arr["panel_length_m"]) / gsd,
                             "panel_px": [arr["panel_width_m"] / gsd, arr["panel_length_m"] / gsd]},
        "solar_array": dict(arr),
        "gates": {"min_gimbal_pitch_deg": m["processing"]["min_gimbal_pitch_deg"],
                  "min_scene_conf": m["processing"]["min_scene_conf"],
                  "note": "frames with gimbal pitch above the limit (camera near the horizon) are ignored"},
        "validation": {"ok": True, "errors": [], "warnings": [i for i in issues if i["level"] == "warning"]},
        "assumptions": ["nadir-looking camera for the footprint maths", "flat ground (no terrain model)",
                        "image X side across the flight direction unless camera.image_x_across_track=false",
                        "route planning and flight execution belong to Module C"],
    })


# =========================================================================== #
# EDGE-AI 2: KALMAN POSITION SMOOTHING (constant velocity, state [N, E, vN, vE])
# =========================================================================== #
class KalmanCV:
    """Constant-velocity Kalman filter for a ground object in local NE metres.

    State x = [North, East, vNorth, vEast]. Process noise is white acceleration with spectral
    density q_accel^2 (m/s^2): Q = q^2 * [[dt^4/4, dt^3/2], [dt^3/2, dt^2]] per axis. Measurements are
    positions with an isotropic 1-sigma. Variable time steps are supported; very long gaps are capped
    at `max_dt_s` so the covariance cannot explode. Non-finite measurements are ignored."""

    __slots__ = ("x", "P", "t", "q", "max_dt")

    def __init__(self, n: float, e: float, sigma: float, t: float, *, q_accel: float = 0.02,
                 sigma_vel0: float = 0.5, max_dt_s: float = 10.0) -> None:
        s2, v2 = sigma * sigma, sigma_vel0 * sigma_vel0
        self.x = [n, e, 0.0, 0.0]
        self.P = [[s2, 0.0, 0.0, 0.0], [0.0, s2, 0.0, 0.0], [0.0, 0.0, v2, 0.0], [0.0, 0.0, 0.0, v2]]
        self.t, self.q, self.max_dt = t, q_accel, max_dt_s

    def predict(self, t: float) -> None:
        """Advance the state to time t (no-op for non-increasing or non-finite times)."""
        if not math.isfinite(t) or t - self.t <= 0.0:
            return
        dt = min(t - self.t, self.max_dt)
        x, P = self.x, self.P
        x[0] += dt * x[2]
        x[1] += dt * x[3]
        # P' = F P F^T + Q with F = [[I, dt I],[0, I]] applied row- then column-wise
        r0 = [P[0][k] + dt * P[2][k] for k in range(4)]
        r1 = [P[1][k] + dt * P[3][k] for k in range(4)]
        r2, r3 = P[2][:], P[3][:]
        rows = [r0, r1, r2, r3]
        for r in rows:
            r[0] += dt * r[2]
            r[1] += dt * r[3]
        q2 = self.q * self.q
        dt2, dt3, dt4 = dt * dt, dt ** 3, dt ** 4
        rows[0][0] += q2 * dt4 / 4.0
        rows[1][1] += q2 * dt4 / 4.0
        rows[0][2] += q2 * dt3 / 2.0
        rows[2][0] += q2 * dt3 / 2.0
        rows[1][3] += q2 * dt3 / 2.0
        rows[3][1] += q2 * dt3 / 2.0
        rows[2][2] += q2 * dt2
        rows[3][3] += q2 * dt2
        self.P = rows
        self.t = t

    def update(self, n: float, e: float, sigma: float) -> Optional[float]:
        """Position update. Returns the normalised innovation squared (chi-square, 2 DOF) or None if the
        measurement is invalid. Uses P' = (I - K H) P with H = [I2 0] and symmetrisation."""
        if not (math.isfinite(n) and math.isfinite(e) and math.isfinite(sigma) and sigma > 0.0):
            return None
        P, x = self.P, self.x
        r2 = sigma * sigma
        s00, s01, s11 = P[0][0] + r2, P[0][1], P[1][1] + r2
        det = s00 * s11 - s01 * s01
        if det <= 1e-18:
            return None
        i00, i01, i11 = s11 / det, -s01 / det, s00 / det
        yn, ye = n - x[0], e - x[1]
        nis = yn * (i00 * yn + i01 * ye) + ye * (i01 * yn + i11 * ye)
        K = [[P[k][0] * i00 + P[k][1] * i01, P[k][0] * i01 + P[k][1] * i11] for k in range(4)]
        for k in range(4):
            x[k] += K[k][0] * yn + K[k][1] * ye
        r0, r1 = P[0][:], P[1][:]
        new = [[P[i][j] - K[i][0] * r0[j] - K[i][1] * r1[j] for j in range(4)] for i in range(4)]
        for i in range(4):
            for j in range(i + 1, 4):
                new[i][j] = new[j][i] = 0.5 * (new[i][j] + new[j][i])
            new[i][i] = max(new[i][i], 1e-12)
        self.P = new
        return nis

    @property
    def position(self) -> NE:
        return self.x[0], self.x[1]

    @property
    def pos_sigma(self) -> NE:
        return math.sqrt(self.P[0][0]), math.sqrt(self.P[1][1])


# =========================================================================== #
# EDGE-AI 1: TEMPORAL DETECTION VERIFICATION (evidence accumulation)
# =========================================================================== #
DEFAULT_ML_VERIFIER_PATH = Path(__file__).resolve().parent / "models" / "track_verifier_model.json"

TRACK_FEATURE_NAMES: Tuple[str, ...] = (
    "n_eff",
    "n_obs",
    "miss_ratio",
    "mean_conf",
    "conf_std",
    "mean_nis",
    "class_agreement",
    "trunc_ratio",
    "dim_cv",
    "sigma_last",
    "gmc_residual_m",
    "aspect_ratio_err",
)


class PureJsonGBDT:
    """Zero-dependency pure-stdlib evaluator for exported shallow GBDT + Platt sigmoid models.
    Runs in <0.1 ms per track so module_b_edge.py stays 100% Python stdlib-only on Jetson/Pi."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.version = str(payload.get("schema_version", "1.0"))
        self.feature_names = tuple(payload.get("feature_names", TRACK_FEATURE_NAMES))
        self.init_score = float(payload["init_score"])
        self.learning_rate = float(payload["learning_rate"])
        self.platt_a = float(payload.get("platt_a", 1.0))
        self.platt_b = float(payload.get("platt_b", 0.0))
        self.trees = list(payload["trees"])

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "PureJsonGBDT":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def raw_score(self, features: Sequence[float]) -> float:
        raw = self.init_score
        for tree in self.trees:
            feat = tree["feature"]
            thr = tree["threshold"]
            left = tree["left"]
            right = tree["right"]
            val = tree["value"]
            idx = 0
            while feat[idx] >= 0:
                fv = features[feat[idx]]
                idx = left[idx] if fv <= thr[idx] else right[idx]
            raw += self.learning_rate * val[idx]
        return raw

    def predict_proba(self, features: Sequence[float]) -> float:
        z = max(-30.0, min(30.0, self.platt_a * self.raw_score(features) + self.platt_b))
        return 1.0 / (1.0 + math.exp(-z))


def load_ml_verifier(path: Optional[Union[str, Path]] = None) -> Optional[PureJsonGBDT]:
    cand = Path(path) if path is not None else DEFAULT_ML_VERIFIER_PATH
    if not cand.is_file():
        return None
    try:
        return PureJsonGBDT.from_file(cand)
    except Exception:
        return None


@dataclass
class VerifyConfig:
    """Hybrid log-odds + optional pure-stdlib GBDT evidence model with Hard Physics Safety Shield.
    Frames close in time AND space are one correlated view, not many."""

    independence_dt_s: float = 1.0          # a new independent view needs at least this much time ...
    independence_baseline_m: float = 1.0    # ... and the drone to have moved at least this far
    conf_scale: float = 0.5                 # damping of logit(confidence) so one detector is not over-trusted
    conf_clip: float = 3.0
    class_penalty: float = 1.0              # observation of a different class than the track's majority
    pos_penalty: float = 1.0                # innovation failed the chi-square gate
    pos_bonus: float = 0.25                 # innovation consistent with the filtered position
    nis_gate: float = 9.21                  # chi-square 99 %, 2 DOF
    miss_penalty: float = 0.5               # observable but not detected (once per independent view)
    quality_sigma_ref_m: float = 5.0        # georeferencing quality = 1 - sigma/ref, clipped to [0.2, 1]
    thr_provisional: float = 1.5
    thr_verified: float = 3.0
    thr_rejected: float = -2.0
    min_views_provisional: int = 2
    min_views_verified: int = 3
    hysteresis: float = 0.5
    # Optional learned pure-JSON GBDT track verifier (bounded by Hard Physics Safety Shield)
    use_ml_verifier: bool = True
    ml_model_path: Optional[str] = None
    thr_ml_verified: float = 0.72
    thr_ml_provisional: float = 0.45
    thr_ml_rejected: float = 0.18
    panel_aspect_ref: float = 1.6
    ml_verifier: Optional[Any] = None

    def get_ml_verifier(self) -> Optional[PureJsonGBDT]:
        if not self.use_ml_verifier:
            return None
        if self.ml_verifier is None:
            self.ml_verifier = load_ml_verifier(self.ml_model_path)
        return self.ml_verifier


def _logit(p: float) -> float:
    p = min(max(p, 1e-3), 1.0 - 1e-3)
    return math.log(p / (1.0 - p))


class Track:
    """One physical object followed through the video. Memory per track is bounded."""

    __slots__ = ("id", "state", "kf", "votes", "hits", "misses", "n_obs", "conf_best", "conf_sum", "conf_sq_sum",
                 "dims", "fp_rel", "fp_conf", "first_frame", "last_frame", "first_ts", "last_ts", "frames",
                 "raw_w", "raw_n", "raw_e", "last_raw", "sigma_last", "last_bbox", "a_ids", "L", "n_eff",
                 "epoch_llr", "last_ev_ts", "last_ev_ne", "vstate", "nis_sum", "nis_n", "gmc_res_sum",
                 "gmc_res_n", "ml_prob", "trunc_hits", "severity", "lat", "lon", "expired_reason")

    def __init__(self, tid: int, frame_idx: int, ts: float, gd: GeoDet, *, kf_q: float, kf_v0: float,
                 kf_max_dt: float, sigma_floor: float, max_obs: int, max_frames: int) -> None:
        self.id = tid
        self.state = "active"
        sig = max(gd.sigma_m, sigma_floor)
        self.kf = KalmanCV(gd.n, gd.e, sig, ts, q_accel=kf_q, sigma_vel0=kf_v0, max_dt_s=kf_max_dt)
        self.votes: Dict[int, List[Any]] = {}
        self.hits = self.misses = self.n_obs = self.trunc_hits = 0
        self.conf_best = 0.0
        self.conf_sum = 0.0
        self.conf_sq_sum = 0.0
        self.dims: Deque[Tuple[float, float]] = collections.deque(maxlen=max_obs)
        self.fp_rel: Tuple[NE, ...] = ()
        self.fp_conf = -1.0
        self.first_frame, self.first_ts = frame_idx, ts
        self.last_frame, self.last_ts = frame_idx, ts
        self.frames: Deque[int] = collections.deque(maxlen=max_frames)
        self.raw_w = self.raw_n = self.raw_e = 0.0
        self.last_raw: NE = (gd.n, gd.e)
        self.sigma_last = gd.sigma_m
        self.last_bbox: BBox = gd.det.bbox
        self.a_ids: Dict[str, int] = {}
        self.L = 0.0
        self.n_eff = 0
        self.epoch_llr = 0.0
        self.last_ev_ts = -1e18
        self.last_ev_ne: NE = (1e18, 1e18)
        self.vstate = "tentative"
        self.nis_sum = 0.0
        self.nis_n = 0
        self.gmc_res_sum = 0.0
        self.gmc_res_n = 0
        self.ml_prob: Optional[float] = None
        self.severity = 0
        self.lat = self.lon = math.nan
        self.expired_reason: Optional[str] = None

    # -- derived ------------------------------------------------------------------- #
    @property
    def class_id(self) -> int:
        return max(self.votes.items(), key=lambda kv: kv[1][0])[0]

    @property
    def class_name(self) -> str:
        return self.votes[self.class_id][1]

    @property
    def position(self) -> NE:
        return self.kf.x[0], self.kf.x[1]

    @property
    def raw_position(self) -> NE:
        return (self.raw_n / self.raw_w, self.raw_e / self.raw_w) if self.raw_w > 0 else self.last_raw

    @property
    def width_m(self) -> float:
        return median([d[0] for d in self.dims]) if self.dims else 0.0

    @property
    def length_m(self) -> float:
        return median([d[1] for d in self.dims]) if self.dims else 0.0

    @property
    def mean_conf(self) -> float:
        return self.conf_sum / self.n_obs if self.n_obs else 0.0

    @property
    def conf_std(self) -> float:
        if self.n_obs < 2:
            return 0.0
        m = self.mean_conf
        var = max(0.0, (self.conf_sq_sum / self.n_obs) - (m * m))
        return math.sqrt(var)

    def extract_features(self, panel_aspect_ref: float = 1.6) -> List[float]:
        """Extract the 12 pure-geometric/statistical track features for `PureJsonGBDT`."""
        total_hm = max(1, self.hits + self.misses)
        miss_ratio = self.misses / total_hm
        mean_nis = (self.nis_sum / self.nis_n) if self.nis_n > 0 else 2.0
        tot_votes = sum(v[0] for v in self.votes.values())
        top_vote = max((v[0] for v in self.votes.values()), default=0.0)
        class_agreement = (top_vote / tot_votes) if tot_votes > 1e-9 else 1.0
        trunc_ratio = self.trunc_hits / max(1, self.n_obs)

        dim_cv = 0.0
        if len(self.dims) >= 2:
            ws = [d[0] for d in self.dims]
            ls = [d[1] for d in self.dims]
            mw = sum(ws) / len(ws)
            ml = sum(ls) / len(ls)
            sw = math.sqrt(sum((x - mw) ** 2 for x in ws) / len(ws))
            sl = math.sqrt(sum((x - ml) ** 2 for x in ls) / len(ls))
            dim_cv = 0.5 * ((sw / max(mw, 1e-3)) + (sl / max(ml, 1e-3)))

        gmc_res = (self.gmc_res_sum / self.gmc_res_n) if self.gmc_res_n > 0 else 0.0
        aspect_err = 0.0
        w_med, l_med = self.width_m, self.length_m
        if w_med > 1e-3 and l_med > 1e-3:
            aspect = max(w_med, l_med) / min(w_med, l_med)
            aspect_err = abs(aspect - float(panel_aspect_ref))

        return [
            float(self.n_eff),
            float(self.n_obs),
            float(miss_ratio),
            float(self.mean_conf),
            float(self.conf_std),
            float(mean_nis),
            float(class_agreement),
            float(trunc_ratio),
            float(dim_cv),
            float(self.sigma_last),
            float(gmc_res),
            float(aspect_err),
        ]

    # -- update --------------------------------------------------------------------- #
    def observe(self, frame_idx: int, ts: float, gd: GeoDet, drone_ne: NE, vcfg: VerifyConfig, *,
                sigma_floor: float, first: bool = False, use_position: bool = True,
                gmc_residual_m: Optional[float] = None) -> Optional[float]:
        """Fold a detection into the track. `first=True` for the observation that created the track (the
        filter was already initialised with it, so it is not applied twice). `use_position=False` is used for
        boxes cut by the image border: their centre is biased toward the image interior, so they count as
        evidence that the object is there but do not move the position estimate. Returns the Kalman NIS."""
        d = gd.det
        sig = max(gd.sigma_m, sigma_floor)
        nis = None
        if use_position:
            if not first:
                self.kf.predict(ts)
                nis = self.kf.update(gd.n, gd.e, sig)
                if nis is not None:
                    self.nis_sum += nis
                    self.nis_n += 1
            w = 1.0 / (sig * sig)
            self.raw_w += w
            self.raw_n += w * gd.n
            self.raw_e += w * gd.e
            self.last_raw = (gd.n, gd.e)
        if gmc_residual_m is not None and math.isfinite(gmc_residual_m):
            self.gmc_res_sum += float(gmc_residual_m)
            self.gmc_res_n += 1
        self.sigma_last = gd.sigma_m
        cw = max(d.confidence, 1e-3)
        vote = self.votes.setdefault(d.class_id, [0.0, d.class_name])
        class_ok = not self.votes or self.class_id == d.class_id
        vote[0] += cw
        self.n_obs += 1
        self.hits += 1
        self.misses = 0
        self.state = "active"
        self.conf_sum += d.confidence
        self.conf_sq_sum += d.confidence * d.confidence
        if gd.truncated:
            self.trunc_hits += 1
        else:
            self.dims.append((gd.width_m, gd.length_m))
        if d.confidence > self.conf_best:
            self.conf_best = d.confidence
        if d.confidence > self.fp_conf and not gd.truncated:
            self.fp_conf = d.confidence
            self.fp_rel = tuple((c[0] - gd.n, c[1] - gd.e) for c in gd.corners)
        self.last_frame, self.last_ts, self.last_bbox = frame_idx, ts, d.bbox
        if frame_idx not in self.frames:
            self.frames.append(frame_idx)
        if d.a_panel_id is not None:
            self.a_ids[d.a_panel_id] = self.a_ids.get(d.a_panel_id, 0) + 1
        self._add_evidence(ts, drone_ne, d.confidence, class_ok, nis, gd.sigma_m, vcfg)
        return nis

    def _independent(self, ts: float, drone_ne: NE, vcfg: VerifyConfig) -> bool:
        moved = math.hypot(drone_ne[0] - self.last_ev_ne[0], drone_ne[1] - self.last_ev_ne[1])
        return ts - self.last_ev_ts >= vcfg.independence_dt_s and moved >= vcfg.independence_baseline_m

    def _add_evidence(self, ts: float, drone_ne: NE, conf: float, class_ok: bool, nis: Optional[float],
                      sigma_m: float, vcfg: VerifyConfig) -> None:
        q = min(1.0, max(0.2, 1.0 - sigma_m / vcfg.quality_sigma_ref_m))
        llr = q * vcfg.conf_scale * max(-vcfg.conf_clip, min(vcfg.conf_clip, _logit(conf)))
        if not class_ok:
            llr -= vcfg.class_penalty
        if nis is not None:
            llr += vcfg.pos_bonus if nis <= vcfg.nis_gate else -vcfg.pos_penalty
        if self.n_eff == 0 or self._independent(ts, drone_ne, vcfg):
            self.n_eff += 1
            self.L += llr
            self.epoch_llr = llr
            self.last_ev_ts, self.last_ev_ne = ts, drone_ne
        elif llr > self.epoch_llr:                                # same correlated view: keep only its best
            self.L += llr - self.epoch_llr
            self.epoch_llr = llr
        self._refresh_state(vcfg)

    def missed(self, ts: float, drone_ne: NE, vcfg: VerifyConfig, max_misses: int) -> None:
        """Observable but not detected."""
        self.misses += 1
        self.state = "dead" if self.misses > max_misses else "lost"
        if self.n_eff and self._independent(ts, drone_ne, vcfg):
            self.n_eff += 1
            self.L -= vcfg.miss_penalty
            self.epoch_llr = -vcfg.miss_penalty
            self.last_ev_ts, self.last_ev_ne = ts, drone_ne
        self._refresh_state(vcfg)

    def _refresh_state(self, vcfg: VerifyConfig) -> None:
        L, n = self.L, self.n_eff
        cur = self.vstate
        ml = vcfg.get_ml_verifier()
        p_ml: Optional[float] = None
        if ml is not None:
            p_ml = ml.predict_proba(self.extract_features(panel_aspect_ref=vcfg.panel_aspect_ref))
            self.ml_prob = p_ml

        # Hard Physics Safety Shield: ML can never override minimum independent viewpoints
        # or resurrect a track with deeply negative log-odds evidence.
        if n >= 2 and (L <= vcfg.thr_rejected or (p_ml is not None and p_ml <= vcfg.thr_ml_rejected)):
            self.vstate = "rejected"
        elif (
            cur == "verified"
            and n >= vcfg.min_views_verified
            and L >= vcfg.thr_verified - vcfg.hysteresis
            and (p_ml is None or p_ml >= vcfg.thr_ml_verified - 0.08)
        ):
            pass
        elif (
            n >= vcfg.min_views_verified
            and L >= (vcfg.thr_verified * 0.5 if p_ml is not None else vcfg.thr_verified)
            and (p_ml is None or p_ml >= vcfg.thr_ml_verified)
        ):
            self.vstate = "verified"
        elif (
            cur == "provisional"
            and n >= vcfg.min_views_provisional
            and L >= vcfg.thr_provisional - vcfg.hysteresis
            and (p_ml is None or p_ml >= vcfg.thr_ml_provisional - 0.08)
        ):
            pass
        elif (
            n >= vcfg.min_views_provisional
            and L >= (vcfg.thr_provisional * 0.5 if p_ml is not None else vcfg.thr_provisional)
            and (p_ml is None or p_ml >= vcfg.thr_ml_provisional)
        ):
            self.vstate = "provisional"
        else:
            self.vstate = "tentative"


def _verify_summary(track: Track, vcfg: Optional[VerifyConfig] = None) -> Dict[str, Any]:
    """Verification summary of a track: state, accumulated log-odds, optional ML probability, and reasons."""
    v = vcfg or VerifyConfig()
    reasons = []
    reasons.append(f"{track.n_eff} independent view(s) from {track.n_obs} observation(s)")
    reasons.append(f"mean confidence {track.mean_conf:.2f} (std {track.conf_std:.2f})")
    if track.nis_n > 1:
        reasons.append(f"mean position innovation {track.nis_sum / track.nis_n:.2f} (expected ~2)")
    if track.ml_prob is not None:
        reasons.append(f"ML calibrated verification probability {track.ml_prob:.3f}")
    return {"state": track.vstate, "log_odds": track.L, "independent_views": track.n_eff,
            "observations": track.n_obs, "misses": track.misses,
            "ml_prob": round(track.ml_prob, 4) if track.ml_prob is not None else None,
            "verifier_mode": "hybrid_ml_physics" if track.ml_prob is not None else "log_odds_only",
            "reasons": reasons,
            "thresholds": {"provisional": v.thr_provisional, "verified": v.thr_verified, "rejected": v.thr_rejected,
                           "ml_provisional": v.thr_ml_provisional, "ml_verified": v.thr_ml_verified,
                           "ml_rejected": v.thr_ml_rejected}}


def _kalman_update_ne(track: Track, measurement: Mapping[str, Any]) -> Dict[str, Any]:
    """Apply one position measurement {north_m, east_m, sigma_m[, timestamp]} to a track's filter.
    Returns {"accepted", "nis", "position", "position_sigma_m"}; invalid input is rejected, not raised."""
    try:
        n, e = float(measurement["north_m"]), float(measurement["east_m"])
        sig = float(measurement.get("sigma_m", 0.5))
        ts = float(measurement.get("timestamp", track.kf.t))
    except (KeyError, TypeError, ValueError):
        return {"accepted": False, "nis": None, "position": list(track.position), "position_sigma_m": list(track.kf.pos_sigma)}
    track.kf.predict(ts)
    nis = track.kf.update(n, e, sig)
    return {"accepted": nis is not None, "nis": nis, "position": list(track.position),
            "position_sigma_m": list(track.kf.pos_sigma)}


# =========================================================================== #
# TRACKER
# =========================================================================== #
@dataclass
class TrackerConfig:
    max_misses: int = 3                 # consecutive OBSERVABLE misses before a track dies
    iou_threshold: float = 0.10
    geo_gate_m: float = 0.5             # max ground distance track <-> detection (keep below half the panel pitch)
    w_geo: float = 0.5
    w_iou: float = 0.5
    class_aware: bool = True
    use_motion_compensation: bool = True
    min_hits: int = 2
    max_active_tracks: int = 3000
    max_obs_per_track: int = 12
    max_frames_per_track: int = 64
    max_archive: int = 20000
    kf_q_accel: float = 0.02            # objects are (nearly) static; the filter still allows slow drift
    kf_sigma_vel0: float = 0.5
    kf_max_dt_s: float = 10.0
    kf_sigma_floor_m: float = 0.05
    track_timeout_s: float = 900.0      # unseen this long -> archived
    observable_margin: float = 0.03     # image-border fraction ignored when deciding "could the track be seen?"


_BIG = 1e6


def _iou(a: BBox, b: BBox) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 1e-12 else 0.0


class Tracker:
    """Persistent multi-object tracker in local metres with ego-motion compensation.

    Per frame: (1) tracks that could be SEEN in this frame (predicted position inside the image
    footprint) are the only ones that can be 'missed'; (2) candidate pairs come from a hash grid;
    (3) pairs are gated by distance, class and (motion-compensated) IoU; (4) each connected group of
    candidates is solved optimally with the Hungarian algorithm; (5) unmatched detections start tracks."""

    def __init__(self, georef: DirectGeoreferencer, cfg: TrackerConfig, vcfg: VerifyConfig) -> None:
        self.georef, self.cfg, self.vcfg = georef, cfg, vcfg
        self.tracks: Dict[int, Track] = {}
        self.archive: Deque[Track] = collections.deque()
        self.next_id = 1
        self.counters = {"assoc_calls": 0, "pairs_evaluated": 0, "tracks_created": 0, "tracks_expired": 0,
                         "tracks_evicted": 0, "archive_dropped": 0, "truncated_unmatched": 0}

    def reset(self) -> None:
        self.tracks.clear()
        self.archive.clear()
        self.next_id = 1
        for k in self.counters:
            self.counters[k] = 0

    # -- helpers ------------------------------------------------------------------- #
    def _predicted_bbox(self, trk: Track, g: FrameGeom, pn: float, pe: float) -> Optional[BBox]:
        if not self.cfg.use_motion_compensation or not trk.fp_rel:
            return trk.last_bbox
        us, vs = [], []
        for dn, de in trk.fp_rel:
            px = self.georef.project_ne(g, pn + dn, pe + de)
            if px is None:
                return None
            us.append(px[0])
            vs.append(px[1])
        return (min(us), min(vs), max(us), max(vs))

    def _archive(self, trk: Track, reason: str) -> None:
        trk.state = "dead"
        trk.expired_reason = reason
        if trk.vstate == "tentative" and trk.n_eff < self.vcfg.min_views_provisional:
            trk.vstate = "rejected" if trk.hits < self.cfg.min_hits else trk.vstate
        self.tracks.pop(trk.id, None)
        self.archive.append(trk)
        self.counters["tracks_expired"] += 1
        while len(self.archive) > self.cfg.max_archive:
            drop = next((t for t in self.archive if t.vstate == "rejected" or t.hits < self.cfg.min_hits), None)
            if drop is not None:
                self.archive.remove(drop)
            else:
                self.archive.popleft()
            self.counters["archive_dropped"] += 1

    def _evict_if_needed(self) -> None:
        over = len(self.tracks) - self.cfg.max_active_tracks
        if over <= 0:
            return
        order = sorted(self.tracks.values(), key=lambda t: (t.state == "active", t.last_ts))
        for t in order[:over]:
            self._archive(t, "evicted_capacity")
            self.counters["tracks_evicted"] += 1

    # -- main step ------------------------------------------------------------------ #
    def step(self, frame_idx: int, ts: float, dets: List[GeoDet], g: FrameGeom, footprint: Optional[List[NE]],
             events: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        cfg, vcfg = self.cfg, self.vcfg
        self.counters["assoc_calls"] += 1
        drone_ne = (g.n0, g.e0)
        # tracks unseen for longer than the timeout are archived BEFORE matching (they can no longer be re-associated)
        for t in [t for t in self.tracks.values() if ts - t.last_ts > cfg.track_timeout_s]:
            self._archive(t, "timeout")
        live = list(self.tracks.values())
        fb = bbox_of(footprint) if footprint else None
        gate = cfg.geo_gate_m
        cam = self.georef.camera
        mx, my = cfg.observable_margin * cam.image_w, cfg.observable_margin * cam.image_h

        # predicted positions of tracks that could be in this frame
        cand: List[Tuple[Track, float, float, bool]] = []
        for t in live:
            dt = min(max(ts - t.kf.t, 0.0), cfg.kf_max_dt_s)
            pn, pe = t.kf.x[0] + dt * t.kf.x[2], t.kf.x[1] + dt * t.kf.x[3]
            if fb is not None and not (fb[0] - gate <= pn <= fb[2] + gate and fb[1] - gate <= pe <= fb[3] + gate):
                continue
            observable = False
            if footprint is not None and point_in_polygon(pn, pe, footprint):
                px = self.georef.project_ne(g, pn, pe)
                observable = px is not None and mx <= px[0] <= cam.image_w - mx and my <= px[1] <= cam.image_h - my
            cand.append((t, pn, pe, observable))

        # candidate pairs. A box cut by the image border has a centre biased toward the image interior (by up to
        # half the object size), so it is matched with a wider distance limit but must lie INSIDE the track's
        # predicted box (intersection over detection area), which keeps it from jumping to a neighbouring panel.
        pairs: Dict[Tuple[int, int], float] = {}
        if cand and dets:
            trunc_extra = max((0.5 * max(d.width_m, d.length_m) for d in dets if d.truncated), default=0.0)
            idx = GridIndex(max(gate + trunc_extra, 0.05))
            for d in dets:
                idx.add(d.n, d.e)
            for ti, (t, pn, pe, _) in enumerate(cand):
                tcls = t.class_id
                pred: Optional[BBox] = None
                ready = False
                for j in idx.near(pn, pe, gate + trunc_extra):
                    gd = dets[j]
                    if cfg.class_aware and gd.det.class_id != tcls:
                        continue
                    dist = math.hypot(gd.n - pn, gd.e - pe)
                    limit = gate + (0.5 * max(gd.width_m, gd.length_m) if gd.truncated else 0.0)
                    if dist > limit:
                        continue
                    self.counters["pairs_evaluated"] += 1
                    if not ready:
                        pred, ready = self._predicted_bbox(t, g, pn, pe), True
                    if gd.truncated:
                        if pred is None or not t.fp_rel:
                            continue
                        b = gd.det.bbox
                        ix = max(0.0, min(pred[2], b[2]) - max(pred[0], b[0])) * max(0.0, min(pred[3], b[3]) - max(pred[1], b[1]))
                        iod = ix / max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
                        if iod < 0.6:
                            continue
                        pairs[(ti, j)] = cfg.w_geo * (dist / limit) + cfg.w_iou * (1.0 - iod)
                        continue
                    iou = _iou(pred, gd.det.bbox) if pred is not None else None
                    if iou is not None and iou < cfg.iou_threshold:
                        continue
                    pairs[(ti, j)] = cfg.w_geo * (dist / gate) + cfg.w_iou * (1.0 - (iou if iou is not None else 0.5))

        # optimal assignment per connected group
        matches: List[Tuple[int, int]] = []
        if pairs:
            parent: Dict[Tuple[str, int], Tuple[str, int]] = {}

            def find(a: Tuple[str, int]) -> Tuple[str, int]:
                parent.setdefault(a, a)
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a
            for (ti, j) in pairs:
                parent[find(("t", ti))] = find(("d", j))
            groups: Dict[Tuple[str, int], Tuple[set, set]] = {}
            for (ti, j) in pairs:
                root = find(("t", ti))
                gset = groups.setdefault(root, (set(), set()))
                gset[0].add(ti)
                gset[1].add(j)
            for ts_set, ds_set in groups.values():
                tl, dl = sorted(ts_set), sorted(ds_set)
                if len(tl) == 1 and len(dl) == 1:
                    matches.append((tl[0], dl[0]))
                    continue
                cost = [[pairs.get((ti, j), _BIG) for j in dl] for ti in tl]
                for r, c in solve_assignment(cost):
                    if cost[r][c] < _BIG:
                        matches.append((tl[r], dl[c]))

        matched_t = {ti for ti, _ in matches}
        matched_d = {j for _, j in matches}
        observed: List[Track] = []
        new_tracks: List[Track] = []
        for ti, j in matches:
            t, pn, pe, _ = cand[ti]
            gd_m = dets[j]
            gmc_dist = math.hypot(gd_m.n - pn, gd_m.e - pe)
            prev_state = t.vstate
            t.observe(frame_idx, ts, gd_m, drone_ne, vcfg, sigma_floor=cfg.kf_sigma_floor_m,
                      use_position=not gd_m.truncated, gmc_residual_m=gmc_dist)
            observed.append(t)
            if events is not None and t.vstate != prev_state:
                events.append({"event": "verification_changed", "track_id": t.id, "from": prev_state,
                               "to": t.vstate, "frame": frame_idx, "log_odds": t.L,
                               "ml_prob": round(t.ml_prob, 4) if t.ml_prob is not None else None})
        missed = 0
        for ti, (t, _, _, observable) in enumerate(cand):
            if ti not in matched_t and observable:
                t.missed(ts, drone_ne, vcfg, cfg.max_misses)
                missed += 1
                if t.state == "dead":
                    self._archive(t, "max_misses")
                    if events is not None:
                        events.append({"event": "track_expired", "track_id": t.id, "frame": frame_idx,
                                       "reason": "max_misses", "hits": t.hits})
        for j, gd in enumerate(dets):
            if j in matched_d:
                continue
            if gd.truncated:                       # never start a track from a box cut by the border: wait for a full view
                self.counters["truncated_unmatched"] += 1
                continue
            t = Track(self.next_id, frame_idx, ts, gd, kf_q=cfg.kf_q_accel, kf_v0=cfg.kf_sigma_vel0,
                      kf_max_dt=cfg.kf_max_dt_s, sigma_floor=cfg.kf_sigma_floor_m, max_obs=cfg.max_obs_per_track,
                      max_frames=cfg.max_frames_per_track)
            self.next_id += 1
            t.observe(frame_idx, ts, gd, drone_ne, vcfg, sigma_floor=cfg.kf_sigma_floor_m, first=True)
            self.tracks[t.id] = t
            observed.append(t)
            new_tracks.append(t)
            self.counters["tracks_created"] += 1
            if events is not None:
                events.append({"event": "track_created", "track_id": t.id, "frame": frame_idx,
                               "class": gd.det.class_name})
        self._evict_if_needed()
        return {"observed": observed, "new": new_tracks, "missed": missed, "matched": len(matches)}

    def all_tracks(self) -> List[Track]:
        return list(self.archive) + list(self.tracks.values())


# =========================================================================== #
# SPATIAL DEDUPLICATION (cross-pass / ID-break merging)
# =========================================================================== #
class InventoryItem:
    """One unique physical object in the final catalog."""

    __slots__ = ("catalog_id", "label", "kind", "track_id", "merged_track_ids", "class_id", "class_name", "severity",
                 "n", "e", "raw_n", "raw_e", "sigma_n", "sigma_e", "width_m", "length_m", "footprint", "confidence",
                 "mean_confidence", "hits", "first_frame", "last_frame", "first_ts", "last_ts", "vstate", "log_odds",
                 "views", "a_panel_ids", "parent_catalog_id", "lat", "lon", "condition", "kind", "fp_source")

    def __init__(self) -> None:
        self.catalog_id = 0
        self.label = ""
        self.parent_catalog_id: Optional[int] = None


class SpatialDeduplicator:
    """Greedy seed clustering (not single-linkage, which would chain whole rows of closely spaced
    panels). Seeds are visited by (severity desc, confidence desc); a seed absorbs unclaimed same-class
    tracks within `threshold_m` of the SEED, unless the two were ever seen in the SAME frame (then they are
    different objects). Original track IDs are preserved in `merged_track_ids`."""

    def __init__(self, threshold_m: float, *, class_aware: bool = True, respect_cooccurrence: bool = True) -> None:
        if threshold_m <= 0:
            raise ValueError("threshold_m must be > 0")
        self.threshold, self.class_aware, self.respect = threshold_m, class_aware, respect_cooccurrence

    def deduplicate(self, tracks: Sequence[Track]) -> List[List[Track]]:
        """Return groups of tracks, each group being one physical object (seed first)."""
        items = list(tracks)
        n = len(items)
        if n == 0:
            return []
        idx = GridIndex(self.threshold)
        for t in items:
            idx.add(*t.position)
        order = sorted(range(n), key=lambda i: (-items[i].severity, -items[i].conf_best, items[i].id))
        used = [False] * n
        groups: List[List[Track]] = []
        for s in order:
            if used[s]:
                continue
            used[s] = True
            seed = items[s]
            members = [seed]
            frames = set(seed.frames)
            cands = []
            for j in idx.near(seed.position[0], seed.position[1], self.threshold):
                if used[j]:
                    continue
                o = items[j]
                if self.class_aware and o.class_id != seed.class_id:
                    continue
                cands.append((math.hypot(o.position[0] - seed.position[0], o.position[1] - seed.position[1]), j))
            for _, j in sorted(cands):
                o = items[j]
                if self.respect and frames & set(o.frames):
                    continue
                used[j] = True
                members.append(o)
                frames |= set(o.frames)
            groups.append(members)
        return groups


# =========================================================================== #
# COVERAGE MAP (which parts of the AOI have actually been looked at)
# =========================================================================== #
class CoverageMap:
    """Raster of AOI cells counting how many accepted frames saw each cell (counts saturate at 255).
    A missing panel may only be inferred where this count is high enough."""

    def __init__(self, aoi: AOI, cell_m: float = 1.0, max_cells: int = 60000) -> None:
        n0, e0, n1, e1 = aoi.bbox
        cell = max(cell_m, math.sqrt(max((n1 - n0) * (e1 - e0), 1.0) / max_cells))
        self.aoi, self.cell, self.n0, self.e0 = aoi, cell, n0, e0
        self.rows = max(1, int(math.ceil((n1 - n0) / cell)))
        self.cols = max(1, int(math.ceil((e1 - e0) / cell)))
        self.data = bytearray(self.rows * self.cols)
        self.mask = bytearray(self.rows * self.cols)
        for r in range(self.rows):
            n = n0 + (r + 0.5) * cell
            for c in range(self.cols):
                if point_in_polygon(n, e0 + (c + 0.5) * cell, aoi.poly):
                    self.mask[r * self.cols + c] = 1
        self.aoi_cells = sum(self.mask)

    def add_polygon(self, poly: Sequence[NE]) -> int:
        """Count one frame over a convex ground polygon (scan-line fill). Returns cells touched."""
        if len(poly) < 3:
            return 0
        bn0, _, bn1, _ = bbox_of(poly)
        r0 = max(0, int((bn0 - self.n0) / self.cell))
        r1 = min(self.rows - 1, int((bn1 - self.n0) / self.cell))
        touched = 0
        k = len(poly)
        for r in range(r0, r1 + 1):
            n = self.n0 + (r + 0.5) * self.cell
            es = []
            for i in range(k):
                (na, ea), (nb, eb) = poly[i], poly[(i + 1) % k]
                if (na <= n < nb) or (nb <= n < na):
                    es.append(ea + (n - na) * (eb - ea) / (nb - na))
            if len(es) < 2:
                continue
            c0 = max(0, int(math.ceil((min(es) - self.e0) / self.cell - 0.5)))
            c1 = min(self.cols - 1, int((max(es) - self.e0) / self.cell - 0.5))
            base = r * self.cols
            for c in range(c0, c1 + 1):
                if self.data[base + c] < 255:
                    self.data[base + c] += 1
                touched += 1
        return touched

    def views_at(self, n: float, e: float) -> int:
        r, c = int((n - self.n0) / self.cell), int((e - self.e0) / self.cell)
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return self.data[r * self.cols + c]
        return 0

    def min_views_around(self, n: float, e: float, half_n: float, half_e: float) -> int:
        return min(self.views_at(n + dn, e + de) for dn in (-half_n, 0.0, half_n) for de in (-half_e, 0.0, half_e))

    def stats(self) -> Dict[str, Any]:
        m = self.aoi_cells or 1
        covered = [i for i in range(len(self.mask)) if self.mask[i] and self.data[i] > 0]
        multi = sum(1 for i in covered if self.data[i] >= 3)
        return {"cell_m": self.cell, "aoi_cells": self.aoi_cells, "covered_fraction": len(covered) / m,
                "covered_3plus_frames_fraction": multi / m,
                "mean_views_over_covered": (sum(self.data[i] for i in covered) / len(covered)) if covered else 0.0}

    def to_b64(self) -> str:
        return base64.b64encode(zlib.compress(bytes(self.data), 6)).decode("ascii")

    def load_b64(self, s: str) -> None:
        raw = zlib.decompress(base64.b64decode(s))
        if len(raw) == len(self.data):
            self.data[:] = raw


# =========================================================================== #
# EDGE-AI 3: SOLAR-ARRAY SPATIAL INTELLIGENCE (RANSAC grid, DBSCAN clustering, expected cells)
# =========================================================================== #
@dataclass
class GridConfig:
    ransac_iterations: int = 80             # bounded work, same cost whatever the array size
    angle_tol_deg: float = 4.0
    max_points: int = 800                   # panels sampled for the analysis
    min_panels: int = 12
    min_inlier_fraction: float = 0.6        # share of panels that must sit near a lattice node
    node_tol_frac: float = 0.25             # inlier tolerance as a fraction of the pitch
    dbscan_eps_pitch_factor: float = 1.6
    dbscan_min_pts: int = 3
    defect_eps_m: float = 6.0
    defect_min_pts: int = 3
    min_coverage_frames: int = 3            # frames that must have seen a cell before absence is inferred
    expected_region: str = "observed_rows"  # "observed_rows" (rows AND columns interior) or "aoi"
    seed: int = 7


def dbscan(points: Sequence[NE], eps: float, min_pts: int) -> List[int]:
    """DBSCAN with a hash-grid neighbour index. Returns a cluster label per point (-1 = noise)."""
    n = len(points)
    idx = GridIndex(eps)
    for p in points:
        idx.add(*p)
    labels = [-2] * n                                      # -2 unvisited
    cid = 0
    for i in range(n):
        if labels[i] != -2:
            continue
        nb = idx.near(points[i][0], points[i][1], eps)
        if len(nb) < min_pts:
            labels[i] = -1
            continue
        labels[i] = cid
        queue = [j for j in nb if j != i]
        while queue:
            j = queue.pop()
            if labels[j] == -1:
                labels[j] = cid
            if labels[j] != -2:
                continue
            labels[j] = cid
            nb2 = idx.near(points[j][0], points[j][1], eps)
            if len(nb2) >= min_pts:
                queue.extend(k for k in nb2 if labels[k] in (-2, -1))
        cid += 1
    return labels


def _angdiff90(a: float, b: float) -> float:
    return ((a - b + 45.0) % 90.0) - 45.0


def _fit_axis_lattice(vals: Sequence[float], pitch: float, tol: float, iters: int, rng: random.Random):
    """RANSAC over the lattice origin along one axis. Returns (origin, pitch, inlier_flags)."""
    n = len(vals)
    best_inl, best_o = -1, vals[0]
    for _ in range(min(iters, n)):
        o = vals[rng.randrange(n)]
        inl = sum(1 for v in vals if abs(v - o - round((v - o) / pitch) * pitch) <= tol)
        if inl > best_inl:
            best_inl, best_o = inl, o
    for _ in range(2):                                     # regression refinement of origin and pitch
        ks, vs = [], []
        for v in vals:
            k = round((v - best_o) / pitch)
            if abs(v - best_o - k * pitch) <= tol:
                ks.append(k)
                vs.append(v)
        if len(set(ks)) < 3:
            break
        mk, mv = sum(ks) / len(ks), sum(vs) / len(vs)
        var = sum((k - mk) ** 2 for k in ks)
        if var <= 0:
            break
        slope = sum((k - mk) * (v - mv) for k, v in zip(ks, vs)) / var
        if 0.7 * pitch <= slope <= 1.3 * pitch:
            pitch = slope
        best_o = mv - slope * mk
    flags = [abs(v - best_o - round((v - best_o) / pitch) * pitch) <= tol for v in vals]
    return best_o, pitch, flags


def analyze_grid(panels: Sequence[Tuple[float, float]], defects: Sequence[Tuple[float, float, int]],
                 cfg: GridConfig, *, prior_pitch_along: Optional[float], prior_pitch_across: Optional[float],
                 heading_deg: float, panel_size: Tuple[float, float], coverage: Optional[CoverageMap],
                 aoi: Optional[AOI], frame: LocalFrame) -> Dict[str, Any]:
    """Estimate the array's orientation and regular grid, then report spatial anomalies.

    `panels` are (north, east) centres; `defects` are (north, east, severity). Missing panels are only
    CANDIDATES, and only inside the expected region AND where coverage is sufficient."""
    rng = random.Random(cfg.seed)
    out: Dict[str, Any] = {"status": "insufficient_evidence", "reason": None, "grid": None, "expected_panel_count": None,
                           "detected_panel_count": len(panels), "missing_panel_candidates": [],
                           "uncovered_expected_cells": 0, "spatial_clusters": [], "isolated_detections": [],
                           "outliers": [], "defect_clusters": [], "notes": []}
    pts = list(panels)
    if len(pts) > cfg.max_points:
        pts = rng.sample(pts, cfg.max_points)
    # ---- DBSCAN-style clustering (works without a grid) ------------------------------------------
    if len(panels) >= 3:
        spacing = prior_pitch_along or prior_pitch_across
        if spacing is None:
            idxn = GridIndex(5.0)
            for p in pts:
                idxn.add(*p)
            nn = []
            for p in pts[:200]:
                d = sorted(math.hypot(p[0] - q[0], p[1] - q[1]) for q in (idxn.pts[j] for j in idxn.near(p[0], p[1], 5.0)))
                if len(d) > 1:
                    nn.append(d[1])
            spacing = median(nn) if nn else 2.0
        eps = cfg.dbscan_eps_pitch_factor * max(prior_pitch_along or 0.0, prior_pitch_across or 0.0, spacing)
        labels = dbscan(list(panels), eps, cfg.dbscan_min_pts)
        sizes: Dict[int, int] = {}
        for lab in labels:
            if lab >= 0:
                sizes[lab] = sizes.get(lab, 0) + 1
        out["spatial_clusters"] = [{"cluster": k, "panels": v} for k, v in sorted(sizes.items())]
        out["isolated_detections"] = [{"north_m": p[0], "east_m": p[1], "latitude": frame.to_ll(*p)[0],
                                       "longitude": frame.to_ll(*p)[1], "reason": "no neighbouring panel within "
                                       f"{eps:.2f} m"} for p, lab in zip(panels, labels) if lab == -1]
    if defects:
        dlab = dbscan([(d[0], d[1]) for d in defects], cfg.defect_eps_m, cfg.defect_min_pts)
        groups: Dict[int, List[int]] = {}
        for i, lab in enumerate(dlab):
            if lab >= 0:
                groups.setdefault(lab, []).append(i)
        for lab, mem in groups.items():
            cn = sum(defects[i][0] for i in mem) / len(mem)
            ce = sum(defects[i][1] for i in mem) / len(mem)
            la, lo = frame.to_ll(cn, ce)
            out["defect_clusters"].append({"size": len(mem), "latitude": la, "longitude": lo,
                                           "max_severity": max(defects[i][2] for i in mem)})
        out["defect_clusters"].sort(key=lambda c: (-c["max_severity"], -c["size"]))
    if len(panels) < cfg.min_panels:
        out["reason"] = f"only {len(panels)} panels observed (need {cfg.min_panels})"
        return out

    # ---- RANSAC 1: dominant orientation from nearest-neighbour directions (mod 90 degrees) ------------
    idx = GridIndex(4.0)
    for p in pts:
        idx.add(*p)
    near_d = []
    for p in pts[:200]:
        ds = sorted(math.hypot(p[0] - q[0], p[1] - q[1]) for q in (idx.pts[j] for j in idx.near(p[0], p[1], 8.0)))
        if len(ds) > 1:
            near_d.append(ds[1])
    base = median(near_d) if near_d else 1.0
    radius = 2.2 * max(base, prior_pitch_along or 0.0, prior_pitch_across or 0.0)
    gidx = GridIndex(radius)
    for p in pts:
        gidx.add(*p)
    vecs: List[Tuple[float, float]] = []                    # (bearing_deg in [0,360), length)
    for p in pts:
        cands = sorted((math.hypot(gidx.pts[j][0] - p[0], gidx.pts[j][1] - p[1]), j) for j in gidx.near(p[0], p[1], radius))
        for d, j in cands[1:5]:
            q = gidx.pts[j]
            vecs.append((math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])) % 360.0, d))
    if len(vecs) < 8:
        out["reason"] = "too few neighbour vectors to estimate the grid"
        return out
    folded = [v[0] % 90.0 for v in vecs]
    best_theta, best_cnt = folded[0], -1
    for _ in range(cfg.ransac_iterations):
        th = folded[rng.randrange(len(folded))]
        cnt = sum(1 for a in folded if abs(_angdiff90(a, th)) <= cfg.angle_tol_deg)
        if cnt > best_cnt:
            best_cnt, best_theta = cnt, th
    inl = [a for a in folded if abs(_angdiff90(a, best_theta)) <= cfg.angle_tol_deg]
    sx = sum(math.sin(math.radians(4 * a)) for a in inl)
    cx = sum(math.cos(math.radians(4 * a)) for a in inl)
    theta = (math.degrees(math.atan2(sx, cx)) / 4.0) % 90.0
    orient_inlier_frac = len(inl) / len(folded)
    # axis closest to the mission heading is the "along" axis
    cands_axis = [theta, theta + 90.0]
    along_b = min(cands_axis, key=lambda b: abs(((heading_deg - b + 90.0) % 180.0) - 90.0))
    across_b = along_b + 90.0
    au, cu = bearing_to_unit(along_b), bearing_to_unit(across_b)
    # nearest-neighbour pitch estimates per axis
    la, lc = [], []
    for (b, d) in vecs:
        rel = abs(((b - along_b + 90.0) % 180.0) - 90.0)   # angle to the along axis, folded to 0..90
        if abs(_angdiff90(b, theta)) > cfg.angle_tol_deg:
            continue
        (la if rel < 45.0 else lc).append(d)
    est_a = median(la) if len(la) >= 3 else None
    est_c = median(lc) if len(lc) >= 3 else None
    pa = est_a or prior_pitch_along
    pc = est_c or prior_pitch_across
    if not pa or not pc:
        out["reason"] = "cannot estimate grid pitch on both axes"
        return out
    # ---- RANSAC 2: lattice origin and pitch along each axis ----------------------------------------------
    P = [(p[0] * au[0] + p[1] * au[1], p[0] * cu[0] + p[1] * cu[1]) for p in panels]
    pvals = [x[0] for x in P] if len(P) <= cfg.max_points else [x[0] for x in rng.sample(P, cfg.max_points)]
    qvals = [x[1] for x in P] if len(P) <= cfg.max_points else [x[1] for x in rng.sample(P, cfg.max_points)]
    best = None
    for (pp, pq, tag) in ((pa, pc, "estimated"), (prior_pitch_along, prior_pitch_across, "configured")):
        if not pp or not pq:
            continue
        o_p, pitch_p, f_p = _fit_axis_lattice(pvals, pp, cfg.node_tol_frac * pp, cfg.ransac_iterations, rng)
        o_q, pitch_q, f_q = _fit_axis_lattice(qvals, pq, cfg.node_tol_frac * pq, cfg.ransac_iterations, rng)
        # inlier = near a node on BOTH axes (evaluate on all panels)
        tp, tq = cfg.node_tol_frac * pitch_p, cfg.node_tol_frac * pitch_q
        ok = [abs(x[0] - o_p - round((x[0] - o_p) / pitch_p) * pitch_p) <= tp and
              abs(x[1] - o_q - round((x[1] - o_q) / pitch_q) * pitch_q) <= tq for x in P]
        frac = sum(ok) / len(P)
        if best is None or frac > best[0]:
            best = (frac, o_p, pitch_p, o_q, pitch_q, ok, tag)
    frac, o_p, pitch_p, o_q, pitch_q, ok, tag = best        # type: ignore[misc]
    grid = {"along_axis_bearing_deg": along_b % 180.0, "across_axis_bearing_deg": across_b % 180.0,
            "pitch_along_m": pitch_p, "pitch_across_m": pitch_q, "lattice_inlier_fraction": frac,
            "orientation_inlier_fraction": orient_inlier_frac, "pitch_source": tag,
            "mission_heading_deg": heading_deg % 360.0}
    out["grid"] = grid
    if prior_pitch_along and abs(pitch_p / prior_pitch_along - 1) > 0.15:
        out["notes"].append(f"estimated along-axis pitch {pitch_p:.2f} m differs from configured {prior_pitch_along:.2f} m")
    if prior_pitch_across and abs(pitch_q / prior_pitch_across - 1) > 0.15:
        out["notes"].append(f"estimated across-axis pitch {pitch_q:.2f} m differs from configured {prior_pitch_across:.2f} m")
    if frac < cfg.min_inlier_fraction:
        out["reason"] = f"only {frac:.0%} of panels sit on a regular grid (need {cfg.min_inlier_fraction:.0%}); grid geometry unreliable"
        return out
    out["outliers"] = [{"north_m": panels[i][0], "east_m": panels[i][1], "latitude": frame.to_ll(*panels[i])[0],
                        "longitude": frame.to_ll(*panels[i])[1], "reason": "off the regular grid"}
                       for i in range(len(panels)) if not ok[i]]

    # ---- expected grid cells and missing-panel candidates ----------------------------------------------------
    occ = {}
    for i, (pv, qv) in enumerate(P):
        if ok[i]:
            occ[(round((pv - o_p) / pitch_p), round((qv - o_q) / pitch_q))] = i
    expected = set()
    if cfg.expected_region == "aoi" and aoi is not None:
        ks = [k for k, _ in occ] or [0]
        ls = [l for _, l in occ] or [0]
        for a_ in range(min(ks) - 40, max(ks) + 41):
            for b_ in range(min(ls) - 40, max(ls) + 41):
                n_ = (o_p + a_ * pitch_p) * au[0] + (o_q + b_ * pitch_q) * cu[0]
                e_ = (o_p + a_ * pitch_p) * au[1] + (o_q + b_ * pitch_q) * cu[1]
                if aoi.contains_ne(n_, e_):
                    expected.add((a_, b_))
        out["notes"].append("expected region = whole AOI (assumes the array fills the AOI)")
    else:
        rows: Dict[int, List[int]] = {}
        cols: Dict[int, List[int]] = {}
        for (a_, b_) in occ:
            rows.setdefault(b_, []).append(a_)
            cols.setdefault(a_, []).append(b_)
        for b_, a_list in rows.items():
            for a_ in range(min(a_list), max(a_list) + 1):
                cl = cols.get(a_)
                if cl and min(cl) <= b_ <= max(cl):
                    expected.add((a_, b_))
    out["expected_panel_count"] = len(expected)
    hn, he = panel_size[0] / 2.0, panel_size[1] / 2.0
    for (a_, b_) in sorted(expected - set(occ)):
        pv, qv = o_p + a_ * pitch_p, o_q + b_ * pitch_q
        n_, e_ = pv * au[0] + qv * cu[0], pv * au[1] + qv * cu[1]
        views = coverage.min_views_around(n_, e_, hn, he) if coverage is not None else None
        if coverage is not None and views < cfg.min_coverage_frames:
            out["uncovered_expected_cells"] += 1
            continue
        la, lo = frame.to_ll(n_, e_)
        out["missing_panel_candidates"].append({
            "status": "candidate_missing", "grid_index_along": a_, "grid_index_across": b_, "north_m": n_,
            "east_m": e_, "latitude": la, "longitude": lo, "coverage_frames": views,
            "note": "expected by the array layout and sufficiently inspected, but no panel was detected; "
                    "not a confirmed absence"})
    out["status"] = "ok"
    if out["uncovered_expected_cells"]:
        out["notes"].append(f"{out['uncovered_expected_cells']} empty grid cell(s) were skipped: not enough inspection coverage")
    return out


# =========================================================================== #
# CLASSES, SEVERITY, CONDITION
# =========================================================================== #
DEFAULT_SEVERITY: Dict[str, int] = {
    "panel": 0, "solar_panel": 0, "clean": 0, "normal": 0,
    "dirty": 1, "soiled": 1, "dust": 1, "soiling": 1, "bird_drop": 1,        # Module A: Dirty / Soiled
    "shading": 2, "snail_trail": 2, "delamination": 2,
    "damaged": 3, "crack": 3,                                                  # Module A: Damaged
    "hotspot": 4, "broken": 5, "burn": 5,
}
PANEL_CLASSES = frozenset({"panel", "solar_panel", "clean", "normal", "dirty", "soiled", "damaged"})


def condition_of(class_name: str) -> str:
    """Module A panel condition (normal | dirty_soiled | damaged | unknown) for a class label."""
    n = class_name.strip().lower()
    if n in ("panel", "solar_panel", "clean", "normal"):
        return "normal"
    if any(k in n for k in ("dirty", "soil", "dust", "bird")):
        return "dirty_soiled"
    if any(k in n for k in ("damag", "crack", "broken", "burn", "hot", "delam", "snail", "shad")):
        return "damaged"
    return "unknown"


class TelemetryBuffer:
    """Bounded ring of recent poses for timestamp synchronisation (linear interpolation)."""

    def __init__(self, maxlen: int = 64) -> None:
        self.buf: Deque[DronePose] = collections.deque(maxlen=maxlen)

    def push(self, pose: DronePose) -> None:
        if pose.timestamp > 0 and (not self.buf or pose.timestamp > self.buf[-1].timestamp):
            self.buf.append(pose)

    @staticmethod
    def _lerp(a: DronePose, b: DronePose, f: float, ts: float) -> DronePose:
        def l(x: float, y: float) -> float:
            return x + f * (y - x)

        def la(x: float, y: float) -> float:
            return x + f * wrap180(y - x)
        return DronePose(l(a.latitude, b.latitude), l(a.longitude, b.longitude), l(a.altitude_m, b.altitude_m),
                         la(a.yaw, b.yaw), l(a.pitch, b.pitch), l(a.roll, b.roll), la(a.gimbal_yaw, b.gimbal_yaw),
                         l(a.gimbal_pitch, b.gimbal_pitch), l(a.gimbal_roll, b.gimbal_roll), ts)

    def pose_at(self, ts: float, max_extrapolation_s: float = 1.0) -> Tuple[Optional[DronePose], str]:
        """(pose, how) with how in {'interpolated', 'extrapolated', 'none'}."""
        b = self.buf
        if len(b) < 2:
            return None, "none"
        for i in range(len(b) - 1):
            a, c = b[i], b[i + 1]
            if a.timestamp <= ts <= c.timestamp:
                f = (ts - a.timestamp) / max(c.timestamp - a.timestamp, 1e-9)
                return self._lerp(a, c, f, ts), "interpolated"
        last, prev = b[-1], b[-2]
        if 0 < ts - last.timestamp <= max_extrapolation_s:
            f = (ts - prev.timestamp) / max(last.timestamp - prev.timestamp, 1e-9)
            return self._lerp(prev, last, f, ts), "extrapolated"
        return None, "none"


# =========================================================================== #
# THE ENGINE
# =========================================================================== #
MIN_BBOX_PX = 4.0          # boxes smaller than this in either direction are noise, not objects
_STAT_KEYS = ("frames_received", "frames_processed", "skipped_non_solar", "skipped_low_scene_confidence",
              "skipped_outside_aoi", "skipped_invalid_telemetry", "frames_without_detections",
              "skipped_horizon_gate", "skipped_not_processed", "skipped_out_of_order", "skipped_mission_mismatch",
              "rejected_invalid_packet", "inconsistent_frame_status", "unknown_classification_method",
              "telemetry_interpolated", "telemetry_extrapolated", "detections_in", "detections_used",
              "detections_dropped_over_limit", "detections_rejected_low_conf", "detections_rejected_malformed",
              "detections_rejected_georef")


class ModuleBEdge:
    """Module B engine. All inputs / outputs at the public boundary are plain dicts and JSON files.

    Typical use
        eng = ModuleBEdge.from_file("mission_target.json")
        eng.export_mission_constraints("module_b_mission_constraints.json")   # -> Module C
        for packet in packets_from_module_a:                                   # <- Module A
            eng.ingest_packet(packet)
        eng.finalize_inventory()
        eng.export_geojson("module_b_inventory.geojson")                       # -> Module D
        eng.export_geo_state("module_b_geo_state.json")
    """

    def __init__(self, mission: Mapping[str, Any], *, tracker_config: Optional[TrackerConfig] = None,
                 verify_config: Optional[VerifyConfig] = None, grid_config: Optional[GridConfig] = None,
                 error_budget: Optional[ErrorBudget] = None, camera_axis_remap: bool = True,
                 gimbal_yaw_is_absolute: bool = False, event_log_path: Optional[Union[str, Path]] = None,
                 max_event_log_bytes: int = 2_000_000, checkpoint_path: Optional[Union[str, Path]] = None,
                 checkpoint_every_frames: int = 0, grid_analysis_every_frames: int = 0,
                 dedup_distance_m: Optional[float] = None, max_recent_events: int = 500) -> None:
        self._opts = dict(tracker_config=tracker_config, verify_config=verify_config, grid_config=grid_config,
                          error_budget=error_budget, camera_axis_remap=camera_axis_remap,
                          gimbal_yaw_is_absolute=gimbal_yaw_is_absolute)
        self.event_log_path = Path(event_log_path) if event_log_path else None
        self.max_event_log_bytes = max_event_log_bytes
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.checkpoint_every = checkpoint_every_frames
        self.grid_every = grid_analysis_every_frames
        self._dedup_override = dedup_distance_m
        self.recent_events: Deque[Dict[str, Any]] = collections.deque(maxlen=max_recent_events)
        self._event_fh = None
        self.set_mission(mission)

    # -- construction / mission ---------------------------------------------------- #
    @classmethod
    def from_file(cls, path: Union[str, Path], **kw: Any) -> "ModuleBEdge":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), **kw)

    def set_mission(self, mission: Mapping[str, Any]) -> List[Dict[str, str]]:
        """(Re)initialise everything for a mission. Raises ValueError listing all mission errors.
        Returns the list of warnings."""
        m = normalize_mission(mission)
        issues = validate_mission(m)
        errors = [i for i in issues if i["level"] == "error"]
        if errors:
            raise ValueError("invalid mission: " + "; ".join(f"{i['code']}: {i['message']}" for i in errors))
        o = self._opts
        self.mission = m
        self.mission_warnings = [i for i in issues if i["level"] == "warning"]
        self.camera = camera_from_mission(m)
        self.aoi = AOI.from_mission(m)
        self.frame = self.aoi.frame
        arr, pr = m["solar_array"], m["processing"]
        self.panel_w, self.panel_l = float(arr["panel_width_m"]), float(arr["panel_length_m"])
        self.pitch_x, self.pitch_y = float(arr["panel_pitch_x_m"]), float(arr["panel_pitch_y_m"])
        mpitch = min(self.pitch_x, self.pitch_y)
        self.georef = DirectGeoreferencer(self.camera, camera_axis_remap=o["camera_axis_remap"],
                                          gimbal_yaw_is_absolute=o["gimbal_yaw_is_absolute"], frame=self.frame,
                                          panel_mount_height_m=float(arr.get("mount_height_m") or 0.0),
                                          error_budget=o["error_budget"])
        self.tcfg = o["tracker_config"] or TrackerConfig(
            geo_gate_m=min(1.0, max(0.15, 0.35 * mpitch)), min_hits=2, max_active_tracks=int(pr["max_active_tracks"]),
            max_obs_per_track=int(pr["max_obs_per_track"]))
        self.vcfg = o["verify_config"] or VerifyConfig()
        self.gcfg = o["grid_config"] or GridConfig()
        self.dedup_m = self._dedup_override or min(2.0, max(0.25, 0.45 * mpitch))
        self.min_scene_conf = float(pr["min_scene_conf"])
        self.min_gimbal_pitch = float(pr["min_gimbal_pitch_deg"])
        self.max_dets = int(pr["max_detections_per_frame"])
        self.max_skew = float(pr["max_telemetry_skew_s"])
        self.min_det_conf = float(pr["min_detection_conf"])
        self.reset_mission()
        return self.mission_warnings

    def reset_mission(self) -> None:
        """Forget all tracking state, counters and outputs; keep the mission configuration."""
        self.tracker = Tracker(self.georef, self.tcfg, self.vcfg)
        self.coverage = CoverageMap(self.aoi)
        self.telemetry = TelemetryBuffer()
        self.stats: Dict[str, int] = {k: 0 for k in _STAT_KEYS}
        self.last_frame_id, self.last_ts = -1, -math.inf
        self.last_pose: Optional[DronePose] = None
        self.speed_mps = 0.0
        self.inventory: Optional[List[InventoryItem]] = None
        self.grid_result: Optional[Dict[str, Any]] = None
        self._grid_frames = -1
        self._known_missing: set = set()
        self.recent_events.clear()
        self._close_event_log()
        self._emit({"event": "mission_reset", "mission_id": self.mission["mission_id"]})

    # -- events ---------------------------------------------------------------------- #
    def _close_event_log(self) -> None:
        if self._event_fh is not None:
            try:
                self._event_fh.close()
            finally:
                self._event_fh = None

    def _emit(self, ev: Dict[str, Any]) -> None:
        ev = dict(ev)
        ev.setdefault("timestamp", self.last_ts if math.isfinite(self.last_ts) else time.time())
        self.recent_events.append(ev)
        if self.event_log_path is None:
            return
        try:
            if self._event_fh is None:
                self.event_log_path.parent.mkdir(parents=True, exist_ok=True)
                self._event_fh = open(self.event_log_path, "a", encoding="utf-8", buffering=1)
            if self._event_fh.tell() > self.max_event_log_bytes:       # bounded log: keep one rotated copy
                self._event_fh.close()
                os.replace(self.event_log_path, self.event_log_path.with_name(self.event_log_path.name + ".1"))
                self._event_fh = open(self.event_log_path, "a", encoding="utf-8", buffering=1)
            self._event_fh.write(dumps_strict(ev) + "\n")
        except OSError as exc:                                          # logging must never stop the mission
            logger.warning("event log write failed: %s", exc)
            self._event_fh = None

    # -- mission outputs -------------------------------------------------------------- #
    def generate_mission_constraints(self) -> Dict[str, Any]:
        return generate_mission_constraints(self.mission)

    def export_mission_constraints(self, path: Union[str, Path]) -> Path:
        return atomic_write_text(path, dumps_strict(self.generate_mission_constraints(), indent=2) + "\n")

    def save_mission(self, path: Union[str, Path]) -> Path:
        return atomic_write_text(path, dumps_strict(self.mission, indent=2) + "\n")

    # -- gates ------------------------------------------------------------------------- #
    def _cheap_outside(self, pose: DronePose, aoi: AOI) -> bool:
        """Bounding-box rejection: can the camera possibly see the AOI from here? (no rotation matrix)"""
        n, e = aoi.frame.to_ne(pose.latitude, pose.longitude)
        dep_min = abs(pose.gimbal_pitch) - self.camera.half_diagonal_fov_deg() - abs(pose.pitch) - abs(pose.roll)
        dep_min = max(MIN_DEPRESSION_DEG, dep_min)
        r_max = (pose.altitude_m - self.georef.mount_h) / math.tan(math.radians(min(dep_min, 89.9)))
        b = aoi.bbox
        dn = max(b[0] - n, 0.0, n - b[2])
        de = max(b[1] - e, 0.0, e - b[3])
        return math.hypot(dn, de) > r_max

    def _gate(self, pose: DronePose, aoi: Optional[AOI] = None) -> Tuple[Optional[str], Optional[FrameGeom]]:
        """None if the frame may be processed, else the rejection reason. Also returns the frame geometry
        (so accepted frames do not rebuild the rotation matrix)."""
        aoi = aoi or self.aoi
        if not pose.is_valid():
            return "invalid_telemetry", None
        if pose.gimbal_pitch > self.min_gimbal_pitch:
            return "horizon_gate", None
        if self._cheap_outside(pose, aoi):
            return "outside_aoi", None
        g = self.georef.make_frame_geom(pose, aoi.frame)
        if g is None:
            return "invalid_telemetry", None
        fp = self.georef.footprint_polygon(g)
        if fp is None:
            return "invalid_telemetry", None
        if not polygons_intersect(fp, aoi.poly):
            return "outside_aoi", None
        return None, g

    def should_capture_or_detect(self, pose: Union[DronePose, Mapping[str, Any]], aoi_bounds: Any = None) -> bool:
        """True if a frame taken at `pose` could see the AOI and is worth detecting on.
        Rejects invalid telemetry, gimbal pitch above the horizon limit (default -25 deg), and frames whose camera
        footprint cannot intersect the AOI. A drone outside the boundary is fine if its footprint overlaps."""
        p = pose if isinstance(pose, DronePose) else DronePose.from_dict(pose)
        aoi = AOI.from_bounds(aoi_bounds, self.aoi.heading_deg) if aoi_bounds is not None else self.aoi
        return self._gate(p, aoi)[0] is None

    def _classification_gate(self, c: Optional[Mapping[str, Any]]) -> Optional[str]:
        if not c:
            return None
        if c.get("scene_class") == "non_solar" or c.get("is_solar_pattern") is False:
            return "non_solar"
        conf = c.get("scene_confidence")
        if isinstance(conf, (int, float)) and conf < self.min_scene_conf:
            return "low_scene_confidence"
        return None

    # -- telemetry sync ------------------------------------------------------------------- #
    def _sync_pose(self, pose: DronePose, ts: float) -> Tuple[Optional[DronePose], float]:
        """Pose valid at the IMAGE timestamp and the extra position uncertainty this caused."""
        skew = pose.timestamp - ts
        if abs(skew) <= self.max_skew:
            return pose, abs(skew) * self.speed_mps
        p, how = self.telemetry.pose_at(ts)
        if p is None:
            return None, 0.0
        self.stats["telemetry_interpolated" if how == "interpolated" else "telemetry_extrapolated"] += 1
        return p, (0.0 if how == "interpolated" else abs(skew) * self.speed_mps)

    # -- packet ingestion --------------------------------------------------------------------- #
    def ingest_packet(self, packet: Mapping[str, Any]) -> Dict[str, Any]:
        """Process one Module A JSON packet. Never raises on bad input: returns a result dict
        {"status": "processed" | "skipped" | "rejected", "reason": ..., "frame_id": ...}."""
        st = self.stats
        try:
            if not isinstance(packet, Mapping):
                raise ValueError("packet is not an object")
            ver = str(packet.get("schema_version", ""))
            if not ver.startswith("1."):
                raise ValueError(f"unsupported schema_version {ver!r}")
            fid, ts = packet.get("frame_id"), packet.get("timestamp")
            if isinstance(fid, bool) or not isinstance(fid, int) or fid < 0:
                raise ValueError("frame_id must be a non-negative integer")
            if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(ts) or ts <= 0:
                raise ValueError("timestamp must be a positive number")
            img = packet.get("image") or {}
            iw, ih = img.get("width"), img.get("height")
            if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0 for x in (iw, ih)):
                raise ValueError("image.width / image.height must be positive")
            if abs((iw / ih) / (self.camera.image_w / self.camera.image_h) - 1.0) > 0.01:
                raise ValueError(f"image aspect ratio {iw}x{ih} does not match the camera calibration "
                                 f"{self.camera.image_w}x{self.camera.image_h}")
            fs = packet.get("frame_status")
            if not isinstance(fs, Mapping) or not isinstance(fs.get("processed"), bool):
                raise ValueError("frame_status.processed (bool) is required")
            dets = packet.get("detections") or []
            if not isinstance(dets, (list, tuple)):
                raise ValueError("detections must be a list")
            cls = packet.get("classification")
            if cls is not None:
                if not isinstance(cls, Mapping):
                    raise ValueError("classification must be an object")
                if cls.get("scene_class") is not None and cls["scene_class"] not in SCENE_CLASSES:
                    raise ValueError(f"unsupported scene_class {cls['scene_class']!r}")
                if cls.get("method") is not None and cls["method"] not in CLASSIFICATION_METHODS:
                    st["unknown_classification_method"] += 1
        except ValueError as exc:
            st["frames_received"] += 1
            st["rejected_invalid_packet"] += 1
            return {"status": "rejected", "reason": f"invalid_packet: {exc}", "frame_id": packet.get("frame_id") if isinstance(packet, Mapping) else None}
        mid = packet.get("mission_id")
        if mid is not None and mid != self.mission["mission_id"]:
            st["frames_received"] += 1
            st["skipped_mission_mismatch"] += 1
            return {"status": "skipped", "reason": "mission_id_mismatch", "frame_id": fid}
        pose_raw = packet.get("drone_pose")
        pose = DronePose.from_dict(pose_raw, default_timestamp=float(ts)) if isinstance(pose_raw, Mapping) else \
            DronePose(math.nan, math.nan, math.nan)
        if dets and fs.get("panel_detected") is False:
            st["inconsistent_frame_status"] += 1
        return self._handle_frame(fid, float(ts), dets, pose, (float(iw), float(ih)), cls, bool(fs["processed"]))

    def process_frame(self, frame_idx: int, detections: Sequence[Any], drone_pose: Union[DronePose, Mapping[str, Any]],
                      timestamp: Optional[float] = None, image_size: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
        """Process one already-classified frame. `detections` are 7-element lists or dicts (see Detection.coerce);
        an empty list is a valid frame in which nothing was detected."""
        pose = drone_pose if isinstance(drone_pose, DronePose) else DronePose.from_dict(
            drone_pose, default_timestamp=float(timestamp or 0.0))
        ts = float(timestamp if timestamp is not None else (pose.timestamp or frame_idx))
        if pose.timestamp <= 0:
            pose.timestamp = ts
        size = image_size or (float(self.camera.image_w), float(self.camera.image_h))
        return self._handle_frame(int(frame_idx), ts, list(detections), pose, size, None, True)

    # -- the frame pipeline --------------------------------------------------------------------- #
    def _handle_frame(self, fid: int, ts: float, raw_dets: Sequence[Any], pose: DronePose, size: Tuple[float, float],
                      classification: Optional[Mapping[str, Any]], processed: bool) -> Dict[str, Any]:
        st = self.stats
        st["frames_received"] += 1
        res: Dict[str, Any] = {"frame_id": fid}
        if fid <= self.last_frame_id and ts <= self.last_ts:
            st["skipped_out_of_order"] += 1
            return {**res, "status": "skipped", "reason": "out_of_order"}
        self.last_frame_id, self.last_ts = fid, ts
        self.inventory = None
        pose_ok = pose.is_valid()
        if pose_ok:                                         # cheap bookkeeping only
            if self.last_pose is not None and pose.timestamp > self.last_pose.timestamp:
                dn, de = self.frame.to_ne(pose.latitude, pose.longitude)
                pn, pe = self.frame.to_ne(self.last_pose.latitude, self.last_pose.longitude)
                v = math.hypot(dn - pn, de - pe) / (pose.timestamp - self.last_pose.timestamp)
                self.speed_mps = 0.7 * self.speed_mps + 0.3 * v if v < 60 else self.speed_mps
            self.telemetry.push(pose)
            self.last_pose = pose
        if not processed:
            st["skipped_not_processed"] += 1
            return {**res, "status": "skipped", "reason": "frame_not_processed_by_module_a"}
        why = self._classification_gate(classification)     # FAST PATH: no rotation matrices, no geometry
        if why is not None:
            st["skipped_non_solar" if why == "non_solar" else "skipped_low_scene_confidence"] += 1
            return {**res, "status": "skipped", "reason": why}
        if not pose_ok:
            st["skipped_invalid_telemetry"] += 1
            return {**res, "status": "skipped", "reason": "invalid_telemetry"}
        pose2, extra = self._sync_pose(pose, ts)
        if pose2 is None:
            st["skipped_invalid_telemetry"] += 1
            return {**res, "status": "skipped", "reason": "stale_telemetry"}
        why, g = self._gate(pose2)
        if why is not None:
            key = {"outside_aoi": "skipped_outside_aoi", "horizon_gate": "skipped_horizon_gate"}.get(why, "skipped_invalid_telemetry")
            st[key] += 1
            return {**res, "status": "skipped", "reason": why}
        assert g is not None
        g.extra_sigma = extra
        return self._process_accepted(fid, ts, raw_dets, g, size, res)

    def _process_accepted(self, fid: int, ts: float, raw_dets: Sequence[Any], g: FrameGeom, size: Tuple[float, float],
                          res: Dict[str, Any]) -> Dict[str, Any]:
        st, cam = self.stats, self.camera
        st["frames_processed"] += 1
        st["detections_in"] += len(raw_dets)
        sx, sy = cam.image_w / size[0], cam.image_h / size[1]
        good: List[Detection] = []
        for raw in raw_dets:
            try:
                d = Detection.coerce(raw)
            except (ValueError, KeyError, TypeError, IndexError):
                st["detections_rejected_malformed"] += 1
                continue
            if not (0.0 <= d.confidence <= 1.0) or d.x2 <= d.x1 or d.y2 <= d.y1:
                st["detections_rejected_malformed"] += 1
                continue
            if d.confidence < self.min_det_conf:
                st["detections_rejected_low_conf"] += 1
                continue
            x1, y1 = max(0.0, d.x1 * sx), max(0.0, d.y1 * sy)
            x2, y2 = min(float(cam.image_w), d.x2 * sx), min(float(cam.image_h), d.y2 * sy)
            if x2 - x1 < MIN_BBOX_PX or y2 - y1 < MIN_BBOX_PX:
                st["detections_rejected_malformed"] += 1
                continue
            good.append(Detection(x1, y1, x2, y2, d.confidence, d.class_id, d.class_name, d.a_panel_id))
        if len(good) > self.max_dets:
            good.sort(key=lambda d: -d.confidence)
            st["detections_dropped_over_limit"] += len(good) - self.max_dets
            good = good[:self.max_dets]
        geo: List[GeoDet] = []
        for d in good:
            gd, reason = georeference_bbox(self.georef, g, d, cam.image_w, cam.image_h)
            if gd is None:
                st["detections_rejected_georef"] += 1
            else:
                geo.append(gd)
        st["detections_used"] += len(geo)
        if not geo:
            st["frames_without_detections"] += 1
        fp = self.georef.footprint_polygon(g, 0.05)
        if fp is not None:
            self.coverage.add_polygon(fp)
        events: List[Dict[str, Any]] = []
        out = self.tracker.step(fid, ts, geo, g, fp, events)
        for ev in events:
            self._emit(ev)
        for t in out["new"]:
            t.severity = DEFAULT_SEVERITY.get(t.class_name.lower(), 1)
        res.update({"status": "processed", "reason": None, "detections_used": len(geo), "tracks_observed": len(out["observed"]),
                    "new_tracks": len(out["new"]), "missed_tracks": out["missed"],
                    "tracks": [self.track_to_dict(t) for t in out["observed"][:50]]})
        if self.grid_every and st["frames_processed"] % self.grid_every == 0:
            self.detect_missing_panels()
        if self.checkpoint_path and self.checkpoint_every and st["frames_processed"] % self.checkpoint_every == 0:
            self.save_checkpoint(self.checkpoint_path)
        return res

    # -- direct georeferencing (public) -------------------------------------------------------------- #
    def georeference_detection(self, detection: Any, drone_pose: Union[DronePose, Mapping[str, Any]]) -> Dict[str, Any]:
        """Georeference one detection. Returns a dict with "valid" and either the geographic result or a "reason".
        Positions are never invented: a ray that misses the ground gives valid=False."""
        pose = drone_pose if isinstance(drone_pose, DronePose) else DronePose.from_dict(drone_pose)
        try:
            d = Detection.coerce(detection)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            return {"valid": False, "reason": f"malformed_detection: {exc}"}
        g = self.georef.make_frame_geom(pose, self.frame)
        if g is None:
            return {"valid": False, "reason": "invalid_telemetry"}
        gd, reason = georeference_bbox(self.georef, g, d, self.camera.image_w, self.camera.image_h)
        if gd is None:
            return {"valid": False, "reason": reason}
        ll = self.frame.to_ll
        tilt = self.mission["solar_array"].get("panel_tilt_deg")
        area = gd.width_m * gd.length_m
        out = {"valid": True, "reason": None, "center": {"latitude": ll(gd.n, gd.e)[0], "longitude": ll(gd.n, gd.e)[1],
                                                           "north_m": gd.n, "east_m": gd.e},
               "corners_tl_tr_br_bl": [list(ll(c[0], c[1])) for c in gd.corners],
               "width_m": gd.width_m, "length_m": gd.length_m, "area_m2": area,
               "position_sigma_m": gd.sigma_m, "slant_range_m": gd.slant_m, "elevation_angle_deg": gd.off_nadir_deg,
               "truncated_by_image_edge": gd.truncated,
               "measurement": "ground projection onto the object plane (mount_height_m above ground)"}
        if isinstance(tilt, (int, float)) and 0 <= tilt < 85:
            out["panel_surface_area_m2_estimate"] = area / math.cos(math.radians(tilt))
            out["surface_note"] = "ground-projected area divided by cos(tilt); assumes tilt about the across-track axis"
        return out

    # -- track access -------------------------------------------------------------------------------------- #
    def get_track(self, tid: int) -> Optional[Track]:
        t = self.tracker.tracks.get(tid)
        if t is not None:
            return t
        return next((a for a in self.tracker.archive if a.id == tid), None)

    def _resolve(self, track: Union[Track, int]) -> Track:
        if isinstance(track, Track):
            return track
        t = self.get_track(int(track))
        if t is None:
            raise KeyError(f"unknown track id {track!r}")
        return t

    def track_to_dict(self, t: Track) -> Dict[str, Any]:
        lat, lon = self.frame.to_ll(*t.position)
        rl, ro = self.frame.to_ll(*t.raw_position)
        sn, se = t.kf.pos_sigma
        return {"track_id": t.id, "label": f"Track #{t.id}", "class_id": t.class_id, "class_name": t.class_name,
                "state": t.state, "verification_state": t.vstate, "confidence": t.conf_best,
                "mean_confidence": t.mean_conf, "latitude": lat, "longitude": lon,
                "raw_latitude": rl, "raw_longitude": ro, "filtered_sigma_m": [sn, se], "hits": t.hits,
                "misses": t.misses, "first_frame": t.first_frame, "last_frame": t.last_frame,
                "width_m": t.width_m, "length_m": t.length_m,
                "a_panel_id_candidate": max(t.a_ids.items(), key=lambda kv: kv[1])[0] if t.a_ids else None}

    def verify_track(self, track: Union[Track, int]) -> Dict[str, Any]:
        """Temporal verification summary for a track (object or id). Raises KeyError for an unknown id."""
        return _verify_summary(self._resolve(track), self.vcfg)

    def update_kalman_filter(self, track: Union[Track, int], measurement: Mapping[str, Any]) -> Dict[str, Any]:
        """Apply a position measurement to a track's Kalman filter. `measurement` has north_m/east_m (local metres)
        or latitude/longitude, plus optional sigma_m and timestamp. Invalid input returns accepted=False."""
        t = self._resolve(track)
        m = dict(measurement)
        if "north_m" not in m and "latitude" in m and "longitude" in m:
            try:
                m["north_m"], m["east_m"] = self.frame.to_ne(float(m["latitude"]), float(m["longitude"]))
            except (TypeError, ValueError):
                pass
        return _kalman_update_ne(t, m)

    # -- inventory ------------------------------------------------------------------------------------------ #
    @staticmethod
    def _state_from(L: float, n: int, v: VerifyConfig) -> str:
        if n >= 2 and L <= v.thr_rejected:
            return "rejected"
        if n >= v.min_views_verified and L >= v.thr_verified:
            return "verified"
        if n >= v.min_views_provisional and L >= v.thr_provisional:
            return "provisional"
        return "tentative"

    def _build_inventory(self) -> List[InventoryItem]:
        tcfg, v = self.tcfg, self.vcfg
        tracks = [t for t in self.tracker.all_tracks() if t.hits >= tcfg.min_hits and t.vstate != "rejected"]
        for t in tracks:
            t.severity = DEFAULT_SEVERITY.get(t.class_name.lower(), 1)
        groups = SpatialDeduplicator(self.dedup_m).deduplicate(tracks)
        items: List[InventoryItem] = []
        an, ae = bearing_to_unit(self.aoi.heading_deg)
        cn, ce = bearing_to_unit(self.aoi.heading_deg + 90.0)
        for grp in groups:
            seed = grp[0]
            wn = [1.0 / (t.kf.pos_sigma[0] ** 2) for t in grp]
            we = [1.0 / (t.kf.pos_sigma[1] ** 2) for t in grp]
            n = sum(w * t.position[0] for w, t in zip(wn, grp)) / sum(wn)
            e = sum(w * t.position[1] for w, t in zip(we, grp)) / sum(we)
            it = InventoryItem()
            it.sigma_n, it.sigma_e = 1.0 / math.sqrt(sum(wn)), 1.0 / math.sqrt(sum(we))
            it.n, it.e = n, e
            it.raw_n = sum(t.raw_position[0] for t in grp) / len(grp)
            it.raw_e = sum(t.raw_position[1] for t in grp) / len(grp)
            it.lat, it.lon = self.frame.to_ll(n, e)
            it.track_id = seed.id
            it.merged_track_ids = sorted(t.id for t in grp)
            it.class_id, it.class_name = seed.class_id, seed.class_name
            it.severity = DEFAULT_SEVERITY.get(seed.class_name.lower(), 1)
            it.kind = "panel" if seed.class_name.strip().lower() in PANEL_CLASSES else "defect"
            it.condition = condition_of(seed.class_name)
            ws = [t.width_m for t in grp if t.dims]
            ls = [t.length_m for t in grp if t.dims]
            it.width_m, it.length_m = (median(ws), median(ls)) if ws else (0.0, 0.0)
            if seed.fp_rel:
                it.footprint = [(n + dn, e + de) for dn, de in seed.fp_rel]
                it.fp_source = "observed"
            else:
                hw, hl = (self.panel_w if it.kind == "panel" else it.width_m or 0.2) / 2, \
                    (self.panel_l if it.kind == "panel" else it.length_m or 0.2) / 2
                it.footprint = [(n - hl * an - hw * cn, e - hl * ae - hw * ce), (n - hl * an + hw * cn, e - hl * ae + hw * ce),
                                (n + hl * an + hw * cn, e + hl * ae + hw * ce), (n + hl * an - hw * cn, e + hl * ae - hw * ce)]
                it.fp_source = "nominal"
                if not ws:
                    it.width_m, it.length_m = 2 * hw, 2 * hl
            it.confidence = max(t.conf_best for t in grp)
            tot = sum(t.n_obs for t in grp)
            it.mean_confidence = sum(t.conf_sum for t in grp) / tot if tot else 0.0
            it.hits = sum(t.hits for t in grp)
            it.first_frame, it.last_frame = min(t.first_frame for t in grp), max(t.last_frame for t in grp)
            it.first_ts, it.last_ts = min(t.first_ts for t in grp), max(t.last_ts for t in grp)
            it.log_odds, it.views = sum(t.L for t in grp), sum(t.n_eff for t in grp)
            it.vstate = self._state_from(it.log_odds, it.views, v)
            it.a_panel_ids = sorted({k for t in grp for k in t.a_ids})
            it.parent_catalog_id = None
            if it.vstate != "rejected":
                items.append(it)
        items.sort(key=lambda i: (i.first_ts, i.track_id))
        counters = {"panel": 0, "defect": 0}
        for k, it in enumerate(items, start=1):
            it.catalog_id = k
            counters[it.kind] += 1
            it.label = f"{'Panel' if it.kind == 'panel' else 'Defect'} #{counters[it.kind]}"
        panels = [i for i in items if i.kind == "panel"]
        if panels:
            idx = GridIndex(max(self.panel_l, 1.0))
            for p in panels:
                idx.add(p.n, p.e)
            for d in items:
                if d.kind == "defect":
                    near = idx.near(d.n, d.e, 0.5 * max(self.panel_l, self.panel_w) + 0.3)
                    if near:
                        j = min(near, key=lambda k: math.hypot(panels[k].n - d.n, panels[k].e - d.e))
                        d.parent_catalog_id = panels[j].catalog_id
        return items

    def finalize_inventory(self) -> List[Dict[str, Any]]:
        """Merge duplicate tracks into the unique catalog (cross-pass deduplication) and run the array analysis.
        Returns the inventory as plain dicts. Call after the mission, not inside the real-time loop."""
        self.inventory = self._build_inventory()
        self.detect_missing_panels()
        self._emit({"event": "inventory_finalized", "objects": len(self.inventory)})
        return [self.item_to_dict(i) for i in self.inventory]

    def item_to_dict(self, it: InventoryItem) -> Dict[str, Any]:
        corners = [list(self.frame.to_ll(n, e)) for n, e in it.footprint]
        tilt = self.mission["solar_array"].get("panel_tilt_deg")
        area = it.width_m * it.length_m
        d = {"catalog_id": it.catalog_id, "label": it.label, "track_id": it.track_id,
             "merged_track_ids": it.merged_track_ids, "a_panel_id_candidates": it.a_panel_ids,
             "object_kind": it.kind, "class_id": it.class_id, "class_name": it.class_name, "panel_condition": it.condition,
             "severity": it.severity, "confidence": it.confidence, "mean_confidence": it.mean_confidence,
             "verification_state": it.vstate, "log_odds": it.log_odds, "independent_views": it.views,
             "latitude": it.lat, "longitude": it.lon,
             "raw_latitude": self.frame.to_ll(it.raw_n, it.raw_e)[0], "raw_longitude": self.frame.to_ll(it.raw_n, it.raw_e)[1],
             "relative_sigma_m": math.hypot(it.sigma_n, it.sigma_e),
             "position_sigma_m": math.hypot(math.hypot(it.sigma_n, it.sigma_e), self.georef.budget.gps_sigma_m),
             "width_m": it.width_m, "length_m": it.length_m, "area_m2": area,
             "footprint_corners_latlon": corners, "footprint_source": it.fp_source, "hits": it.hits, "first_frame": it.first_frame,
             "last_frame": it.last_frame, "first_timestamp": it.first_ts, "last_timestamp": it.last_ts,
             "parent_catalog_id": it.parent_catalog_id}
        if isinstance(tilt, (int, float)) and 0 <= tilt < 85:
            d["panel_surface_area_m2_estimate"] = area / math.cos(math.radians(tilt))
        return d

    def _items(self) -> List[InventoryItem]:
        return self.inventory if self.inventory is not None else self._build_inventory()

    # -- Edge-AI 3 entry points ------------------------------------------------------------------------------- #
    def analyze_solar_grid(self) -> Dict[str, Any]:
        """RANSAC grid estimation + DBSCAN-style clustering + expected-cell analysis (see GridConfig).
        Missing panels are CANDIDATES only. Returns {"status": "ok" | "insufficient_evidence", ...}."""
        items = self._items()
        panels = [(i.n, i.e) for i in items if i.kind == "panel"]
        defects = [(i.n, i.e, i.severity) for i in items if i.kind == "defect"]
        h = self.aoi.heading_deg
        self.grid_result = analyze_grid(
            panels, defects, self.gcfg, prior_pitch_along=self.pitch_y, prior_pitch_across=self.pitch_x, heading_deg=h,
            panel_size=(min(self.panel_w, self.panel_l) / 2.0, min(self.panel_w, self.panel_l) / 2.0),
            coverage=self.coverage, aoi=self.aoi, frame=self.frame)
        isolated_def = []
        if panels:
            idx = GridIndex(max(self.panel_l, 1.0))
            for p in panels:
                idx.add(*p)
            for d in items:
                if d.kind == "defect" and not idx.near(d.n, d.e, 0.5 * max(self.panel_l, self.panel_w) + 0.5):
                    isolated_def.append({"catalog_id": d.catalog_id, "latitude": d.lat, "longitude": d.lon,
                                         "reason": "defect with no panel beneath it"})
        self.grid_result["isolated_defects"] = isolated_def
        self._grid_frames = self.stats["frames_processed"]
        return self.grid_result

    def detect_missing_panels(self) -> Dict[str, Any]:
        """Missing-panel candidates from the grid analysis (rerun if new frames arrived). Not confirmed absences."""
        if self.grid_result is None or self._grid_frames != self.stats["frames_processed"] or self.inventory is not None:
            self.analyze_solar_grid()
        r = self.grid_result
        assert r is not None
        for c in r["missing_panel_candidates"]:
            key = (c["grid_index_along"], c["grid_index_across"])
            if key not in self._known_missing:
                self._known_missing.add(key)
                self._emit({"event": "missing_panel_candidate", "latitude": c["latitude"], "longitude": c["longitude"],
                            "coverage_frames": c["coverage_frames"]})
        return {"status": r["status"], "reason": r["reason"], "candidates": r["missing_panel_candidates"],
                "expected_panel_count": r["expected_panel_count"], "detected_panel_count": r["detected_panel_count"],
                "uncovered_expected_cells": r["uncovered_expected_cells"], "notes": r["notes"]}

    # -- exports ------------------------------------------------------------------------------------------------ #
    @staticmethod
    def _ring_ccw(ring_lonlat: List[List[float]]) -> List[List[float]]:
        a = 0.0
        for i in range(len(ring_lonlat)):
            x1, y1 = ring_lonlat[i]
            x2, y2 = ring_lonlat[(i + 1) % len(ring_lonlat)]
            a += x1 * y2 - x2 * y1
        r = ring_lonlat if a > 0 else ring_lonlat[::-1]
        return r + [r[0]]

    def geojson(self, states: Sequence[str] = ("verified", "provisional", "tentative")) -> Dict[str, Any]:
        feats = []
        for it in self._items():
            if it.vstate not in states:
                continue
            d = self.item_to_dict(it)
            ring = self._ring_ccw([[c[1], c[0]] for c in d["footprint_corners_latlon"]])
            props = {k: v for k, v in d.items() if k != "footprint_corners_latlon"}
            feats.append({"type": "Feature", "id": it.catalog_id,
                          "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": props})
        return {"type": "FeatureCollection", "features": feats,
                "metadata": {"module": "B", "mission_id": self.mission["mission_id"], "schema_version": SCHEMA_VERSION,
                             "coordinate_order": "[longitude, latitude] (RFC 7946)", "generated_at": time.time(),
                             "states_included": list(states), "feature_count": len(feats)}}

    def export_geojson(self, path: Union[str, Path], states: Sequence[str] = ("verified", "provisional", "tentative")) -> Path:
        """Write the RFC 7946 inventory (WGS84, [lon, lat], closed counter-clockwise rings, strict JSON)."""
        return atomic_write_text(path, dumps_strict(self.geojson(states), indent=1) + "\n")

    def geo_state(self) -> Dict[str, Any]:
        items = self._items()
        grid = self.grid_result if (self.grid_result is not None and self._grid_frames == self.stats["frames_processed"]) else self.analyze_solar_grid()
        by_state: Dict[str, int] = {}
        for i in items:
            by_state[i.vstate] = by_state.get(i.vstate, 0) + 1
        p = self.last_pose
        return {
            "schema_version": SCHEMA_VERSION, "module": "B", "mission_id": self.mission["mission_id"], "generated_at": time.time(),
            "last_frame_id": self.last_frame_id if self.last_frame_id >= 0 else None,
            "last_timestamp": self.last_ts if math.isfinite(self.last_ts) else None,
            "drone": {k: getattr(p, k) for k in ("latitude", "longitude", "altitude_m", "yaw", "timestamp")} if p else None,
            "aoi": self.aoi.to_dict(),
            "active_tracks": [self.track_to_dict(t) for t in sorted(self.tracker.tracks.values(), key=lambda t: -t.last_ts)[:200]],
            "inventory_summary": {"objects": len(items), "by_verification_state": by_state,
                                  "panels": sum(1 for i in items if i.kind == "panel"),
                                  "defects": sum(1 for i in items if i.kind == "defect")},
            "verified_inventory": [self.item_to_dict(i) for i in items if i.vstate == "verified"],
            "defects": [self.item_to_dict(i) for i in items if i.kind == "defect"],
            "missing_panel_candidates": grid["missing_panel_candidates"],
            "spatial_anomalies": {"isolated_detections": grid["isolated_detections"], "outliers": grid["outliers"],
                                  "defect_clusters": grid["defect_clusters"], "isolated_defects": grid.get("isolated_defects", [])},
            "solar_grid": {"status": grid["status"], "reason": grid["reason"], "grid": grid["grid"],
                           "expected_panel_count": grid["expected_panel_count"],
                           "detected_panel_count": grid["detected_panel_count"], "clusters": grid["spatial_clusters"],
                           "uncovered_expected_cells": grid["uncovered_expected_cells"], "notes": grid["notes"]},
            "coverage": self.coverage.stats(),
            "statistics": {"processing": dict(self.stats), "tracker": dict(self.tracker.counters),
                           "georeferencing": dict(self.georef.counters), "active_tracks": len(self.tracker.tracks),
                           "archived_tracks": len(self.tracker.archive), "drone_speed_estimate_mps": self.speed_mps},
            "classification_rejections": {k: self.stats[k] for k in ("skipped_non_solar", "skipped_low_scene_confidence")},
            "gate_counters": {k: self.stats[k] for k in ("skipped_non_solar", "skipped_low_scene_confidence",
                                                         "skipped_outside_aoi", "skipped_invalid_telemetry",
                                                         "skipped_horizon_gate", "frames_without_detections")},
            "accuracy_note": "positions are a-priori error-budget estimates, not measured accuracy; verify against surveyed points"}

    def export_geo_state(self, path: Union[str, Path]) -> Path:
        return atomic_write_text(path, dumps_strict(self.geo_state(), indent=1) + "\n")

    def get_status(self) -> Dict[str, Any]:
        """Small status dict (cheap; safe to poll from Module D)."""
        s = self.stats
        return {"module": "B", "mission_id": self.mission["mission_id"], "frames_received": s["frames_received"],
                "frames_processed": s["frames_processed"], "last_frame_id": self.last_frame_id if self.last_frame_id >= 0 else None,
                "last_timestamp": self.last_ts if math.isfinite(self.last_ts) else None,
                "active_tracks": len(self.tracker.tracks), "archived_tracks": len(self.tracker.archive),
                "tracks_by_verification": {st: sum(1 for t in self.tracker.tracks.values() if t.vstate == st)
                                           for st in ("tentative", "provisional", "verified", "rejected")},
                "coverage_fraction": self.coverage.stats()["covered_fraction"], "skipped": {
                    k: s[k] for k in s if k.startswith("skipped_")} | {"frames_without_detections": s["frames_without_detections"]},
                "drone": ({"latitude": self.last_pose.latitude, "longitude": self.last_pose.longitude,
                           "altitude_m": self.last_pose.altitude_m} if self.last_pose else None)}

    # -- checkpoint -------------------------------------------------------------------------------------------------- #
    @staticmethod
    def _track_ck(t: Track) -> Dict[str, Any]:
        return {"id": t.id, "state": t.state, "kf": {"x": t.kf.x, "P": t.kf.P, "t": t.kf.t, "q": t.kf.q, "max_dt": t.kf.max_dt},
                "votes": {str(k): v for k, v in t.votes.items()}, "hits": t.hits, "misses": t.misses, "n_obs": t.n_obs,
                "conf_best": t.conf_best, "conf_sum": t.conf_sum, "conf_sq_sum": t.conf_sq_sum,
                "dims": list(t.dims), "fp_rel": [list(p) for p in t.fp_rel],
                "fp_conf": t.fp_conf, "first_frame": t.first_frame, "last_frame": t.last_frame, "first_ts": t.first_ts,
                "last_ts": t.last_ts, "frames": list(t.frames), "raw": [t.raw_w, t.raw_n, t.raw_e], "last_raw": list(t.last_raw),
                "sigma_last": t.sigma_last, "last_bbox": list(t.last_bbox), "a_ids": t.a_ids, "L": t.L, "n_eff": t.n_eff,
                "epoch_llr": t.epoch_llr, "last_ev_ts": t.last_ev_ts, "last_ev_ne": list(t.last_ev_ne), "vstate": t.vstate,
                "nis": [t.nis_sum, t.nis_n], "gmc_res": [t.gmc_res_sum, t.gmc_res_n], "ml_prob": t.ml_prob,
                "trunc_hits": t.trunc_hits, "severity": t.severity,
                "expired_reason": t.expired_reason, "max_obs": t.dims.maxlen, "max_frames": t.frames.maxlen}

    def _track_from_ck(self, c: Mapping[str, Any]) -> Track:
        det = Detection(*c["last_bbox"], 0.5, 0, "x")
        gd = GeoDet(det, c["kf"]["x"][0], c["kf"]["x"][1], ((0, 0),) * 4, 0, 0, c["sigma_last"], 0, 0, False)   # type: ignore[arg-type]
        t = Track(c["id"], c["first_frame"], c["first_ts"], gd, kf_q=c["kf"]["q"], kf_v0=0.5, kf_max_dt=c["kf"]["max_dt"],
                  sigma_floor=0.05, max_obs=c["max_obs"] or 12, max_frames=c["max_frames"] or 64)
        t.state, t.kf.x, t.kf.P, t.kf.t = c["state"], list(c["kf"]["x"]), [list(r) for r in c["kf"]["P"]], c["kf"]["t"]
        t.votes = {int(k): list(v) for k, v in c["votes"].items()}
        t.hits, t.misses, t.n_obs = c["hits"], c["misses"], c["n_obs"]
        t.conf_best, t.conf_sum = c["conf_best"], c["conf_sum"]
        t.conf_sq_sum = float(c.get("conf_sq_sum", (t.conf_sum * t.conf_sum / t.n_obs) if t.n_obs else 0.0))
        t.dims.extend(tuple(d) for d in c["dims"])
        t.fp_rel, t.fp_conf = tuple(tuple(p) for p in c["fp_rel"]), c["fp_conf"]
        t.last_frame, t.last_ts = c["last_frame"], c["last_ts"]
        t.frames.clear()
        t.frames.extend(c["frames"])
        t.raw_w, t.raw_n, t.raw_e = c["raw"]
        t.last_raw, t.sigma_last, t.last_bbox = tuple(c["last_raw"]), c["sigma_last"], tuple(c["last_bbox"])
        t.a_ids, t.L, t.n_eff, t.epoch_llr = dict(c["a_ids"]), c["L"], c["n_eff"], c["epoch_llr"]
        t.last_ev_ts, t.last_ev_ne, t.vstate = c["last_ev_ts"], tuple(c["last_ev_ne"]), c["vstate"]
        t.nis_sum, t.nis_n, t.trunc_hits, t.severity = c["nis"][0], c["nis"][1], c["trunc_hits"], c["severity"]
        gmc_ck = c.get("gmc_res") or [0.0, 0]
        t.gmc_res_sum, t.gmc_res_n = float(gmc_ck[0]), int(gmc_ck[1])
        t.ml_prob = c.get("ml_prob")
        t.expired_reason = c["expired_reason"]
        return t

    def save_checkpoint(self, path: Union[str, Path]) -> Path:
        """Atomic checkpoint of everything needed to resume the mission (tracks, counters, coverage)."""
        data = {"schema_version": SCHEMA_VERSION, "saved_at": time.time(), "mission": self.mission,
                "stats": self.stats, "tracker_counters": self.tracker.counters, "next_id": self.tracker.next_id,
                "tracks": [self._track_ck(t) for t in self.tracker.tracks.values()],
                "archive": [self._track_ck(t) for t in self.tracker.archive], "coverage_b64": self.coverage.to_b64(),
                "last_frame_id": self.last_frame_id, "last_ts": self.last_ts if math.isfinite(self.last_ts) else None,
                "last_pose": self.last_pose.to_dict() if self.last_pose else None, "speed_mps": self.speed_mps}
        return atomic_write_text(path, dumps_strict(data) + "\n")

    @classmethod
    def load_checkpoint(cls, path: Union[str, Path], **kw: Any) -> "ModuleBEdge":
        """Resume from a checkpoint written by save_checkpoint. Raises ValueError for a damaged / foreign file."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            eng = cls(data["mission"], **kw)
            eng.stats.update({k: v for k, v in data["stats"].items() if k in eng.stats})
            eng.tracker.counters.update(data["tracker_counters"])
            eng.tracker.next_id = data["next_id"]
            for c in data["tracks"]:
                t = eng._track_from_ck(c)
                eng.tracker.tracks[t.id] = t
            for c in data["archive"]:
                eng.tracker.archive.append(eng._track_from_ck(c))
            eng.coverage.load_b64(data["coverage_b64"])
            eng.last_frame_id = data["last_frame_id"]
            eng.last_ts = data["last_ts"] if data["last_ts"] is not None else -math.inf
            eng.last_pose = DronePose.from_dict(data["last_pose"]) if data["last_pose"] else None
            eng.speed_mps = data.get("speed_mps", 0.0)
            return eng
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load checkpoint {path}: {exc}") from exc


# =========================================================================== #
# MODULE-LEVEL PUBLIC API (thin wrappers around one default engine)
# =========================================================================== #
_ENGINE: Optional[ModuleBEdge] = None


def _default_engine() -> ModuleBEdge:
    if _ENGINE is None:
        raise RuntimeError("no mission loaded: call load_mission(path) first")
    return _ENGINE


def load_mission(path: Union[str, Path], **options: Any) -> Dict[str, Any]:
    """Load mission_target.json and (re)create the default engine. Raises ValueError for an invalid mission,
    FileNotFoundError / json.JSONDecodeError for unreadable files. Returns the normalised mission."""
    global _ENGINE
    _ENGINE = ModuleBEdge.from_file(path, **options)
    return _ENGINE.mission


def save_mission(path: Union[str, Path]) -> Path:
    return _default_engine().save_mission(path)


def export_mission_constraints(path: Union[str, Path]) -> Path:
    """Write module_b_mission_constraints.json for Module C."""
    return _default_engine().export_mission_constraints(path)


def should_capture_or_detect(pose: Union[DronePose, Mapping[str, Any]], aoi_bounds: Any = None) -> bool:
    return _default_engine().should_capture_or_detect(pose, aoi_bounds)


def ingest_packet(packet: Mapping[str, Any]) -> Dict[str, Any]:
    return _default_engine().ingest_packet(packet)


def process_frame(frame_idx: int, detections: Sequence[Any], drone_pose: Union[DronePose, Mapping[str, Any]], **kw: Any) -> Dict[str, Any]:
    return _default_engine().process_frame(frame_idx, detections, drone_pose, **kw)


def georeference_detection(detection: Any, drone_pose: Union[DronePose, Mapping[str, Any]]) -> Dict[str, Any]:
    return _default_engine().georeference_detection(detection, drone_pose)


def verify_track(track: Union[Track, int]) -> Dict[str, Any]:
    return _default_engine().verify_track(track)


def update_kalman_filter(track: Union[Track, int], measurement: Mapping[str, Any]) -> Dict[str, Any]:
    return _default_engine().update_kalman_filter(track, measurement)


def analyze_solar_grid() -> Dict[str, Any]:
    return _default_engine().analyze_solar_grid()


def detect_missing_panels() -> Dict[str, Any]:
    return _default_engine().detect_missing_panels()


def finalize_inventory() -> List[Dict[str, Any]]:
    return _default_engine().finalize_inventory()


def export_geojson(path: Union[str, Path]) -> Path:
    return _default_engine().export_geojson(path)


def export_geo_state(path: Union[str, Path]) -> Path:
    return _default_engine().export_geo_state(path)


def get_status() -> Dict[str, Any]:
    return _default_engine().get_status()


def reset_mission() -> None:
    _default_engine().reset_mission()


# =========================================================================== #
# GEOJSON VALIDATOR (RFC 7946 subset used by this module)
# =========================================================================== #
def _strict_loads(text: str) -> Any:
    def bad(c: str) -> Any:
        raise ValueError(f"non-standard JSON constant {c}")
    return json.loads(text, parse_constant=bad)


def validate_geojson(src: Union[str, Path, Mapping[str, Any]]) -> List[str]:
    """Return a list of RFC 7946 problems (empty list = valid). Accepts a path or a parsed object."""
    probs: List[str] = []
    try:
        obj = _strict_loads(Path(src).read_text(encoding="utf-8")) if isinstance(src, (str, Path)) else src
    except (ValueError, OSError) as exc:
        return [f"not strict JSON: {exc}"]
    if obj.get("type") != "FeatureCollection" or not isinstance(obj.get("features"), list):
        return ["root must be a FeatureCollection with a features list"]
    if "crs" in obj:
        probs.append("'crs' member is not allowed in RFC 7946")
    for k, f in enumerate(obj["features"]):
        tag = f"feature {k}"
        if f.get("type") != "Feature" or not isinstance(f.get("properties"), dict):
            probs.append(f"{tag}: not a Feature with properties")
            continue
        g = f.get("geometry") or {}
        if g.get("type") != "Polygon":
            probs.append(f"{tag}: geometry is not a Polygon")
            continue
        for ri, ring in enumerate(g["coordinates"]):
            if len(ring) < 4 or ring[0] != ring[-1]:
                probs.append(f"{tag}: ring {ri} is not closed / too short")
                continue
            if any(not (-180 <= p[0] <= 180 and -90 <= p[1] <= 90) for p in ring):
                probs.append(f"{tag}: coordinate out of range (order must be [lon, lat])")
            a = sum(ring[i][0] * ring[i + 1][1] - ring[i + 1][0] * ring[i][1] for i in range(len(ring) - 1))
            if (ri == 0 and a <= 0) or (ri > 0 and a >= 0):
                probs.append(f"{tag}: ring {ri} has the wrong winding (exterior must be counter-clockwise)")
    return probs


# =========================================================================== #
# SYNTHETIC GROUND TRUTH
# =========================================================================== #
class SyntheticFarm:
    """A regular solar array with exactly known positions and sizes, plus a generator of Module A packets.

    The image projection here is written independently of the module's rotation chain (plain nadir pinhole
    geometry), so the tests are not a round trip through the code under test."""

    def __init__(self, mission: Mapping[str, Any], *, nx: int = 12, ny: int = 10, seed: int = 5,
                 hidden: Sequence[Tuple[int, int]] = ((5, 4), (2, 7), (9, 1)), pixel_sigma: float = 2.0,
                 pose_sigma_m: float = 0.02, yaw_sigma_deg: float = 0.1, drop_rate: float = 0.05,
                 false_positive_rate: float = 0.02) -> None:
        m = normalize_mission(mission)
        self.mission, self.cam = m, camera_from_mission(m)
        self.aoi = AOI.from_mission(m)
        self.frame = self.aoi.frame
        arr = m["solar_array"]
        self.pw, self.pl = arr["panel_width_m"], arr["panel_length_m"]
        self.px, self.py = arr["panel_pitch_x_m"], arr["panel_pitch_y_m"]
        self.heading = self.aoi.heading_deg
        self.an, self.ae = bearing_to_unit(self.heading)
        self.cn, self.ce = bearing_to_unit(self.heading + 90.0)
        self.nx, self.ny, self.hidden = nx, ny, set(hidden)
        self.rng = random.Random(seed)
        self.pixel_sigma, self.pose_sigma, self.yaw_sigma = pixel_sigma, pose_sigma_m, yaw_sigma_deg
        self.drop_rate, self.fp_rate = drop_rate, false_positive_rate
        self.objs: List[Dict[str, Any]] = []
        special = {(3, 6): (1, "dirty"), (8, 2): (2, "damaged")}
        for j in range(ny):
            for i in range(nx):
                a = (j - (ny - 1) / 2.0) * self.py
                c = (i - (nx - 1) / 2.0) * self.px
                cid, name = special.get((i, j), (0, "solar_panel"))
                self.objs.append({"i": i, "j": j, "kind": "panel", "cls": cid, "name": name,
                                  "n": a * self.an + c * self.cn, "e": a * self.ae + c * self.ce,
                                  "ha": self.pl / 2, "hc": self.pw / 2, "visible": (i, j) not in self.hidden})
        for (i, j, cid, name, size) in ((2, 3, 3, "hotspot", 0.30), (7, 6, 4, "crack", 0.45)):
            p = next((o for o in self.objs if o["i"] == i and o["j"] == j), None)
            if p is None:
                continue
            self.objs.append({"i": i, "j": j, "kind": "defect", "cls": cid, "name": name, "n": p["n"], "e": p["e"],
                              "ha": size / 2, "hc": size / 2, "visible": True})

    def truth_ll(self, o: Mapping[str, Any]) -> LatLon:
        return self.frame.to_ll(o["n"], o["e"])

    def _project(self, o: Mapping[str, Any], dn: float, de: float, yaw_deg: float, alt: float) -> BBox:
        cam, psi = self.cam, math.radians(yaw_deg)
        us, vs = [], []
        for sa, sc in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            n = o["n"] + sa * o["ha"] * self.an + sc * o["hc"] * self.cn - dn
            e = o["e"] + sa * o["ha"] * self.ae + sc * o["hc"] * self.ce - de
            fwd = n * math.cos(psi) + e * math.sin(psi)
            right = -n * math.sin(psi) + e * math.cos(psi)
            us.append(cam.cx + cam.fx * right / alt)
            vs.append(cam.cy - cam.fy * fwd / alt)
        return min(us), min(vs), max(us), max(vs)

    def packet(self, fid: int, ts: float, pos_ne: NE, yaw_deg: float, alt: float, *, gimbal_pitch: float = -90.0,
               scene_conf: float = 0.93, exact: bool = False) -> Dict[str, Any]:
        r, cam = self.rng, self.cam
        noise = 0.0 if exact else 1.0
        dn = pos_ne[0] + r.gauss(0, self.pose_sigma) * noise
        de = pos_ne[1] + r.gauss(0, self.pose_sigma) * noise
        yaw = yaw_deg + r.gauss(0, self.yaw_sigma) * noise
        # detections are generated from the TRUE pose (what the camera really saw); the pose we report is noisy
        tn, te = pos_ne
        dets: List[List[Any]] = []
        for o in self.objs:
            if not o["visible"]:
                continue
            b = self._project(o, tn, te, yaw_deg, alt)
            ix1, iy1, ix2, iy2 = max(0.0, b[0]), max(0.0, b[1]), min(float(cam.image_w), b[2]), min(float(cam.image_h), b[3])
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            if (ix2 - ix1) * (iy2 - iy1) < 0.5 * (b[2] - b[0]) * (b[3] - b[1]):
                continue
            if not exact and r.random() < self.drop_rate:
                continue
            s = 0.0 if exact else self.pixel_sigma
            box = [ix1 + (r.gauss(0, s) if ix1 > 0 else 0), iy1 + (r.gauss(0, s) if iy1 > 0 else 0),
                   ix2 + (r.gauss(0, s) if ix2 < cam.image_w else 0), iy2 + (r.gauss(0, s) if iy2 < cam.image_h else 0)]
            conf = min(0.99, max(0.5, r.gauss(0.88, 0.06)))
            dets.append([round(box[0], 2), round(box[1], 2), round(box[2], 2), round(box[3], 2), round(conf, 3), o["cls"], o["name"]])
        if dets and not exact and r.random() < self.fp_rate * 10:         # a flickering false positive
            x = r.uniform(300, cam.image_w - 600)
            y = r.uniform(300, cam.image_h - 600)
            dets.append([x, y, x + 150, y + 220, round(r.uniform(0.3, 0.5), 3), 0, "solar_panel"])
        lat, lon = self.frame.to_ll(dn, de)
        return {"schema_version": "1.0", "mission_id": self.mission["mission_id"], "frame_id": fid, "timestamp": ts,
                "image": {"width": cam.image_w, "height": cam.image_h},
                "frame_status": {"processed": True, "panel_detected": bool(dets)},
                "classification": {"method": "yolo_cls", "scene_class": "solar_grid" if dets else "non_solar",
                                   "is_solar_pattern": bool(dets), "scene_confidence": scene_conf, "active_tiles": None},
                "drone_pose": {"latitude": lat, "longitude": lon, "altitude_m": alt + (0 if exact else r.gauss(0, 0.05)),
                               "yaw": yaw % 360.0, "pitch": 0.0, "roll": 0.0, "gimbal_yaw": 0.0,
                               "gimbal_pitch": gimbal_pitch, "gimbal_roll": 0.0, "timestamp": ts},
                "detections": dets}

    def flight(self, *, start_fid: int = 0, t0: float = 1_790_000_000.0, alt: float = 30.0, reverse: bool = False,
               across_m: float = 0.0, span_m: float = 34.0, step_m: float = 1.0, speed: float = 3.0,
               bias_ne: NE = (0.0, 0.0), exact: bool = False) -> List[Dict[str, Any]]:
        """One pass along the grid heading (reverse = flown the other way, camera yaw turned 180 deg)."""
        pkts, k = [], 0
        a = -span_m / 2.0
        while a <= span_m / 2.0 + 1e-9:
            along = -a if reverse else a
            pos = (along * self.an + across_m * self.cn + bias_ne[0], along * self.ae + across_m * self.ce + bias_ne[1])
            yaw = self.heading + (180.0 if reverse else 0.0)
            pkts.append(self.packet(start_fid + k, t0 + k * step_m / speed, pos, yaw, alt, exact=exact))
            k += 1
            a += step_m
        return pkts


# =========================================================================== #
# SELF-TESTS (all synthetic; nothing here has run on drone hardware)
# =========================================================================== #
class Tester:
    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.rows.append({"test": name, "passed": bool(ok), "detail": detail, "kind": "synthetic"})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
        return bool(ok)

    @property
    def ok(self) -> bool:
        return all(r["passed"] for r in self.rows)


EXAMPLE_MISSION: Dict[str, Any] = {
    "mission_id": "SOLAR_001",
    "aoi": {"target_lat": 2.2000, "target_lon": 102.2500, "area_width_m": 100.0, "area_length_m": 150.0,
            "grid_heading_deg": 90.0, "polygon": None},
    "survey": {"altitude_m": 30.0, "target_gsd_cm_px": None, "forward_overlap": 0.80, "side_overlap": 0.70,
               "drone_speed_mps": 3.0, "camera_fps": 10.0, "exposure_s": 0.001, "altitude_min_m": 10.0,
               "altitude_max_m": 50.0},
    "camera": {"focal_length_mm": 10.0, "sensor_width_mm": 13.2, "sensor_height_mm": 8.8, "image_w": 4000,
               "image_h": 3000, "cx": None, "cy": None},
    "solar_array": {"panel_width_m": 1.0, "panel_length_m": 1.7, "panel_pitch_x_m": 1.15, "panel_pitch_y_m": 1.85},
}

EXAMPLE_PACKET: Dict[str, Any] = {
    "schema_version": "1.0", "mission_id": "SOLAR_001", "frame_id": 125, "timestamp": 1790000000.25,
    "image": {"width": 4000, "height": 3000}, "frame_status": {"processed": True, "panel_detected": True},
    "classification": {"method": "yolo_cls", "scene_class": "solar_grid", "is_solar_pattern": True,
                       "scene_confidence": 0.94, "active_tiles": None},
    "drone_pose": {"latitude": 2.20001, "longitude": 102.25001, "altitude_m": 30.0, "yaw": 90.0, "pitch": 0.0, "roll": 0.0,
                   "gimbal_yaw": 0.0, "gimbal_pitch": -90.0, "gimbal_roll": 0.0, "timestamp": 1790000000.25},
    "detections": [[100, 200, 300, 400, 0.95, 0, "solar_panel"], [350, 220, 410, 280, 0.87, 3, "hotspot"]],
}


def _approx(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def _farm_run(*, opts: Optional[Dict[str, Any]] = None, extras: bool = True, two_passes: bool = True,
              farm_kw: Optional[Dict[str, Any]] = None) -> Tuple[ModuleBEdge, SyntheticFarm, List[Dict[str, Any]]]:
    """Two-pass synthetic mission (opposite directions, small GPS bias between passes) plus rejected frames."""
    mission = json.loads(json.dumps(EXAMPLE_MISSION))
    farm = SyntheticFarm(mission, **(farm_kw or {}))
    p1 = farm.flight(start_fid=0)
    pk = list(p1)
    if two_passes:
        p2 = farm.flight(start_fid=len(pk), t0=1_790_000_000.0 + 120.0, reverse=True, across_m=1.2, bias_ne=(0.06, -0.04))
        pk += p2
    if extras:
        t = 1_790_000_000.0 + 300.0
        fid = len(pk)
        far = farm.packet(fid, t, (900.0, 900.0), 90.0, 30.0)                       # far outside the AOI
        ref = farm.packet(fid, t, (0.0, 0.0), 90.0, 30.0)                           # (Module A would say 'solar' by mistake)
        far["detections"], far["classification"], far["frame_status"] = ref["detections"], ref["classification"], ref["frame_status"]
        hor = farm.packet(fid + 1, t + 1, (0.0, 0.0), 90.0, 30.0, gimbal_pitch=-10.0)   # camera near the horizon
        low = farm.packet(fid + 2, t + 2, (0.0, 0.0), 90.0, 30.0, scene_conf=0.2)       # scene classifier unsure
        bad = farm.packet(fid + 3, t + 3, (0.0, 0.0), 90.0, 30.0)
        bad["drone_pose"]["latitude"] = None                                              # corrupted telemetry
        non = farm.packet(fid + 4, t + 4, (0.0, 0.0), 90.0, 30.0)
        non["classification"] = {"method": "cv_grid_fft", "scene_class": "non_solar", "is_solar_pattern": False,
                                 "scene_confidence": 0.96, "active_tiles": None}
        non["detections"] = []
        empty = farm.packet(fid + 5, t + 5, (0.0, 0.0), 90.0, 30.0)                       # valid frame, no panel found
        empty["detections"], empty["frame_status"]["panel_detected"] = [], False
        pk += [far, hor, low, bad, non, empty]
    eng = ModuleBEdge(mission, **(opts or {}))
    return eng, farm, pk


def _match(eng: ModuleBEdge, farm: SyntheticFarm, items: List[Dict[str, Any]]) -> Dict[str, Any]:
    errs, werr, lerr, matched = [], [], [], 0
    truth = [o for o in farm.objs if o["visible"]]
    for o in truth:
        tl = farm.truth_ll(o)
        best = min((d for d in items if d["object_kind"] == o["kind"] and d["class_id"] == o["cls"]),
                   key=lambda d: haversine_m(tl[0], tl[1], d["latitude"], d["longitude"]), default=None)
        if best is None:
            continue
        d = haversine_m(tl[0], tl[1], best["latitude"], best["longitude"])
        if d < 0.3:
            matched += 1
            errs.append(d)
            if o["kind"] == "panel":
                werr.append(abs(best["width_m"] - 2 * o["hc"]))
                lerr.append(abs(best["length_m"] - 2 * o["ha"]))
    return {"truth": len(truth), "matched": matched, "pos_mean": sum(errs) / max(1, len(errs)), "pos_max": max(errs or [0]),
            "w_mean": sum(werr) / max(1, len(werr)), "l_mean": sum(lerr) / max(1, len(lerr)), "w_max": max(werr or [0]),
            "l_max": max(lerr or [0])}


def run_selftests(out_dir: Optional[Path] = None) -> Tester:
    T = Tester()
    ck = T.check
    cam = CameraIntrinsics(10.0, 13.2, 8.8, 4000, 3000)

    print("\n--- geometry and mission ---")
    # 1 camera intrinsics
    kk = _mat_mul(cam.K, cam.K_inv)
    ident = all(_approx(kk[i][j], 1.0 if i == j else 0.0, 1e-12) for i in range(3) for j in range(3))
    bad = False
    try:
        CameraIntrinsics(-1, 13.2, 8.8, 4000, 3000)
    except ValueError:
        bad = True
    ck("1 camera intrinsics: fx, fy, principal point, K*K^-1 = I, invalid input rejected",
       ident and _approx(cam.fx, 10 / 13.2 * 4000, 1e-9) and _approx(cam.fy, 10 / 8.8 * 3000, 1e-9) and cam.cx == 2000 and bad,
       f"fx={cam.fx:.1f} fy={cam.fy:.1f}")
    # 2 GSD
    gx, gy = cam.gsd_nadir_xy(30.0)
    ck("2 GSD at 30 m", _approx(gx, 30 * 13.2 / (10 * 4000), 1e-12) and _approx(gy, 30 * 8.8 / (10 * 3000), 1e-12),
       f"{gx * 100:.3f} x {gy * 100:.3f} cm/px; altitude_for_gsd(1 cm)={altitude_for_gsd(cam, 1.0):.2f} m")
    # 3 ground footprint
    fa, fl = ground_footprint_m(cam, 30.0)
    cam2 = CameraIntrinsics(10, 10, 7.5, 4000, 3000)
    f2 = ground_footprint_m(cam2, 50.0)
    ck("3 ground footprint (and rotated-camera option)", _approx(fa, 39.6, 1e-9) and _approx(fl, 26.4, 1e-9)
       and _approx(f2[0], 50, 1e-9) and _approx(f2[1], 37.5, 1e-9) and ground_footprint_m(cam, 30, image_x_across_track=False) == (fl, fa),
       f"{fa:.1f} x {fl:.1f} m at 30 m")
    # 4 AOI polygon
    aoi = AOI.from_mission(normalize_mission(EXAMPLE_MISSION))
    ea, ac = aoi.extents_along_across()
    ne_corner = max(aoi.poly, key=lambda p: p[1])
    bad_poly = False
    try:
        AOI.from_mission(normalize_mission({"aoi": {"polygon": [[102.2, 2.2], [102.3, 2.2], [102.3, 2.3]]}}))
    except ValueError:
        bad_poly = True
    poly_aoi = AOI.from_mission(normalize_mission({"aoi": {"polygon": [[2.0, 102.0], [2.0, 102.001], [2.001, 102.001], [2.001, 102.0]]}}))
    ck("4 AOI polygon: centre/width/length/heading, CCW, area; explicit polygon; swapped lat/lon rejected",
       _approx(aoi.area_m2, 15000, 1e-6) and polygon_area(aoi.poly) > 0 and _approx(ea, 150, 1e-6) and _approx(ac, 100, 1e-6)
       and _approx(aoi.bbox[3] - aoi.bbox[1], 150, 1e-6) and bad_poly and _approx(poly_aoi.area_m2, 110.57 * 111.32, 40)
       and aoi.contains_ll(2.2, 102.25) and not aoi.contains_ll(2.3, 102.25),
       f"area {aoi.area_m2:.0f} m2, polygon-mode area {poly_aoi.area_m2:.0f} m2")
    # 5 mission constraints
    c = generate_mission_constraints(EXAMPLE_MISSION)
    sv = c["survey"]
    bad_m = False
    try:
        generate_mission_constraints({**EXAMPLE_MISSION, "survey": {**EXAMPLE_MISSION["survey"], "side_overlap": 1.2}})
    except ValueError:
        bad_m = True
    ck("5 mission constraints: line_spacing = across*(1-side), trigger = along*(1-forward); invalid missions refused",
       _approx(sv["line_spacing_m"], 39.6 * 0.3, 1e-9) and _approx(sv["trigger_spacing_m"], 26.4 * 0.2, 1e-9)
       and sv["estimate"]["flight_lines"] == 7 and bad_m and c["validation"]["ok"],
       f"line {sv['line_spacing_m']:.2f} m, trigger {sv['trigger_spacing_m']:.2f} m, {sv['estimate']['flight_lines']} lines; "
       f"warnings: {[w['code'] for w in c['validation']['warnings']]}")

    bad_plan = check_survey_plan(cam2, altitude_m=100, line_spacing_m=95, speed_mps=15, fps=0.5, exposure_s=1 / 500)
    good_plan = check_survey_plan(cam2, altitude_m=25, line_spacing_m=17.5, speed_mps=2, fps=5, exposure_s=1 / 1000)
    raised = False
    try:
        check_survey_plan(cam2, altitude_m=-5, line_spacing_m=1, speed_mps=1, fps=1)
    except ValueError:
        raised = True
    ck("5b survey-plan validation: coarse GSD, gaps, too few frames and blur are all reported; a sound plan passes; bad input raises",
       not bad_plan["ok"] and len(bad_plan["warnings"]) == 4 and good_plan["ok"] and raised,
       f"{len(bad_plan['warnings'])} warnings for the bad plan; good plan overlap {good_plan['metrics']['side_overlap']:.2f}/"
       f"{good_plan['metrics']['forward_overlap']:.2f}")

    # frame / georeferencer used by the next tests
    frame = LocalFrame(2.2, 102.25)
    geo = DirectGeoreferencer(cam, frame=frame)
    nadir = DronePose(2.2, 102.25, 30.0, yaw=0.0, gimbal_pitch=-90.0)
    G = geo.make_frame_geom(nadir)
    # 0 ellipsoid scale (known WGS84 values at the equator: 110 574.39 m/deg lat, 111 319.49 m/deg lon)
    f0 = LocalFrame(0.0, 0.0)
    ck("ellipsoid local frame matches known WGS84 metres-per-degree",
       _approx(f0.kn, 110574.39, 0.5) and _approx(f0.ke, 111319.49, 0.5) and LocalFrame(2.2, 102.25).kn < 6371000 * math.pi / 180,
       f"equator {f0.kn:.2f} / {f0.ke:.2f}; at 2.2 deg lat {frame.kn:.1f} m/deg lat (sphere would give 111194.9)")
    # 6 pixel -> GPS
    p = geo.ground_point(G, 3000, 2000)
    fx, fy = cam.fx, cam.fy
    exp_e, exp_n = (3000 - 2000) / fx * 30.0, -(2000 - 1500) / fy * 30.0
    ll = geo.pixel_to_gps(3000, 2000, nadir)
    ne_back = frame.to_ne(*ll)
    ck("6 pixel -> ground -> WGS84 (nadir, off-centre pixel) against closed form",
       p is not None and _approx(p[0], exp_n, 1e-9) and _approx(p[1], exp_e, 1e-9) and _approx(ne_back[0], exp_n, 1e-6)
       and _approx(ne_back[1], exp_e, 1e-6), f"east {p[1]:.3f} m (expected {exp_e:.3f}), north {p[0]:.3f} m (expected {exp_n:.3f})")
    # 7 four-corner georeferencing
    gd, why = georeference_bbox(geo, G, Detection(1900.0, 1400.0, 2100.0, 1600.0, 0.9, 0, "solar_panel"), 4000, 3000)
    ck("7 four-corner georeferencing: 200 x 200 px at 30 m -> 1.98 x 1.76 m, rectangle corners",
       gd is not None and _approx(gd.width_m, 200 * gx, 1e-6) and _approx(gd.length_m, 200 * gy, 1e-6)
       and _approx(gd.corners[0][0], gd.corners[1][0], 1e-6) and gd.corners[0][1] < gd.corners[1][1],
       f"{gd.width_m:.3f} x {gd.length_m:.3f} m" if gd else str(why))
    # 8 camera and gimbal transformations
    cases = []
    for label, pose, exp in (("gimbal -45 looks 30 m ahead", DronePose(2.2, 102.25, 30.0, gimbal_pitch=-45), (30.0, 0.0)),
                             ("yaw 90 turns ahead to east", DronePose(2.2, 102.25, 30.0, yaw=90, gimbal_pitch=-45), (0.0, 30.0)),
                             ("yaw 180 turns ahead to south", DronePose(2.2, 102.25, 30.0, yaw=180, gimbal_pitch=-45), (-30.0, 0.0))):
        gg = geo.make_frame_geom(pose)
        r = geo.ground_point(gg, 2000, 1500)
        cases.append(r is not None and _approx(r[0], exp[0], 1e-6) and _approx(r[1], exp[1], 1e-6))
    # roll + = right wing down: the downward axis swings to the LEFT (seen from behind it rotates clockwise)
    rr = geo.ground_point(geo.make_frame_geom(DronePose(2.2, 102.25, 30.0, roll=10.0, gimbal_pitch=-90)), 2000, 1500)
    cases.append(rr is not None and _approx(rr[1], -30 * math.tan(math.radians(10)), 1e-6))
    # pitch + = nose up: the downward axis swings forward (north when heading north)
    pp = geo.ground_point(geo.make_frame_geom(DronePose(2.2, 102.25, 30.0, pitch=10.0, gimbal_pitch=-90)), 2000, 1500)
    cases.append(pp is not None and _approx(pp[0], 30 * math.tan(math.radians(10)), 1e-6))
    rt = geo.gps_to_pixel(*geo.pixel_to_gps(2600, 900, DronePose(2.2, 102.25, 30.0, yaw=37, pitch=3, roll=-4, gimbal_pitch=-70)),
                          DronePose(2.2, 102.25, 30.0, yaw=37, pitch=3, roll=-4, gimbal_pitch=-70))
    cases.append(rt is not None and _approx(rt[0], 2600, 1e-3) and _approx(rt[1], 900, 1e-3))
    ck("8 camera / body / NED transformations: pitch, yaw, roll signs and pixel <-> GPS round trip", all(cases), f"{sum(cases)}/{len(cases)} sub-checks")
    # 9 relative vs absolute gimbal yaw
    p_rel = DronePose(2.2, 102.25, 30.0, yaw=90, gimbal_yaw=0, gimbal_pitch=-45)
    p_abs = DronePose(2.2, 102.25, 30.0, yaw=90, gimbal_yaw=90, gimbal_pitch=-45)
    g_abs = DirectGeoreferencer(cam, frame=frame, gimbal_yaw_is_absolute=True)
    a = geo.ground_point(geo.make_frame_geom(p_rel), 2000, 1500)
    b = g_abs.ground_point(g_abs.make_frame_geom(p_abs), 2000, 1500)
    c2 = geo.ground_point(geo.make_frame_geom(DronePose(2.2, 102.25, 30.0, yaw=90, gimbal_yaw=90, gimbal_pitch=-45)), 2000, 1500)
    ck("9 relative vs absolute gimbal yaw", _approx(a[0], b[0], 1e-6) and _approx(a[1], b[1], 1e-6) and _approx(c2[0], -30.0, 1e-6) and _approx(c2[1], 0.0, 1e-6),
       f"relative(90+0) = absolute(90) -> east {a[1]:.1f} m; relative gimbal yaw 90 on drone yaw 90 -> heading 180 = south ({c2[0]:.1f} m north)")

    print("\n--- gates and packet handling ---")
    eng = ModuleBEdge(EXAMPLE_MISSION)
    # 10 AOI geofence
    inside = DronePose(2.2, 102.25, 30.0, gimbal_pitch=-90)
    off_but_seeing = DronePose(2.2, 102.25 + 90.0 / eng.frame.ke, 30.0, gimbal_pitch=-90)    # 90 m east: 15 m beyond the AOI edge
    off_too_far = DronePose(2.2, 102.25 + 105.0 / eng.frame.ke, 30.0, gimbal_pitch=-90)      # 105 m east: footprint stops short
    far = DronePose(2.25, 102.25, 30.0, gimbal_pitch=-90)
    e_edge_m = eng.frame.ke * (off_but_seeing.longitude - 102.25)
    ck("10 AOI geofence: inside accepted; outside the border but footprint overlaps accepted; far away rejected",
       eng.should_capture_or_detect(inside) and eng.should_capture_or_detect(off_but_seeing)
       and not eng.should_capture_or_detect(off_too_far) and not eng.should_capture_or_detect(far)
       and eng.should_capture_or_detect(DronePose(2.2, 102.25, 30.0, gimbal_pitch=-90), (2.19, 102.249, 2.21, 102.251))
       and not eng.should_capture_or_detect(far, (2.19, 102.249, 2.21, 102.251)),
       f"drone {e_edge_m:.0f} m east of centre (AOI edge at 75 m) accepted; at 105 m rejected")
    # 11 horizon gate
    ck("11 horizon gate: gimbal pitch above -25 deg rejected, -25 accepted",
       not eng.should_capture_or_detect(DronePose(2.2, 102.25, 30.0, gimbal_pitch=-24.9))
       and eng.should_capture_or_detect(DronePose(2.2, 102.25, 30.0, gimbal_pitch=-25.0))
       and not eng.should_capture_or_detect(DronePose(2.2, 102.25, 30.0, gimbal_pitch=0.0))
       and not eng.should_capture_or_detect(DronePose(math.nan, 102.25, 30.0)), "")
    # 12/13 classification gate + non-solar fast path
    e2 = ModuleBEdge(EXAMPLE_MISSION)
    base = json.loads(json.dumps(EXAMPLE_PACKET))
    outs = {}
    for k, cl in enumerate(({"method": "yolo_cls", "scene_class": "non_solar", "is_solar_pattern": False, "scene_confidence": 0.9},
                            {"method": "mobilenetv3_int8", "scene_class": "solar_grid", "is_solar_pattern": True, "scene_confidence": 0.2},
                            {"method": "tile_grid", "scene_class": "solar_grid", "is_solar_pattern": False, "scene_confidence": 0.9})):
        pk = json.loads(json.dumps(base))
        pk["frame_id"], pk["timestamp"], pk["classification"] = 1000 + k, base["timestamp"] + k, cl
        pk["drone_pose"]["timestamp"] = pk["timestamp"]
        outs[k] = e2.ingest_packet(pk)
    rot0, assoc0 = e2.georef.counters["rotation_builds"], e2.tracker.counters["assoc_calls"]
    ck("12 classification rejection: non_solar, low scene confidence, not-a-solar-pattern",
       [o["reason"] for o in outs.values()] == ["non_solar", "low_scene_confidence", "non_solar"]
       and e2.stats["skipped_non_solar"] == 2 and e2.stats["skipped_low_scene_confidence"] == 1 and e2.stats["frames_processed"] == 0, str(e2.stats["skipped_non_solar"]))
    ck("13 non-solar fast path: no rotation matrix, no georeferencing ray, no association, tracks untouched",
       rot0 == 0 and assoc0 == 0 and e2.georef.counters["ground_rays"] == 0 and len(e2.tracker.tracks) == 0
       and e2.last_pose is not None and e2.last_frame_id == 1002, f"rotation_builds={rot0} assoc_calls={assoc0}")

    # shared mini-scene for tracking tests: exact detections, array fully visible from 30 m
    farm0 = SyntheticFarm(EXAMPLE_MISSION, nx=4, ny=3, hidden=(), pixel_sigma=0, pose_sigma_m=0, yaw_sigma_deg=0, drop_rate=0, false_positive_rate=0)
    # 14 no-detection frames
    e3 = ModuleBEdge(EXAMPLE_MISSION)
    t0 = 1_790_000_000.0
    for k in range(4):
        e3.ingest_packet(farm0.packet(k, t0 + k, (0.0, 0.0), 90.0, 30.0, exact=True))
    ids_before = sorted(e3.tracker.tracks)
    empty = farm0.packet(4, t0 + 4, (0.0, 0.0), 90.0, 30.0, exact=True)
    empty["detections"], empty["frame_status"]["panel_detected"] = [], False
    r_empty = e3.ingest_packet(empty)
    unproc = farm0.packet(5, t0 + 5, (0.0, 0.0), 90.0, 30.0, exact=True)
    unproc["frame_status"]["processed"] = False
    misses_before = sorted(t.misses for t in e3.tracker.tracks.values())
    e3.ingest_packet(unproc)
    ck("14 valid frame with no detections is processed (observable tracks missed); unprocessed frame is not",
       r_empty["status"] == "processed" and e3.stats["frames_without_detections"] == 1 and r_empty["missed_tracks"] == len(ids_before)
       and sorted(t.misses for t in e3.tracker.tracks.values()) == misses_before and e3.stats["skipped_not_processed"] == 1,
       f"{r_empty['missed_tracks']} tracks missed on the empty frame, 0 on the unprocessed one")
    # 15 track id consistency
    e4 = ModuleBEdge(EXAMPLE_MISSION)
    seen: Dict[int, set] = {}
    for k in range(12):
        r = e4.ingest_packet(farm0.packet(k, t0 + k, (0.5 * k, 0.0), 90.0, 30.0, exact=True))
        for t in r["tracks"]:
            seen.setdefault(t["track_id"], set()).add((round(t["latitude"], 6), round(t["longitude"], 6)))
    ck("15 track IDs stay stable while the drone moves: one ID per physical panel, no duplicates",
       len(e4.tracker.tracks) == 12 and all(len(v) == 1 for v in seen.values()) and len({t.id for t in e4.tracker.tracks.values()}) == 12,
       f"{len(e4.tracker.tracks)} tracks for 12 panels over 12 frames")
    # 16 missed-track handling
    e5 = ModuleBEdge(EXAMPLE_MISSION)
    for k in range(3):
        e5.ingest_packet(farm0.packet(k, t0 + k, (0.0, 0.0), 90.0, 30.0, exact=True))
    n_tracks = len(e5.tracker.tracks)
    e5.ingest_packet(farm0.packet(3, t0 + 3, (0.0, 0.0), 90.0, 30.0, exact=True, scene_conf=0.1))             # rejected frame
    miss_after_reject = max(t.misses for t in e5.tracker.tracks.values())
    far_frames = [farm0.packet(4 + k, t0 + 4 + k, (45.0, 0.0), 90.0, 30.0, exact=True) for k in range(6)]      # looking elsewhere
    for pk in far_frames:
        pk["detections"], pk["frame_status"]["panel_detected"] = [], False
        e5.ingest_packet(pk)
    miss_unseen = max(t.misses for t in e5.tracker.tracks.values())
    for k in range(5):
        pk = farm0.packet(10 + k, t0 + 10 + k, (0.0, 0.0), 90.0, 30.0, exact=True)
        pk["detections"], pk["frame_status"]["panel_detected"] = [], False
        e5.ingest_packet(pk)
    ck("16 missed-track handling: no misses from rejected frames or when out of view; expiry after max_misses observable misses",
       miss_after_reject == 0 and miss_unseen == 0 and len(e5.tracker.tracks) == 0 and len(e5.tracker.archive) == n_tracks,
       f"{n_tracks} tracks archived after {e5.tcfg.max_misses + 1} observable misses")

    print("\n--- Edge-AI: verification, Kalman, deduplication ---")
    # 17 temporal verification
    vc = VerifyConfig()
    e6 = ModuleBEdge(EXAMPLE_MISSION)
    for k in range(6):                                           # 6 frames 0.1 s and 0.05 m apart: ONE correlated view
        e6.ingest_packet(farm0.packet(k, t0 + 0.1 * k, (0.005 * k, 0.0), 90.0, 30.0, exact=True))
    corr_views = max(t.n_eff for t in e6.tracker.tracks.values())
    corr_state = {t.vstate for t in e6.tracker.tracks.values()}
    for k in range(6, 12):                                       # then independent views: 1 s and 2 m apart
        e6.ingest_packet(farm0.packet(k, t0 + 2.0 * (k - 5), (2.0 * (k - 5), 0.0), 90.0, 30.0, exact=True))
    states = {t.vstate for t in e6.tracker.tracks.values()}
    flick = ModuleBEdge(EXAMPLE_MISSION)
    pk = farm0.packet(0, t0, (0.0, 0.0), 90.0, 30.0, exact=True)
    pk["detections"] = pk["detections"][:1]
    pk["detections"][0][4] = 0.3
    flick.ingest_packet(pk)
    trk = next(iter(flick.tracker.tracks.values()))
    for k in range(1, 6):                                         # seen once, then missed repeatedly while observable
        q = farm0.packet(k, t0 + 2.0 * k, (2.0 * k, 0.0), 90.0, 30.0, exact=True)
        q["detections"], q["frame_status"]["panel_detected"] = [], False
        flick.ingest_packet(q)
    mixed = ModuleBEdge(EXAMPLE_MISSION)
    for k in range(5):
        q = farm0.packet(k, t0 + 2.0 * k, (2.0 * k, 0.0), 90.0, 30.0, exact=True)
        if q["detections"]:
            q["detections"][0][5], q["detections"][0][6] = (k % 3), ("solar_panel", "hotspot", "crack")[k % 3]
        mixed.ingest_packet(q)
    ck("17 temporal verification: correlated frames count once; independent views upgrade the state; flicker and class conflicts do not",
       corr_views == 1 and corr_state == {"tentative"} and "verified" in states and verify_track_dict(e6)["state"] in ("verified", "provisional")
       and trk.vstate in ("rejected", "tentative") and trk.L < 0.5, f"6 close frames -> {corr_views} view; later states {sorted(states)}; flicker track L={trk.L:.2f} ({trk.vstate})")
    # 18 Kalman
    rng = random.Random(3)
    kf = KalmanCV(0.0, 0.0, 1.0, 0.0, q_accel=0.05, sigma_vel0=1.0)
    errs = []
    for k in range(1, 200):
        t_ = k * (0.1 if k % 7 else 0.35)                                    # variable time steps
        t_ = k * 0.2
        kf.predict(t_)
        kf.update(2.0 * t_ + rng.gauss(0, 0.5), -1.0 * t_ + rng.gauss(0, 0.5), 0.5)
        errs.append(math.hypot(kf.x[0] - 2.0 * t_, kf.x[1] + 1.0 * t_))
    nan_res = kf.update(math.nan, 0.0, 0.5)
    bad_sig = kf.update(0.0, 0.0, -1.0)
    kf2 = KalmanCV(5.0, 5.0, 2.0, 0.0)
    s0 = kf2.pos_sigma[0]
    for k in range(1, 30):
        kf2.predict(k * 1.0)
        kf2.update(5.0 + random.Random(k).gauss(0, 1.0), 5.0 + random.Random(k + 99).gauss(0, 1.0), 1.0)
    ck("18 Kalman filter: tracks a moving target (velocity recovered), covariance shrinks for a static one, invalid input ignored",
       sum(errs[-50:]) / 50 < 0.5 and _approx(kf.x[2], 2.0, 0.25) and _approx(kf.x[3], -1.0, 0.25) and nan_res is None and bad_sig is None
       and kf2.pos_sigma[0] < 0.4 * s0, f"late error {sum(errs[-50:]) / 50:.2f} m, v=({kf.x[2]:.2f}, {kf.x[3]:.2f}) m/s, sigma {s0:.2f}->{kf2.pos_sigma[0]:.2f} m")
    # 19 spatial deduplication across passes
    eng_f, farm, pkts = _farm_run(extras=False)
    for pk in pkts:
        eng_f.ingest_packet(pk)
    kept_tracks = len(eng_f.tracker.all_tracks())
    inv = eng_f.finalize_inventory()
    truth_n = sum(1 for o in farm.objs if o["visible"])
    # same mission, but tracks expire between the passes (as after a memory eviction or a long pause), so pass 2
    # starts new tracks that only the spatial deduplicator can join to the old ones
    eng_d, farm_d, pkts_d = _farm_run(extras=False, opts={"tracker_config": TrackerConfig(geo_gate_m=0.4, track_timeout_s=60.0)})
    for pk in pkts_d:
        eng_d.ingest_packet(pk)
    raw_d = len(eng_d.tracker.all_tracks())
    inv_d = eng_d.finalize_inventory()
    panels_d = [d for d in inv_d if d["object_kind"] == "panel"]
    merged = sum(1 for d in panels_d if len(d["merged_track_ids"]) > 1)
    all_ids = [tid for d in inv_d for tid in d["merged_track_ids"]]
    ck("19 cross-pass handling: tracks re-associate across passes; when they expire, spatial deduplication still yields one entry per object "
       "with original track IDs kept and neighbouring panels not merged",
       len(inv) == truth_n and kept_tracks < 1.4 * truth_n and len(inv_d) == truth_n and merged > 0.9 * len(panels_d)
       and len(all_ids) == len(set(all_ids)) and raw_d > 1.7 * truth_n,
       f"tracker alone: {kept_tracks} tracks -> {len(inv)} objects; with expiry between passes: {raw_d} tracks -> {len(inv_d)} objects "
       f"(truth {truth_n}), {merged}/{len(panels_d)} panels merged from both passes")

    print("\n--- Edge-AI: spatial intelligence ---")
    gr = eng_f.grid_result or eng_f.analyze_solar_grid()
    g_ = gr["grid"] or {}
    ori_err = abs(((g_.get("along_axis_bearing_deg", 0) - 90.0 + 90) % 180) - 90)
    ck("20 RANSAC grid estimation: orientation and row/column pitch recovered",
       gr["status"] == "ok" and ori_err < 1.0 and _approx(g_["pitch_along_m"], 1.85, 0.04) and _approx(g_["pitch_across_m"], 1.15, 0.03)
       and g_["lattice_inlier_fraction"] > 0.95,
       f"along bearing {g_['along_axis_bearing_deg']:.2f} deg (true 90), pitch {g_['pitch_along_m']:.3f}/{g_['pitch_across_m']:.3f} m "
       f"(true 1.85/1.15), inliers {g_['lattice_inlier_fraction']:.0%}")
    pts = [(rng.gauss(0, 0.8), rng.gauss(0, 0.8)) for _ in range(30)] + [(20 + rng.gauss(0, 0.8), rng.gauss(0, 0.8)) for _ in range(25)] + [(50.0, 50.0)]
    lab = dbscan(pts, 2.0, 4)
    ck("21 DBSCAN-style clustering: two clusters and one isolated point",
       len(set(l for l in lab if l >= 0)) == 2 and lab[-1] == -1 and sum(1 for l in lab if l == -1) <= 3, f"labels {sorted(set(lab))}")
    cand = gr["missing_panel_candidates"]
    hid = [o for o in farm.objs if not o["visible"]]
    herr = [min(haversine_m(*farm.truth_ll(o), c["latitude"], c["longitude"]) for c in cand) for o in hid] if cand else [99]
    cov = eng_f.coverage
    cov_backup = bytearray(cov.data)
    for i in range(len(cov.data)):
        cov.data[i] = 0
    gr2 = eng_f.analyze_solar_grid()
    for i, v_ in enumerate(cov_backup):
        cov.data[i] = v_
    eng_f.grid_result = None                     # the zero-coverage analysis must not stay cached
    rnd = [(rng.uniform(0, 30), rng.uniform(0, 30)) for _ in range(60)]
    unrel = analyze_grid(rnd, [], eng_f.gcfg, prior_pitch_along=1.85, prior_pitch_across=1.15, heading_deg=90.0, panel_size=(0.5, 0.5),
                         coverage=None, aoi=eng_f.aoi, frame=eng_f.frame)
    ck("22 missing-panel candidates: hidden panels found, none where coverage is insufficient, unreliable grid -> insufficient evidence",
       len(cand) == len(hid) and max(herr) < 0.15 and len(gr2["missing_panel_candidates"]) == 0 and gr2["uncovered_expected_cells"] >= len(hid)
       and unrel["status"] == "insufficient_evidence" and not unrel["missing_panel_candidates"],
       f"{len(cand)} candidates for {len(hid)} hidden panels (position error {max(herr) * 100:.0f} cm); with zero coverage: "
       f"{len(gr2['missing_panel_candidates'])} candidates, {gr2['uncovered_expected_cells']} cells skipped")

    print("\n--- outputs, recovery, limits ---")
    out_dir = Path(out_dir or ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    eng_e, farm_e, pkts_e = _farm_run(extras=True)               # two passes + rejected frames; exported below and checked in E1-E3
    for pk in pkts_e:
        eng_e.ingest_packet(pk)
    inv_e = eng_e.finalize_inventory()
    gj_path = eng_e.export_geojson(out_dir / "module_b_inventory.geojson")
    st_path = eng_e.export_geo_state(out_dir / "module_b_geo_state.json")
    gprobs = validate_geojson(gj_path)
    spath = out_dir / "module_b_geo_state.json"
    state = _strict_loads(spath.read_text(encoding="utf-8"))
    nasty = dumps_strict({"a": math.nan, "b": math.inf, "c": [1.5, -math.inf], "d": {"e": float("nan")}})
    ck("23a state file carries what Module D needs: missing-panel candidates, gate counters, coverage, anomalies",
       len(state["missing_panel_candidates"]) == 3 and state["gate_counters"]["skipped_horizon_gate"] == 1
       and state["coverage"]["covered_fraction"] > 0 and state["inventory_summary"]["panels"] == 117
       and "isolated_detections" in state["spatial_anomalies"],
       f"{len(state['missing_panel_candidates'])} missing-panel candidates, {state['inventory_summary']['objects']} objects")
    ck("23 strict JSON: NaN / Infinity become null; every output file parses with a strict parser",
       _strict_loads(nasty) == {"a": None, "b": None, "c": [1.5, None], "d": {"e": None}} and state["module"] == "B"
       and "NaN" not in spath.read_text() and "Infinity" not in spath.read_text(), "outputs re-parsed with parse_constant=raise")
    gj = _strict_loads(gj_path.read_text(encoding="utf-8"))
    broken = json.loads(json.dumps(gj))
    broken["features"][0]["geometry"]["coordinates"][0] = broken["features"][0]["geometry"]["coordinates"][0][::-1]
    ck("24 GeoJSON validity (RFC 7946): closed CCW rings, [lon, lat], and the validator rejects a clockwise ring",
       gprobs == [] and len(gj["features"]) == len(inv_e) and validate_geojson(broken) != [], f"{len(gj['features'])} features, {len(gprobs)} problems")
    # 25 checkpoint recovery
    ckpt = out_dir / "checkpoint_test.json"
    ea, farm_a, pkts_a = _farm_run(extras=True)
    eb = ModuleBEdge(json.loads(json.dumps(EXAMPLE_MISSION)))
    half = len(pkts_a) // 2
    for pk in pkts_a[:half]:
        ea.ingest_packet(pk)
        eb.ingest_packet(pk)
    eb.save_checkpoint(ckpt)
    ec = ModuleBEdge.load_checkpoint(ckpt)
    for pk in pkts_a[half:]:
        ea.ingest_packet(pk)
        ec.ingest_packet(pk)
    ia, ic = ea.finalize_inventory(), ec.finalize_inventory()
    same = len(ia) == len(ic) and all(_approx(x["latitude"], y["latitude"], 1e-9) and _approx(x["longitude"], y["longitude"], 1e-9)
                                       and x["verification_state"] == y["verification_state"] for x, y in zip(ia, ic))
    torn = out_dir / "checkpoint_torn.json"
    torn.write_text(ckpt.read_text()[:500])
    bad_ck = False
    try:
        ModuleBEdge.load_checkpoint(torn)
    except ValueError:
        bad_ck = True
    ck("25 checkpoint recovery: resumed run gives the same inventory as the uninterrupted run; damaged checkpoint refused",
       same and bad_ck and ea.stats["frames_processed"] == ec.stats["frames_processed"] and not ckpt.with_name(ckpt.name + ".tmp").exists(),
       f"{len(ia)} objects identical after restart at frame {half}")
    ckpt.unlink(missing_ok=True)
    torn.unlink(missing_ok=True)
    # 26 bounded memory
    import tracemalloc
    mission_long = json.loads(json.dumps(EXAMPLE_MISSION))
    mission_long["aoi"].update({"area_width_m": 60.0, "area_length_m": 6000.0, "grid_heading_deg": 0.0})
    mission_long["processing"] = {"max_active_tracks": 150, "max_detections_per_frame": 40, "max_obs_per_track": 6}
    tc = TrackerConfig(max_active_tracks=150, max_archive=400, max_obs_per_track=6, max_frames_per_track=16, geo_gate_m=0.4)
    eng_l = ModuleBEdge(mission_long, tracker_config=tc)
    farm_l = SyntheticFarm(mission_long, nx=3, ny=1, hidden=(), pixel_sigma=0, pose_sigma_m=0, yaw_sigma_deg=0, drop_rate=0, false_positive_rate=0)
    base_obj = farm_l.objs[0]
    tracemalloc.start()
    mem_mid = 0
    for k in range(700):
        pos_n = -2500.0 + 3.0 * k
        farm_l.objs = [dict(base_obj, i=i, n=pos_n + 1.85 * j, e=(i - 1) * 1.15, name="solar_panel", cls=0, visible=True)
                       for j in range(-6, 7) for i in range(3)]
        eng_l.ingest_packet(farm_l.packet(k, t0 + k, (pos_n, 0.0), 0.0, 12.0 if False else 30.0, exact=True))
        if k == 349:
            mem_mid = tracemalloc.get_traced_memory()[0]
    mem_end = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    longest = max((len(t.frames) for t in eng_l.tracker.all_tracks()), default=0)
    ck("26 bounded memory: active tracks, archive, per-track history and RAM stay capped over a long mission",
       len(eng_l.tracker.tracks) <= 150 and len(eng_l.tracker.archive) <= 400 and longest <= 16 and mem_end < 1.35 * mem_mid
       and eng_l.tracker.counters["tracks_created"] > 600 and len(eng_l.recent_events) <= 500,
       f"{eng_l.tracker.counters['tracks_created']} tracks created; active {len(eng_l.tracker.tracks)}/150, archive {len(eng_l.tracker.archive)}/400, "
       f"RAM {mem_mid / 1e6:.2f} -> {mem_end / 1e6:.2f} MB between frame 350 and 700")

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # 27 bounded event log + reset
        logp = tdp / "events.jsonl"
        e9 = ModuleBEdge(EXAMPLE_MISSION, event_log_path=logp, max_event_log_bytes=3000)
        for k in range(40):
            e9.ingest_packet(farm0.packet(k, t0 + k, (0.5 * k, 0.0), 90.0, 30.0, exact=True))
        e9._close_event_log()
        rot = logp.with_name(logp.name + ".1")
        lines = [ln for p_ in (logp, rot) if p_.exists() for ln in p_.read_text(encoding="utf-8").splitlines()]
        parsed = [_strict_loads(ln) for ln in lines]
        sizes = (logp.stat().st_size, rot.stat().st_size if rot.exists() else 0)
        e9.reset_mission()
        e9._close_event_log()
        ck("27 event log stays bounded (rotates), every line is strict JSON; reset_mission clears state",
           rot.exists() and sizes[0] < 3500 and sizes[1] < 3500 and len(parsed) > 20 and all("event" in p_ for p_ in parsed)
           and e9.stats["frames_processed"] == 0 and not e9.tracker.tracks and e9.get_status()["frames_processed"] == 0,
           f"{len(parsed)} events kept in {sizes[0]} + {sizes[1]} bytes")
        # 28 module-level API driven from files (what another module would do)
        mp = tdp / "mission_target.json"
        mp.write_text(json.dumps(EXAMPLE_MISSION), encoding="utf-8")
        mission_back = load_mission(mp)
        cpath = export_mission_constraints(tdp / "constraints.json")
        r1 = ingest_packet(EXAMPLE_PACKET)
        pose2 = dict(EXAMPLE_PACKET["drone_pose"], timestamp=EXAMPLE_PACKET["timestamp"] + 1.0)
        r2 = process_frame(126, [[100, 200, 300, 400, 0.9, 0, "solar_panel"]], pose2, timestamp=EXAMPLE_PACKET["timestamp"] + 1.0)
        gr_ = georeference_detection([100, 200, 300, 400, 0.95, 0, "solar_panel"], EXAMPLE_PACKET["drone_pose"])
        vt = verify_track(1)
        ku = update_kalman_filter(1, {"latitude": 2.20017, "longitude": 102.25010, "sigma_m": 0.5, "timestamp": EXAMPLE_PACKET["timestamp"] + 2})
        ku_bad = update_kalman_filter(1, {"north_m": "x"})
        inv_ = finalize_inventory()
        gpath, spath2 = export_geojson(tdp / "i.geojson"), export_geo_state(tdp / "s.json")
        st_ = get_status()
        save_mission(tdp / "saved.json")
        saved_ok = json.loads((tdp / "saved.json").read_text())["mission_id"] == "SOLAR_001"
        unknown = False
        try:
            verify_track(99999)
        except KeyError:
            unknown = True
        reset_mission()
        ck("28 module-level API from files: load_mission, constraints, ingest_packet, process_frame, georeference, verify, Kalman, inventory, exports, status, reset",
           mission_back["mission_id"] == "SOLAR_001" and json.loads(cpath.read_text())["validation"]["ok"] and r1["status"] == "processed"
           and r2["status"] == "processed" and gr_["valid"] and vt["state"] in ("tentative", "provisional", "verified") and ku["accepted"]
           and not ku_bad["accepted"] and len(inv_) == 1 and validate_geojson(gpath) == [] and _strict_loads(spath2.read_text())["module"] == "B"
           and st_["frames_processed"] == 2 and saved_ok and unknown and get_status()["frames_processed"] == 0,
           f"{len(inv_)} object in the inventory (the hotspot, seen in one frame only, is treated as noise); status {st_['frames_processed']} frames")
        # 29 command line: JSONL packets -> all outputs
        pj = tdp / "packets.jsonl"
        flight = SyntheticFarm(EXAMPLE_MISSION, nx=4, ny=3, hidden=(), pixel_sigma=0, pose_sigma_m=0, yaw_sigma_deg=0, drop_rate=0,
                               false_positive_rate=0).flight(span_m=10.0, exact=True)
        pj.write_text("\n".join(json.dumps(p_) for p_ in flight) + "\nnot json\n", encoding="utf-8")
        outp = tdp / "cli_out"
        rc = run_packet_file(str(mp), str(pj), str(outp), None, 0)
        files_ok = all((outp / n_).exists() for n_ in ("module_b_inventory.geojson", "module_b_geo_state.json",
                                                         "module_b_mission_constraints.json", "module_b_events.jsonl"))
        ck("29 command-line run: a JSONL packet file produces the constraints, GeoJSON, state and event files (unreadable line skipped)",
           rc == 0 and files_ok and validate_geojson(outp / "module_b_inventory.geojson") == [], f"{len(flight)} packets")

    print("\n--- end-to-end on the two-pass synthetic mission ---")
    m_ = _match(eng_e, farm_e, inv_e)
    stt = eng_e.stats
    ck("E1 georeferencing and size error against ground truth (synthetic)",
       m_["matched"] == m_["truth"] and m_["pos_mean"] < 0.06 and m_["pos_max"] < 0.15 and m_["w_mean"] < 0.03 and m_["l_mean"] < 0.03,
       f"{m_['matched']}/{m_['truth']} objects; position error mean {m_['pos_mean'] * 100:.1f} cm, max {m_['pos_max'] * 100:.1f} cm; "
       f"width error mean {m_['w_mean'] * 100:.1f} cm, length error mean {m_['l_mean'] * 100:.1f} cm")
    ck("E2 every gate counted exactly: outside AOI, horizon, low scene confidence, bad telemetry, non-solar, empty frame",
       stt["skipped_outside_aoi"] == 1 and stt["skipped_horizon_gate"] == 1 and stt["skipped_low_scene_confidence"] == 1
       and stt["skipped_invalid_telemetry"] == 1 and stt["skipped_non_solar"] >= 1 and stt["frames_without_detections"] >= 1,
       f"outside_aoi={stt['skipped_outside_aoi']} horizon={stt['skipped_horizon_gate']} low_conf={stt['skipped_low_scene_confidence']} "
       f"bad_telemetry={stt['skipped_invalid_telemetry']} non_solar={stt['skipped_non_solar']} empty={stt['frames_without_detections']}")
    rej = sum(1 for it in inv_e if it["verification_state"] == "rejected")
    states_e: Dict[str, int] = {}
    for it in inv_e:
        states_e[it["verification_state"]] = states_e.get(it["verification_state"], 0) + 1
    ck("E3 flickering false positives never reach the inventory; most real objects reach 'verified'",
       rej == 0 and len(inv_e) == m_["truth"] and states_e.get("verified", 0) >= 0.9 * len(inv_e), f"states {states_e}")
    # robustness: malformed packets never raise
    junk = [None, 5, {}, {"schema_version": "2.0"}, {**EXAMPLE_PACKET, "frame_id": -1}, {**EXAMPLE_PACKET, "timestamp": "x"},
            {**EXAMPLE_PACKET, "image": {"width": 100, "height": 100}}, {**EXAMPLE_PACKET, "detections": "nope"},
            {**EXAMPLE_PACKET, "classification": {"scene_class": "forest"}}, {**EXAMPLE_PACKET, "mission_id": "OTHER"}]
    e7 = ModuleBEdge(EXAMPLE_MISSION)
    jr = [e7.ingest_packet(j)["status"] for j in junk]
    pk = json.loads(json.dumps(EXAMPLE_PACKET))
    pk["detections"] = [[1, 2], [math.nan, 0, 5, 5, 0.9, 0, "x"], [10, 10, 10, 10, 0.9, 0, "x"], [0, 0, 50, 50, 1.7, 0, "x"], [20, 20, 22, 22, 0.9, 0, "x"],
                        [100, 200, 300, 400, 0.95, 0, "solar_panel"]]
    rj = e7.ingest_packet(pk)
    ck("E4 malformed packets and detections are rejected and counted, never raised; the good detection still works",
       all(s in ("rejected", "skipped") for s in jr) and rj["status"] == "processed" and rj["detections_used"] == 1
       and e7.stats["detections_rejected_malformed"] >= 5, f"{jr.count('rejected')} packets rejected, {jr.count('skipped')} skipped; "
       f"malformed detections {e7.stats['detections_rejected_malformed']}")
    # telemetry sync
    e8 = ModuleBEdge(EXAMPLE_MISSION)
    farm_s = SyntheticFarm(EXAMPLE_MISSION, nx=4, ny=3, hidden=(), pixel_sigma=0, pose_sigma_m=0, yaw_sigma_deg=0, drop_rate=0, false_positive_rate=0)
    for k in range(3):
        e8.ingest_packet(farm_s.packet(k, t0 + k, (3.0 * k, 0.0), 90.0, 30.0, exact=True))
    late = farm_s.packet(3, t0 + 3, (9.0, 0.0), 90.0, 30.0, exact=True)
    late["drone_pose"]["timestamp"] = t0 + 3 - 0.6              # telemetry 0.6 s old: beyond the 0.25 s tolerance
    r_late = e8.ingest_packet(late)
    ancient = farm_s.packet(4, t0 + 4, (12.0, 0.0), 90.0, 30.0, exact=True)
    ancient["drone_pose"]["timestamp"] = t0 + 4 - 30.0
    r_old = e8.ingest_packet(ancient)
    ck("E5 telemetry sync: pose older than the tolerance is extrapolated from the telemetry buffer; hopelessly stale pose is refused",
       r_late["status"] == "processed" and e8.stats["telemetry_extrapolated"] + e8.stats["telemetry_interpolated"] >= 1
       and r_old["status"] == "skipped" and r_old["reason"] == "stale_telemetry", f"{r_late['status']} / {r_old['reason']}")
    ex = ModuleBEdge(EXAMPLE_MISSION)
    r_ex = ex.ingest_packet(EXAMPLE_PACKET)
    ck("E6 the Module A example packet from the specification ingests and georeferences", r_ex["status"] == "processed" and r_ex["new_tracks"] == 2,
       f"{r_ex['new_tracks']} tracks")
    bad_pose = [x for x in (eng_e.mission_warnings or []) if x["code"] == "non_square_pixels"]
    ck("E7 mission validation reports the example's non-square-pixel inconsistency (13.2x8.8 mm sensor vs 4000x3000 px)", len(bad_pose) == 1,
       bad_pose[0]["message"][:90] if bad_pose else "")
    T.eng_e, T.farm_e, T.inv_e = eng_e, farm_e, inv_e         # type: ignore[attr-defined]
    return T


def verify_track_dict(eng: ModuleBEdge) -> Dict[str, Any]:
    t = max(eng.tracker.tracks.values(), key=lambda t: t.n_eff)
    return eng.verify_track(t)


# =========================================================================== #
# BENCHMARK (measured on the machine that runs it; NOT a Raspberry Pi / Jetson measurement)
# =========================================================================== #
def run_benchmark(det_counts: Sequence[int] = (30, 100, 200), frames: int = 120) -> Dict[str, Any]:
    import platform
    import statistics
    import tracemalloc
    out: Dict[str, Any] = {"machine": {"python": sys.version.split()[0], "platform": platform.platform(),
                                       "processor": platform.processor() or platform.machine(), "cpu_count": os.cpu_count()},
                           "note": "measured on this machine with synthetic frames; not measured on drone hardware", "runs": []}
    shapes = {30: (6, 5), 100: (10, 10), 200: (16, 12)}
    for n in det_counts:
        nx, ny = shapes.get(n, (int(math.sqrt(n)) + 1, int(math.sqrt(n)) + 1))
        mission = json.loads(json.dumps(EXAMPLE_MISSION))
        farm = SyntheticFarm(mission, nx=nx, ny=ny, hidden=(), drop_rate=0.0, false_positive_rate=0.0)
        pk = [farm.packet(k, 1_790_000_000.0 + k * 0.5, (0.05 * k, 0.0), 90.0, 30.0) for k in range(frames)]
        non = [dict(p, frame_id=10_000 + k, timestamp=2_000_000_000.0 + k, detections=[],
                    classification={"method": "yolo_cls", "scene_class": "non_solar", "is_solar_pattern": False, "scene_confidence": 0.95})
               for k, p in enumerate(pk[:50])]
        for k, p in enumerate(non):
            p["drone_pose"] = dict(p["drone_pose"], timestamp=p["timestamp"])
        eng = ModuleBEdge(mission)
        times = []
        for p in pk:                                        # timing pass: no profiler or tracemalloc overhead
            t0 = time.perf_counter()
            eng.ingest_packet(p)
            times.append((time.perf_counter() - t0) * 1000.0)
        eng_mem = ModuleBEdge(mission)                       # separate pass for the memory figure (tracemalloc slows code down)
        tracemalloc.start()
        for p in pk:
            eng_mem.ingest_packet(p)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        t0 = time.perf_counter()
        for p in non:
            eng.ingest_packet(p)
        non_us = (time.perf_counter() - t0) / len(non) * 1e6
        t0 = time.perf_counter()
        eng.finalize_inventory()
        fin_ms = (time.perf_counter() - t0) * 1000.0
        used = eng.stats["detections_used"]
        times_sorted = sorted(times)
        out["runs"].append({
            "detections_per_frame": round(used / frames, 1), "frames": frames, "active_tracks": len(eng.tracker.tracks),
            "frame_ms_mean": statistics.fmean(times), "frame_ms_median": statistics.median(times),
            "frame_ms_p95": times_sorted[int(0.95 * (len(times) - 1))], "frame_ms_max": times_sorted[-1],
            "max_sustained_fps": 1000.0 / statistics.fmean(times), "us_per_detection": statistics.fmean(times) * 1000.0 / max(1.0, used / frames),
            "non_solar_frame_us": non_us, "finalize_and_grid_analysis_ms": fin_ms, "python_heap_peak_mb": peak / 1e6})
    return out


# =========================================================================== #
# EXAMPLE FILES AND COMMAND LINE
# =========================================================================== #
def write_examples(out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [atomic_write_text(out_dir / "mission_target_example.json", dumps_strict(EXAMPLE_MISSION, indent=2) + "\n"),
             atomic_write_text(out_dir / "module_a_packet_example.json", dumps_strict(EXAMPLE_PACKET, indent=2) + "\n"),
             atomic_write_text(out_dir / "module_b_mission_constraints.json",
                               dumps_strict(generate_mission_constraints(EXAMPLE_MISSION), indent=2) + "\n")]
    return files


def run_packet_file(mission_path: str, packets_path: str, out_dir: str, checkpoint: Optional[str], every: int) -> int:
    """Process a JSONL file of Module A packets (one JSON object per line) and write all Module B outputs."""
    out = Path(out_dir)
    eng = ModuleBEdge.from_file(mission_path, event_log_path=out / "module_b_events.jsonl", checkpoint_path=checkpoint,
                                checkpoint_every_frames=every)
    eng.export_mission_constraints(out / "module_b_mission_constraints.json")
    n = bad = 0
    with open(packets_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                pkt = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            eng.ingest_packet(pkt)
            n += 1
    eng.finalize_inventory()
    eng.export_geojson(out / "module_b_inventory.geojson")
    eng.export_geo_state(out / "module_b_geo_state.json")
    eng._close_event_log()
    print(f"processed {n} packets ({bad} unreadable lines); status: {dumps_strict(eng.get_status())}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Module B (edge): geospatial intelligence for the solar-farm inspection drone")
    sub = ap.add_subparsers(dest="cmd")
    t = sub.add_parser("selftest", help="run the synthetic self-tests (default)")
    t.add_argument("--out", default="module_b_edge_output")
    t.add_argument("--bench", action="store_true", help="also run the timing benchmark")
    r = sub.add_parser("run", help="process a JSONL file of Module A packets")
    r.add_argument("--mission", required=True)
    r.add_argument("--packets", required=True)
    r.add_argument("--out", default="module_b_edge_output")
    r.add_argument("--checkpoint", default=None)
    r.add_argument("--checkpoint-every", type=int, default=100)
    c = sub.add_parser("constraints", help="write module_b_mission_constraints.json for Module C")
    c.add_argument("--mission", required=True)
    c.add_argument("--out", default="module_b_mission_constraints.json")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    if args.cmd == "run":
        return run_packet_file(args.mission, args.packets, args.out, args.checkpoint, args.checkpoint_every)
    if args.cmd == "constraints":
        mission = json.loads(Path(args.mission).read_text(encoding="utf-8"))
        atomic_write_text(args.out, dumps_strict(generate_mission_constraints(mission), indent=2) + "\n")
        print(f"wrote {args.out}")
        return 0
    out = Path(getattr(args, "out", "module_b_edge_output"))
    print(f"MODULE B EDGE self-test | Python {sys.version.split()[0]} | standard library only")
    t0 = time.perf_counter()
    T = run_selftests(out)
    examples = write_examples(out)
    atomic_write_text(out / "selftest_results.json", dumps_strict({"python": sys.version.split()[0], "all_passed": T.ok,
                                                                  "kind": "synthetic data only; not verified on drone hardware",
                                                                  "tests": T.rows}, indent=2) + "\n")
    if getattr(args, "bench", False):
        bench = run_benchmark()
        atomic_write_text(out / "benchmark_results.json", dumps_strict(bench, indent=2) + "\n")
        print("\n--- benchmark (this machine, synthetic frames) ---")
        for rrow in bench["runs"]:
            print(f"  {rrow['detections_per_frame']:>6} det/frame: mean {rrow['frame_ms_mean']:.1f} ms, p95 {rrow['frame_ms_p95']:.1f} ms, "
                  f"max {rrow['frame_ms_max']:.1f} ms ({rrow['max_sustained_fps']:.1f} fps); non-solar frame {rrow['non_solar_frame_us']:.0f} us; "
                  f"finalize {rrow['finalize_and_grid_analysis_ms']:.0f} ms; heap peak {rrow['python_heap_peak_mb']:.1f} MB")
    passed = sum(1 for r_ in T.rows if r_["passed"])
    print(f"\n{passed}/{len(T.rows)} checks passed in {time.perf_counter() - t0:.1f} s. Output files in {out}/")
    print("RESULT:", "ALL CHECKS PASSED" if T.ok else "SOME CHECKS FAILED", "(synthetic data; not verified on drone hardware)")
    return 0 if T.ok else 1


if __name__ == "__main__":
    sys.exit(main())
