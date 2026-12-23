from __future__ import annotations

import heapq
import json
import math
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_RISK_MODEL_PATH = Path(__file__).resolve().parent / "models" / "avoidance_risk_model.json"

MANEUVER_FEATURE_NAMES: tuple[str, ...] = (
    "speed_mps",
    "min_aniso_mid",
    "min_aniso_end",
    "goal_progress_ratio",
    "abs_yaw_off_rad",
    "abs_pitch_off_rad",
    "heading_change_rad",
    "dz_from_nominal_m",
    "near_top_unknown_pole",
    "nearby_obstacle_count",
)


class PureJsonRiskGBDT:
    """Zero-dependency pure-stdlib GBDT + Platt sigmoid evaluator for candidate 3D maneuver risk.
    Always runs INSIDE the deterministic SafetyEnvelope3D + LocalObstacleMap3D safety shield."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.version = str(payload.get("schema_version", "1.0"))
        self.feature_names = tuple(payload.get("feature_names", MANEUVER_FEATURE_NAMES))
        self.init_score = float(payload["init_score"])
        self.learning_rate = float(payload["learning_rate"])
        self.platt_a = float(payload.get("platt_a", 1.0))
        self.platt_b = float(payload.get("platt_b", 0.0))
        self.trees = list(payload["trees"])

    @classmethod
    def from_file(cls, path: str | Path) -> "PureJsonRiskGBDT":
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
                idx = left[idx] if features[feat[idx]] <= thr[idx] else right[idx]
            raw += self.learning_rate * val[idx]
        return raw

    def predict_safe_prob(self, features: Sequence[float]) -> float:
        z = max(-30.0, min(30.0, self.platt_a * self.raw_score(features) + self.platt_b))
        return 1.0 / (1.0 + math.exp(-z))


def load_avoidance_risk_model(path: str | Path | None = None) -> PureJsonRiskGBDT | None:
    cand = Path(path) if path is not None else DEFAULT_RISK_MODEL_PATH
    if not cand.is_file():
        return None
    try:
        return PureJsonRiskGBDT.from_file(cand)
    except Exception:
        return None


def _ensure_module_c_on_syspath() -> None:
    here = Path(__file__).resolve().parent
    for c in (here, here.parent / "module_b", here.parent / "module_c", here.parent):
        if c.is_dir() and str(c) not in sys.path:
            sys.path.insert(0, str(c))


_ensure_module_c_on_syspath()

import sim_test as st  # noqa: E402


@dataclass
class _CachedZonePoly:
    feature_id: str
    poly_enu: list[tuple[float, float]]
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    keepout_column: bool = False
    height_m: float | None = None


@dataclass
class SafetyEnvelope3D:
    """
    Anisotropic drone-centered 3D XYZ safety ellipsoid around the aircraft.

    - Horizontal XY core (`rx_base_m`, `ry_base_m`) dynamically extends along
      the forward velocity vector by braking distance + pipeline latency:
      `rx_fwd(v) = rx_base_m + v^2 / (2 * max_brake_decel_mps2) + v * latency_s`.
    - Vertical Z clearance is asymmetric: tighter above props/GPS mast (`rz_up_m`)
      and larger below (`rz_down_m`) to account for rotor downwash turbulence.
    - Tall slender vertical obstacles (`is_tall_pole=True`) receive an extra
      horizontal uncertainty buffer (`tall_pole_extra_xy_m`) for depth-edge jitter
      and wind sway.
    """

    rx_base_m: float = 1.2
    ry_base_m: float = 1.2
    rz_up_m: float = 0.6
    rz_down_m: float = 1.0
    max_brake_decel_mps2: float = 2.5
    latency_s: float = 0.15
    tall_pole_extra_xy_m: float = 0.25
    soft_factor: float = 1.8

    def effective_rx_fwd(self, speed_mps: float = 0.0) -> float:
        v = max(0.0, float(speed_mps))
        decel = max(0.25, float(self.max_brake_decel_mps2))
        return float(self.rx_base_m) + (v * v) / (2.0 * decel) + v * max(0.0, float(self.latency_s))

    def horizontal_radius_for(self, *, obs_radius_m: float = 0.0, is_tall_pole: bool = False, speed_mps: float = 0.0) -> float:
        extra = max(0.0, float(obs_radius_m)) + (float(self.tall_pole_extra_xy_m) if is_tall_pole else 0.0)
        return max(self.effective_rx_fwd(speed_mps), float(self.ry_base_m)) + extra

    def anisotropic_distance(
        self,
        drone_pos: tuple[float, float, float],
        obs_pt: tuple[float, float, float],
        *,
        obs_radius_m: float = 0.0,
        heading_xy: tuple[float, float] = (1.0, 0.0),
        speed_mps: float = 0.0,
        is_tall_pole: bool = False,
    ) -> float:
        """
        Return normalized ellipsoid distance `d_aniso`:
          - `d_aniso < 1.0`  -> hard intrusion inside the drone's 3D XYZ safety envelope
          - `1.0 <= d < soft_factor` -> inside soft repulsive/avoidance margin
        """
        dx = float(obs_pt[0]) - float(drone_pos[0])
        dy = float(obs_pt[1]) - float(drone_pos[1])
        dz = float(obs_pt[2]) - float(drone_pos[2])

        h_norm = math.hypot(heading_xy[0], heading_xy[1])
        hx, hy = (heading_xy[0] / h_norm, heading_xy[1] / h_norm) if h_norm > 1e-6 else (1.0, 0.0)
        fwd = dx * hx + dy * hy
        lat = -dx * hy + dy * hx

        extra_xy = max(0.0, float(obs_radius_m)) + (float(self.tall_pole_extra_xy_m) if is_tall_pole else 0.0)
        rx = (self.effective_rx_fwd(speed_mps) if fwd >= 0.0 else float(self.rx_base_m)) + extra_xy
        ry = float(self.ry_base_m) + extra_xy
        # ENU +z is UP: dz > 0 means obstacle is above the drone -> rz_up_m; dz <= 0 -> rz_down_m (downwash)
        rz = (float(self.rz_up_m) if dz > 0.0 else float(self.rz_down_m)) + max(0.0, float(obs_radius_m))

        return math.sqrt((fwd / max(0.05, rx)) ** 2 + (lat / max(0.05, ry)) ** 2 + (dz / max(0.05, rz)) ** 2)


@dataclass
class Obstacle3D:
    """Class-agnostic 3D obstacle primitive in local ENU metres (`+z` = up)."""

    obstacle_id: str
    kind: str = "point"  # "point" | "pole" | "box"
    x: float = 0.0
    y: float = 0.0
    z_min: float = 0.0
    z_max: float = 0.0
    radius_m: float = 0.08
    half_x_m: float = 0.0
    half_y_m: float = 0.0
    top_unknown: bool = False
    persistent: bool = False
    source: str = "unknown"
    last_seen_ts: float = 0.0
    hit_count: int = 1

    def closest_point_to(self, pos: tuple[float, float, float]) -> tuple[tuple[float, float, float], float]:
        """Return `(closest_reference_point_enu, effective_radius_m)` for exact analytical clearance."""
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        if self.kind == "box":
            cx = min(max(px, self.x - self.half_x_m), self.x + self.half_x_m)
            cy = min(max(py, self.y - self.half_y_m), self.y + self.half_y_m)
            z_top = max(self.z_max, pz + 5.0) if self.top_unknown else self.z_max
            cz = min(max(pz, self.z_min), z_top)
            return (cx, cy, cz), max(0.0, float(self.radius_m))
        if self.kind == "pole":
            z_top = max(self.z_max, pz + 5.0) if self.top_unknown else self.z_max
            cz = min(max(pz, self.z_min), z_top)
            return (self.x, self.y, cz), max(0.02, float(self.radius_m))
        # Point / small sphere primitive
        cz = 0.5 * (self.z_min + self.z_max) if self.z_max >= self.z_min else self.z_min
        return (self.x, self.y, cz), max(0.02, float(self.radius_m))

    def surface_distance_to(self, pos: tuple[float, float, float]) -> float:
        cp, r = self.closest_point_to(pos)
        return math.dist(pos, cp) - r


class LocalObstacleMap3D:
    """
    Pure-stdlib drone-centered 3D obstacle map combining:
      - ROG-Map-style `0.05 m` fine asymmetric persistence (fast latch on single hit,
        TTL expiry without grazing-ray carving of thin poles/wires),
      - Zero-voxel-aliasing analytical `Obstacle3D` primitives (`point`, `pole`, `box`),
      - Automatic slender vertical column -> `pole` promotion (`Δz >= 1.0 m` or `top_clipped`),
      - O(1) spatial hash lookup for real-time edge planning on RDK X5 / Jetson.
    """

    def __init__(
        self,
        *,
        dedup_res_m: float = 0.05,
        bucket_res_m: float = 1.5,
        ttl_s: float = 2.0,
        pole_column_res_m: float = 0.15,
        pole_min_height_m: float = 1.0,
        max_dynamic_points: int = 2500,
    ) -> None:
        self.dedup_res_m = max(0.02, float(dedup_res_m))
        self.bucket_res_m = max(0.5, float(bucket_res_m))
        self.ttl_s = max(0.2, float(ttl_s))
        self.pole_column_res_m = max(0.05, float(pole_column_res_m))
        self.pole_min_height_m = max(0.3, float(pole_min_height_m))
        self.max_dynamic_points = max(100, int(max_dynamic_points))

        self._obstacles: dict[str, Obstacle3D] = {}
        self._dedup_to_id: dict[tuple[int, int, int], str] = {}
        self._buckets: dict[tuple[int, int], set[str]] = {}
        self._promoted_poles: dict[tuple[int, int], Obstacle3D] = {}
        self._seq: int = 0

    def __len__(self) -> int:
        return len(self._obstacles) + len(self._promoted_poles)

    def _bucket_coords_for(self, obs: Obstacle3D) -> list[tuple[int, int]]:
        br = self.bucket_res_m
        pad_x = max(obs.half_x_m, obs.radius_m)
        pad_y = max(obs.half_y_m, obs.radius_m)
        ix0 = int(math.floor((obs.x - pad_x) / br))
        ix1 = int(math.floor((obs.x + pad_x) / br))
        iy0 = int(math.floor((obs.y - pad_y) / br))
        iy1 = int(math.floor((obs.y + pad_y) / br))
        return [(ix, iy) for ix in range(ix0, ix1 + 1) for iy in range(iy0, iy1 + 1)]

    def _index_add(self, obs: Obstacle3D) -> None:
        for b in self._bucket_coords_for(obs):
            self._buckets.setdefault(b, set()).add(obs.obstacle_id)

    def _index_remove(self, obs: Obstacle3D) -> None:
        for b in self._bucket_coords_for(obs):
            s = self._buckets.get(b)
            if s is not None:
                s.discard(obs.obstacle_id)
                if not s:
                    del self._buckets[b]

    def clear(self) -> None:
        self._obstacles.clear()
        self._dedup_to_id.clear()
        self._buckets.clear()
        self._promoted_poles.clear()

    def add_obstacle(self, obs: Obstacle3D) -> Obstacle3D:
        existing = self._obstacles.get(obs.obstacle_id)
        if existing is not None:
            self._index_remove(existing)
        self._obstacles[obs.obstacle_id] = obs
        self._index_add(obs)
        return obs

    def add_pole(
        self,
        x: float,
        y: float,
        z_min: float,
        z_max: float,
        radius_m: float = 0.10,
        *,
        top_unknown: bool = False,
        obstacle_id: str | None = None,
        source: str = "manual",
        persistent: bool = True,
    ) -> Obstacle3D:
        self._seq += 1
        oid = obstacle_id or f"pole_{self._seq}"
        obs = Obstacle3D(
            obstacle_id=oid,
            kind="pole",
            x=float(x),
            y=float(y),
            z_min=float(min(z_min, z_max)),
            z_max=float(max(z_min, z_max)),
            radius_m=max(0.02, float(radius_m)),
            top_unknown=bool(top_unknown),
            persistent=bool(persistent),
            source=source,
            last_seen_ts=time.time(),
        )
        return self.add_obstacle(obs)

    def add_box(
        self,
        x: float,
        y: float,
        half_x_m: float,
        half_y_m: float,
        z_min: float,
        z_max: float,
        *,
        top_unknown: bool = False,
        obstacle_id: str | None = None,
        source: str = "manual",
        persistent: bool = True,
    ) -> Obstacle3D:
        self._seq += 1
        oid = obstacle_id or f"box_{self._seq}"
        obs = Obstacle3D(
            obstacle_id=oid,
            kind="box",
            x=float(x),
            y=float(y),
            z_min=float(min(z_min, z_max)),
            z_max=float(max(z_min, z_max)),
            radius_m=0.0,
            half_x_m=max(0.05, float(half_x_m)),
            half_y_m=max(0.05, float(half_y_m)),
            top_unknown=bool(top_unknown),
            persistent=bool(persistent),
            source=source,
            last_seen_ts=time.time(),
        )
        return self.add_obstacle(obs)

    def prune_expired(self, now_ts: float | None = None) -> int:
        ref = time.time() if now_ts is None else float(now_ts)
        expired_ids = [
            oid
            for oid, obs in self._obstacles.items()
            if (not obs.persistent) and (ref - obs.last_seen_ts > self.ttl_s)
        ]
        for oid in expired_ids:
            obs = self._obstacles.pop(oid)
            self._index_remove(obs)
        if expired_ids:
            self._dedup_to_id = {k: v for k, v in self._dedup_to_id.items() if v in self._obstacles}
            self._rebuild_promoted_poles()
        return len(expired_ids)

    def _rebuild_promoted_poles(self) -> None:
        """Group slender vertical stacks of dynamic 3D points into analytical `pole` primitives."""
        cols: dict[tuple[int, int], list[Obstacle3D]] = {}
        cres = self.pole_column_res_m
        for obs in self._obstacles.values():
            if obs.kind != "point":
                continue
            ck = (int(math.floor(obs.x / cres)), int(math.floor(obs.y / cres)))
            cols.setdefault(ck, []).append(obs)

        promoted: dict[tuple[int, int], Obstacle3D] = {}
        for ck, pts in cols.items():
            z_lo = min(p.z_min for p in pts)
            z_hi = max(p.z_max for p in pts)
            any_top_clipped = any(p.top_unknown for p in pts)
            if (z_hi - z_lo) >= self.pole_min_height_m or any_top_clipped:
                cx = sum(p.x for p in pts) / len(pts)
                cy = sum(p.y for p in pts) / len(pts)
                max_r = max(p.radius_m for p in pts)
                span_xy = max(
                    (math.hypot(p.x - cx, p.y - cy) for p in pts),
                    default=0.0,
                )
                promoted[ck] = Obstacle3D(
                    obstacle_id=f"auto_pole_{ck[0]}_{ck[1]}",
                    kind="pole",
                    x=cx,
                    y=cy,
                    z_min=z_lo,
                    z_max=z_hi,
                    radius_m=max(max_r, span_xy + 0.05),
                    top_unknown=any_top_clipped,
                    persistent=False,
                    source=pts[0].source,
                    last_seen_ts=max(p.last_seen_ts for p in pts),
                    hit_count=sum(p.hit_count for p in pts),
                )
        self._promoted_poles = promoted

    def ingest_observations(
        self,
        observations: Sequence[Obstacle3D | Mapping[str, Any]],
        *,
        now_ts: float | None = None,
    ) -> int:
        """
        Ingest class-agnostic 3D obstacle observations from ANY sensor adapter
        (depth camera, 2D/3D LiDAR, radar/rangefinder ring, monocular depth, MAVLink).
        """
        ref = time.time() if now_ts is None else float(now_ts)
        self.prune_expired(ref)
        added_or_updated = 0
        dres = self.dedup_res_m

        for raw in observations or []:
            if isinstance(raw, Obstacle3D):
                obs = raw
                if obs.last_seen_ts <= 0.0:
                    obs.last_seen_ts = ref
            elif isinstance(raw, Mapping):
                x = float(raw["x"])
                y = float(raw["y"])
                z = float(raw.get("z", raw.get("z_min", 0.0)))
                z_min = float(raw.get("z_min", z))
                z_max = float(raw.get("z_max", z))
                if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z_min) and math.isfinite(z_max)):
                    continue
                kind = str(raw.get("kind", "point"))
                obs = Obstacle3D(
                    obstacle_id=str(raw.get("obstacle_id", "")),
                    kind=kind,
                    x=x,
                    y=y,
                    z_min=min(z_min, z_max),
                    z_max=max(z_min, z_max),
                    radius_m=max(0.02, float(raw.get("radius_m", 0.08))),
                    half_x_m=float(raw.get("half_x_m", 0.0)),
                    half_y_m=float(raw.get("half_y_m", 0.0)),
                    top_unknown=bool(raw.get("top_unknown", raw.get("top_clipped", False))),
                    persistent=bool(raw.get("persistent", False)),
                    source=str(raw.get("source", "sensor")),
                    last_seen_ts=float(raw.get("timestamp_s", ref)),
                )
            else:
                continue

            if obs.kind == "point" and not obs.persistent:
                dkey = (
                    int(math.floor(obs.x / dres)),
                    int(math.floor(obs.y / dres)),
                    int(math.floor(obs.z_min / dres)),
                )
                prev_id = self._dedup_to_id.get(dkey)
                if prev_id is not None and prev_id in self._obstacles:
                    prev = self._obstacles[prev_id]
                    prev.last_seen_ts = max(prev.last_seen_ts, obs.last_seen_ts)
                    prev.hit_count += 1
                    prev.radius_m = max(prev.radius_m, obs.radius_m)
                    prev.top_unknown = prev.top_unknown or obs.top_unknown
                    added_or_updated += 1
                    continue
                self._seq += 1
                if not obs.obstacle_id:
                    obs.obstacle_id = f"pt_{self._seq}"
                self._dedup_to_id[dkey] = obs.obstacle_id
                self.add_obstacle(obs)
                added_or_updated += 1
            else:
                if not obs.obstacle_id:
                    self._seq += 1
                    obs.obstacle_id = f"{obs.kind}_{self._seq}"
                self.add_obstacle(obs)
                added_or_updated += 1

        # Enforce hard dynamic point cap (evict oldest dynamic points first)
        dyn_points = [o for o in self._obstacles.values() if o.kind == "point" and not o.persistent]
        if len(dyn_points) > self.max_dynamic_points:
            dyn_points.sort(key=lambda o: o.last_seen_ts)
            for victim in dyn_points[: len(dyn_points) - self.max_dynamic_points]:
                self._obstacles.pop(victim.obstacle_id, None)
                self._index_remove(victim)
            self._dedup_to_id = {k: v for k, v in self._dedup_to_id.items() if v in self._obstacles}

        self._rebuild_promoted_poles()
        return added_or_updated

    def all_obstacles(self) -> list[Obstacle3D]:
        return list(self._obstacles.values()) + list(self._promoted_poles.values())

    def query_nearby(
        self,
        pos_enu: tuple[float, float, float],
        radius_xy: float,
        radius_z: float | None = None,
    ) -> list[Obstacle3D]:
        if not self._obstacles and not self._promoted_poles:
            return []
        px, py, pz = float(pos_enu[0]), float(pos_enu[1]), float(pos_enu[2])
        br = self.bucket_res_m
        r_xy = max(0.5, float(radius_xy))
        ix0 = int(math.floor((px - r_xy) / br))
        ix1 = int(math.floor((px + r_xy) / br))
        iy0 = int(math.floor((py - r_xy) / br))
        iy1 = int(math.floor((py + r_xy) / br))

        seen_ids: set[str] = set()
        out: list[Obstacle3D] = []
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                ids = self._buckets.get((ix, iy))
                if not ids:
                    continue
                for oid in ids:
                    if oid in seen_ids:
                        continue
                    seen_ids.add(oid)
                    obs = self._obstacles.get(oid)
                    if obs is None:
                        continue
                    if radius_z is not None and (not obs.top_unknown):
                        if pz < obs.z_min - radius_z - obs.radius_m or pz > obs.z_max + radius_z + obs.radius_m:
                            continue
                    out.append(obs)

        # Always include promoted auto-poles within radius_xy (typically few)
        for pole in self._promoted_poles.values():
            if abs(pole.x - px) <= r_xy + pole.radius_m and abs(pole.y - py) <= r_xy + pole.radius_m:
                out.append(pole)
        return out

    def evaluate_point(
        self,
        pos_enu: tuple[float, float, float],
        envelope: SafetyEnvelope3D,
        *,
        heading_xy: tuple[float, float] = (1.0, 0.0),
        speed_mps: float = 0.0,
    ) -> tuple[list[str], float | None, float | None, float, tuple[float, float], bool]:
        """
        Evaluate a candidate 3D drone position against all nearby class-agnostic 3D obstacles.
        Returns `(touching_ids, min_aniso_d, min_surface_m, max_pen_m, escape_vec_xy, has_tall_pole_hit)`.
        """
        search_xy = envelope.horizontal_radius_for(obs_radius_m=1.5, is_tall_pole=True, speed_mps=speed_mps) * envelope.soft_factor
        search_z = max(envelope.rz_up_m, envelope.rz_down_m) * envelope.soft_factor + 1.5
        nearby = self.query_nearby(pos_enu, search_xy, search_z)
        if not nearby:
            return [], None, None, 0.0, (0.0, 0.0), False

        touching: list[str] = []
        best_aniso = float("inf")
        best_surf = float("inf")
        max_pen = 0.0
        push_x = 0.0
        push_y = 0.0
        tall_pole_hit = False

        px, py, _ = pos_enu
        for obs in nearby:
            cp, eff_r = obs.closest_point_to(pos_enu)
            is_pole = obs.kind == "pole"
            d_aniso = envelope.anisotropic_distance(
                pos_enu,
                cp,
                obs_radius_m=eff_r,
                heading_xy=heading_xy,
                speed_mps=speed_mps,
                is_tall_pole=is_pole,
            )
            surf_d = math.dist(pos_enu, cp) - eff_r
            if d_aniso < best_aniso:
                best_aniso = d_aniso
            if surf_d < best_surf:
                best_surf = surf_d

            if d_aniso <= 1.0:
                touching.append(obs.obstacle_id)
                if is_pole:
                    tall_pole_hit = True
                pen = max(0.0, (1.0 - d_aniso) * max(envelope.rx_base_m, envelope.ry_base_m))
                if pen > max_pen:
                    max_pen = pen
                away_x = px - cp[0]
                away_y = py - cp[1]
                norm = math.hypot(away_x, away_y)
                if norm > 1e-6:
                    w = pen + 0.5
                    push_x += (away_x / norm) * w
                    push_y += (away_y / norm) * w

        p_norm = math.hypot(push_x, push_y)
        esc = (push_x / p_norm, push_y / p_norm) if p_norm > 1e-6 else (0.0, 0.0)
        return (
            touching,
            (None if math.isinf(best_aniso) else best_aniso),
            (None if math.isinf(best_surf) else best_surf),
            max_pen,
            esc,
            tall_pole_hit,
        )

    def segment_hits(
        self,
        a_enu: tuple[float, float, float],
        b_enu: tuple[float, float, float],
        envelope: SafetyEnvelope3D,
        *,
        heading_xy: tuple[float, float] | None = None,
        speed_mps: float = 0.0,
        sample_step_m: float = 0.25,
    ) -> list[str]:
        if not self._obstacles and not self._promoted_poles:
            return []
        dist = math.dist(a_enu, b_enu)
        if heading_xy is None:
            dx, dy = b_enu[0] - a_enu[0], b_enu[1] - a_enu[1]
            hn = math.hypot(dx, dy)
            heading_xy = (dx / hn, dy / hn) if hn > 1e-6 else (1.0, 0.0)
        steps = max(2, int(math.ceil(dist / max(0.15, float(sample_step_m)))))
        seen: list[str] = []
        for i in range(1, steps + 1):
            t = i / steps
            px = a_enu[0] + (b_enu[0] - a_enu[0]) * t
            py = a_enu[1] + (b_enu[1] - a_enu[1]) * t
            pz = a_enu[2] + (b_enu[2] - a_enu[2]) * t
            hits, _, _, _, _, _ = self.evaluate_point(
                (px, py, pz), envelope, heading_xy=heading_xy, speed_mps=speed_mps
            )
            for h in hits:
                if h not in seen:
                    seen.append(h)
        return seen

    def segment_is_clear(
        self,
        a_enu: tuple[float, float, float],
        b_enu: tuple[float, float, float],
        envelope: SafetyEnvelope3D,
        *,
        heading_xy: tuple[float, float] | None = None,
        speed_mps: float = 0.0,
        sample_step_m: float = 0.25,
    ) -> bool:
        return len(
            self.segment_hits(
                a_enu, b_enu, envelope, heading_xy=heading_xy, speed_mps=speed_mps, sample_step_m=sample_step_m
            )
        ) == 0

    def export_prioritized_body_frd(
        self,
        drone_pos_enu: tuple[float, float, float],
        drone_yaw_deg: float,
        *,
        max_items: int = 32,
        max_range_m: float = 15.0,
    ) -> list[dict[str, Any]]:
        """
        Export top `<= max_items` critical 3D obstacles in `MAV_FRAME_BODY_FRD`
        (`x` forward, `y` right, `z` down) for ArduPilot `OBSTACLE_DISTANCE_3D` (ID 11037).
        Reserves slots for strict min-distance per 12 azimuth × 3 elevation sectors
        PLUS stacked vertical samples on every detected tall pole so thin poles are
        never evicted from ArduPilot's `AP_OADatabase`.
        """
        nearby = self.query_nearby(drone_pos_enu, max_range_m, max_range_m)
        if not nearby:
            return []

        # Yaw in NED (0=North/+Y_enu, 90=East/+X_enu, CW+)
        yaw_rad = math.radians(float(drone_yaw_deg))
        # Forward unit vector in ENU = (sin(yaw), cos(yaw)); Right unit vector = (cos(yaw), -sin(yaw))
        fx, fy = math.sin(yaw_rad), math.cos(yaw_rad)
        rx, ry = math.cos(yaw_rad), -math.sin(yaw_rad)

        def to_frd(pt_enu: tuple[float, float, float]) -> tuple[float, float, float]:
            de = pt_enu[0] - drone_pos_enu[0]
            dn = pt_enu[1] - drone_pos_enu[1]
            du = pt_enu[2] - drone_pos_enu[2]
            x_fwd = de * fx + dn * fy
            y_rgt = de * rx + dn * ry
            z_dwn = -du
            return (x_fwd, y_rgt, z_dwn)

        sectors: dict[tuple[int, int], dict[str, Any]] = {}
        pole_entries: list[dict[str, Any]] = []

        for idx, obs in enumerate(nearby):
            cp, eff_r = obs.closest_point_to(drone_pos_enu)
            xf, yr, zd = to_frd(cp)
            dist = math.sqrt(xf * xf + yr * yr + zd * zd)
            if dist <= 0.05 or dist > max_range_m:
                continue
            oid_num = (abs(hash(obs.obstacle_id)) % 65534) + 1
            entry = {
                "obstacle_id": oid_num,
                "label": obs.obstacle_id,
                "kind": obs.kind,
                "x": round(xf, 3),
                "y": round(yr, 3),
                "z": round(zd, 3),
                "distance_m": round(dist, 3),
                "radius_m": round(eff_r, 3),
            }
            az_deg = (math.degrees(math.atan2(yr, xf)) + 360.0) % 360.0
            el_deg = math.degrees(math.atan2(-zd, max(1e-6, math.hypot(xf, yr))))
            az_bin = int(az_deg // 30.0) % 12
            el_bin = 0 if el_deg < -15.0 else (2 if el_deg > 15.0 else 1)
            prev = sectors.get((az_bin, el_bin))
            if prev is None or dist < prev["distance_m"]:
                sectors[(az_bin, el_bin)] = entry

            # Emit 2 stacked vertical points on tall poles so FCU knows vertical extent
            if obs.kind == "pole":
                pole_entries.append(entry)
                for dz_off in (-0.8, 0.8):
                    z_sample = cp[2] + dz_off
                    if z_sample >= obs.z_min and (obs.top_unknown or z_sample <= obs.z_max):
                        xf2, yr2, zd2 = to_frd((obs.x, obs.y, z_sample))
                        d2 = math.sqrt(xf2 * xf2 + yr2 * yr2 + zd2 * zd2)
                        if 0.05 < d2 <= max_range_m:
                            pole_entries.append({
                                "obstacle_id": ((oid_num + (1 if dz_off > 0 else 2)) % 65534) + 1,
                                "label": f"{obs.obstacle_id}_z{dz_off:+.1f}",
                                "kind": "pole",
                                "x": round(xf2, 3),
                                "y": round(yr2, 3),
                                "z": round(zd2, 3),
                                "distance_m": round(d2, 3),
                                "radius_m": round(eff_r, 3),
                            })

        # Prioritize closest poles first, then fill remaining slots with closest sector obstacles
        pole_entries.sort(key=lambda e: e["distance_m"])
        sector_entries = sorted(sectors.values(), key=lambda e: e["distance_m"])
        out: list[dict[str, Any]] = []
        seen_xyz: set[tuple[int, int, int]] = set()
        for item in pole_entries[: max(6, max_items // 2)] + sector_entries:
            key = (int(round(item["x"] * 10)), int(round(item["y"] * 10)), int(round(item["z"] * 10)))
            if key in seen_xyz:
                continue
            seen_xyz.add(key)
            out.append(item)
            if len(out) >= max_items:
                break
        return out

    def export_horizontal_sectors_cm(
        self,
        drone_pos_enu: tuple[float, float, float],
        drone_yaw_deg: float,
        *,
        num_sectors: int = 72,
        vertical_band_m: float = 1.5,
        min_cm: int = 20,
        max_cm: int = 1500,
    ) -> list[int]:
        """
        Export strict min-distance horizontal sector array (cm) for PX4/MAVLink
        `OBSTACLE_DISTANCE` (ID 330). Never averages distances across a sector,
        guaranteeing thin poles remain visible to PX4 Collision Prevention (`CP_DIST`).
        """
        n = max(1, min(72, int(num_sectors)))
        unknown_val = int(max_cm) + 1
        dists_cm = [unknown_val] * n
        max_range_m = max_cm / 100.0
        nearby = self.query_nearby(drone_pos_enu, max_range_m, vertical_band_m)
        if not nearby:
            return dists_cm

        yaw_rad = math.radians(float(drone_yaw_deg))
        fx, fy = math.sin(yaw_rad), math.cos(yaw_rad)
        rx, ry = math.cos(yaw_rad), -math.sin(yaw_rad)
        inc_deg = 360.0 / n

        for obs in nearby:
            cp, eff_r = obs.closest_point_to(drone_pos_enu)
            if abs(cp[2] - drone_pos_enu[2]) > vertical_band_m + eff_r:
                continue
            de = cp[0] - drone_pos_enu[0]
            dn = cp[1] - drone_pos_enu[1]
            xf = de * fx + dn * fy
            yr = de * rx + dn * ry
            horiz_d = max(0.0, math.hypot(xf, yr) - eff_r)
            if horiz_d > max_range_m:
                continue
            cm = max(int(min_cm), min(int(max_cm), int(round(horiz_d * 100.0))))
            az_deg = (math.degrees(math.atan2(yr, xf)) + 360.0) % 360.0
            center_bin = int(round(az_deg / inc_deg)) % n
            # Angular half-span of obstacle radius so thin poles close-up cover their true angular width
            ang_half = math.degrees(math.atan2(eff_r + 0.05, max(0.25, horiz_d)))
            bin_span = max(0, int(math.ceil(ang_half / inc_deg)))
            for db in range(-bin_span, bin_span + 1):
                b = (center_bin + db) % n
                if cm < dists_cm[b]:
                    dists_cm[b] = cm
        return dists_cm


@dataclass
class LidarOrbState:
    """LiDAR 'orb' state around a position."""

    orb_radius_m: float
    min_distance_m: float | None
    touching_zone_ids: list[str] = field(default_factory=list)
    max_penetration_m: float = 0.0
    escape_vec_xy: tuple[float, float] = (0.0, 0.0)

    @property
    def is_touching(self) -> bool:
        return len(self.touching_zone_ids) > 0


@dataclass
class DetourRecord:
    obstacle_ids: list[str]
    detour_waypoints: list[tuple[float, float, float]]
    rejoin_point: tuple[float, float, float]
    side: str
    reason: str
    extensions: int = 0
    plan_time_ms: float = 0.0


@dataclass
class ReactiveGeoJsonPlanner:
    """
    Pure-stdlib hybrid LiDAR-orb + bounded local 2D C-space A* planner with
    line-of-sight smoothing, stuck/orbit detection, and 3D physical-obstacle
    overpass fallback.

    Eliminates in-place rotation and APF local minima in dense clusters of
    small random obstacles while strictly respecting vertical no-fly columns
    (`keepout_column=True`).
    """

    ref_lat: float
    ref_lon: float
    obstacle_height_m: float = 5.0
    orb_radius_m: float = 3.0
    safety_margin_m: float = 0.5
    grid_res_m: float = 0.75
    lookahead_m: float = 8.0
    rejoin_fallback_steps: int = 15
    scan_interval_steps: int = 2
    side_preference: int = 1
    max_detour_steps_before_recheck: int = 200
    max_overpass_alt_m: float = 45.0
    overpass_margin_m: float = 2.0
    stuck_window_steps: int = 10
    stuck_min_progress_m: float = 1.5
    zones: list[st.GeoJSONZone] = field(default_factory=list)
    envelope_3d: SafetyEnvelope3D | None = None
    obstacle_map_3d: LocalObstacleMap3D | None = None
    cruise_speed_mps: float = 3.0
    min_alt_m: float = 1.5
    tall_pole_vertical_penalty: float = 3.5
    use_ml_risk_scorer: bool = True
    ml_risk_weight: float = 1.8
    ml_risk_model_path: str | None = None
    _ml_risk_model: PureJsonRiskGBDT | None = field(default=None, init=False, repr=False)
    _ml_risk_loaded: bool = field(default=False, init=False, repr=False)

    active_detour: DetourRecord | None = None
    detour_history: list[DetourRecord] = field(default_factory=list)
    last_orb_state: LidarOrbState | None = None
    last_plan_ms: float = 0.0
    total_plan_ms: float = 0.0
    max_plan_ms: float = 0.0

    _cached_zones: list[_CachedZonePoly] = field(default_factory=list, init=False, repr=False)
    _zones_signature: tuple[tuple[str, int, float, float], ...] = field(
        default_factory=tuple, init=False, repr=False
    )
    _planned_wps: list[tuple[float, float, float]] = field(default_factory=list, init=False, repr=False)
    _planned_for_target: tuple[float, float, float] | None = field(default=None, init=False, repr=False)
    _active_seg_start: tuple[float, float, float] | None = field(default=None, init=False, repr=False)
    _in_detour: bool = field(default=False, init=False, repr=False)
    _rejoin_wp: tuple[float, float, float] | None = field(default=None, init=False, repr=False)
    _detour_steps: int = field(default=0, init=False, repr=False)
    _wall_follow_sign: int = field(default=1, init=False, repr=False)
    _prev_pos: tuple[float, float, float] | None = field(default=None, init=False, repr=False)
    _last_heading_xy: tuple[float, float] = field(default=(0.0, 0.0), init=False, repr=False)
    _scan_accum_steps: int = field(default=0, init=False, repr=False)
    _pending_scan_hits: list[str] = field(default_factory=list, init=False, repr=False)
    _recent_positions: deque[tuple[float, float]] = field(default_factory=deque, init=False, repr=False)
    _overpass_active: bool = field(default=False, init=False, repr=False)
    _overpass_alt_m: float = field(default=0.0, init=False, repr=False)
    _blocked_no_fly: bool = field(default=False, init=False, repr=False)
    _active_side_label: str = field(default="LEFT", init=False, repr=False)

    def __post_init__(self) -> None:
        self._recent_positions = deque(maxlen=max(4, int(self.stuck_window_steps)))
        if self.zones:
            self.load_zones(self.zones)

    @staticmethod
    def _compute_zones_signature(
        cached: list[_CachedZonePoly],
    ) -> tuple[tuple[str, int, float, float], ...]:
        return tuple(
            (
                cz.feature_id,
                len(cz.poly_enu),
                round(cz.min_x + cz.max_x, 3),
                round(cz.min_y + cz.max_y, 3),
            )
            for cz in cached
        )

    def load_zones(self, zones: list[st.GeoJSONZone]) -> bool:
        self.zones = list(zones)
        cached: list[_CachedZonePoly] = []
        for zone in self.zones:
            if not zone.rings_lonlat:
                continue
            poly = [
                st.latlon_to_local_enu_m(float(pt[1]), float(pt[0]), self.ref_lat, self.ref_lon)
                for pt in zone.rings_lonlat[0]
            ]
            if len(poly) < 3:
                continue
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            is_keepout = bool((zone.properties or {}).get("keepout_column", False))
            raw_h = (zone.properties or {}).get("height_m", (zone.properties or {}).get("z_max_m"))
            feat_h = float(raw_h) if raw_h is not None else None
            cached.append(
                _CachedZonePoly(
                    feature_id=zone.feature_id,
                    poly_enu=poly,
                    min_x=min(xs),
                    max_x=max(xs),
                    min_y=min(ys),
                    max_y=max(ys),
                    keepout_column=is_keepout,
                    height_m=feat_h,
                )
            )
        self._cached_zones = cached
        new_sig = self._compute_zones_signature(cached)
        changed = new_sig != self._zones_signature
        self._zones_signature = new_sig
        if changed:
            self._reset_detour_state()
        return changed

    def _reset_detour_state(self) -> None:
        self._planned_wps.clear()
        self._in_detour = False
        self._rejoin_wp = None
        self._detour_steps = 0
        self.active_detour = None
        self._scan_accum_steps = 0
        self._pending_scan_hits.clear()
        self._prev_pos = None
        self._last_heading_xy = (0.0, 0.0)
        self._recent_positions = deque(maxlen=max(4, int(self.stuck_window_steps)))
        self._overpass_active = False
        self._overpass_alt_m = 0.0
        self._blocked_no_fly = False
        self._active_side_label = "LEFT" if self.side_preference >= 0 else "RIGHT"

    @staticmethod
    def _point_to_segment_closest_2d(
        px: float, py: float, ax: float, ay: float, bx: float, by: float
    ) -> tuple[float, float, float, float]:
        vx, vy = bx - ax, by - ay
        len_sq = vx * vx + vy * vy
        if len_sq <= 1e-12:
            return math.hypot(px - ax, py - ay), ax, ay, 0.0
        t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / len_sq))
        cx = ax + t * vx
        cy = ay + t * vy
        return math.hypot(px - cx, py - cy), cx, cy, t

    @classmethod
    def _distance_to_poly_enu(
        cls, px: float, py: float, poly: list[tuple[float, float]]
    ) -> tuple[float, float, float]:
        best_d = float("inf")
        best_x, best_y = poly[0][0], poly[0][1]
        n = len(poly)
        for i in range(n):
            ax, ay = poly[i]
            bx, by = poly[(i + 1) % n]
            d, cx, cy, _ = cls._point_to_segment_closest_2d(px, py, ax, ay, bx, by)
            if d < best_d:
                best_d = d
                best_x, best_y = cx, cy
        return best_d, best_x, best_y

    @staticmethod
    def _point_in_poly_enu(px: float, py: float, poly: list[tuple[float, float]]) -> bool:
        inside = False
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            dy = y2 - y1
            if abs(dy) <= 1e-12:
                dy = 1e-12
            if ((y1 > py) != (y2 > py)) and (px < (x2 - x1) * (py - y1) / dy + x1):
                inside = not inside
        return inside

    def _active_envelope_3d(self, keepout_r: float) -> SafetyEnvelope3D:
        if self.envelope_3d is not None:
            return self.envelope_3d
        return SafetyEnvelope3D(
            rx_base_m=max(0.8, keepout_r),
            ry_base_m=max(0.8, keepout_r),
            rz_up_m=0.6,
            rz_down_m=1.0,
            max_brake_decel_mps2=2.5,
            latency_s=0.15,
        )

    def _eval_orb_point(
        self,
        px: float,
        py: float,
        pz: float,
        keepout_r: float,
        *,
        heading_xy: tuple[float, float] | None = None,
    ) -> tuple[list[str], float | None, float, tuple[float, float]]:
        touching: list[str] = []
        best_d = float("inf")
        max_pen = 0.0
        push_x = 0.0
        push_y = 0.0

        for cz in self._cached_zones:
            # Physical obstacles only block below their height (or global obstacle_height_m); no-fly columns block all altitudes
            eff_h = cz.height_m if cz.height_m is not None else self.obstacle_height_m
            if (not cz.keepout_column) and pz > eff_h:
                continue
            if (
                px < cz.min_x - keepout_r
                or px > cz.max_x + keepout_r
                or py < cz.min_y - keepout_r
                or py > cz.max_y + keepout_r
            ):
                continue

            edge_d, cx, cy = self._distance_to_poly_enu(px, py, cz.poly_enu)
            is_inside = self._point_in_poly_enu(px, py, cz.poly_enu)
            eff_d = -edge_d if is_inside else edge_d

            if eff_d < best_d:
                best_d = eff_d

            if eff_d <= keepout_r:
                touching.append(cz.feature_id)
                pen = max(0.0, keepout_r - eff_d)
                if pen > max_pen:
                    max_pen = pen

                away_x = (cx - px) if is_inside else (px - cx)
                away_y = (cy - py) if is_inside else (py - cy)
                norm = math.hypot(away_x, away_y)
                if norm > 1e-6:
                    w = pen + 0.5
                    push_x += (away_x / norm) * w
                    push_y += (away_y / norm) * w

        # Also evaluate class-agnostic 3D XYZ safety envelope against LocalObstacleMap3D (exact poles/points/boxes)
        if self.obstacle_map_3d is not None and len(self.obstacle_map_3d) > 0:
            env = self._active_envelope_3d(keepout_r)
            hx, hy = heading_xy if heading_xy is not None else self._last_heading_xy
            if math.hypot(hx, hy) <= 1e-6:
                hx, hy = 1.0, 0.0
            hits3, _, surf3, pen3, esc3, _ = self.obstacle_map_3d.evaluate_point(
                (px, py, pz), env, heading_xy=(hx, hy), speed_mps=self.cruise_speed_mps
            )
            if surf3 is not None and surf3 < best_d:
                best_d = surf3
            if hits3:
                for h in hits3:
                    if h not in touching:
                        touching.append(h)
                if pen3 > max_pen:
                    max_pen = pen3
                push_x += esc3[0] * (pen3 + 0.5)
                push_y += esc3[1] * (pen3 + 0.5)

        p_norm = math.hypot(push_x, push_y)
        esc_vec = (push_x / p_norm, push_y / p_norm) if p_norm > 1e-6 else (0.0, 0.0)
        return touching, (None if math.isinf(best_d) else best_d), max_pen, esc_vec

    def _ray_hits(
        self,
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        keepout_r: float,
        sample_step_m: float = 0.25,
    ) -> list[str]:
        """Return unique obstacle IDs touched along segment a -> b (0.25 m step prevents thin-pole tunneling)."""
        dist = math.dist(a, b)
        steps = max(2, int(math.ceil(dist / max(0.15, sample_step_m))))
        seen: list[str] = []
        for i in range(1, steps + 1):
            t = i / steps
            px = a[0] + (b[0] - a[0]) * t
            py = a[1] + (b[1] - a[1]) * t
            pz = a[2] + (b[2] - a[2]) * t
            hits, _, _, _ = self._eval_orb_point(px, py, pz, keepout_r)
            for h in hits:
                if h not in seen:
                    seen.append(h)
        return seen

    def _ray_clear(
        self,
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        keepout_r: float,
    ) -> bool:
        ray_keepout = keepout_r + 0.10
        dist = math.dist(a, b)
        seg_hx, seg_hy = b[0] - a[0], b[1] - a[1]
        seg_h = (seg_hx, seg_hy) if math.hypot(seg_hx, seg_hy) > 1e-6 else None
        step = 0.25 if (self.obstacle_map_3d is not None and len(self.obstacle_map_3d) > 0) else 0.5
        steps = max(2, int(math.ceil(dist / step)))
        for i in range(1, steps + 1):
            t = i / steps
            px = a[0] + (b[0] - a[0]) * t
            py = a[1] + (b[1] - a[1]) * t
            pz = a[2] + (b[2] - a[2]) * t
            hits, _, _, _ = self._eval_orb_point(px, py, pz, ray_keepout, heading_xy=seg_h)
            if hits:
                return False
        return True

    def _find_rejoin_on_nominal(
        self,
        pos: tuple[float, float, float],
        seg_a: tuple[float, float, float],
        seg_b: tuple[float, float, float],
        keepout_r: float,
    ) -> tuple[float, float, float] | None:
        _, _, _, t_proj = self._point_to_segment_closest_2d(
            pos[0], pos[1], seg_a[0], seg_a[1], seg_b[0], seg_b[1]
        )
        seg_len = math.hypot(seg_b[0] - seg_a[0], seg_b[1] - seg_a[1])
        if seg_len <= 1e-6:
            return None

        ahead_m = max(self.lookahead_m * 2.0, keepout_r * 3.0)
        t_ahead = min(1.0, t_proj + ahead_m / seg_len)
        for frac in (1.0, 0.85, 0.7, 0.55, 0.4, 0.25):
            t_cand = min(1.0, max(t_proj, t_proj + (t_ahead - t_proj) * frac))
            rx = seg_a[0] + (seg_b[0] - seg_a[0]) * t_cand
            ry = seg_a[1] + (seg_b[1] - seg_a[1]) * t_cand
            rz = seg_a[2] + (seg_b[2] - seg_a[2]) * t_cand
            cand_pt = (rx, ry, rz)
            hits_end, _, _, _ = self._eval_orb_point(rx, ry, rz, keepout_r + 0.15)
            if hits_end:
                continue
            if self._ray_clear(pos, cand_pt, keepout_r):
                return cand_pt
        return None

    def _find_mid_nominal_anchor(
        self,
        pos: tuple[float, float, float],
        seg_a: tuple[float, float, float],
        seg_b: tuple[float, float, float],
        keepout_r: float,
    ) -> tuple[float, float, float] | None:
        """Ray-checked fallback rejoin point (never lures drone back through obstacles)."""
        _, _, _, t_proj = self._point_to_segment_closest_2d(
            pos[0], pos[1], seg_a[0], seg_a[1], seg_b[0], seg_b[1]
        )
        t_mid = min(1.0, max(t_proj + 0.05, 0.65))
        mx = seg_a[0] + (seg_b[0] - seg_a[0]) * t_mid
        my = seg_a[1] + (seg_b[1] - seg_a[1]) * t_mid
        mz = seg_a[2] + (seg_b[2] - seg_a[2]) * t_mid
        cand = (mx, my, mz)
        hits, _, _, _ = self._eval_orb_point(mx, my, mz, keepout_r + 0.15)
        if not hits and self._ray_clear(pos, cand, keepout_r):
            return cand
        return None

    def scan_orb(self, pos_enu: tuple[float, float, float]) -> LidarOrbState:
        keepout_r = self.orb_radius_m + self.safety_margin_m
        touching, min_d, max_pen, esc_vec = self._eval_orb_point(
            pos_enu[0], pos_enu[1], pos_enu[2], keepout_r
        )
        state = LidarOrbState(
            orb_radius_m=self.orb_radius_m,
            min_distance_m=min_d,
            touching_zone_ids=touching,
            max_penetration_m=max_pen,
            escape_vec_xy=esc_vec,
        )
        self.last_orb_state = state
        return state

    @staticmethod
    def _move_toward(
        pos: tuple[float, float, float],
        goal: tuple[float, float, float],
        max_dist: float,
    ) -> tuple[float, float, float]:
        dx = goal[0] - pos[0]
        dy = goal[1] - pos[1]
        dz = goal[2] - pos[2]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist <= max_dist or dist <= 1e-9:
            return goal
        scale = max_dist / dist
        return (pos[0] + dx * scale, pos[1] + dy * scale, pos[2] + dz * scale)

    # ------------------------------------------------------------------ #
    # Bounded Local 2D C-Space A* Planner (Pure Python Stdlib)
    # ------------------------------------------------------------------ #
    def _smooth_path(
        self,
        raw_pts: list[tuple[float, float, float]],
        keepout_r: float,
    ) -> list[tuple[float, float, float]]:
        """Greedy line-of-sight string-pulling to remove grid staircase zig-zags."""
        if len(raw_pts) <= 2:
            return list(raw_pts)
        smoothed = [raw_pts[0]]
        idx = 0
        n = len(raw_pts)
        while idx < n - 1:
            farthest = idx + 1
            for cand in range(n - 1, idx + 1, -1):
                if self._ray_clear(raw_pts[idx], raw_pts[cand], keepout_r):
                    farthest = cand
                    break
            smoothed.append(raw_pts[farthest])
            idx = farthest
        return smoothed

    def _plan_local_astar(
        self,
        pos: tuple[float, float, float],
        goal: tuple[float, float, float],
        seg_a: tuple[float, float, float],
        keepout_r: float,
        *,
        pad_m: float = 20.0,
        max_expansions: int = 5000,
    ) -> tuple[list[tuple[float, float, float]] | None, str, list[str]]:
        """
        Compute a collision-free 2D C-space detour around arbitrary clusters of
        small or large obstacles using lazy-evaluated 8-connected A* (`heapq`).
        Returns `(smoothed_waypoints, side_label, blocking_zone_ids)`.
        """
        z_plane = pos[2]
        min_x = min(pos[0], goal[0]) - pad_m
        max_x = max(pos[0], goal[0]) + pad_m
        min_y = min(pos[1], goal[1]) - pad_m
        max_y = max(pos[1], goal[1]) + pad_m

        # Expand window gently to enclose nearby blocking obstacles without blowing up grid size
        local_zones: list[_CachedZonePoly] = []
        for cz in self._cached_zones:
            if (not cz.keepout_column) and z_plane > self.obstacle_height_m:
                continue
            if (
                cz.max_x + keepout_r < min_x
                or cz.min_x - keepout_r > max_x
                or cz.max_y + keepout_r < min_y
                or cz.min_y - keepout_r > max_y
            ):
                continue
            local_zones.append(cz)

        if local_zones:
            z_min_x = min(cz.min_x for cz in local_zones) - keepout_r - 4.0
            z_max_x = max(cz.max_x for cz in local_zones) + keepout_r + 4.0
            z_min_y = min(cz.min_y for cz in local_zones) - keepout_r - 4.0
            z_max_y = max(cz.max_y for cz in local_zones) + keepout_r + 4.0
            cap_pad = pad_m * 1.75
            min_x = max(min(pos[0], goal[0]) - cap_pad, min(min_x, z_min_x))
            max_x = min(max(pos[0], goal[0]) + cap_pad, max(max_x, z_max_x))
            min_y = max(min(pos[1], goal[1]) - cap_pad, min(min_y, z_min_y))
            max_y = min(max(pos[1], goal[1]) + cap_pad, max(max_y, z_max_y))

        span_x = max(4.0, max_x - min_x)
        span_y = max(4.0, max_y - min_y)
        res = max(float(self.grid_res_m), span_x / 92.0, span_y / 92.0)
        nx = max(4, int(math.ceil(span_x / res)) + 1)
        ny = max(4, int(math.ceil(span_y / res)) + 1)

        def to_cell(wx: float, wy: float) -> tuple[int, int]:
            ix = max(0, min(nx - 1, int(round((wx - min_x) / res))))
            iy = max(0, min(ny - 1, int(round((wy - min_y) / res))))
            return ix, iy

        def to_world(ix: int, iy: int) -> tuple[float, float]:
            return (min_x + ix * res, min_y + iy * res)

        # Lazy cell occupancy evaluation against local_zones AND exact 3D LocalObstacleMap3D
        occ_cache: dict[tuple[int, int], bool] = {}
        eff_r = keepout_r + 0.08
        has_3d = self.obstacle_map_3d is not None and len(self.obstacle_map_3d) > 0
        env_3d = self._active_envelope_3d(keepout_r) if has_3d else None
        hx, hy = self._last_heading_xy
        if math.hypot(hx, hy) <= 1e-6:
            hx, hy = 1.0, 0.0

        def is_blocked(cell: tuple[int, int]) -> bool:
            cached = occ_cache.get(cell)
            if cached is not None:
                return cached
            wx, wy = to_world(cell[0], cell[1])
            blocked = False
            for cz in local_zones:
                if (
                    wx < cz.min_x - eff_r
                    or wx > cz.max_x + eff_r
                    or wy < cz.min_y - eff_r
                    or wy > cz.max_y + eff_r
                ):
                    continue
                if self._point_in_poly_enu(wx, wy, cz.poly_enu):
                    blocked = True
                    break
                edge_d, _, _ = self._distance_to_poly_enu(wx, wy, cz.poly_enu)
                if edge_d <= eff_r:
                    blocked = True
                    break
            if (not blocked) and has_3d and env_3d is not None and self.obstacle_map_3d is not None:
                hits3, _, _, _, _, _ = self.obstacle_map_3d.evaluate_point(
                    (wx, wy, z_plane), env_3d, heading_xy=(hx, hy), speed_mps=self.cruise_speed_mps
                )
                if hits3:
                    blocked = True
            occ_cache[cell] = blocked
            return blocked

        def nearest_free_cell(origin: tuple[int, int], max_ring: int) -> tuple[int, int] | None:
            if not is_blocked(origin):
                return origin
            ox, oy = origin
            best_c: tuple[int, int] | None = None
            best_d2 = float("inf")
            for ring in range(1, max_ring + 1):
                for dx in range(-ring, ring + 1):
                    for dy in (-ring, ring) if abs(dx) < ring else range(-ring, ring + 1):
                        cx, cy = ox + dx, oy + dy
                        if 0 <= cx < nx and 0 <= cy < ny and not is_blocked((cx, cy)):
                            d2 = dx * dx + dy * dy
                            if d2 < best_d2:
                                best_d2 = d2
                                best_c = (cx, cy)
                if best_c is not None:
                    return best_c
            return None

        start_raw = to_cell(pos[0], pos[1])
        goal_raw = to_cell(goal[0], goal[1])
        start_c = nearest_free_cell(start_raw, max_ring=max(6, int(math.ceil((keepout_r + 3.0) / res))))
        goal_c = nearest_free_cell(goal_raw, max_ring=max(8, int(math.ceil((keepout_r + 5.0) / res))))

        blocking_ids = self._ray_hits(pos, goal, keepout_r)
        if not blocking_ids:
            blocking_ids = [cz.feature_id for cz in local_zones[:6]]

        if start_c is None or goal_c is None:
            return None, ("LEFT" if self.side_preference >= 0 else "RIGHT"), blocking_ids

        # Segment direction for gentle cross-track + preferred-side tie-breaking
        svx = goal[0] - seg_a[0]
        svy = goal[1] - seg_a[1]
        slen = math.hypot(svx, svy)
        if slen > 1e-6:
            sux, suy = svx / slen, svy / slen
        else:
            sux, suy = 1.0, 0.0

        def heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
            dx = abs(a[0] - b[0])
            dy = abs(a[1] - b[1])
            return (dx + dy) + (1.4142135623730951 - 2.0) * min(dx, dy)

        neighbors = (
            (1, 0, 1.0),
            (-1, 0, 1.0),
            (0, 1, 1.0),
            (0, -1, 1.0),
            (1, 1, 1.4142135623730951),
            (1, -1, 1.4142135623730951),
            (-1, 1, 1.4142135623730951),
            (-1, -1, 1.4142135623730951),
        )

        open_heap: list[tuple[float, int, tuple[int, int]]] = []
        counter = 0
        heapq.heappush(open_heap, (heuristic(start_c, goal_c), counter, start_c))
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {start_c: 0.0}
        closed: set[tuple[int, int]] = set()
        expansions = 0
        found = False

        while open_heap and expansions < max_expansions:
            _, _, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            closed.add(cur)
            expansions += 1

            if cur == goal_c:
                found = True
                break

            cx, cy = cur
            cur_g = g_score[cur]
            for dx, dy, step_cost in neighbors:
                nx_i, ny_i = cx + dx, cy + dy
                if not (0 <= nx_i < nx and 0 <= ny_i < ny):
                    continue
                nxt = (nx_i, ny_i)
                if nxt in closed or is_blocked(nxt):
                    continue
                # Prevent cutting across obstacle corners diagonally
                if dx != 0 and dy != 0:
                    if is_blocked((cx + dx, cy)) or is_blocked((cx, cy + dy)):
                        continue

                # Gentle cross-track tie-breaker keeps detours smooth and respects side preference
                wx, wy = to_world(nx_i, ny_i)
                cross = (wx - seg_a[0]) * suy - (wy - seg_a[1]) * sux
                side_pen = 0.015 if (cross * self.side_preference < 0.0) else 0.0
                cand_g = cur_g + step_cost + side_pen
                if cand_g < g_score.get(nxt, float("inf")):
                    g_score[nxt] = cand_g
                    came_from[nxt] = cur
                    counter += 1
                    f_val = cand_g + heuristic(nxt, goal_c)
                    heapq.heappush(open_heap, (f_val, counter, nxt))

        if not found:
            return None, ("LEFT" if self.side_preference >= 0 else "RIGHT"), blocking_ids

        # Reconstruct grid path
        cell_path = [goal_c]
        cur = goal_c
        while cur in came_from:
            cur = came_from[cur]
            cell_path.append(cur)
        cell_path.reverse()

        world_pts: list[tuple[float, float, float]] = [pos]
        for cell in cell_path:
            wx, wy = to_world(cell[0], cell[1])
            if math.hypot(wx - world_pts[-1][0], wy - world_pts[-1][1]) > 0.2:
                world_pts.append((wx, wy, z_plane))
        if math.hypot(goal[0] - world_pts[-1][0], goal[1] - world_pts[-1][1]) > 0.2:
            if self._ray_clear(world_pts[-1], goal, keepout_r):
                world_pts.append(goal)

        smoothed = self._smooth_path(world_pts, keepout_r)
        # Drop current pos from the front so _planned_wps contains upcoming targets
        wps = smoothed[1:] if len(smoothed) > 1 else [goal]

        # Classify overall detour side relative to seg_a -> goal
        signed_offsets = [((w[0] - seg_a[0]) * suy - (w[1] - seg_a[1]) * sux) for w in wps]
        avg_off = (sum(signed_offsets) / len(signed_offsets)) if signed_offsets else 0.0
        side_label = "LEFT" if avg_off <= 0.0 else "RIGHT"
        return wps, side_label, blocking_ids

    def _is_sealed_by_keepout_column(
        self, pos: tuple[float, float, float], goal: tuple[float, float, float], keepout_r: float
    ) -> bool:
        """Check whether blocking zones/3D obstacles include an impassable vertical no-fly column or unbounded tall pole."""
        hit_ids = set(self._ray_hits(pos, goal, keepout_r))
        if not hit_ids:
            # Also check zones surrounding the drone within 2 * keepout_r
            for cz in self._cached_zones:
                if (
                    pos[0] >= cz.min_x - keepout_r * 2.0
                    and pos[0] <= cz.max_x + keepout_r * 2.0
                    and pos[1] >= cz.min_y - keepout_r * 2.0
                    and pos[1] <= cz.max_y + keepout_r * 2.0
                ):
                    hit_ids.add(cz.feature_id)
        for cz in self._cached_zones:
            if cz.feature_id in hit_ids and cz.keepout_column:
                return True
        if self.obstacle_map_3d is not None:
            env = self._active_envelope_3d(keepout_r)
            for obs in self.obstacle_map_3d.all_obstacles():
                if obs.obstacle_id in hit_ids:
                    if obs.top_unknown:
                        return True
                    if obs.z_max + env.rz_down_m + self.overpass_margin_m > self.max_overpass_alt_m:
                        return True
        return False

    def _required_overpass_alt_m(
        self, pos: tuple[float, float, float], goal: tuple[float, float, float], keepout_r: float
    ) -> float:
        """Compute minimum safe overpass altitude above finite physical blocking obstacles."""
        overpass_z = self.obstacle_height_m + self.overpass_margin_m
        hit_ids = set(self._ray_hits(pos, goal, keepout_r))
        for cz in self._cached_zones:
            if cz.feature_id in hit_ids and cz.height_m is not None:
                overpass_z = max(overpass_z, cz.height_m + self.overpass_margin_m)
        if self.obstacle_map_3d is not None:
            env = self._active_envelope_3d(keepout_r)
            for obs in self.obstacle_map_3d.all_obstacles():
                if obs.obstacle_id in hit_ids and not obs.top_unknown:
                    overpass_z = max(overpass_z, obs.z_max + env.rz_down_m + self.overpass_margin_m)
        return overpass_z

    def _get_ml_risk_model(self) -> PureJsonRiskGBDT | None:
        if not self.use_ml_risk_scorer:
            return None
        if not self._ml_risk_loaded:
            self._ml_risk_model = load_avoidance_risk_model(self.ml_risk_model_path)
            self._ml_risk_loaded = True
        return self._ml_risk_model

    def extract_maneuver_features(
        self,
        *,
        pos: tuple[float, float, float],
        end_pt: tuple[float, float, float],
        nominal_target: tuple[float, float, float],
        look_d: float,
        speed_mps: float,
        yaw_off_deg: float,
        pitch_off_deg: float,
        ang_diff_rad: float,
        min_aniso_mid: float,
        min_aniso_end: float,
        near_top_unknown: bool,
        nearby_count: int,
    ) -> list[float]:
        """Extract the 10 local-body geometric/kinematic features for `PureJsonRiskGBDT`."""
        goal_prog = (math.dist(pos, nominal_target) - math.dist(end_pt, nominal_target)) / max(look_d, 0.1)
        return [
            float(speed_mps),
            float(min(4.0, min_aniso_mid)),
            float(min(4.0, min_aniso_end)),
            float(goal_prog),
            abs(math.radians(float(yaw_off_deg))),
            abs(math.radians(float(pitch_off_deg))),
            float(ang_diff_rad),
            abs(float(end_pt[2]) - float(nominal_target[2])),
            1.0 if near_top_unknown else 0.0,
            float(min(25, nearby_count)),
        ]

    def plan_3d_rollout_step(
        self,
        pos: tuple[float, float, float],
        nominal_target: tuple[float, float, float],
        step_m: float,
        *,
        speed_mps: float | None = None,
    ) -> tuple[tuple[float, float, float], str]:
        """
        Coupled 3D BendyRuler++ sidestep-first trajectory rollout against `SafetyEnvelope3D`
        and `LocalObstacleMap3D`. Evaluates horizontal fan (`0°, ±15°..±90°`) + coupled 3D
        diagonal climb/descend primitives + emergency hover brake, enforcing a heavy vertical
        penalty (`tall_pole_vertical_penalty`) so tall thin poles trigger clean horizontal
        sidesteps rather than climbing endlessly.

        Hard Safety Shield invariant: every candidate MUST pass altitude bounds and
        `_ray_clear()` BEFORE the optional `PureJsonRiskGBDT` model scores it.
        """
        keepout_r = self.orb_radius_m + self.safety_margin_m
        env = self._active_envelope_3d(keepout_r)
        spd = self.cruise_speed_mps if speed_mps is None else float(speed_mps)
        look_d = max(step_m * 2.5, min(self.lookahead_m, math.dist(pos, nominal_target)))
        gx, gy = nominal_target[0] - pos[0], nominal_target[1] - pos[1]
        base_ang = math.atan2(gy, gx) if math.hypot(gx, gy) > 1e-6 else 0.0
        prev_hx, prev_hy = self._last_heading_xy
        has_prev_h = math.hypot(prev_hx, prev_hy) > 1e-6
        prev_ang = math.atan2(prev_hy, prev_hx) if has_prev_h else base_ang

        ml_risk = self._get_ml_risk_model()
        nearby_obs = (
            self.obstacle_map_3d.query_nearby(pos, look_d + 2.0)
            if (self.obstacle_map_3d is not None and len(self.obstacle_map_3d) > 0)
            else []
        )
        nearby_count = len(nearby_obs)
        near_top_unknown = any(bool(o.top_unknown) for o in nearby_obs)

        # Candidate directions: (yaw_offset_deg, pitch_offset_deg, label)
        candidates: list[tuple[float, float, str]] = [
            (0.0, 0.0, "ROLLOUT_FWD"),
            (15.0, 0.0, "ROLLOUT_SIDESTEP_LEFT"),
            (-15.0, 0.0, "ROLLOUT_SIDESTEP_RIGHT"),
            (30.0, 0.0, "ROLLOUT_SIDESTEP_LEFT"),
            (-30.0, 0.0, "ROLLOUT_SIDESTEP_RIGHT"),
            (50.0, 0.0, "ROLLOUT_SIDESTEP_LEFT"),
            (-50.0, 0.0, "ROLLOUT_SIDESTEP_RIGHT"),
            (70.0, 0.0, "ROLLOUT_SIDESTEP_LEFT"),
            (-70.0, 0.0, "ROLLOUT_SIDESTEP_RIGHT"),
            (90.0, 0.0, "ROLLOUT_SIDESTEP_LEFT"),
            (-90.0, 0.0, "ROLLOUT_SIDESTEP_RIGHT"),
            (0.0, 15.0, "ROLLOUT_CLIMB"),
            (30.0, 15.0, "ROLLOUT_3D_CLIMB_LEFT"),
            (-30.0, 15.0, "ROLLOUT_3D_CLIMB_RIGHT"),
            (0.0, -15.0, "ROLLOUT_DESCEND"),
            (30.0, -15.0, "ROLLOUT_3D_DESC_LEFT"),
            (-30.0, -15.0, "ROLLOUT_3D_DESC_RIGHT"),
        ]

        best_score = float("inf")
        best_next: tuple[float, float, float] | None = None
        best_label = "HOVER_BRAKE"

        for yaw_off_deg, pitch_off_deg, lbl in candidates:
            ang = base_ang + math.radians(yaw_off_deg)
            p_rad = math.radians(pitch_off_deg)
            cos_p = math.cos(p_rad)
            dx_u = math.cos(ang) * cos_p
            dy_u = math.sin(ang) * cos_p
            dz_u = math.sin(p_rad)

            end_pt = (
                pos[0] + dx_u * look_d,
                pos[1] + dy_u * look_d,
                pos[2] + dz_u * look_d,
            )
            # Hard Safety Shield: altitude floor/ceiling + deterministic 3D ray clearance
            if end_pt[2] < self.min_alt_m or end_pt[2] > self.max_overpass_alt_m:
                continue

            if not self._ray_clear(pos, end_pt, keepout_r):
                continue

            # Soft-field clearance cost along the rollout
            soft_cost = 0.0
            min_a_mid = 4.0
            min_a_end = 4.0
            if self.obstacle_map_3d is not None and len(self.obstacle_map_3d) > 0:
                mid_pt = (
                    0.5 * (pos[0] + end_pt[0]),
                    0.5 * (pos[1] + end_pt[1]),
                    0.5 * (pos[2] + end_pt[2]),
                )
                _, a_mid, _, _, _, _ = self.obstacle_map_3d.evaluate_point(
                    mid_pt, env, heading_xy=(dx_u, dy_u), speed_mps=spd
                )
                _, a_end, _, _, _, _ = self.obstacle_map_3d.evaluate_point(
                    end_pt, env, heading_xy=(dx_u, dy_u), speed_mps=spd
                )
                if a_mid is not None:
                    min_a_mid = float(a_mid)
                    if a_mid < env.soft_factor:
                        soft_cost += (env.soft_factor - a_mid) ** 2 * 4.0
                if a_end is not None:
                    min_a_end = float(a_end)
                    if a_end < env.soft_factor:
                        soft_cost += (env.soft_factor - a_end) ** 2 * 4.0

            goal_dist = math.dist(end_pt, nominal_target)
            dz_pen = abs(end_pt[2] - nominal_target[2]) * float(self.tall_pole_vertical_penalty)
            # Directional hysteresis (BendyRuler style): penalize sudden flips across heading
            ang_diff = abs(((ang - prev_ang + math.pi) % (2.0 * math.pi)) - math.pi)
            hyst_pen = 0.65 * ang_diff if has_prev_h else 0.0
            side_pen = 0.25 if (yaw_off_deg * self.side_preference < 0.0) else 0.0

            ml_pen = 0.0
            if ml_risk is not None and self.ml_risk_weight > 0.0:
                feats = self.extract_maneuver_features(
                    pos=pos,
                    end_pt=end_pt,
                    nominal_target=nominal_target,
                    look_d=look_d,
                    speed_mps=spd,
                    yaw_off_deg=yaw_off_deg,
                    pitch_off_deg=pitch_off_deg,
                    ang_diff_rad=ang_diff if has_prev_h else 0.0,
                    min_aniso_mid=min_a_mid,
                    min_aniso_end=min_a_end,
                    near_top_unknown=near_top_unknown,
                    nearby_count=nearby_count,
                )
                safe_p = ml_risk.predict_safe_prob(feats)
                ml_pen = float(self.ml_risk_weight) * (1.0 - safe_p)

            score = goal_dist + soft_cost + dz_pen + hyst_pen + side_pen + ml_pen
            if score < best_score:
                best_score = score
                best_next = self._move_toward(pos, end_pt, step_m)
                best_label = lbl

        if best_next is None:
            return pos, "HOVER_BRAKE"
        return best_next, best_label

    def _is_stuck_or_orbiting(self, pos: tuple[float, float, float], target: tuple[float, float, float], step_m: float) -> bool:
        if len(self._recent_positions) < self._recent_positions.maxlen:
            return False
        if math.hypot(target[0] - pos[0], target[1] - pos[1]) <= max(step_m * 2.0, 2.0):
            return False
        old_x, old_y = self._recent_positions[0]
        net_disp = math.hypot(pos[0] - old_x, pos[1] - old_y)
        return net_disp < max(self.stuck_min_progress_m, step_m * 1.5)

    def _record_plan_time(self, t0: float) -> float:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_plan_ms = elapsed_ms
        self.total_plan_ms += elapsed_ms
        if elapsed_ms > self.max_plan_ms:
            self.max_plan_ms = elapsed_ms
        return elapsed_ms

    def _advance_heading(self, pos: tuple[float, float, float], nxt: tuple[float, float, float]) -> None:
        self._prev_pos = pos
        self._recent_positions.append((nxt[0], nxt[1]))
        dx, dy = nxt[0] - pos[0], nxt[1] - pos[1]
        norm = math.hypot(dx, dy)
        if norm > 1e-6:
            self._last_heading_xy = (dx / norm, dy / norm)

    def plan_step(
        self,
        pos: tuple[float, float, float],
        nominal_target: tuple[float, float, float],
        step_m: float,
        seg_start: tuple[float, float, float] | None = None,
    ) -> tuple[tuple[float, float, float], str, DetourRecord | None, LidarOrbState]:
        t0 = time.perf_counter()
        orb_state = self.scan_orb(pos)
        keepout_r = self.orb_radius_m + self.safety_margin_m
        triggered: DetourRecord | None = None

        target_changed = (
            self._planned_for_target is None
            or math.dist(self._planned_for_target, nominal_target) > 1e-6
        )
        seg_changed = (
            seg_start is not None
            and (
                self._active_seg_start is None
                or math.dist(self._active_seg_start, seg_start) > 1e-6
            )
        )
        if target_changed or seg_changed:
            self._reset_detour_state()
            self._planned_for_target = nominal_target
            self._active_seg_start = seg_start if seg_start is not None else pos

        seg_a = self._active_seg_start if self._active_seg_start is not None else pos
        next_wp = nominal_target

        # -------------------------------------------------------------- #
        # Mode 1: Active 3D Vertical Overpass (for sealed physical walls)
        # -------------------------------------------------------------- #
        if self._overpass_active:
            nominal_z = next_wp[2]
            ground_hits_here, _, _, _ = self._eval_orb_point(pos[0], pos[1], nominal_z, keepout_r + 0.5)
            can_descend = (not ground_hits_here) and self._ray_clear(
                (pos[0], pos[1], nominal_z), next_wp, keepout_r
            )
            if can_descend:
                if pos[2] > nominal_z + 0.15:
                    desc_z = max(nominal_z, pos[2] - step_m)
                    nxt = (pos[0], pos[1], desc_z)
                    self._advance_heading(pos, nxt)
                    self._record_plan_time(t0)
                    return nxt, "VERTICAL_OVERPASS", None, self.scan_orb(nxt)
                self._overpass_active = False
            elif pos[2] < self._overpass_alt_m - 0.15:
                # Climb straight up until safely above obstacle_height_m + margin
                climb_z = min(self._overpass_alt_m, pos[2] + step_m)
                nxt = (pos[0], pos[1], climb_z)
                self._advance_heading(pos, nxt)
                self._record_plan_time(t0)
                return nxt, "VERTICAL_OVERPASS", None, self.scan_orb(nxt)
            else:
                high_goal = (next_wp[0], next_wp[1], self._overpass_alt_m)
                nxt = self._move_toward(pos, high_goal, step_m)
                self._advance_heading(pos, nxt)
                self._record_plan_time(t0)
                return nxt, "VERTICAL_OVERPASS", None, self.scan_orb(nxt)

        # -------------------------------------------------------------- #
        # Mode 2: Cleanly Blocked by No-Fly Column (Hold — never spin!)
        # -------------------------------------------------------------- #
        if self._blocked_no_fly:
            self._record_plan_time(t0)
            return pos, "BLOCKED_NO_FLY", None, orb_state

        # Pop reached planned waypoints
        while self._planned_wps and math.hypot(
            self._planned_wps[0][0] - pos[0], self._planned_wps[0][1] - pos[1]
        ) <= max(step_m * 0.85, 0.6):
            self._planned_wps.pop(0)

        # Early safe rejoin if we have a completely clear ray to nominal_target
        if self._in_detour and not orb_state.is_touching and self._ray_clear(pos, next_wp, keepout_r):
            self._planned_wps.clear()
            self._in_detour = False
            self._detour_steps = 0
            self.active_detour = None

        # Detect whether we need a new A* detour plan:
        # 1) LiDAR orb touching, OR
        # 2) Nominal straight-ahead lookahead ray hits an obstacle while not on a valid detour, OR
        # 3) Orbit / stuck detector tripped
        lookahead_pt = self._move_toward(pos, next_wp, min(self.lookahead_m, math.dist(pos, next_wp)))
        ahead_blocked = (not self._in_detour) and (not self._ray_clear(pos, lookahead_pt, keepout_r))
        stuck = self._is_stuck_or_orbiting(pos, next_wp, step_m)

        need_replan = (
            orb_state.is_touching and not self._planned_wps
        ) or ahead_blocked or stuck or (self._in_detour and not self._planned_wps)

        if need_replan:
            # Respect scan_interval_steps brief hold only on initial fresh contact
            if orb_state.is_touching and not self._in_detour and self._scan_accum_steps < max(1, self.scan_interval_steps) - 1:
                self._scan_accum_steps += 1
                for h in orb_state.touching_zone_ids:
                    if h not in self._pending_scan_hits:
                        self._pending_scan_hits.append(h)
                self._record_plan_time(t0)
                return pos, "LIDAR_SCAN_HOLD", None, orb_state

            pad_first = 45.0 if stuck else 22.0
            wps, side_label, blocking_ids = self._plan_local_astar(
                pos, next_wp, seg_a, keepout_r, pad_m=pad_first
            )
            if wps is None and pad_first < 45.0:
                wps, side_label, blocking_ids = self._plan_local_astar(
                    pos, next_wp, seg_a, keepout_r, pad_m=50.0, max_expansions=9000
                )

            if wps is not None:
                self._planned_wps = list(wps)
                self._in_detour = True
                self._detour_steps = 0
                self._scan_accum_steps = 0
                self._pending_scan_hits.clear()
                self._active_side_label = side_label
                self._recent_positions.clear()

                elapsed_ms = self._record_plan_time(t0)
                rec = DetourRecord(
                    obstacle_ids=blocking_ids or list(orb_state.touching_zone_ids),
                    detour_waypoints=list(wps),
                    rejoin_point=wps[-1],
                    side=side_label,
                    reason=f"A* C-space {side_label} detour ({len(wps)} wps, {elapsed_ms:.1f}ms)",
                    extensions=1 if stuck else 0,
                    plan_time_ms=elapsed_ms,
                )
                self.active_detour = rec
                self.detour_history.append(rec)
                triggered = rec
            else:
                # 2D horizontal space is completely sealed -> check no-fly / unbounded pole vs physical overpass
                sealed_no_fly = self._is_sealed_by_keepout_column(pos, next_wp, keepout_r)
                overpass_z = self._required_overpass_alt_m(pos, next_wp, keepout_r)
                if (not sealed_no_fly) and (overpass_z <= self.max_overpass_alt_m):
                    self._overpass_active = True
                    self._overpass_alt_m = max(overpass_z, pos[2] + 1.0)
                    self._planned_wps.clear()
                    self._in_detour = False
                    elapsed_ms = self._record_plan_time(t0)
                    rec = DetourRecord(
                        obstacle_ids=blocking_ids,
                        detour_waypoints=[(pos[0], pos[1], self._overpass_alt_m), (next_wp[0], next_wp[1], self._overpass_alt_m)],
                        rejoin_point=next_wp,
                        side="OVERPASS",
                        reason=f"2D corridor sealed by physical obstacles; climbing to {self._overpass_alt_m:.1f}m AGL",
                        extensions=1,
                        plan_time_ms=elapsed_ms,
                    )
                    self.active_detour = rec
                    self.detour_history.append(rec)
                    nxt = (pos[0], pos[1], min(self._overpass_alt_m, pos[2] + step_m))
                    self._advance_heading(pos, nxt)
                    return nxt, "VERTICAL_OVERPASS", rec, self.scan_orb(nxt)

                # Sealed by restricted no-fly zone -> hold honestly, never spin in place
                self._blocked_no_fly = True
                elapsed_ms = self._record_plan_time(t0)
                rec = DetourRecord(
                    obstacle_ids=blocking_ids,
                    detour_waypoints=[pos],
                    rejoin_point=pos,
                    side="BLOCKED",
                    reason="2D corridor completely sealed by restricted no-fly zone; holding safely",
                    extensions=0,
                    plan_time_ms=elapsed_ms,
                )
                self.active_detour = rec
                self.detour_history.append(rec)
                return pos, "BLOCKED_NO_FLY", rec, orb_state

        # -------------------------------------------------------------- #
        # Mode 3: Follow Planned A* Smoothed Detour Waypoints
        # -------------------------------------------------------------- #
        if self._in_detour and self._planned_wps:
            self._detour_steps += 1
            wp_goal = self._planned_wps[0]
            nxt = self._move_toward(pos, wp_goal, step_m)
            self._advance_heading(pos, nxt)
            self._record_plan_time(t0)
            return nxt, f"ASTAR_BYPASS_{self._active_side_label}", triggered, self.scan_orb(nxt)

        # -------------------------------------------------------------- #
        # Mode 4: Clear Nominal Flight
        # -------------------------------------------------------------- #
        self._scan_accum_steps = 0
        self._pending_scan_hits.clear()
        nxt = self._move_toward(pos, next_wp, step_m)
        self._advance_heading(pos, nxt)
        self._record_plan_time(t0)
        return nxt, "NOMINAL", triggered, self.scan_orb(nxt)
