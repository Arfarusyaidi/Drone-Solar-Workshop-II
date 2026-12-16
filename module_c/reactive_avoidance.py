from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path


def _ensure_module_c_on_syspath() -> None:
    here = Path(__file__).resolve().parent
    for c in (here, here.parent / "module_c", here.parent):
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
    Reactive contour + nominal-line rejoin planner tuned to push past
    clustered obstacles and rejoin forward along the target vector.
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
    zones: list[st.GeoJSONZone] = field(default_factory=list)

    active_detour: DetourRecord | None = None
    detour_history: list[DetourRecord] = field(default_factory=list)
    last_orb_state: LidarOrbState | None = None
    last_plan_ms: float = 0.0
    total_plan_ms: float = 0.0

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

    def __post_init__(self) -> None:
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
            cached.append(
                _CachedZonePoly(
                    feature_id=zone.feature_id,
                    poly_enu=poly,
                    min_x=min(xs),
                    max_x=max(xs),
                    min_y=min(ys),
                    max_y=max(ys),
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

    def _eval_orb_point(
        self, px: float, py: float, pz: float, keepout_r: float
    ) -> tuple[list[str], float | None, float, tuple[float, float]]:
        if pz > self.obstacle_height_m or not self._cached_zones:
            return [], None, 0.0, (0.0, 0.0)

        touching: list[str] = []
        best_d = float("inf")
        max_pen = 0.0
        push_x = 0.0
        push_y = 0.0

        for cz in self._cached_zones:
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

                away_x = px - cx
                away_y = py - cy
                norm = math.hypot(away_x, away_y)
                if norm > 1e-6:
                    w = pen + 0.5
                    push_x += (away_x / norm) * w
                    push_y += (away_y / norm) * w

        p_norm = math.hypot(push_x, push_y)
        esc_vec = (push_x / p_norm, push_y / p_norm) if p_norm > 1e-6 else (0.0, 0.0)
        return touching, (None if math.isinf(best_d) else best_d), max_pen, esc_vec

    def _ray_clear(
        self,
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        keepout_r: float,
    ) -> bool:
        ray_keepout = keepout_r + 0.15
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        steps = max(2, int(math.ceil(dist / 0.5)))
        for i in range(1, steps + 1):
            t = i / steps
            px = a[0] + (b[0] - a[0]) * t
            py = a[1] + (b[1] - a[1]) * t
            pz = a[2] + (b[2] - a[2]) * t
            hits, _, _, _ = self._eval_orb_point(px, py, pz, ray_keepout)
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
        _, _, _, t_proj = self._point_to_segment_closest_2d(
            pos[0], pos[1], seg_a[0], seg_a[1], seg_b[0], seg_b[1]
        )
        t_mid = min(1.0, max(t_proj + 0.05, 0.65))
        mx = seg_a[0] + (seg_b[0] - seg_a[0]) * t_mid
        my = seg_a[1] + (seg_b[1] - seg_a[1]) * t_mid
        mz = seg_a[2] + (seg_b[2] - seg_a[2]) * t_mid
        hits, _, _, _ = self._eval_orb_point(mx, my, mz, keepout_r)
        if not hits:
            return (mx, my, mz)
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

    def _step_committed_contour(
        self,
        pos: tuple[float, float, float],
        target: tuple[float, float, float],
        step_m: float,
        cur_orb: LidarOrbState,
    ) -> tuple[tuple[float, float, float], LidarOrbState]:
        keepout_r = self.orb_radius_m + self.safety_margin_m
        cur_d = cur_orb.min_distance_m if cur_orb.min_distance_m is not None else -keepout_r

        tx = target[0] - pos[0]
        ty = target[1] - pos[1]
        t_dist = math.hypot(tx, ty)
        move_len = min(step_m, t_dist) if t_dist > 1e-9 else step_m
        if move_len <= 1e-9:
            return pos, cur_orb

        ux = tx / t_dist if t_dist > 1e-9 else 0.0
        uy = ty / t_dist if t_dist > 1e-9 else 0.0

        nx, ny = cur_orb.escape_vec_xy
        if math.hypot(nx, ny) <= 1e-6:
            nx, ny = -ux, -uy

        if self._wall_follow_sign >= 0:
            tan_x, tan_y = -ny, nx
        else:
            tan_x, tan_y = ny, -nx

        outward_bias = 0.25 if cur_d < keepout_r - 0.05 else 0.05
        des_x = tan_x + 0.55 * ux + outward_bias * nx
        des_y = tan_y + 0.55 * uy + outward_bias * ny
        des_norm = math.hypot(des_x, des_y)
        if des_norm > 1e-6:
            des_x /= des_norm
            des_y /= des_norm
        else:
            des_x, des_y = tan_x, tan_y

        best_cand: tuple[float, float, float] | None = None
        best_score = -float("inf")

        for i in range(72):
            ang = (2.0 * math.pi * i) / 72.0
            dx = math.cos(ang)
            dy = math.sin(ang)

            if math.hypot(*self._last_heading_xy) > 1e-6:
                if dx * self._last_heading_xy[0] + dy * self._last_heading_xy[1] < -0.5:
                    continue

            cand = (pos[0] + dx * move_len, pos[1] + dy * move_len, pos[2])
            _, cand_d, _, _ = self._eval_orb_point(cand[0], cand[1], cand[2], keepout_r)
            eff_cand_d = cand_d if cand_d is not None else float("inf")

            if eff_cand_d + 1e-4 < cur_d:
                continue

            align_desired = dx * des_x + dy * des_y
            align_tangent = dx * tan_x + dy * tan_y
            align_goal = dx * ux + dy * uy
            hug_penalty = max(0.0, eff_cand_d - keepout_r) * 0.25 if not math.isinf(eff_cand_d) else 0.5

            score = (
                1.8 * align_desired
                + 1.1 * align_tangent
                + 1.4 * align_goal
                - hug_penalty
            )
            if score > best_score:
                best_score = score
                best_cand = cand

        if best_cand is not None:
            step_dx = best_cand[0] - pos[0]
            step_dy = best_cand[1] - pos[1]
            s_norm = math.hypot(step_dx, step_dy)
            if s_norm > 1e-6:
                self._last_heading_xy = (step_dx / s_norm, step_dy / s_norm)
            return best_cand, self.scan_orb(best_cand)

        esc = (pos[0] + nx * move_len, pos[1] + ny * move_len, pos[2])
        self._last_heading_xy = (nx, ny)
        return esc, self.scan_orb(esc)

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

        if self._rejoin_wp is not None and math.dist(pos, self._rejoin_wp) <= max(step_m * 0.6, 0.5):
            self._rejoin_wp = None

        if self._in_detour and not orb_state.is_touching and self._detour_steps >= 4:
            rejoin_pt = self._find_rejoin_on_nominal(pos, seg_a, next_wp, keepout_r)
            if rejoin_pt is None and self._detour_steps >= self.rejoin_fallback_steps:
                rejoin_pt = self._find_mid_nominal_anchor(pos, seg_a, next_wp, keepout_r)

            if rejoin_pt is not None:
                self._in_detour = False
                self._detour_steps = 0
                self._rejoin_wp = rejoin_pt
                if self.active_detour is not None:
                    self.active_detour.rejoin_point = rejoin_pt
                    self.active_detour.detour_waypoints = [rejoin_pt]
                self.active_detour = None
                self._last_heading_xy = (0.0, 0.0)
                self._prev_pos = pos
                cand = self._move_toward(pos, rejoin_pt, step_m)
                step_dx = cand[0] - pos[0]
                step_dy = cand[1] - pos[1]
                s_norm = math.hypot(step_dx, step_dy)
                if s_norm > 1e-6:
                    self._last_heading_xy = (step_dx / s_norm, step_dy / s_norm)
                cand_orb = self.scan_orb(cand)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.last_plan_ms = elapsed_ms
                self.total_plan_ms += elapsed_ms
                return cand, "NOMINAL", None, cand_orb

        if orb_state.is_touching or self._in_detour:
            self._rejoin_wp = None
            if not self._in_detour:
                self._scan_accum_steps += 1
                for h in orb_state.touching_zone_ids:
                    if h not in self._pending_scan_hits:
                        self._pending_scan_hits.append(h)

                if self._scan_accum_steps < max(1, self.scan_interval_steps):
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    self.last_plan_ms = elapsed_ms
                    self.total_plan_ms += elapsed_ms
                    return pos, "LIDAR_SCAN_HOLD", None, orb_state

                self._wall_follow_sign = 1 if self.side_preference >= 0 else -1
                side_label = "LEFT" if self._wall_follow_sign >= 0 else "RIGHT"
                init_rejoin = (
                    self._find_rejoin_on_nominal(pos, seg_a, next_wp, keepout_r) or next_wp
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                rec = DetourRecord(
                    obstacle_ids=list(self._pending_scan_hits),
                    detour_waypoints=[init_rejoin],
                    rejoin_point=init_rejoin,
                    side=side_label,
                    reason=f"LiDAR touched ({elapsed_ms:.1f}ms); {side_label} contour around obstacle",
                    extensions=0,
                    plan_time_ms=elapsed_ms,
                )
                self.active_detour = rec
                self.detour_history.append(rec)
                self._in_detour = True
                self._detour_steps = 0
                self._scan_accum_steps = 0
                self._pending_scan_hits.clear()
                triggered = rec

            self._prev_pos = pos
            self._detour_steps += 1
            next_pos, updated_orb = self._step_committed_contour(pos, next_wp, step_m, orb_state)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.last_plan_ms = elapsed_ms
            self.total_plan_ms += elapsed_ms
            side_lbl = "LEFT" if self._wall_follow_sign >= 0 else "RIGHT"
            return next_pos, f"LOCAL_BYPASS_{side_lbl}", triggered, updated_orb

        goal_pt = self._rejoin_wp if self._rejoin_wp is not None else next_wp
        self._scan_accum_steps = 0
        self._pending_scan_hits.clear()
        self._prev_pos = pos
        next_pos = self._move_toward(pos, goal_pt, step_m)
        step_dx = next_pos[0] - pos[0]
        step_dy = next_pos[1] - pos[1]
        s_norm = math.hypot(step_dx, step_dy)
        if s_norm > 1e-6:
            self._last_heading_xy = (step_dx / s_norm, step_dy / s_norm)
        updated_orb = self.scan_orb(next_pos)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_plan_ms = elapsed_ms
        self.total_plan_ms += elapsed_ms
        return next_pos, "NOMINAL", None, updated_orb