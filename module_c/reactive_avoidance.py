from __future__ import annotations

import heapq
import math
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path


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
            cached.append(
                _CachedZonePoly(
                    feature_id=zone.feature_id,
                    poly_enu=poly,
                    min_x=min(xs),
                    max_x=max(xs),
                    min_y=min(ys),
                    max_y=max(ys),
                    keepout_column=is_keepout,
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

    def _eval_orb_point(
        self, px: float, py: float, pz: float, keepout_r: float
    ) -> tuple[list[str], float | None, float, tuple[float, float]]:
        if not self._cached_zones:
            return [], None, 0.0, (0.0, 0.0)

        touching: list[str] = []
        best_d = float("inf")
        max_pen = 0.0
        push_x = 0.0
        push_y = 0.0

        for cz in self._cached_zones:
            # Physical obstacles only block below obstacle_height_m; no-fly keepout columns block all altitudes
            if (not cz.keepout_column) and pz > self.obstacle_height_m:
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

        p_norm = math.hypot(push_x, push_y)
        esc_vec = (push_x / p_norm, push_y / p_norm) if p_norm > 1e-6 else (0.0, 0.0)
        return touching, (None if math.isinf(best_d) else best_d), max_pen, esc_vec

    def _ray_hits(
        self,
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        keepout_r: float,
        sample_step_m: float = 0.5,
    ) -> list[str]:
        """Return unique obstacle IDs touched along segment a -> b."""
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        steps = max(2, int(math.ceil(dist / max(0.25, sample_step_m))))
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

        # Lazy cell occupancy evaluation against local_zones only (fast in pure Python)
        occ_cache: dict[tuple[int, int], bool] = {}
        eff_r = keepout_r + 0.08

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
        """Check whether blocking zones include an impassable vertical no-fly column."""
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
        return False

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
                # 2D horizontal space is completely sealed -> check no-fly vs physical overpass
                sealed_no_fly = self._is_sealed_by_keepout_column(pos, next_wp, keepout_r)
                overpass_z = self.obstacle_height_m + self.overpass_margin_m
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
