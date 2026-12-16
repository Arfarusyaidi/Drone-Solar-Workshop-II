from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def _ensure_module_c_on_syspath() -> None:
    here = Path(__file__).resolve().parent
    for c in (here, here.parent / "module_c", here.parent):
        if c.is_dir() and str(c) not in sys.path:
            sys.path.insert(0, str(c))


_ensure_module_c_on_syspath()

import sim_test as st  # noqa: E402


def _draw_geojson_zones_3d(
    ax,
    zones: list[st.GeoJSONZone],
    ref_lat: float,
    ref_lon: float,
    matched_ids: set[str],
    obstacle_height_m: float = 5.0,
) -> None:
    for zone in zones:
        if not zone.rings_lonlat:
            continue
        xy_pts = [
            st.latlon_to_local_enu_m(float(pt[1]), float(pt[0]), ref_lat, ref_lon)
            for pt in zone.rings_lonlat[0]
        ]
        if len(xy_pts) < 3:
            continue

        z0 = 0.0
        z1 = obstacle_height_m
        is_hit = zone.feature_id in matched_ids

        top_verts = [[x, y, z1] for x, y in xy_pts]
        bot_verts = [[x, y, z0] for x, y in xy_pts]
        faces = [top_verts, bot_verts]
        n = len(xy_pts)
        for i in range(n):
            j = (i + 1) % n
            faces.append([bot_verts[i], bot_verts[j], top_verts[j], top_verts[i]])

        poly = Poly3DCollection(
            faces,
            facecolors=("orange" if is_hit else "tomato"),
            edgecolors=("darkorange" if is_hit else "darkred"),
            alpha=(0.45 if is_hit else 0.18),
            linewidths=0.45,
        )
        ax.add_collection3d(poly)


def run_3d_ui(
    config: st.MissionSimConfig | None = None,
    plot_every: int = 2,
) -> None:
    cfg = config or st.MissionSimConfig()
    sim_result = st.run_sim_test(cfg)

    if sim_result.ref_lat is None or sim_result.ref_lon is None or not sim_result.records:
        print("[ALERT] 3D UI cannot render simulation without a valid origin and records.")
        return

    ref_lat = sim_result.ref_lat
    ref_lon = sim_result.ref_lon
    zones = sim_result.zones

    matched_ids: set[str] = set()
    bypass_pts: list[tuple[float, float, float]] = []
    rejoin_pts: list[tuple[float, float, float]] = []

    for rec in sim_result.records:
        matched_ids.update(rec.matched_zone_ids)
        matched_ids.update(rec.orb_touching_ids)
    for det in sim_result.detour_history:
        bypass_pts.extend(det.detour_waypoints)
        rejoin_pts.append(det.rejoin_point)

    min_x, max_x, min_y, max_y = st.compute_zones_bbox_enu(zones, ref_lat, ref_lon)
    pad_xy = 10.0
    x_min_plot, x_max_plot = min_x - pad_xy, max_x + pad_xy
    y_min_plot, y_max_plot = min_y - pad_xy, max_y + pad_xy
    z_min_plot, z_max_plot = 0.0, max(cfg.obstacle_height_m, cfg.drone_alt_m) + 3.0

    plt.ion()
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim(x_min_plot, x_max_plot)
    ax.set_ylim(y_min_plot, y_max_plot)
    ax.set_zlim(z_min_plot, z_max_plot)
    ax.set_box_aspect((x_max_plot - x_min_plot, y_max_plot - y_min_plot, z_max_plot - z_min_plot))
    ax.set_title(f"3D Test UI | Obs={cfg.obstacle_height_m:.1f}m | Drone={cfg.drone_alt_m:.1f}m")
    ax.set_xlabel("Local East X (m)")
    ax.set_ylabel("Local North Y (m)")
    ax.set_zlabel("Altitude Z (m)")

    _draw_geojson_zones_3d(
        ax,
        zones=zones,
        ref_lat=ref_lat,
        ref_lon=ref_lon,
        matched_ids=matched_ids,
        obstacle_height_m=cfg.obstacle_height_m,
    )

    if sim_result.nominal_waypoints:
        nw = np.array(sim_result.nominal_waypoints, dtype=float)
        ax.plot(nw[:, 0], nw[:, 1], nw[:, 2], "--", color="gray", alpha=0.75, label="Nominal Path")
        ax.scatter(nw[:, 0], nw[:, 1], nw[:, 2], color="black", s=26, label="Nominal WPs")

    if bypass_pts:
        bp = np.array(bypass_pts, dtype=float)
        ax.scatter(bp[:, 0], bp[:, 1], bp[:, 2], marker="^", color="orange", s=45, label="Bypass WPs")

    if rejoin_pts:
        rp = np.array(rejoin_pts, dtype=float)
        ax.scatter(rp[:, 0], rp[:, 1], rp[:, 2], marker="s", color="green", s=40, label="Rejoin Pts")

    first_pos = sim_result.records[0].pos_enu
    (traj_line,) = ax.plot(
        [first_pos[0]], [first_pos[1]], [first_pos[2]], "-", color="blue", linewidth=2.2, label="Drone Path"
    )
    (drone_dot,) = ax.plot(
        [first_pos[0]], [first_pos[1]], [first_pos[2]], "o", color="navy", markersize=7, label="Drone"
    )

    theta = np.linspace(0.0, 2.0 * np.pi, 36)
    (orb_ring,) = ax.plot(
        first_pos[0] + cfg.orb_radius_m * np.cos(theta),
        first_pos[1] + cfg.orb_radius_m * np.sin(theta),
        np.full_like(theta, first_pos[2]),
        ":",
        color="cyan",
        linewidth=1.6,
        label=f"LiDAR Orb ({cfg.orb_radius_m:.1f}m)",
    )
    ax.legend(loc="upper left", fontsize=8)

    path_pts: list[tuple[float, float, float]] = []

    try:
        for idx, rec in enumerate(sim_result.records):
            px, py, pz = rec.pos_enu
            path_pts.append((px, py, pz))

            if idx % plot_every == 0 or idx == len(sim_result.records) - 1:
                arr = np.array(path_pts, dtype=float)
                traj_line.set_data(arr[:, 0], arr[:, 1])
                traj_line.set_3d_properties(arr[:, 2])
                drone_dot.set_data([px], [py])
                drone_dot.set_3d_properties([pz])

                touching = bool(rec.orb_touching_ids)
                orb_ring.set_color("red" if touching else "cyan")
                orb_ring.set_data(
                    px + cfg.orb_radius_m * np.cos(theta),
                    py + cfg.orb_radius_m * np.sin(theta),
                )
                orb_ring.set_3d_properties(np.full_like(theta, pz))

                ax.set_title(
                    f"3D Test UI | step={rec.step} mode={rec.mode} "
                    f"orb_hits={len(rec.orb_touching_ids)} pos=({px:.1f}, {py:.1f}, {pz:.1f}m)"
                )
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                plt.pause(0.02)
    except KeyboardInterrupt:
        print("\n[STOP] 3D UI interrupted by user.")

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    run_3d_ui()