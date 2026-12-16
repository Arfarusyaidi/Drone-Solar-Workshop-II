from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (HERE, ROOT, ROOT / "module_c"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _load_reactive_sim_outputs() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read existing Module C 3D reactive avoidance simulation outputs without side effects."""
    out_dir = ROOT / "outputs"
    csv_path = out_dir / "sim_3d_telemetry_per_frame.csv"
    json_path = out_dir / "sim_3d_detour_summary.json"
    sim_df = pd.read_csv(csv_path) if csv_path.is_file() else pd.DataFrame()
    summary = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else {}
    return sim_df, summary


def _compute_cumulative_distance_m(tel_df: pd.DataFrame, up_to_frame: int) -> float:
    sub = tel_df[tel_df["Frame_Index"] <= up_to_frame].sort_values("Frame_Index")
    if len(sub) < 2:
        return 0.0
    lat1 = np.radians(sub["Telemetry_Lat"].iloc[:-1].to_numpy(dtype=float))
    lon1 = np.radians(sub["Telemetry_Lon"].iloc[:-1].to_numpy(dtype=float))
    lat2 = np.radians(sub["Telemetry_Lat"].iloc[1:].to_numpy(dtype=float))
    lon2 = np.radians(sub["Telemetry_Lon"].iloc[1:].to_numpy(dtype=float))

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    seg_m = 2.0 * 6371000.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return float(np.sum(seg_m))


def _render_avoidance_plot(ordered: pd.DataFrame, sim_summary: dict[str, Any]) -> None:
    """Render an interactive Plotly ENU trajectory + obstacle polygon chart for Module C."""
    if "Pos_X_m" not in ordered.columns or "Pos_Y_m" not in ordered.columns:
        return

    fig = go.Figure()

    # 1. Obstacle polygons
    obstacles = sim_summary.get("obstacles_enu") or []
    for idx, obs in enumerate(obstacles):
        pts = obs.get("points_enu") or []
        if len(pts) < 3:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        is_nfz = bool(obs.get("keepout_column", False))
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                fill="toself",
                fillcolor="rgba(220, 38, 38, 0.30)" if is_nfz else "rgba(245, 158, 11, 0.35)",
                line=dict(color="#DC2626" if is_nfz else "#D97706", width=1.2),
                name="No-Fly / Obstacles" if idx == 0 else obs.get("id", f"obs_{idx}"),
                showlegend=(idx == 0),
                hoverinfo="name",
            )
        )

    # 2. Nominal straight-line path
    nom_wps = sim_summary.get("nominal_waypoints") or []
    if len(nom_wps) >= 2:
        fig.add_trace(
            go.Scatter(
                x=[w[0] for w in nom_wps],
                y=[w[1] for w in nom_wps],
                mode="lines+markers",
                line=dict(color="#64748B", width=1.8, dash="dash"),
                marker=dict(size=7, color="#334155"),
                name="Nominal Path",
            )
        )

    # 3. Actual drone trajectory
    fig.add_trace(
        go.Scatter(
            x=ordered["Pos_X_m"],
            y=ordered["Pos_Y_m"],
            mode="lines",
            line=dict(color="#2563EB", width=2.8),
            name="A* Avoided Path",
            customdata=ordered["Mode"] if "Mode" in ordered.columns else None,
            hovertemplate="East=%{x:.1f}m, North=%{y:.1f}m<br>Mode=%{customdata}<extra></extra>",
        )
    )

    # 4. Detour bypass waypoints
    det_x: list[float] = []
    det_y: list[float] = []
    for d in sim_summary.get("detours") or []:
        for wp in d.get("detour_waypoints") or []:
            if len(wp) >= 2:
                det_x.append(float(wp[0]))
                det_y.append(float(wp[1]))
    if det_x:
        fig.add_trace(
            go.Scatter(
                x=det_x,
                y=det_y,
                mode="markers",
                marker=dict(symbol="triangle-up", size=9, color="#16A34A", line=dict(width=1, color="#FFFFFF")),
                name="A* Smoothed Bypass WPs",
            )
        )

    fig.update_layout(
        title="Module C — Local C-Space A* Avoidance Trajectory (ENU Metres)",
        xaxis_title="Local East X (m)",
        yaxis_title="Local North Y (m)",
        yaxis_scaleanchor="x",
        yaxis_scaleratio=1,
        height=420,
        margin=dict(l=20, r=20, t=42, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0),
    )
    st.plotly_chart(fig, width="stretch")


def render_module_c_section(tel_df: pd.DataFrame, frame_idx: int):
    st.subheader("Module C: Area Scanner, Flight Telemetry & Attitude")

    sim_df, sim_summary = _load_reactive_sim_outputs()
    if st.session_state.pop("_mod_c_enable_sim_next", False) and not sim_df.empty:
        st.session_state["mod_c_use_reactive_sim"] = True
    if sim_df.empty and st.session_state.get("mod_c_use_reactive_sim", False):
        st.session_state["mod_c_use_reactive_sim"] = False

    ctl_left, ctl_mid, ctl_right = st.columns([2.0, 1.0, 1.2], vertical_alignment="center")
    use_sim = ctl_left.toggle(
        "Use 3D Reactive Avoidance Simulation Telemetry",
        disabled=sim_df.empty,
        help="Switch from recorded flight telemetry to the latest Module C reactive avoidance simulation in outputs/.",
        key="mod_c_use_reactive_sim",
    )
    if ctl_mid.button(
        "Run 3D Sim",
        icon=":material/alt_route:",
        width="stretch",
        help="Run Module C reactive avoidance simulation from saved mission files and refresh outputs/sim_3d_*.",
        key="mod_c_run_reactive_sim_btn",
    ):
        try:
            import sim_test as st_sim

            st_sim.run_module_c_simulation(export_outputs=True)
            st.session_state["_mod_c_enable_sim_next"] = True
            st.toast("Module C 3D reactive avoidance simulation updated.")
            st.rerun()
        except Exception as exc:
            st.error(f"3D avoidance simulation failed: {exc}")

    if ctl_right.button(
        "30-Obstacle Demo",
        icon=":material/scatter_plot:",
        width="stretch",
        help="Stress-test the pure-stdlib A* avoidance planner through 30 small random obstacles.",
        key="mod_c_run_clutter_demo_btn",
    ):
        try:
            import sim_test as st_sim

            res = st_sim.run_cluttered_obstacle_demo(count=30, seed=42, export_outputs=True)
            st.session_state["_mod_c_enable_sim_next"] = True
            st.toast(
                f"30-obstacle demo finished: reached={res.get('reached_final_waypoint')}, "
                f"detours={len(res.get('detour_history', []))}, max_plan={res.get('max_plan_ms', 0):.1f}ms"
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Cluttered obstacle demo failed: {exc}")

    active_df = sim_df if (use_sim and not sim_df.empty) else tel_df
    ordered = active_df.sort_values("Frame_Index").reset_index(drop=True)
    if ordered.empty:
        st.warning("No telemetry frames available for Module C.")
        return

    row_pos = int((ordered["Frame_Index"] - frame_idx).abs().to_numpy().argmin())
    current = ordered.iloc[row_pos]
    eff_frame = int(current["Frame_Index"])

    dist_m = _compute_cumulative_distance_m(ordered, eff_frame)
    elapsed_s = float(current["Timestamp_s"]) - float(ordered["Timestamp_s"].iloc[0])
    avg_speed_mps = (dist_m / elapsed_s) if elapsed_s > 0 else 0.0
    alt_err_m = float(current["Telemetry_Alt_AGL_m"]) - float(current["True_Alt_AGL_m"])
    active_mode = str(current.get("Mode", "Autonomous Area Scan (Replay)"))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Scan Distance Traveled", f"{dist_m:.2f} m")
    m2.metric("Avg Ground Speed", f"{avg_speed_mps:.2f} m/s")
    m3.metric(
        "Altitude AGL",
        f"{float(current['Telemetry_Alt_AGL_m']):.2f} m",
        delta=f"{alt_err_m:+.3f} m vs True",
    )
    m4.metric(
        "Gimbal Pitch",
        f"{float(current['Gimbal_Pitch_deg']):.1f}°",
        delta=f"Yaw {float(current['Drone_Yaw_deg']):.1f}°",
    )

    col_att, col_alt = st.columns([1, 1.4])

    with col_att:
        st.markdown("**Drone Attitude & Gimbal State**")
        att_df = pd.DataFrame(
            {
                "Channel": [
                    "Scan Mode",
                    "Telemetry Lat",
                    "Telemetry Lon",
                    "True Lat / Lon",
                    "Drone Yaw (deg)",
                    "Drone Pitch (deg)",
                    "Drone Roll (deg)",
                    "Gimbal Yaw / Pitch / Roll",
                ],
                "Reading": [
                    active_mode,
                    f"{float(current['Telemetry_Lat']):.6f}",
                    f"{float(current['Telemetry_Lon']):.6f}",
                    f"{float(current['True_Lat']):.6f}, {float(current['True_Lon']):.6f}",
                    f"{float(current['Drone_Yaw_deg']):.3f}°",
                    f"{float(current['Drone_Pitch_deg']):.3f}°",
                    f"{float(current['Drone_Roll_deg']):.3f}°",
                    f"{float(current['Gimbal_Yaw_deg']):.1f}° / {float(current['Gimbal_Pitch_deg']):.1f}° / {float(current['Gimbal_Roll_deg']):.1f}°",
                ],
            }
        )
        st.dataframe(att_df, hide_index=True, width="stretch")

    with col_alt:
        st.markdown("**Altitude Profile Up to Current Frame (AGL)**")
        chart_df = ordered[ordered["Frame_Index"] <= eff_frame][
            ["Frame_Index", "Telemetry_Alt_AGL_m", "True_Alt_AGL_m"]
        ].set_index("Frame_Index")
        st.line_chart(chart_df, width="stretch")

    if use_sim and sim_summary:
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Reached Goal", "Yes" if sim_summary.get("reached_final_waypoint") else "No")
        s2.metric("Obstacles Evaluated", int(sim_summary.get("obstacle_count", 0)))
        s3.metric("A* Detours", len(sim_summary.get("detours") or []))
        s4.metric("Peak Plan Time", f"{float(sim_summary.get('max_plan_ms', 0.0)):.1f} ms")
        _render_avoidance_plot(ordered, sim_summary)

    if use_sim and sim_summary.get("detours"):
        with st.expander(f"3D Avoidance Detour Summary ({len(sim_summary['detours'])} events)"):
            st.dataframe(pd.DataFrame(sim_summary["detours"]), width="stretch")

    with st.expander("View Full Telemetry Log"):
        st.dataframe(ordered, width="stretch")