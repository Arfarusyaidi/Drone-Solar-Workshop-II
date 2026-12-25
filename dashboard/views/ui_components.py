"""
ui_components.py — Reusable Industrial Mission Control UI Components
====================================================================
Shared presentation components used across all 5 operational workspaces:
  * Global application header (consistent dimensions & live status across every page)
  * Clean sidebar navigation & operating mode switcher
  * Status badges & semantic color mapping
  * KPI metric strips (equal height, tabular numerals)
  * Alert cards & notification popover feed
  * Mission summary panel
  * Reusable system health diagnostics grid (shared between System Health & Settings)
  * Confirmation dialogs (@st.dialog) for consequential actions
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import pandas as pd
import streamlit as st

import mission_db as MDB
import pipeline_adapter as PA
from views.design_system import (
    MODE_LEGACY,
    MODE_LIVE,
    MODE_LIVE_TELEMETRY,
    MODE_REAL,
    NAV_PAGES,
    OPERATOR_MODE_LABELS,
    PAGE_CONTROL,
    PAGE_FINDINGS,
    PAGE_META,
    PAGE_OVERVIEW,
    PAGE_PLAN,
    operating_mode_meta,
)
from views.helpers import fmt_duration


def status_badge_color(status: str) -> str:
    s = str(status or "").strip().lower()
    if any(k in s for k in ("healthy", "completed", "ready", "verified", "normal", "real", "connected", "ok")):
        return "green"
    if any(k in s for k in ("error", "failed", "aborted", "damaged", "critical", "violation")):
        return "red"
    if any(k in s for k in ("running", "live", "uploading", "returning", "playing", "replay")):
        return "blue"
    return "orange"


def render_status_badge(status: str, *, icon: Optional[str] = None) -> None:
    st.badge(status, icon=icon, color=status_badge_color(status))


def page_header(title: str, subtitle: str, *, icon: str, breadcrumb: Optional[str] = None) -> None:
    """Compact page section subtitle strip (used underneath the shared Global Application Header)."""
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader(title, icon=icon, anchor=False)
    if subtitle:
        st.caption(subtitle)


def empty_state(title: str, description: str, *, icon: str = ":material/inbox:") -> None:
    with st.container(border=True):
        st.markdown(f"**{icon} {title}**")
        st.caption(description)


def render_sidebar_navigation(
    *,
    last_updated: str,
    site_name: str,
) -> Tuple[str, str]:
    """Render clean industrial sidebar with navigation and unmistakable operating-mode switcher."""
    with st.sidebar:
        st.markdown("### :material/solar_power: Solar Mission Control")
        st.caption(f"Site: **{site_name}**")

        def _fmt_nav(p: str) -> str:
            meta = PAGE_META.get(p, {})
            icon = meta.get("icon", "")
            return f"{icon} {meta.get('short_label', p)}" if icon else p

        page = st.radio(
            "Navigation",
            NAV_PAGES,
            format_func=_fmt_nav,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.space("small")
        st.markdown("**Operating mode**")
        mode = st.radio(
            "Data source",
            [MODE_REAL, MODE_LIVE_TELEMETRY, MODE_LIVE, MODE_LEGACY],
            format_func=lambda m: OPERATOR_MODE_LABELS.get(m, m),
            key="data_source_mode",
            label_visibility="collapsed",
        )

        dataset_kind = "real_pipeline"
        profiles = []
        valid_ids = []
        prof_by_id: Dict[str, Dict[str, Any]] = {}
        if mode == MODE_REAL:
            profiles = PA.list_output_profiles()
            valid_ids = [p["id"] for p in profiles]
            cur_prof = str(st.session_state.get("active_dataset_profile", "default"))
            if cur_prof not in valid_ids:
                st.session_state["active_dataset_profile"] = "default"
                cur_prof = "default"
            prof_by_id = {p["id"]: p for p in profiles}
            dataset_kind = str((prof_by_id.get(cur_prof) or {}).get("dataset_kind") or "real_pipeline")

        if mode == MODE_REAL and dataset_kind == "synthetic_benchmark":
            op_label, op_color, op_icon, op_desc = (
                "SYNTHETIC BENCHMARK",
                "orange",
                ":material/science:",
                "Physics-projected synthetic utility-scale benchmark dataset (not live flight telemetry).",
            )
        else:
            op_label, op_color, op_icon, op_desc = operating_mode_meta(
                mode, playing=bool(st.session_state.get("playing", False))
            )
        st.badge(op_label, icon=op_icon, color=op_color)

        with st.expander("Data source & replay archive", expanded=False, icon=":material/folder_data:"):
            st.caption(op_desc)
            if mode == MODE_REAL and len(profiles) > 1:
                def _on_profile_change() -> None:
                    st.session_state["frame_slider"] = 0
                    st.session_state["playing"] = False
                    st.session_state.pop("mc_selected_catalog_id", None)
                    st.session_state.pop("findings_selected_id", None)

                st.selectbox(
                    "Active dataset profile",
                    options=valid_ids,
                    format_func=lambda pid: str((prof_by_id.get(pid) or {}).get("label", pid)),
                    key="active_dataset_profile",
                    on_change=_on_profile_change,
                )

        if st.session_state.get("_gen_error"):
            st.error(st.session_state["_gen_error"], title="Pipeline error")

        st.space("small")
        st.caption(f"Last data update: `{last_updated}`")
        st.caption("Theme: Daylight default · Switch in `⋮` → Settings → Theme")

    return str(page), str(mode)


def render_operator_workflow_bar(
    current_page: str,
    *,
    on_navigate: Callable[[str], None],
    needs_review_cnt: int = 0,
    drone_connected: bool = False,
) -> None:
    """Backward-compatible helper rendering the 4-step clickable workflow lens buttons."""
    step2_label = "3. Fly & Cam · LIVE" if drone_connected else "3. Fly & Cam"
    step3_label = (
        f"4. Review ({int(needs_review_cnt)})"
        if int(needs_review_cnt) > 0
        else "4. Review"
    )
    steps = [
        ("wf_step_0", "1. Array", PAGE_OVERVIEW, ":material/solar_power:"),
        ("wf_step_1", "2. Plan", PAGE_PLAN, ":material/edit_location_alt:"),
        ("wf_step_2", step2_label, PAGE_CONTROL, ":material/flight_takeoff:"),
        ("wf_step_3", step3_label, PAGE_FINDINGS, ":material/fact_check:"),
    ]
    with st.container(key="operator_workflow_bar"):
        cols = st.columns(4, gap="small")
        for col, (btn_key, label, target_page, icon) in zip(cols, steps):
            is_active = current_page == target_page
            col.button(
                label,
                key=btn_key,
                icon=icon,
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=on_navigate,
                args=(target_page,),
            )


def _default_navigate(target_page: str) -> None:
    if target_page in NAV_PAGES:
        st.session_state["nav_page"] = target_page
        if target_page != PAGE_CONTROL:
            st.session_state["playing"] = False


def render_global_header(
    *,
    page: str,
    site_name: str,
    mission_id: str,
    mode: str,
    source_label: str,
    mission_status: str,
    drone_connected: bool,
    health_summary: Tuple[str, str, int, int],
    alerts: Sequence[Mapping[str, str]],
    playing: bool = False,
    last_updated: str = "Not available",
    dataset_kind: str = "real_pipeline",
    on_navigate: Optional[Callable[[str], None]] = None,
    needs_review_cnt: int = 0,
) -> None:
    """Compact single-row Instrument Rail rendered at the top of every page."""
    meta = PAGE_META.get(page, {"title": page, "short_label": page, "icon": ":material/dashboard:"})
    if mode == MODE_REAL and dataset_kind == "synthetic_benchmark":
        op_label, op_color, op_icon = ("SYNTHETIC BENCHMARK", "orange", ":material/science:")
    else:
        op_label, op_color, op_icon, _ = operating_mode_meta(mode, playing=playing)
    h_label, h_color, _, _ = health_summary

    crit_cnt = sum(1 for a in alerts if a.get("severity") == "critical")
    warn_cnt = sum(1 for a in alerts if a.get("severity") == "warning")
    notif_cnt = crit_cnt + warn_cnt
    notif_icon = ":material/notifications_active:" if notif_cnt > 0 else ":material/notifications:"
    notif_label = f"{notif_cnt}" if notif_cnt > 0 else "0"

    drone_badge = "LIVE" if drone_connected else "Offline"
    drone_color = "green" if drone_connected else "orange"
    nav_cb = on_navigate or _default_navigate

    step2_label = "3. Fly & Cam · LIVE" if drone_connected else "3. Fly & Cam"
    step3_label = (
        f"4. Review ({int(needs_review_cnt)})"
        if int(needs_review_cnt) > 0
        else "4. Review"
    )
    steps = [
        ("wf_step_0", "1. Array", PAGE_OVERVIEW, ":material/solar_power:"),
        ("wf_step_1", "2. Plan", PAGE_PLAN, ":material/edit_location_alt:"),
        ("wf_step_2", step2_label, PAGE_CONTROL, ":material/flight_takeoff:"),
        ("wf_step_3", step3_label, PAGE_FINDINGS, ":material/fact_check:"),
    ]

    with st.container(border=True, key="global_app_header"):
        left_col, center_col, right_col = st.columns(
            [1.35, 2.65, 1.50], vertical_alignment="center", gap="small"
        )
        with left_col:
            st.markdown(f"**{meta['icon']} {site_name}** · :{op_color}-badge[{op_label}]")
            st.caption(f"{meta.get('short_label', page)} · `{mission_id}` · {mission_status}")

        with center_col:
            step_cols = st.columns(4, gap="small")
            for col, (btn_key, label, target_page, icon) in zip(step_cols, steps):
                is_active = page == target_page
                col.button(
                    label,
                    key=btn_key,
                    icon=icon,
                    type="primary" if is_active else "secondary",
                    width="stretch",
                    on_click=nav_cb,
                    args=(target_page,),
                )

        with right_col:
            with st.container(
                horizontal=True,
                horizontal_alignment="right",
                vertical_alignment="center",
                gap="small",
            ):
                st.badge(f"Drone: {drone_badge}", icon=":material/flight:", color=drone_color)
                st.badge(f"Health: {h_label}", icon=":material/monitor_heart:", color=h_color)

                with st.popover(notif_label, icon=notif_icon, help="Operational notifications & active alerts"):
                    st.markdown(f"**Operational alerts ({len(alerts)})**")
                    st.caption(f"Source: {source_label} · Updated `{last_updated}`")
                    if not alerts:
                        st.success("No active warnings or errors.")
                    else:
                        for a in alerts[:8]:
                            sev = a.get("severity", "info")
                            cat = a.get("category", "System")
                            title = a.get("title", "")
                            detail = a.get("detail", "")
                            sev_color = "red" if sev == "critical" else ("orange" if sev == "warning" else "blue")
                            sev_icon = (
                                ":material/error:"
                                if sev == "critical"
                                else (":material/warning:" if sev == "warning" else ":material/info:")
                            )
                            with st.container(border=True):
                                st.markdown(f"{sev_icon} :{sev_color}-badge[{sev.upper()}] **{cat}** — {title}")
                                if detail:
                                    st.caption(detail)


def render_kpi_strip(items: Sequence[Dict[str, Any]], *, columns: Optional[int] = None) -> None:
    """Render an equal-height row of bordered operational KPI cards."""
    n = columns or min(6, max(1, len(items)))
    with st.grid(n, gap="small"):
        for item in items:
            st.metric(
                label=str(item["label"]),
                value=str(item["value"]),
                delta=item.get("delta"),
                delta_color=item.get("delta_color", "normal"),
                help=item.get("help"),
                border=True,
                height="stretch",
            )


def render_alert_card(alert: Mapping[str, str]) -> None:
    """Render one structured industrial alert card with icon, severity badge, category, and explanation."""
    sev = str(alert.get("severity", "info")).lower()
    cat = alert.get("category", "System")
    title = alert.get("title", "Notice")
    detail = alert.get("detail", "")
    sev_color = "red" if sev == "critical" else ("orange" if sev == "warning" else "blue")
    sev_icon = (
        ":material/error:"
        if sev == "critical"
        else (":material/warning:" if sev == "warning" else ":material/info:")
    )
    with st.container(border=True):
        st.markdown(f"{sev_icon} :{sev_color}-badge[{sev.upper()}] **{cat} · {title}**")
        if detail:
            st.caption(detail)


def render_alerts_panel(alerts: Sequence[Mapping[str, str]], *, max_items: int = 6, key_prefix: str = "alerts") -> None:
    """Render a filterable Recent Alerts panel with severity counts."""
    crit_n = sum(1 for a in alerts if a.get("severity") == "critical")
    warn_n = sum(1 for a in alerts if a.get("severity") == "warning")
    info_n = sum(1 for a in alerts if a.get("severity") == "info")

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**:material/notifications_active: Recent alerts**")
            with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                if crit_n:
                    st.badge(f"{crit_n} Critical", color="red")
                if warn_n:
                    st.badge(f"{warn_n} Warning", color="orange")
                if info_n:
                    st.badge(f"{info_n} Info", color="blue")

        flt = st.segmented_control(
            "Alert filter",
            ["All", "Critical", "Warning", "Info"],
            default="All",
            required=True,
            key=f"{key_prefix}_sev_filter",
            label_visibility="collapsed",
        )
        shown = [a for a in alerts if flt == "All" or a.get("severity", "").lower() == str(flt).lower()]
        if not shown:
            st.caption(f"No {str(flt).lower()} alerts active.")
        else:
            for a in shown[:max_items]:
                render_alert_card(a)
            if len(shown) > max_items:
                st.caption(f"Showing {max_items} of {len(shown)} alerts.")


def render_mission_summary_grid(metrics: Mapping[str, Any]) -> None:
    """Reusable compact mission summary panel (Area, Distance, Waypoints, Time, Images, Alt, Speed, Coverage)."""
    area_m2 = float(metrics.get("survey_area_m2") or 0.0)
    dist_m = float(metrics.get("estimated_route_distance_m") or 0.0)
    wp_cnt = int(metrics.get("waypoint_count") or 0)
    dur_s = float(metrics.get("estimated_duration_s") or 0.0)
    est_imgs = metrics.get("estimated_image_count")
    alt_m = metrics.get("altitude_agl_m")
    speed_mps = metrics.get("speed_mps")
    cov_pct = metrics.get("expected_coverage_pct")

    cards = [
        {"label": "Survey area", "value": f"{area_m2:,.0f} m²"},
        {"label": "Route distance", "value": f"{dist_m:,.0f} m"},
        {"label": "Waypoints", "value": f"{wp_cnt}"},
        {"label": "Est. flight time", "value": fmt_duration(dur_s)},
        {"label": "Est. image count", "value": f"{int(est_imgs):,}" if est_imgs is not None else "N/A"},
        {"label": "Flight altitude", "value": f"{float(alt_m):.1f} m" if alt_m is not None else "N/A"},
        {"label": "Survey speed", "value": f"{float(speed_mps):.1f} m/s" if speed_mps is not None else "N/A"},
        {"label": "Expected coverage", "value": f"{float(cov_pct):.0f}%" if cov_pct is not None else "100% AOI"},
    ]
    render_kpi_strip(cards, columns=2)


def render_system_health_panel(
    *,
    health: Mapping[str, Any],
    on_refresh: Callable[[], None],
    key_prefix: str = "syshealth",
) -> None:
    """Reusable System Health diagnostics block used by both System Health page and Settings §7."""
    h1, h2 = st.columns([3, 1], vertical_alignment="center")
    h1.caption(
        f"Last active check: `{health.get('checked_at', 'N/A')}` · "
        f"Latest Module B GeoJSON update: `{health.get('latest_output_update', 'N/A')}`"
    )
    if h2.button("Run health check", icon=":material/refresh:", width="stretch", key=f"{key_prefix}_refresh_btn"):
        on_refresh()
        st.rerun()

    comps = health.get("components") or {}
    items = list(comps.items())
    with st.grid(2, gap="small"):
        for name, info in items:
            bcol = status_badge_color(info["status"])
            with st.container(border=True, height="stretch"):
                st.markdown(f"**{name}**  :{bcol}-badge[{info['status']}]")
                st.caption(info["detail"])

    st.subheader("Database maintenance & lifecycle audit log", icon=":material/database:")
    b1, b2 = st.columns([1.2, 2.3], vertical_alignment="center")
    if b1.button(
        "Backup SQLite database",
        icon=":material/backup:",
        type="primary",
        width="stretch",
        key=f"{key_prefix}_db_backup_btn",
    ):
        try:
            dst = MDB.backup_database()
            st.success(f"Database backed up to `{dst.name}`.")
            st.toast(f"SQLite backup saved: {dst.name}")
        except Exception as exc:
            st.error(f"Database backup failed: {exc}", title="Backup error")
    b2.caption(f"Database path: `{(health.get('database_raw') or {}).get('path', 'n/a')}` (WAL mode enabled).")

    tab_ev, tab_log = st.tabs(
        [":material/timeline: Mission lifecycle audit log", ":material/terminal: Application log"],
        on_change="rerun",
    )
    if tab_ev.open:
        with tab_ev:
            events = MDB.list_mission_events(limit=80)
            if events:
                st.dataframe(
                    pd.DataFrame(events),
                    hide_index=True,
                    alt="Chronological mission lifecycle state transitions and operator actions",
                )
            else:
                st.caption("No mission lifecycle events recorded yet.")

    if tab_log.open:
        with tab_log:
            lines = MDB.read_recent_logs(max_lines=100)
            if lines:
                st.code("\n".join(lines), language="text")
            else:
                st.caption("Application log is empty.")
