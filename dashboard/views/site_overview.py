"""Page 0: Site Overview — Engineer-first Daylight GIS asset overview, triage queue & inverter mapping."""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Mapping, Optional

import pandas as pd
import streamlit as st

import asset_service as AS
import geo_map_component as GMAP
import mission_db as MDB
import mission_planner_adapter as MPA
from views.design_system import (
    PAGE_CONTROL,
    PAGE_FINDINGS,
    PAGE_PLAN,
    active_theme_type,
    severity_badge_color,
)
from views.helpers import build_map_targets, condition_label, is_defect_class
from views.state_manager import decimate_coord_path
from views.ui_components import empty_state, render_kpi_strip, status_badge_color


def _parse_latlon_lines(raw_text: str) -> List[List[float]]:
    pts: List[List[float]] = []
    for line in (raw_text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        parts = [p.strip() for p in re.split(r"[,;\s]+", s) if p.strip()]
        if len(parts) >= 2:
            try:
                pts.append([float(parts[0]), float(parts[1])])
            except ValueError:
                continue
    return pts


def render_site_overview_page(
    *,
    site_name: str,
    mission_id: str,
    source_label: str,
    source_badge: str,
    mission_status: str,
    drone_connected: bool,
    real: bool,
    tel_df: pd.DataFrame,
    cat_df: pd.DataFrame,
    polygons: Optional[pd.DataFrame],
    geo_state: Optional[Mapping[str, Any]],
    mission: Optional[Mapping[str, Any]],
    current_tel: pd.Series,
    view_frame: int,
    on_open_finding: Callable[[Any], None],
    on_navigate: Callable[[str], None],
) -> None:
    reviews = MDB.get_finding_reviews(mission_id)
    asset_blocks = MDB.list_asset_blocks(site_name=site_name)
    block_tags = AS.tag_targets_with_blocks(cat_df, asset_blocks)
    inv_info = AS.load_inverter_inventory()
    saved_missions = MPA.list_saved_missions()

    # Build enriched summary statistics (strictly from real/active outputs, never fabricated)
    total_assets = len(cat_df) if cat_df is not None else 0
    cov_frac = float(((geo_state or {}).get("coverage") or {}).get("covered_fraction") or 0.0)
    cov_pct = round(100.0 * cov_frac, 1)

    records = cat_df.to_dict("records") if (cat_df is not None and not cat_df.empty) else []
    needs_review: List[Dict[str, Any]] = []
    confirmed_issues = 0
    high_sev_cnt = 0
    open_work_orders: List[Dict[str, Any]] = []

    for r in records:
        cid = r.get("Catalog_ID")
        cid_s = str(cid)
        cond = condition_label(r)
        is_anom = is_defect_class(r.get("Class_Name"), r.get("Panel_Condition"))
        rev = reviews.get(cid_s) or {}
        rev_status = str(rev.get("review_status") or "Pending review")
        sev = str(rev.get("engineering_severity") or "Not Assessed")
        action = str(rev.get("maintenance_action") or "None")
        wo_stat = str(rev.get("work_order_status") or "None")
        blk_grp = (block_tags.get(cid_s) or {}).get("asset_group", "Unmapped block")
        conf = pd.to_numeric(r.get("Confidence"), errors="coerce")

        if is_anom and rev_status == "Pending review":
            needs_review.append({
                "catalog_id": cid,
                "Target": f"#{cid_s}",
                "Condition": cond,
                "Block / Inverter": blk_grp,
                "AI Conf": f"{float(conf) * 100:.0f}%" if pd.notna(conf) else "N/A",
                "Severity": sev,
                "_prio": 0 if cond == "Damaged" else 1,
            })
        if rev_status in ("Confirmed defect", "Maintenance scheduled"):
            confirmed_issues += 1
        if sev.startswith("P1") or sev.startswith("P2"):
            high_sev_cnt += 1
        if wo_stat in ("Open", "Scheduled", "In Progress") or (action not in ("None", "Cleared / No Action", "") and wo_stat != "Closed"):
            open_work_orders.append({
                "catalog_id": cid,
                "Target": f"#{cid_s}",
                "Severity": sev,
                "Action": action,
                "Status": wo_stat if wo_stat != "None" else "Open",
                "Crew": str(rev.get("assigned_to") or "Unassigned"),
                "Due": str(rev.get("due_date") or "—"),
                "Block / Inverter": blk_grp,
            })

    needs_review.sort(key=lambda x: (x["_prio"], str(x["Target"])))
    sev_rank = {
        "P1 — Critical (Safety / Outage)": 0,
        "P2 — High (Damaged Module)": 1,
        "P3 — Medium (Soiling / Output Loss)": 2,
        "P4 — Low (Monitor)": 3,
        "Not Assessed": 4,
    }
    open_work_orders.sort(key=lambda x: (sev_rank.get(x["Severity"], 4), str(x["Target"])))

    # ----------------------------------------------------------------------- #
    # 1. Engineer Action KPI Strip (5 decision-supporting metrics)
    # ----------------------------------------------------------------------- #
    render_kpi_strip(
        [
            {
                "label": "Assets inspected",
                "value": f"{total_assets:,}",
                "delta": f"{cov_pct:.1f}% AOI covered" if cov_frac > 0 else f"{len(asset_blocks)} mapped block(s)",
                "delta_color": "off",
                "help": "Deduplicated solar panels cataloged by Module B and observed camera AOI coverage.",
            },
            {
                "label": "Findings requiring review",
                "value": f"{len(needs_review):,}",
                "delta": "Triage pending" if needs_review else "Queue clear",
                "delta_color": "inverse" if needs_review else "normal",
                "help": "Detected damaged or soiled candidates awaiting engineer verification.",
            },
            {
                "label": "Confirmed issues",
                "value": f"{confirmed_issues:,}",
                "delta": f"{high_sev_cnt} P1/P2 high severity" if high_sev_cnt else "Severity assessed by engineer",
                "delta_color": "inverse" if high_sev_cnt > 0 else "off",
                "help": "Findings verified as confirmed defects or scheduled for maintenance.",
            },
            {
                "label": "Open maintenance actions",
                "value": f"{len(open_work_orders):,}",
                "delta": "Active work orders" if open_work_orders else "No open orders",
                "delta_color": "inverse" if open_work_orders else "off",
                "help": "Outstanding maintenance actions tracked in SQLite (Open / Scheduled / In Progress).",
            },
            {
                "label": "Mission & drone readiness",
                "value": mission_status,
                "delta": f"{len(saved_missions)} saved plan(s) · {'Link OK' if drone_connected else 'Ground replay'}",
                "delta_color": "normal" if drone_connected else "off",
                "help": f"Active data stream: {source_badge} ({source_label}).",
            },
        ],
        columns=5,
    )

    st.space("small")

    # ----------------------------------------------------------------------- #
    # 2. Map-First Daylight GIS Asset Workspace (Left) + Action Queue (Right)
    # ----------------------------------------------------------------------- #
    col_map, col_queue = st.columns([2.15, 1.0], gap="medium")

    with col_map:
        with st.container(horizontal=True, vertical_alignment="center"):
            ov_filter = st.segmented_control(
                "Asset layer filter",
                ["All targets", "Defects & soiled only", "Normal panels only"],
                default="All targets",
                required=True,
                key="ov_map_target_filter",
                label_visibility="collapsed",
            )
            show_cov = st.toggle(
                "Inspection coverage",
                value=bool(st.session_state.get("map_show_coverage", True)),
                key="ov_show_coverage",
            )
            show_blocks = st.toggle(
                "Asset blocks",
                value=bool(st.session_state.get("map_show_blocks", True)),
                key="ov_show_blocks",
            )
            show_route = st.toggle("Flight route", value=True, key="ov_show_route")

        aoi_poly = ((geo_state or {}).get("aoi") or {}).get("polygon_latlon") or []
        rz_list = st.session_state.get("plan_restricted_zones", [])
        targets = build_map_targets(cat_df, polygons, frame_idx=None, real=real, target_filter=ov_filter)
        cov_polys = AS.compute_coverage_footprints(tel_df, mission, max_polys=65) if (show_cov and real) else []

        flight_path = (
            decimate_coord_path(
                [[float(r.Telemetry_Lat), float(r.Telemetry_Lon)] for r in tel_df.itertuples()],
                max_pts=500,
            )
            if (show_route and tel_df is not None and not tel_df.empty)
            else []
        )

        center_lat = float(current_tel["Telemetry_Lat"]) if "Telemetry_Lat" in current_tel else 2.3138
        center_lon = float(current_tel["Telemetry_Lon"]) if "Telemetry_Lon" in current_tel else 102.3190
        drone_info = (
            {
                "lat": center_lat,
                "lon": center_lon,
                "alt": float(current_tel.get("Telemetry_Alt_AGL_m", 0.0)),
                "yaw": float(current_tel.get("Drone_Yaw_deg", 0.0)),
            }
            if not current_tel.empty
            else None
        )

        map_res = GMAP.render_geographical_map(
            mode="monitor",
            height=540,
            center_lat=center_lat,
            center_lon=center_lon,
            zoom=int(st.session_state.get("map_default_zoom", 19)),
            drone=drone_info,
            completed_path=flight_path,
            remaining_path=[],
            aoi_polygon=aoi_poly,
            restricted_zones=rz_list,
            coverage_polygons=cov_polys,
            asset_blocks=asset_blocks if show_blocks else [],
            targets=targets,
            selected_target_id=st.session_state.get("ov_selected_catalog_id"),
            theme_type=active_theme_type(),
            default_layer=str(st.session_state.get("map_default_layer", "satellite")),
            key="site_overview_gis_map",
        )
        if map_res and getattr(map_res, "target_select", None):
            ev = map_res.target_select
            if isinstance(ev, Mapping) and ev.get("catalog_id") is not None:
                st.session_state["ov_selected_catalog_id"] = ev["catalog_id"]

        st.caption(
            f"Site: **{site_name}** · Mode: **{source_badge}** · "
            f"Coverage footprints: `{len(cov_polys)}` projected camera swaths · "
            "Click any solar panel on the map to inspect its evidence or assign maintenance."
        )

        # Selected Asset Quick Action Card (below map)
        sel_id = st.session_state.get("ov_selected_catalog_id")
        if sel_id is not None and cat_df is not None and not cat_df.empty:
            hit = cat_df[cat_df["Catalog_ID"].astype(str) == str(sel_id)]
            if not hit.empty:
                tr = hit.iloc[0].to_dict()
                cid_s = str(tr["Catalog_ID"])
                cond = condition_label(tr)
                rev = reviews.get(cid_s) or {}
                sev = str(rev.get("engineering_severity") or "Not Assessed")
                rev_st = str(rev.get("review_status") or "Pending review")
                act = str(rev.get("maintenance_action") or "None")
                blk_grp = (block_tags.get(cid_s) or {}).get("asset_group", "Unmapped block")
                conf_v = pd.to_numeric(tr.get("Confidence"), errors="coerce")

                with st.container(border=True):
                    top_l, top_r = st.columns([2.1, 1.0], vertical_alignment="center")
                    top_l.markdown(
                        f"**Asset #{cid_s}** · :{status_badge_color(cond)}-badge[{cond}] "
                        f":{severity_badge_color(sev)}-badge[Severity: {sev.split('—')[0].strip()}] · `{blk_grp}`"
                    )
                    top_r.button(
                        "Open Evidence & Review",
                        type="primary",
                        icon=":material/fact_check:",
                        width="stretch",
                        on_click=on_open_finding,
                        args=(tr["Catalog_ID"],),
                        key="ov_open_selected_finding",
                    )
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("AI Confidence", f"{float(conf_v) * 100:.0f}%" if pd.notna(conf_v) else "N/A")
                    c2.metric("Review Status", rev_st)
                    c3.metric("Maintenance Action", act)
                    c4.metric(
                        "WGS84 Location",
                        f"{float(tr['Estimated_Latitude']):.5f}, {float(tr['Estimated_Longitude']):.5f}",
                    )

    with col_queue:
        with st.container(border=True):
            st.markdown("**:material/assignment_late: Engineer Action Queue**")
            tab_rev, tab_wo = st.tabs(
                [f"Needs review ({len(needs_review)})", f"Work orders ({len(open_work_orders)})"],
                on_change="rerun",
            )

            if tab_rev.open:
                with tab_rev:
                    if not needs_review:
                        st.success("All detected anomaly candidates have been reviewed.")
                    else:
                        st.caption("Prioritized visual RGB anomalies awaiting engineer verification.")
                        preview_df = pd.DataFrame(
                            [{k: r[k] for k in ("Target", "Condition", "Block / Inverter", "AI Conf")} for r in needs_review[:25]]
                        )
                        st.dataframe(
                            preview_df,
                            hide_index=True,
                            height=270,
                            alt="Unreviewed solar panel anomaly queue prioritized by condition",
                        )
                        pick_i = st.selectbox(
                            "Select finding to inspect",
                            options=list(range(min(len(needs_review), 50))),
                            format_func=lambda i: (
                                f"{needs_review[i]['Target']} · {needs_review[i]['Condition']} "
                                f"({needs_review[i]['Block / Inverter']})"
                            ),
                            key="ov_queue_pick",
                        )
                        st.button(
                            "Review evidence & set severity",
                            type="primary",
                            icon=":material/fact_check:",
                            width="stretch",
                            on_click=on_open_finding,
                            args=(needs_review[pick_i]["catalog_id"],),
                            key="ov_queue_open_btn",
                        )

            if tab_wo.open:
                with tab_wo:
                    if not open_work_orders:
                        st.info(
                            "No open maintenance work orders yet. Assign an action & severity in **Inspection Review**.",
                            icon=":material/engineering:",
                        )
                    else:
                        wo_df = pd.DataFrame(
                            [
                                {k: r[k] for k in ("Target", "Severity", "Action", "Status", "Crew", "Due")}
                                for r in open_work_orders[:25]
                            ]
                        )
                        st.dataframe(
                            wo_df,
                            hide_index=True,
                            height=270,
                            alt="Active solar farm maintenance work orders ordered by engineering severity",
                        )
                        wo_pick = st.selectbox(
                            "Open work order record",
                            options=list(range(min(len(open_work_orders), 50))),
                            format_func=lambda i: (
                                f"{open_work_orders[i]['Target']} · {open_work_orders[i]['Action']} "
                                f"[{open_work_orders[i]['Status']}]"
                            ),
                            key="ov_wo_pick",
                        )
                        st.button(
                            "Open work order in Review",
                            icon=":material/open_in_new:",
                            width="stretch",
                            on_click=on_open_finding,
                            args=(open_work_orders[wo_pick]["catalog_id"],),
                            key="ov_wo_open_btn",
                        )

        # Quick Operational Workspace Jumps (clean large touch targets)
        with st.container(border=True):
            st.markdown("**:material/alt_route: Operational Workspaces**")
            q1, q2 = st.columns(2)
            q1.button(
                "Live Drone Ops",
                icon=":material/flight_takeoff:",
                width="stretch",
                on_click=on_navigate,
                args=(PAGE_CONTROL,),
                key="ov_go_live_ops",
            )
            q2.button(
                "Plan Mission",
                icon=":material/edit_location_alt:",
                width="stretch",
                on_click=on_navigate,
                args=(PAGE_PLAN,),
                key="ov_go_plan",
            )
            st.button(
                "Open Full Inspection Review",
                icon=":material/fact_check:",
                width="stretch",
                on_click=on_navigate,
                args=(PAGE_FINDINGS,),
                key="ov_go_findings",
            )

    st.space("small")

    # ----------------------------------------------------------------------- #
    # 3. Block & Inverter Asset Inventory + SQLite GIS Block Mapping
    # ----------------------------------------------------------------------- #
    tab_scada, tab_blocks = st.tabs(
        [
            f":material/electrical_services: SCADA Inverter Inventory — Module D ({inv_info.get('total_inverters', 0)} units)",
            f":material/grid_view: Site Block-to-Inverter Mapping ({len(asset_blocks)} mapped)",
        ],
        on_change="rerun",
    )

    if tab_scada.open:
        with tab_scada:
            if not inv_info.get("available"):
                empty_state(
                    "Module D inverter inventory CSV not found",
                    "Place inverter_health_summary.csv in module_d/data/ to view cluster and inverter health rollups.",
                    icon=":material/electrical_services:",
                )
            else:
                st.caption(
                    f"Real SCADA inverter health inventory from `module_d/data/inverter_health_summary.csv`: "
                    f"**{inv_info['total_clusters']} clusters**, **{inv_info['total_inverters']} inverters** "
                    f"({inv_info['underperf_inverters']} with recorded underperformance days). "
                    "Inverters have no GPS coordinates in CSV — bind them to site polygons in the **Block-to-Inverter Mapping** tab to link aerial findings."
                )
                s1, s2 = st.columns([1.35, 1.0], gap="medium")
                with s1:
                    st.markdown("**Cluster health rollup (ranked by underperformance days)**")
                    st.dataframe(
                        inv_info["cluster_df"],
                        hide_index=True,
                        height=280,
                        alt="Module D solar farm cluster inverter health summary",
                    )
                with s2:
                    st.markdown("**Top underperforming inverters**")
                    top_inv = (
                        inv_info["raw_df"]
                        .sort_values(["Underperf_Days", "Point_Anomaly_Count"], ascending=False)
                        .head(20)
                    )
                    st.dataframe(
                        top_inv,
                        hide_index=True,
                        height=280,
                        alt="Top underperforming solar plant inverters from Module D SCADA records",
                    )

    if tab_blocks.open:
        with tab_blocks:
            st.caption(
                "Map real solar farm block polygons to Module D `Cluster` and `Inverter` IDs. "
                "Geolocated panels inside each polygon automatically inherit that Block/Inverter tag across Site Overview, Inspection Review, and exported reports."
            )
            b_left, b_right = st.columns([1.15, 1.0], gap="medium")

            with b_left:
                if asset_blocks:
                    # Count panels inside each mapped block
                    blk_counts: Dict[str, int] = {}
                    for info in block_tags.values():
                        bn = info.get("block_name")
                        if bn and bn != "Unmapped":
                            blk_counts[bn] = blk_counts.get(bn, 0) + 1
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Block ID": b["block_id"],
                                    "Block Name": b["block_name"],
                                    "Cluster": b["cluster_id"] or "—",
                                    "Inverter": b["inverter_id"] or "—",
                                    "Panels Inside": blk_counts.get(b["block_name"], 0),
                                    "Vertices": len(b.get("polygon") or []),
                                }
                                for b in asset_blocks
                            ]
                        ),
                        hide_index=True,
                        alt="Engineer-mapped solar farm asset blocks linked to Cluster and Inverter IDs",
                    )
                    del_col1, del_col2 = st.columns([1.8, 1.0], vertical_alignment="bottom")
                    del_id = del_col1.selectbox(
                        "Remove mapped block",
                        options=[b["block_id"] for b in asset_blocks],
                        key="ov_del_block_sel",
                    )
                    if del_col2.button("Delete block", icon=":material/delete:", width="stretch", key="ov_del_block_btn"):
                        MDB.delete_asset_block(del_id)
                        st.toast(f"Deleted block '{del_id}'.")
                        st.rerun()
                else:
                    empty_state(
                        "No site asset blocks mapped yet",
                        "Create your first Block-to-Inverter mapping on the right (you can pre-fill the active site AOI polygon with one click).",
                        icon=":material/grid_view:",
                    )

            with b_right:
                default_poly_txt = "\n".join(f"{float(p[0]):.7f}, {float(p[1]):.7f}" for p in aoi_poly)
                cluster_opts = ["(Unassigned)"] + list(inv_info.get("clusters") or [])
                inverter_opts = ["(Unassigned)"] + list(inv_info.get("inverters") or [])

                with st.form("ov_block_map_form", border=True):
                    st.markdown("**Add or update Block-to-Inverter mapping**")
                    f_id = st.text_input("Block ID", value="BLK_A", help="Short unique identifier, e.g. BLK_A")
                    f_name = st.text_input("Block Name", value="Block A — Primary Array")
                    fc1, fc2 = st.columns(2)
                    f_cluster = fc1.selectbox("Module D Cluster", options=cluster_opts)
                    f_inv = fc2.selectbox("Module D Inverter", options=inverter_opts)
                    f_poly = st.text_area(
                        "Block boundary vertices (WGS84 `lat, lon` per line)",
                        value=default_poly_txt,
                        height=110,
                        help="Pre-filled from the active site AOI boundary; edit corners to define sub-blocks.",
                    )
                    f_notes = st.text_input("Engineering notes", placeholder="e.g. Strings 1–12 fed to AC13-IVR02")
                    saved_blk = st.form_submit_button(
                        "Save block mapping",
                        type="primary",
                        icon=":material/save:",
                        width="stretch",
                    )
                    if saved_blk:
                        pts = _parse_latlon_lines(f_poly)
                        if not f_id.strip() or not f_name.strip():
                            st.warning("Provide both a Block ID and Block Name.")
                        elif len(pts) < 3:
                            st.warning("Provide at least 3 valid `lat, lon` coordinate rows to form a block polygon.")
                        else:
                            MDB.upsert_asset_block(
                                f_id.strip(),
                                f_name.strip(),
                                pts,
                                site_name=site_name,
                                cluster_id="" if f_cluster == "(Unassigned)" else f_cluster,
                                inverter_id="" if f_inv == "(Unassigned)" else f_inv,
                                notes=f_notes.strip(),
                            )
                            st.toast(f"Saved asset block '{f_name.strip()}'.")
                            st.rerun()
