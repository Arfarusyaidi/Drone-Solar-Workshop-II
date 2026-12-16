"""Page 4: Mission History — Searchable mission archive, reports, and lazy-loaded Module C / D archives."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

import pandas as pd
import streamlit as st

import mission_db as MDB
import mission_planner_adapter as MPA
from module_c_view import render_module_c_section
from module_d_backup import render_backup_data_section
from views.helpers import fmt_duration
from views.ui_components import empty_state, render_mission_summary_grid, status_badge_color


@st.dialog("Mission Record Details")
def _mission_detail_dialog(record: Mapping[str, Any], on_load_saved_plan: Callable[[Dict[str, Any]], None]) -> None:
    mid = str(record.get("mission_id") or "N/A")
    status = str(record.get("status") or "READY")
    bcol = status_badge_color(status)
    st.markdown(f"### Mission `{mid}`  :{bcol}-badge[{status}]")
    st.caption(
        f"Solar farm: **{record.get('site_name', 'Not available')}** · "
        f"Drone: `{record.get('drone_id', 'SCOUT_01')}` · Saved: `{record.get('saved_at', 'Not available')}`"
    )
    metrics = record.get("metrics") or {}
    if metrics:
        render_mission_summary_grid(metrics)

    events = MDB.list_mission_events(mid, limit=20)
    if events:
        st.markdown("**Lifecycle audit trail**")
        st.dataframe(
            pd.DataFrame(events),
            hide_index=True,
            alt=f"Lifecycle events for mission {mid}",
        )

    c1, c2 = st.columns(2)
    if c1.button(
        "Open in Plan Mission",
        type="primary",
        icon=":material/open_in_browser:",
        width="stretch",
        key=f"dlg_load_plan_{mid}",
    ):
        on_load_saved_plan(dict(record))
        st.rerun()
    if c2.button("Close", width="stretch", key=f"dlg_close_hist_{mid}"):
        st.rerun()


def render_history_page(
    *,
    tel_df: pd.DataFrame,
    cat_df: pd.DataFrame,
    view_frame: int,
    summary: Optional[Mapping[str, Any]],
    geojson_raw: Optional[Mapping[str, Any]],
    constraints: Optional[Mapping[str, Any]],
    on_load_saved_plan: Callable[[Dict[str, Any]], None],
) -> None:
    tab_runs, tab_tel, tab_plant = st.tabs(
        [
            ":material/folder_open: Saved missions & reports",
            ":material/radar: Flight telemetry (Module C)",
            ":material/bolt: Solar plant & inverter analytics (Module D)",
        ],
        on_change="rerun",
    )

    if tab_runs.open:
        with tab_runs:
            active_mid = str((summary or {}).get("mission_id") or "")
            active_det_count = int((summary or {}).get("geojson_features", len(cat_df))) if summary else len(cat_df)

            if summary:
                with st.container(border=True):
                    st.markdown("**:material/verified: Active pipeline run (`outputs/`)**")
                    with st.grid(4, gap="small"):
                        st.metric("Mission ID", str(summary.get("mission_id", "Not available")), border=True)
                        st.metric("Georeferenced targets", active_det_count, border=True)
                        st.metric("Invalid packets", int(summary.get("rejected_invalid_packet", 0)), border=True)
                        st.metric("Tracker mode", str((summary.get("tracker") or {}).get("mode", "Not available")), border=True)
                    st.caption(f"Module A source: `{summary.get('module_a_source', 'Not available')}`")
                    with st.container(horizontal=True):
                        st.download_button(
                            "Export catalog CSV",
                            icon=":material/download:",
                            data=cat_df.to_csv(index=False).encode("utf-8"),
                            file_name="module_b_catalog_report.csv",
                            mime="text/csv",
                            key="hist_dl_csv",
                        )
                        if geojson_raw:
                            st.download_button(
                                "Export GeoJSON",
                                icon=":material/map:",
                                data=json.dumps(geojson_raw, indent=2).encode("utf-8"),
                                file_name="module_b_inventory.geojson",
                                mime="application/geo+json",
                                key="hist_dl_gj",
                            )
                        if constraints:
                            st.download_button(
                                "Export constraints JSON",
                                icon=":material/tune:",
                                data=json.dumps(constraints, indent=2).encode("utf-8"),
                                file_name="module_b_mission_constraints.json",
                                mime="application/json",
                                key="hist_dl_mc",
                            )

            # --------------------------------------------------------------- #
            # Searchable, Filterable, Sortable Mission Management Table
            # --------------------------------------------------------------- #
            saved = MPA.list_saved_missions()
            st.subheader(f"Mission management archive ({len(saved)})", icon=":material/table_rows:")

            if not saved:
                empty_state(
                    "No mission records saved yet",
                    "Create and save an inspection mission on the Plan Mission page to populate Mission History.",
                    icon=":material/folder_off:",
                )
            else:
                with st.container(border=True):
                    f1, f2, f3, f4 = st.columns([1.4, 1.0, 1.0, 1.0], vertical_alignment="bottom")
                    q_search = f1.text_input(
                        "Search missions",
                        placeholder="Mission ID, name, or solar farm...",
                        key="hist_search_q",
                    )
                    all_statuses = sorted({str(s.get("status", "READY")) for s in saved})
                    sel_status = f2.multiselect(
                        "Completion status",
                        all_statuses,
                        default=all_statuses,
                        key="hist_status_flt",
                    )
                    all_drones = sorted({str(s.get("drone_id", "SCOUT_01")) for s in saved})
                    sel_drone = f3.multiselect(
                        "Drone",
                        all_drones,
                        default=all_drones,
                        key="hist_drone_flt",
                    )
                    sort_by = f4.selectbox(
                        "Sort by",
                        ["Date (newest)", "Date (oldest)", "Mission ID (A–Z)", "Duration (longest)", "Status"],
                        key="hist_sort_by",
                    )

                records_enriched = []
                for s in saved:
                    mid = str(s.get("mission_id") or "")
                    m_info = s.get("mission") or {}
                    metrics = s.get("metrics") or {}
                    dur_s = float(metrics.get("estimated_duration_s") or 0.0)
                    det_cnt = active_det_count if (active_mid and mid == active_mid) else metrics.get("detection_count")
                    records_enriched.append(
                        {
                            "_raw": s,
                            "Mission ID": mid,
                            "Mission Name": str(m_info.get("name") or mid),
                            "Solar Farm": str(s.get("site_name") or "Not available"),
                            "Date": str(s.get("saved_at") or "Not available"),
                            "Drone": str(s.get("drone_id") or "SCOUT_01"),
                            "Duration": fmt_duration(dur_s) if dur_s > 0 else "Not available",
                            "_dur_s": dur_s,
                            "Completion Status": str(s.get("status") or "READY"),
                            "Detection Count": int(det_cnt) if det_cnt is not None else "Not available",
                        }
                    )

                filtered = [
                    r
                    for r in records_enriched
                    if r["Completion Status"] in sel_status
                    and r["Drone"] in sel_drone
                    and (
                        not q_search.strip()
                        or q_search.strip().lower() in r["Mission ID"].lower()
                        or q_search.strip().lower() in r["Mission Name"].lower()
                        or q_search.strip().lower() in r["Solar Farm"].lower()
                    )
                ]

                if sort_by == "Date (oldest)":
                    filtered.sort(key=lambda r: r["Date"])
                elif sort_by == "Mission ID (A–Z)":
                    filtered.sort(key=lambda r: r["Mission ID"].lower())
                elif sort_by == "Duration (longest)":
                    filtered.sort(key=lambda r: r["_dur_s"], reverse=True)
                elif sort_by == "Status":
                    filtered.sort(key=lambda r: r["Completion Status"])
                else:
                    filtered.sort(key=lambda r: r["Date"], reverse=True)

                if not filtered:
                    st.info("No saved missions match the selected search or filter criteria.")
                else:
                    disp_cols = [
                        "Mission ID",
                        "Mission Name",
                        "Solar Farm",
                        "Date",
                        "Drone",
                        "Duration",
                        "Completion Status",
                        "Detection Count",
                    ]
                    hist_df = pd.DataFrame([{k: r[k] for k in disp_cols} for r in filtered])
                    st.dataframe(hist_df, hide_index=True, alt="Searchable solar farm mission management history")

                    a1, a2, a3, a4 = st.columns([1.8, 0.9, 1.0, 0.9], vertical_alignment="bottom")
                    pick = a1.selectbox(
                        "Select mission record",
                        options=list(range(len(filtered))),
                        format_func=lambda i: (
                            f"{filtered[i]['Mission ID']} [{filtered[i]['Completion Status']}] — {filtered[i]['Solar Farm']}"
                        ),
                        key="hist_saved_select",
                    )
                    if a2.button("View details", icon=":material/visibility:", width="stretch", key="hist_view_details_btn"):
                        _mission_detail_dialog(filtered[pick]["_raw"], on_load_saved_plan)
                    a3.button(
                        "Open in Planner",
                        icon=":material/open_in_browser:",
                        type="primary",
                        on_click=on_load_saved_plan,
                        args=(filtered[pick]["_raw"],),
                        width="stretch",
                        key="hist_load_btn",
                    )
                    a4.download_button(
                        "Export CSV",
                        icon=":material/download:",
                        data=hist_df.to_csv(index=False).encode("utf-8"),
                        file_name="mission_history_export.csv",
                        mime="text/csv",
                        width="stretch",
                        key="hist_export_table_csv",
                    )

            # --------------------------------------------------------------- #
            # Generated Inspection Reports Archive (with direct file downloads)
            # --------------------------------------------------------------- #
            reports = MDB.list_reports(limit=30)
            st.subheader(f"Generated inspection reports ({len(reports)})", icon=":material/picture_as_pdf:")
            if reports:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Report ID": r["id"],
                                "Mission": r["mission_id"],
                                "Solar Farm": r["site_name"],
                                "Format": r["format"],
                                "Created": r["created_at"],
                                "File": r["file_path"],
                            }
                            for r in reports
                        ]
                    ),
                    hide_index=True,
                    alt="History of generated PDF and CSV solar inspection reports",
                )
                r1, r2 = st.columns([2.2, 1.0], vertical_alignment="bottom")
                rep_idx = r1.selectbox(
                    "Open or export a saved report",
                    options=list(range(len(reports))),
                    format_func=lambda i: (
                        f"#{reports[i]['id']} · {reports[i]['mission_id']} ({reports[i]['format']}) — {reports[i]['created_at']}"
                    ),
                    key="hist_report_select",
                )
                rep_path = Path(str(reports[rep_idx].get("file_path") or ""))
                if rep_path.is_file():
                    mime = "application/pdf" if rep_path.suffix.lower() == ".pdf" else "text/csv"
                    r2.download_button(
                        f"Download {rep_path.suffix.upper().lstrip('.') or 'file'}",
                        icon=":material/download:",
                        data=rep_path.read_bytes(),
                        file_name=rep_path.name,
                        mime=mime,
                        width="stretch",
                        key=f"hist_dl_rep_{reports[rep_idx]['id']}",
                    )
                else:
                    r2.caption("Report file not found on local disk.")
            else:
                st.caption("No reports generated yet. Generate a PDF report on the **Inspection Findings** page.")

    if tab_tel.open:
        with tab_tel:
            render_module_c_section(tel_df=tel_df, frame_idx=view_frame)

    if tab_plant.open:
        with tab_plant:
            render_backup_data_section()
