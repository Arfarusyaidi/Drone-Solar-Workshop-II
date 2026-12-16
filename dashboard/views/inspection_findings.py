"""Page 3: Inspection Review — Evidence-first anomaly triage, severity, work orders & historical recurrence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import asset_service as AS
import geo_map_component as GMAP
import mission_db as MDB
import module_a_view as mod_a_view
import module_b_view as mod_b_view
import report_service as RS
from views.design_system import (
    MAINTENANCE_ACTION_OPTIONS,
    SEVERITY_OPTIONS,
    WORK_ORDER_STATUS_OPTIONS,
    active_theme_type,
    severity_badge_color,
)
from views.helpers import (
    FINDING_CATEGORIES,
    REVIEW_OPTIONS,
    build_frame_timestamp_map,
    build_map_targets,
    condition_label,
    finding_category,
)
from views.ui_components import empty_state, render_kpi_strip


def render_findings_page(
    *,
    real: bool,
    source_label: str,
    cat_df: pd.DataFrame,
    det_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    tel_df: pd.DataFrame,
    polygons: Optional[pd.DataFrame],
    geo_state: Optional[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
    summary: Optional[Mapping[str, Any]],
    constraints: Optional[Mapping[str, Any]],
    geojson_raw: Optional[Mapping[str, Any]],
    images: Mapping[int, Any],
    image_size: Optional[tuple],
    view_frame: int,
    cur_packet: Optional[Mapping[str, Any]],
    site_name: str = "",
    active_out_dir: Optional[Path] = None,
) -> None:
    mission_id = str((geo_state or {}).get("mission_id") or st.session_state.get("mc_mission_id", "REAL_001"))
    reviews_full = MDB.get_finding_reviews(mission_id)
    asset_blocks = MDB.list_asset_blocks(site_name=site_name or None)
    block_tags = AS.tag_targets_with_blocks(cat_df, asset_blocks)

    work = cat_df.copy()
    if not work.empty:
        records = work.to_dict("records")
        ts_map = build_frame_timestamp_map(tel_df)
        work["Condition"] = [condition_label(r) for r in records]
        work["Category"] = [finding_category(r) for r in records]
        cids_s = [str(cid) for cid in work["Catalog_ID"]]
        work["Review_Status"] = [(reviews_full.get(c) or {}).get("review_status", "Pending review") for c in cids_s]
        work["Engineering_Severity"] = [
            (reviews_full.get(c) or {}).get("engineering_severity", "Not Assessed") for c in cids_s
        ]
        work["Maintenance_Action"] = [(reviews_full.get(c) or {}).get("maintenance_action", "None") for c in cids_s]
        work["Work_Order_Status"] = [(reviews_full.get(c) or {}).get("work_order_status", "None") for c in cids_s]
        work["Asset_Block"] = [(block_tags.get(c) or {}).get("asset_group", "Unmapped block") for c in cids_s]
        work["Confidence_num"] = pd.to_numeric(work.get("Confidence"), errors="coerce")
        ts_col = []
        for r in records:
            ff_num = pd.to_numeric(r.get("First_Frame"), errors="coerce")
            ts_col.append(ts_map.get(int(ff_num), "Not available") if pd.notna(ff_num) else "Not available")
        work["Timestamp"] = ts_col

    # ----------------------------------------------------------------------- #
    # Top Action-Oriented Inspection Review KPI Strip
    # ----------------------------------------------------------------------- #
    total_n = len(work)
    cat_counts = {c: int((work["Category"] == c).sum()) if total_n else 0 for c in FINDING_CATEGORIES}
    rev_n = int((work["Review_Status"] != "Pending review").sum()) if total_n else 0
    high_sev_n = (
        int(work["Engineering_Severity"].astype(str).str.startswith(("P1", "P2")).sum()) if total_n else 0
    )
    open_wo_n = (
        int(work["Work_Order_Status"].isin(["Open", "Scheduled", "In Progress"]).sum()) if total_n else 0
    )

    render_kpi_strip(
        [
            {"label": "Normal panels", "value": f"{cat_counts['Normal panels']:,}", "delta": f"{total_n:,} total tracked", "delta_color": "off"},
            {
                "label": "Damaged panels",
                "value": f"{cat_counts['Damaged panels']:,}",
                "delta": "Inspect priority" if cat_counts["Damaged panels"] > 0 else "None",
                "delta_color": "inverse" if cat_counts["Damaged panels"] > 0 else "off",
            },
            {
                "label": "Soiled / other anomalies",
                "value": f"{cat_counts['Other anomalies'] + cat_counts['Possible hotspots']:,}",
                "delta": "RGB visual check (no IR)",
                "delta_color": "off",
                "help": "Ordinary RGB imagery cannot confirm thermal hotspots without a radiometric IR payload.",
            },
            {
                "label": "High severity (P1/P2)",
                "value": f"{high_sev_n:,}",
                "delta": f"{rev_n:,}/{total_n:,} reviewed",
                "delta_color": "inverse" if high_sev_n > 0 else "off",
                "help": "Human-assessed Engineering Severity (strictly separate from YOLO AI confidence).",
            },
            {
                "label": "Open work orders",
                "value": f"{open_wo_n:,}",
                "delta": "Maintenance tracked" if open_wo_n else "None scheduled",
                "delta_color": "inverse" if open_wo_n > 0 else "off",
            },
        ],
        columns=5,
    )

    st.caption(
        f"Source: **{source_label}** · AI confidence indicates visual model certainty only; "
        "**Engineering Severity** and **Maintenance Actions** are assessed independently by the solar engineer. "
        "RGB imagery cannot confirm thermal hotspots without an IR camera."
    )

    # ----------------------------------------------------------------------- #
    # Fast O(N) Filter Bar: Category, Review Status, Engineering Severity, Block, Min AI Conf, Search
    # ----------------------------------------------------------------------- #
    with st.container(border=True):
        f1, f2, f3 = st.columns([1.8, 1.1, 1.1], vertical_alignment="bottom")
        active_cats = [c for c in FINDING_CATEGORIES if (not work.empty and c in work["Category"].values)] or FINDING_CATEGORIES
        sel_cats = f1.pills(
            "Detection category",
            FINDING_CATEGORIES,
            selection_mode="multi",
            default=active_cats,
            key="find_cat_pills",
        )
        sel_revs = f2.multiselect(
            "Review status",
            REVIEW_OPTIONS,
            default=REVIEW_OPTIONS,
            key="find_rev_ms",
        )
        sel_sevs = f3.multiselect(
            "Engineering severity",
            SEVERITY_OPTIONS,
            default=SEVERITY_OPTIONS,
            key="find_sev_ms",
        )

        f4, f5, f6 = st.columns([1.1, 1.0, 1.2], vertical_alignment="bottom")
        block_opts = ["All blocks"] + (
            sorted(work["Asset_Block"].dropna().astype(str).unique().tolist()) if not work.empty else []
        )
        sel_block = f4.selectbox("Block / Inverter group", options=block_opts, key="find_block_sel")
        min_conf = f5.slider("Min AI confidence", 0.0, 1.0, 0.0, 0.05, key="find_min_conf")
        search_q = f6.text_input("Search ID / track / block / note", placeholder="e.g. 12, P003, or Block A", key="find_search")

    filtered = work.copy()
    if not filtered.empty:
        if sel_cats:
            filtered = filtered[filtered["Category"].isin(sel_cats)]
        if sel_revs:
            filtered = filtered[filtered["Review_Status"].isin(sel_revs)]
        if sel_sevs:
            filtered = filtered[filtered["Engineering_Severity"].isin(sel_sevs)]
        if sel_block != "All blocks":
            filtered = filtered[filtered["Asset_Block"] == sel_block]
        filtered = filtered[filtered["Confidence_num"].fillna(1.0) >= min_conf]
        if search_q.strip():
            q = search_q.strip().lower()
            mask = (
                filtered["Catalog_ID"].astype(str).str.lower().str.contains(q, na=False)
                | filtered.get("Track_ID", pd.Series("", index=filtered.index)).astype(str).str.lower().str.contains(q, na=False)
                | filtered.get("A_Panel_IDs", pd.Series("", index=filtered.index)).astype(str).str.lower().str.contains(q, na=False)
                | filtered["Condition"].astype(str).str.lower().str.contains(q, na=False)
                | filtered["Category"].astype(str).str.lower().str.contains(q, na=False)
                | filtered["Asset_Block"].astype(str).str.lower().str.contains(q, na=False)
                | filtered["Maintenance_Action"].astype(str).str.lower().str.contains(q, na=False)
            )
            filtered = filtered[mask]

    if filtered.empty:
        empty_state(
            "No detections match the active filters",
            "Adjust the detection category, review status, engineering severity, block, confidence threshold, or search query above.",
            icon=":material/filter_alt_off:",
        )
    else:
        filtered_records = filtered.to_dict("records")
        row_by_id = {r["Catalog_ID"]: r for r in filtered_records}
        label_map = {
            r["Catalog_ID"]: (
                f"Target #{r['Catalog_ID']} — {r['Condition']} "
                f"[{str(r['Engineering_Severity']).split('—')[0].strip()} · {r['Review_Status']} · {r['Asset_Block']}]"
            )
            for r in filtered_records
        }
        id_list = [r["Catalog_ID"] for r in filtered_records]
        id_set = set(id_list)
        default_id = st.session_state.get("findings_selected_id")
        idx_sel = id_list.index(default_id) if default_id in id_set else 0

        # Synchronized Workspace: Left (Finding List + Map) | Right (Evidence-First Assessment Panel)
        col_left, col_ev = st.columns([1.15, 1.15], gap="medium")

        with col_left:
            chosen_id = st.selectbox(
                "Active inspection finding",
                options=id_list,
                index=idx_sel,
                format_func=lambda cid: label_map.get(cid, f"Target #{cid}"),
                key="findings_select_box",
            )
            st.session_state["findings_selected_id"] = chosen_id

            display_cols = [
                c
                for c in (
                    "Catalog_ID",
                    "Asset_Block",
                    "Condition",
                    "Confidence",
                    "Engineering_Severity",
                    "Review_Status",
                    "Maintenance_Action",
                    "Work_Order_Status",
                    "Timestamp",
                )
                if c in filtered.columns
            ]
            st.dataframe(
                filtered[display_cols],
                hide_index=True,
                height=310,
                alt="Filtered solar panel inspection findings with engineering severity and work-order status",
            )

            row = row_by_id[chosen_id]
            lat_v = pd.to_numeric(row.get("Estimated_Latitude"), errors="coerce")
            lon_v = pd.to_numeric(row.get("Estimated_Longitude"), errors="coerce")

            with st.container(border=True):
                st.markdown(f"**:material/location_on: Asset Location — Target #{chosen_id}** (`{row.get('Asset_Block', 'Unmapped block')}`)")
                if pd.isna(lat_v) or pd.isna(lon_v):
                    st.info("Geographic location not available for this detection.", icon=":material/location_off:")
                else:
                    map_targets = build_map_targets(filtered, polygons, frame_idx=None, real=real, target_filter="All targets")
                    map_res = GMAP.render_geographical_map(
                        mode="monitor",
                        height=380,
                        center_lat=float(lat_v),
                        center_lon=float(lon_v),
                        focus_point=[float(lat_v), float(lon_v)],
                        focus_seq=int(chosen_id) if str(chosen_id).isdigit() else 1,
                        zoom=20,
                        aoi_polygon=((geo_state or {}).get("aoi") or {}).get("polygon_latlon") or [],
                        asset_blocks=asset_blocks,
                        targets=map_targets,
                        selected_target_id=chosen_id,
                        theme_type=active_theme_type(),
                        default_layer=str(st.session_state.get("map_default_layer", "satellite")),
                        key="findings_locate_map",
                    )
                    if map_res and getattr(map_res, "target_select", None):
                        ev = map_res.target_select
                        if isinstance(ev, Mapping) and ev.get("catalog_id") in id_set and ev.get("catalog_id") != chosen_id:
                            st.session_state["findings_selected_id"] = ev["catalog_id"]
                            st.rerun()

        with col_ev:
            row = row_by_id[chosen_id]
            cid_s = str(chosen_id)
            cond = row["Condition"]
            cat_lbl = row["Category"]
            rev_rec = reviews_full.get(cid_s) or {}
            cur_rev = str(rev_rec.get("review_status") or "Pending review")
            cur_sev = str(rev_rec.get("engineering_severity") or "Not Assessed")
            cur_act = str(rev_rec.get("maintenance_action") or "None")
            cur_wo = str(rev_rec.get("work_order_status") or "None")
            cur_crew = str(rev_rec.get("assigned_to") or "")
            cur_due = str(rev_rec.get("due_date") or "")
            cur_note = str(rev_rec.get("notes") or "")

            bcol = "red" if cat_lbl == "Damaged panels" else ("orange" if cat_lbl != "Normal panels" else "green")
            scol = severity_badge_color(cur_sev)
            dec = int(st.session_state.get("pref_coord_decimals", 6))

            with st.container(border=True):
                st.markdown(
                    f"### Target #{chosen_id}  :{bcol}-badge[{cond}]  :{scol}-badge[Severity: {cur_sev.split('—')[0].strip()}]"
                )
                st.caption(
                    f"Block / Inverter: **{row.get('Asset_Block', 'Unmapped block')}** · "
                    f"Tracking ID: `{row.get('Track_ID', 'Not available')}` · "
                    f"Module A ID(s): `{row.get('A_Panel_IDs') or 'Not available'}`"
                )
                st.caption(
                    f"Timestamp: `{row.get('Timestamp', 'Not available')}` · "
                    f"Frames: `{row.get('First_Frame', 'N/A')}–{row.get('Last_Frame', 'N/A')}` · "
                    f"Verification: `{row.get('Verification_State', 'Not available')}`"
                )

                # Strictly separated AI Detection metrics vs Engineering Assessment
                conf_v = pd.to_numeric(row.get("Confidence"), errors="coerce")
                w_m = pd.to_numeric(row.get("Width_m"), errors="coerce")
                l_m = pd.to_numeric(row.get("Length_m"), errors="coerce")
                sig = pd.to_numeric(row.get("Position_Sigma_cm"), errors="coerce")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("AI Confidence", f"{float(conf_v) * 100:.0f}%" if pd.notna(conf_v) else "N/A", border=True)
                m2.metric("Eng. Severity", cur_sev.split("—")[0].strip(), border=True)
                m3.metric(
                    "Panel Size",
                    f"{float(w_m):.2f} × {float(l_m):.2f} m" if (pd.notna(w_m) and pd.notna(l_m)) else "N/A",
                    border=True,
                )
                m4.metric("1σ GPS Uncert.", f"±{float(sig):.1f} cm" if pd.notna(sig) else "N/A", border=True)

                lat_v = pd.to_numeric(row.get("Estimated_Latitude"), errors="coerce")
                lon_v = pd.to_numeric(row.get("Estimated_Longitude"), errors="coerce")
                if pd.notna(lat_v) and pd.notna(lon_v):
                    st.markdown(f"**WGS84 location:** `{float(lat_v):.{dec}f}, {float(lon_v):.{dec}f}`")
                else:
                    st.markdown("**WGS84 location:** `Not available`")

                # Side-by-Side Original RGB vs Annotated YOLO26n Evidence
                ff_num = pd.to_numeric(row.get("First_Frame"), errors="coerce")
                ff = int(ff_num) if pd.notna(ff_num) else view_frame
                f_dets = det_df[det_df["Frame_Index"] == ff] if not det_df.empty else det_df
                img_id = (
                    str(f_dets.iloc[0]["Image_ID"])
                    if (not f_dets.empty and "Image_ID" in f_dets.columns and pd.notna(f_dets.iloc[0]["Image_ID"]))
                    else None
                )
                orig_img, orig_note = AS.resolve_original_image(
                    frame_idx=ff,
                    image_id=img_id,
                    live_images=images,
                    active_out_dir=active_out_dir,
                )
                cw, ch = image_size if image_size else (640, 640)
                fig = mod_a_view.render_frame_bboxes(
                    f_dets, min_conf=0.0, canvas_w=int(cw), canvas_h=int(ch), image=orig_img
                )

                if orig_img is not None:
                    img_c1, img_c2 = st.columns(2, gap="small")
                    with img_c1:
                        st.caption("**Original RGB image**")
                        st.image(
                            orig_img,
                            width="stretch",
                            alt=f"Original aerial RGB image for Target #{chosen_id} at frame {ff}",
                        )
                    with img_c2:
                        st.caption("**Annotated Module A detection**")
                        st.pyplot(
                            fig,
                            width="stretch",
                            alt=f"Annotated YOLO26n detection overlay for Target #{chosen_id} ({cond}) at frame {ff}",
                        )
                    st.caption(f"Evidence source: {orig_note}")
                else:
                    st.pyplot(
                        fig,
                        width="stretch",
                        alt=f"Module A RGB detection evidence for Target #{chosen_id} ({cond}) at frame {ff}",
                    )
                    st.caption(f"Original image: {orig_note}")
                plt.close(fig)

                # Historical Inspection Recurrence Check (WGS84 geodesic match across prior missions)
                recurrences = AS.find_historical_recurrences(
                    float(lat_v) if pd.notna(lat_v) else None,
                    float(lon_v) if pd.notna(lon_v) else None,
                    current_mission_id=mission_id,
                    radius_m=1.5,
                )
                if recurrences:
                    st.markdown(
                        f"**:material/history: Historical Inspection Recurrence**  "
                        f":orange-badge[Recurring · {len(recurrences)} prior match(es) within 1.5 m]"
                    )
                    st.dataframe(
                        pd.DataFrame(recurrences),
                        hide_index=True,
                        height=140,
                        alt=f"Historical inspection recurrence matches within 1.5 metres of Target #{chosen_id}",
                    )
                else:
                    st.markdown(
                        "**:material/history: Historical Inspection Recurrence**  "
                        ":green-badge[First observed in current inspection]"
                    )
                    st.caption("No prior reviewed findings or archived detections within 1.5 m of this panel's WGS84 position.")

                # Complete Engineer Triage & Work-Order Persistence Form (zero intermediate reruns)
                with st.form(f"rev_triage_form_{chosen_id}", border=True):
                    st.markdown("**:material/engineering: Engineering Assessment & Maintenance Work Order**")
                    t1, t2 = st.columns(2)
                    new_rev = t1.selectbox(
                        "Review status",
                        REVIEW_OPTIONS,
                        index=REVIEW_OPTIONS.index(cur_rev) if cur_rev in REVIEW_OPTIONS else 0,
                    )
                    new_sev = t2.selectbox(
                        "Engineering severity (human assessed)",
                        SEVERITY_OPTIONS,
                        index=SEVERITY_OPTIONS.index(cur_sev) if cur_sev in SEVERITY_OPTIONS else 0,
                        help="Assign operational severity independently from AI detection confidence.",
                    )
                    t3, t4 = st.columns(2)
                    new_act = t3.selectbox(
                        "Maintenance action required",
                        MAINTENANCE_ACTION_OPTIONS,
                        index=MAINTENANCE_ACTION_OPTIONS.index(cur_act) if cur_act in MAINTENANCE_ACTION_OPTIONS else 0,
                    )
                    new_wo = t4.selectbox(
                        "Work order status",
                        WORK_ORDER_STATUS_OPTIONS,
                        index=WORK_ORDER_STATUS_OPTIONS.index(cur_wo) if cur_wo in WORK_ORDER_STATUS_OPTIONS else 0,
                    )
                    t5, t6 = st.columns(2)
                    new_crew = t5.text_input("Assigned crew / engineer", value=cur_crew, placeholder="e.g. Field Team B")
                    new_due = t6.text_input("Target due date", value=cur_due, placeholder="YYYY-MM-DD")
                    note_txt = st.text_input(
                        "Engineering & field verification notes",
                        value=cur_note,
                        placeholder="e.g. Confirm with handheld IR camera before string isolation",
                    )
                    submitted_rev = st.form_submit_button(
                        "Save engineering review & work order",
                        type="primary",
                        icon=":material/check:",
                        width="stretch",
                    )
                    if submitted_rev:
                        MDB.upsert_finding_review(
                            chosen_id,
                            new_rev,
                            mission_id=mission_id,
                            notes=note_txt,
                            engineering_severity=new_sev,
                            maintenance_action=new_act,
                            work_order_status=new_wo,
                            assigned_to=new_crew,
                            due_date=new_due,
                            target_lat=float(lat_v) if pd.notna(lat_v) else None,
                            target_lon=float(lon_v) if pd.notna(lon_v) else None,
                            condition_label=cond,
                            ai_confidence=float(conf_v) if pd.notna(conf_v) else None,
                        )
                        st.toast(f"Saved assessment for Target #{chosen_id} ({new_rev} · {new_sev.split('—')[0].strip()}).")
                        st.rerun()

        # ------------------------------------------------------------------- #
        # Inspection Report Export (PDF & CSV with Severity, Work Orders & Block Tags)
        # ------------------------------------------------------------------- #
        with st.container(border=True):
            st.markdown("**:material/description: Inspection report export (PDF & CSV)**")
            rp1, rp2, rp3 = st.columns([1.2, 1.0, 1.0], vertical_alignment="center")
            if rp1.button(
                "Generate inspection PDF report",
                type="primary",
                icon=":material/picture_as_pdf:",
                width="stretch",
                key="find_gen_pdf_btn",
            ):
                rep = RS.generate_inspection_pdf(
                    mission_id=mission_id,
                    site_name=site_name or str(st.session_state.get("plan_site_name", "Solar Farm Site")),
                    source_label=source_label,
                    cat_df=cat_df,
                    tel_df=tel_df,
                    geo_state=geo_state,
                    constraints=constraints,
                    reviews=reviews_full,
                    block_tags=block_tags,
                    save_to_disk=True,
                )
                st.session_state["last_pdf_report"] = rep
                st.success(f"Saved report to `{rep['file_path']}` and logged in SQLite report history.")

            csv_bytes = RS.build_findings_csv(cat_df, reviews=reviews_full, block_tags=block_tags)
            rp2.download_button(
                "Download findings CSV",
                icon=":material/download:",
                data=csv_bytes,
                file_name=f"inspection_findings_{mission_id}.csv",
                mime="text/csv",
                width="stretch",
                key="find_dl_csv_btn",
            )
            last_pdf = st.session_state.get("last_pdf_report")
            if last_pdf and last_pdf.get("pdf_bytes"):
                rp3.download_button(
                    "Download PDF report",
                    icon=":material/download:",
                    data=last_pdf["pdf_bytes"],
                    file_name=f"inspection_report_{mission_id}.pdf",
                    mime="application/pdf",
                    width="stretch",
                    key="find_dl_pdf_btn",
                )

    # ----------------------------------------------------------------------- #
    # Lazy-Rendered Technical Diagnostics (only executes when explicitly opened)
    # ----------------------------------------------------------------------- #
    exp_diag = st.expander(
        "Advanced Module A & Module B technical diagnostics",
        expanded=False,
        icon=":material/biotech:",
        on_change="rerun",
    )
    if exp_diag.open:
        with exp_diag:
            t_a, t_b = st.tabs(
                ["Module A · Raw Detections", "Module B · Geolocation & Spatial Grid"],
                on_change="rerun",
            )
            if t_a.open:
                with t_a:
                    frame_dets = det_df[det_df["Frame_Index"] == view_frame]
                    cum_dets = det_df[det_df["Frame_Index"] <= view_frame]
                    mod_a_view.render_module_a_section(
                        frame_dets=frame_dets,
                        cum_dets=cum_dets,
                        frame_idx=view_frame,
                        image=images.get(view_frame),
                        image_size=image_size,
                        packet=cur_packet,
                    )
            if t_b.open:
                with t_b:
                    mod_b_view.render_module_b_section(
                        cat_df=cat_df,
                        gt_df=gt_df,
                        tel_df=tel_df,
                        frame_idx=view_frame,
                        map_filter="All Catalog Targets",
                        polygons=polygons,
                        geo_state=geo_state,
                        events=list(events),
                        summary=dict(summary or {}),
                        constraints=dict(constraints or {}),
                        geojson_raw=dict(geojson_raw or {}),
                    )
