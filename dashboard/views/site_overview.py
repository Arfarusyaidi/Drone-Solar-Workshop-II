"""Page 0: Site Overview — Engineer-first Daylight GIS asset overview, triage queue & inverter mapping."""

from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import pandas as pd
import streamlit as st

import asset_service as AS
import geo_map_component as GMAP
import mission_db as MDB
import pipeline_adapter as PA
from views.design_system import (
    PAGE_CONTROL,
    PAGE_FINDINGS,
    PAGE_PLAN,
    active_theme_type,
    severity_badge_color,
)
from views.helpers import build_map_targets, condition_label, is_defect_class
from views.state_manager import decimate_coord_path
from views.ui_components import empty_state, status_badge_color

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
MODULE_D_METRICS_PATH = ROOT_DIR / "module_d" / "models" / "plant_ml_metrics.json"


@st.cache_data(show_spinner=False, ttl=60, max_entries=2)
def _read_module_d_metrics_json(path_str: str, mtime: float) -> Optional[Dict[str, Any]]:
    _ = mtime
    try:
        raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _load_module_d_risk_summary() -> Dict[str, Any]:
    """Fast, read-only summary from module_d/models/plant_ml_metrics.json (never trains models)."""
    if not MODULE_D_METRICS_PATH.is_file():
        return {"available": False}
    try:
        mtime = MODULE_D_METRICS_PATH.stat().st_mtime
    except OSError:
        return {"available": False}
    data = _read_module_d_metrics_json(str(MODULE_D_METRICS_PATH), mtime)
    if not data:
        return {"available": False}

    clf = data.get("classifier") if isinstance(data.get("classifier"), Mapping) else {}
    clf_metrics = clf.get("metrics") if isinstance(clf.get("metrics"), Mapping) else {}
    reg = data.get("regressor") if isinstance(data.get("regressor"), Mapping) else {}
    reg_metrics = reg.get("metrics") if isinstance(reg.get("metrics"), Mapping) else {}
    anom = data.get("anomaly") if isinstance(data.get("anomaly"), Mapping) else {}

    flagged_raw = anom.get("flagged_clusters")
    flagged_clusters = [str(c) for c in flagged_raw if c] if isinstance(flagged_raw, list) else []

    top_inv_raw = data.get("top_risk_inverters")
    top_inverters: List[Dict[str, Any]] = []
    if isinstance(top_inv_raw, list):
        for row in top_inv_raw[:3]:
            if isinstance(row, Mapping):
                top_inverters.append(
                    {
                        "Cluster": str(row.get("Cluster") or "—"),
                        "Inverter": str(row.get("Inverter") or "—"),
                        "risk_pct": float(row.get("risk_pct") or 0.0),
                    }
                )

    def _opt_float(val: Any) -> Optional[float]:
        try:
            return float(val) if val is not None else None
        except (TypeError, ValueError):
            return None

    return {
        "available": True,
        "trained_at": str(data.get("trained_at") or ""),
        "clf_model": str(clf.get("best_model") or "Classifier"),
        "clf_accuracy": _opt_float(clf_metrics.get("accuracy")),
        "clf_f1": _opt_float(clf_metrics.get("f1")),
        "reg_r2": _opt_float(reg_metrics.get("r2")),
        "flagged_clusters": flagged_clusters,
        "top_inverters": top_inverters,
    }


def _plan_targeted_inspection_cb(navigate_fn: Callable[[str], None]) -> None:
    """Pre-configure targeted stop-and-scan mission state before navigating to Plan Mission."""
    st.session_state["plan_mission_pattern"] = "stop_and_scan_targets"
    st.session_state["plan_defects_only"] = True
    navigate_fn(PAGE_PLAN)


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


def _render_array_verdict_strip(
    *,
    damaged_cnt: int,
    soiled_cnt: int,
    normal_cnt: int,
    total_assets: int,
    cov_pct: float,
    review_pending_cnt: int,
    open_wo_cnt: int,
    drone_connected: bool,
    source_badge: str,
) -> None:
    """Poster-scale PV-grid array verdict strip with crisp hairline framing and mono telemetry."""
    is_dark = active_theme_type() == "dark"
    bg = "#0F172A" if is_dark else "#FFFFFF"
    border = "#334155" if is_dark else "#CBD5E1"
    busbar = "#F59E0B" if is_dark else "#0B192C"
    dmg_col = "#EF4444" if is_dark else "#DC2626"
    soil_col = "#F59E0B" if is_dark else "#D97706"
    norm_col = "#F1F5F9" if is_dark else "#0B192C"
    sep_col = "#475569" if is_dark else "#94A3B8"
    mono_col = "#CBD5E1" if is_dark else "#334155"
    mono_hi = "#F8FAFC" if is_dark else "#0B192C"
    link_col = ("#22C55E" if is_dark else "#15803D") if drone_connected else mono_hi
    link_lbl = "LIVE" if drone_connected else "GROUND"
    safe_badge = html.escape(str(source_badge or "N/A"))

    st.html(
        f"""
        <div role="region" aria-label="Solar array inspection verdict summary"
             class="sf-verdict-hero"
             style="
                display:flex;
                flex-wrap:wrap;
                align-items:center;
                justify-content:space-between;
                gap:12px 24px;
                padding:12px 16px;
                background:{bg};
                border:1px solid {border};
                border-left:4px solid {busbar};
                border-radius:2px;
                font-variant-numeric:tabular-nums;
                font-feature-settings:'tnum' 1;
             ">
            <div style="
                display:flex;
                flex-wrap:wrap;
                align-items:baseline;
                gap:6px 14px;
                font-size:clamp(26px, 2.35vw, 38px);
                font-weight:800;
                line-height:1.08;
                letter-spacing:-0.025em;
            ">
                <span style="color:{dmg_col};">{damaged_cnt:,} DAMAGED</span>
                <span style="color:{sep_col};font-weight:400;" aria-hidden="true">·</span>
                <span style="color:{soil_col};">{soiled_cnt:,} SOILED</span>
                <span style="color:{sep_col};font-weight:400;" aria-hidden="true">·</span>
                <span style="color:{norm_col};">{normal_cnt:,} NORMAL</span>
            </div>
            <div class="sf-mono-strip" style="
                font-family:'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size:12px;
                font-weight:600;
                line-height:1.55;
                letter-spacing:0.02em;
                color:{mono_col};
                text-align:right;
                max-width:560px;
            ">
                TOTAL <span style="color:{mono_hi};">{total_assets:,}</span> PANELS
                <span style="color:{sep_col};"> · </span>
                AOI <span style="color:{mono_hi};">{cov_pct:.1f}%</span>
                <span style="color:{sep_col};"> · </span>
                REVIEW PENDING <span style="color:{mono_hi};">{review_pending_cnt:,}</span>
                <span style="color:{sep_col};"> · </span>
                OPEN WO <span style="color:{mono_hi};">{open_wo_cnt:,}</span>
                <span style="color:{sep_col};"> · </span>
                LINK <span style="color:{link_col};">{link_lbl}</span>
                <span style="color:{sep_col};"> · </span>
                <span style="color:{mono_hi};">{safe_badge}</span>
            </div>
        </div>
        """
    )


def _extract_panel_crop(
    panel_row: Mapping[str, Any],
    *,
    det_df: Optional[pd.DataFrame],
    images: Optional[Mapping[int, Any]],
    view_frame: int,
) -> Tuple[Optional[Any], Optional[str]]:
    """Look up a selected panel's frame & pixel bbox from det_df + images and return a padded RGB crop."""
    ff_num = pd.to_numeric(panel_row.get("First_Frame"), errors="coerce")
    lf_num = pd.to_numeric(panel_row.get("Last_Frame"), errors="coerce")
    target_frame = int(ff_num) if pd.notna(ff_num) else (int(lf_num) if pd.notna(lf_num) else int(view_frame))

    det_row: Optional[Mapping[str, Any]] = None
    if det_df is not None and not det_df.empty:
        cand_ids = [s.strip() for s in str(panel_row.get("A_Panel_IDs") or "").split(",") if s.strip()]
        has_frame_col = "Frame_Index" in det_df.columns
        frame_series = pd.to_numeric(det_df["Frame_Index"], errors="coerce") if has_frame_col else None

        subset = pd.DataFrame()
        if cand_ids and "Target_Name" in det_df.columns:
            id_mask = det_df["Target_Name"].astype(str).isin(cand_ids)
            if has_frame_col and frame_series is not None:
                subset = det_df[id_mask & (frame_series == target_frame)]
            if subset.empty:
                subset = det_df[id_mask]

        if subset.empty and has_frame_col and frame_series is not None:
            f_sub = det_df[frame_series == target_frame]
            if not f_sub.empty:
                cls_name = str(panel_row.get("Class_Name") or "").strip().lower()
                if cls_name and "Class_Name" in f_sub.columns:
                    c_sub = f_sub[f_sub["Class_Name"].astype(str).str.strip().str.lower() == cls_name]
                    subset = c_sub if not c_sub.empty else f_sub
                else:
                    subset = f_sub

        if not subset.empty:
            if "Confidence" in subset.columns:
                conf_s = pd.to_numeric(subset["Confidence"], errors="coerce").fillna(-1.0)
                det_row = subset.loc[conf_s.idxmax()].to_dict()
            else:
                det_row = subset.iloc[0].to_dict()
            df_num = pd.to_numeric(det_row.get("Frame_Index"), errors="coerce")
            if pd.notna(df_num):
                target_frame = int(df_num)

    raw_img: Optional[Any] = None
    if images:
        if target_frame in images:
            raw_img = images[target_frame]
        elif str(target_frame) in images:  # type: ignore[operator]
            raw_img = images[str(target_frame)]  # type: ignore[index]

    if raw_img is None:
        img_id = None
        if det_row is not None and pd.notna(det_row.get("Image_ID")):
            img_id = str(det_row["Image_ID"])
        try:
            active_out_dir = PA.resolve_output_dir(st.session_state.get("active_dataset_profile"))
            raw_img, _ = AS.resolve_original_image(
                frame_idx=target_frame,
                image_id=img_id,
                live_images=images or {},
                active_out_dir=active_out_dir,
            )
        except Exception:
            raw_img = None

    if raw_img is None:
        return None, None

    try:
        is_pil = hasattr(raw_img, "size") and hasattr(raw_img, "crop")
        if is_pil:
            img_w, img_h = int(raw_img.size[0]), int(raw_img.size[1])
        elif hasattr(raw_img, "shape") and len(raw_img.shape) >= 2:
            img_h, img_w = int(raw_img.shape[0]), int(raw_img.shape[1])
        else:
            return None, None

        if img_w <= 0 or img_h <= 0:
            return None, None

        if det_row is not None:
            x1 = pd.to_numeric(det_row.get("BBox_X1_px"), errors="coerce")
            y1 = pd.to_numeric(det_row.get("BBox_Y1_px"), errors="coerce")
            x2 = pd.to_numeric(det_row.get("BBox_X2_px"), errors="coerce")
            y2 = pd.to_numeric(det_row.get("BBox_Y2_px"), errors="coerce")
            if pd.notna(x1) and pd.notna(y1) and pd.notna(x2) and pd.notna(y2):
                fx1, fy1, fx2, fy2 = float(x1), float(y1), float(x2), float(y2)
                if fx2 > fx1 and fy2 > fy1:
                    pad_x = max(12, int(round(0.18 * (fx2 - fx1))))
                    pad_y = max(12, int(round(0.18 * (fy2 - fy1))))
                    cx1 = max(0, int(math.floor(fx1)) - pad_x)
                    cy1 = max(0, int(math.floor(fy1)) - pad_y)
                    cx2 = min(img_w, int(math.ceil(fx2)) + pad_x)
                    cy2 = min(img_h, int(math.ceil(fy2)) + pad_y)
                    if cx2 > cx1 + 2 and cy2 > cy1 + 2:
                        crop = raw_img.crop((cx1, cy1, cx2, cy2)) if is_pil else raw_img[cy1:cy2, cx1:cx2]
                        return crop, f"Frame {target_frame} RGB crop ({cx2 - cx1}×{cy2 - cy1} px)"
    except Exception:
        return None, None

    return raw_img, f"Frame {target_frame} RGB evidence"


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
    images: Optional[Mapping[int, Any]] = None,
    det_df: Optional[pd.DataFrame] = None,
) -> None:
    _ = (source_label, mission_status)
    reviews = MDB.get_finding_reviews(mission_id)
    asset_blocks = MDB.list_asset_blocks(site_name=site_name)
    block_tags = AS.tag_targets_with_blocks(cat_df, asset_blocks)
    inv_info = AS.load_inverter_inventory()

    # Build enriched summary statistics (strictly from real/active outputs, never fabricated)
    total_assets = len(cat_df) if cat_df is not None else 0
    cov_frac = float(((geo_state or {}).get("coverage") or {}).get("covered_fraction") or 0.0)
    cov_pct = round(100.0 * cov_frac, 1)

    records = cat_df.to_dict("records") if (cat_df is not None and not cat_df.empty) else []
    needs_review: List[Dict[str, Any]] = []
    damaged_cnt = 0
    soiled_cnt = 0
    normal_cnt = 0
    open_work_orders: List[Dict[str, Any]] = []

    for r in records:
        cid = r.get("Catalog_ID")
        cid_s = str(cid)
        cond = condition_label(r)
        is_anom = is_defect_class(r.get("Class_Name"), r.get("Panel_Condition"))
        cond_lc = cond.strip().lower()
        if "damag" in cond_lc or "hot" in cond_lc or "crack" in cond_lc:
            damaged_cnt += 1
        elif "dirty" in cond_lc or "soil" in cond_lc or "dust" in cond_lc:
            soiled_cnt += 1
        elif cond_lc == "normal" or not is_anom:
            normal_cnt += 1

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
    # 1. Poster-Scale Array Verdict Strip (focal defect verdict + mono telemetry)
    # ----------------------------------------------------------------------- #
    _render_array_verdict_strip(
        damaged_cnt=damaged_cnt,
        soiled_cnt=soiled_cnt,
        normal_cnt=normal_cnt,
        total_assets=total_assets,
        cov_pct=cov_pct,
        review_pending_cnt=len(needs_review),
        open_wo_cnt=len(open_work_orders),
        drone_connected=drone_connected,
        source_badge=source_badge,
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

        # Selected Panel Inspector & Inline 1-Click Triage (below map)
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
                lat_v = pd.to_numeric(tr.get("Estimated_Latitude"), errors="coerce")
                lon_v = pd.to_numeric(tr.get("Estimated_Longitude"), errors="coerce")
                lat_f = float(lat_v) if pd.notna(lat_v) else None
                lon_f = float(lon_v) if pd.notna(lon_v) else None
                conf_f = float(conf_v) if pd.notna(conf_v) else None

                crop_img, crop_caption = _extract_panel_crop(
                    tr,
                    det_df=det_df,
                    images=images,
                    view_frame=view_frame,
                )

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

                    coords_txt = f"{lat_f:.5f}, {lon_f:.5f}" if (lat_f is not None and lon_f is not None) else "N/A"
                    conf_txt = f"{conf_f * 100:.0f}%" if conf_f is not None else "N/A"

                    if crop_img is not None:
                        ev_col, meta_col = st.columns([1.0, 2.0], gap="medium", vertical_alignment="center")
                        with ev_col:
                            st.image(
                                crop_img,
                                width="stretch",
                                alt=f"Cropped RGB detection evidence for solar panel Asset #{cid_s} classified as {cond}",
                            )
                            if crop_caption:
                                st.caption(crop_caption)
                        with meta_col:
                            m_r1c1, m_r1c2 = st.columns(2)
                            m_r1c1.metric("AI Confidence", conf_txt)
                            m_r1c2.metric("Review Status", rev_st)
                            m_r2c1, m_r2c2 = st.columns(2)
                            m_r2c1.metric("Maintenance Action", act)
                            m_r2c2.metric("WGS84 Location", coords_txt)
                    else:
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("AI Confidence", conf_txt)
                        c2.metric("Review Status", rev_st)
                        c3.metric("Maintenance Action", act)
                        c4.metric("WGS84 Location", coords_txt)

                    st.caption("1-click quick triage (updates SQLite finding review & work order in place):")
                    qt1, qt2, qt3 = st.columns(3, gap="small")
                    if qt1.button(
                        "Confirm + Wash",
                        icon=":material/water_drop:",
                        width="stretch",
                        key="ov_qt_wash",
                    ):
                        MDB.upsert_finding_review(
                            tr["Catalog_ID"],
                            "Confirmed defect",
                            mission_id=mission_id,
                            notes=str(rev.get("notes") or ""),
                            engineering_severity="P3 — Medium (Soiling / Output Loss)",
                            maintenance_action="Dispatch Wash Crew",
                            work_order_status="Open",
                            assigned_to=str(rev.get("assigned_to") or ""),
                            due_date=str(rev.get("due_date") or ""),
                            target_lat=lat_f,
                            target_lon=lon_f,
                            condition_label=cond,
                            ai_confidence=conf_f,
                        )
                        st.toast(f"Asset #{cid_s} confirmed — Wash Crew work order opened (P3).")
                        st.rerun()

                    if qt2.button(
                        "Confirm + Replace",
                        icon=":material/build:",
                        width="stretch",
                        key="ov_qt_replace",
                    ):
                        MDB.upsert_finding_review(
                            tr["Catalog_ID"],
                            "Confirmed defect",
                            mission_id=mission_id,
                            notes=str(rev.get("notes") or ""),
                            engineering_severity="P2 — High (Damaged Module)",
                            maintenance_action="Module Replacement",
                            work_order_status="Open",
                            assigned_to=str(rev.get("assigned_to") or ""),
                            due_date=str(rev.get("due_date") or ""),
                            target_lat=lat_f,
                            target_lon=lon_f,
                            condition_label=cond,
                            ai_confidence=conf_f,
                        )
                        st.toast(f"Asset #{cid_s} confirmed — Module Replacement work order opened (P2).")
                        st.rerun()

                    if qt3.button(
                        "Clear",
                        icon=":material/check_circle:",
                        width="stretch",
                        key="ov_qt_clear",
                    ):
                        MDB.upsert_finding_review(
                            tr["Catalog_ID"],
                            "Cleared / false positive",
                            mission_id=mission_id,
                            notes=str(rev.get("notes") or ""),
                            maintenance_action="Cleared / No Action",
                            work_order_status="Closed",
                            assigned_to=str(rev.get("assigned_to") or ""),
                            due_date=str(rev.get("due_date") or ""),
                            target_lat=lat_f,
                            target_lon=lon_f,
                            condition_label=cond,
                            ai_confidence=conf_f,
                        )
                        st.toast(f"Asset #{cid_s} marked cleared / false positive.")
                        st.rerun()
        elif cat_df is not None and not cat_df.empty:
            top_cid = needs_review[0]["catalog_id"] if needs_review else cat_df.iloc[0]["Catalog_ID"]
            top_lbl = (
                f"Inspect top priority panel ({needs_review[0]['Target']} · {needs_review[0]['Condition']})"
                if needs_review
                else f"Inspect panel #{top_cid}"
            )
            with st.container(border=True):
                q_l, q_r = st.columns([1.8, 1.2], vertical_alignment="center")
                q_l.markdown(
                    "**:material/touch_app: Inline panel inspector** — Click any panel on the map or select from the queue for RGB crop evidence and 1-click triage."
                )
                if q_r.button(
                    top_lbl,
                    icon=":material/center_focus_strong:",
                    width="stretch",
                    key="ov_quick_select_top_btn",
                ):
                    st.session_state["ov_selected_catalog_id"] = top_cid
                    st.rerun()

    with col_queue:
        # Module D Inverter Risk & Yield Alert Card (read-only cached JSON summary)
        mod_d_risk = _load_module_d_risk_summary()
        with st.container(border=True):
            st.markdown("**:material/bolt: Module D Inverter Risk & Yield Alert**")
            if mod_d_risk.get("available"):
                flagged = mod_d_risk.get("flagged_clusters") or []
                if flagged:
                    st.badge(
                        f"{len(flagged)} anomaly cluster(s) flagged",
                        icon=":material/warning:",
                        color="red",
                    )
                    st.markdown(
                        "Flagged clusters: " + " · ".join(f"`{c}`" for c in flagged)
                    )
                else:
                    st.badge("No anomaly clusters flagged", icon=":material/verified:", color="green")

                acc = mod_d_risk.get("clf_accuracy")
                f1 = mod_d_risk.get("clf_f1")
                reg_r2 = mod_d_risk.get("reg_r2")
                mc_acc, mc_f1 = st.columns(2)
                mc_acc.metric(
                    "Risk accuracy",
                    f"{acc * 100:.1f}%" if acc is not None else "N/A",
                )
                mc_f1.metric(
                    "Risk F1 score",
                    f"{f1:.2f}" if f1 is not None else "N/A",
                )

                top_invs = mod_d_risk.get("top_inverters") or []
                top_inv_txt = ""
                if top_invs:
                    t0 = top_invs[0]
                    top_inv_txt = f"Top risk: `{t0['Inverter']}` ({t0['Cluster']}, {t0['risk_pct']:.1f}%) · "
                r2_txt = f"Yield R²: `{reg_r2:.2f}`" if reg_r2 is not None else ""
                st.caption(f"{top_inv_txt}{mod_d_risk.get('clf_model', 'ML')}{' · ' if r2_txt else ''}{r2_txt}")
            else:
                st.badge("Metrics unavailable", icon=":material/info:", color="gray")
                st.caption(
                    "Module D ML metrics JSON not found (`module_d/models/plant_ml_metrics.json`). "
                    "You can still launch a targeted stop-and-scan inspection plan."
                )

            st.button(
                "Plan Targeted Inspection",
                type="primary",
                icon=":material/my_location:",
                width="stretch",
                on_click=_plan_targeted_inspection_cb,
                args=(on_navigate,),
                key="ov_plan_targeted_btn",
            )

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
                        qb1, qb2 = st.columns(2, gap="small")
                        if qb1.button(
                            "Inspect inline",
                            icon=":material/center_focus_strong:",
                            width="stretch",
                            key="ov_queue_inspect_btn",
                        ):
                            st.session_state["ov_selected_catalog_id"] = needs_review[pick_i]["catalog_id"]
                            st.rerun()
                        qb2.button(
                            "Full review",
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
