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


@st.cache_resource(show_spinner="Loading Module D Live ML models...")
def _get_live_plant_ml_bundle(nonce: int = 0) -> Dict[str, Any]:
    _ = nonce
    import plant_ml_engine as PME

    return PME.load_plant_ml_bundle(auto_train=True)


def _render_live_plant_ml_workbench() -> None:
    """Interactive Live Module D ML Workbench (retrain, live inference, batch CSV scoring)."""
    import plant_ml_engine as PME

    st.subheader("Live Solar Plant Analytics ML (Module D)", icon=":material/psychology:")
    nonce = int(st.session_state.get("mod_d_ml_nonce", 0))
    try:
        bundle = _get_live_plant_ml_bundle(nonce)
    except Exception as exc:
        st.error(f"Could not initialize Module D live ML engine: {exc}", title="Module D ML unavailable")
        return

    metrics = bundle.get("metrics") or {}
    clf_meta = metrics.get("classifier") or {}
    reg_meta = metrics.get("regressor") or {}
    anom_meta = metrics.get("anomaly") or {}
    clf_m = clf_meta.get("metrics") or {}
    reg_m = reg_meta.get("metrics") or {}
    clusters = clf_meta.get("clusters") or [f"CLUSTER{i:02d}" for i in range(1, 14)]

    # Header KPI strip + Retrain action
    with st.container(border=True):
        ok_sk, saved_sk, rt_sk = PME.check_bundle_sklearn_version(bundle)
        h1, h2 = st.columns([3.0, 1.0], vertical_alignment="center")
        h1.markdown(
            f"**Live scikit-learn models active** · Trained `{metrics.get('trained_at', 'N/A')}` "
            f"(`{metrics.get('train_duration_s', 0)}s`, sklearn `{saved_sk}`) · Strict temporal holdout (leakage-free)"
        )
        if not ok_sk and saved_sk != "unknown":
            st.warning(
                f"Bundle was serialized with `scikit-learn=={saved_sk}` while runtime is `{rt_sk}`. "
                "Click **Retrain models** or pin `scikit-learn` versions to avoid pickle incompatibilities.",
                title="scikit-learn version mismatch",
                icon=":material/warning:",
            )
        if h2.button(
            "Retrain models",
            icon=":material/model_training:",
            width="stretch",
            key="hist_mod_d_retrain_btn",
        ):
            with st.spinner("Training leakage-free Module D ML models on module_d/data/..."):
                PME.train_and_save_plant_models()
                _get_live_plant_ml_bundle.clear()
                st.session_state["mod_d_ml_nonce"] = nonce + 1
            st.success("Retrained & saved live Module D ML bundle (`module_d/models/plant_ml_bundle.joblib`).")
            st.rerun()

        with st.grid(4, gap="small"):
            st.metric(
                f"Classifier ({clf_m.get('model', 'RF')})",
                f"{100.0 * float(clf_m.get('accuracy', 0.0)):.2f}%",
                delta=f"F1 {float(clf_m.get('f1', 0.0)):.3f} · AUC {float(clf_m.get('roc_auc', 0.0)):.3f}",
                border=True,
            )
            st.metric(
                f"Energy Regressor ({reg_m.get('model', 'Ridge')})",
                f"R² {float(reg_m.get('r2', 0.0)):.3f}",
                delta=f"MAE {float(reg_m.get('mae_kwh', 0.0)):,.0f} kWh",
                border=True,
            )
            st.metric(
                "Flagged Anomaly Clusters",
                f"{len(anom_meta.get('flagged_clusters') or [])} / {int(anom_meta.get('n_clusters', 13))}",
                delta=", ".join((anom_meta.get("flagged_clusters") or [])[:3]) or "None",
                border=True,
            )
            st.metric(
                "Holdout Samples",
                f"{int(clf_meta.get('n_test', 0)):,} inv-days",
                delta=f"Pos rate {clf_meta.get('positive_rate_test_pct', 0)}%",
                border=True,
            )

    tool_view = st.segmented_control(
        "Live ML tool",
        [
            "Inverter risk predictor",
            "Energy forecast simulator",
            "Cluster anomalies & batch CSV",
        ],
        default="Inverter risk predictor",
        required=True,
        key="mod_d_live_tool",
        label_visibility="collapsed",
    )

    if tool_view == "Inverter risk predictor":
        with st.container(border=True):
            st.markdown("**Predict next-day inverter underperformance risk (live inference)**")
            c1, c2, c3, c4 = st.columns(4)
            sel_cl = c1.selectbox("Cluster", options=clusters, index=0, key="mod_d_risk_cluster")
            l1_pr = c2.slider("Yesterday Perf Ratio", 0.20, 1.20, 0.78, 0.01, key="mod_d_risk_l1pr")
            r7_pr = c3.slider("7-Day Avg Perf Ratio", 0.20, 1.20, 0.84, 0.01, key="mod_d_risk_r7pr")
            r7_cnt = c4.number_input("Underperf days (last 7d)", min_value=0, max_value=7, value=2, step=1, key="mod_d_risk_r7cnt")

            c5, c6, c7, c8 = st.columns(4)
            l1_kwh = c5.number_input("Yesterday Energy (kWh)", min_value=0.0, max_value=500.0, value=92.0, step=5.0, key="mod_d_risk_l1kwh")
            med_kwh = c6.number_input("Cluster Median (kWh)", min_value=1.0, max_value=500.0, value=120.0, step=5.0, key="mod_d_risk_medkwh")
            l1_flg = c7.selectbox("Underperformed yesterday?", options=[0, 1], format_func=lambda v: "Yes" if v else "No", index=1 if l1_pr < 0.8 else 0, key="mod_d_risk_l1flg")
            wkd = c8.selectbox("Day of week", options=list(range(7)), format_func=lambda d: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d], index=2, key="mod_d_risk_wkd")

            pred = PME.predict_inverter_underperf_risk(
                bundle,
                cluster=sel_cl,
                lag1_perf_ratio=l1_pr,
                lag2_perf_ratio=min(1.2, (l1_pr + r7_pr) * 0.5),
                roll3_perf_ratio=min(1.2, (l1_pr + r7_pr) * 0.5),
                roll7_perf_ratio=r7_pr,
                lag1_energy_kwh=l1_kwh,
                lag2_energy_kwh=l1_kwh,
                cluster_median_lag1_kwh=med_kwh,
                lag1_underperf_flag=int(l1_flg),
                roll3_underperf_count=min(3, int(r7_cnt)),
                roll7_underperf_count=int(r7_cnt),
                weekday=int(wkd),
            )
            tone = "red" if pred["risk_prob"] >= 0.65 else ("orange" if pred["risk_prob"] >= 0.35 else "green")
            st.markdown(
                f"**Prediction (`{pred['model']}`):** :{tone}-badge[{pred['label']}] · "
                f"Next-day underperformance probability: **`{pred['risk_pct']:.1f}%`** · "
                f"Action: **{pred['recommended_action']}**"
            )

        top_risk = metrics.get("top_risk_inverters") or []
        if top_risk:
            st.markdown("**Top high-risk inverters (latest plant snapshot scored live)**")
            st.dataframe(
                pd.DataFrame(top_risk),
                hide_index=True,
                alt="Top 25 inverters ranked by live predicted next-day underperformance risk",
            )

    elif tool_view == "Energy forecast simulator":
        with st.container(border=True):
            st.markdown("**Predict daily cluster energy output (`Energy_kWh`) & check degradation gap**")
            meds = reg_meta.get("feature_medians") or {}
            e1, e2, e3, e4 = st.columns(4)
            f_cl = e1.selectbox("Cluster", options=clusters, index=0, key="mod_d_reg_cluster")
            f_irr = e2.number_input("Daily Irradiance (Wh/m²)", min_value=100.0, max_value=9000.0, value=float(meds.get("Irradiance_Whm2", 4200.0)), step=100.0, key="mod_d_reg_irr")
            f_imax = e3.number_input("Peak Irradiance (W/m²)", min_value=50.0, max_value=1400.0, value=float(meds.get("Irradiance_max_Wm2", 900.0)), step=25.0, key="mod_d_reg_imax")
            f_amb = e4.number_input("Ambient Temp Mean (°C)", min_value=10.0, max_value=65.0, value=float(meds.get("Ambient_mean", 40.0)), step=1.0, key="mod_d_reg_amb")

            e5, e6, e7, e8 = st.columns(4)
            f_pvt = e5.number_input("PV Temp Mean (°C)", min_value=10.0, max_value=85.0, value=float(meds.get("PVTemp_mean", 35.0)), step=1.0, key="mod_d_reg_pvt")
            f_l1 = e6.number_input("Yesterday Output (kWh)", min_value=500.0, max_value=90000.0, value=float(meds.get("lag1_kWh", 18000.0)), step=500.0, key="mod_d_reg_l1")
            f_r3 = e7.number_input("3-Day Avg Output (kWh)", min_value=500.0, max_value=90000.0, value=float(meds.get("roll3_kWh", 17500.0)), step=500.0, key="mod_d_reg_r3")
            f_act = e8.number_input("Observed Actual kWh (optional)", min_value=0.0, max_value=90000.0, value=0.0, step=500.0, key="mod_d_reg_act", help="Leave 0 to forecast only; enter actual kWh to detect unexpected output drop.")

            f_res = PME.predict_cluster_energy_kwh(
                bundle,
                cluster=f_cl,
                irradiance_whm2=f_irr,
                irradiance_max_wm2=f_imax,
                ambient_mean=f_amb,
                ambient_max=f_amb + 8.0,
                pvtemp_mean=f_pvt,
                pvtemp_max=f_pvt + 14.0,
                lag1_kwh=f_l1,
                lag2_kwh=f_r3,
                roll3_kwh=f_r3,
                roll7_kwh=f_r3 * 0.95,
                actual_kwh=(f_act if f_act > 0.0 else None),
            )
            st.metric(
                f"Predicted daily output for {f_cl} ({f_res['model']})",
                f"{f_res['predicted_energy_kwh']:,.1f} kWh",
                delta=(
                    f"Actual {f_res['delta_kwh']:+,.1f} kWh (ratio {f_res['performance_ratio']:.2f})"
                    if "actual_energy_kwh" in f_res
                    else None
                ),
                border=True,
            )
            st.caption(
                f"90% prediction interval: {f_res['pred_ci90_low_kwh']:,.0f} – "
                f"{f_res['pred_ci90_high_kwh']:,.0f} kWh"
            )
            if f_res.get("small_sample_warning"):
                cv_r2_val = f_res.get("cv_mean_r2")
                exp_cv = reg_meta.get("expanding_cv") or {}
                cv_str = (
                    f"Expanding-window CV ({int(exp_cv.get('n_folds', 0))} folds) yields "
                    f"mean R² = `{cv_r2_val:.2f}` and MAE = `{float(exp_cv.get('cv_mean_mae_kwh', 0.0)):,.0f} kWh` "
                    f"(residual std `{float(exp_cv.get('residual_std_kwh', 0.0)):,.0f} kWh`). "
                    if cv_r2_val is not None
                    else ""
                )
                st.warning(
                    f"{f_res.get('small_sample_note', '')} {cv_str}"
                    "Treat point energy forecasts as exploratory until multi-week/seasonal telemetry is added.",
                    title="Small-sample energy forecast caveat",
                    icon=":material/info:",
                )
            if f_res.get("underperf_alert"):
                st.warning(
                    f"Observed output is {(1.0 - f_res['performance_ratio']) * 100:.1f}% below weather-adjusted ML forecast — recommend scheduling a Stop-and-Scan drone inspection on `{f_cl}`.",
                    title="Degradation / underperformance alert",
                    icon=":material/warning:",
                )

    else:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Live Classifier Leaderboard (temporal holdout, leakage-free)**")
            st.dataframe(
                pd.DataFrame(clf_meta.get("leaderboard") or []),
                hide_index=True,
                alt="Leakage-free temporal holdout metrics across candidate underperformance classifiers",
            )
        with col_b:
            st.markdown("**Live Energy Regressor Leaderboard (temporal holdout)**")
            st.dataframe(
                pd.DataFrame(reg_meta.get("leaderboard") or []),
                hide_index=True,
                alt="Temporal holdout R2, MAE, RMSE, and MAPE across candidate energy regressors",
            )
            exp_cv = reg_meta.get("expanding_cv") or {}
            if exp_cv:
                st.caption(
                    f"Expanding-window CV ({exp_cv.get('n_folds', 0)} folds): "
                    f"mean R² = {exp_cv.get('cv_mean_r2', 'N/A')}, "
                    f"MAE = {exp_cv.get('cv_mean_mae_kwh', 'N/A')} kWh, "
                    f"residual std = {exp_cv.get('residual_std_kwh', 'N/A')} kWh · "
                    f"runtime sklearn `{rt_sk}`"
                )

        st.markdown("**Weather-Normalized Cluster Anomaly Priority (`IsolationForest`)**")
        st.dataframe(
            pd.DataFrame(anom_meta.get("cluster_rankings") or []),
            hide_index=True,
            alt="Solar farm clusters ranked by IsolationForest anomaly score and underperformance rate",
        )

        with st.container(border=True):
            st.markdown("**Live batch CSV scoring (upload new inverter telemetry CSV)**")
            up_csv = st.file_uploader(
                "Upload inverter daily CSV (same schema as underperf_days.csv)",
                type=["csv"],
                key="mod_d_batch_csv_upload",
            )
            if up_csv is not None:
                try:
                    scored = PME.score_uploaded_underperf_csv(bundle, pd.read_csv(up_csv))
                    st.success(f"Scored {len(scored):,} inverter-days live.")
                    st.dataframe(scored.head(50), hide_index=True, alt="Live batch underperformance risk scores")
                    st.download_button(
                        "Download scored predictions CSV",
                        icon=":material/download:",
                        data=scored.to_csv(index=False).encode("utf-8"),
                        file_name="module_d_live_risk_predictions.csv",
                        mime="text/csv",
                        key="mod_d_dl_scored_csv",
                    )
                except Exception as exc:
                    st.error(str(exc), title="Could not score uploaded CSV")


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
        key="hist_tabs",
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
            _render_live_plant_ml_workbench()
            st.divider()
            exp_arch = st.expander(
                "Historical Module D archive & saved static charts (`module_d_backup.py`)",
                expanded=False,
                icon=":material/history:",
                on_change="rerun",
            )
            if exp_arch.open:
                with exp_arch:
                    render_backup_data_section()
