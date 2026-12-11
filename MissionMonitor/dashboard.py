import time
import pandas as pd
import streamlit as st

from module_a_view import render_module_a_section
from module_b_view import render_module_b_section
from module_c_view import render_module_c_section
from module_d_backup import render_backup_data_section

st.set_page_config(
    page_title="Solar Farm Mission Monitor",
    page_icon="☀️",
    layout="wide",
)

DATA_FILES = {
    "ground_truth": "1_ground_truth_targets.csv",
    "telemetry": "2_drone_telemetry_per_frame.csv",
    "detections": "3_raw_detections_per_frame.csv",
    "catalog": "4_master_inventory_catalog.csv",
}


@st.cache_data
def load_mission_data():
    gt = pd.read_csv(DATA_FILES["ground_truth"])
    tel = pd.read_csv(DATA_FILES["telemetry"]).sort_values("Frame_Index").reset_index(drop=True)
    det = pd.read_csv(DATA_FILES["detections"]).sort_values(["Frame_Index", "Detection_Index"]).reset_index(drop=True)
    cat = pd.read_csv(DATA_FILES["catalog"]).sort_values("Catalog_ID").reset_index(drop=True)
    return gt, tel, det, cat


if "frame_idx" not in st.session_state:
    st.session_state.frame_idx = 0
if "playing" not in st.session_state:
    st.session_state.playing = False

st.title("☀️ Autonomous Solar Farm Mission Monitor")
st.markdown("**Real-Time Mission Control Dashboard**")

try:
    gt_df, tel_df, det_df, cat_df = load_mission_data()
except FileNotFoundError as exc:
    st.error(f"Missing CSV file in project folder: {exc.filename}. Place all 4 CSV files next to dashboard.py.")
    st.stop()

max_frame = int(tel_df["Frame_Index"].max())
min_frame = int(tel_df["Frame_Index"].min())
st.session_state.frame_idx = max(min_frame, min(max_frame, int(st.session_state.frame_idx)))

# Sidebar Controls
st.sidebar.header("🕹️ Mission Replay & Controls")
play_toggle = st.sidebar.checkbox("▶️ Auto-Play Frame Stream", value=st.session_state.playing)
st.session_state.playing = play_toggle
step_delay = st.sidebar.slider("Frame Interval (seconds)", 0.2, 2.0, 0.5, 0.1)

frame_selected = st.sidebar.slider(
    "Frame Index",
    min_value=min_frame,
    max_value=max_frame,
    value=st.session_state.frame_idx,
    key="frame_slider",
)
st.session_state.frame_idx = frame_selected

map_filter = st.sidebar.radio(
    "Map Target Layer",
    ["All Catalog Targets", "Hotspots / Anomalies Only", "Panels Only"],
)

if st.sidebar.button("⏮️ Reset to Frame 0"):
    st.session_state.playing = False
    st.session_state.frame_idx = min_frame
    st.rerun()

current_tel = tel_df[tel_df["Frame_Index"] == st.session_state.frame_idx].iloc[0]
frame_dets = det_df[det_df["Frame_Index"] == st.session_state.frame_idx]
cum_dets = det_df[det_df["Frame_Index"] <= st.session_state.frame_idx]

total_frames = max(1, max_frame - min_frame + 1)
progress_pct = int(round(((st.session_state.frame_idx - min_frame + 1) / total_frames) * 100))
hotspot_count = int((cat_df["Class_Name"].astype(str).str.lower() == "hotspot").sum())
avg_pos_err = float(pd.to_numeric(cat_df["Position_Error_cm"], errors="coerce").mean())

# Top KPI Row
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric(
        label="🛸 Altitude (AGL)",
        value=f"{current_tel['Telemetry_Alt_AGL_m']:.2f} m",
        delta=f"True: {current_tel['True_Alt_AGL_m']:.2f} m",
    )
with c2:
    st.metric(
        label="🔥 Cataloged Hotspots",
        value=f"{hotspot_count}",
        delta=f"{len(cat_df)} Total Catalog Assets",
    )
with c3:
    st.metric(
        label="📊 Mission Replay Progress",
        value=f"{progress_pct}%",
        delta=f"Frame {st.session_state.frame_idx}/{max_frame} ({current_tel['Timestamp_s']:.1f}s)",
    )
with c4:
    st.metric(
        label="📍 Mean Catalog Pos. Error",
        value=f"{avg_pos_err:.2f} cm",
        delta=f"Yaw: {current_tel['Drone_Yaw_deg']:.1f}°",
    )

st.progress(progress_pct, text=f"Timestamp: {current_tel['Timestamp_s']:.1f}s | Frame {st.session_state.frame_idx} of {max_frame}")
st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "🤖 Module A: Frame Detections",
    "🧭 Module B: Geolocation & Catalog",
    "🛸 Module C: Area Scanner & Telemetry",
    "🗄️ Backup Data & Analytics",
])

with tab1:
    try:
        render_module_a_section(
            frame_dets=frame_dets,
            cum_dets=cum_dets,
            frame_idx=st.session_state.frame_idx,
        )
    except Exception as e:
        st.error(f"Module A unavailable: {e}")
        st.warning("Please refer to the Backup Data & Analytics tab.")

with tab2:
    try:
        render_module_b_section(
            cat_df=cat_df,
            gt_df=gt_df,
            tel_df=tel_df,
            frame_idx=st.session_state.frame_idx,
            map_filter=map_filter,
        )
    except Exception as e:
        st.error(f"Module B unavailable: {e}")
        st.warning("Please refer to the Backup Data & Analytics tab.")

with tab3:
    try:
        render_module_c_section(
            tel_df=tel_df,
            frame_idx=st.session_state.frame_idx,
        )
    except Exception as e:
        st.error(f"Module C unavailable: {e}")
        st.warning("Please refer to the Backup Data & Analytics tab.")

with tab4:
    render_backup_data_section()

if st.session_state.playing:
    if st.session_state.frame_idx < max_frame:
        time.sleep(step_delay)
        st.session_state.frame_idx += 1
        st.rerun()
    else:
        st.session_state.playing = False