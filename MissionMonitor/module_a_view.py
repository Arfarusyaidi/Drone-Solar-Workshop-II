import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


def render_frame_bboxes(
    frame_det_df: pd.DataFrame,
    min_conf: float = 0.0,
    canvas_w: int = 2600,
    canvas_h: int = 3000,
):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, canvas_w)
    ax.set_ylim(canvas_h, 0)  # Top-left pixel origin
    ax.set_facecolor("#111827")
    ax.set_xlabel("X (px)")
    ax.set_ylabel("Y (px)")
    ax.set_title("Module A Bounding Boxes (Current Frame)")

    if frame_det_df.empty:
        ax.text(
            canvas_w / 2,
            canvas_h / 2,
            "No detections in this frame",
            color="white",
            ha="center",
            va="center",
        )
        return fig

    df = frame_det_df.copy()
    df["Confidence"] = pd.to_numeric(df["Confidence"], errors="coerce")
    df = df[df["Confidence"].fillna(0.0) >= min_conf]

    if df.empty:
        ax.text(
            canvas_w / 2,
            canvas_h / 2,
            f"No detections >= {min_conf:.2f} confidence",
            color="white",
            ha="center",
            va="center",
        )
        return fig

    for _, row in df.iterrows():
        x1 = float(row["BBox_X1_px"])
        y1 = float(row["BBox_Y1_px"])
        x2 = float(row["BBox_X2_px"])
        y2 = float(row["BBox_Y2_px"])
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)

        is_hotspot = str(row.get("Class_Name", "")).lower() == "hotspot"
        edge = "#ef4444" if is_hotspot else "#38bdf8"

        rect = patches.Rectangle(
            (x1, y1),
            w,
            h,
            linewidth=1.8,
            edgecolor=edge,
            facecolor="none",
        )
        ax.add_patch(rect)
        label = f"{row.get('Target_Name', '')} ({row['Confidence']:.2f})"
        ax.text(x1, max(20, y1 - 8), label, color=edge, fontsize=8, weight="bold")

    plt.tight_layout()
    return fig


def render_module_a_section(frame_dets: pd.DataFrame, cum_dets: pd.DataFrame, frame_idx: int):
    st.subheader(f"🤖 Module A Object Detections — Frame {frame_idx}")

    min_conf = st.slider(
        "Minimum Confidence Filter",
        min_value=0.0,
        max_value=1.0,
        value=0.60,
        step=0.05,
        key="mod_a_conf_slider",
    )

    filtered_frame = frame_dets.copy()
    if not filtered_frame.empty and "Confidence" in filtered_frame.columns:
        filtered_frame["Confidence"] = pd.to_numeric(filtered_frame["Confidence"], errors="coerce")
        filtered_frame = filtered_frame[filtered_frame["Confidence"].fillna(0.0) >= min_conf]

    hotspot_in_frame = (
        int((filtered_frame["Class_Name"].astype(str).str.lower() == "hotspot").sum())
        if not filtered_frame.empty and "Class_Name" in filtered_frame.columns
        else 0
    )
    panel_in_frame = (
        int((filtered_frame["Class_Name"].astype(str).str.lower() == "panel").sum())
        if not filtered_frame.empty and "Class_Name" in filtered_frame.columns
        else 0
    )
    mean_conf = (
        f"{filtered_frame['Confidence'].mean():.2f}"
        if not filtered_frame.empty and filtered_frame["Confidence"].notna().any()
        else "N/A"
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Frame Detections", len(filtered_frame))
    m2.metric("Panels / Hotspots", f"{panel_in_frame} / {hotspot_in_frame}")
    m3.metric("Mean Confidence", mean_conf)

    col_box, col_tbl = st.columns([1.15, 1])

    with col_box:
        fig = render_frame_bboxes(frame_dets, min_conf=min_conf)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_tbl:
        st.markdown("**Current Frame Detections**")
        if not filtered_frame.empty:
            st.dataframe(filtered_frame, use_container_width=True)
        else:
            st.info("No detections match the current frame and confidence filter.")

    st.markdown("**Cumulative Detections Up to Current Frame**")
    if not cum_dets.empty and "Injected_Status" in cum_dets.columns:
        status_options = sorted(cum_dets["Injected_Status"].dropna().unique().tolist())
        selected_statuses = st.multiselect(
            "Filter by Injected_Status",
            options=status_options,
            default=status_options,
            key="mod_a_status_filter",
        )
        filtered_cum = cum_dets[cum_dets["Injected_Status"].isin(selected_statuses)]
    else:
        filtered_cum = cum_dets

    st.dataframe(filtered_cum, use_container_width=True)