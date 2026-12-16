import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

CONDITION_COLOURS = {
    "Normal": "#60a5fa", "Dirty or soiled": "#fbbf24", "Damaged": "#ef4444", "Uncertain": "#c084fc",
}


def _edge_colour(row) -> str:
    cond = row.get("Condition") if hasattr(row, "get") else None
    if isinstance(cond, str) and cond in CONDITION_COLOURS:
        return CONDITION_COLOURS[cond]
    return "#ef4444" if str(row.get("Class_Name", "")).lower() == "hotspot" else "#38bdf8"   # legacy CSV classes


def render_frame_bboxes(
    frame_det_df: pd.DataFrame,
    min_conf: float = 0.0,
    canvas_w: int = 2600,
    canvas_h: int = 3000,
    image=None,
):
    """Bounding boxes of the current frame. If a real image is supplied it is drawn underneath the boxes."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, canvas_w)
    ax.set_ylim(canvas_h, 0)  # Top-left pixel origin
    ax.set_facecolor("#111827")
    if image is not None:
        ax.imshow(image, extent=(0, canvas_w, canvas_h, 0), aspect="auto")
    ax.set_xlabel("X (px)")
    ax.set_ylabel("Y (px)")
    ax.set_title("Module A Bounding Boxes (Current Frame)")

    def _note(text):
        ax.text(canvas_w / 2, canvas_h / 2, text, color="white", ha="center", va="center",
                bbox=dict(facecolor="#111827", alpha=0.7, edgecolor="none"))

    if frame_det_df.empty:
        _note("No detections in this frame")
        return fig

    df = frame_det_df.copy()
    df["Confidence"] = pd.to_numeric(df["Confidence"], errors="coerce")
    df = df[df["Confidence"].fillna(0.0) >= min_conf]

    if df.empty:
        _note(f"No detections >= {min_conf:.2f} confidence")
        return fig

    label_size = max(6, min(9, canvas_w / 90))
    for _, row in df.iterrows():
        x1 = float(row["BBox_X1_px"])
        y1 = float(row["BBox_Y1_px"])
        x2 = float(row["BBox_X2_px"])
        y2 = float(row["BBox_Y2_px"])
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        edge = _edge_colour(row)
        ax.add_patch(patches.Rectangle((x1, y1), w, h, linewidth=1.8, edgecolor=edge, facecolor="none"))
        label = f"{row.get('Target_Name', '')} ({row['Confidence']:.2f})"
        ax.text(x1, max(canvas_h * 0.01, y1 - canvas_h * 0.005), label, color=edge, fontsize=label_size, weight="bold")

    plt.tight_layout()
    return fig


def render_module_a_section(frame_dets: pd.DataFrame, cum_dets: pd.DataFrame, frame_idx: int,
                            image=None, image_size=None, packet: dict | None = None):
    st.subheader(f"Module A object detections — frame {frame_idx}")
    if packet is not None and not (packet.get("frame_status") or {}).get("processed", True):
        reason = (packet.get("module_a") or {}).get("skipped_reason", "pre-gated by Module B")
        st.info(f"YOLO inference was skipped on frame {frame_idx} ({reason}); Module B retained telemetry without penalising tracks.",
                title="Frame pre-gated by Module B")

    real = "Condition" in frame_dets.columns        # real Module A output vs. legacy CSV
    min_conf = st.slider(
        "Minimum Confidence Filter",
        min_value=0.0,
        max_value=1.0,
        value=0.25 if real else 0.60,
        step=0.05,
        key="mod_a_conf_slider",
    )

    filtered_frame = frame_dets.copy()
    if not filtered_frame.empty and "Confidence" in filtered_frame.columns:
        filtered_frame["Confidence"] = pd.to_numeric(filtered_frame["Confidence"], errors="coerce")
        filtered_frame = filtered_frame[filtered_frame["Confidence"].fillna(0.0) >= min_conf]

    mean_conf = (
        f"{filtered_frame['Confidence'].mean():.2f}"
        if not filtered_frame.empty and filtered_frame["Confidence"].notna().any()
        else "N/A"
    )

    if real:
        counts = {c: int((filtered_frame["Condition"] == c).sum()) if not filtered_frame.empty else 0
                  for c in CONDITION_COLOURS}
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Panels in frame", len(filtered_frame))
        m2.metric("Normal", counts["Normal"])
        m3.metric("Dirty / Damaged", f"{counts['Dirty or soiled']} / {counts['Damaged']}")
        m4.metric("Uncertain", counts["Uncertain"])
        m5.metric("Mean confidence", mean_conf)
    else:
        hotspot_in_frame = (
            int((filtered_frame["Class_Name"].astype(str).str.lower() == "hotspot").sum())
            if not filtered_frame.empty and "Class_Name" in filtered_frame.columns else 0
        )
        panel_in_frame = (
            int((filtered_frame["Class_Name"].astype(str).str.lower() == "panel").sum())
            if not filtered_frame.empty and "Class_Name" in filtered_frame.columns else 0
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Frame Detections", len(filtered_frame))
        m2.metric("Panels / Hotspots", f"{panel_in_frame} / {hotspot_in_frame}")
        m3.metric("Mean Confidence", mean_conf)

    col_box, col_tbl = st.columns([1.15, 1])

    with col_box:
        cw, ch = (image_size if image_size else (2600, 3000))
        fig = render_frame_bboxes(frame_dets, min_conf=min_conf, canvas_w=int(cw), canvas_h=int(ch), image=image)
        st.pyplot(fig, width="stretch", alt="Module A solar panel bounding boxes and condition classes in the active frame")
        plt.close(fig)
        if real:
            st.caption("Blue = Normal · Amber = Dirty / soiled · Red = Damaged · Purple = Uncertain (panel found, condition unclear). "
                       + ("Real uploaded image shown." if image is not None else
                          "Original image is not bundled with the batch JSON, so bounding boxes are drawn on a scaled canvas."))

    with col_tbl:
        st.markdown("**Current frame detections**")
        if not filtered_frame.empty:
            st.dataframe(filtered_frame, hide_index=True,
                         alt="Module A panel detections and confidence scores in the current frame")
            if real:
                st.caption("Confidence = value sent to Module B (Model 1 box confidence, or Model 1 threshold floor for "
                           "'Uncertain' boxes read from batch JSON). Condition_Confidence = Model 2.")
        elif real and frame_dets.empty:
            st.info("No Module A detections on this frame. Use the sidebar button to jump to the next frame with imagery.")
        else:
            st.info("No detections match the current frame and confidence filter.")

    st.markdown("**Cumulative detections up to current frame**")
    status_col = next((c for c in ("Module_A_Status", "Injected_Status") if c in cum_dets.columns), None)
    if real and not cum_dets.empty:
        breakdown = cum_dets["Condition"].value_counts().reindex(list(CONDITION_COLOURS), fill_value=0)
        st.bar_chart(breakdown.rename("detections"), horizontal=True,
                     alt="Cumulative detected solar panel counts grouped by condition class")
    if not cum_dets.empty and status_col:
        status_options = sorted(cum_dets[status_col].dropna().unique().tolist())
        selected_statuses = st.multiselect(
            f"Filter by {status_col}",
            options=status_options,
            default=status_options,
            key="mod_a_status_filter",
        )
        filtered_cum = cum_dets[cum_dets[status_col].isin(selected_statuses)]
    else:
        filtered_cum = cum_dets

    st.dataframe(filtered_cum, hide_index=True, alt="Cumulative Module A detections up to the selected frame")
