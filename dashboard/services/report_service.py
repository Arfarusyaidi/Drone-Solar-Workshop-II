"""
report_service.py - Inspection Report Generator (PDF + CSV + Report History)
============================================================================
Generates structured solar-farm inspection reports from real Module A + Module B outputs
and engineer review records using matplotlib PdfPages (zero extra third-party installs).
Never claims RGB visual detections confirm thermal or electrical faults without IR/sensor data.
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

import mission_db as MDB

ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS_DIR = ROOT / "outputs" / "reports"


def generate_inspection_pdf(
    *,
    mission_id: str,
    site_name: str,
    source_label: str,
    cat_df: pd.DataFrame,
    tel_df: pd.DataFrame,
    geo_state: Optional[Mapping[str, Any]] = None,
    constraints: Optional[Mapping[str, Any]] = None,
    reviews: Optional[Mapping[str, Mapping[str, Any]]] = None,
    block_tags: Optional[Mapping[str, Mapping[str, str]]] = None,
    save_to_disk: bool = True,
    db_path: Path = MDB.DB_PATH,
) -> Dict[str, Any]:
    """Build a multi-page PDF inspection report and return bytes + saved file path + summary."""
    reviews = reviews or {}
    block_tags = block_tags or {}
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    work = cat_df.copy() if cat_df is not None else pd.DataFrame()
    if not work.empty:
        def _lbl(r):
            pc = str(r.get("Panel_Condition") or "").lower()
            if pc == "normal": return "Normal"
            if pc == "dirty_soiled": return "Dirty or soiled"
            if pc == "damaged": return "Damaged"
            cn = str(r.get("Class_Name") or "").lower()
            if cn in ("panel", "solar_panel", "normal"): return "Normal"
            if "dirty" in cn or "soil" in cn: return "Dirty or soiled"
            if "damag" in cn or "hot" in cn: return "Damaged"
            return str(r.get("Class_Name") or "Unknown")

        work["Condition"] = [_lbl(r) for r in work.to_dict("records")]
        work["Review_Status"] = [
            (reviews.get(str(cid)) or {}).get("review_status", "Pending review")
            for cid in work["Catalog_ID"]
        ]
        work["Engineering_Severity"] = [
            (reviews.get(str(cid)) or {}).get("engineering_severity", "Not Assessed")
            for cid in work["Catalog_ID"]
        ]
        work["Maintenance_Action"] = [
            (reviews.get(str(cid)) or {}).get("maintenance_action", "None")
            for cid in work["Catalog_ID"]
        ]
        work["Work_Order_Status"] = [
            (reviews.get(str(cid)) or {}).get("work_order_status", "None")
            for cid in work["Catalog_ID"]
        ]
        work["Asset_Block"] = [
            (block_tags.get(str(cid)) or {}).get("asset_group", "Unmapped")
            for cid in work["Catalog_ID"]
        ]
    else:
        for col in ("Condition", "Review_Status", "Engineering_Severity", "Maintenance_Action", "Work_Order_Status", "Asset_Block"):
            work[col] = []

    total_n = len(work)
    dmg_n = int((work["Condition"] == "Damaged").sum()) if total_n else 0
    dirty_n = int((work["Condition"] == "Dirty or soiled").sum()) if total_n else 0
    norm_n = int((work["Condition"] == "Normal").sum()) if total_n else 0
    rev_n = int((work["Review_Status"] != "Pending review").sum()) if total_n else 0

    cov_pct = 100.0 * float(((geo_state or {}).get("coverage") or {}).get("covered_fraction", 0.0))
    sv = (constraints or {}).get("survey") or {}
    alt_m = sv.get("altitude_agl_m")
    gsd_cm = sv.get("gsd_cm_px")

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # Page 1: Executive Summary & Condition Breakdown
        fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
        fig.patch.set_facecolor("#FFFFFF")
        ax_txt = fig.add_axes([0.07, 0.48, 0.86, 0.46])
        ax_txt.axis("off")

        header_lines = [
            ("SOLAR FARM INSPECTION REPORT", 18, "bold", "#172B45"),
            (f"Mission ID: {mission_id}    |    Site: {site_name or 'Recorded Solar Site'}", 11, "bold", "#D97706"),
            (f"Generated: {now_str}    |    Data Source: {source_label}", 9.5, "normal", "#526174"),
            ("", 6, "normal", "#172B45"),
            ("1. FLIGHT & SURVEY SUMMARY (FROM MODULE B & MODULE C)", 11.5, "bold", "#172B45"),
            (f"   • Telemetry frames logged: {len(tel_df) if tel_df is not None else 0}", 10, "normal", "#172B45"),
            (f"   • Survey altitude / GSD: {f'{alt_m:.1f} m AGL' if alt_m else 'N/A'}  /  {f'{gsd_cm:.2f} cm/px' if gsd_cm else 'N/A'}", 10, "normal", "#172B45"),
            (f"   • Observed AOI coverage (Module B): {cov_pct:.1f}%", 10, "normal", "#172B45"),
            ("", 6, "normal", "#172B45"),
            ("2. DETECTION & TRACKING SUMMARY (MODULE A -> MODULE B)", 11.5, "bold", "#172B45"),
            (f"   • Total georeferenced catalog targets: {total_n}", 10, "normal", "#172B45"),
            (f"   • Normal panels: {norm_n}    |    Dirty / soiled: {dirty_n}    |    Damaged (visual RGB): {dmg_n}", 10, "normal", "#172B45"),
            (f"   • Engineer-reviewed findings: {rev_n} / {total_n}", 10, "normal", "#172B45"),
            ("", 6, "normal", "#172B45"),
            ("3. ENGINEERING & SENSOR LIMITATION NOTICE", 10.5, "bold", "#DC2626"),
            ("   Visual RGB camera detections identify visible surface conditions (soiling, physical cracks, discoloration).", 9, "normal", "#526174"),
            ("   RGB detections do NOT confirm internal thermal hotspots or electrical faults without calibrated IR/electrical testing.", 9, "normal", "#526174"),
            ("   Geolocated positions are Module B estimates subject to drone GPS/attitude accuracy (see 1-sigma uncertainty).", 9, "normal", "#526174"),
        ]
        y = 0.96
        for text, size, weight, color in header_lines:
            ax_txt.text(0.0, y, text, fontsize=size, fontweight=weight, color=color, va="top", family="sans-serif")
            y -= 0.052 if size >= 11 else 0.043

        # Bar chart of conditions
        ax_bar = fig.add_axes([0.12, 0.10, 0.76, 0.30])
        cats = ["Normal", "Dirty or soiled", "Damaged"]
        vals = [norm_n, dirty_n, dmg_n]
        cols = ["#16A34A", "#F59E0B", "#DC2626"]
        bars = ax_bar.bar(cats, vals, color=cols, width=0.5)
        ax_bar.set_title("Georeferenced Panel Condition Breakdown", fontsize=12, fontweight="bold", color="#172B45")
        ax_bar.set_ylabel("Cataloged Targets", color="#172B45")
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
        for bar, v in zip(bars, vals):
            ax_bar.text(bar.get_x() + bar.get_width() / 2, v + max(vals + [1]) * 0.03, str(v),
                        ha="center", va="bottom", fontweight="bold", color="#172B45")
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Geolocated Inspection Findings Table (top 35 priority targets: Damaged -> Dirty -> Normal)
        fig2 = plt.figure(figsize=(8.27, 11.69))
        fig2.patch.set_facecolor("#FFFFFF")
        ax_tbl = fig2.add_axes([0.04, 0.05, 0.92, 0.88])
        ax_tbl.axis("off")
        ax_tbl.set_title("Geolocated Inspection Findings & Review Status (Module B Inventory)",
                         fontsize=12.5, fontweight="bold", color="#172B45", pad=12)

        if not work.empty:
            sev_order = {
                "P1 — Critical (Safety / Outage)": 0,
                "P2 — High (Damaged Module)": 1,
                "P3 — Medium (Soiling / Output Loss)": 2,
                "P4 — Low (Monitor)": 3,
                "Not Assessed": 4,
            }
            prio_order = {"Damaged": 0, "Dirty or soiled": 1, "Normal": 2}
            ordered = (
                work.assign(
                    _s=work["Engineering_Severity"].map(lambda x: sev_order.get(x, 4)),
                    _p=work["Condition"].map(lambda x: prio_order.get(x, 3)),
                )
                .sort_values(["_s", "_p", "Catalog_ID"])
                .head(32)
            )
            rows_data = []
            for r in ordered.to_dict("records"):
                conf = pd.to_numeric(r.get("Confidence"), errors="coerce")
                lat = pd.to_numeric(r.get("Estimated_Latitude"), errors="coerce")
                lon = pd.to_numeric(r.get("Estimated_Longitude"), errors="coerce")
                sev_short = str(r.get("Engineering_Severity") or "Not Assessed").split("—")[0].strip()
                act_short = str(r.get("Maintenance_Action") or "None")
                if len(act_short) > 22:
                    act_short = act_short[:20] + "…"
                blk_short = str(r.get("Asset_Block") or "Unmapped")
                if len(blk_short) > 18:
                    blk_short = blk_short[:16] + "…"
                rows_data.append([
                    str(r.get("Catalog_ID")),
                    str(r.get("Condition")),
                    f"{float(conf) * 100:.0f}%" if pd.notna(conf) else "n/a",
                    sev_short,
                    f"{float(lat):.5f}, {float(lon):.5f}" if (pd.notna(lat) and pd.notna(lon)) else "n/a",
                    blk_short,
                    act_short,
                    str(r.get("Review_Status")),
                ])
            col_labels = ["ID", "Condition", "AI Conf", "Severity", "WGS84 (Lat, Lon)", "Block / Inv", "Action", "Review"]
            tbl = ax_tbl.table(cellText=rows_data, colLabels=col_labels, loc="upper center", cellLoc="left")
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(6.8)
            tbl.scale(1.0, 1.35)
            for (ri, ci), cell in tbl.get_celld().items():
                if ri == 0:
                    cell.set_facecolor("#172B45")
                    cell.set_text_props(color="#FFFFFF", fontweight="bold")
                else:
                    cell.set_facecolor("#F8FAFC" if ri % 2 == 0 else "#FFFFFF")
                cell.set_edgecolor("#CBD5E1")
        else:
            ax_tbl.text(0.5, 0.5, "No georeferenced findings in this run.", ha="center", va="center", color="#526174")
        pdf.savefig(fig2)
        plt.close(fig2)

    pdf_bytes = buf.getvalue()
    summary = {
        "mission_id": mission_id,
        "site_name": site_name,
        "generated_at": now_str,
        "total_targets": total_n,
        "normal": norm_n,
        "dirty_soiled": dirty_n,
        "damaged": dmg_n,
        "reviewed": rev_n,
        "coverage_pct": round(cov_pct, 1),
    }

    saved_path: Optional[Path] = None
    if save_to_disk:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        safe_id = "".join(c if c.isalnum() or c in "_-." else "_" for c in str(mission_id)) or "MISSION"
        saved_path = REPORTS_DIR / f"inspection_report_{safe_id}_{time.strftime('%Y%m%d_%H%M%S')}.pdf"
        saved_path.write_bytes(pdf_bytes)
        MDB.record_report(mission_id, site_name, "PDF", saved_path, summary, db_path=db_path)

    return {"pdf_bytes": pdf_bytes, "file_path": str(saved_path) if saved_path else None, "summary": summary}


def build_findings_csv(
    cat_df: pd.DataFrame,
    reviews: Optional[Mapping[str, Mapping[str, Any]]] = None,
    block_tags: Optional[Mapping[str, Mapping[str, str]]] = None,
) -> bytes:
    reviews = reviews or {}
    block_tags = block_tags or {}
    df = cat_df.copy() if cat_df is not None else pd.DataFrame()
    if not df.empty and "Catalog_ID" in df.columns:
        cids = [str(cid) for cid in df["Catalog_ID"]]
        df["Asset_Block"] = [(block_tags.get(c) or {}).get("block_name", "Unmapped") for c in cids]
        df["Cluster_ID"] = [(block_tags.get(c) or {}).get("cluster_id", "") for c in cids]
        df["Inverter_ID"] = [(block_tags.get(c) or {}).get("inverter_id", "") for c in cids]
        df["Review_Status"] = [(reviews.get(c) or {}).get("review_status", "Pending review") for c in cids]
        df["Engineering_Severity"] = [(reviews.get(c) or {}).get("engineering_severity", "Not Assessed") for c in cids]
        df["Maintenance_Action"] = [(reviews.get(c) or {}).get("maintenance_action", "None") for c in cids]
        df["Work_Order_Status"] = [(reviews.get(c) or {}).get("work_order_status", "None") for c in cids]
        df["Assigned_To"] = [(reviews.get(c) or {}).get("assigned_to", "") for c in cids]
        df["Due_Date"] = [(reviews.get(c) or {}).get("due_date", "") for c in cids]
        df["Review_Notes"] = [(reviews.get(c) or {}).get("notes", "") for c in cids]
    return df.to_csv(index=False).encode("utf-8")
