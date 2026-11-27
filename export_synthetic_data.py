#!/usr/bin/env python3
"""
Export synthetic data from Module B simulation into CSV files for Microsoft Excel.
"""

import csv
import math
import random
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

from module_b_georeferencing_tracker import (
    CameraIntrinsics,
    DirectGeoreferencer,
    DronePose,
    ModuleB_Engine,
    TrackerConfig,
    haversine_m,
)


def export_all_synthetic_data(output_dir: Path = Path("synthetic_excel_data"), seed: int = 11):
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    cam = CameraIntrinsics(8.8, 13.2, 9.9, 4000, 3000)
    lat0, lon0 = 2.3138, 102.3190
    truth = DirectGeoreferencer(cam)

    # -------------------------------------------------------------------------
    # 1. Ground Truth Targets
    # -------------------------------------------------------------------------
    gt: List[Dict[str, Any]] = []
    for r in range(5):
        for c in range(4):
            gt.append(dict(name=f"P{r}{c}", cls=(0, "panel"), n=r * 2.0, e=(c - 1.5) * 1.1, w=1.0, l=1.7))
    gt.append(dict(name="HOT", cls=(1, "hotspot"), n=4.2, e=-0.65, w=0.25, l=0.25))

    for g in gt:
        g["corners_ne"] = [
            (g["n"] + g["l"] / 2, g["e"] - g["w"] / 2),
            (g["n"] + g["l"] / 2, g["e"] + g["w"] / 2),
            (g["n"] - g["l"] / 2, g["e"] + g["w"] / 2),
            (g["n"] - g["l"] / 2, g["e"] - g["w"] / 2),
        ]
        g["lat"], g["lon"] = truth.ned_to_gps(lat0, lon0, g["n"], g["e"])
        g["corners"] = [truth.ned_to_gps(lat0, lon0, n, e) for n, e in g["corners_ne"]]

    gt_file = output_dir / "1_ground_truth_targets.csv"
    with open(gt_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Target_Name", "Class_ID", "Class_Name", "North_m", "East_m",
            "Latitude_deg", "Longitude_deg", "Width_m", "Length_m", "Area_m2",
            "Corner_TL_Lat", "Corner_TL_Lon", "Corner_TR_Lat", "Corner_TR_Lon",
            "Corner_BR_Lat", "Corner_BR_Lon", "Corner_BL_Lat", "Corner_BL_Lon"
        ])
        for g in gt:
            c = g["corners"]
            writer.writerow([
                g["name"], g["cls"][0], g["cls"][1], round(g["n"], 4), round(g["e"], 4),
                f"{g['lat']:.8f}", f"{g['lon']:.8f}", g["w"], g["l"], round(g["w"] * g["l"], 4),
                f"{c[0][0]:.8f}", f"{c[0][1]:.8f}", f"{c[1][0]:.8f}", f"{c[1][1]:.8f}",
                f"{c[2][0]:.8f}", f"{c[2][1]:.8f}", f"{c[3][0]:.8f}", f"{c[3][1]:.8f}",
            ])

    # -------------------------------------------------------------------------
    # 2. Flight Trajectory & Telemetry per Frame
    # -------------------------------------------------------------------------
    n_frames = 30
    true_poses: List[DronePose] = []
    tele_poses: List[DronePose] = []
    for k in range(n_frames):
        n_m, e_m = -14.0 + 1.0 * k, 0.3 * math.sin(k / 3.0)
        la, lo = truth.ned_to_gps(lat0, lon0, n_m, e_m)
        tp = DronePose(
            latitude=la, longitude=lo, altitude_m=12.0 + 0.1 * math.sin(k / 2.0),
            yaw=rng.uniform(-0.5, 0.5), pitch=rng.uniform(-0.5, 0.5), roll=rng.uniform(-0.5, 0.5),
            gimbal_pitch=-80.0, timestamp=k * 0.5
        )
        true_poses.append(tp)
        # Telemetry with simulated GPS noise (~5cm) and IMU noise (~0.1 deg)
        nl, nn = truth.ned_to_gps(la, lo, rng.gauss(0, 0.05), rng.gauss(0, 0.05))
        tele_poses.append(replace(
            tp, latitude=nl, longitude=nn, altitude_m=tp.altitude_m + rng.gauss(0, 0.05),
            yaw=tp.yaw + rng.gauss(0, 0.1), pitch=tp.pitch + rng.gauss(0, 0.1),
            roll=tp.roll + rng.gauss(0, 0.1)
        ))

    tele_file = output_dir / "2_drone_telemetry_per_frame.csv"
    with open(tele_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Frame_Index", "Timestamp_s",
            "True_Lat", "True_Lon", "True_Alt_AGL_m",
            "Telemetry_Lat", "Telemetry_Lon", "Telemetry_Alt_AGL_m",
            "Drone_Yaw_deg", "Drone_Pitch_deg", "Drone_Roll_deg",
            "Gimbal_Yaw_deg", "Gimbal_Pitch_deg", "Gimbal_Roll_deg"
        ])
        for k in range(n_frames):
            t = true_poses[k]
            p = tele_poses[k]
            writer.writerow([
                k, f"{t.timestamp:.2f}",
                f"{t.latitude:.8f}", f"{t.longitude:.8f}", round(t.altitude_m, 3),
                f"{p.latitude:.8f}", f"{p.longitude:.8f}", round(p.altitude_m, 3),
                round(p.yaw, 3), round(p.pitch, 3), round(p.roll, 3),
                round(p.gimbal_yaw, 3), round(p.gimbal_pitch, 3), round(p.gimbal_roll, 3)
            ])

    # -------------------------------------------------------------------------
    # 3. Projected Detections per Frame (Module A simulator)
    # -------------------------------------------------------------------------
    frames: List[List[Tuple[int, Tuple[float, float, float, float]]]] = []
    for tp in true_poses:
        rot = truth.rotation_camera_to_ned(tp)
        dets: List[Tuple[int, Tuple[float, float, float, float]]] = []
        for gi, g in enumerate(gt):
            px = [truth.gps_to_pixel(la, lo, tp, rot) for la, lo in g["corners"]]
            if any(p_ is None for p_ in px):
                continue
            us, vs = [p_[0] for p_ in px], [p_[1] for p_ in px]
            if min(us) < 10 or min(vs) < 10 or max(us) > cam.image_w - 10 or max(vs) > cam.image_h - 10:
                continue
            dets.append((gi, (min(us), min(vs), max(us), max(vs))))
        frames.append(dets)

    victim = next(i for i, g in enumerate(gt) if g["name"] == "P22")
    vis = [k for k, d in enumerate(frames) if any(gi == victim for gi, _ in d)]
    drop = set(vis[3:7]) if len(vis) >= 10 else set()

    det_file = output_dir / "3_raw_detections_per_frame.csv"
    all_raw_detections = []
    with open(det_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Frame_Index", "Timestamp_s", "Detection_Index", "Target_Name",
            "Class_ID", "Class_Name", "BBox_X1_px", "BBox_Y1_px", "BBox_X2_px", "BBox_Y2_px",
            "Confidence", "Injected_Status"
        ])
        for k, dets in enumerate(frames):
            raw_for_frame = []
            det_idx = 0
            for gi, (x1, y1, x2, y2) in dets:
                name = gt[gi]["name"]
                cid, cname = gt[gi]["cls"]
                if gi == victim and k in drop:
                    writer.writerow([
                        k, f"{tele_poses[k].timestamp:.2f}", "-", name,
                        cid, cname, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                        "-", "DROPPED (Forced Dropout P22)"
                    ])
                    continue
                if rng.random() < 0.04:
                    writer.writerow([
                        k, f"{tele_poses[k].timestamp:.2f}", "-", name,
                        cid, cname, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                        "-", "DROPPED (Random 4% Miss)"
                    ])
                    continue

                nz = lambda: rng.gauss(0, 1.5)
                det_x1, det_y1 = round(x1 + nz(), 2), round(y1 + nz(), 2)
                det_x2, det_y2 = round(x2 + nz(), 2), round(y2 + nz(), 2)
                conf = round(rng.uniform(0.6, 0.98), 4)

                writer.writerow([
                    k, f"{tele_poses[k].timestamp:.2f}", det_idx, name,
                    cid, cname, det_x1, det_y1, det_x2, det_y2,
                    conf, "DETECTED"
                ])
                raw_for_frame.append([det_x1, det_y1, det_x2, det_y2, conf, cid, cname])
                det_idx += 1
            all_raw_detections.append(raw_for_frame)

    # -------------------------------------------------------------------------
    # 4. Engine Processing & Final Master Inventory
    # -------------------------------------------------------------------------
    engine = ModuleB_Engine(cam, TrackerConfig(max_misses=3, use_motion_compensation=True))
    for k in range(n_frames):
        engine.process_frame(k, all_raw_detections[k], tele_poses[k])
    catalog = engine.finalize_inventory(dedup_threshold_m=0.9)

    # Match catalog to ground truth
    used = set()
    catalog_rows = []
    for t in catalog:
        best, best_d = None, 1e9
        for gi, g in enumerate(gt):
            if gi in used or g["cls"][0] != t.class_id:
                continue
            d = haversine_m(t.latitude, t.longitude, g["lat"], g["lon"])
            if d < best_d:
                best, best_d = gi, d
        matched = best is not None and best_d < 0.5
        if matched:
            used.add(best)
            g_ref = gt[best]
            pos_err_cm = best_d * 100.0
            w_err_pct = (abs(t.width_m - g_ref["w"]) / g_ref["w"]) * 100.0
            l_err_pct = (abs(t.length_m - g_ref["l"]) / g_ref["l"]) * 100.0
            match_name = g_ref["name"]
        else:
            match_name = "Unknown"
            pos_err_cm = None
            w_err_pct = None
            l_err_pct = None
        catalog_rows.append((t, match_name, pos_err_cm, w_err_pct, l_err_pct))

    catalog_file = output_dir / "4_master_inventory_catalog.csv"
    with open(catalog_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Catalog_ID", "Class_Name", "Class_ID", "Severity",
            "Max_Confidence", "Mean_Confidence",
            "Estimated_Latitude", "Estimated_Longitude",
            "Estimated_Width_m", "Estimated_Length_m", "Estimated_Area_m2",
            "Hits_Count", "First_Frame", "Last_Frame",
            "First_Timestamp_s", "Last_Timestamp_s",
            "Merged_Track_IDs", "Matched_Truth_Target",
            "Position_Error_cm", "Width_Error_Percent", "Length_Error_Percent"
        ])
        for t, m_name, p_err, w_err, l_err in catalog_rows:
            merged_str = "+".join(str(i) for i in t.merged_track_ids) if t.merged_track_ids else str(t.track_id)
            writer.writerow([
                t.catalog_id, t.class_name, t.class_id, t.severity,
                t.confidence, t.mean_confidence,
                f"{t.latitude:.8f}", f"{t.longitude:.8f}",
                t.width_m, t.length_m, round(t.area_m2, 4),
                t.hits, t.first_frame, t.last_frame,
                f"{t.first_timestamp:.2f}", f"{t.last_timestamp:.2f}",
                merged_str, m_name,
                round(p_err, 2) if p_err is not None else "",
                round(w_err, 2) if w_err is not None else "",
                round(l_err, 2) if l_err is not None else "",
            ])

    print("Successfully exported 4 CSV files into:", output_dir.resolve())
    for item in sorted(output_dir.glob("*.csv")):
        print(f"  - {item.name}")

    # -------------------------------------------------------------------------
    # 5. Combined Multi-Tab Excel Workbook (XML Spreadsheet format)
    # -------------------------------------------------------------------------
    import html
    xml_file = output_dir / "all_synthetic_inspection_data.xls"
    sheets = [
        ("Ground Truth", gt_file),
        ("Drone Telemetry", tele_file),
        ("Raw Detections", det_file),
        ("Master Catalog", catalog_file),
    ]

    xml_parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<?mso-application progid="Excel.Sheet"?>',
        '<Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet"',
        ' xmlns:o="urn:schemas-microsoft-com:office:office"',
        ' xmlns:x="urn:schemas-microsoft-com:office:excel"',
        ' xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet"',
        ' xmlns:html="http://www.w3.org/TR/REC-html40">',
        '<Styles>',
        ' <Style ss:ID="Header">',
        '  <Font ss:Bold="1" ss:Color="#FFFFFF"/>',
        '  <Interior ss:Color="#1F4E79" ss:Pattern="Solid"/>',
        '  <Alignment ss:Horizontal="Center" ss:Vertical="Center"/>',
        ' </Style>',
        ' <Style ss:ID="Data">',
        '  <Alignment ss:Vertical="Center"/>',
        ' </Style>',
        '</Styles>',
    ]

    for s_name, s_path in sheets:
        with open(s_path, encoding="utf-8-sig") as f:
            reader = list(csv.reader(f))
        xml_parts.append(f'<Worksheet ss:Name="{s_name}"><Table>')
        for r_idx, row in enumerate(reader):
            style = "Header" if r_idx == 0 else "Data"
            xml_parts.append("<Row>")
            for cell in row:
                try:
                    float(cell)
                    is_num = True
                except ValueError:
                    is_num = False
                c_type = "Number" if is_num else "String"
                c_val = cell if is_num else html.escape(cell)
                xml_parts.append(f'<Cell ss:StyleID="{style}"><Data ss:Type="{c_type}">{c_val}</Data></Cell>')
            xml_parts.append("</Row>")
        xml_parts.append("</Table></Worksheet>")

    xml_parts.append("</Workbook>")
    xml_file.write_text("\n".join(xml_parts), encoding="utf-8")
    print(f"  - {xml_file.name} (Multi-tab Excel workbook)")


if __name__ == "__main__":
    export_all_synthetic_data()
