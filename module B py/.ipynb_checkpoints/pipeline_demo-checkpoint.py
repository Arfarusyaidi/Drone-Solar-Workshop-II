"""
pipeline_demo.py — End-to-End REOLA + Module B Demonstration
=============================================================
Simulates the complete data flow WITHOUT requiring a real drone or
satellite imagery:

  1. Generates a synthetic satellite map (coloured grid of "panels").
  2. Builds the REOLA FAISS index offline.
  3. Simulates a drone flight over the map (cropping from the map).
  4. Runs REOLA localization on each simulated frame.
  5. Generates synthetic Module A detections (bounding boxes on panels).
  6. Feeds everything into Module B georeferencing pipeline.
  7. Exports results to GeoJSON + prints an accuracy report.

Usage:
    python pipeline_demo.py

    # With GPU:
    python pipeline_demo.py --device cuda

    # Custom output directory:
    python pipeline_demo.py --output ./my_results
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ── Local imports ─────────────────────────────────────────────────────
from reola_indexer import (
    SCALES,
    ScaleConfig,
    build_reola_index,
    FAISSIndexBuilder,
)
from reola_localizer import REOLALocalizer, compute_drone_gsd
from module_b_georeference import (
    CameraIntrinsics,
    DirectGeoreferencer,
    DimensionEstimator,
    DronePose,
    GeoTrackedObject,
    SpatialDeduplicator,
    GeoJSONExporter,
    KMLExporter,
    _haversine,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("pipeline_demo")


# ══════════════════════════════════════════════════════════════════════
# 1. Synthetic Data Generators
# ══════════════════════════════════════════════════════════════════════

def generate_synthetic_satellite_map(
    width_px: int = 512,
    height_px: int = 512,
    panel_rows: int = 8,
    panel_cols: int = 12,
) -> np.ndarray:
    """
    Generate a synthetic satellite map with a grid of coloured rectangles
    representing solar panels on a brown "ground" background.

    Returns:
        BGR image (height_px × width_px × 3).
    """
    # Brown earth background
    img = np.full((height_px, width_px, 3), [60, 80, 120], dtype=np.uint8)

    # Panel grid
    margin_x = width_px // (panel_cols + 1)
    margin_y = height_px // (panel_rows + 1)
    panel_w = int(margin_x * 0.7)
    panel_h = int(margin_y * 0.6)

    for r in range(panel_rows):
        for c in range(panel_cols):
            x0 = (c + 1) * margin_x - panel_w // 2
            y0 = (r + 1) * margin_y - panel_h // 2

            # Dark blue-ish panels with slight variation
            blue = 140 + np.random.randint(-15, 15)
            green = 40 + np.random.randint(-10, 10)
            color = (int(blue), int(green), 20)

            cv2.rectangle(img, (x0, y0), (x0 + panel_w, y0 + panel_h), color, -1)

            # Thin frame border
            cv2.rectangle(img, (x0, y0), (x0 + panel_w, y0 + panel_h),
                          (180, 180, 180), 1)

    # Add some noise for realism
    noise = np.random.normal(0, 5, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    logger.info(
        "Synthetic satellite map: %d×%d px, %d×%d panel grid",
        width_px, height_px, panel_rows, panel_cols,
    )
    return img


def simulate_drone_flight(
    satellite_map: np.ndarray,
    n_frames: int = 20,
    crop_size: int = 128,
    origin_lat: float = 2.3121,
    origin_lon: float = 102.3188,
    gsd: float = 1.0,
) -> list[dict]:
    """
    Simulate a lawn-mowing drone flight over the satellite map by
    cropping regions from it.

    Returns list of dicts:
        {
            "frame": np.ndarray (crop),
            "true_lat": float,
            "true_lon": float,
            "true_heading": float,
            "altitude_m": float,
            "frame_idx": int,
        }
    """
    map_h, map_w = satellite_map.shape[:2]
    max_x = map_w - crop_size
    max_y = map_h - crop_size

    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(origin_lat))

    flight_data = []

    for i in range(n_frames):
        # Lawn-mowing pattern
        progress = i / max(n_frames - 1, 1)
        row_fraction = progress
        col_fraction = (i % 5) / 4.0
        if (i // 5) % 2 == 1:
            col_fraction = 1.0 - col_fraction  # reverse direction

        x = int(col_fraction * max_x)
        y = int(row_fraction * max_y)

        # Crop
        crop = satellite_map[y : y + crop_size, x : x + crop_size].copy()

        # Ground truth GPS
        center_x = x + crop_size // 2
        center_y = y + crop_size // 2
        true_lat = origin_lat - (center_y * gsd) / m_per_deg_lat
        true_lon = origin_lon + (center_x * gsd) / m_per_deg_lon

        # Heading (approximate from direction of travel)
        heading = 90.0 if (i // 5) % 2 == 0 else 270.0
        if i > 0 and i % 5 == 0:
            heading = 180.0  # turning south

        flight_data.append({
            "frame": crop,
            "true_lat": true_lat,
            "true_lon": true_lon,
            "true_heading": heading,
            "altitude_m": 40.0,
            "frame_idx": i,
        })

    logger.info("Simulated %d drone frames (crop=%dpx)", n_frames, crop_size)
    return flight_data


def generate_synthetic_detections(
    frame: np.ndarray,
    n_detections: int = 3,
) -> np.ndarray:
    """
    Generate random bounding box detections within the frame,
    simulating Module A output.

    Returns:
        (N, 6) array: [x1, y1, x2, y2, confidence, class_id]
    """
    h, w = frame.shape[:2]
    detections = []

    for _ in range(n_detections):
        bw = np.random.randint(15, 35)
        bh = np.random.randint(10, 25)
        cx = np.random.randint(bw, w - bw)
        cy = np.random.randint(bh, h - bh)
        conf = np.random.uniform(0.6, 0.99)
        cls_id = 0  # solar_panel

        detections.append([
            cx - bw, cy - bh, cx + bw, cy + bh, conf, cls_id,
        ])

    return np.array(detections, dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════
# 2. Main Pipeline
# ══════════════════════════════════════════════════════════════════════

def run_demo(
    output_dir: str = "./demo_output",
    device: str | None = None,
    n_frames: int = 20,
    use_small_scales: bool = True,
):
    """
    Execute the full REOLA + Module B demo pipeline.

    Args:
        output_dir:       Where to save outputs (GeoJSON, map image, etc.).
        device:           Torch device ("cuda" / "cpu" / None for auto).
        n_frames:         Number of simulated drone frames.
        use_small_scales: If True, use only S3 scale for faster demo.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("  REOLA + Module B Pipeline Demo")
    logger.info("=" * 70)

    # ── Configuration ─────────────────────────────────────────────────
    ORIGIN_LAT = 2.3121       # Melaka, Malaysia (example solar farm)
    ORIGIN_LON = 102.3188
    MAP_GSD = 1.0             # 1 m/px
    ALTITUDE = 40.0           # metres AGL

    # Camera: DJI-like specs
    camera = CameraIntrinsics.from_physical(
        focal_length_mm=6.72,
        sensor_width_mm=13.2,
        image_w=128,          # Simulated small frames
        image_h=128,
        dist=np.zeros(5),
    )

    # Smaller scales for demo speed
    demo_scales = [
        ScaleConfig("S3", 128, 25, 50),
    ] if use_small_scales else SCALES

    # ══════════════════════════════════════════════════════════════════
    # PHASE 1: Offline Indexing
    # ══════════════════════════════════════════════════════════════════
    logger.info("")
    logger.info("▶ PHASE 1: Generate satellite map & build REOLA index")
    logger.info("-" * 50)

    sat_map = generate_synthetic_satellite_map(512, 512)
    map_path = out / "synthetic_satellite_map.png"
    cv2.imwrite(str(map_path), sat_map)
    logger.info("Satellite map saved: %s", map_path)

    index_dir = out / "reola_index"
    t0 = time.perf_counter()

    builder = build_reola_index(
        satellite_map_path=str(map_path),
        origin_lat=ORIGIN_LAT,
        origin_lon=ORIGIN_LON,
        output_dir=str(index_dir),
        reference_gsd=MAP_GSD,
        device=device,
        batch_size=32,
        scales=demo_scales,
    )

    t_index = time.perf_counter() - t0
    logger.info("Indexing complete in %.1f s", t_index)

    # ══════════════════════════════════════════════════════════════════
    # PHASE 2: Online Localization + Module B Georeferencing
    # ══════════════════════════════════════════════════════════════════
    logger.info("")
    logger.info("▶ PHASE 2: Simulated flight → REOLA + Module B")
    logger.info("-" * 50)

    # Initialize REOLA localizer
    localizer = REOLALocalizer(
        faiss_index=builder.index,
        metadata=builder.metadata,
        device=device,
        scales=demo_scales,
    )

    # Initialize Module B
    georef = DirectGeoreferencer(camera)
    dim_est = DimensionEstimator(camera, georef)
    deduplicator = SpatialDeduplicator(distance_threshold_m=3.0)

    # Simulate flight
    flight = simulate_drone_flight(
        sat_map, n_frames=n_frames, crop_size=128,
        origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON, gsd=MAP_GSD,
    )

    all_geo_objects: list[GeoTrackedObject] = []
    localization_errors: list[float] = []
    track_id_counter = 0

    for fdata in flight:
        frame = fdata["frame"]
        frame_idx = fdata["frame_idx"]
        true_lat = fdata["true_lat"]
        true_lon = fdata["true_lon"]

        # ── REOLA localization ────────────────────────────────────────
        result = localizer.localize(frame)

        # ── Accuracy measurement ──────────────────────────────────────
        error_m = _haversine(
            result.latitude, result.longitude, true_lat, true_lon,
        )
        localization_errors.append(error_m)

        logger.info(
            "  Frame %2d | REOLA: (%.6f, %.6f) | Truth: (%.6f, %.6f) | "
            "Error: %6.1f m | Conf: %.3f | Scale: %s | %.0f ms%s",
            frame_idx,
            result.latitude, result.longitude,
            true_lat, true_lon,
            error_m, result.confidence, result.best_scale,
            result.processing_ms,
            " ⚠️ DEGRADED" if result.is_degraded else "",
        )

        # ── Module A simulation (synthetic detections) ────────────────
        detections = generate_synthetic_detections(frame, n_detections=3)

        # ── Module B georeferencing ───────────────────────────────────
        # Use REOLA's estimated pose (simulating GNSS-denied)
        pose = DronePose(
            lat=result.latitude,
            lon=result.longitude,
            altitude_m=fdata["altitude_m"],
            heading_deg=result.heading_deg,
            gimbal_pitch_deg=-90.0,  # Nadir
        )

        for det in detections:
            x1, y1, x2, y2, conf, cls_id = det
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            gps = georef.pixel_to_gps(cx, cy, pose)
            if gps is None:
                continue

            lat, lon = gps
            w_m, h_m = dim_est.estimate(x1, y1, x2, y2, pose)

            all_geo_objects.append(GeoTrackedObject(
                track_id=track_id_counter,
                class_name="solar_panel" if int(cls_id) == 0 else f"class_{int(cls_id)}",
                confidence=float(conf),
                latitude=lat,
                longitude=lon,
                width_m=w_m,
                height_m=h_m,
                frame_idx=frame_idx,
                timestamp=f"2026-10-19T15:00:{frame_idx:02d}+08:00",
            ))
            track_id_counter += 1

    # ══════════════════════════════════════════════════════════════════
    # PHASE 3: Spatial Deduplication & GIS Export
    # ══════════════════════════════════════════════════════════════════
    logger.info("")
    logger.info("▶ PHASE 3: Deduplication & GIS Export")
    logger.info("-" * 50)

    unique_objects = deduplicator.deduplicate(all_geo_objects)

    # GeoJSON export
    geojson_path = GeoJSONExporter.export(
        unique_objects, out / "inspection_results.geojson",
    )

    # KML export
    kml_path = KMLExporter.export(
        unique_objects, out / "inspection_results.kml",
        document_name="Solar Farm Inspection Demo",
    )

    # ══════════════════════════════════════════════════════════════════
    # PHASE 4: Accuracy Report
    # ══════════════════════════════════════════════════════════════════
    logger.info("")
    logger.info("▶ PHASE 4: Accuracy Report")
    logger.info("=" * 70)

    errors = np.array(localization_errors)
    report = {
        "total_frames": n_frames,
        "total_detections_raw": len(all_geo_objects),
        "total_detections_unique": len(unique_objects),
        "localization_error_m": {
            "mean": float(np.mean(errors)),
            "median": float(np.median(errors)),
            "std": float(np.std(errors)),
            "min": float(np.min(errors)),
            "max": float(np.max(errors)),
            "p90": float(np.percentile(errors, 90)),
            "p95": float(np.percentile(errors, 95)),
        },
        "gsd_m_per_px": compute_drone_gsd(
            ALTITUDE, camera.sensor_width_mm,
            camera.focal_length_mm, camera.image_w,
        ),
    }

    # Console output
    print()
    print("┌──────────────────────────────────────────────────┐")
    print("│           REOLA + MODULE B PIPELINE REPORT       │")
    print("├──────────────────────────────────────────────────┤")
    print(f"│  Frames Processed:        {report['total_frames']:>6}               │")
    print(f"│  Raw Detections:          {report['total_detections_raw']:>6}               │")
    print(f"│  Unique (Deduplicated):   {report['total_detections_unique']:>6}               │")
    print(f"│  GSD:                     {report['gsd_m_per_px']:>6.3f} m/px          │")
    print("├──────────────────────────────────────────────────┤")
    print("│  REOLA Localization Error:                       │")
    print(f"│    Mean:    {report['localization_error_m']['mean']:>8.2f} m                     │")
    print(f"│    Median:  {report['localization_error_m']['median']:>8.2f} m                     │")
    print(f"│    Std:     {report['localization_error_m']['std']:>8.2f} m                     │")
    print(f"│    P90:     {report['localization_error_m']['p90']:>8.2f} m                     │")
    print(f"│    P95:     {report['localization_error_m']['p95']:>8.2f} m                     │")
    print("├──────────────────────────────────────────────────┤")
    print(f"│  GeoJSON:  {str(geojson_path):<38} │")
    print(f"│  KML:      {str(kml_path):<38} │")
    print("└──────────────────────────────────────────────────┘")
    print()

    # Save report JSON
    report_path = out / "pipeline_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Report saved: %s", report_path)

    # Save camera calibration for reference
    camera.save_json(out / "camera_calibration.json")

    return report


# ══════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="REOLA + Module B End-to-End Pipeline Demo",
    )
    parser.add_argument(
        "--output", default="./demo_output",
        help="Output directory (default: ./demo_output)",
    )
    parser.add_argument(
        "--device", default=None,
        help="Torch device: 'cuda', 'cpu', or auto-detect (default)",
    )
    parser.add_argument(
        "--frames", type=int, default=20,
        help="Number of simulated drone frames (default: 20)",
    )
    parser.add_argument(
        "--full-scales", action="store_true",
        help="Use all 5 REOLA scales (slower but more complete demo)",
    )
    args = parser.parse_args()

    run_demo(
        output_dir=args.output,
        device=args.device,
        n_frames=args.frames,
        use_small_scales=not args.full_scales,
    )
