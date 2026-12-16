#!/usr/bin/env python3
"""
jetson_edge_runner.py - Headless Onboard Edge Runner for NVIDIA Jetson (Module A -> module_b)
=============================================================================================
Runs onboard a drone companion computer (Jetson Orin Nano / Jetson Nano) without Streamlit UI overhead:

    [Camera (CSI / USB / RTSP / Video / Folder)]
        + [Telemetry (Live MAVLink UART/UDP OR Recorded CSV for bench tests)]
        -> ModuleBEdge.should_capture_or_detect(pose)   (optional pre-inference AOI/gimbal gate)
        -> ModuleAInference (YOLO26n .engine TensorRT FP16 or .pt)
        -> schema "1.0" packet -> ModuleBEdge.ingest_packet()
        -> periodic atomic GeoJSON / geo_state / checkpoint writes -> outputs/

Examples
    # 1. Export both .pt weights to TensorRT FP16 .engine (run once on the Jetson)
    python pipeline/jetson_edge_runner.py --export-tensorrt

    # 2. Live onboard flight (Pixhawk UART + Jetson CSI camera + TensorRT + pre-gating)
    python pipeline/jetson_edge_runner.py \\
        --mission outputs/mission.json \\
        --mavlink /dev/ttyTHS1 --baud 57600 \\
        --camera "nvarguscamerasrc ! video/x-raw(memory:NVMM),width=1280,height=720,framerate=10/1 ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=1" \\
        --fps 2.0 --pre-gate --gimbal-yaw-abs --out outputs

    # 3. Bench test on PC / Jetson (recorded telemetry CSV + image folder or video)
    python pipeline/jetson_edge_runner.py --mission outputs/mission.json \\
        --telemetry module_c/data/2_drone_telemetry_per_frame.csv --video test_flight.mp4 --max-frames 30
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "pipeline", ROOT / "module_a", ROOT / "module_b", ROOT / "module_c"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import drone_hal as dhal                   # noqa: E402
import module_a_pipeline as mod_a          # noqa: E402
import module_b_edge as mod_b              # noqa: E402
import run_current_pipeline as rcp         # noqa: E402


# --------------------------------------------------------------------------- #
# Live MAVLink Telemetry Listener (delegates to module_c/drone_hal.py)
# --------------------------------------------------------------------------- #
class MavlinkTelemetrySource(dhal.MavlinkTransport):
    """Backward-compatible MAVLink listener backed by `drone_hal.MavlinkTransport`
    (supports ArduPilot, PX4, Parrot, and SIYI Gimbal v2 quaternion attitude)."""

    def __init__(self, endpoint: str, baud: int = 57600) -> None:
        super().__init__(endpoint, baud=baud, live_commands_armed=False, auto_start=True)


# --------------------------------------------------------------------------- #
# TensorRT FP16 Export Helper (run once on Jetson)
# --------------------------------------------------------------------------- #
def export_tensorrt_engines(panel_weights: Path, defect_weights: Path, *, half: bool = True, imgsz: int = 640) -> None:
    from ultralytics import YOLO
    for src in (panel_weights, defect_weights):
        if not src.is_file():
            raise FileNotFoundError(f"Weights not found: {src}")
        print(f"[TensorRT] Exporting {src.name} -> FP16={half}, imgsz={imgsz} ...")
        out = YOLO(str(src)).export(format="engine", half=half, imgsz=imgsz)
        print(f"[TensorRT] Exported: {out}")


def _resolve_weights(explicit: Optional[str], default_pt: Path) -> Path:
    if explicit:
        return Path(explicit)
    engine_candidate = default_pt.with_suffix(".engine")
    return engine_candidate if engine_candidate.is_file() else default_pt


# --------------------------------------------------------------------------- #
# Main Headless Loop
# --------------------------------------------------------------------------- #
def _open_capture(camera_arg: Optional[str], video_arg: Optional[str]):
    import cv2
    if video_arg:
        cap = cv2.VideoCapture(str(video_arg))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_arg}")
        return cap
    src: Any = int(camera_arg) if (camera_arg is not None and camera_arg.isdigit()) else camera_arg
    if isinstance(src, str) and "!" in src:
        cap = cv2.VideoCapture(src, cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera source: {camera_arg}")
    return cap


def run_edge(args: argparse.Namespace) -> int:
    panel_w = _resolve_weights(args.panel_weights, mod_a.PANEL_WEIGHTS)
    defect_w = _resolve_weights(args.defect_weights, mod_a.DEFECT_WEIGHTS)
    if args.export_tensorrt:
        export_tensorrt_engines(mod_a.PANEL_WEIGHTS, mod_a.DEFECT_WEIGHTS, half=not args.fp32)
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    mission_raw = json.loads(Path(args.mission).read_text(encoding="utf-8"))

    # Optional hardware profile override (--profile HOLYBRO_X500_SIYI_A8, DJI_M3E, etc.)
    gimbal_yaw_abs = bool(args.gimbal_yaw_abs)
    if args.profile:
        prof = dhal.get_default_profile(args.profile)
        if prof is None:
            raise ValueError(
                f"Unknown drone profile '{args.profile}'. Available: {[p.drone_id for p in dhal.DEFAULT_DRONE_PROFILES]}"
            )
        cam_block = dict(mission_raw.get("camera") or {})
        cam_block["focal_length_mm"] = prof.focal_length_mm
        cam_block["sensor_width_mm"] = prof.sensor_width_mm
        cam_block["sensor_height_mm"] = prof.sensor_height_mm
        mission_raw["camera"] = cam_block
        gimbal_yaw_abs = gimbal_yaw_abs or bool(prof.gimbal_yaw_is_absolute)
        print(
            f"[HAL] Applied drone profile {prof.drone_id} ({prof.name}): "
            f"f={prof.focal_length_mm}mm sensor={prof.sensor_width_mm}x{prof.sensor_height_mm}mm "
            f"gimbal_yaw_abs={gimbal_yaw_abs}"
        )

    # Telemetry source: live MAVLink, HTTP/JSON companion, or recorded CSV
    mav_src: Optional[dhal.DroneTransport] = None
    csv_tel: List[Dict[str, float]] = []
    if args.mavlink:
        print(f"[Telemetry] Connecting MAVLink: {args.mavlink} (baud={args.baud})")
        mav_src = MavlinkTelemetrySource(args.mavlink, baud=args.baud)
    elif args.http_telemetry:
        print(f"[Telemetry] Polling HTTP/JSON companion bridge: {args.http_telemetry}")
        mav_src = dhal.HttpTelemetryTransport(args.http_telemetry)
    else:
        csv_tel = mod_a.load_telemetry(Path(args.telemetry))
        print(f"[Telemetry] Loaded {len(csv_tel)} recorded rows from {args.telemetry}")

    # Load Module A engine (.engine TensorRT or .pt PyTorch; auto CUDA/CPU)
    t_load = time.perf_counter()
    eng_a = mod_a.ModuleAInference(panel_weights=panel_w, defect_weights=defect_w, device=args.device)
    print(f"[Module A] Loaded {panel_w.name} + {defect_w.name} on {eng_a.device} in {time.perf_counter() - t_load:.2f}s")

    # Prepare frame source (folder of images OR OpenCV camera/video)
    img_files: List[Path] = []
    cap = None
    if args.images_dir:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        img_files = sorted([p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in exts],
                           key=lambda p: mod_a._natural_key(p.name))
        if not img_files:
            raise RuntimeError(f"No images found in {args.images_dir}")
        import cv2
        first_frame = cv2.imread(str(img_files[0]))
        if first_frame is None:
            raise RuntimeError(f"Could not read first image: {img_files[0]}")
        frame_size = (int(first_frame.shape[1]), int(first_frame.shape[0]))
    else:
        cap = _open_capture(args.camera, args.video)
        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise RuntimeError("Could not read initial frame from camera/video")
        frame_size = (int(first_frame.shape[1]), int(first_frame.shape[0]))

    # Align mission camera dimensions to actual sensor stream resolution
    mission = rcp.merge_mission(mission_raw, mission_raw, image_size=frame_size, lock_square_pixels=True)
    cfg, tracker_note = rcp.tracker_for(args.mode, mission, min_hits_override=args.min_hits)
    eng_b = mod_b.ModuleBEdge(
        mission,
        tracker_config=cfg,
        gimbal_yaw_is_absolute=gimbal_yaw_abs,
        event_log_path=out_dir / "module_b_events.jsonl",
        checkpoint_path=(out_dir / "checkpoint.json") if args.checkpoint_every > 0 else None,
        checkpoint_every_frames=args.checkpoint_every,
    )
    eng_b.export_mission_constraints(out_dir / "module_b_mission_constraints.json")
    print(f"[Module B] Initialized mission={eng_b.mission['mission_id']} size={frame_size} tracker={tracker_note['mode']} (min_hits={cfg.min_hits})")

    stop_flag = threading.Event()

    def _on_signal(signum, _frame):
        print(f"\n[Edge] Received signal {signum}; finalizing inventory and exporting outputs...")
        stop_flag.set()

    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)

    packets: List[Dict[str, Any]] = []
    poses_used: List[Dict[str, float]] = []
    ingest_results: List[Dict[str, Any]] = []
    min_period = 1.0 / max(args.fps, 0.05)
    frame_id = 0
    last_ts = 0.0

    try:
        while not stop_flag.is_set():
            if args.max_frames and frame_id >= args.max_frames:
                break
            t_loop = time.perf_counter()

            # Read next BGR frame
            if img_files:
                if frame_id >= len(img_files):
                    break
                import cv2
                name = img_files[frame_id].name
                bgr = first_frame if frame_id == 0 else cv2.imread(str(img_files[frame_id]))
                if bgr is None:
                    frame_id += 1
                    continue
            else:
                name = f"frame_{frame_id:06d}"
                if frame_id == 0:
                    bgr = first_frame
                else:
                    assert cap is not None
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break

            # Read synchronized DronePose
            if mav_src is not None:
                pose = mav_src.latest_pose()
                if pose is None:
                    time.sleep(0.1)
                    continue
            else:
                row = csv_tel[min(frame_id, len(csv_tel) - 1)]
                pose = mod_a.pose_from_row(row)
                if pose["timestamp"] <= last_ts:
                    pose["timestamp"] = last_ts + min_period
            last_ts = float(pose["timestamp"])

            # Closed-loop Module B pre-capture gate -> Module A cascade -> Module B ingest
            if args.pre_gate and not eng_b.should_capture_or_detect(pose):
                pk = mod_a.build_unprocessed_packet(
                    frame_id=frame_id, timestamp=last_ts, pose=pose, image_size=frame_size,
                    mission_id=eng_b.mission["mission_id"], image_id=name,
                    source="pre-gated by ModuleBEdge.should_capture_or_detect",
                )
            else:
                res = eng_a.infer(bgr, image_id=name, conf=args.conf, condition_conf=args.condition_conf)
                pk = mod_a.build_packet(
                    res, frame_id=frame_id, timestamp=last_ts, pose=pose, image_size=tuple(res["image_size"]),
                    mission_id=eng_b.mission["mission_id"], source=f"jetson edge ({eng_a.device})",
                    fallback_floor=args.conf,
                )

            ing = eng_b.ingest_packet(pk)
            packets.append(pk)
            poses_used.append(pose)
            ingest_results.append(ing)
            frame_id += 1

            dt_ms = (time.perf_counter() - t_loop) * 1000.0
            print(f"  [frame {frame_id - 1:>4}] {name:<24} dets={len(pk['detections']):>2} -> "
                  f"{ing['status']} ({ing.get('reason') or 'ok'}) [{dt_ms:.1f} ms]")

            if args.export_every > 0 and (frame_id % args.export_every == 0):
                eng_b.finalize_inventory()
                eng_b.export_geojson(out_dir / "module_b_inventory.geojson")
                eng_b.export_geo_state(out_dir / "module_b_geo_state.json")

            sleep_s = min_period - (time.perf_counter() - t_loop)
            if sleep_s > 0 and not img_files:
                time.sleep(sleep_s)
    finally:
        if cap is not None:
            cap.release()
        if mav_src is not None:
            mav_src.close()

    eng_b.finalize_inventory()
    notes = {
        "module_a_source": f"jetson_edge_runner ({eng_a.device}, {panel_w.name} -> {defect_w.name})",
        "image_size": list(frame_size),
        "image_size_source": "read from onboard camera/stream",
        "telemetry_source": args.mavlink or str(args.telemetry),
        "pre_gate_should_capture_or_detect": bool(args.pre_gate),
    }
    summary = rcp._summarize_engine(eng_b, packets, ingest_results, tracker_note, notes=notes)
    rcp._export_outputs(eng_b, packets, summary, out_dir, telemetry_rows=rcp.poses_to_telemetry_rows(poses_used))
    print(f"[Done] Processed {len(packets)} frame(s) -> {out_dir} "
          f"(features={summary['geojson_features']}, rejected={summary['rejected_invalid_packet']}, "
          f"geojson_problems={len(summary['geojson_problems'])})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Headless NVIDIA Jetson onboard runner for Module A -> module_b")
    ap.add_argument("--export-tensorrt", action="store_true", help="Export both YOLO26n .pt weights to TensorRT FP16 .engine")
    ap.add_argument("--fp32", action="store_true", help="Use FP32 instead of FP16 when exporting TensorRT engines")
    ap.add_argument("--mission", default=str(ROOT / "outputs" / "mission.json"), help="Path to mission_target.json")
    ap.add_argument("--out", default=str(ROOT / "outputs"), help="Output directory for GeoJSON/geo_state/packets")
    ap.add_argument("--panel-weights", default=None, help="Path to Model 1 (.engine or .pt); auto-prefers .engine if present")
    ap.add_argument("--defect-weights", default=None, help="Path to Model 2 (.engine or .pt); auto-prefers .engine if present")
    ap.add_argument("--device", default=None, help="Inference device override (e.g. cuda:0 or cpu)")
    ap.add_argument("--camera", default="0", help="Camera index, RTSP URL, or Jetson GStreamer pipeline string")
    ap.add_argument("--video", default=None, help="Optional video file instead of live camera")
    ap.add_argument("--images-dir", default=None, help="Optional folder of images instead of live camera (bench test)")
    ap.add_argument("--profile", default=None, help="Apply verified drone camera/gimbal profile from module_c/drone_hal.py (e.g. HOLYBRO_X500_SIYI_A8)")
    ap.add_argument("--mavlink", default=None, help="Live MAVLink endpoint (e.g. /dev/ttyTHS1, /dev/ttyACM0, or udp:0.0.0.0:14550)")
    ap.add_argument("--http-telemetry", default=None, help="Optional HTTP/JSON companion telemetry URL (ROS 2 / DJI Cloud bridge)")
    ap.add_argument("--baud", type=int, default=57600, help="MAVLink serial baud rate")
    ap.add_argument("--telemetry", default=str(rcp.DEFAULT_TELEMETRY), help="Fallback CSV telemetry for bench testing")
    ap.add_argument("--fps", type=float, default=2.0, help="Target processing rate (frames per second)")
    ap.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = run until stream ends / Ctrl+C)")
    ap.add_argument("--conf", type=float, default=mod_a.MODEL1_CONF, help="Model 1 panel confidence threshold")
    ap.add_argument("--condition-conf", type=float, default=mod_a.CONDITION_CONF, help="Model 2 condition confidence threshold")
    ap.add_argument("--mode", choices=("auto", "batch", "flight"), default="flight", help="Module B tracker mode")
    ap.add_argument("--min-hits", type=int, default=None, help="Override Module B TrackerConfig.min_hits")
    ap.add_argument("--pre-gate", action="store_true", help="Skip YOLO when ModuleBEdge.should_capture_or_detect(pose) is False")
    ap.add_argument("--gimbal-yaw-abs", action="store_true", help="Treat gimbal yaw as world-frame compass bearing")
    ap.add_argument("--checkpoint-every", type=int, default=100, help="Write atomic Module B checkpoint every N frames (0=off)")
    ap.add_argument("--export-every", type=int, default=25, help="Export GeoJSON/geo_state snapshot every N frames (0=end only)")
    return ap


if __name__ == "__main__":
    sys.exit(run_edge(build_parser().parse_args()))
