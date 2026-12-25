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
import os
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
LIVE_FRAME_FILENAME = "latest_frame.jpg"
LIVE_DETECTIONS_FILENAME = "latest_detections.json"
_COUNT_KEYS: Tuple[str, ...] = ("Normal", "Dirty or soiled", "Damaged", "Uncertain")
_CONDITION_PRECEDENCE: Tuple[str, ...] = ("Damaged", "Dirty or soiled", "Normal")


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def _normalize_preview_result(
    result: Mapping[str, Any],
    *,
    vision_mode: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, int], Optional[str], str]:
    raw_dets = list(result.get("detections") or [])
    norm_dets: List[Dict[str, Any]] = []
    computed_counts: Dict[str, int] = {k: 0 for k in _COUNT_KEYS}

    for det in raw_dets:
        if not isinstance(det, Mapping):
            continue
        bbox = det.get("bbox_xyxy") if "bbox_xyxy" in det else det.get("bounding_box")
        bbox_list = [int(round(float(v))) for v in bbox] if isinstance(bbox, (list, tuple)) and len(bbox) == 4 else [0, 0, 0, 0]
        cond = det.get("panel_condition") if "panel_condition" in det else det.get("condition")
        raw_cls = det.get("raw_class") if "raw_class" in det else det.get("condition_detail")
        conf_val = float(det.get("confidence", 0.0))
        cal_conf = float(det.get("calibrated_confidence", conf_val))

        if cond in ("Normal", "Dirty or soiled", "Damaged"):
            computed_counts[str(cond)] += 1
        else:
            computed_counts["Uncertain"] += 1

        entry: Dict[str, Any] = {
            "bbox_xyxy": bbox_list,
            "raw_class": raw_cls,
            "panel_condition": cond,
            "confidence": round(conf_val, 4),
            "calibrated_confidence": round(cal_conf, 4),
        }
        if "panel_id" in det:
            entry["panel_id"] = det["panel_id"]
        if "model1_confidence" in det:
            entry["model1_confidence"] = det["model1_confidence"]
        norm_dets.append(entry)

    raw_counts = result.get("counts")
    if isinstance(raw_counts, Mapping):
        counts = {k: int(raw_counts.get(k, 0)) for k in _COUNT_KEYS}
    else:
        counts = computed_counts

    if "frame_condition" in result:
        frame_cond = result.get("frame_condition")
    else:
        frame_cond = None
        for cand in _CONDITION_PRECEDENCE:
            if counts.get(cand, 0) > 0:
                frame_cond = cand
                break

    eff_mode = str(result.get("vision_mode") or vision_mode)
    return norm_dets, counts, frame_cond, eff_mode


def _annotate_preview_bgr(
    bgr_image: Any,
    result: Mapping[str, Any],
    *,
    mode_badge: Optional[str] = None,
    fps: Optional[float] = None,
    max_width: int = 960,
) -> Any:
    annotate_fn = getattr(mod_a, "annotate_detections_bgr", None)
    if callable(annotate_fn):
        return annotate_fn(
            bgr_image,
            result,
            mode_badge=mode_badge,
            fps=fps,
            max_width=max_width,
        )
    import cv2

    canvas = bgr_image.copy()
    h, w = canvas.shape[:2]
    scale = 1.0
    if max_width > 0 and w > max_width:
        scale = float(max_width) / float(w)
        new_w = int(max_width)
        new_h = max(1, int(round(h * scale)))
        canvas = cv2.resize(canvas, (new_w, new_h), interpolation=cv2.INTER_AREA)

    color_map = {
        "Normal": (246, 130, 59),           # #3B82F6 (BGR)
        "Dirty or soiled": (11, 158, 245),  # #F59E0B (BGR)
        "Damaged": (68, 68, 239),           # #EF4444 (BGR)
        "Uncertain": (247, 85, 168),        # #A855F7 (BGR)
    }
    for det in result.get("detections") or []:
        if not isinstance(det, Mapping):
            continue
        bbox = det.get("bbox_xyxy") if "bbox_xyxy" in det else det.get("bounding_box")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(round(float(v) * scale)) for v in bbox]
        cond = det.get("panel_condition") if "panel_condition" in det else det.get("condition")
        label_cond = cond if cond in color_map else "Uncertain"
        color = color_map[label_cond]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        conf_val = float(det.get("calibrated_confidence", det.get("confidence", 0.0)))
        cv2.putText(
            canvas,
            f"{label_cond} {conf_val:.2f}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    banner_parts = [p for p in (mode_badge, f"{fps:.1f} FPS" if fps is not None else None) if p]
    if banner_parts:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (15, 23, 42), -1)
        cv2.putText(
            canvas,
            " | ".join(banner_parts),
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )
    return canvas


def write_live_preview(
    out_dir: Path,
    bgr_image: Any,
    result: Mapping[str, Any],
    *,
    frame_id: int,
    image_id: str,
    timestamp: float,
    vision_mode: str,
    fps: float,
    source: str,
    max_width: int = 960,
    jpeg_quality: int = 85,
) -> Dict[str, Any]:
    import cv2

    norm_dets, counts, frame_cond, eff_mode = _normalize_preview_result(result, vision_mode=vision_mode)
    badge = "DIRECT STAGE-2" if "direct_stage2" in eff_mode else "CASCADE 2-STAGE"
    annotated = _annotate_preview_bgr(
        bgr_image,
        result,
        mode_badge=badge,
        fps=fps,
        max_width=max(64, int(max_width)),
    )
    ok, enc = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError("Failed to encode annotated preview JPEG")

    payload: Dict[str, Any] = {
        "timestamp": round(float(timestamp), 3),
        "frame_id": int(frame_id),
        "image_id": str(image_id),
        "vision_mode": eff_mode,
        "fps": round(float(fps), 2),
        "counts": counts,
        "frame_condition": frame_cond,
        "detections": norm_dets,
        "source": str(source),
    }
    _atomic_write_bytes(out_dir / LIVE_FRAME_FILENAME, enc.tobytes())
    _atomic_write_bytes(
        out_dir / LIVE_DETECTIONS_FILENAME,
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
    )
    return payload


def _to_packet_result(result: Mapping[str, Any], frame_size: Tuple[int, int]) -> Dict[str, Any]:
    """Adapt direct_stage2 results to the detection keys expected by mod_a.build_packet()."""
    raw_dets = list(result.get("detections") or [])
    if not raw_dets or all(isinstance(d, Mapping) and "bounding_box" in d for d in raw_dets):
        return dict(result)
    adapted: List[Dict[str, Any]] = []
    for i, det in enumerate(raw_dets):
        if not isinstance(det, Mapping):
            continue
        bbox = det.get("bounding_box") if "bounding_box" in det else det.get("bbox_xyxy", [0, 0, 0, 0])
        cond = det.get("condition") if "condition" in det else det.get("panel_condition")
        if cond == "Uncertain":
            cond = None
        cal_conf = float(det.get("calibrated_confidence", det.get("confidence", 0.0)))
        adapted.append({
            "panel_id": det.get("panel_id") or f"P{i + 1:03d}",
            "condition": cond,
            "status": "Classified" if cond is not None else "Uncertain",
            "confidence": round(cal_conf, 4),
            "bounding_box": [int(round(float(v))) for v in bbox],
            "model1_confidence": det.get("model1_confidence"),
            "condition_detail": det.get("condition_detail") or det.get("raw_class"),
        })
    return {
        "image_id": result.get("image_id", "frame"),
        "image_size": list(result.get("image_size") or frame_size),
        "detections": adapted,
        "thresholds": result.get("thresholds"),
    }


def _run_frame_inference(
    eng_a: Any,
    bgr: Any,
    *,
    image_id: str,
    vision_mode: str,
    conf: float,
    condition_conf: float,
) -> Dict[str, Any]:
    if vision_mode == "direct_stage2":
        infer_direct = getattr(eng_a, "infer_direct_stage2", None)
        if not callable(infer_direct):
            raise RuntimeError(
                "ModuleAInference.infer_direct_stage2 is not available; "
                "use --vision-mode cascade or update module_a/module_a_pipeline.py"
            )
        return infer_direct(bgr, image_id=image_id, condition_conf=condition_conf)
    return eng_a.infer(bgr, image_id=image_id, conf=conf, condition_conf=condition_conf)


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


def _open_frame_source(args: argparse.Namespace, capture: Optional[Any] = None):
    img_files: List[Path] = []
    cap = capture
    if cap is not None:
        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise RuntimeError("Could not read initial frame from injected capture")
        frame_size = (int(first_frame.shape[1]), int(first_frame.shape[0]))
        return img_files, cap, first_frame, frame_size

    if args.images_dir:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        img_files = sorted(
            [p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in exts],
            key=lambda p: mod_a._natural_key(p.name),
        )
        if not img_files:
            raise RuntimeError(f"No images found in {args.images_dir}")
        import cv2
        first_frame = cv2.imread(str(img_files[0]))
        if first_frame is None:
            raise RuntimeError(f"Could not read first image: {img_files[0]}")
        frame_size = (int(first_frame.shape[1]), int(first_frame.shape[0]))
        return img_files, None, first_frame, frame_size

    cap = _open_capture(args.camera, args.video)
    ok, first_frame = cap.read()
    if not ok or first_frame is None:
        raise RuntimeError("Could not read initial frame from camera/video")
    frame_size = (int(first_frame.shape[1]), int(first_frame.shape[0]))
    return img_files, cap, first_frame, frame_size


def _register_stop_signals(stop_flag: threading.Event) -> Dict[int, Any]:
    prev: Dict[int, Any] = {}
    if threading.current_thread() is not threading.main_thread():
        return prev

    def _on_signal(signum, _frame):
        print(f"\n[Edge] Received signal {signum}; stopping cleanly...")
        stop_flag.set()

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            prev[int(sig)] = signal.getsignal(sig)
            signal.signal(sig, _on_signal)
    return prev


def _restore_signals(prev: Mapping[int, Any]) -> None:
    if not prev or threading.current_thread() is not threading.main_thread():
        return
    for sig_num, handler in prev.items():
        signal.signal(sig_num, handler)


def run_edge(
    args: argparse.Namespace,
    *,
    engine_a: Optional[Any] = None,
    capture: Optional[Any] = None,
    telemetry_source: Optional[Any] = None,
) -> int:
    panel_w = _resolve_weights(args.panel_weights, mod_a.PANEL_WEIGHTS)
    defect_w = _resolve_weights(args.defect_weights, mod_a.DEFECT_WEIGHTS)
    if args.export_tensorrt:
        export_tensorrt_engines(mod_a.PANEL_WEIGHTS, mod_a.DEFECT_WEIGHTS, half=not args.fp32)
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    vision_mode = str(getattr(args, "vision_mode", "cascade"))
    save_preview = bool(getattr(args, "save_preview", False))
    preview_max_width = int(getattr(args, "preview_max_width", 960))
    indoor_preview = bool(getattr(args, "indoor_preview", False))

    # Load Module A engine (.engine TensorRT or .pt PyTorch; auto CUDA/CPU) unless injected
    if engine_a is not None:
        eng_a = engine_a
    else:
        t_load = time.perf_counter()
        eng_a = mod_a.ModuleAInference(panel_weights=panel_w, defect_weights=defect_w, device=args.device)
        print(f"[Module A] Loaded {panel_w.name} + {defect_w.name} on {eng_a.device} in {time.perf_counter() - t_load:.2f}s")

    # Indoor 0-GPS preview bypass: never touches GPS/mission/Module B or writes GeoJSON
    if indoor_preview:
        img_files, cap, first_frame, frame_size = _open_frame_source(args, capture=capture)
        stop_flag = threading.Event()
        prev_signals = _register_stop_signals(stop_flag)
        min_period = 1.0 / max(args.fps, 0.05)
        frame_id = 0
        dev_name = getattr(eng_a, "device", "unknown")
        source_label = f"jetson_edge_runner (indoor_preview, 0-GPS, {dev_name})"
        print(
            f"[Indoor Preview] 0-GPS bypass active | size={frame_size} | "
            f"vision_mode={vision_mode} | out={out_dir}"
        )
        try:
            while not stop_flag.is_set():
                if args.max_frames and frame_id >= args.max_frames:
                    break
                t_loop = time.perf_counter()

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

                res = _run_frame_inference(
                    eng_a,
                    bgr,
                    image_id=name,
                    vision_mode=vision_mode,
                    conf=args.conf,
                    condition_conf=args.condition_conf,
                )
                elapsed_s = max(1e-4, time.perf_counter() - t_loop)
                fps_est = 1.0 / elapsed_s

                if save_preview or indoor_preview:
                    preview_payload = write_live_preview(
                        out_dir,
                        bgr,
                        res,
                        frame_id=frame_id,
                        image_id=name,
                        timestamp=time.time(),
                        vision_mode=vision_mode,
                        fps=fps_est,
                        source=source_label,
                        max_width=preview_max_width,
                    )
                    print(
                        f"  [indoor {frame_id:>4}] {name:<18} mode={preview_payload['vision_mode']} "
                        f"dets={len(preview_payload['detections']):>2} cond={preview_payload['frame_condition']} "
                        f"[{elapsed_s * 1000.0:.1f} ms]"
                    )

                frame_id += 1
                sleep_s = min_period - (time.perf_counter() - t_loop)
                if sleep_s > 0 and not img_files:
                    time.sleep(sleep_s)
        finally:
            _restore_signals(prev_signals)
            if cap is not None:
                cap.release()
            if telemetry_source is not None and hasattr(telemetry_source, "close"):
                telemetry_source.close()
        print(f"[Indoor Preview] Finished {frame_id} frame(s) -> {out_dir} (preview-only; zero Module B writes)")
        return 0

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

    # Telemetry source: injected, live MAVLink, HTTP/JSON companion, or recorded CSV
    mav_src: Optional[Any] = telemetry_source
    csv_tel: List[Dict[str, float]] = []
    if mav_src is not None:
        pass
    elif args.mavlink:
        print(f"[Telemetry] Connecting MAVLink: {args.mavlink} (baud={args.baud})")
        mav_src = MavlinkTelemetrySource(args.mavlink, baud=args.baud)
    elif args.http_telemetry:
        print(f"[Telemetry] Polling HTTP/JSON companion bridge: {args.http_telemetry}")
        mav_src = dhal.HttpTelemetryTransport(args.http_telemetry)
    else:
        csv_tel = mod_a.load_telemetry(Path(args.telemetry))
        print(f"[Telemetry] Loaded {len(csv_tel)} recorded rows from {args.telemetry}")

    # Prepare frame source (folder of images OR OpenCV camera/video)
    img_files, cap, first_frame, frame_size = _open_frame_source(args, capture=capture)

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
    prev_signals = _register_stop_signals(stop_flag)

    packets: List[Dict[str, Any]] = []
    poses_used: List[Dict[str, float]] = []
    ingest_results: List[Dict[str, Any]] = []
    min_period = 1.0 / max(args.fps, 0.05)
    frame_id = 0
    last_ts = 0.0
    dev_name = getattr(eng_a, "device", "unknown")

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
            res: Optional[Dict[str, Any]] = None
            if args.pre_gate and not eng_b.should_capture_or_detect(pose):
                pk = mod_a.build_unprocessed_packet(
                    frame_id=frame_id, timestamp=last_ts, pose=pose, image_size=frame_size,
                    mission_id=eng_b.mission["mission_id"], image_id=name,
                    source="pre-gated by ModuleBEdge.should_capture_or_detect",
                )
            else:
                res = _run_frame_inference(
                    eng_a,
                    bgr,
                    image_id=name,
                    vision_mode=vision_mode,
                    conf=args.conf,
                    condition_conf=args.condition_conf,
                )
                pkt_res = _to_packet_result(res, frame_size)
                pk = mod_a.build_packet(
                    pkt_res, frame_id=frame_id, timestamp=last_ts, pose=pose, image_size=tuple(pkt_res.get("image_size", frame_size)),
                    mission_id=eng_b.mission["mission_id"], source=f"jetson edge ({dev_name})",
                    fallback_floor=args.conf,
                )

            if save_preview and res is not None:
                elapsed_s = max(1e-4, time.perf_counter() - t_loop)
                write_live_preview(
                    out_dir,
                    bgr,
                    res,
                    frame_id=frame_id,
                    image_id=name,
                    timestamp=last_ts,
                    vision_mode=vision_mode,
                    fps=1.0 / elapsed_s,
                    source=f"jetson_edge_runner (flight, {dev_name})",
                    max_width=preview_max_width,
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
        _restore_signals(prev_signals)
        if cap is not None:
            cap.release()
        if mav_src is not None and hasattr(mav_src, "close"):
            mav_src.close()

    eng_b.finalize_inventory()
    notes = {
        "module_a_source": f"jetson_edge_runner ({dev_name}, {panel_w.name} -> {defect_w.name})",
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
    ap.add_argument("--save-preview", action="store_true", help="Write atomic latest_frame.jpg and latest_detections.json to --out")
    ap.add_argument("--preview-max-width", type=int, default=960, help="Max width in pixels for latest_frame.jpg preview (default: 960)")
    ap.add_argument("--vision-mode", choices=("cascade", "direct_stage2"), default="cascade", help="Inference mode: 2-stage cascade or direct Stage-2 close-up (default: cascade)")
    ap.add_argument("--indoor-preview", action="store_true", help="0-GPS indoor exhibition preview mode: writes ONLY latest_frame.jpg + latest_detections.json, never Module B GeoJSON")
    return ap


if __name__ == "__main__":
    sys.exit(run_edge(build_parser().parse_args()))
