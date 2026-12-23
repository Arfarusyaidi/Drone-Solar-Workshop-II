#!/usr/bin/env python3
"""
stop_and_scan_controller.py - Dual-Mode Cluster Stop-and-Scan Edge Controller
=============================================================================
Coordinates dual-mode camera operation (FRONT transit / NADIR -90° settled scan)
with MAVLink 2.0 sensor-fused telemetry (GPS M10 + downward DISTANCE_SENSOR AGL +
OPTICAL_FLOW_RAD) and pluggable AI inference backends:

  - Phase A (`--backend ultralytics`): Offboard NVIDIA Jetson Orin Nano / Laptop GCS
    ingesting Hardware VTX video + mLRS / Tailscale MAVLink 2.0, running existing
    TensorRT `.engine` or PyTorch `.pt` YOLO26n cascade (`ModuleAInference`).
  - Phase B (`--backend rdk_x5_bpu`): Onboard D-Robotics RDK X5 Bayes-E BPU (10 TOPS)
    running quantized NV12 `.bin` weights via lazy `hbm_runtime` import.

State Machine
  IDLE -> TRANSIT (camera=FRONT, zero AI ingestion)
       -> SETTLING (dist <= accept_radius_m in Module B LocalFrame; await speed <= 0.15 m/s & stable AGL)
       -> SCANNING (camera=NADIR -90°, capture K=3..5 sharp frames -> YOLO -> ModuleBEdge)
       -> NEXT_STATION -> TRANSIT ... -> RTL -> COMPLETED
"""

from __future__ import annotations

import argparse
import enum
import json
import math
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "pipeline", ROOT / "module_a", ROOT / "module_b", ROOT / "module_c"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import drone_hal as dhal                   # noqa: E402
import module_a_pipeline as mod_a          # noqa: E402
import module_b_edge as mod_b              # noqa: E402
import run_current_pipeline as rcp         # noqa: E402


class StopScanState(str, enum.Enum):
    IDLE = "IDLE"
    TRANSIT = "TRANSIT"
    SETTLING = "SETTLING"
    SCANNING = "SCANNING"
    NEXT_STATION = "NEXT_STATION"
    RTL = "RTL"
    COMPLETED = "COMPLETED"


# --------------------------------------------------------------------------- #
# Pluggable Inference Backends (Phase A Ultralytics / Phase B RDK X5 BPU)
# --------------------------------------------------------------------------- #
class InferenceBackend:
    """Common interface producing `ModuleAInference.infer()`-compatible dicts."""

    name: str = "abstract"

    def infer(
        self,
        bgr_frame: Any,
        *,
        image_id: str,
        conf: float = mod_a.MODEL1_CONF,
        condition_conf: float = mod_a.CONDITION_CONF,
    ) -> Dict[str, Any]:
        raise NotImplementedError


class UltralyticsBackend(InferenceBackend):
    """Phase A backend: TensorRT `.engine` or PyTorch `.pt` two-stage YOLO26n cascade."""

    def __init__(
        self,
        panel_weights: Optional[Path] = None,
        defect_weights: Optional[Path] = None,
        device: Optional[str] = None,
    ) -> None:
        pw = self._resolve(panel_weights, mod_a.PANEL_WEIGHTS)
        dw = self._resolve(defect_weights, mod_a.DEFECT_WEIGHTS)
        self._engine = mod_a.ModuleAInference(panel_weights=pw, defect_weights=dw, device=device)
        self.name = f"ultralytics ({self._engine.device}, {pw.name} -> {dw.name})"

    @staticmethod
    def _resolve(explicit: Optional[Path], default_pt: Path) -> Path:
        if explicit is not None:
            return Path(explicit)
        eng = default_pt.with_suffix(".engine")
        return eng if eng.is_file() else default_pt

    def infer(
        self,
        bgr_frame: Any,
        *,
        image_id: str,
        conf: float = mod_a.MODEL1_CONF,
        condition_conf: float = mod_a.CONDITION_CONF,
    ) -> Dict[str, Any]:
        return self._engine.infer(bgr_frame, image_id=image_id, conf=conf, condition_conf=condition_conf)


class RdkX5BpuBackend(InferenceBackend):
    """Phase B backend: Onboard D-Robotics RDK X5 Bayes-E BPU via lazy `hbm_runtime` NV12 execution."""

    def __init__(
        self,
        panel_bin: Path,
        defect_bin: Optional[Path] = None,
        *,
        input_size: int = 640,
    ) -> None:
        try:
            import hbm_runtime  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "RDK X5 BPU mode requires D-Robotics `hbm_runtime` on Ubuntu 22.04 RDK OS "
                "(use `--backend ultralytics` for Phase A Jetson Orin Nano / Laptop execution)."
            ) from exc
        if not Path(panel_bin).is_file():
            raise FileNotFoundError(f"RDK X5 BPU quantized model not found: {panel_bin}")
        self._rt_mod = hbm_runtime
        self._panel_rt = hbm_runtime.HB_HBMRuntime(str(panel_bin))
        self._defect_rt = (
            hbm_runtime.HB_HBMRuntime(str(defect_bin))
            if (defect_bin is not None and Path(defect_bin).is_file())
            else None
        )
        self._input_size = int(input_size)
        self.name = f"rdk_x5_bpu ({Path(panel_bin).name})"

    @staticmethod
    def bgr_to_nv12(bgr: Any, target_w: int, target_h: int) -> Any:
        """Convert BGR frame to NV12 planar buffer expected by RDK X5 Bayes-E BPU `.bin` models."""
        import cv2
        import numpy as np

        resized = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        yuv_i420 = cv2.cvtColor(resized, cv2.COLOR_BGR2YUV_I420)
        area = target_w * target_h
        y_plane = yuv_i420[: target_h, :]
        u_plane = yuv_i420[target_h : target_h + target_h // 4, :].reshape(-1)
        v_plane = yuv_i420[target_h + target_h // 4 :, :].reshape(-1)
        uv_interleaved = np.empty((area // 2,), dtype=np.uint8)
        uv_interleaved[0::2] = u_plane
        uv_interleaved[1::2] = v_plane
        return y_plane.reshape(1, target_h, target_w, 1), uv_interleaved.reshape(1, target_h // 2, target_w // 2, 2)

    def infer(
        self,
        bgr_frame: Any,
        *,
        image_id: str,
        conf: float = mod_a.MODEL1_CONF,
        condition_conf: float = mod_a.CONDITION_CONF,
    ) -> Dict[str, Any]:
        h, w = int(bgr_frame.shape[0]), int(bgr_frame.shape[1])
        y_plane, uv_plane = self.bgr_to_nv12(bgr_frame, self._input_size, self._input_size)
        names = getattr(self._panel_rt, "input_names", None) or []
        if len(names) >= 2:
            raw_out = self._panel_rt.run({names[0]: y_plane, names[1]: uv_plane})
        elif len(names) == 1:
            import numpy as np

            nv12_flat = np.concatenate([y_plane.reshape(-1), uv_plane.reshape(-1)]).reshape(
                1, self._input_size * 3 // 2, self._input_size, 1
            )
            raw_out = self._panel_rt.run({names[0]: nv12_flat})
        else:
            raw_out = {}

        # Decode standard YOLOv8/v11/v26 BPU output tensors instead of returning an empty stub
        detections = self.decode_yolo_bpu_output(
            raw_out,
            orig_w=w,
            orig_h=h,
            input_size=self._input_size,
            conf_thr=conf,
        )
        return {
            "image_id": str(image_id),
            "image_size": [w, h],
            "detections": detections,
            "thresholds": {"model1_conf": conf, "condition_conf": condition_conf},
        }

    @staticmethod
    def decode_yolo_bpu_output(
        raw_out: Any,
        *,
        orig_w: int,
        orig_h: int,
        input_size: int = 640,
        conf_thr: float = mod_a.MODEL1_CONF,
        iou_thr: float = 0.45,
        class_names: Optional[Mapping[int, str]] = None,
    ) -> List[Dict[str, Any]]:
        """Decode standard YOLOv8/v11/v26 anchor-free head outputs `(1, 4+C, N)` or `(1, N, 4+C)`
        into Module A detection dictionaries with greedy NMS. Raises ValueError on invalid shapes."""
        import numpy as np

        if raw_out is None:
            return []
        if isinstance(raw_out, Mapping):
            if not raw_out:
                return []
            tensor = next(iter(raw_out.values()))
        elif isinstance(raw_out, (list, tuple)):
            if not raw_out:
                return []
            tensor = raw_out[0]
        else:
            tensor = raw_out

        arr = np.asarray(tensor, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"Unsupported RDK X5 BPU YOLO output tensor shape: {arr.shape}")

        # Normalize to (N, 4+C) where rows are candidate boxes [cx, cy, w, h, cls0, ...]
        if (arr.shape[0] <= 85 and arr.shape[1] > arr.shape[0]) or (arr.shape[1] < 5 and arr.shape[0] >= 5):
            arr = arr.T
        if arr.shape[1] < 5:
            raise ValueError(f"YOLO BPU head requires >=5 channels (xywh + >=1 class), got shape {arr.shape}")

        cx, cy, bw, bh = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        cls_scores = arr[:, 4:]
        if cls_scores.shape[1] == 1:
            best_conf = cls_scores[:, 0]
            best_cls = np.zeros(arr.shape[0], dtype=np.int32)
        else:
            best_cls = np.argmax(cls_scores, axis=1)
            best_conf = cls_scores[np.arange(arr.shape[0]), best_cls]

        # Handle raw logits gracefully if outputs exceed [0, 1]
        if best_conf.size > 0 and (float(np.max(best_conf)) > 1.0 or float(np.min(best_conf)) < 0.0):
            best_conf = 1.0 / (1.0 + np.exp(-np.clip(best_conf, -30.0, 30.0)))

        keep_mask = best_conf >= float(conf_thr)
        if not np.any(keep_mask):
            return []

        sx = float(orig_w) / max(1.0, float(input_size))
        sy = float(orig_h) / max(1.0, float(input_size))
        # Detect normalized [0..1] vs pixel [0..input_size] box coordinates
        max_coord = float(np.max(np.abs(arr[keep_mask, :4])))
        if max_coord <= 1.5:
            sx, sy = float(orig_w), float(orig_h)

        cand_boxes: List[Tuple[float, float, float, float, float]] = []
        cand_meta: List[Tuple[int, float]] = []
        for idx in np.nonzero(keep_mask)[0]:
            x1 = max(0.0, min((float(cx[idx]) - 0.5 * float(bw[idx])) * sx, float(orig_w - 1)))
            y1 = max(0.0, min((float(cy[idx]) - 0.5 * float(bh[idx])) * sy, float(orig_h - 1)))
            x2 = max(x1 + 1.0, min((float(cx[idx]) + 0.5 * float(bw[idx])) * sx, float(orig_w)))
            y2 = max(y1 + 1.0, min((float(cy[idx]) + 0.5 * float(bh[idx])) * sy, float(orig_h)))
            cand_boxes.append((x1, y1, x2, y2, float(best_conf[idx])))
            cand_meta.append((int(best_cls[idx]), float(best_conf[idx])))

        merged = mod_a.merge_tiled_boxes(cand_boxes, iou_thr=iou_thr)
        detections: List[Dict[str, Any]] = []
        for i, (x1, y1, x2, y2, score) in enumerate(merged):
            detections.append(
                {
                    "panel_id": f"P{i + 1:03d}",
                    "condition": None,
                    "status": "Uncertain",
                    "confidence": 0.0,
                    "bounding_box": [int(x1), int(y1), int(x2), int(y2)],
                    "model1_confidence": round(float(score), 4),
                    "condition_detail": class_names.get(0) if class_names else None,
                }
            )
        return detections


class CallableBackend(InferenceBackend):
    """Lightweight adapter wrapping a Python callable `(frame, image_id, conf, condition_conf) -> dict`."""

    def __init__(self, fn: Callable[..., Dict[str, Any]], *, name: str = "callable_backend") -> None:
        self._fn = fn
        self.name = name

    def infer(
        self,
        bgr_frame: Any,
        *,
        image_id: str,
        conf: float = mod_a.MODEL1_CONF,
        condition_conf: float = mod_a.CONDITION_CONF,
    ) -> Dict[str, Any]:
        return self._fn(bgr_frame, image_id=image_id, conf=conf, condition_conf=condition_conf)


# --------------------------------------------------------------------------- #
# Dual-Mode Stop-and-Scan State Machine Controller
# --------------------------------------------------------------------------- #
def extract_hover_stations(waypoints: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Extract ordered hover inspection stations from a planned waypoint list."""
    explicit = [
        dict(w)
        for w in waypoints
        if str(w.get("action", "")).upper() == "HOVER_SCAN"
        or (
            str(w.get("action", "")).upper() not in ("TAKEOFF", "RTH_LAND", "ROI_LOCATION", "ROI_NONE")
            and float(w.get("hold_time_s", 0.0) or 0.0) > 0.0
        )
    ]
    if explicit:
        return explicit
    # Fallback: treat intermediate WAYPOINT items as scan stops if a generic mission was loaded
    mid = [
        dict(w)
        for w in waypoints
        if str(w.get("action", "WAYPOINT")).upper() not in ("TAKEOFF", "RTH_LAND", "ROI_LOCATION", "ROI_NONE")
    ]
    return mid if mid else [dict(w) for w in waypoints if "lat" in w and "lon" in w]


class StopAndScanController:
    """Executes the Dual-Mode Stop-and-Scan state machine with strict zero-transit-ingestion gating."""

    def __init__(
        self,
        mission: Mapping[str, Any],
        waypoints: Sequence[Mapping[str, Any]],
        *,
        transport: dhal.DroneTransport,
        frame_provider: Callable[[], Optional[Tuple[str, Any]]],
        backend: InferenceBackend,
        frame_size: Tuple[int, int],
        out_dir: Optional[Path] = None,
        frames_per_stop: int = 3,
        max_hover_speed_mps: float = 0.15,
        settle_samples: int = 2,
        max_agl_spread_m: float = 0.15,
        default_accept_radius_m: float = 0.5,
        gimbal_yaw_is_absolute: bool = False,
        conf: float = mod_a.MODEL1_CONF,
        condition_conf: float = mod_a.CONDITION_CONF,
        min_hits: Optional[int] = None,
    ) -> None:
        self.stations: List[Dict[str, Any]] = extract_hover_stations(waypoints)
        if not self.stations:
            raise ValueError("StopAndScanController requires at least one hover station waypoint.")

        self.transport = transport
        self.frame_provider = frame_provider
        self.backend = backend
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.frames_per_stop = max(1, int(frames_per_stop))
        self.max_hover_speed_mps = max(0.02, float(max_hover_speed_mps))
        self.settle_samples = max(1, int(settle_samples))
        self.max_agl_spread_m = max(0.02, float(max_agl_spread_m))
        self.default_accept_radius_m = max(0.1, float(default_accept_radius_m))
        self.conf = float(conf)
        self.condition_conf = float(condition_conf)

        # Anchor local metric frame strictly via Module B LocalFrame
        ref_lat = float(self.stations[0]["lat"])
        ref_lon = float(self.stations[0]["lon"])
        self.local_frame = mod_b.LocalFrame(ref_lat, ref_lon)
        self._stations_ne: List[Tuple[float, float]] = [
            self.local_frame.to_ne(float(s["lat"]), float(s["lon"])) for s in self.stations
        ]

        # Align mission camera dimensions and initialize ModuleBEdge
        self.mission = rcp.merge_mission(mission, mission, image_size=self.frame_size, lock_square_pixels=True)
        resolved_min_hits = min_hits if min_hits is not None else min(2, self.frames_per_stop)
        cfg, self.tracker_note = rcp.tracker_for("flight", self.mission, min_hits_override=resolved_min_hits)
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        self.engine_b = mod_b.ModuleBEdge(
            self.mission,
            tracker_config=cfg,
            gimbal_yaw_is_absolute=gimbal_yaw_is_absolute,
            event_log_path=(self.out_dir / "module_b_events.jsonl") if self.out_dir is not None else None,
        )
        if self.out_dir is not None:
            self.engine_b.export_mission_constraints(self.out_dir / "module_b_mission_constraints.json")

        # Runtime state & telemetry/audit counters
        self.state: StopScanState = StopScanState.IDLE
        self.camera_mode: str = "FRONT"
        self.station_index: int = 0
        self._settle_agl_window: List[float] = []
        self._roi_engaged: bool = False
        self._frame_id: int = 0
        self._last_pose_ts: float = 0.0

        self.packets: List[Dict[str, Any]] = []
        self.poses_used: List[Dict[str, float]] = []
        self.ingest_results: List[Dict[str, Any]] = []
        self.state_history: List[str] = [self.state.value]
        self.transit_ticks_skipped: int = 0
        self.settling_ticks_skipped: int = 0
        self.scan_frames_inferred: int = 0
        self.stations_completed: int = 0
        self.summary: Optional[Dict[str, Any]] = None

    def _transition(self, new_state: StopScanState) -> None:
        if self.state != new_state:
            self.state = new_state
            self.state_history.append(new_state.value)

    def _switch_camera(self, mode: str) -> None:
        mode_u = mode.upper()
        self.camera_mode = mode_u
        if self.transport.live_commands_armed and self.transport.is_connected():
            self.transport.set_camera_mode(mode_u)

    def current_station(self) -> Optional[Dict[str, Any]]:
        if 0 <= self.station_index < len(self.stations):
            return self.stations[self.station_index]
        return None

    def distance_to_current_station_m(self, tel: dhal.DroneTelemetry) -> float:
        if not (math.isfinite(tel.latitude) and math.isfinite(tel.longitude)):
            return math.inf
        if not (0 <= self.station_index < len(self._stations_ne)):
            return math.inf
        cur_n, cur_e = self.local_frame.to_ne(float(tel.latitude), float(tel.longitude))
        st_n, st_e = self._stations_ne[self.station_index]
        return math.hypot(cur_n - st_n, cur_e - st_e)

    def step(self) -> Dict[str, Any]:
        """Advance one state-machine cycle. Guarantees zero AI ingestion outside `SCANNING`."""
        if self.state == StopScanState.COMPLETED:
            return {"state": self.state.value, "camera_mode": self.camera_mode, "ingested": 0}

        if self.state == StopScanState.IDLE:
            self._switch_camera("FRONT")
            self._settle_agl_window.clear()
            self._transition(StopScanState.TRANSIT)
            return {
                "state": self.state.value,
                "camera_mode": self.camera_mode,
                "station_index": self.station_index,
                "ingested": 0,
            }

        if self.state == StopScanState.TRANSIT:
            self._switch_camera("FRONT")
            self.transit_ticks_skipped += 1
            tel = self.transport.latest_telemetry()
            st_wp = self.current_station()
            assert st_wp is not None
            acc_r = float(st_wp.get("accept_radius_m") or self.default_accept_radius_m)
            dist_m = self.distance_to_current_station_m(tel)
            if dist_m <= acc_r:
                self._settle_agl_window.clear()
                self._transition(StopScanState.SETTLING)
            return {
                "state": self.state.value,
                "camera_mode": self.camera_mode,
                "station_index": self.station_index,
                "distance_m": round(dist_m, 3) if math.isfinite(dist_m) else None,
                "ingested": 0,
            }

        if self.state == StopScanState.SETTLING:
            self._switch_camera("FRONT")
            self.settling_ticks_skipped += 1
            tel = self.transport.latest_telemetry()
            st_wp = self.current_station()
            assert st_wp is not None
            acc_r = float(st_wp.get("accept_radius_m") or self.default_accept_radius_m)
            dist_m = self.distance_to_current_station_m(tel)

            # Hysteresis: if wind pushes aircraft well outside acceptance circle, return to TRANSIT
            if dist_m > acc_r * 1.35:
                self._settle_agl_window.clear()
                self._transition(StopScanState.TRANSIT)
                return {
                    "state": self.state.value,
                    "camera_mode": self.camera_mode,
                    "station_index": self.station_index,
                    "distance_m": round(dist_m, 3) if math.isfinite(dist_m) else None,
                    "ingested": 0,
                }

            eff_agl = tel.effective_agl_m()
            if tel.ground_speed_mps <= self.max_hover_speed_mps and math.isfinite(eff_agl) and eff_agl >= 0.3:
                self._settle_agl_window.append(eff_agl)
                if len(self._settle_agl_window) > self.settle_samples:
                    self._settle_agl_window = self._settle_agl_window[-self.settle_samples :]
            else:
                self._settle_agl_window.clear()

            agl_stable = (
                len(self._settle_agl_window) >= self.settle_samples
                and (max(self._settle_agl_window) - min(self._settle_agl_window)) <= self.max_agl_spread_m
            )
            if agl_stable:
                if (
                    st_wp.get("roi_lat") is not None
                    and st_wp.get("roi_lon") is not None
                    and self.transport.live_commands_armed
                    and self.transport.is_connected()
                ):
                    self.transport.send_roi_location(
                        float(st_wp["roi_lat"]),
                        float(st_wp["roi_lon"]),
                        float(st_wp.get("roi_alt_m", 0.0)),
                    )
                    self._roi_engaged = True
                self._switch_camera("NADIR")
                self._transition(StopScanState.SCANNING)

            return {
                "state": self.state.value,
                "camera_mode": self.camera_mode,
                "station_index": self.station_index,
                "distance_m": round(dist_m, 3) if math.isfinite(dist_m) else None,
                "ground_speed_mps": round(tel.ground_speed_mps, 3),
                "ingested": 0,
            }

        if self.state == StopScanState.SCANNING:
            assert self.camera_mode == "NADIR", "SCANNING requires NADIR (-90°) camera mode"
            ingested_now = 0
            for burst_idx in range(self.frames_per_stop):
                tel = self.transport.latest_telemetry()
                pose = tel.to_module_b_pose()
                if pose is None:
                    break
                # Dual-mode physical switch sets UVC webcam straight down (-90°) during SCANNING
                if pose["gimbal_pitch"] > -65.0:
                    pose["gimbal_pitch"] = -90.0
                if pose["timestamp"] <= self._last_pose_ts:
                    pose["timestamp"] = self._last_pose_ts + 0.1
                self._last_pose_ts = float(pose["timestamp"])

                item = self.frame_provider()
                if item is None:
                    break
                img_name, bgr = item
                frame_label = f"st{self.station_index + 1:03d}_b{burst_idx + 1}_{img_name}"
                res = self.backend.infer(
                    bgr,
                    image_id=frame_label,
                    conf=self.conf,
                    condition_conf=self.condition_conf,
                )
                self.scan_frames_inferred += 1
                pk = mod_a.build_packet(
                    res,
                    frame_id=self._frame_id,
                    timestamp=self._last_pose_ts,
                    pose=pose,
                    image_size=tuple(res.get("image_size") or self.frame_size),
                    mission_id=self.engine_b.mission["mission_id"],
                    source=f"stop_and_scan ({self.backend.name})",
                    fallback_floor=self.conf,
                )
                ing = self.engine_b.ingest_packet(pk)
                self.packets.append(pk)
                self.poses_used.append(pose)
                self.ingest_results.append(ing)
                self._frame_id += 1
                ingested_now += 1

            self.stations_completed += 1
            self._transition(StopScanState.NEXT_STATION)
            return {
                "state": self.state.value,
                "camera_mode": self.camera_mode,
                "station_index": self.station_index,
                "ingested": ingested_now,
            }

        if self.state == StopScanState.NEXT_STATION:
            self._switch_camera("FRONT")
            self.station_index += 1
            self._settle_agl_window.clear()
            if self.station_index < len(self.stations):
                self._transition(StopScanState.TRANSIT)
            else:
                if self._roi_engaged and self.transport.live_commands_armed and self.transport.is_connected():
                    self.transport.send_roi_none()
                    self._roi_engaged = False
                self._transition(StopScanState.RTL)
            return {
                "state": self.state.value,
                "camera_mode": self.camera_mode,
                "station_index": self.station_index,
                "ingested": 0,
            }

        if self.state == StopScanState.RTL:
            self._switch_camera("FRONT")
            self.finalize()
            self._transition(StopScanState.COMPLETED)
            return {
                "state": self.state.value,
                "camera_mode": self.camera_mode,
                "stations_completed": self.stations_completed,
                "ingested": 0,
            }

        return {"state": self.state.value, "camera_mode": self.camera_mode, "ingested": 0}

    def finalize(self) -> Dict[str, Any]:
        """Finalize Module B inventory and export GeoJSON / geo_state / packets if `out_dir` is set."""
        self.engine_b.finalize_inventory()
        notes = {
            "module_a_source": f"stop_and_scan_controller ({self.backend.name})",
            "image_size": list(self.frame_size),
            "image_size_source": "settled nadir hover bursts only (zero transit ingestion)",
            "stations_planned": len(self.stations),
            "stations_completed": self.stations_completed,
            "frames_per_stop": self.frames_per_stop,
            "transit_ticks_skipped": self.transit_ticks_skipped,
            "settling_ticks_skipped": self.settling_ticks_skipped,
            "scan_frames_inferred": self.scan_frames_inferred,
        }
        self.summary = rcp._summarize_engine(
            self.engine_b,
            self.packets,
            self.ingest_results,
            self.tracker_note,
            notes=notes,
        )
        if self.out_dir is not None:
            rcp._export_outputs(
                self.engine_b,
                self.packets,
                self.summary,
                self.out_dir,
                telemetry_rows=rcp.poses_to_telemetry_rows(self.poses_used),
            )
        return self.summary


# --------------------------------------------------------------------------- #
# CLI Entry Point
# --------------------------------------------------------------------------- #
def _load_mission_and_waypoints(path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, Mapping) and "mission" in raw and isinstance(raw.get("waypoints"), list):
        return dict(raw["mission"]), list(raw["waypoints"])
    # Bare mission_target.json -> generate Cluster Stop-and-Scan stations via mission_planner_adapter
    import mission_planner_adapter as mpa

    res = mpa.generate_route_from_constraints(dict(raw), mission_pattern="stop_and_scan_grid")
    if not res.get("ok"):
        raise ValueError(f"Could not derive Stop-and-Scan waypoints from {path}: {res.get('errors')}")
    return dict(res["mission"]), list(res["waypoints"])


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Dual-Mode Cluster Stop-and-Scan Controller (Phase A Jetson/Laptop or Phase B RDK X5 BPU)"
    )
    ap.add_argument("--mission", required=True, help="Path to saved mission JSON (with waypoints) or mission_target.json")
    ap.add_argument(
        "--out",
        default=str(ROOT / "outputs" / "stop_and_scan_run"),
        help="Output directory (defaults to outputs/stop_and_scan_run to preserve baseline outputs/)",
    )
    ap.add_argument("--backend", choices=("ultralytics", "rdk_x5_bpu"), default="ultralytics")
    ap.add_argument("--panel-weights", default=None, help="Path to Model 1 (.engine, .pt, or RDK X5 .bin)")
    ap.add_argument("--defect-weights", default=None, help="Path to Model 2 (.engine, .pt, or RDK X5 .bin)")
    ap.add_argument("--device", default=None, help="Torch/TensorRT device override (e.g. cuda:0 or cpu)")
    ap.add_argument("--profile", default="RDK_X5_SOLAR_SCOUT", help="Drone profile ID in module_c/drone_hal.py")
    ap.add_argument("--mavlink", default=None, help="Live MAVLink 2.0 endpoint (e.g. udp:0.0.0.0:14550 or /dev/ttyUSB0)")
    ap.add_argument("--http-telemetry", default=None, help="HTTP/JSON companion telemetry endpoint")
    ap.add_argument("--baud", type=int, default=57600, help="MAVLink serial baud rate")
    ap.add_argument("--telemetry", default=str(rcp.DEFAULT_TELEMETRY), help="Fallback CSV telemetry for bench tests")
    ap.add_argument("--camera", default="0", help="UVC camera index, RTSP URL, or GStreamer pipeline")
    ap.add_argument("--video", default=None, help="Optional video file instead of live camera")
    ap.add_argument("--images-dir", default=None, help="Optional image directory for bench testing")
    ap.add_argument("--frames-per-stop", type=int, default=3, help="Number of nadir frames captured per hover stop")
    ap.add_argument("--max-hover-speed", type=float, default=0.15, help="Max ground speed (m/s) for settled hover")
    ap.add_argument("--settle-samples", type=int, default=2, help="Consecutive stable ticks before nadir scan")
    ap.add_argument("--tick-hz", type=float, default=5.0, help="Controller polling rate in Hz")
    ap.add_argument("--conf", type=float, default=mod_a.MODEL1_CONF, help="Model 1 confidence threshold")
    ap.add_argument("--condition-conf", type=float, default=mod_a.CONDITION_CONF, help="Model 2 condition threshold")
    ap.add_argument("--gimbal-yaw-abs", action="store_true", help="Treat gimbal yaw as absolute compass degrees")
    ap.add_argument(
        "--live-commands-armed",
        action="store_true",
        help="Explicitly arm live MAVLink mount/ROI commands (double safety gate)",
    )
    return ap


def run_cli(args: argparse.Namespace) -> int:
    mission_raw, waypoints = _load_mission_and_waypoints(Path(args.mission))
    gimbal_yaw_abs = bool(args.gimbal_yaw_abs)
    if args.profile:
        prof = dhal.get_default_profile(args.profile)
        if prof is not None:
            cam_block = dict(mission_raw.get("camera") or {})
            cam_block["focal_length_mm"] = prof.focal_length_mm
            cam_block["sensor_width_mm"] = prof.sensor_width_mm
            cam_block["sensor_height_mm"] = prof.sensor_height_mm
            mission_raw["camera"] = cam_block
            gimbal_yaw_abs = gimbal_yaw_abs or bool(prof.gimbal_yaw_is_absolute)

    # Initialize transport
    transport: dhal.DroneTransport
    if args.mavlink:
        transport = dhal.MavlinkTransport(
            args.mavlink,
            baud=args.baud,
            live_commands_armed=bool(args.live_commands_armed),
            auto_start=True,
        )
    elif args.http_telemetry:
        transport = dhal.HttpTelemetryTransport(
            args.http_telemetry,
            live_commands_armed=bool(args.live_commands_armed),
            auto_start=True,
        )
    else:
        transport = dhal.CsvReplayTransport(Path(args.telemetry))

    # Initialize inference backend
    if args.backend == "rdk_x5_bpu":
        if not args.panel_weights:
            raise ValueError("--panel-weights <path/to/model.bin> is required when --backend rdk_x5_bpu is used.")
        backend: InferenceBackend = RdkX5BpuBackend(
            Path(args.panel_weights),
            Path(args.defect_weights) if args.defect_weights else None,
        )
    else:
        backend = UltralyticsBackend(
            Path(args.panel_weights) if args.panel_weights else None,
            Path(args.defect_weights) if args.defect_weights else None,
            device=args.device,
        )

    # Initialize frame source (lazy read only when controller enters SCANNING)
    import cv2

    cap = None
    img_files: List[Path] = []
    img_cursor = [0]
    if args.images_dir:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        img_files = sorted(
            [p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in exts],
            key=lambda p: mod_a._natural_key(p.name),
        )
        if not img_files:
            raise RuntimeError(f"No images found in {args.images_dir}")
        first = cv2.imread(str(img_files[0]))
        if first is None:
            raise RuntimeError(f"Could not read image: {img_files[0]}")
        frame_size = (int(first.shape[1]), int(first.shape[0]))

        def _next_frame() -> Optional[Tuple[str, Any]]:
            p = img_files[img_cursor[0] % len(img_files)]
            img_cursor[0] += 1
            arr = cv2.imread(str(p))
            return (p.stem, arr) if arr is not None else None

    else:
        import jetson_edge_runner as jer

        cap = jer._open_capture(args.camera, args.video)
        ok, first = cap.read()
        if not ok or first is None:
            raise RuntimeError("Could not read initial frame from camera/video source.")
        frame_size = (int(first.shape[1]), int(first.shape[0]))

        def _next_frame() -> Optional[Tuple[str, Any]]:
            assert cap is not None
            ok_f, arr = cap.read()
            if not ok_f or arr is None:
                return None
            img_cursor[0] += 1
            return (f"frame_{img_cursor[0]:06d}", arr)

    ctrl = StopAndScanController(
        mission_raw,
        waypoints,
        transport=transport,
        frame_provider=_next_frame,
        backend=backend,
        frame_size=frame_size,
        out_dir=Path(args.out),
        frames_per_stop=args.frames_per_stop,
        max_hover_speed_mps=args.max_hover_speed,
        settle_samples=args.settle_samples,
        gimbal_yaw_is_absolute=gimbal_yaw_abs,
        conf=args.conf,
        condition_conf=args.condition_conf,
    )

    stop_ev = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop_ev.set())
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: stop_ev.set())

    period_s = 1.0 / max(0.5, float(args.tick_hz))
    print(
        f"[StopAndScan] Mission={ctrl.mission['mission_id']} stations={len(ctrl.stations)} "
        f"backend={backend.name} out={args.out}"
    )
    try:
        while not stop_ev.is_set() and ctrl.state != StopScanState.COMPLETED:
            info = ctrl.step()
            if info.get("ingested") or info["state"] in ("SCANNING", "COMPLETED"):
                print(
                    f"  [state={info['state']:<12}] cam={info['camera_mode']:<5} "
                    f"station={ctrl.station_index}/{len(ctrl.stations)} ingested={info.get('ingested', 0)}"
                )
            time.sleep(period_s)
    finally:
        if ctrl.summary is None:
            ctrl.finalize()
        if cap is not None:
            cap.release()
        transport.close()

    assert ctrl.summary is not None
    print(
        f"[StopAndScan] Done: stations={ctrl.stations_completed}/{len(ctrl.stations)} "
        f"scan_frames={ctrl.scan_frames_inferred} transit_skipped={ctrl.transit_ticks_skipped} "
        f"features={ctrl.summary['geojson_features']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(run_cli(build_parser().parse_args()))
