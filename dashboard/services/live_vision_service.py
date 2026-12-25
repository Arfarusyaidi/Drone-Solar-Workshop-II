"""
live_vision_service.py - Persistent Live Camera Vision Singleton for GCS Dashboard
===================================================================================
Maintains a process-wide thread-safe live solar vision worker so Streamlit reruns
and page switches never duplicate camera captures, RTSP sockets, or YOLO26n weights.

Features
  - Mirrors `live_link_service.py`'s thread-safe singleton pattern: ZERO background
    threads on import or when stopped, and clean `thread.join()` on shutdown.
  - Supports 4 input sources:
      1. `companion_http`: polls `<url>/live/frame.jpg` & `/live/detections.json`
         (NEVER runs local YOLO; displays companion_reported_mode; enters
         RECONNECTING/STALE gracefully on venue Wi-Fi drop).
      2. `rtsp`: opens RTSP stream with `CAP_PROP_BUFFERSIZE = 1` and reconnects
         every 2 s on drop.
      3. `usb`: opens local USB/UVC camera index or device path with
         `CAP_PROP_BUFFERSIZE = 1`.
      4. `demo_fallback`: loops a local `.mp4` video, cycles local SPDD-3K / `kwmk`
         sample images, or synthesizes a deterministic BGR solar panel frame if
         sample folders are absent (100% offline-safe).
  - Supports live hot-switching of `vision_mode` (`direct_stage2` vs `cascade`),
    `tiled`, `conf`, `condition_conf`, and `calibration_profile`
    (`calibrated_spdd3k` frozen production calibration vs `conservative_ood`
    `T=1.0, thr=0.50`).
  - Supports `freeze_live_vision()` / `unfreeze_live_vision()` and atomic
    `save_live_snapshot()` exports (`_frame.jpg` + `_detections.json`).
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import os
import sys
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
MOD_A_DIR = ROOT / "module_a"
DEFAULT_SNAPSHOT_DIR = ROOT / "outputs" / "live_snapshots"

VALID_SOURCE_TYPES = ("companion_http", "rtsp", "usb", "demo_fallback")
VALID_VISION_MODES = ("direct_stage2", "cascade")
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

COMPANION_HTTP_TIMEOUT_S = 2.0
COMPANION_RETRY_INTERVAL_S = 1.0
RTSP_RECONNECT_INTERVAL_S = 2.0
LIVE_FRAME_STALE_S = 5.0
PREVIEW_MAX_WIDTH = 960
JPEG_QUALITY = 85

CALIBRATION_PROFILES: Dict[str, Optional[Dict[str, Any]]] = {
    "calibrated_spdd3k": None,  # Uses frozen production module_a/models/calibration.json
    "conservative_ood": {
        "temperature": 1.0,
        "class_thresholds": {
            "Normal": 0.50,
            "Dirty or soiled": 0.50,
            "Damaged": 0.50,
        },
    },
}

# BGR colors matching daylight-readable palette:
# Normal #3B82F6, Dirty or soiled #F59E0B, Damaged #EF4444, Uncertain #A855F7
_CONDITION_BGR: Dict[str, Tuple[int, int, int]] = {
    "Normal": (246, 130, 59),
    "Dirty or soiled": (11, 158, 245),
    "Damaged": (68, 68, 239),
    "Uncertain": (247, 85, 168),
}

_DEMO_IMAGE_CANDIDATE_DIRS: Tuple[Path, ...] = (
    ROOT / "module_a" / "validation_data" / "spdd3k" / "images" / "test",
    ROOT / "module_a" / "validation_data" / "spdd3k" / "images" / "val",
    ROOT / "module_a" / "validation_data" / "spdd3k_7cls" / "images" / "test",
    ROOT / "module_a" / "validation_data" / "spdd3k_7cls" / "images" / "val",
    ROOT / "module_a" / "validation_data" / "kwmk_solar_panel_val" / "images" / "val",
)


def _empty_counts() -> Dict[str, int]:
    return {
        "Normal": 0,
        "Dirty or soiled": 0,
        "Damaged": 0,
        "Uncertain": 0,
    }


def _normalize_vision_mode(mode: Optional[str], default: str = "direct_stage2") -> str:
    m = str(mode or "").strip().lower()
    if m in ("direct_stage2", "direct_stage2_closeup", "stage2", "closeup"):
        return "direct_stage2"
    if m in ("cascade", "2stage", "two_stage", "aerial"):
        return "cascade"
    return default


def _normalize_calibration_profile(profile: Optional[str], default: str = "calibrated_spdd3k") -> str:
    p = str(profile or "").strip()
    return p if p in CALIBRATION_PROFILES else default


def _normalize_companion_base_url(raw_url: Any) -> str:
    url = str(raw_url or "").strip() or "http://127.0.0.1:8765"
    url = url.rstrip("/")
    for suffix in ("/live/frame.jpg", "/live/detections.json", "/live"):
        if url.lower().endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
    return url or "http://127.0.0.1:8765"


def _parse_usb_source(source_value: Any) -> Union[int, str]:
    if isinstance(source_value, int):
        return source_value
    s = str(source_value if source_value is not None else "").strip()
    if not s:
        return 0
    if s.isdigit():
        return int(s)
    return s


def _default_http_get(url: str, timeout_s: float) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "SolarScoutGCS-LiveVision/1.0",
            "Cache-Control": "no-cache",
        },
    )
    with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
        return resp.read()


def _normalize_detections_and_counts(
    result: Mapping[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, int], Optional[str]]:
    raw_dets = result.get("detections")
    detections: List[Dict[str, Any]] = []
    derived_counts = _empty_counts()

    if isinstance(raw_dets, Sequence) and not isinstance(raw_dets, (str, bytes)):
        for item in raw_dets:
            if not isinstance(item, Mapping):
                continue
            det = dict(item)
            cond = det.get("panel_condition") or det.get("condition")
            if cond in derived_counts:
                derived_counts[str(cond)] += 1
            else:
                derived_counts["Uncertain"] += 1
            detections.append(det)

    raw_counts = result.get("counts")
    counts = _empty_counts()
    if isinstance(raw_counts, Mapping) and raw_counts:
        for k in counts:
            try:
                counts[k] = max(0, int(raw_counts.get(k, 0) or 0))
            except Exception:
                counts[k] = 0
    else:
        counts = derived_counts

    frame_cond = result.get("frame_condition")
    if frame_cond not in ("Damaged", "Dirty or soiled", "Normal"):
        if counts["Damaged"] > 0:
            frame_cond = "Damaged"
        elif counts["Dirty or soiled"] > 0:
            frame_cond = "Dirty or soiled"
        elif counts["Normal"] > 0:
            frame_cond = "Normal"
        else:
            frame_cond = None

    return detections, counts, frame_cond


def _generate_synthetic_panel_bgr(frame_idx: int, width: int = 640, height: int = 480) -> np.ndarray:
    """Deterministic offline synthetic photovoltaic array frame when sample folders are absent."""
    img = np.full((height, width, 3), (38, 30, 22), dtype=np.uint8)
    # Solar module frame & dark-blue PV cells
    margin_x, margin_y = 48, 56
    cv2.rectangle(img, (margin_x, margin_y), (width - margin_x, height - margin_y), (185, 190, 195), 4)
    cv2.rectangle(img, (margin_x + 4, margin_y + 4), (width - margin_x - 4, height - margin_y - 4), (92, 48, 22), -1)

    # Cell grid lines (6 cols x 4 rows)
    cols, rows = 6, 4
    inner_w = (width - 2 * margin_x - 8)
    inner_h = (height - 2 * margin_y - 8)
    for c in range(1, cols):
        x = margin_x + 4 + int(round(c * inner_w / cols))
        cv2.line(img, (x, margin_y + 4), (x, height - margin_y - 4), (160, 155, 150), 2)
    for r in range(1, rows):
        y = margin_y + 4 + int(round(r * inner_h / rows))
        cv2.line(img, (margin_x + 4, y), (width - margin_x - 4, y), (160, 155, 150), 2)

    # Subtle deterministic scan bar so each demo tick produces distinct frame bytes
    scan_x = margin_x + 8 + ((frame_idx * 29) % max(1, inner_w - 16))
    cv2.line(img, (scan_x, margin_y + 6), (scan_x, height - margin_y - 6), (130, 190, 230), 1)
    cv2.putText(
        img,
        f"OFFLINE SYNTHETIC PV DEMO  FRAME #{frame_idx:04d}",
        (margin_x, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (210, 220, 230),
        1,
        cv2.LINE_AA,
    )
    return img


def _fallback_annotate_bgr(
    bgr_image: np.ndarray,
    result: Mapping[str, Any],
    *,
    mode_badge: Optional[str] = None,
    fps: Optional[float] = None,
    max_width: int = PREVIEW_MAX_WIDTH,
) -> np.ndarray:
    """Lightweight OpenCV annotator used when Task 1's annotate_detections_bgr is unavailable."""
    out = bgr_image.copy()
    h, w = out.shape[:2]
    scale = 1.0
    if max_width > 0 and w > max_width:
        scale = float(max_width) / float(w)
        out = cv2.resize(out, (int(round(w * scale)), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)

    detections, counts, frame_cond = _normalize_detections_and_counts(result)
    for det in detections:
        bbox = det.get("bbox_xyxy") or det.get("bounding_box")
        if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            continue
        x1, y1, x2, y2 = [int(round(float(v) * scale)) for v in bbox[:4]]
        cond = str(det.get("panel_condition") or det.get("condition") or "Uncertain")
        color = _CONDITION_BGR.get(cond, _CONDITION_BGR["Uncertain"])
        conf_val = det.get("calibrated_confidence", det.get("confidence", 0.0))
        try:
            conf_f = float(conf_val or 0.0)
        except Exception:
            conf_f = 0.0
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{cond} {conf_f:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ty1 = max(0, y1 - th - 6)
        cv2.rectangle(out, (x1, ty1), (x1 + tw + 8, ty1 + th + 6), color, -1)
        cv2.putText(out, label, (x1 + 4, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 15, 15), 1, cv2.LINE_AA)

    # Compact top-left HUD bar
    badge_parts: List[str] = []
    if mode_badge:
        badge_parts.append(str(mode_badge))
    if frame_cond:
        badge_parts.append(str(frame_cond))
    badge_parts.append(f"N:{counts['Normal']} D:{counts['Dirty or soiled']} X:{counts['Damaged']}")
    if fps is not None and fps > 0:
        badge_parts.append(f"{fps:.1f} FPS")
    hud_text = " | ".join(badge_parts)
    (hw, hh), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(out, (6, 6), (min(out.shape[1] - 6, hw + 20), hh + 18), (18, 22, 28), -1)
    cv2.putText(out, hud_text, (12, hh + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 245, 250), 1, cv2.LINE_AA)
    return out


def _encode_jpeg(bgr_image: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("OpenCV failed to JPEG-encode live vision frame")
    return bytes(buf.tobytes())


def _discover_demo_images(directory: Path, limit: int = 40) -> List[Path]:
    if not directory.is_dir():
        return []
    imgs = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(imgs) <= limit:
        return imgs
    step = float(len(imgs)) / float(limit)
    return [imgs[int(i * step)] for i in range(limit)]


def _resolve_demo_plan(source_value: Any, capture_factory: Optional[Callable[[Any], Any]]) -> Tuple[str, Any, str]:
    """Return (kind, payload, label) for demo_fallback: 'video' | 'images' | 'synthetic'."""
    raw = str(source_value or "").strip()
    if raw:
        p = Path(raw)
        if p.suffix.lower() in VIDEO_EXTENSIONS and (p.is_file() or capture_factory is not None):
            return "video", str(p), f"Offline Demo Video ({p.name})"
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            return "images", [p], f"Offline Demo Image ({p.name})"
        if p.is_dir():
            imgs = _discover_demo_images(p)
            if imgs:
                return "images", imgs, f"Offline Demo Folder ({p.name}, {len(imgs)} frames)"
            return "synthetic", None, "Offline Demo (Synthetic PV Panel Fallback)"
        return "synthetic", None, "Offline Demo (Synthetic PV Panel Fallback)"

    for cand in _DEMO_IMAGE_CANDIDATE_DIRS:
        imgs = _discover_demo_images(cand)
        if imgs:
            rel = cand.relative_to(ROOT) if str(cand).startswith(str(ROOT)) else cand
            return "images", imgs, f"Offline Demo ({rel}, {len(imgs)} frames)"

    return "synthetic", None, "Offline Demo (Synthetic PV Panel Fallback)"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


class _LiveVisionManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._engine_lock = threading.Lock()
        self._mod_a: Any = None
        self._engine: Any = None
        self._mod_a_import_attempted: bool = False

        self._thread: Optional[threading.Thread] = None
        self._stop_event: Optional[threading.Event] = None
        self._gen_id: int = 0
        self._snapshot_seq: int = 0

        self._active: bool = False
        self._status: str = "OFFLINE"
        self._source_type: str = "offline"
        self._source_label: str = ""
        self._vision_mode: str = "direct_stage2"
        self._companion_reported_mode: Optional[str] = None
        self._calibration_profile: str = "calibrated_spdd3k"
        self._tiled: bool = False
        self._conf: float = 0.25
        self._condition_conf: float = 0.35
        self._target_fps: float = 2.0

        self._frame_jpeg: Optional[bytes] = None
        self._detections: List[Dict[str, Any]] = []
        self._counts: Dict[str, int] = _empty_counts()
        self._frame_condition: Optional[str] = None
        self._fps: float = 0.0
        self._latency_ms: float = 0.0
        self._last_frame_ts: float = 0.0
        self._frozen: bool = False
        self._last_error: str = ""

    def _lazy_load_mod_a(self) -> Any:
        if self._mod_a is not None:
            return self._mod_a
        with self._engine_lock:
            if self._mod_a is not None:
                return self._mod_a
            if self._mod_a_import_attempted:
                return None
            self._mod_a_import_attempted = True
            try:
                if MOD_A_DIR.is_dir() and str(MOD_A_DIR) not in sys.path:
                    sys.path.insert(0, str(MOD_A_DIR))
                import module_a_pipeline as mod_a  # type: ignore

                self._mod_a = mod_a
            except Exception:
                self._mod_a = None
            return self._mod_a

    def _lazy_load_engine(self) -> Tuple[Any, Any]:
        mod_a = self._lazy_load_mod_a()
        if mod_a is None:
            raise RuntimeError("module_a_pipeline is unavailable in this environment.")
        with self._engine_lock:
            if self._engine is None:
                self._engine = mod_a.ModuleAInference()
            return mod_a, self._engine

    def _default_local_infer(
        self,
        frame_bgr: np.ndarray,
        *,
        vision_mode: str,
        tiled: bool,
        conf: float,
        condition_conf: float,
        calibration: Optional[Dict[str, Any]],
        calibration_profile: str,
        frame_idx: int = 0,
    ) -> Dict[str, Any]:
        _mod_a, engine = self._lazy_load_engine()
        image_id = f"live_{frame_idx:06d}"
        if vision_mode == "direct_stage2" and hasattr(engine, "infer_direct_stage2"):
            return engine.infer_direct_stage2(
                frame_bgr,
                image_id=image_id,
                condition_conf=condition_conf,
                calibration=calibration,
            )
        return engine.infer(
            frame_bgr,
            image_id=image_id,
            conf=conf,
            condition_conf=condition_conf,
            tiled=bool(tiled) if vision_mode == "cascade" else False,
            calibration=calibration,
        )

    def _annotate_frame(
        self,
        frame_bgr: np.ndarray,
        result: Mapping[str, Any],
        *,
        mode_badge: str,
        fps: Optional[float],
    ) -> np.ndarray:
        mod_a = self._mod_a
        annotator = getattr(mod_a, "annotate_detections_bgr", None) if mod_a is not None else None
        if callable(annotator):
            try:
                return annotator(
                    frame_bgr,
                    result,
                    mode_badge=mode_badge,
                    fps=fps,
                    max_width=PREVIEW_MAX_WIDTH,
                )
            except Exception:
                pass
        return _fallback_annotate_bgr(
            frame_bgr,
            result,
            mode_badge=mode_badge,
            fps=fps,
            max_width=PREVIEW_MAX_WIDTH,
        )

    def _open_capture(
        self,
        source_type: str,
        source_target: Any,
        capture_factory: Optional[Callable[[Any], Any]],
    ) -> Any:
        if capture_factory is not None:
            cap = capture_factory(source_target)
        elif source_type == "rtsp":
            cap = cv2.VideoCapture(str(source_target), cv2.CAP_FFMPEG)
            if not cap.isOpened():
                try:
                    cap.release()
                except Exception:
                    pass
                cap = cv2.VideoCapture(str(source_target))
        else:
            cap = cv2.VideoCapture(source_target)

        if cap is not None and source_type in ("rtsp", "usb"):
            try:
                cap.set(int(getattr(cv2, "CAP_PROP_BUFFERSIZE", 38)), 1)
            except Exception:
                pass
        return cap

    def _current_options(self) -> Dict[str, Any]:
        with self._lock:
            prof = self._calibration_profile
            cal_raw = CALIBRATION_PROFILES.get(prof)
            return {
                "vision_mode": self._vision_mode,
                "tiled": self._tiled,
                "conf": self._conf,
                "condition_conf": self._condition_conf,
                "calibration_profile": prof,
                "calibration": copy.deepcopy(cal_raw) if isinstance(cal_raw, dict) else None,
                "target_fps": self._target_fps,
                "frozen": self._frozen,
            }

    def _commit_frame(
        self,
        gen_id: int,
        *,
        frame_jpeg: bytes,
        detections: List[Dict[str, Any]],
        counts: Dict[str, int],
        frame_condition: Optional[str],
        fps: float,
        latency_ms: float,
        companion_reported_mode: Optional[str] = None,
    ) -> None:
        now = time.time()
        with self._lock:
            if gen_id != self._gen_id or not self._active:
                return
            self._fps = round(float(fps), 2)
            self._latency_ms = round(float(latency_ms), 2)
            self._last_error = ""
            if companion_reported_mode is not None:
                self._companion_reported_mode = str(companion_reported_mode)
            if self._frozen:
                # Never overwrite the frozen image or detections while frozen
                return
            self._frame_jpeg = frame_jpeg
            self._detections = detections
            self._counts = counts
            self._frame_condition = frame_condition
            self._last_frame_ts = now
            self._status = "LIVE"

    def _commit_error(self, gen_id: int, status: str, error_msg: str) -> None:
        with self._lock:
            if gen_id != self._gen_id or not self._active:
                return
            self._last_error = str(error_msg)
            if not self._frozen:
                self._status = status

    def _compute_fps(self, frame_times: Deque[float], now_mono: float, latency_ms: float, target_fps: float) -> float:
        frame_times.append(now_mono)
        if len(frame_times) >= 2:
            span = frame_times[-1] - frame_times[0]
            if span > 1e-4:
                return (len(frame_times) - 1) / span
        return min(float(target_fps), 1000.0 / max(float(latency_ms), 1.0))

    def _run_local_inference_and_commit(
        self,
        gen_id: int,
        frame_bgr: np.ndarray,
        frame_idx: int,
        frame_times: Deque[float],
        infer_fn: Optional[Callable[..., Dict[str, Any]]],
        t0: float,
    ) -> None:
        opts = self._current_options()
        if infer_fn is not None:
            result = infer_fn(
                frame_bgr,
                vision_mode=opts["vision_mode"],
                tiled=opts["tiled"],
                conf=opts["conf"],
                condition_conf=opts["condition_conf"],
                calibration=opts["calibration"],
                calibration_profile=opts["calibration_profile"],
            )
        else:
            result = self._default_local_infer(
                frame_bgr,
                vision_mode=opts["vision_mode"],
                tiled=opts["tiled"],
                conf=opts["conf"],
                condition_conf=opts["condition_conf"],
                calibration=opts["calibration"],
                calibration_profile=opts["calibration_profile"],
                frame_idx=frame_idx,
            )

        if not isinstance(result, Mapping):
            result = {}

        detections, counts, frame_cond = _normalize_detections_and_counts(result)
        now_mono = time.perf_counter()
        latency_ms = max(0.0, (now_mono - t0) * 1000.0)
        fps = self._compute_fps(frame_times, now_mono, latency_ms, opts["target_fps"])

        raw_jpeg = result.get("frame_jpeg")
        if isinstance(raw_jpeg, (bytes, bytearray)) and bytes(raw_jpeg).startswith(b"\xff\xd8"):
            frame_jpeg = bytes(raw_jpeg)
        else:
            mode_badge = "DIRECT-S2" if opts["vision_mode"] == "direct_stage2" else ("CASCADE+TILE" if opts["tiled"] else "CASCADE")
            if opts["calibration_profile"] == "conservative_ood":
                mode_badge = f"{mode_badge} [OOD]"
            annotated = self._annotate_frame(frame_bgr, result, mode_badge=mode_badge, fps=fps)
            frame_jpeg = _encode_jpeg(annotated)

        self._commit_frame(
            gen_id,
            frame_jpeg=frame_jpeg,
            detections=detections,
            counts=counts,
            frame_condition=frame_cond,
            fps=fps,
            latency_ms=latency_ms,
        )

    def _worker_companion_http(
        self,
        gen_id: int,
        stop_event: threading.Event,
        base_url: str,
        http_getter: Optional[Callable[[str, float], bytes]],
    ) -> None:
        getter = http_getter or _default_http_get
        frame_url = f"{base_url}/live/frame.jpg"
        det_url = f"{base_url}/live/detections.json"
        frame_times: Deque[float] = deque(maxlen=10)

        while not stop_event.is_set():
            opts = self._current_options()
            if opts["frozen"]:
                stop_event.wait(0.05)
                continue

            period = 1.0 / max(0.2, float(opts["target_fps"]))
            t0 = time.perf_counter()
            try:
                frame_bytes = getter(frame_url, COMPANION_HTTP_TIMEOUT_S)
                if not isinstance(frame_bytes, (bytes, bytearray)) or not bytes(frame_bytes).startswith(b"\xff\xd8"):
                    raise ValueError("Companion /live/frame.jpg did not return valid JPEG bytes")
                det_bytes = getter(det_url, COMPANION_HTTP_TIMEOUT_S)
                payload = json.loads(bytes(det_bytes).decode("utf-8")) if det_bytes else {}
                if not isinstance(payload, dict):
                    payload = {}

                detections, counts, frame_cond = _normalize_detections_and_counts(payload)
                reported_mode = payload.get("vision_mode") or payload.get("mode")
                now_mono = time.perf_counter()
                latency_ms = max(0.0, (now_mono - t0) * 1000.0)
                fps = self._compute_fps(frame_times, now_mono, latency_ms, opts["target_fps"])

                self._commit_frame(
                    gen_id,
                    frame_jpeg=bytes(frame_bytes),
                    detections=detections,
                    counts=counts,
                    frame_condition=frame_cond,
                    fps=fps,
                    latency_ms=latency_ms,
                    companion_reported_mode=str(reported_mode) if reported_mode is not None else None,
                )
                elapsed = time.perf_counter() - t0
                stop_event.wait(max(0.01, period - elapsed))
            except Exception as exc:
                self._commit_error(gen_id, "RECONNECTING", f"Companion HTTP error: {exc}")
                stop_event.wait(max(0.02, float(COMPANION_RETRY_INTERVAL_S)))

    def _worker_capture(
        self,
        gen_id: int,
        stop_event: threading.Event,
        source_type: str,
        source_target: Any,
        capture_factory: Optional[Callable[[Any], Any]],
        infer_fn: Optional[Callable[..., Dict[str, Any]]],
    ) -> None:
        cap: Any = None
        frame_idx = 0
        frame_times: Deque[float] = deque(maxlen=10)

        try:
            while not stop_event.is_set():
                opts = self._current_options()
                if opts["frozen"]:
                    stop_event.wait(0.05)
                    continue

                if cap is None:
                    try:
                        cap = self._open_capture(source_type, source_target, capture_factory)
                        if cap is None or not cap.isOpened():
                            raise RuntimeError(f"Failed to open {source_type} capture: {source_target}")
                    except Exception as exc:
                        if cap is not None:
                            try:
                                cap.release()
                            except Exception:
                                pass
                            cap = None
                        self._commit_error(gen_id, "RECONNECTING", str(exc))
                        stop_event.wait(max(0.02, float(RTSP_RECONNECT_INTERVAL_S)))
                        continue

                period = 1.0 / max(0.2, float(opts["target_fps"]))
                t0 = time.perf_counter()
                try:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise RuntimeError(f"{source_type.upper()} stream dropped or returned empty frame")
                    self._run_local_inference_and_commit(gen_id, frame, frame_idx, frame_times, infer_fn, t0)
                    frame_idx += 1
                    elapsed = time.perf_counter() - t0
                    stop_event.wait(max(0.01, period - elapsed))
                except Exception as exc:
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
                        cap = None
                    self._commit_error(gen_id, "RECONNECTING", str(exc))
                    stop_event.wait(max(0.02, float(RTSP_RECONNECT_INTERVAL_S)))
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    def _worker_demo_fallback(
        self,
        gen_id: int,
        stop_event: threading.Event,
        kind: str,
        payload: Any,
        capture_factory: Optional[Callable[[Any], Any]],
        infer_fn: Optional[Callable[..., Dict[str, Any]]],
    ) -> None:
        cap: Any = None
        frame_idx = 0
        frame_times: Deque[float] = deque(maxlen=10)
        image_paths: List[Path] = list(payload) if kind == "images" and payload else []

        try:
            while not stop_event.is_set():
                opts = self._current_options()
                if opts["frozen"]:
                    stop_event.wait(0.05)
                    continue

                period = 1.0 / max(0.2, float(opts["target_fps"]))
                t0 = time.perf_counter()
                try:
                    frame: Optional[np.ndarray] = None
                    if kind == "video":
                        if cap is None:
                            cap = self._open_capture("demo_fallback", payload, capture_factory)
                            if cap is None or not cap.isOpened():
                                cap = None
                                frame = _generate_synthetic_panel_bgr(frame_idx)
                        if cap is not None:
                            ok, frame = cap.read()
                            if not ok or frame is None:
                                # Rewind local demo video at EOF
                                cap.set(int(getattr(cv2, "CAP_PROP_POS_FRAMES", 1)), 0)
                                ok, frame = cap.read()
                                if not ok or frame is None:
                                    frame = _generate_synthetic_panel_bgr(frame_idx)
                    elif kind == "images" and image_paths:
                        img_path = image_paths[frame_idx % len(image_paths)]
                        frame = cv2.imread(str(img_path))
                        if frame is None:
                            frame = _generate_synthetic_panel_bgr(frame_idx)
                    else:
                        frame = _generate_synthetic_panel_bgr(frame_idx)

                    self._run_local_inference_and_commit(gen_id, frame, frame_idx, frame_times, infer_fn, t0)
                    frame_idx += 1
                    elapsed = time.perf_counter() - t0
                    stop_event.wait(max(0.01, period - elapsed))
                except Exception as exc:
                    self._commit_error(gen_id, "RECONNECTING", f"Demo vision error: {exc}")
                    stop_event.wait(0.2)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    def start(
        self,
        source_type: str,
        source_value: Any = "",
        *,
        vision_mode: str = "direct_stage2",
        tiled: bool = False,
        conf: float = 0.25,
        condition_conf: float = 0.35,
        calibration_profile: str = "calibrated_spdd3k",
        target_fps: float = 2.0,
        infer_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        capture_factory: Optional[Callable[[Any], Any]] = None,
        http_getter: Optional[Callable[[str, float], bytes]] = None,
    ) -> Dict[str, Any]:
        src_type = str(source_type or "").strip().lower()
        if src_type not in VALID_SOURCE_TYPES:
            self.stop()
            msg = f"Unsupported live vision source_type: {source_type!r} (expected one of {VALID_SOURCE_TYPES})"
            with self._lock:
                self._last_error = msg
            return {"ok": False, "detail": msg}

        # Stop any active stream cleanly before starting the new worker
        self.stop()

        norm_mode = _normalize_vision_mode(vision_mode)
        norm_profile = _normalize_calibration_profile(calibration_profile)
        norm_conf = float(max(0.01, min(0.99, float(conf))))
        norm_cond_conf = float(max(0.01, min(0.99, float(condition_conf))))
        norm_fps = float(max(0.2, min(30.0, float(target_fps))))

        if src_type == "companion_http":
            base_url = _normalize_companion_base_url(source_value)
            source_label = f"Companion HTTP ({base_url})"
            worker_target: Callable[..., None] = self._worker_companion_http
            worker_extra_args: Tuple[Any, ...] = (base_url, http_getter)
        elif src_type == "rtsp":
            rtsp_url = str(source_value or "").strip()
            if not rtsp_url:
                msg = "RTSP source_value URL is required."
                with self._lock:
                    self._last_error = msg
                return {"ok": False, "detail": msg}
            source_label = f"RTSP ({rtsp_url})"
            worker_target = self._worker_capture
            worker_extra_args = ("rtsp", rtsp_url, capture_factory, infer_fn)
        elif src_type == "usb":
            usb_target = _parse_usb_source(source_value)
            source_label = f"USB Camera ({usb_target})"
            worker_target = self._worker_capture
            worker_extra_args = ("usb", usb_target, capture_factory, infer_fn)
        else:
            demo_kind, demo_payload, source_label = _resolve_demo_plan(source_value, capture_factory)
            worker_target = self._worker_demo_fallback
            worker_extra_args = (demo_kind, demo_payload, capture_factory, infer_fn)

        stop_ev = threading.Event()
        with self._lock:
            self._gen_id += 1
            gen_id = self._gen_id
            self._stop_event = stop_ev
            self._active = True
            self._status = "CONNECTING"
            self._source_type = src_type
            self._source_label = source_label
            self._vision_mode = norm_mode
            self._companion_reported_mode = None
            self._calibration_profile = norm_profile
            self._tiled = bool(tiled)
            self._conf = norm_conf
            self._condition_conf = norm_cond_conf
            self._target_fps = norm_fps
            self._frame_jpeg = None
            self._detections = []
            self._counts = _empty_counts()
            self._frame_condition = None
            self._fps = 0.0
            self._latency_ms = 0.0
            self._last_frame_ts = 0.0
            self._frozen = False
            self._last_error = ""

            worker = threading.Thread(
                target=worker_target,
                args=(gen_id, stop_ev, *worker_extra_args),
                name=f"solar-scout-live-vision-{gen_id}",
                daemon=True,
            )
            self._thread = worker

        worker.start()
        return {
            "ok": True,
            "detail": f"Live vision started ({source_label}).",
            "source_type": src_type,
            "source_label": source_label,
        }

    def stop(self) -> None:
        with self._lock:
            thread = self._thread
            stop_ev = self._stop_event
            self._gen_id += 1
            self._thread = None
            self._stop_event = None
            self._active = False
            self._status = "OFFLINE"
            self._source_type = "offline"
            self._source_label = ""
            self._companion_reported_mode = None
            self._frozen = False
            self._fps = 0.0
            self._latency_ms = 0.0
            self._last_error = ""
            if stop_ev is not None:
                stop_ev.set()

        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)

    def update_options(
        self,
        *,
        vision_mode: Optional[str] = None,
        tiled: Optional[bool] = None,
        conf: Optional[float] = None,
        condition_conf: Optional[float] = None,
        calibration_profile: Optional[str] = None,
    ) -> None:
        with self._lock:
            if vision_mode is not None:
                self._vision_mode = _normalize_vision_mode(vision_mode, default=self._vision_mode)
            if tiled is not None:
                self._tiled = bool(tiled)
            if conf is not None:
                self._conf = float(max(0.01, min(0.99, float(conf))))
            if condition_conf is not None:
                self._condition_conf = float(max(0.01, min(0.99, float(condition_conf))))
            if calibration_profile is not None and str(calibration_profile).strip() in CALIBRATION_PROFILES:
                self._calibration_profile = str(calibration_profile).strip()

    def freeze(self) -> None:
        with self._lock:
            if self._active:
                self._frozen = True

    def unfreeze(self) -> None:
        with self._lock:
            self._frozen = False

    def snapshot(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            frame_age_s: Optional[float] = None
            if self._last_frame_ts > 0.0:
                frame_age_s = round(max(0.0, now - self._last_frame_ts), 2)

            if not self._active:
                status = "OFFLINE"
            elif self._frozen:
                status = "FROZEN"
            elif self._status == "LIVE" and frame_age_s is not None and frame_age_s > LIVE_FRAME_STALE_S:
                status = "STALE"
            else:
                status = self._status

            return {
                "active": self._active,
                "status": status,
                "source_type": self._source_type,
                "source_label": self._source_label,
                "vision_mode": self._vision_mode,
                "companion_reported_mode": self._companion_reported_mode,
                "calibration_profile": self._calibration_profile,
                "tiled": self._tiled,
                "conf": self._conf,
                "condition_conf": self._condition_conf,
                "frame_jpeg": self._frame_jpeg,
                "detections": copy.deepcopy(self._detections),
                "counts": dict(self._counts),
                "frame_condition": self._frame_condition,
                "fps": self._fps,
                "latency_ms": self._latency_ms,
                "frame_age_s": frame_age_s,
                "frozen": self._frozen,
                "last_error": self._last_error,
            }

    def save_snapshot(self, out_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        snap = self.snapshot()
        frame_bytes = snap.get("frame_jpeg")
        if not frame_bytes:
            return {
                "ok": False,
                "detail": "No live frame available to save.",
                "frame_path": None,
                "detections_path": None,
                "timestamp": None,
            }

        target_dir = Path(out_dir) if out_dir is not None else DEFAULT_SNAPSHOT_DIR
        target_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            self._snapshot_seq += 1
            seq = self._snapshot_seq

        now_utc = dt.datetime.now(dt.timezone.utc)
        stamp = now_utc.strftime("%Y%m%d_%H%M%S_%f")
        prefix = f"live_{stamp}_{seq:03d}"
        jpg_path = target_dir / f"{prefix}_frame.jpg"
        json_path = target_dir / f"{prefix}_detections.json"

        meta = {
            "timestamp": time.time(),
            "saved_at_utc": now_utc.isoformat(),
            "frame_file": jpg_path.name,
            "source_type": snap["source_type"],
            "source_label": snap["source_label"],
            "vision_mode": snap["vision_mode"],
            "companion_reported_mode": snap["companion_reported_mode"],
            "calibration_profile": snap["calibration_profile"],
            "tiled": snap["tiled"],
            "conf": snap["conf"],
            "condition_conf": snap["condition_conf"],
            "frame_condition": snap["frame_condition"],
            "counts": snap["counts"],
            "detections": snap["detections"],
            "fps": snap["fps"],
            "latency_ms": snap["latency_ms"],
            "frozen": snap["frozen"],
        }

        _atomic_write_bytes(jpg_path, bytes(frame_bytes))
        _atomic_write_bytes(json_path, json.dumps(meta, indent=2).encode("utf-8"))
        return {
            "ok": True,
            "detail": f"Saved live snapshot to {jpg_path.name}.",
            "frame_path": str(jpg_path),
            "detections_path": str(json_path),
            "timestamp": meta["timestamp"],
        }


_MANAGER = _LiveVisionManager()


def start_live_vision(
    source_type: str,
    source_value: Any = "",
    *,
    vision_mode: str = "direct_stage2",
    tiled: bool = False,
    conf: float = 0.25,
    condition_conf: float = 0.35,
    calibration_profile: str = "calibrated_spdd3k",
    target_fps: float = 2.0,
    infer_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    capture_factory: Optional[Callable[[Any], Any]] = None,
    http_getter: Optional[Callable[[str, float], bytes]] = None,
) -> Dict[str, Any]:
    return _MANAGER.start(
        source_type,
        source_value,
        vision_mode=vision_mode,
        tiled=tiled,
        conf=conf,
        condition_conf=condition_conf,
        calibration_profile=calibration_profile,
        target_fps=target_fps,
        infer_fn=infer_fn,
        capture_factory=capture_factory,
        http_getter=http_getter,
    )


def stop_live_vision() -> None:
    _MANAGER.stop()


def update_vision_options(
    *,
    vision_mode: Optional[str] = None,
    tiled: Optional[bool] = None,
    conf: Optional[float] = None,
    condition_conf: Optional[float] = None,
    calibration_profile: Optional[str] = None,
) -> None:
    _MANAGER.update_options(
        vision_mode=vision_mode,
        tiled=tiled,
        conf=conf,
        condition_conf=condition_conf,
        calibration_profile=calibration_profile,
    )


def freeze_live_vision() -> None:
    _MANAGER.freeze()


def unfreeze_live_vision() -> None:
    _MANAGER.unfreeze()


def save_live_snapshot(out_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    return _MANAGER.save_snapshot(out_dir=out_dir)


def get_vision_snapshot() -> Dict[str, Any]:
    return _MANAGER.snapshot()
