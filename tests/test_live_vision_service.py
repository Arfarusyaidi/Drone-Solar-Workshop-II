#!/usr/bin/env python3
"""
tests/test_live_vision_service.py - Unit & Lifecycle Tests for Live Vision Singleton
====================================================================================
Covers:
  1. Zero background threads on import/stop & CALIBRATION_PROFILES contract.
  2. companion_http polling (/live/frame.jpg + /live/detections.json), NO local YOLO,
     companion_reported_mode, and RECONNECTING recovery on HTTP failure.
  3. rtsp source CAP_PROP_BUFFERSIZE=1, live option & conservative_ood profile switching,
     and automatic reconnect on stream drop.
  4. usb source index parsing & CAP_PROP_BUFFERSIZE=1.
  5. demo_fallback (sample image folder, missing-folder synthetic BGR fallback, .mp4 loop).
  6. freeze_live_vision / unfreeze_live_vision, save_live_snapshot(tmp_dir), and clean thread join.

Run:  python tests/test_live_vision_service.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (
    ROOT,
    ROOT / "dashboard",
    ROOT / "dashboard" / "services",
    ROOT / "module_a",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import live_vision_service as LVS  # noqa: E402


REQUIRED_SNAPSHOT_KEYS = {
    "active",
    "status",
    "source_type",
    "source_label",
    "vision_mode",
    "companion_reported_mode",
    "calibration_profile",
    "tiled",
    "conf",
    "condition_conf",
    "frame_jpeg",
    "detections",
    "counts",
    "frame_condition",
    "fps",
    "latency_ms",
    "frame_age_s",
    "frozen",
    "last_error",
}


def _make_jpeg_bytes(color_bgr: Tuple[int, int, int] = (40, 120, 200), size: Tuple[int, int] = (160, 120)) -> bytes:
    img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    img[:, :] = color_bgr
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return bytes(buf.tobytes())


def _wait_until(predicate, timeout_s: float = 3.0, step_s: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step_s)
    return bool(predicate())


class _FakeCapture:
    """Deterministic OpenCV VideoCapture double for RTSP / USB / MP4 tests."""

    def __init__(
        self,
        *,
        fail_after: Optional[int] = None,
        eof_after: Optional[int] = None,
        open_ok: bool = True,
    ) -> None:
        self._open = open_ok
        self._fail_after = fail_after
        self._eof_after = eof_after
        self.read_count = 0
        self.set_calls: List[Tuple[int, float]] = []
        self.released = False

    def isOpened(self) -> bool:
        return self._open and not self.released

    def set(self, prop_id: int, value: float) -> bool:
        self.set_calls.append((int(prop_id), float(value)))
        if int(prop_id) == int(cv2.CAP_PROP_POS_FRAMES) and float(value) == 0.0:
            self.read_count = 0
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self.isOpened():
            return False, None
        if self._fail_after is not None and self.read_count >= self._fail_after:
            return False, None
        if self._eof_after is not None and self.read_count >= self._eof_after:
            return False, None
        idx = self.read_count
        self.read_count += 1
        frame = np.zeros((180, 240, 3), dtype=np.uint8)
        frame[:, :] = ((idx * 37) % 255, (idx * 73 + 40) % 255, (idx * 19 + 90) % 255)
        cv2.putText(frame, f"F{idx}", (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        return True, frame

    def release(self) -> None:
        self.released = True
        self._open = False


def test_1_initial_state_and_calibration_profiles() -> None:
    print("[1/6] Checking zero-thread initial state, snapshot schema & CALIBRATION_PROFILES...")
    LVS.stop_live_vision()

    assert getattr(LVS._MANAGER, "_thread", None) is None, "Worker thread must be None when stopped"
    live_threads = [t for t in threading.enumerate() if "live-vision" in t.name.lower()]
    assert not live_threads, f"Unexpected live vision threads running while stopped: {live_threads}"

    assert "calibrated_spdd3k" in LVS.CALIBRATION_PROFILES
    assert LVS.CALIBRATION_PROFILES["calibrated_spdd3k"] is None
    assert "conservative_ood" in LVS.CALIBRATION_PROFILES
    ood = LVS.CALIBRATION_PROFILES["conservative_ood"]
    assert ood["temperature"] == 1.0
    assert ood["class_thresholds"] == {
        "Normal": 0.50,
        "Dirty or soiled": 0.50,
        "Damaged": 0.50,
    }

    snap = LVS.get_vision_snapshot()
    missing = REQUIRED_SNAPSHOT_KEYS - set(snap.keys())
    assert not missing, f"Snapshot missing required keys: {missing}"
    assert snap["active"] is False
    assert snap["status"] == "OFFLINE"
    assert snap["frozen"] is False
    assert snap["frame_jpeg"] is None

    # Unsupported source_type returns ok=False and leaves zero threads running
    bad = LVS.start_live_vision("invalid_source_xyz")
    assert bad["ok"] is False
    assert getattr(LVS._MANAGER, "_thread", None) is None
    assert LVS.get_vision_snapshot()["status"] == "OFFLINE"
    print("       PASS")


def test_2_companion_http_live_and_reconnect_without_local_yolo() -> None:
    print("[2/6] Checking companion_http polling, no local YOLO, & RECONNECTING recovery...")
    LVS.stop_live_vision()
    jpeg_bytes = _make_jpeg_bytes((20, 80, 210))
    state = {"fail": False, "urls": []}
    yolo_calls: List[int] = []

    det_payload = {
        "timestamp": time.time(),
        "frame_id": 7,
        "image_id": "bench_007",
        "vision_mode": "direct_stage2_closeup",
        "frame_condition": "Damaged",
        "counts": {"Normal": 1, "Dirty or soiled": 0, "Damaged": 1, "Uncertain": 0},
        "detections": [
            {
                "bbox_xyxy": [10, 12, 90, 88],
                "raw_class": "Physical Damage",
                "panel_condition": "Damaged",
                "confidence": 0.88,
                "calibrated_confidence": 0.92,
            }
        ],
    }

    def fake_http_getter(url: str, timeout_s: float) -> bytes:
        state["urls"].append((url, timeout_s))
        if state["fail"]:
            raise ConnectionError("Simulated exhibition Wi-Fi drop")
        if url.endswith("/live/frame.jpg"):
            return jpeg_bytes
        if url.endswith("/live/detections.json"):
            return json.dumps(det_payload).encode("utf-8")
        raise ValueError(f"Unexpected URL polled: {url}")

    def forbidden_infer_fn(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        yolo_calls.append(1)
        raise AssertionError("Local YOLO infer_fn MUST NOT run in companion_http mode")

    orig_retry = LVS.COMPANION_RETRY_INTERVAL_S
    LVS.COMPANION_RETRY_INTERVAL_S = 0.05
    try:
        res = LVS.start_live_vision(
            "companion_http",
            "http://192.168.1.50:8765/",
            target_fps=20.0,
            http_getter=fake_http_getter,
            infer_fn=forbidden_infer_fn,
        )
        assert res["ok"] is True
        worker = LVS._MANAGER._thread
        assert worker is not None and worker.is_alive()

        assert _wait_until(lambda: LVS.get_vision_snapshot()["status"] == "LIVE", timeout_s=2.0), (
            f"Never reached LIVE: {LVS.get_vision_snapshot()}"
        )
        snap = LVS.get_vision_snapshot()
        assert snap["active"] is True
        assert snap["source_type"] == "companion_http"
        assert snap["companion_reported_mode"] == "direct_stage2_closeup"
        assert snap["frame_jpeg"] == jpeg_bytes
        assert snap["frame_condition"] == "Damaged"
        assert snap["counts"]["Damaged"] == 1
        assert len(snap["detections"]) == 1
        assert snap["last_error"] == ""
        assert len(yolo_calls) == 0, "Local YOLO was invoked during companion_http!"

        # Simulate Wi-Fi drop -> RECONNECTING without losing last frame or crashing
        state["fail"] = True
        assert _wait_until(
            lambda: LVS.get_vision_snapshot()["status"] in ("RECONNECTING", "STALE"),
            timeout_s=2.0,
        ), f"Did not enter RECONNECTING on HTTP failure: {LVS.get_vision_snapshot()}"
        drop_snap = LVS.get_vision_snapshot()
        assert drop_snap["status"] == "RECONNECTING"
        assert "Wi-Fi drop" in drop_snap["last_error"]
        assert drop_snap["frame_jpeg"] == jpeg_bytes

        # Recover Wi-Fi -> LIVE again
        state["fail"] = False
        assert _wait_until(lambda: LVS.get_vision_snapshot()["status"] == "LIVE", timeout_s=2.0)
        assert LVS.get_vision_snapshot()["last_error"] == ""
        assert len(yolo_calls) == 0

        # Verify STALE classification if frame age exceeds LIVE_FRAME_STALE_S
        with LVS._MANAGER._lock:
            LVS._MANAGER._last_frame_ts = time.time() - (LVS.LIVE_FRAME_STALE_S + 2.0)
        stale_snap = LVS.get_vision_snapshot()
        assert stale_snap["status"] in ("STALE", "LIVE")
        if stale_snap["frame_age_s"] and stale_snap["frame_age_s"] > LVS.LIVE_FRAME_STALE_S:
            assert stale_snap["status"] == "STALE"
    finally:
        LVS.COMPANION_RETRY_INTERVAL_S = orig_retry
        worker = LVS._MANAGER._thread
        LVS.stop_live_vision()
        if worker is not None:
            assert not worker.is_alive(), "companion_http worker thread stayed alive after stop"
    print("       PASS")


def test_3_rtsp_buffersize_1_modes_calibration_and_reconnect() -> None:
    print("[3/6] Checking rtsp BUFFERSIZE=1, calibration profile switch & reconnect...")
    LVS.stop_live_vision()
    captures: List[_FakeCapture] = []
    infer_log: List[Dict[str, Any]] = []

    def fake_capture_factory(src: Any) -> _FakeCapture:
        # First capture drops after 3 frames; subsequent captures stay healthy
        cap = _FakeCapture(fail_after=3 if len(captures) == 0 else None)
        captures.append(cap)
        return cap

    def fake_infer_fn(
        frame_bgr: np.ndarray,
        *,
        vision_mode: str,
        tiled: bool,
        conf: float,
        condition_conf: float,
        calibration: Optional[Dict[str, Any]],
        calibration_profile: str,
    ) -> Dict[str, Any]:
        infer_log.append(
            {
                "vision_mode": vision_mode,
                "tiled": tiled,
                "conf": conf,
                "condition_conf": condition_conf,
                "calibration": calibration,
                "calibration_profile": calibration_profile,
                "shape": frame_bgr.shape,
            }
        )
        return {
            "image_id": "rtsp_frame",
            "vision_mode": vision_mode,
            "frame_condition": "Dirty or soiled",
            "counts": {"Normal": 0, "Dirty or soiled": 1, "Damaged": 0, "Uncertain": 0},
            "detections": [
                {
                    "bbox_xyxy": [20, 20, 120, 110],
                    "raw_class": "Dusty",
                    "panel_condition": "Dirty or soiled",
                    "confidence": 0.77,
                    "calibrated_confidence": 0.77,
                }
            ],
        }

    orig_rtsp_delay = LVS.RTSP_RECONNECT_INTERVAL_S
    LVS.RTSP_RECONNECT_INTERVAL_S = 0.08
    try:
        res = LVS.start_live_vision(
            "rtsp",
            "rtsp://192.168.1.25:8554/solar",
            vision_mode="direct_stage2",
            calibration_profile="calibrated_spdd3k",
            target_fps=25.0,
            capture_factory=fake_capture_factory,
            infer_fn=fake_infer_fn,
        )
        assert res["ok"] is True
        worker = LVS._MANAGER._thread
        assert worker is not None

        assert _wait_until(lambda: len(infer_log) >= 1 and LVS.get_vision_snapshot()["status"] == "LIVE", timeout_s=2.0)
        assert len(captures) >= 1
        assert (int(cv2.CAP_PROP_BUFFERSIZE), 1.0) in captures[0].set_calls, (
            f"CAP_PROP_BUFFERSIZE=1 not set on RTSP capture: {captures[0].set_calls}"
        )
        assert infer_log[0]["vision_mode"] == "direct_stage2"
        assert infer_log[0]["calibration_profile"] == "calibrated_spdd3k"
        assert infer_log[0]["calibration"] is None

        # Wait for RTSP drop + reconnect (capture #2 created)
        assert _wait_until(lambda: len(captures) >= 2, timeout_s=2.5), "RTSP did not reconnect after stream drop"
        assert captures[0].released is True
        assert (int(cv2.CAP_PROP_BUFFERSIZE), 1.0) in captures[1].set_calls

        # Switch live options to cascade + tiled + conservative_ood
        before_n = len(infer_log)
        LVS.update_vision_options(
            vision_mode="cascade",
            tiled=True,
            conf=0.33,
            condition_conf=0.45,
            calibration_profile="conservative_ood",
        )
        assert _wait_until(
            lambda: any(
                e["calibration_profile"] == "conservative_ood" and e["vision_mode"] == "cascade"
                for e in infer_log[before_n:]
            ),
            timeout_s=2.0,
        )
        ood_entry = next(
            e for e in infer_log[before_n:] if e["calibration_profile"] == "conservative_ood"
        )
        assert ood_entry["tiled"] is True
        assert abs(ood_entry["conf"] - 0.33) < 1e-6
        assert abs(ood_entry["condition_conf"] - 0.45) < 1e-6
        assert ood_entry["calibration"] == LVS.CALIBRATION_PROFILES["conservative_ood"]

        snap = LVS.get_vision_snapshot()
        assert snap["calibration_profile"] == "conservative_ood"
        assert snap["vision_mode"] == "cascade"
        assert snap["tiled"] is True
        assert snap["frame_jpeg"] is not None and snap["frame_jpeg"].startswith(b"\xff\xd8")
    finally:
        LVS.RTSP_RECONNECT_INTERVAL_S = orig_rtsp_delay
        worker = LVS._MANAGER._thread
        LVS.stop_live_vision()
        if worker is not None:
            assert not worker.is_alive(), "RTSP worker thread stayed alive after stop"
    print("       PASS")


def test_4_usb_source_index_parsing_and_buffersize() -> None:
    print("[4/6] Checking usb source index parsing, BUFFERSIZE=1 & valid JPEG output...")
    LVS.stop_live_vision()
    received_sources: List[Any] = []
    caps: List[_FakeCapture] = []

    def usb_factory(src: Any) -> _FakeCapture:
        received_sources.append(src)
        c = _FakeCapture()
        caps.append(c)
        return c

    def stub_infer(frame_bgr: np.ndarray, **kwargs: Any) -> Dict[str, Any]:
        return {
            "image_id": "usb_0",
            "vision_mode": kwargs["vision_mode"],
            "frame_condition": "Normal",
            "counts": {"Normal": 1, "Dirty or soiled": 0, "Damaged": 0, "Uncertain": 0},
            "detections": [
                {
                    "bbox_xyxy": [5, 5, 100, 100],
                    "raw_class": "Non Defective",
                    "panel_condition": "Normal",
                    "confidence": 0.91,
                    "calibrated_confidence": 0.94,
                }
            ],
        }

    try:
        res = LVS.start_live_vision(
            "usb",
            "0",
            target_fps=20.0,
            capture_factory=usb_factory,
            infer_fn=stub_infer,
        )
        assert res["ok"] is True
        assert _wait_until(lambda: LVS.get_vision_snapshot()["status"] == "LIVE", timeout_s=2.0)
        assert received_sources and received_sources[0] == 0 and isinstance(received_sources[0], int)
        assert (int(cv2.CAP_PROP_BUFFERSIZE), 1.0) in caps[0].set_calls
        snap = LVS.get_vision_snapshot()
        assert snap["source_type"] == "usb"
        assert snap["frame_condition"] == "Normal"
        assert snap["frame_jpeg"] is not None and snap["frame_jpeg"].startswith(b"\xff\xd8")
    finally:
        worker = LVS._MANAGER._thread
        LVS.stop_live_vision()
        if worker is not None:
            assert not worker.is_alive(), "USB worker thread stayed alive after stop"
    print("       PASS")


def test_5_demo_fallback_images_synthetic_and_mp4() -> None:
    print("[5/6] Checking demo_fallback (image dir, synthetic BGR fallback & .mp4 loop)...")
    LVS.stop_live_vision()

    def simple_infer(frame_bgr: np.ndarray, **kwargs: Any) -> Dict[str, Any]:
        assert isinstance(frame_bgr, np.ndarray) and frame_bgr.ndim == 3 and frame_bgr.shape[2] == 3
        return {
            "image_id": "demo",
            "vision_mode": kwargs["vision_mode"],
            "frame_condition": "Normal",
            "counts": {"Normal": 1, "Dirty or soiled": 0, "Damaged": 0, "Uncertain": 0},
            "detections": [],
        }

    # 5A: Image directory cycling
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        img_dir = Path(td) / "samples"
        img_dir.mkdir(parents=True, exist_ok=True)
        for i, col in enumerate(((30, 80, 140), (140, 80, 30))):
            arr = np.full((120, 160, 3), col, dtype=np.uint8)
            cv2.imwrite(str(img_dir / f"panel_{i:02d}.jpg"), arr)

        try:
            res = LVS.start_live_vision(
                "demo_fallback",
                str(img_dir),
                target_fps=20.0,
                infer_fn=simple_infer,
            )
            assert res["ok"] is True
            assert _wait_until(lambda: LVS.get_vision_snapshot()["status"] == "LIVE", timeout_s=2.0)
            snap = LVS.get_vision_snapshot()
            assert snap["frame_jpeg"] is not None and snap["frame_jpeg"].startswith(b"\xff\xd8")
        finally:
            w = LVS._MANAGER._thread
            LVS.stop_live_vision()
            if w is not None:
                assert not w.is_alive()

    # 5B: Missing/empty folder -> deterministic synthetic BGR solar panel fallback
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        empty_dir = Path(td) / "no_images_here"
        empty_dir.mkdir(parents=True, exist_ok=True)
        try:
            res = LVS.start_live_vision(
                "demo_fallback",
                str(empty_dir),
                target_fps=20.0,
                infer_fn=simple_infer,
            )
            assert res["ok"] is True
            assert _wait_until(lambda: LVS.get_vision_snapshot()["status"] == "LIVE", timeout_s=2.0)
            snap = LVS.get_vision_snapshot()
            assert snap["frame_jpeg"] is not None and snap["frame_jpeg"].startswith(b"\xff\xd8")
            assert "synthetic" in snap["source_label"].lower()
        finally:
            w = LVS._MANAGER._thread
            LVS.stop_live_vision()
            if w is not None:
                assert not w.is_alive()

    # 5C: Local .mp4 video file rewind on EOF
    mp4_caps: List[_FakeCapture] = []
    frames_seen = {"n": 0}

    def mp4_factory(src: Any) -> _FakeCapture:
        c = _FakeCapture(eof_after=2)
        mp4_caps.append(c)
        return c

    def counting_infer(frame_bgr: np.ndarray, **kwargs: Any) -> Dict[str, Any]:
        frames_seen["n"] += 1
        return {"image_id": "mp4", "frame_condition": None, "counts": {}, "detections": []}

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        fake_mp4 = Path(td) / "demo_clip.mp4"
        fake_mp4.write_bytes(b"placeholder")
        try:
            res = LVS.start_live_vision(
                "demo_fallback",
                str(fake_mp4),
                target_fps=30.0,
                capture_factory=mp4_factory,
                infer_fn=counting_infer,
            )
            assert res["ok"] is True
            assert _wait_until(lambda: frames_seen["n"] >= 4, timeout_s=2.0), (
                f"Expected .mp4 loop rewind >=4 frames, saw {frames_seen['n']}"
            )
            assert mp4_caps and (int(cv2.CAP_PROP_POS_FRAMES), 0.0) in mp4_caps[0].set_calls
        finally:
            w = LVS._MANAGER._thread
            LVS.stop_live_vision()
            if w is not None:
                assert not w.is_alive()

    # 5D: Default empty source_value="" auto-discovers repo sample images (or synthetic fallback)
    try:
        res = LVS.start_live_vision(
            "demo_fallback",
            "",
            target_fps=20.0,
            infer_fn=simple_infer,
        )
        assert res["ok"] is True
        assert _wait_until(lambda: LVS.get_vision_snapshot()["status"] == "LIVE", timeout_s=2.0)
        snap = LVS.get_vision_snapshot()
        assert snap["frame_jpeg"] is not None and snap["frame_jpeg"].startswith(b"\xff\xd8")
    finally:
        w = LVS._MANAGER._thread
        LVS.stop_live_vision()
        if w is not None:
            assert not w.is_alive()
    print("       PASS")


def test_6_freeze_unfreeze_and_save_live_snapshot() -> None:
    print("[6/6] Checking freeze/unfreeze, save_live_snapshot(tmp_dir) & clean thread shutdown...")
    LVS.stop_live_vision()

    def dynamic_infer(frame_bgr: np.ndarray, **kwargs: Any) -> Dict[str, Any]:
        return {
            "image_id": "freeze_test",
            "vision_mode": kwargs["vision_mode"],
            "frame_condition": "Damaged",
            "counts": {"Normal": 0, "Dirty or soiled": 0, "Damaged": 1, "Uncertain": 0},
            "detections": [
                {
                    "bbox_xyxy": [15, 15, 110, 95],
                    "raw_class": "Defective",
                    "panel_condition": "Damaged",
                    "confidence": 0.85,
                    "calibrated_confidence": 0.85,
                }
            ],
        }

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        out_dir = Path(td) / "snaps"
        worker = None
        try:
            res = LVS.start_live_vision(
                "usb",
                0,
                target_fps=25.0,
                capture_factory=lambda src: _FakeCapture(),
                infer_fn=dynamic_infer,
            )
            assert res["ok"] is True
            worker = LVS._MANAGER._thread
            assert worker is not None

            assert _wait_until(lambda: LVS.get_vision_snapshot()["status"] == "LIVE", timeout_s=2.0)

            LVS.freeze_live_vision()
            frozen_snap = LVS.get_vision_snapshot()
            assert frozen_snap["frozen"] is True
            assert frozen_snap["status"] == "FROZEN"
            frozen_jpeg = frozen_snap["frame_jpeg"]
            assert frozen_jpeg is not None and frozen_jpeg.startswith(b"\xff\xd8")

            # Wait across several frame ticks and verify exact bytes stay frozen
            time.sleep(0.18)
            still_frozen = LVS.get_vision_snapshot()
            assert still_frozen["status"] == "FROZEN"
            assert still_frozen["frame_jpeg"] == frozen_jpeg

            # Save snapshot to temp dir
            saved = LVS.save_live_snapshot(out_dir=out_dir)
            assert saved["ok"] is True, f"save_live_snapshot failed: {saved}"
            jpg_path = Path(saved["frame_path"])
            json_path = Path(saved["detections_path"])
            assert jpg_path.is_file() and jpg_path.name.endswith("_frame.jpg")
            assert json_path.is_file() and json_path.name.endswith("_detections.json")
            assert jpg_path.read_bytes() == frozen_jpeg
            meta = json.loads(json_path.read_text(encoding="utf-8"))
            assert meta["frozen"] is True
            assert meta["frame_condition"] == "Damaged"
            assert meta["counts"]["Damaged"] == 1
            assert len(meta["detections"]) == 1

            # Unfreeze and verify stream resumes updating with new frame bytes
            LVS.unfreeze_live_vision()
            assert _wait_until(
                lambda: (
                    LVS.get_vision_snapshot()["frozen"] is False
                    and LVS.get_vision_snapshot()["status"] == "LIVE"
                    and LVS.get_vision_snapshot()["frame_jpeg"] != frozen_jpeg
                ),
                timeout_s=2.0,
            ), "Stream did not resume updating frames after unfreeze"
        finally:
            LVS.stop_live_vision()
            if worker is not None:
                assert not worker.is_alive(), "Worker thread still alive after stop_live_vision()"
            post_snap = LVS.get_vision_snapshot()
            assert post_snap["active"] is False
            assert post_snap["status"] == "OFFLINE"
            assert post_snap["frozen"] is False
    print("       PASS")


def main() -> int:
    tests = [
        test_1_initial_state_and_calibration_profiles,
        test_2_companion_http_live_and_reconnect_without_local_yolo,
        test_3_rtsp_buffersize_1_modes_calibration_and_reconnect,
        test_4_usb_source_index_parsing_and_buffersize,
        test_5_demo_fallback_images_synthetic_and_mp4,
        test_6_freeze_unfreeze_and_save_live_snapshot,
    ]
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)} LIVE VISION SERVICE TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
