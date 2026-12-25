#!/usr/bin/env python3
"""
tests/test_edge_sync_live.py - TDD Suite for Task 2 (Companion Edge Live Preview & Pure-Stdlib HTTP)
====================================================================================================
Covers:
  1. AST purity check confirming `pipeline/gcs_sync_agent.py` imports ONLY Python 3.10+ stdlib.
  2. Live ephemeral-port ThreadingHTTPServer round-trip on `gcs_sync_agent`:
     - 404 JSON + Cache-Control: no-store before preview files exist
     - 200 image/jpeg + Cache-Control: no-store on GET /live/frame.jpg
     - 200 application/json; charset=utf-8 + Cache-Control: no-store on GET /live/detections.json
     - Read-only enforcement on /live/* (POST rejected, files untouched)
     - Existing /manifest.json, /files/*, and POST /mission unchanged
  3. `jetson_edge_runner.py` CLI parsing:
     - --save-preview, --preview-max-width (default 960),
       --vision-mode {cascade,direct_stage2} (default cascade), --indoor-preview
  4. `jetson_edge_runner.py` indoor 0-GPS preview execution with stubbed camera & engine:
     - Writes ONLY atomic `latest_frame.jpg` + `latest_detections.json`
     - Required JSON schema keys present
     - NEVER writes `module_b_inventory.geojson` or other Module B outputs
     - Full round-trip serving via `gcs_sync_agent`

Run: python tests/test_edge_sync_live.py
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "pipeline", ROOT / "module_a", ROOT / "module_b", ROOT / "module_c"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import gcs_sync_agent as sync_agent  # noqa: E402
import jetson_edge_runner as edge_runner  # noqa: E402


REQUIRED_DETECTION_KEYS = {
    "timestamp",
    "frame_id",
    "image_id",
    "vision_mode",
    "fps",
    "counts",
    "frame_condition",
    "detections",
    "source",
}


class _StubCapture:
    """In-memory BGR frame generator mimicking cv2.VideoCapture."""

    def __init__(self, frames: List[np.ndarray]) -> None:
        self._frames = list(frames)
        self._idx = 0
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802
        return not self.released

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx]
        self._idx += 1
        return True, frame.copy()

    def release(self) -> None:
        self.released = True


class _StubNoGpsTelemetry:
    """Simulates indoor companion telemetry with 0-GPS lock (latest_pose -> None)."""

    def __init__(self) -> None:
        self.closed = False

    def latest_pose(self) -> Optional[Dict[str, float]]:
        return None

    def close(self) -> None:
        self.closed = True


class _StubModuleAEngine:
    """Stub ModuleAInference supporting both cascade infer() and infer_direct_stage2()."""

    def __init__(self) -> None:
        self.device = "cpu"
        self.cascade_calls = 0
        self.direct_stage2_calls = 0

    def infer(
        self,
        image: Any,
        image_id: str = "image",
        conf: float = 0.25,
        condition_conf: float = 0.50,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        self.cascade_calls += 1
        h, w = image.shape[:2]
        return {
            "image_id": str(image_id),
            "image_size": [int(w), int(h)],
            "detections": [
                {
                    "panel_id": "P001",
                    "condition": "Dirty or soiled",
                    "status": "Classified",
                    "confidence": 0.84,
                    "bounding_box": [100, 120, 420, 360],
                    "model1_confidence": 0.91,
                    "condition_detail": "Dusty",
                    "crop_size": [320, 240],
                },
                {
                    "panel_id": "P002",
                    "condition": "Normal",
                    "status": "Classified",
                    "confidence": 0.93,
                    "bounding_box": [500, 140, 820, 380],
                    "model1_confidence": 0.95,
                    "condition_detail": "Non Defective",
                    "crop_size": [320, 240],
                },
            ],
        }

    def infer_direct_stage2(
        self,
        image: Any,
        *,
        image_id: Optional[str] = None,
        model2_conf: float = 0.10,
        condition_conf: float = 0.50,
        calibration: Optional[Dict[str, Any]] = None,
        stage2_imgsz: Optional[int] = None,
        emit_uncertain: bool = False,
    ) -> Dict[str, Any]:
        self.direct_stage2_calls += 1
        return {
            "image_id": str(image_id or "frame"),
            "vision_mode": "direct_stage2_closeup",
            "frame_condition": "Damaged",
            "counts": {
                "Normal": 1,
                "Dirty or soiled": 1,
                "Damaged": 1,
                "Uncertain": 0,
            },
            "detections": [
                {
                    "bbox_xyxy": [80, 90, 340, 300],
                    "raw_class": "Defective",
                    "panel_condition": "Damaged",
                    "confidence": 0.92,
                    "calibrated_confidence": 0.96,
                },
                {
                    "bbox_xyxy": [380, 110, 620, 310],
                    "raw_class": "Bird Drop",
                    "panel_condition": "Dirty or soiled",
                    "confidence": 0.81,
                    "calibrated_confidence": 0.88,
                },
                {
                    "bbox_xyxy": [680, 120, 960, 340],
                    "raw_class": "Non Defective",
                    "panel_condition": "Normal",
                    "confidence": 0.90,
                    "calibrated_confidence": 0.95,
                },
            ],
        }


def _http_request(
    url: str,
    *,
    method: str = "GET",
    data: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), hdrs, resp.read()
    except urllib.error.HTTPError as err:
        hdrs = {k.lower(): v for k, v in err.headers.items()}
        body = err.read()
        err.close()
        return int(err.code), hdrs, body


def test_1_gcs_sync_agent_stdlib_purity() -> None:
    print("[1/4] Checking pipeline/gcs_sync_agent.py AST purity (Python 3.10+ stdlib only)...")
    src_path = ROOT / "pipeline" / "gcs_sync_agent.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"Unexpected relative import in gcs_sync_agent.py: level={node.level}"
            if node.module:
                imported.add(node.module.split(".")[0])
    non_stdlib = imported - sys.stdlib_module_names
    assert not non_stdlib, f"Non-stdlib imports found in gcs_sync_agent.py: {sorted(non_stdlib)}"
    print(f"       PASS ({len(imported)} stdlib modules)")


def test_2_gcs_sync_agent_live_http_roundtrip() -> None:
    print("[2/4] Testing live ephemeral-port ThreadingHTTPServer round-trip on gcs_sync_agent...")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        serve_dir = Path(td)
        server = sync_agent.create_server(serve_dir, host="127.0.0.1", port=0, allow_mission_upload=True)
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            # 2a. Before preview exists -> 404 JSON + no-store
            code, hdrs, body = _http_request(f"{base}/live/frame.jpg")
            assert code == 404, f"Expected 404 before frame exists, got {code}"
            assert hdrs.get("cache-control") == "no-store"
            assert hdrs.get("content-type", "").startswith("application/json")
            assert "error" in json.loads(body.decode("utf-8"))

            code, hdrs, body = _http_request(f"{base}/live/detections.json")
            assert code == 404, f"Expected 404 before detections exist, got {code}"
            assert hdrs.get("cache-control") == "no-store"
            assert hdrs.get("content-type", "").startswith("application/json")
            assert "error" in json.loads(body.decode("utf-8"))

            # 2b. Write preview frame & detections -> 200 with exact headers
            fake_img = np.zeros((120, 160, 3), dtype=np.uint8)
            fake_img[:, :] = (40, 80, 120)
            ok, enc = cv2.imencode(".jpg", fake_img)
            assert ok
            jpeg_bytes = enc.tobytes()
            (serve_dir / "latest_frame.jpg").write_bytes(jpeg_bytes)

            det_payload = {
                "timestamp": 1735120000.125,
                "frame_id": 7,
                "image_id": "frame_000007",
                "vision_mode": "direct_stage2_closeup",
                "fps": 4.2,
                "counts": {"Normal": 1, "Dirty or soiled": 0, "Damaged": 1, "Uncertain": 0},
                "frame_condition": "Damaged",
                "detections": [{"bbox_xyxy": [10, 20, 80, 90], "panel_condition": "Damaged", "confidence": 0.91}],
                "source": "jetson_edge_runner (indoor_preview, 0-GPS)",
            }
            (serve_dir / "latest_detections.json").write_text(json.dumps(det_payload), encoding="utf-8")

            code, hdrs, body = _http_request(f"{base}/live/frame.jpg")
            assert code == 200, f"Expected 200 on /live/frame.jpg, got {code}"
            assert hdrs.get("content-type") == "image/jpeg"
            assert hdrs.get("cache-control") == "no-store"
            assert body == jpeg_bytes

            code, hdrs, body = _http_request(f"{base}/live/detections.json")
            assert code == 200, f"Expected 200 on /live/detections.json, got {code}"
            assert hdrs.get("content-type") == "application/json; charset=utf-8"
            assert hdrs.get("cache-control") == "no-store"
            assert json.loads(body.decode("utf-8")) == det_payload

            # 2c. /live/* strictly read-only
            for live_ep in ("/live/frame.jpg", "/live/detections.json"):
                code, hdrs, body = _http_request(
                    f"{base}{live_ep}",
                    method="POST",
                    data=b'{"tamper": true}',
                    headers={"Content-Type": "application/json"},
                )
                assert code == 405, f"POST {live_ep} must return 405 Method Not Allowed, got {code}"
                assert hdrs.get("allow") == "GET"
            assert (serve_dir / "latest_frame.jpg").read_bytes() == jpeg_bytes
            assert json.loads((serve_dir / "latest_detections.json").read_text(encoding="utf-8")) == det_payload

            # 2d. Existing /manifest.json, /files/*, POST /mission unchanged
            geo_sample = {"type": "FeatureCollection", "features": []}
            (serve_dir / "module_b_inventory.geojson").write_text(json.dumps(geo_sample), encoding="utf-8")
            (serve_dir / "telemetry_used.csv").write_text("timestamp,lat,lon\n1,2.2,102.2\n", encoding="utf-8")

            code, hdrs, body = _http_request(f"{base}/manifest.json")
            assert code == 200
            manifest = json.loads(body.decode("utf-8"))
            assert "module_b_inventory.geojson" in manifest["files"]
            assert "telemetry_used.csv" in manifest["files"]
            assert "latest_frame.jpg" not in manifest["files"]
            assert "latest_detections.json" not in manifest["files"]

            code, hdrs, body = _http_request(f"{base}/files/module_b_inventory.geojson")
            assert code == 200
            assert json.loads(body.decode("utf-8")) == geo_sample

            code, hdrs, body = _http_request(f"{base}/files/telemetry_used.csv")
            assert code == 200
            assert hdrs.get("content-type") == "text/csv; charset=utf-8"
            assert b"timestamp,lat,lon" in body

            code, _, _ = _http_request(f"{base}/files/latest_frame.jpg")
            assert code == 404, "latest_frame.jpg must NOT be exposed via /files/*"

            mission_bytes = json.dumps({"mission_id": "exhibition_m01", "waypoints": []}).encode("utf-8")
            code, hdrs, body = _http_request(
                f"{base}/mission",
                method="POST",
                data=mission_bytes,
                headers={"Content-Type": "application/json"},
            )
            assert code == 200, f"POST /mission failed: {code} {body}"
            resp_json = json.loads(body.decode("utf-8"))
            assert resp_json["status"] == "saved"
            assert resp_json["mission_id"] == "exhibition_m01"
            assert json.loads((serve_dir / "mission.json").read_text(encoding="utf-8"))["mission_id"] == "exhibition_m01"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3.0)
    print("       PASS")


def test_3_jetson_edge_runner_cli_parsing() -> None:
    print("[3/4] Testing jetson_edge_runner.py CLI parsing for live preview & indoor flags...")
    parser = edge_runner.build_parser()

    defaults = parser.parse_args([])
    assert defaults.save_preview is False
    assert defaults.preview_max_width == 960
    assert defaults.vision_mode == "cascade"
    assert defaults.indoor_preview is False

    custom = parser.parse_args(
        [
            "--save-preview",
            "--preview-max-width",
            "640",
            "--vision-mode",
            "direct_stage2",
            "--indoor-preview",
            "--max-frames",
            "5",
        ]
    )
    assert custom.save_preview is True
    assert custom.preview_max_width == 640
    assert custom.vision_mode == "direct_stage2"
    assert custom.indoor_preview is True
    assert custom.max_frames == 5

    try:
        parser.parse_args(["--vision-mode", "invalid_mode"])
        raise AssertionError("Expected SystemExit for invalid --vision-mode")
    except SystemExit as exc:
        assert exc.code != 0
    print("       PASS")


def test_4_indoor_preview_zero_gps_and_http_serve() -> None:
    print("[4/4] Testing jetson_edge_runner.py --indoor-preview --save-preview (0-GPS, atomic, no GeoJSON)...")
    frames = [np.full((720, 1280, 3), 60 + i * 20, dtype=np.uint8) for i in range(3)]

    # 4a. Direct Stage-2 mode with 0-GPS telemetry and missing mission file
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        out_dir = Path(td) / "indoor_direct"
        parser = edge_runner.build_parser()
        args = parser.parse_args(
            [
                "--mission",
                str(Path(td) / "does_not_exist_mission.json"),
                "--out",
                str(out_dir),
                "--save-preview",
                "--preview-max-width",
                "640",
                "--vision-mode",
                "direct_stage2",
                "--indoor-preview",
                "--fps",
                "60",
                "--max-frames",
                "3",
            ]
        )
        stub_eng = _StubModuleAEngine()
        stub_cap = _StubCapture(frames)
        stub_tel = _StubNoGpsTelemetry()

        rc = edge_runner.run_edge(args, engine_a=stub_eng, capture=stub_cap, telemetry_source=stub_tel)
        assert rc == 0
        assert stub_cap.released is True
        assert stub_eng.direct_stage2_calls == 3
        assert stub_eng.cascade_calls == 0

        written = {p.name for p in out_dir.iterdir()}
        assert written == {"latest_frame.jpg", "latest_detections.json"}, (
            f"Indoor preview must write ONLY latest_frame.jpg and latest_detections.json, found: {sorted(written)}"
        )
        assert not (out_dir / "module_b_inventory.geojson").exists()

        jpg_bytes = (out_dir / "latest_frame.jpg").read_bytes()
        assert jpg_bytes.startswith(b"\xff\xd8"), "latest_frame.jpg must be a valid JPEG"
        decoded = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.shape[1] <= 640

        det_json = json.loads((out_dir / "latest_detections.json").read_text(encoding="utf-8"))
        missing_keys = REQUIRED_DETECTION_KEYS - set(det_json.keys())
        assert not missing_keys, f"Missing keys in latest_detections.json: {sorted(missing_keys)}"
        assert det_json["frame_id"] == 2
        assert det_json["image_id"] == "frame_000002"
        assert "direct_stage2" in det_json["vision_mode"]
        assert det_json["fps"] > 0
        assert det_json["frame_condition"] == "Damaged"
        assert det_json["counts"] == {"Normal": 1, "Dirty or soiled": 1, "Damaged": 1, "Uncertain": 0}
        assert len(det_json["detections"]) == 3
        assert "indoor" in det_json["source"].lower() or "0-gps" in det_json["source"].lower()

        # Verify gcs_sync_agent serves the runner's generated files cleanly
        server = sync_agent.create_server(out_dir, host="127.0.0.1", port=0, allow_mission_upload=False)
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            code, hdrs, body = _http_request(f"{base}/live/frame.jpg")
            assert code == 200 and hdrs.get("content-type") == "image/jpeg" and body == jpg_bytes
            code, hdrs, body = _http_request(f"{base}/live/detections.json")
            assert code == 200 and json.loads(body.decode("utf-8")) == det_json
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3.0)

    # 4b. Cascade mode with --indoor-preview --save-preview
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        out_dir = Path(td) / "indoor_cascade"
        parser = edge_runner.build_parser()
        args = parser.parse_args(
            [
                "--out",
                str(out_dir),
                "--save-preview",
                "--vision-mode",
                "cascade",
                "--indoor-preview",
                "--fps",
                "60",
                "--max-frames",
                "2",
            ]
        )
        stub_eng = _StubModuleAEngine()
        stub_cap = _StubCapture(frames[:2])
        rc = edge_runner.run_edge(args, engine_a=stub_eng, capture=stub_cap)
        assert rc == 0
        assert stub_eng.cascade_calls == 2
        assert stub_eng.direct_stage2_calls == 0

        written = {p.name for p in out_dir.iterdir()}
        assert written == {"latest_frame.jpg", "latest_detections.json"}
        assert not (out_dir / "module_b_inventory.geojson").exists()

        det_json = json.loads((out_dir / "latest_detections.json").read_text(encoding="utf-8"))
        assert REQUIRED_DETECTION_KEYS <= set(det_json.keys())
        assert det_json["vision_mode"] == "cascade"
        assert det_json["frame_condition"] == "Dirty or soiled"
        assert det_json["counts"] == {"Normal": 1, "Dirty or soiled": 1, "Damaged": 0, "Uncertain": 0}
        assert len(det_json["detections"]) == 2
    print("       PASS")


def main() -> int:
    test_1_gcs_sync_agent_stdlib_purity()
    test_2_gcs_sync_agent_live_http_roundtrip()
    test_3_jetson_edge_runner_cli_parsing()
    test_4_indoor_preview_zero_gps_and_http_serve()
    print("\nALL EDGE-SYNC LIVE PREVIEW TESTS PASSED (4/4)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
