#!/usr/bin/env python3
"""
tests/test_gcs_rest_api.py - Unit & Ephemeral-Port Integration Tests for Local GCS REST API
===========================================================================================
Run:  python tests/test_gcs_rest_api.py
"""

from __future__ import annotations

import ast
import io
import json
import os
import re
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import warnings
from contextlib import redirect_stderr
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
for _p in (
    ROOT,
    ROOT / "pipeline",
    ROOT / "dashboard" / "services",
    ROOT / "module_c",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import gcs_rest_api as API  # noqa: E402
import mission_db as MDB  # noqa: E402


ALLOWED_LOCAL_LAZY_MODULES = {
    "mission_db",
    "pipeline_adapter",
    "health_service",
    "live_link_service",
    "weather_service",
}

EXPECTED_OPENAPI_PATHS = {
    "/api/v1/health",
    "/api/v1/status",
    "/api/v1/telemetry",
    "/api/v1/weather",
    "/api/v1/live/frame.jpg",
    "/api/v1/live/detections",
    "/api/v1/missions",
    "/api/v1/missions/{id}",
    "/api/v1/findings",
    "/api/v1/findings/{id}",
    "/api/v1/work-orders",
    "/api/v1/work-orders/{id}",
    "/api/v1/openapi.json",
    "/api/v1/docs",
}

SAMPLE_GEOJSON: Dict[str, Any] = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "id": 1,
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [102.31904, 2.31370],
                        [102.31905, 2.31370],
                        [102.31905, 2.31371],
                        [102.31904, 2.31371],
                        [102.31904, 2.31370],
                    ]
                ],
            },
            "properties": {
                "catalog_id": 1,
                "label": "Panel #1",
                "track_id": 1,
                "a_panel_id_candidates": ["P001"],
                "object_kind": "panel",
                "class_id": 2,
                "class_name": "damaged",
                "panel_condition": "damaged",
                "severity": 3,
                "confidence": 0.91,
                "verification_state": "confirmed",
                "independent_views": 3,
                "hits": 3,
                "latitude": 2.313705,
                "longitude": 102.319045,
                "position_sigma_m": 0.42,
                "width_m": 1.1,
                "length_m": 1.7,
                "area_m2": 1.87,
                "first_frame": 0,
                "last_frame": 4,
            },
        },
        {
            "type": "Feature",
            "id": 2,
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [102.31906, 2.31370],
                        [102.31907, 2.31370],
                        [102.31907, 2.31371],
                        [102.31906, 2.31371],
                        [102.31906, 2.31370],
                    ]
                ],
            },
            "properties": {
                "catalog_id": 2,
                "label": "Panel #2",
                "track_id": 2,
                "a_panel_id_candidates": ["P002"],
                "object_kind": "panel",
                "class_id": 0,
                "class_name": "normal",
                "panel_condition": "normal",
                "severity": 0,
                "confidence": 0.96,
                "verification_state": "confirmed",
                "independent_views": 4,
                "hits": 4,
                "latitude": 2.313705,
                "longitude": 102.319065,
                "position_sigma_m": 0.35,
                "width_m": 1.1,
                "length_m": 1.7,
                "area_m2": 1.87,
                "first_frame": 0,
                "last_frame": 5,
            },
        },
    ],
}


def _http_request(
    url: str,
    *,
    method: str = "GET",
    body: Optional[bytes] = None,
    headers: Optional[Mapping[str, str]] = None,
    timeout: float = 5.0,
) -> Tuple[int, Dict[str, str], bytes]:
    req_headers = dict(headers or {})
    req = urllib.request.Request(url, data=body, method=method, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, hdrs, resp.read()
    except urllib.error.HTTPError as err:
        hdrs = {k.lower(): v for k, v in err.headers.items()}
        data = err.read()
        err.close()
        return err.code, hdrs, data


class _RunningTestServer:
    def __init__(
        self,
        *,
        out_dir: Path,
        db_path: Path,
        api_token: Optional[str] = None,
        cors_origin: Optional[str] = None,
    ) -> None:
        self.server = API.create_server(
            "127.0.0.1",
            0,
            out_dir=out_dir,
            db_path=db_path,
            api_token=api_token,
            cors_origin=cors_origin,
        )
        host, port = self.server.server_address[:2]
        self.base_url = f"http://{host}:{port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_RunningTestServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3.0)


class TestGcsRestApi(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)
        self.out_dir = self.tmp_dir / "outputs"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.tmp_dir / "test_mission_control.db"

        # Seed inventory & summary into isolated temp out_dir
        (self.out_dir / "module_b_inventory.geojson").write_text(
            json.dumps(SAMPLE_GEOJSON), encoding="utf-8"
        )
        (self.out_dir / "pipeline_summary.json").write_text(
            json.dumps({"mission_id": "M_TEST_01", "geojson_features": 2}), encoding="utf-8"
        )
        # Seed SQLite DB with a test mission (never touching repo outputs/)
        MDB.init_db(self.db_path)
        MDB.save_mission_record(
            "M_TEST_01",
            site_name="Melaka Exhibition Test Farm",
            drone_id="SCOUT_01",
            status="READY",
            aoi_polygon=[[2.3136, 102.3190], [2.3138, 102.3190], [2.3138, 102.3192], [2.3136, 102.3192]],
            restricted_zones=[],
            mission={"mission_id": "M_TEST_01", "altitude_m": 25.0},
            constraints={"min_altitude_m": 15.0},
            waypoints=[{"lat": 2.3137, "lon": 102.3190, "alt_m": 25.0}],
            metrics={"waypoint_count": 1, "estimated_duration_min": 4.2},
            actor="unit_test",
            event_note="Seeded test mission",
            db_path=self.db_path,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_1_ast_purity_stdlib_only(self) -> None:
        api_path = ROOT / "pipeline" / "gcs_rest_api.py"
        src = api_path.read_text(encoding="utf-8")
        tree = ast.parse(src)

        top_level_imports = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_level_imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level_imports.add(node.module.split(".")[0])

        non_stdlib_top = top_level_imports - sys.stdlib_module_names
        self.assertEqual(
            non_stdlib_top,
            set(),
            f"Top-level non-stdlib imports forbidden in pipeline/gcs_rest_api.py: {non_stdlib_top}",
        )

        all_imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                all_imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                all_imports.add(node.module.split(".")[0])

        allowed_all = sys.stdlib_module_names | ALLOWED_LOCAL_LAZY_MODULES
        disallowed = all_imports - allowed_all
        self.assertEqual(
            disallowed,
            set(),
            f"External/disallowed imports found in pipeline/gcs_rest_api.py: {disallowed}",
        )

    def test_2_build_openapi_spec(self) -> None:
        spec = API.build_openapi_spec(server_url="http://127.0.0.1:8000")
        self.assertEqual(spec.get("openapi"), "3.1.0")
        self.assertEqual(spec["servers"][0]["url"], "http://127.0.0.1:8000")
        self.assertTrue(EXPECTED_OPENAPI_PATHS.issubset(set(spec.get("paths", {}).keys())))
        self.assertIn("patch", spec["paths"]["/api/v1/work-orders/{id}"])
        self.assertIn("BearerAuth", spec.get("components", {}).get("securitySchemes", {}))

    def test_3_read_endpoints_and_cors(self) -> None:
        with _RunningTestServer(
            out_dir=self.out_dir,
            db_path=self.db_path,
            cors_origin="http://localhost:8501",
        ) as srv:
            # GET /api/v1/health
            code, hdrs, raw = _http_request(f"{srv.base_url}/api/v1/health")
            self.assertEqual(code, 200)
            self.assertEqual(hdrs.get("access-control-allow-origin"), "http://localhost:8501")
            health = json.loads(raw.decode("utf-8"))
            self.assertTrue(health["database"]["ok"])
            self.assertIn("status", health)

            # GET /api/v1/status
            code, _, raw = _http_request(f"{srv.base_url}/api/v1/status")
            self.assertEqual(code, 200)
            status = json.loads(raw.decode("utf-8"))
            self.assertEqual(status["inventory"]["total_findings"], 2)
            self.assertTrue(status["database"]["ok"])

            # GET /api/v1/telemetry
            code, _, raw = _http_request(f"{srv.base_url}/api/v1/telemetry")
            self.assertEqual(code, 200)
            tel = json.loads(raw.decode("utf-8"))
            self.assertIn("link_state", tel)
            self.assertIn("has_gps_fix", tel)

            # OPTIONS CORS preflight -> 204
            code, hdrs, _ = _http_request(f"{srv.base_url}/api/v1/work-orders/1", method="OPTIONS")
            self.assertEqual(code, 204)
            self.assertEqual(hdrs.get("access-control-allow-origin"), "http://localhost:8501")
            self.assertIn("PATCH", hdrs.get("access-control-allow-methods", ""))

            # GET /api/v1/weather (gracefully offline when weather_service missing)
            with mock.patch.dict(sys.modules, {"weather_service": None}):
                code, _, raw = _http_request(f"{srv.base_url}/api/v1/weather?lat=2.31&lon=102.31")
            self.assertEqual(code, 200)
            wx = json.loads(raw.decode("utf-8"))
            self.assertEqual(wx["status"], "OFFLINE")
            self.assertFalse(wx["ok"])

            # GET /api/v1/weather (with stubbed weather_service returning GO)
            fake_ws = mock.MagicMock()
            fake_ws.fetch_site_weather.return_value = {
                "ok": True,
                "status": "GO",
                "reason": "Flight weather nominal (wind 3.1 m/s).",
                "wind_speed_mps": 3.1,
                "wind_gust_mps": 4.8,
                "precipitation_mm": 0.0,
                "source": "open-meteo",
            }
            with mock.patch.dict(sys.modules, {"weather_service": fake_ws}):
                code, _, raw = _http_request(f"{srv.base_url}/api/v1/weather?lat=2.31&lon=102.31")
            self.assertEqual(code, 200)
            wx_ok = json.loads(raw.decode("utf-8"))
            self.assertTrue(wx_ok["ok"])
            self.assertEqual(wx_ok["status"], "GO")
            self.assertAlmostEqual(wx_ok["wind_speed_mps"], 3.1)

            # Invalid weather coordinates -> 400
            code, _, _ = _http_request(f"{srv.base_url}/api/v1/weather?lat=999&lon=102.31")
            self.assertEqual(code, 400)

            # GET /api/v1/missions & /api/v1/missions/{id}
            code, _, raw = _http_request(f"{srv.base_url}/api/v1/missions")
            self.assertEqual(code, 200)
            missions_resp = json.loads(raw.decode("utf-8"))
            self.assertGreaterEqual(missions_resp["count"], 1)
            ids = [m["mission_id"] for m in missions_resp["missions"]]
            self.assertIn("M_TEST_01", ids)

            code, _, raw = _http_request(f"{srv.base_url}/api/v1/missions/M_TEST_01")
            self.assertEqual(code, 200)
            m_detail = json.loads(raw.decode("utf-8"))
            self.assertEqual(m_detail["mission_id"], "M_TEST_01")
            self.assertIn("events", m_detail)

            code, _, _ = _http_request(f"{srv.base_url}/api/v1/missions/NONEXISTENT_999")
            self.assertEqual(code, 404)

            # GET /api/v1/findings & /api/v1/findings/{id}
            code, _, raw = _http_request(f"{srv.base_url}/api/v1/findings")
            self.assertEqual(code, 200)
            findings_resp = json.loads(raw.decode("utf-8"))
            self.assertEqual(findings_resp["count"], 2)

            code, _, raw = _http_request(f"{srv.base_url}/api/v1/findings?condition=damaged")
            self.assertEqual(code, 200)
            damaged_resp = json.loads(raw.decode("utf-8"))
            self.assertEqual(damaged_resp["count"], 1)
            self.assertEqual(str(damaged_resp["findings"][0]["catalog_id"]), "1")

            code, _, raw = _http_request(f"{srv.base_url}/api/v1/findings/1")
            self.assertEqual(code, 200)
            f1 = json.loads(raw.decode("utf-8"))
            self.assertEqual(str(f1["catalog_id"]), "1")
            self.assertEqual(f1["panel_condition"], "damaged")

            code, _, _ = _http_request(f"{srv.base_url}/api/v1/findings/999")
            self.assertEqual(code, 404)

            # GET /api/v1/work-orders
            code, _, raw = _http_request(f"{srv.base_url}/api/v1/work-orders")
            self.assertEqual(code, 200)
            wo_resp = json.loads(raw.decode("utf-8"))
            self.assertIn("work_orders", wo_resp)
            self.assertEqual(wo_resp["count"], 0)

    def test_4_live_frame_and_detections(self) -> None:
        with _RunningTestServer(out_dir=self.out_dir, db_path=self.db_path) as srv:
            # Absent -> 404
            code, _, _ = _http_request(f"{srv.base_url}/api/v1/live/frame.jpg")
            self.assertEqual(code, 404)
            code, _, _ = _http_request(f"{srv.base_url}/api/v1/live/detections")
            self.assertEqual(code, 404)

            # Write preview frame + detections
            fake_jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
            (self.out_dir / "latest_frame.jpg").write_bytes(fake_jpeg)
            det_payload = {
                "vision_mode": "direct_stage2_closeup",
                "frame_condition": "Damaged",
                "counts": {"Normal": 0, "Dirty or soiled": 0, "Damaged": 1, "Uncertain": 0},
                "detections": [{"raw_class": "Defective", "panel_condition": "Damaged", "confidence": 0.88}],
            }
            (self.out_dir / "latest_detections.json").write_text(json.dumps(det_payload), encoding="utf-8")

            # Present -> 200 + Cache-Control: no-store
            code, hdrs, raw = _http_request(f"{srv.base_url}/api/v1/live/frame.jpg")
            self.assertEqual(code, 200)
            self.assertTrue(hdrs.get("content-type", "").startswith("image/jpeg"))
            self.assertEqual(hdrs.get("cache-control"), "no-store")
            self.assertEqual(raw, fake_jpeg)

            code, hdrs, raw = _http_request(f"{srv.base_url}/api/v1/live/detections")
            self.assertEqual(code, 200)
            self.assertEqual(hdrs.get("cache-control"), "no-store")
            self.assertEqual(json.loads(raw.decode("utf-8"))["frame_condition"], "Damaged")

    def test_5_patch_work_order_persistence_and_validation(self) -> None:
        with _RunningTestServer(out_dir=self.out_dir, db_path=self.db_path) as srv:
            # Valid PATCH
            payload = {
                "mission_id": "M_TEST_01",
                "review_status": "Confirmed defect",
                "engineering_severity": "P1 — Critical (Safety / Outage)",
                "maintenance_action": "Module Replacement",
                "work_order_status": "Open",
                "assigned_to": "Field Team A",
                "due_date": "2027-01-06",
                "notes": "Hotspot fracture verified on close-up",
            }
            code, _, raw = _http_request(
                f"{srv.base_url}/api/v1/work-orders/1",
                method="PATCH",
                body=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(code, 200, raw.decode("utf-8", errors="replace"))
            updated = json.loads(raw.decode("utf-8"))["work_order"]
            self.assertEqual(updated["catalog_id"], "1")
            self.assertEqual(updated["work_order_status"], "Open")
            self.assertEqual(updated["engineering_severity"], "P1 — Critical (Safety / Outage)")

            # Persists across GET /api/v1/work-orders and direct SQLite query
            code, _, raw = _http_request(f"{srv.base_url}/api/v1/work-orders")
            self.assertEqual(code, 200)
            wo_list = json.loads(raw.decode("utf-8"))["work_orders"]
            self.assertEqual(len(wo_list), 1)
            self.assertEqual(wo_list[0]["assigned_to"], "Field Team A")

            db_reviews = MDB.get_finding_reviews(mission_id="M_TEST_01", db_path=self.db_path)
            self.assertIn("1", db_reviews)
            self.assertEqual(db_reviews["1"]["work_order_status"], "Open")

            # Partial PATCH preserves prior fields
            code, _, raw = _http_request(
                f"{srv.base_url}/api/v1/work-orders/1",
                method="PATCH",
                body=json.dumps({"mission_id": "M_TEST_01", "work_order_status": "Scheduled"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(code, 200)
            patched = json.loads(raw.decode("utf-8"))["work_order"]
            self.assertEqual(patched["work_order_status"], "Scheduled")
            self.assertEqual(patched["assigned_to"], "Field Team A")
            self.assertEqual(patched["engineering_severity"], "P1 — Critical (Safety / Outage)")

            # Bad JSON -> 400
            code, _, _ = _http_request(
                f"{srv.base_url}/api/v1/work-orders/1",
                method="PATCH",
                body=b"{not-valid-json",
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(code, 400)

            # Unknown work_order_status -> 400
            code, _, _ = _http_request(
                f"{srv.base_url}/api/v1/work-orders/1",
                method="PATCH",
                body=json.dumps({"work_order_status": "InvalidState"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(code, 400)

            # Unknown engineering_severity -> 400
            code, _, _ = _http_request(
                f"{srv.base_url}/api/v1/work-orders/1",
                method="PATCH",
                body=json.dumps({"engineering_severity": "P99 — Unknown"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(code, 400)

            # Oversized payload (> 64 KB) -> 413
            oversized = json.dumps({"notes": "X" * 70_000}).encode("utf-8")
            self.assertGreater(len(oversized), 65_536)
            code, _, _ = _http_request(
                f"{srv.base_url}/api/v1/work-orders/1",
                method="PATCH",
                body=oversized,
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(code, 413)

    def test_6_bearer_token_enforcement(self) -> None:
        token = "exhibition-secret-token-2027"
        with _RunningTestServer(out_dir=self.out_dir, db_path=self.db_path, api_token=token) as srv:
            body = json.dumps({"work_order_status": "In Progress"}).encode("utf-8")

            # Missing Authorization header -> 401
            code, _, _ = _http_request(
                f"{srv.base_url}/api/v1/work-orders/2",
                method="PATCH",
                body=body,
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(code, 401)

            # Wrong Bearer token -> 401
            code, _, _ = _http_request(
                f"{srv.base_url}/api/v1/work-orders/2",
                method="PATCH",
                body=body,
                headers={"Content-Type": "application/json", "Authorization": "Bearer wrong-token"},
            )
            self.assertEqual(code, 401)

            # Valid Bearer token -> 200
            code, _, raw = _http_request(
                f"{srv.base_url}/api/v1/work-orders/2",
                method="PATCH",
                body=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
            )
            self.assertEqual(code, 200, raw.decode("utf-8", errors="replace"))
            self.assertEqual(json.loads(raw.decode("utf-8"))["work_order"]["work_order_status"], "In Progress")

    def test_7_openapi_and_offline_accessible_docs(self) -> None:
        with _RunningTestServer(out_dir=self.out_dir, db_path=self.db_path) as srv:
            # OpenAPI 3.1.0 JSON
            code, hdrs, raw = _http_request(f"{srv.base_url}/api/v1/openapi.json")
            self.assertEqual(code, 200)
            self.assertIn("application/json", hdrs.get("content-type", ""))
            spec = json.loads(raw.decode("utf-8"))
            self.assertEqual(spec["openapi"], "3.1.0")
            self.assertTrue(EXPECTED_OPENAPI_PATHS.issubset(set(spec["paths"].keys())))

            # Offline-safe accessible HTML explorer
            code, hdrs, raw = _http_request(f"{srv.base_url}/api/v1/docs")
            self.assertEqual(code, 200)
            self.assertEqual(hdrs.get("content-type"), "text/html; charset=utf-8")
            doc_html = raw.decode("utf-8")
            self.assertNotIn("https://", doc_html, "Docs explorer must be 100% offline-safe with zero https:// CDN links")
            self.assertIsNone(
                re.search(r"<(script|link)[^>]+(src|href)\s*=\s*['\"]https?://", doc_html, flags=re.IGNORECASE),
                "External script/CSS links are forbidden in /api/v1/docs",
            )
            self.assertIn("<main", doc_html)
            self.assertIn("<h1", doc_html)
            self.assertIn(":focus-visible", doc_html)
            self.assertIn("fetch(", doc_html)

    def test_8_cli_flags_and_lan_bind_security_guard(self) -> None:
        parser = API.build_parser()
        defaults = parser.parse_args([])
        self.assertEqual(defaults.host, "127.0.0.1")
        self.assertEqual(defaults.port, 8000)
        self.assertIsNone(defaults.token)
        self.assertIsNone(defaults.cors_origin)
        self.assertIsNone(defaults.out_dir)
        self.assertIsNone(defaults.db_path)
        self.assertFalse(defaults.allow_unauthenticated_lan)

        # Refuse non-localhost bind without token or --allow-unauthenticated-lan
        err_buf = io.StringIO()
        clean_env = {k: v for k, v in os.environ.items() if k != "SOLAR_SCOUT_API_TOKEN"}
        with mock.patch.dict(os.environ, clean_env, clear=True), redirect_stderr(err_buf):
            rc = API.main(["--host", "0.0.0.0", "--port", "8000"])
        self.assertNotEqual(rc, 0)
        self.assertIn("SOLAR_SCOUT_API_TOKEN", err_buf.getvalue())

        # Security helper allows localhost without token, LAN with token, and LAN with explicit override
        ok, _ = API.validate_bind_security("127.0.0.1", None, False)
        self.assertTrue(ok)
        ok, _ = API.validate_bind_security("0.0.0.0", None, False)
        self.assertFalse(ok)
        ok, _ = API.validate_bind_security("0.0.0.0", "my-token", False)
        self.assertTrue(ok)
        ok, _ = API.validate_bind_security("0.0.0.0", None, True)
        self.assertTrue(ok)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="unclosed database", category=ResourceWarning)
    unittest.main(verbosity=2)
