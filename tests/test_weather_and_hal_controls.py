#!/usr/bin/env python3
"""
tests/test_weather_and_hal_controls.py - TDD Suite for Weather Service & Double-Gated HAL Controls
==================================================================================================
Run:  python tests/test_weather_and_hal_controls.py
"""

from __future__ import annotations

import ast
import json
import math
import sys
import time
import unittest
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (
    ROOT,
    ROOT / "module_c",
    ROOT / "dashboard",
    ROOT / "dashboard" / "services",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import drone_hal as DH
import live_link_service as LLS
import weather_service as WS


class _RecordingTransport(DH.DroneTransport):
    """In-memory DroneTransport stub that records delegated HAL commands."""

    def __init__(self, *, heartbeat_ts: float, live_commands_armed: bool = False) -> None:
        super().__init__(live_commands_armed=live_commands_armed)
        self.heartbeat_ts = float(heartbeat_ts)
        self.calls: List[Tuple[str, Tuple[Any, ...]]] = []

    def latest_telemetry(self) -> DH.DroneTelemetry:
        return DH.DroneTelemetry(
            latitude=2.2001,
            longitude=102.2501,
            altitude_m=15.0,
            timestamp=self.heartbeat_ts,
            heartbeat_ts=self.heartbeat_ts,
            battery_pct=84.0,
            gps_fix_type=3,
            satellites_visible=11,
            armed=True,
            flight_mode="GUIDED",
            autopilot_type="ARDUPILOT",
            protocol="mavlink_v2",
            simulated=False,
        )

    def send_roi_location(self, lat: float, lon: float, alt_m: float = 0.0) -> Tuple[bool, str]:
        self.calls.append(("send_roi_location", (lat, lon, alt_m)))
        return True, f"ROI set ({lat:.6f}, {lon:.6f}, {alt_m:.1f}m)"

    def send_roi_none(self) -> Tuple[bool, str]:
        self.calls.append(("send_roi_none", ()))
        return True, "ROI cleared"

    def set_camera_mode(self, mode: str) -> Tuple[bool, str]:
        self.calls.append(("set_camera_mode", (mode,)))
        return True, f"Camera mode -> {mode}"

    def set_gps_global_origin(self, lat: float, lon: float, alt_m: float = 0.0) -> Tuple[bool, str]:
        self.calls.append(("set_gps_global_origin", (lat, lon, alt_m)))
        return True, f"Origin set ({lat:.6f}, {lon:.6f}, {alt_m:.1f}m)"


class TestWeatherService(unittest.TestCase):
    def setUp(self) -> None:
        if hasattr(WS, "clear_weather_cache"):
            WS.clear_weather_cache()

    def test_1_stdlib_purity_ast(self) -> None:
        src_path = ROOT / "dashboard" / "services" / "weather_service.py"
        self.assertTrue(src_path.is_file(), f"Missing {src_path}")
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        non_stdlib = imported - sys.stdlib_module_names
        self.assertEqual(non_stdlib, set(), f"Non-stdlib imports in weather_service.py: {non_stdlib}")

    def test_2_classify_flight_weather_thresholds(self) -> None:
        # GO cases (wind <= 8, gust <= 11, precip <= 0.0)
        for w, g, p in (
            (3.2, 5.1, 0.0),
            (8.0, 11.0, 0.0),
            (0.0, 0.0, 0.0),
            (4.5, None, None),
        ):
            status, reason = WS.classify_flight_weather(w, g, p)
            self.assertEqual(status, "GO", f"Expected GO for {(w, g, p)}, got {(status, reason)}")
            self.assertTrue(isinstance(reason, str) and len(reason) > 0)

        # CAUTION cases (wind 8..11 or gust 11..14 or light precip 0..0.2)
        for w, g, p in (
            (8.1, 10.0, 0.0),
            (9.5, 11.0, 0.0),
            (11.0, 14.0, 0.0),
            (6.0, 11.1, 0.0),
            (6.0, 14.0, 0.0),
            (3.0, 5.0, 0.1),
            (3.0, 5.0, 0.2),
        ):
            status, reason = WS.classify_flight_weather(w, g, p)
            self.assertEqual(status, "CAUTION", f"Expected CAUTION for {(w, g, p)}, got {(status, reason)}")
            self.assertTrue(isinstance(reason, str) and len(reason) > 0)

        # NO-GO cases (wind > 11 or gust > 14 or precip > 0.2)
        for w, g, p in (
            (11.1, 12.0, 0.0),
            (13.0, 14.0, 0.0),
            (7.0, 14.1, 0.0),
            (2.0, 4.0, 0.21),
            (2.0, 4.0, 1.2),
        ):
            status, reason = WS.classify_flight_weather(w, g, p)
            self.assertEqual(status, "NO-GO", f"Expected NO-GO for {(w, g, p)}, got {(status, reason)}")
            self.assertTrue(isinstance(reason, str) and len(reason) > 0)

        # OFFLINE cases (all None or non-finite)
        status, reason = WS.classify_flight_weather(None, None, None)
        self.assertEqual(status, "OFFLINE")
        self.assertTrue(len(reason) > 0)

        status_nan, _ = WS.classify_flight_weather(math.nan, None, None)
        self.assertEqual(status_nan, "OFFLINE")

    def test_3_fetch_site_weather_parse_and_ttl_cache(self) -> None:
        calls: List[Tuple[str, float]] = []

        def fake_getter(url: str, timeout_s: float) -> bytes:
            calls.append((url, timeout_s))
            payload = {
                "latitude": 2.20,
                "longitude": 102.25,
                "current": {
                    "temperature_2m": 31.4,
                    "precipitation": 0.0,
                    "cloud_cover": 22,
                    "wind_speed_10m": 3.2,
                    "wind_gusts_10m": 5.4,
                    "shortwave_radiation": 810.5,
                },
            }
            return json.dumps(payload).encode("utf-8")

        res1 = WS.fetch_site_weather(2.2012, 102.2512, timeout_s=2.0, ttl_s=600.0, http_getter=fake_getter)
        self.assertEqual(len(calls), 1)
        self.assertIn("https://api.open-meteo.com/v1/forecast", calls[0][0])
        self.assertIn("wind_speed_unit=ms", calls[0][0])
        self.assertAlmostEqual(calls[0][1], 2.0)

        expected_keys = {
            "ok",
            "status",
            "reason",
            "wind_speed_mps",
            "wind_gust_mps",
            "precipitation_mm",
            "cloud_cover_pct",
            "shortwave_radiation_wm2",
            "temperature_c",
            "fetched_at",
            "cached",
            "source",
        }
        self.assertTrue(expected_keys.issubset(res1.keys()), f"Missing keys: {expected_keys - set(res1.keys())}")
        self.assertTrue(res1["ok"])
        self.assertEqual(res1["status"], "GO")
        self.assertEqual(res1["source"], "open-meteo")
        self.assertFalse(res1["cached"])
        self.assertAlmostEqual(res1["wind_speed_mps"], 3.2)
        self.assertAlmostEqual(res1["wind_gust_mps"], 5.4)
        self.assertAlmostEqual(res1["precipitation_mm"], 0.0)
        self.assertAlmostEqual(res1["cloud_cover_pct"], 22.0)
        self.assertAlmostEqual(res1["shortwave_radiation_wm2"], 810.5)
        self.assertAlmostEqual(res1["temperature_c"], 31.4)
        self.assertGreater(res1["fetched_at"], 0.0)

        # Second call within TTL must hit cache without calling http_getter
        res2 = WS.fetch_site_weather(2.2012, 102.2512, timeout_s=2.0, ttl_s=600.0, http_getter=fake_getter)
        self.assertEqual(len(calls), 1, "Expected TTL cache hit")
        self.assertTrue(res2["ok"])
        self.assertTrue(res2["cached"])
        self.assertEqual(res2["status"], "GO")
        self.assertEqual(res2["fetched_at"], res1["fetched_at"])

        # force_refresh=True must bypass cache
        res3 = WS.fetch_site_weather(
            2.2012, 102.2512, timeout_s=2.0, ttl_s=600.0, force_refresh=True, http_getter=fake_getter
        )
        self.assertEqual(len(calls), 2, "Expected force_refresh to bypass cache")
        self.assertFalse(res3["cached"])

    def test_4_fetch_site_weather_caution_and_nogo(self) -> None:
        def make_getter(wind: float, gust: float, precip: float):
            def _get(url: str, timeout_s: float) -> bytes:
                return json.dumps(
                    {
                        "current": {
                            "wind_speed_10m": wind,
                            "wind_gusts_10m": gust,
                            "precipitation": precip,
                            "cloud_cover": 60,
                            "shortwave_radiation": 420.0,
                            "temperature_2m": 29.0,
                        }
                    }
                ).encode("utf-8")

            return _get

        caution = WS.fetch_site_weather(2.21, 102.26, force_refresh=True, http_getter=make_getter(9.5, 11.0, 0.0))
        self.assertTrue(caution["ok"])
        self.assertEqual(caution["status"], "CAUTION")

        nogo_rain = WS.fetch_site_weather(2.22, 102.27, force_refresh=True, http_getter=make_getter(3.0, 5.0, 1.2))
        self.assertTrue(nogo_rain["ok"])
        self.assertEqual(nogo_rain["status"], "NO-GO")

        nogo_wind = WS.fetch_site_weather(2.23, 102.28, force_refresh=True, http_getter=make_getter(13.0, 15.0, 0.0))
        self.assertTrue(nogo_wind["ok"])
        self.assertEqual(nogo_wind["status"], "NO-GO")

    def test_5_fetch_site_weather_offline_degradation(self) -> None:
        def raise_url_err(url: str, timeout_s: float) -> bytes:
            raise urllib.error.URLError("venue wifi down")

        def raise_timeout(url: str, timeout_s: float) -> bytes:
            raise TimeoutError("open-meteo timed out")

        def return_bad_json(url: str, timeout_s: float) -> bytes:
            return b"{corrupt json"

        def return_empty_obj(url: str, timeout_s: float) -> bytes:
            return b'{"unrelated": 123}'

        for getter in (raise_url_err, raise_timeout, return_bad_json, return_empty_obj):
            res = WS.fetch_site_weather(2.24, 102.29, force_refresh=True, http_getter=getter)
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "OFFLINE")
            self.assertEqual(res["source"], "open-meteo")
            self.assertFalse(res["cached"])
            self.assertIsNone(res["wind_speed_mps"])
            self.assertTrue(len(res["reason"]) > 0)

        # Invalid lat/lon degrades gracefully without raising
        bad_coord = WS.fetch_site_weather(95.0, 102.25, force_refresh=True, http_getter=raise_url_err)
        self.assertFalse(bad_coord["ok"])
        self.assertEqual(bad_coord["status"], "OFFLINE")


class TestHalDoubleSafetyGateAndChecklist(unittest.TestCase):
    def setUp(self) -> None:
        LLS.disconnect_live_link()

    def tearDown(self) -> None:
        LLS.disconnect_live_link()

    def _attach_stub(self, transport: _RecordingTransport, *, armed: bool) -> None:
        with LLS._MANAGER._lock:
            LLS._MANAGER._transport = transport
            LLS._MANAGER._protocol = "mavlink_v2"
            LLS._MANAGER._endpoint = "udp:127.0.0.1:14550"
            LLS._MANAGER._live_commands_armed = bool(armed)
            transport.live_commands_armed = bool(armed)

    def _call_all_four(self) -> List[Tuple[bool, str]]:
        return [
            LLS.send_live_roi_location(2.2015, 102.2515, 4.0),
            LLS.send_live_roi_none(),
            LLS.set_live_camera_mode("NADIR"),
            LLS.set_live_gps_global_origin(2.2000, 102.2500, 12.5),
        ]

    def test_6_hal_wrappers_blocked_when_disconnected(self) -> None:
        for ok, msg in self._call_all_four():
            self.assertFalse(ok, f"Expected blocked when disconnected, got {(ok, msg)}")
            self.assertTrue(len(msg) > 0)

    def test_7_hal_wrappers_blocked_when_stale_or_link_lost(self) -> None:
        # STALE (heartbeat age ~6s > 3s fresh threshold) even if armed=True
        stale_tr = _RecordingTransport(heartbeat_ts=time.time() - 6.0, live_commands_armed=True)
        self._attach_stub(stale_tr, armed=True)
        self.assertEqual(LLS.get_live_snapshot()["link_state"], "STALE")
        for ok, msg in self._call_all_four():
            self.assertFalse(ok, f"Expected blocked on STALE link, got {(ok, msg)}")
        self.assertEqual(stale_tr.calls, [], "No transport command may fire on STALE link")

        # LINK_LOST (heartbeat age ~15s)
        lost_tr = _RecordingTransport(heartbeat_ts=time.time() - 15.0, live_commands_armed=True)
        self._attach_stub(lost_tr, armed=True)
        self.assertEqual(LLS.get_live_snapshot()["link_state"], "LINK_LOST")
        for ok, msg in self._call_all_four():
            self.assertFalse(ok, f"Expected blocked on LINK_LOST, got {(ok, msg)}")
        self.assertEqual(lost_tr.calls, [], "No transport command may fire on LINK_LOST")

    def test_8_hal_wrappers_blocked_when_unarmed(self) -> None:
        live_tr = _RecordingTransport(heartbeat_ts=time.time() - 0.2, live_commands_armed=False)
        self._attach_stub(live_tr, armed=False)
        self.assertEqual(LLS.get_live_snapshot()["link_state"], "LIVE")
        for ok, msg in self._call_all_four():
            self.assertFalse(ok, f"Expected blocked when live_commands_armed=False, got {(ok, msg)}")
        self.assertEqual(live_tr.calls, [], "No transport command may fire when unarmed")

    def test_9_hal_wrappers_delegate_when_live_and_armed(self) -> None:
        live_tr = _RecordingTransport(heartbeat_ts=time.time() - 0.1, live_commands_armed=True)
        self._attach_stub(live_tr, armed=True)
        self.assertEqual(LLS.get_live_snapshot()["link_state"], "LIVE")

        ok1, _ = LLS.send_live_roi_location(2.2015, 102.2515, 4.0)
        ok2, _ = LLS.send_live_roi_none()
        ok3, _ = LLS.set_live_camera_mode("NADIR")
        ok4, _ = LLS.set_live_camera_mode("FORWARD")  # UI alias maps to FRONT
        ok5, _ = LLS.set_live_gps_global_origin(2.2000, 102.2500, 12.5)

        self.assertTrue(all((ok1, ok2, ok3, ok4, ok5)))
        self.assertEqual(
            live_tr.calls,
            [
                ("send_roi_location", (2.2015, 102.2515, 4.0)),
                ("send_roi_none", ()),
                ("set_camera_mode", ("NADIR",)),
                ("set_camera_mode", ("FRONT",)),
                ("set_gps_global_origin", (2.2000, 102.2500, 12.5)),
            ],
        )

        # Invalid mode & invalid WGS84 coords are rejected even when LIVE + armed
        bad_mode_ok, _ = LLS.set_live_camera_mode("INVALID_MODE")
        self.assertFalse(bad_mode_ok)
        bad_roi_ok, _ = LLS.send_live_roi_location(99.0, 102.25, 0.0)
        self.assertFalse(bad_roi_ok)
        bad_orig_ok, _ = LLS.set_live_gps_global_origin(2.20, 200.0, 0.0)
        self.assertFalse(bad_orig_ok)

    def test_10_preflight_checklist_go_caution_nogo(self) -> None:
        healthy_snap: Dict[str, Any] = {
            "link_state": "LIVE",
            "heartbeat_age_s": 0.4,
            "has_gps_fix": True,
            "telemetry": {
                "battery_pct": 85.0,
                "satellites_visible": 12,
                "gps_fix_type": 3,
            },
        }
        go_weather = {"ok": True, "status": "GO", "reason": "Nominal wind 3.2 m/s"}
        caution_weather = {"ok": True, "status": "CAUTION", "reason": "Elevated wind 9.5 m/s"}
        nogo_weather = {"ok": True, "status": "NO-GO", "reason": "Precipitation 1.2 mm/h"}
        offline_weather = {"ok": False, "status": "OFFLINE", "reason": "Open-Meteo unreachable"}

        def _assert_schema(chk: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
            self.assertIn(chk["overall"], ("GO", "CAUTION", "NO-GO"))
            self.assertIsInstance(chk["items"], list)
            self.assertEqual(len(chk["items"]), 5)
            by_name: Dict[str, Dict[str, Any]] = {}
            for item in chk["items"]:
                self.assertIn("name", item)
                self.assertIn(item["status"], ("PASS", "WARN", "FAIL", "OFFLINE"))
                self.assertTrue(isinstance(item["detail"], str) and len(item["detail"]) > 0)
                by_name[item["name"].lower()] = item
            return by_name

        # 1. All green -> GO
        res_go = LLS.build_preflight_checklist(healthy_snap, go_weather, restricted_ok=True, indoor_bench=False)
        items_go = _assert_schema(res_go)
        self.assertEqual(res_go["overall"], "GO")
        self.assertTrue(all(it["status"] == "PASS" for it in items_go.values()))

        # 2. Offline weather -> CAUTION
        res_wx_off = LLS.build_preflight_checklist(healthy_snap, offline_weather, restricted_ok=True, indoor_bench=False)
        _assert_schema(res_wx_off)
        self.assertEqual(res_wx_off["overall"], "CAUTION")

        res_wx_none = LLS.build_preflight_checklist(healthy_snap, None, restricted_ok=True, indoor_bench=False)
        _assert_schema(res_wx_none)
        self.assertEqual(res_wx_none["overall"], "CAUTION")

        # 3. Weather CAUTION -> CAUTION
        res_wx_caut = LLS.build_preflight_checklist(healthy_snap, caution_weather, restricted_ok=True, indoor_bench=False)
        _assert_schema(res_wx_caut)
        self.assertEqual(res_wx_caut["overall"], "CAUTION")

        # 4. Indoor 0-GPS bench mode -> CAUTION (not NO-GO, not outdoor GO)
        indoor_snap = {
            "link_state": "LIVE",
            "heartbeat_age_s": 0.3,
            "has_gps_fix": False,
            "telemetry": {"battery_pct": 85.0, "satellites_visible": 0, "gps_fix_type": 0},
        }
        res_indoor = LLS.build_preflight_checklist(indoor_snap, go_weather, restricted_ok=True, indoor_bench=True)
        _assert_schema(res_indoor)
        self.assertEqual(res_indoor["overall"], "CAUTION")

        # 5. Outdoor 0-GPS -> NO-GO
        res_nogps = LLS.build_preflight_checklist(indoor_snap, go_weather, restricted_ok=True, indoor_bench=False)
        _assert_schema(res_nogps)
        self.assertEqual(res_nogps["overall"], "NO-GO")

        # 6. Battery < 30% -> CAUTION; Battery < 20% -> NO-GO
        warn_batt_snap = {
            "link_state": "LIVE",
            "heartbeat_age_s": 0.4,
            "has_gps_fix": True,
            "telemetry": {"battery_pct": 25.0, "satellites_visible": 10, "gps_fix_type": 3},
        }
        res_batt_warn = LLS.build_preflight_checklist(warn_batt_snap, go_weather, restricted_ok=True, indoor_bench=False)
        _assert_schema(res_batt_warn)
        self.assertEqual(res_batt_warn["overall"], "CAUTION")

        crit_batt_snap = {
            "link_state": "LIVE",
            "heartbeat_age_s": 0.4,
            "has_gps_fix": True,
            "telemetry": {"battery_pct": 18.0, "satellites_visible": 10, "gps_fix_type": 3},
        }
        res_batt_fail = LLS.build_preflight_checklist(crit_batt_snap, go_weather, restricted_ok=True, indoor_bench=False)
        _assert_schema(res_batt_fail)
        self.assertEqual(res_batt_fail["overall"], "NO-GO")

        # 7. Restricted zone violation -> NO-GO
        res_rz = LLS.build_preflight_checklist(healthy_snap, go_weather, restricted_ok=False, indoor_bench=False)
        _assert_schema(res_rz)
        self.assertEqual(res_rz["overall"], "NO-GO")

        # 8. Weather NO-GO -> NO-GO
        res_wx_nogo = LLS.build_preflight_checklist(healthy_snap, nogo_weather, restricted_ok=True, indoor_bench=False)
        _assert_schema(res_wx_nogo)
        self.assertEqual(res_wx_nogo["overall"], "NO-GO")


if __name__ == "__main__":
    unittest.main(verbosity=2)
