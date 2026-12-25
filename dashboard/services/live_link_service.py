"""
live_link_service.py - Persistent Live Drone Link Singleton for GCS Dashboard
=============================================================================
Maintains a process-wide thread-safe `module_c/drone_hal.py` transport so
Streamlit reruns and page switches never drop or duplicate serial/UDP sockets.

Features
  - Auto-detects serial/USB/UART/SiK dongle ports on Linux/Jetson & Windows.
  - Records a bounded rolling live GPS track (`deque(maxlen=1500)`).
  - Enforces the double safety gate (`link_state == "LIVE"` AND `live_commands_armed=True`)
    for `upload_live_mission()`, `send_live_pause()`, `send_live_rth()`,
    `send_live_roi_location()`, `send_live_roi_none()`, `set_live_camera_mode()`,
    and `set_live_gps_global_origin()`.
  - Provides `build_preflight_checklist()` aggregating MAVLink, GPS/Indoor mode,
    battery, restricted zones, and weather status into GO / CAUTION / NO-GO.
  - Zero background threads or overhead when disconnected.
"""

from __future__ import annotations

import glob
import math
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
MOD_C_DIR = ROOT / "module_c"
if MOD_C_DIR.is_dir() and str(MOD_C_DIR) not in sys.path:
    sys.path.insert(0, str(MOD_C_DIR))

import drone_hal as DH  # noqa: E402


LIVE_HEARTBEAT_FRESH_S = 3.0
LIVE_HEARTBEAT_STALE_S = 10.0
MIN_TRACK_STEP_M = 0.15


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    rlat1, rlon1 = math.radians(lat1), math.radians(lon1)
    rlat2, rlon2 = math.radians(lat2), math.radians(lon2)
    dlat, dlon = rlat2 - rlat1, rlon2 - rlon1
    h = math.sin(dlat / 2.0) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2.0) ** 2
    return 2.0 * 6_371_000.0 * math.asin(min(1.0, math.sqrt(max(0.0, h))))


def classify_link_state(active: bool, last_heartbeat_ts: Any, *, now: Optional[float] = None) -> Tuple[str, Optional[float]]:
    """Classify MAVLink/HTTP heartbeat freshness into OFFLINE / AWAITING_HEARTBEAT / LIVE / STALE / LINK_LOST."""
    if not active:
        return "OFFLINE", None
    try:
        hb_ts = float(last_heartbeat_ts or 0.0)
    except Exception:
        hb_ts = 0.0
    if hb_ts <= 0.0:
        return "AWAITING_HEARTBEAT", None
    ref = time.time() if now is None else float(now)
    age_s = max(0.0, ref - hb_ts)
    if age_s <= LIVE_HEARTBEAT_FRESH_S:
        return "LIVE", round(age_s, 2)
    if age_s <= LIVE_HEARTBEAT_STALE_S:
        return "STALE", round(age_s, 2)
    return "LINK_LOST", round(age_s, 2)


class _LiveLinkManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._transport: Optional[DH.DroneTransport] = None
        self._protocol: str = "offline"
        self._endpoint: str = ""
        self._baud: int = 57600
        self._live_commands_armed: bool = False
        self._connected_since: float = 0.0
        self._last_error: str = ""
        self._track: Deque[Tuple[float, float, float, float]] = deque(maxlen=1500)  # (lon, lat, alt_m, ts_s)
        self._home_lonlat: Optional[Tuple[float, float]] = None
        self._distance_flown_m: float = 0.0

    def _close_locked(self) -> None:
        if self._transport is not None:
            try:
                self._transport.close()
            except Exception:
                pass
            self._transport = None
        self._protocol = "offline"
        self._endpoint = ""
        self._connected_since = 0.0
        self._track.clear()
        self._home_lonlat = None
        self._distance_flown_m = 0.0

    def clear_track(self) -> None:
        """Clear the live breadcrumb trail and flown distance without closing the active link."""
        with self._lock:
            self._track.clear()
            self._home_lonlat = None
            self._distance_flown_m = 0.0

    def connect(
        self,
        protocol: str,
        endpoint: str,
        *,
        baud: int = 57600,
        live_commands_armed: bool = False,
    ) -> Dict[str, Any]:
        proto = str(protocol or "").strip().lower()
        ep = str(endpoint or "").strip()
        if not ep or proto == "offline":
            self.disconnect()
            return {"ok": False, "detail": "Link set to offline."}

        with self._lock:
            self._close_locked()
            self._live_commands_armed = bool(live_commands_armed)
            try:
                if proto in ("mavlink", "mavlink_v2"):
                    tr: DH.DroneTransport = DH.MavlinkTransport(
                        ep, baud=int(baud), live_commands_armed=self._live_commands_armed, auto_start=True
                    )
                elif proto in ("http", "http_json"):
                    tr = DH.HttpTelemetryTransport(
                        ep, poll_interval_s=0.5, timeout_s=2.0, live_commands_armed=self._live_commands_armed, auto_start=True
                    )
                else:
                    self._last_error = f"Unsupported live link protocol: {protocol}"
                    return {"ok": False, "detail": self._last_error}
            except Exception as exc:
                self._last_error = f"Failed to open {proto} link on {ep}: {exc}"
                return {"ok": False, "detail": self._last_error}

            self._transport = tr
            self._protocol = proto
            self._endpoint = ep
            self._baud = int(baud)
            self._connected_since = time.time()
            self._last_error = ""
            return {"ok": True, "detail": f"Listening on {ep} ({proto}) — waiting for live drone heartbeat..."}

    def disconnect(self) -> None:
        with self._lock:
            self._close_locked()
            self._live_commands_armed = False
            self._last_error = ""

    def set_live_commands_armed(self, armed: bool) -> None:
        with self._lock:
            self._live_commands_armed = bool(armed)
            if self._transport is not None:
                self._transport.live_commands_armed = self._live_commands_armed

    def _link_state_locked(
        self,
        tr: Optional[DH.DroneTransport],
        tel: Optional[DH.DroneTelemetry] = None,
        summary: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[str, Optional[float]]:
        if tr is None:
            return "OFFLINE", None
        if tel is None:
            tel = tr.latest_telemetry()
        hb_ts = getattr(tel, "heartbeat_ts", 0.0)
        if hb_ts and float(hb_ts) > 0.0:
            return classify_link_state(True, hb_ts)
        if summary is None:
            summary = tel.to_summary_dict()
        hb_age = summary.get("heartbeat_age_s")
        if hb_age is not None:
            age_f = max(0.0, float(hb_age))
            if age_f <= LIVE_HEARTBEAT_FRESH_S:
                return "LIVE", round(age_f, 2)
            if age_f <= LIVE_HEARTBEAT_STALE_S:
                return "STALE", round(age_f, 2)
            return "LINK_LOST", round(age_f, 2)
        return classify_link_state(True, summary.get("last_heartbeat_ts") or summary.get("heartbeat_ts"))

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            tr = self._transport
            proto = self._protocol
            ep = self._endpoint
            baud = self._baud
            armed = self._live_commands_armed
            last_err = self._last_error
            if tr is None:
                return {
                    "active": False,
                    "connected": False,
                    "link_state": "OFFLINE",
                    "heartbeat_age_s": None,
                    "protocol": "offline",
                    "endpoint": "",
                    "baud": baud,
                    "live_commands_armed": False,
                    "has_gps_fix": False,
                    "telemetry": {},
                    "home_lonlat": None,
                    "home_latlon": None,
                    "track_lonlat": [],
                    "track_latlon": [],
                    "track_alt_m": [],
                    "distance_flown_m": 0.0,
                    "session_elapsed_s": 0.0,
                    "effective_agl_m": 0.0,
                    "proximity_obstacles": [],
                    "last_error": last_err,
                }

            now = time.time()
            tel = tr.latest_telemetry()
            summary = tel.to_summary_dict()
            link_state, hb_age_s = self._link_state_locked(tr, tel, summary)
            connected = bool(summary.get("connected", False)) or link_state == "LIVE"
            if link_state == "LINK_LOST":
                connected = False

            lat = summary.get("latitude")
            lon = summary.get("longitude")
            eff_agl = float(tel.effective_agl_m()) if hasattr(tel, "effective_agl_m") else float(summary.get("altitude_m") or 0.0)
            if not math.isfinite(eff_agl):
                eff_agl = 0.0
            has_gps = (
                lat is not None
                and lon is not None
                and math.isfinite(float(lat))
                and math.isfinite(float(lon))
                and (abs(float(lat)) > 1e-5 or abs(float(lon)) > 1e-5)
            )
            if link_state == "LIVE" and has_gps:
                f_lon, f_lat = float(lon), float(lat)
                if self._home_lonlat is None:
                    self._home_lonlat = (f_lon, f_lat)
                pt = (f_lon, f_lat, eff_agl, now)
                if not self._track:
                    self._track.append(pt)
                else:
                    prev_lon, prev_lat = self._track[-1][0], self._track[-1][1]
                    step_m = _haversine_m(prev_lat, prev_lon, f_lat, f_lon)
                    if step_m >= MIN_TRACK_STEP_M:
                        self._track.append(pt)
                        self._distance_flown_m += step_m

            elapsed_s = max(0.0, now - self._connected_since) if self._connected_since > 0.0 else 0.0
            return {
                "active": True,
                "connected": connected,
                "link_state": link_state,
                "heartbeat_age_s": hb_age_s,
                "protocol": proto,
                "endpoint": ep,
                "baud": baud,
                "live_commands_armed": armed,
                "has_gps_fix": has_gps,
                "telemetry": summary,
                "home_lonlat": [self._home_lonlat[0], self._home_lonlat[1]] if self._home_lonlat else None,
                "home_latlon": [self._home_lonlat[1], self._home_lonlat[0]] if self._home_lonlat else None,
                "track_lonlat": [[p[0], p[1]] for p in self._track],
                "track_latlon": [[p[1], p[0]] for p in self._track],
                "track_alt_m": [round(float(p[2]), 2) for p in self._track],
                "distance_flown_m": round(float(self._distance_flown_m), 1),
                "session_elapsed_s": round(float(elapsed_s), 1),
                "effective_agl_m": round(float(eff_agl), 2),
                "proximity_obstacles": tr.latest_proximity_obstacles() if hasattr(tr, "latest_proximity_obstacles") else [],
                "last_error": last_err,
            }

    def _require_live_armed_locked(self, action_label: str) -> Tuple[bool, str]:
        if self._transport is None:
            return False, "No live drone transport connected."
        state, age = self._link_state_locked(self._transport)
        if state != "LIVE":
            return (
                False,
                f"{action_label} blocked: link state is {state} (heartbeat age {age}s; requires LIVE <= {LIVE_HEARTBEAT_FRESH_S:.0f}s).",
            )
        if not self._live_commands_armed:
            return False, f"{action_label} blocked: live commands are not armed (Safety Override required)."
        self._transport.live_commands_armed = True
        return True, "ok"

    def send_pause(self) -> Tuple[bool, str]:
        with self._lock:
            ok, msg = self._require_live_armed_locked("Pause")
            if not ok or self._transport is None:
                return False, msg
            return self._transport.send_pause()

    def send_rth(self) -> Tuple[bool, str]:
        with self._lock:
            ok, msg = self._require_live_armed_locked("RTH")
            if not ok or self._transport is None:
                return False, msg
            return self._transport.send_rth()

    def upload_mission(self, waypoints: Sequence[Mapping[str, Any]]) -> Tuple[bool, str]:
        with self._lock:
            ok, msg = self._require_live_armed_locked("Mission upload")
            if not ok or self._transport is None:
                return False, msg
            return self._transport.upload_mission(waypoints)

    def send_roi_location(self, lat: float, lon: float, alt_m: float = 0.0) -> Tuple[bool, str]:
        with self._lock:
            ok, msg = self._require_live_armed_locked("ROI location")
            if not ok or self._transport is None:
                return False, msg
            try:
                lat_f, lon_f, alt_f = float(lat), float(lon), float(alt_m)
            except (TypeError, ValueError):
                return False, f"Invalid ROI coordinates: ({lat}, {lon}, {alt_m})."
            if not (
                math.isfinite(lat_f)
                and math.isfinite(lon_f)
                and math.isfinite(alt_f)
                and -90.0 <= lat_f <= 90.0
                and -180.0 <= lon_f <= 180.0
            ):
                return False, f"Invalid WGS84 ROI coordinates: ({lat_f}, {lon_f})."
            if not hasattr(self._transport, "send_roi_location"):
                return False, "Active transport does not support ROI location commands."
            return self._transport.send_roi_location(lat_f, lon_f, alt_f)

    def send_roi_none(self) -> Tuple[bool, str]:
        with self._lock:
            ok, msg = self._require_live_armed_locked("Clear ROI")
            if not ok or self._transport is None:
                return False, msg
            if not hasattr(self._transport, "send_roi_none"):
                return False, "Active transport does not support Clear ROI commands."
            return self._transport.send_roi_none()

    def set_camera_mode(self, mode: str) -> Tuple[bool, str]:
        with self._lock:
            ok, msg = self._require_live_armed_locked("Camera mode")
            if not ok or self._transport is None:
                return False, msg
            mode_u = str(mode or "").strip().upper()
            if mode_u == "FORWARD":
                mode_u = "FRONT"
            if mode_u not in ("FRONT", "NADIR"):
                return False, f"Unsupported camera mode '{mode}' (expected 'NADIR', 'FRONT', or 'FORWARD')."
            if not hasattr(self._transport, "set_camera_mode"):
                return False, "Active transport does not support camera mode commands."
            return self._transport.set_camera_mode(mode_u)

    def set_gps_global_origin(self, lat: float, lon: float, alt_m: float = 0.0) -> Tuple[bool, str]:
        with self._lock:
            ok, msg = self._require_live_armed_locked("Set GPS global origin")
            if not ok or self._transport is None:
                return False, msg
            try:
                lat_f, lon_f, alt_f = float(lat), float(lon), float(alt_m)
            except (TypeError, ValueError):
                return False, f"Invalid GPS origin coordinates: ({lat}, {lon}, {alt_m})."
            if not (
                math.isfinite(lat_f)
                and math.isfinite(lon_f)
                and math.isfinite(alt_f)
                and -90.0 <= lat_f <= 90.0
                and -180.0 <= lon_f <= 180.0
            ):
                return False, f"Invalid WGS84 origin coordinates: ({lat_f}, {lon_f})."
            if not hasattr(self._transport, "set_gps_global_origin"):
                return False, "Active transport does not support SET_GPS_GLOBAL_ORIGIN."
            return self._transport.set_gps_global_origin(lat_f, lon_f, alt_f)


_MANAGER = _LiveLinkManager()


def list_detected_endpoints() -> List[str]:
    """Discover connected USB/UART/SiK serial ports on Linux/Jetson or Windows + standard UDP endpoint."""
    found: List[str] = []
    try:
        from serial.tools import list_ports

        for p in list_ports.comports():
            if p.device and p.device not in found:
                found.append(str(p.device))
    except Exception:
        pass

    # Linux / Jetson fallback globs (works even without pyserial installed)
    for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*", "/dev/ttyTHS*"):
        for dev in sorted(glob.glob(pattern)):
            if dev not in found:
                found.append(dev)

    for default_ep in ("udp:0.0.0.0:14550", "http://127.0.0.1:8765/telemetry"):
        if default_ep not in found:
            found.append(default_ep)
    return found


def connect_live_link(
    protocol: str,
    endpoint: str,
    *,
    baud: int = 57600,
    live_commands_armed: bool = False,
) -> Dict[str, Any]:
    return _MANAGER.connect(protocol, endpoint, baud=baud, live_commands_armed=live_commands_armed)


def disconnect_live_link() -> None:
    _MANAGER.disconnect()


def set_live_commands_armed(armed: bool) -> None:
    _MANAGER.set_live_commands_armed(armed)


def get_live_snapshot() -> Dict[str, Any]:
    return _MANAGER.snapshot()


def clear_live_track() -> None:
    _MANAGER.clear_track()


def send_live_pause() -> Tuple[bool, str]:
    return _MANAGER.send_pause()


def send_live_rth() -> Tuple[bool, str]:
    return _MANAGER.send_rth()


def upload_live_mission(waypoints: Sequence[Mapping[str, Any]]) -> Tuple[bool, str]:
    return _MANAGER.upload_mission(waypoints)


def send_live_roi_location(lat: float, lon: float, alt_m: float = 0.0) -> Tuple[bool, str]:
    return _MANAGER.send_roi_location(lat, lon, alt_m)


def send_live_roi_none() -> Tuple[bool, str]:
    return _MANAGER.send_roi_none()


def set_live_camera_mode(mode: str) -> Tuple[bool, str]:
    return _MANAGER.set_camera_mode(mode)


def set_live_gps_global_origin(lat: float, lon: float, alt_m: float = 0.0) -> Tuple[bool, str]:
    return _MANAGER.set_gps_global_origin(lat, lon, alt_m)


def build_preflight_checklist(
    live_snap: Optional[Mapping[str, Any]],
    weather: Optional[Mapping[str, Any]] = None,
    *,
    restricted_ok: bool = True,
    indoor_bench: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate pre-flight readiness across 5 operational gates:
      1. MAVLink Link (LIVE / STALE / AWAITING_HEARTBEAT / OFFLINE / LINK_LOST)
      2. GPS / Indoor Mode (3D fix vs. honest Indoor Bench Anchor 0-GPS)
      3. Battery (< 20% FAIL, < 30% WARN, >= 30% PASS)
      4. Restricted Zones (geofence / no-fly clearance)
      5. Flight Weather (Open-Meteo GO / CAUTION / NO-GO / OFFLINE)

    Returns:
      {"overall": "GO"|"CAUTION"|"NO-GO", "items": [{"name", "status", "detail"}, ...]}
    """
    snap: Mapping[str, Any] = live_snap if isinstance(live_snap, Mapping) else {}
    tel: Mapping[str, Any] = snap.get("telemetry") if isinstance(snap.get("telemetry"), Mapping) else {}
    link_state = str(snap.get("link_state") or "OFFLINE").strip().upper()
    hb_age = snap.get("heartbeat_age_s")

    items: List[Dict[str, str]] = []

    # 1. MAVLink Link
    if link_state == "LIVE":
        age_txt = f" ({float(hb_age):.1f}s age)" if hb_age is not None else ""
        items.append({"name": "MAVLink Link", "status": "PASS", "detail": f"LIVE telemetry heartbeat{age_txt}."})
    elif link_state == "STALE":
        age_txt = f" ({hb_age}s age)" if hb_age is not None else ""
        items.append({"name": "MAVLink Link", "status": "WARN", "detail": f"Telemetry heartbeat stale{age_txt}."})
    elif link_state == "AWAITING_HEARTBEAT":
        items.append({"name": "MAVLink Link", "status": "WARN", "detail": "Link open; awaiting autopilot heartbeat."})
    elif link_state == "LINK_LOST":
        age_txt = f" ({hb_age}s since last packet)" if hb_age is not None else ""
        items.append({"name": "MAVLink Link", "status": "FAIL", "detail": f"MAVLink link lost{age_txt}."})
    else:
        items.append({"name": "MAVLink Link", "status": "OFFLINE", "detail": "No active drone telemetry link."})

    # 2. GPS / Indoor Mode
    has_gps = bool(snap.get("has_gps_fix", False))
    raw_sats = tel.get("satellites_visible")
    raw_fix = tel.get("gps_fix_type")
    sats_i = int(raw_sats) if isinstance(raw_sats, (int, float)) and not isinstance(raw_sats, bool) else None
    fix_i = int(raw_fix) if isinstance(raw_fix, (int, float)) and not isinstance(raw_fix, bool) else None

    if indoor_bench:
        sat_txt = f"{sats_i} sats" if sats_i is not None else "0 sats"
        items.append(
            {
                "name": "GPS / Indoor Mode",
                "status": "WARN",
                "detail": f"Indoor bench anchor active ({sat_txt}; outdoor autonomous flight disabled).",
            }
        )
    elif link_state == "OFFLINE":
        items.append({"name": "GPS / Indoor Mode", "status": "OFFLINE", "detail": "Awaiting GPS telemetry from drone."})
    elif not has_gps or (fix_i is not None and fix_i < 3):
        sat_txt = f"{sats_i} sats" if sats_i is not None else "0 sats"
        fix_txt = f"fix_type={fix_i}" if fix_i is not None else "no 3D fix"
        items.append(
            {
                "name": "GPS / Indoor Mode",
                "status": "FAIL",
                "detail": f"No valid 3D GPS lock ({fix_txt}, {sat_txt}) — outdoor launch blocked.",
            }
        )
    elif sats_i is not None and sats_i < 6:
        items.append(
            {
                "name": "GPS / Indoor Mode",
                "status": "WARN",
                "detail": f"Weak GPS lock ({sats_i} satellites; >= 6 recommended).",
            }
        )
    else:
        sat_txt = f" ({sats_i} satellites)" if sats_i is not None else ""
        items.append({"name": "GPS / Indoor Mode", "status": "PASS", "detail": f"3D GPS lock verified{sat_txt}."})

    # 3. Battery
    raw_batt = tel.get("battery_pct")
    batt_f: Optional[float] = None
    if raw_batt is not None and not isinstance(raw_batt, bool):
        try:
            bf = float(raw_batt)
            if math.isfinite(bf):
                batt_f = bf
        except (TypeError, ValueError):
            batt_f = None

    if batt_f is None:
        if link_state == "OFFLINE":
            items.append({"name": "Battery", "status": "OFFLINE", "detail": "Awaiting battery telemetry."})
        else:
            items.append({"name": "Battery", "status": "WARN", "detail": "Battery percentage unavailable on link."})
    elif batt_f < 20.0:
        items.append(
            {
                "name": "Battery",
                "status": "FAIL",
                "detail": f"Battery critical at {batt_f:.0f}% (< 20% minimum).",
            }
        )
    elif batt_f < 30.0:
        items.append(
            {
                "name": "Battery",
                "status": "WARN",
                "detail": f"Battery low at {batt_f:.0f}% (< 30% recommended).",
            }
        )
    else:
        items.append({"name": "Battery", "status": "PASS", "detail": f"Battery healthy at {batt_f:.0f}%."})

    # 4. Restricted Zones
    if restricted_ok:
        items.append({"name": "Restricted Zones", "status": "PASS", "detail": "Mission path clear of restricted zones."})
    else:
        items.append(
            {
                "name": "Restricted Zones",
                "status": "FAIL",
                "detail": "Flight path violates restricted / no-fly zone.",
            }
        )

    # 5. Weather
    wx: Mapping[str, Any] = weather if isinstance(weather, Mapping) else {}
    wx_status = str(wx.get("status") or "OFFLINE").strip().upper()
    wx_ok = wx.get("ok")
    wx_reason = str(wx.get("reason") or "").strip()

    if not wx or wx_status == "OFFLINE" or wx_ok is False:
        items.append(
            {
                "name": "Weather",
                "status": "OFFLINE",
                "detail": wx_reason or "Weather feed offline (manual wind/rain check required).",
            }
        )
    elif wx_status == "NO-GO":
        items.append(
            {
                "name": "Weather",
                "status": "FAIL",
                "detail": wx_reason or "Unsafe flight weather (NO-GO).",
            }
        )
    elif wx_status == "CAUTION":
        items.append(
            {
                "name": "Weather",
                "status": "WARN",
                "detail": wx_reason or "Marginal flight weather (CAUTION).",
            }
        )
    elif wx_status == "GO":
        items.append(
            {
                "name": "Weather",
                "status": "PASS",
                "detail": wx_reason or "Flight weather nominal (GO).",
            }
        )
    else:
        items.append(
            {
                "name": "Weather",
                "status": "OFFLINE",
                "detail": wx_reason or f"Unrecognized weather status '{wx_status}' (manual check required).",
            }
        )

    statuses = {it["status"] for it in items}
    if "FAIL" in statuses:
        overall = "NO-GO"
    elif "WARN" in statuses or "OFFLINE" in statuses:
        overall = "CAUTION"
    else:
        overall = "GO"

    return {"overall": overall, "items": items}
