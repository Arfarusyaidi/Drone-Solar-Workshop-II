#!/usr/bin/env python3
"""
drone_hal.py - Universal Drone Hardware Abstraction Layer (Module C)
====================================================================
Pure Python 3.10+ standard library at import time (heavy protocol SDKs such as
`pymavlink` are imported lazily inside transport methods) so this module runs
headlessly on NVIDIA Jetson Orin Nano and on the Ground Control Station.

Capabilities
  1. Verified Multi-Vendor Drone Hardware Catalog (`DEFAULT_DRONE_PROFILES`):
     - Open-source MAVLink + Companion (Scout-01, D-Robotics RDK X5 Solar Scout,
       Holybro X500 V2 + SIYI A8 Mini, Holybro X500 V2 + IMX477 CSI, Generic PX4/ArduPilot)
     - DJI Enterprise (Mavic 3E, Mavic 3T, Matrice 30T, Matrice 350 RTK + P1)
     - DJI Prosumer (Air 2S), Autel EVO II Pro V3, Parrot Anafi USA
  2. Unified Telemetry & Sensor-Fusion Layer:
     - `MavlinkTransport`: Firmware-agnostic ArduPilot & PX4 detection (`HEARTBEAT`),
       SIYI Gimbal v2 (`GIMBAL_DEVICE_ATTITUDE_STATUS` quaternion -> Euler) + legacy
       `MOUNT_ORIENTATION`, downward `DISTANCE_SENSOR` (`132`, `PITCH_270` AGL `0.3–40 m`),
       `OPTICAL_FLOW_RAD` (`106`), `GLOBAL_POSITION_INT`, `ATTITUDE`, `SYS_STATUS`, `GPS_RAW_INT`.
     - `HttpTelemetryTransport`: Pure-stdlib HTTP/JSON bridge for ROS 2 REST gateways,
       DJI Cloud webhooks, or custom companion daemons.
     - `CsvReplayTransport`: Honest recorded telemetry replay (`simulated=True`).
  3. Safety-Gated Flight Commands:
     - `upload_mission`, `send_pause`, `send_rth`, `send_roi_location`, `send_roi_none`,
       `set_gps_global_origin`, and `set_camera_mode` enforce a double safety gate:
       an active live heartbeat AND explicit `live_commands_armed=True`.
"""

from __future__ import annotations

import csv
import json
import math
import threading
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


# --------------------------------------------------------------------------- #
# Verified Hardware Profiles Catalog
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DroneProfile:
    drone_id: str
    name: str
    model: str
    manufacturer: str
    protocol: str                    # mavlink_v2 | dji_wpml | dji_exif_csv | autel_kml | http_json
    export_format: str               # qgc_plan | dji_kmz | kml | waypoint_csv
    video_source: str                # csi_gstreamer | rtsp | usb_uvc | sd_card
    focal_length_mm: float
    sensor_width_mm: float
    sensor_height_mm: float
    image_w: int
    image_h: int
    gimbal_yaw_is_absolute: bool
    max_speed_mps: float
    max_alt_m: float
    max_flight_time_min: int
    has_rtk: bool = False
    has_thermal: bool = False        # Hardware capability metadata only; RGB never claims thermal faults
    default_endpoint: str = ""
    connection_status: str = "Offline (Not Connected)"
    notes: str = ""

    def to_db_row(self) -> Dict[str, Any]:
        d = asdict(self)
        d["gimbal_yaw_is_absolute"] = int(bool(self.gimbal_yaw_is_absolute))
        d["has_rtk"] = int(bool(self.has_rtk))
        d["has_thermal"] = int(bool(self.has_thermal))
        return d


DEFAULT_DRONE_PROFILES: Tuple[DroneProfile, ...] = (
    DroneProfile(
        drone_id="SCOUT_01",
        name="Scout-01 (Default)",
        model="Custom Quad + Jetson Companion",
        manufacturer="Custom / Open-Source",
        protocol="mavlink_v2",
        export_format="qgc_plan",
        video_source="csi_gstreamer",
        focal_length_mm=10.0,
        sensor_width_mm=13.2,
        sensor_height_mm=8.8,
        image_w=4000,
        image_h=3000,
        gimbal_yaw_is_absolute=False,
        max_speed_mps=12.0,
        max_alt_m=120.0,
        max_flight_time_min=28,
        has_rtk=False,
        has_thermal=False,
        default_endpoint="udp:0.0.0.0:14550",
        connection_status="Offline (Replay Mode)",
        notes="Default Module B camera intrinsics profile",
    ),
    DroneProfile(
        drone_id="RDK_X5_SOLAR_SCOUT",
        name="D-Robotics RDK X5 Solar Scout (Dual-Mode)",
        model="RDK X5 + ArduPilot/PX4 FC + GPS M10 + Rangefinder/OptFlow + Dual-Mode UVC",
        manufacturer="D-Robotics / Open-Source",
        protocol="mavlink_v2",
        export_format="qgc_plan",
        video_source="usb_uvc",
        focal_length_mm=3.6,
        sensor_width_mm=4.8,
        sensor_height_mm=2.7,
        image_w=1920,
        image_h=1080,
        gimbal_yaw_is_absolute=False,
        max_speed_mps=10.0,
        max_alt_m=120.0,
        max_flight_time_min=22,
        has_rtk=False,
        has_thermal=False,
        default_endpoint="udp:0.0.0.0:14550",
        connection_status="Offline (mLRS / mavlink-router Ready)",
        notes="PLACEHOLDER 1080p UVC webcam intrinsics — calibrate (fx, fy, cx, cy) via OpenCV checkerboard before metric survey",
    ),
    DroneProfile(
        drone_id="HOLYBRO_X500_SIYI_A8",
        name="Holybro X500 V2 + SIYI A8 Mini",
        model="Holybro X500 V2 / Pixhawk 6C / Jetson Orin Nano / SIYI A8 Mini",
        manufacturer="Holybro / SIYI",
        protocol="mavlink_v2",
        export_format="qgc_plan",
        video_source="rtsp",
        focal_length_mm=4.2,
        sensor_width_mm=7.6,
        sensor_height_mm=5.7,
        image_w=3840,
        image_h=2160,
        gimbal_yaw_is_absolute=False,
        max_speed_mps=15.0,
        max_alt_m=120.0,
        max_flight_time_min=25,
        has_rtk=False,
        has_thermal=False,
        default_endpoint="/dev/ttyTHS1",
        connection_status="Offline (MAVLink Ready)",
        notes="1/1.7-inch 8MP Sony CMOS; RTSP video + MAVLink Gimbal v2 over UART/Ethernet",
    ),
    DroneProfile(
        drone_id="HOLYBRO_X500_IMX477",
        name="Holybro X500 V2 + Jetson CSI IMX477",
        model="Holybro X500 V2 / Pixhawk 6C / Jetson Orin Nano / IMX477 6mm",
        manufacturer="Holybro / Sony",
        protocol="mavlink_v2",
        export_format="qgc_plan",
        video_source="csi_gstreamer",
        focal_length_mm=6.0,
        sensor_width_mm=6.287,
        sensor_height_mm=4.712,
        image_w=4056,
        image_h=3040,
        gimbal_yaw_is_absolute=False,
        max_speed_mps=15.0,
        max_alt_m=120.0,
        max_flight_time_min=28,
        has_rtk=False,
        has_thermal=False,
        default_endpoint="/dev/ttyTHS1",
        connection_status="Offline (MAVLink Ready)",
        notes="1/2.3-inch 12.3MP CSI camera via nvarguscamerasrc GStreamer pipeline",
    ),
    DroneProfile(
        drone_id="PX4_GENERIC_MAVLINK",
        name="Generic PX4 / ArduPilot MAVLink",
        model="PX4 / ArduCopter MAVLink 2.0 UAV",
        manufacturer="PX4 / ArduPilot",
        protocol="mavlink_v2",
        export_format="qgc_plan",
        video_source="usb_uvc",
        focal_length_mm=4.5,
        sensor_width_mm=6.4,
        sensor_height_mm=4.8,
        image_w=1920,
        image_h=1080,
        gimbal_yaw_is_absolute=False,
        max_speed_mps=15.0,
        max_alt_m=120.0,
        max_flight_time_min=25,
        has_rtk=False,
        has_thermal=False,
        default_endpoint="udp:0.0.0.0:14550",
        connection_status="Offline (MAVLink Ready)",
        notes="Universal MAVLink 2.0 profile (UART, USB, SiK RF radio, or UDP)",
    ),
    DroneProfile(
        drone_id="DJI_M3E",
        name="DJI Mavic 3 Enterprise",
        model="Mavic 3E (4/3 CMOS 20MP Mechanical Shutter)",
        manufacturer="DJI",
        protocol="dji_wpml",
        export_format="dji_kmz",
        video_source="sd_card",
        focal_length_mm=12.29,
        sensor_width_mm=17.3,
        sensor_height_mm=13.0,
        image_w=5280,
        image_h=3956,
        gimbal_yaw_is_absolute=True,
        max_speed_mps=15.0,
        max_alt_m=120.0,
        max_flight_time_min=45,
        has_rtk=True,
        has_thermal=False,
        default_endpoint="",
        connection_status="Offline (WPML / EXIF Mode)",
        notes="World-frame gimbal yaw; 4:3 sensor; export DJI WPML .kmz for Pilot 2",
    ),
    DroneProfile(
        drone_id="DJI_M3T",
        name="DJI Mavic 3 Thermal",
        model="Mavic 3T (1/2 CMOS Wide + 640x512 IR Payload)",
        manufacturer="DJI",
        protocol="dji_wpml",
        export_format="dji_kmz",
        video_source="sd_card",
        focal_length_mm=4.4,
        sensor_width_mm=6.4,
        sensor_height_mm=4.8,
        image_w=4000,
        image_h=3000,
        gimbal_yaw_is_absolute=True,
        max_speed_mps=15.0,
        max_alt_m=120.0,
        max_flight_time_min=45,
        has_rtk=True,
        has_thermal=True,
        default_endpoint="",
        connection_status="Offline (WPML / EXIF Mode)",
        notes="RGB wide lens intrinsics (thermal metadata only — RGB AI never claims IR faults)",
    ),
    DroneProfile(
        drone_id="DJI_M30T",
        name="DJI Matrice 30T",
        model="Matrice 30T (1/2 CMOS Wide 12MP + 640x512 IR)",
        manufacturer="DJI",
        protocol="dji_wpml",
        export_format="dji_kmz",
        video_source="sd_card",
        focal_length_mm=4.5,
        sensor_width_mm=6.4,
        sensor_height_mm=4.8,
        image_w=4000,
        image_h=3000,
        gimbal_yaw_is_absolute=True,
        max_speed_mps=15.0,
        max_alt_m=120.0,
        max_flight_time_min=41,
        has_rtk=True,
        has_thermal=True,
        default_endpoint="",
        connection_status="Offline (WPML / EXIF Mode)",
        notes="IP55 enterprise platform; DJI Pilot 2 WPML .kmz + EXIF/XMP ingest",
    ),
    DroneProfile(
        drone_id="DJI_M350_P1",
        name="DJI Matrice 350 RTK + Zenmuse P1",
        model="Matrice 350 RTK / Zenmuse P1 35mm Full-Frame 45MP",
        manufacturer="DJI",
        protocol="dji_wpml",
        export_format="dji_kmz",
        video_source="sd_card",
        focal_length_mm=35.0,
        sensor_width_mm=35.9,
        sensor_height_mm=24.0,
        image_w=8192,
        image_h=5460,
        gimbal_yaw_is_absolute=True,
        max_speed_mps=15.0,
        max_alt_m=120.0,
        max_flight_time_min=45,
        has_rtk=True,
        has_thermal=False,
        default_endpoint="",
        connection_status="Offline (WPML / EXIF Mode)",
        notes="High-altitude full-frame photogrammetry mapping payload; RTK-capable",
    ),
    DroneProfile(
        drone_id="DJI_AIR2S",
        name="DJI Air 2S",
        model="Air 2S (1-inch CMOS 20MP)",
        manufacturer="DJI",
        protocol="dji_exif_csv",
        export_format="waypoint_csv",
        video_source="sd_card",
        focal_length_mm=8.38,
        sensor_width_mm=13.2,
        sensor_height_mm=8.8,
        image_w=5472,
        image_h=3648,
        gimbal_yaw_is_absolute=True,
        max_speed_mps=12.0,
        max_alt_m=120.0,
        max_flight_time_min=31,
        has_rtk=False,
        has_thermal=False,
        default_endpoint="",
        connection_status="Offline (CSV / EXIF Mode)",
        notes="World-frame gimbal yaw; 3:2 sensor; Litchi/CSV waypoint export",
    ),
    DroneProfile(
        drone_id="AUTEL_EVO2_PRO",
        name="Autel EVO II Pro V3",
        model="EVO II Pro V3 (1-inch Sony CMOS 20MP)",
        manufacturer="Autel Robotics",
        protocol="autel_kml",
        export_format="kml",
        video_source="sd_card",
        focal_length_mm=10.57,
        sensor_width_mm=13.2,
        sensor_height_mm=8.8,
        image_w=5472,
        image_h=3648,
        gimbal_yaw_is_absolute=True,
        max_speed_mps=15.0,
        max_alt_m=120.0,
        max_flight_time_min=40,
        has_rtk=False,
        has_thermal=False,
        default_endpoint="",
        connection_status="Offline (KML / EXIF Mode)",
        notes="1-inch Sony CMOS 20MP; export KML mission polygons for Autel Explorer",
    ),
    DroneProfile(
        drone_id="PARROT_ANAFI_USA",
        name="Parrot Anafi USA",
        model="Anafi USA (21MP Wide + FLIR Boson 320x256)",
        manufacturer="Parrot",
        protocol="mavlink_v2",
        export_format="qgc_plan",
        video_source="rtsp",
        focal_length_mm=4.0,
        sensor_width_mm=5.9,
        sensor_height_mm=4.4,
        image_w=5344,
        image_h=4016,
        gimbal_yaw_is_absolute=True,
        max_speed_mps=12.0,
        max_alt_m=120.0,
        max_flight_time_min=32,
        has_rtk=False,
        has_thermal=True,
        default_endpoint="udp:0.0.0.0:14550",
        connection_status="Offline (MAVLink / KML Ready)",
        notes="NDAA-compliant; supports MAVLink flight plans & RTSP video",
    ),
)

_PROFILE_INDEX: Dict[str, DroneProfile] = {p.drone_id: p for p in DEFAULT_DRONE_PROFILES}


def get_default_profile(drone_id: str) -> Optional[DroneProfile]:
    return _PROFILE_INDEX.get(str(drone_id).strip().upper()) or _PROFILE_INDEX.get(str(drone_id).strip())


def list_default_profiles() -> List[Dict[str, Any]]:
    return [p.to_db_row() for p in DEFAULT_DRONE_PROFILES]


# --------------------------------------------------------------------------- #
# Coordinate / Quaternion Helpers (MAVLink Gimbal Protocol v2)
# --------------------------------------------------------------------------- #
def quaternion_to_euler_deg(w: float, x: float, y: float, z: float) -> Tuple[float, float, float]:
    """Convert unit quaternion (w, x, y, z) in NED/FRD frame to (roll, pitch, yaw) in degrees."""
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 1e-9:
        return 0.0, -90.0, 0.0
    w, x, y, z = w / norm, x / norm, y / norm, z / norm

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.degrees(math.atan2(sinr_cosp, cosr_cosp))

    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.degrees(math.asin(sinp))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.degrees(math.atan2(siny_cosp, cosy_cosp)) % 360.0
    return roll, pitch, yaw


# --------------------------------------------------------------------------- #
# Normalized Telemetry Packet
# --------------------------------------------------------------------------- #
RANGEFINDER_MIN_VALID_M = 0.3
RANGEFINDER_MAX_VALID_M = 40.0


@dataclass
class DroneTelemetry:
    latitude: float = math.nan
    longitude: float = math.nan
    altitude_m: float = math.nan
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    gimbal_yaw: float = 0.0
    gimbal_pitch: float = -90.0
    gimbal_roll: float = 0.0
    timestamp: float = 0.0
    heartbeat_ts: float = 0.0
    battery_pct: Optional[float] = None
    battery_voltage_v: Optional[float] = None
    gps_fix_type: Optional[int] = None
    satellites_visible: Optional[int] = None
    armed: Optional[bool] = None
    flight_mode: str = "UNKNOWN"
    autopilot_type: str = "UNKNOWN"          # ARDUPILOT | PX4 | GENERIC | UNKNOWN
    ground_speed_mps: float = 0.0
    vertical_speed_mps: float = 0.0
    rangefinder_agl_m: Optional[float] = None
    rangefinder_quality: Optional[int] = None
    optical_flow_quality: Optional[int] = None
    optical_flow_rad_x: Optional[float] = None
    optical_flow_rad_y: Optional[float] = None
    camera_mode: str = "NADIR"               # FRONT | NADIR
    protocol: str = "offline"
    simulated: bool = False

    def has_valid_rangefinder(
        self,
        min_m: float = RANGEFINDER_MIN_VALID_M,
        max_m: float = RANGEFINDER_MAX_VALID_M,
    ) -> bool:
        if self.rangefinder_agl_m is None or not math.isfinite(self.rangefinder_agl_m):
            return False
        if self.rangefinder_quality is not None and int(self.rangefinder_quality) <= 0:
            return False
        return float(min_m) <= float(self.rangefinder_agl_m) <= float(max_m)

    def effective_agl_m(self) -> float:
        """Prefer valid downward rangefinder AGL (0.3-40 m) over barometric relative altitude."""
        if self.has_valid_rangefinder():
            return float(self.rangefinder_agl_m)  # type: ignore[arg-type]
        return float(self.altitude_m)

    def has_valid_pose(self) -> bool:
        eff_alt = self.effective_agl_m()
        min_alt = RANGEFINDER_MIN_VALID_M if self.has_valid_rangefinder() else 0.5
        return (
            math.isfinite(self.latitude)
            and math.isfinite(self.longitude)
            and math.isfinite(eff_alt)
            and eff_alt >= min_alt
            and self.timestamp > 0.0
        )

    def to_module_b_pose(self) -> Optional[Dict[str, float]]:
        if not self.has_valid_pose():
            return None
        return {
            "latitude": float(self.latitude),
            "longitude": float(self.longitude),
            "altitude_m": float(self.effective_agl_m()),
            "yaw": float(self.yaw),
            "pitch": float(self.pitch),
            "roll": float(self.roll),
            "gimbal_yaw": float(self.gimbal_yaw),
            "gimbal_pitch": float(self.gimbal_pitch),
            "gimbal_roll": float(self.gimbal_roll),
            "timestamp": float(self.timestamp),
        }

    def to_summary_dict(self) -> Dict[str, Any]:
        now = time.time()
        hb_age = round(now - self.heartbeat_ts, 2) if self.heartbeat_ts > 0 else None
        eff_alt = self.effective_agl_m()
        return {
            "connected": bool(hb_age is not None and hb_age <= 5.0),
            "heartbeat_age_s": hb_age,
            "protocol": self.protocol,
            "simulated": self.simulated,
            "autopilot_type": self.autopilot_type,
            "flight_mode": self.flight_mode,
            "armed": self.armed,
            "battery_pct": self.battery_pct,
            "battery_voltage_v": self.battery_voltage_v,
            "gps_fix_type": self.gps_fix_type,
            "satellites_visible": self.satellites_visible,
            "latitude": self.latitude if math.isfinite(self.latitude) else None,
            "longitude": self.longitude if math.isfinite(self.longitude) else None,
            "altitude_m": eff_alt if math.isfinite(eff_alt) else None,
            "baro_altitude_m": self.altitude_m if math.isfinite(self.altitude_m) else None,
            "rangefinder_agl_m": round(float(self.rangefinder_agl_m), 3)
            if (self.rangefinder_agl_m is not None and math.isfinite(self.rangefinder_agl_m))
            else None,
            "rangefinder_valid": self.has_valid_rangefinder(),
            "rangefinder_quality": self.rangefinder_quality,
            "optical_flow_quality": self.optical_flow_quality,
            "ground_speed_mps": round(float(self.ground_speed_mps), 3),
            "camera_mode": self.camera_mode,
            "yaw": round(self.yaw, 2),
            "gimbal_pitch": round(self.gimbal_pitch, 2),
        }


# --------------------------------------------------------------------------- #
# Abstract Drone Transport Interface
# --------------------------------------------------------------------------- #
class DroneTransport(ABC):
    """Unified hardware transport interface for any UAV autopilot or companion bridge."""

    def __init__(self, *, live_commands_armed: bool = False) -> None:
        self.live_commands_armed = bool(live_commands_armed)

    @abstractmethod
    def latest_telemetry(self) -> DroneTelemetry:
        ...

    def latest_pose(self) -> Optional[Dict[str, float]]:
        return self.latest_telemetry().to_module_b_pose()

    def is_connected(self, max_heartbeat_age_s: float = 5.0) -> bool:
        t = self.latest_telemetry()
        return t.heartbeat_ts > 0.0 and (time.time() - t.heartbeat_ts) <= max_heartbeat_age_s

    def _require_command_gate(self, action_name: str) -> Tuple[bool, str]:
        if not self.live_commands_armed:
            return False, f"Safety gate blocked '{action_name}': live_commands_armed is False."
        if not self.is_connected():
            return False, f"Safety gate blocked '{action_name}': no active live drone heartbeat."
        return True, "ok"

    def upload_mission(self, waypoints: Sequence[Mapping[str, Any]]) -> Tuple[bool, str]:
        ok, msg = self._require_command_gate("upload_mission")
        if not ok:
            return False, msg
        return False, "Mission upload is not supported by this transport; export mission file instead."

    def send_pause(self) -> Tuple[bool, str]:
        ok, msg = self._require_command_gate("send_pause")
        if not ok:
            return False, msg
        return False, "Pause command is not supported by this transport."

    def send_rth(self) -> Tuple[bool, str]:
        ok, msg = self._require_command_gate("send_rth")
        if not ok:
            return False, msg
        return False, "Return-to-Home command is not supported by this transport."

    def send_roi_location(self, lat: float, lon: float, alt_m: float = 0.0) -> Tuple[bool, str]:
        ok, msg = self._require_command_gate("send_roi_location")
        if not ok:
            return False, msg
        return False, "ROI location command is not supported by this transport."

    def send_roi_none(self) -> Tuple[bool, str]:
        ok, msg = self._require_command_gate("send_roi_none")
        if not ok:
            return False, msg
        return False, "Clear-ROI command is not supported by this transport."

    def set_gps_global_origin(self, lat: float, lon: float, alt_m: float = 0.0) -> Tuple[bool, str]:
        ok, msg = self._require_command_gate("set_gps_global_origin")
        if not ok:
            return False, msg
        return False, "SET_GPS_GLOBAL_ORIGIN is not supported by this transport."

    def set_camera_mode(self, mode: str) -> Tuple[bool, str]:
        ok, msg = self._require_command_gate("set_camera_mode")
        if not ok:
            return False, msg
        return False, "Camera mode switching is not supported by this transport."

    def send_obstacle_distance_3d_batch(
        self,
        obstacles_frd: Sequence[Mapping[str, Any]],
        *,
        time_boot_ms: Optional[int] = None,
        min_dist_m: float = 0.2,
        max_dist_m: float = 15.0,
        sensor_type: int = 0,
        max_items: int = 36,
    ) -> Tuple[bool, str]:
        ok, msg = self._require_command_gate("send_obstacle_distance_3d_batch")
        if not ok:
            return False, msg
        return False, "OBSTACLE_DISTANCE_3D is not supported by this transport."

    def send_obstacle_distance_2d(
        self,
        sector_distances_cm: Sequence[int],
        *,
        increment_deg: float = 5.0,
        min_dist_cm: int = 20,
        max_dist_cm: int = 1500,
        angle_offset_deg: float = 0.0,
        sensor_type: int = 0,
    ) -> Tuple[bool, str]:
        ok, msg = self._require_command_gate("send_obstacle_distance_2d")
        if not ok:
            return False, msg
        return False, "OBSTACLE_DISTANCE (2D) is not supported by this transport."

    def latest_proximity_obstacles(self) -> List[Dict[str, Any]]:
        return []

    def close(self) -> None:
        return


# --------------------------------------------------------------------------- #
# 1. MAVLink 2.0 Transport (ArduPilot / PX4 / Parrot / SIYI Gimbal v2)
# --------------------------------------------------------------------------- #
# Standard MAVLink enum constants (kept stdlib-pure so unit tests can run without sockets)
_MAV_TYPE_GCS = 6
_MAV_TYPE_ONBOARD_CONTROLLER = 18
_MAV_TYPE_GIMBAL = 26
_MAV_TYPE_ADSB = 27
_MAV_AUTOPILOT_ARDUPILOTMEGA = 3
_MAV_AUTOPILOT_INVALID = 8
_MAV_AUTOPILOT_PX4 = 12
_MAV_MODE_FLAG_SAFETY_ARMED = 128
_MAV_SENSOR_ROTATION_PITCH_270 = 25
_MAV_FRAME_BODY_FRD = 12


class MavlinkTransport(DroneTransport):
    """Background MAVLink 1/2 listener & safety-gated commander (lazy `pymavlink` import)."""

    def __init__(
        self,
        endpoint: str,
        baud: int = 57600,
        *,
        live_commands_armed: bool = False,
        auto_start: bool = True,
    ) -> None:
        super().__init__(live_commands_armed=live_commands_armed)
        self.endpoint = str(endpoint)
        self.baud = int(baud)
        self._conn = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._tel = DroneTelemetry(protocol="mavlink_v2", simulated=False)
        self._proximity_obstacles: List[Dict[str, Any]] = []
        self._thread: Optional[threading.Thread] = None
        if auto_start:
            self.connect()

    def connect(self) -> None:
        try:
            from pymavlink import mavutil
        except ImportError as exc:
            raise RuntimeError("pymavlink is required for MAVLink mode: pip install pymavlink") from exc
        self._conn = mavutil.mavlink_connection(self.endpoint, baud=self.baud)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _handle_mavlink_message(self, msg: Any, *, now: Optional[float] = None) -> None:
        """Normalize one incoming MAVLink message into `self._tel` (firmware-agnostic ArduPilot/PX4)."""
        if msg is None:
            return
        mtype = msg.get_type()
        ts = float(now if now is not None else time.time())
        with self._lock:
            if mtype == "HEARTBEAT":
                m_veh_type = int(getattr(msg, "type", 0))
                ap_id = int(getattr(msg, "autopilot", _MAV_AUTOPILOT_INVALID))
                # Ignore heartbeats from QGC, companion computers, gimbals, or non-autopilot peripherals
                if m_veh_type in (_MAV_TYPE_GCS, _MAV_TYPE_ONBOARD_CONTROLLER, _MAV_TYPE_GIMBAL, _MAV_TYPE_ADSB):
                    return
                if ap_id == _MAV_AUTOPILOT_INVALID:
                    return
                self._tel.heartbeat_ts = ts
                if ap_id == _MAV_AUTOPILOT_ARDUPILOTMEGA:
                    self._tel.autopilot_type = "ARDUPILOT"
                elif ap_id == _MAV_AUTOPILOT_PX4:
                    self._tel.autopilot_type = "PX4"
                else:
                    self._tel.autopilot_type = "GENERIC"
                base_mode = int(getattr(msg, "base_mode", 0))
                self._tel.armed = bool(base_mode & _MAV_MODE_FLAG_SAFETY_ARMED)
                try:
                    from pymavlink import mavutil

                    self._tel.flight_mode = str(mavutil.mode_string_v10(msg))
                except Exception:
                    self._tel.flight_mode = f"{self._tel.autopilot_type}_ACTIVE"
            elif mtype == "GLOBAL_POSITION_INT":
                self._tel.latitude = float(msg.lat) / 1e7
                self._tel.longitude = float(msg.lon) / 1e7
                self._tel.altitude_m = float(msg.relative_alt) / 1000.0
                if getattr(msg, "hdg", 65535) != 65535:
                    self._tel.yaw = float(msg.hdg) / 100.0
                vx = float(getattr(msg, "vx", 0.0) or 0.0)
                vy = float(getattr(msg, "vy", 0.0) or 0.0)
                vz = float(getattr(msg, "vz", 0.0) or 0.0)
                self._tel.ground_speed_mps = math.hypot(vx, vy) / 100.0
                self._tel.vertical_speed_mps = vz / 100.0
                self._tel.timestamp = ts
                if self._tel.heartbeat_ts <= 0.0:
                    self._tel.heartbeat_ts = ts
            elif mtype == "ATTITUDE":
                self._tel.roll = math.degrees(float(msg.roll))
                self._tel.pitch = math.degrees(float(msg.pitch))
                self._tel.yaw = math.degrees(float(msg.yaw)) % 360.0
                self._tel.timestamp = ts
            elif mtype == "MOUNT_ORIENTATION":
                self._tel.gimbal_roll = float(msg.roll)
                self._tel.gimbal_pitch = float(msg.pitch)
                self._tel.gimbal_yaw = float(msg.yaw)
                self._tel.camera_mode = "NADIR" if self._tel.gimbal_pitch <= -65.0 else "FRONT"
                self._tel.timestamp = ts
            elif mtype == "GIMBAL_DEVICE_ATTITUDE_STATUS":
                q = getattr(msg, "q", None)
                if q is not None and len(q) >= 4:
                    gr, gp, gy = quaternion_to_euler_deg(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
                    self._tel.gimbal_roll = gr
                    self._tel.gimbal_pitch = gp
                    self._tel.gimbal_yaw = gy
                    self._tel.camera_mode = "NADIR" if gp <= -65.0 else "FRONT"
                    self._tel.timestamp = ts
            elif mtype == "DISTANCE_SENSOR":
                # Only fuse downward-facing rangefinder (MAV_SENSOR_ROTATION_PITCH_270 == 25)
                orient = int(getattr(msg, "orientation", _MAV_SENSOR_ROTATION_PITCH_270))
                if orient == _MAV_SENSOR_ROTATION_PITCH_270:
                    cur_cm = float(getattr(msg, "current_distance", -1))
                    min_cm = float(getattr(msg, "min_distance", 0))
                    max_cm = float(getattr(msg, "max_distance", 0))
                    raw_sq = getattr(msg, "signal_quality", None)
                    in_sensor_bounds = (
                        cur_cm > 0.0
                        and (min_cm <= 0.0 or cur_cm >= min_cm)
                        and (max_cm <= 0.0 or cur_cm <= max_cm)
                    )
                    self._tel.rangefinder_agl_m = (cur_cm / 100.0) if cur_cm > 0.0 else None
                    # In MAVLink DISTANCE_SENSOR: signal_quality 0 = unknown/unset (or truncated v2 ext),
                    # 1 = explicit invalid signal, 2..100 = quality %. Normalize invalid -> 0, unknown -> None.
                    if not in_sensor_bounds:
                        self._tel.rangefinder_quality = 0
                    elif raw_sq is None or int(raw_sq) == 0 or int(raw_sq) == 255:
                        self._tel.rangefinder_quality = None
                    elif int(raw_sq) == 1:
                        self._tel.rangefinder_quality = 0
                    else:
                        self._tel.rangefinder_quality = int(raw_sq)
            elif mtype == "OPTICAL_FLOW_RAD":
                self._tel.optical_flow_quality = int(getattr(msg, "quality", 0))
                self._tel.optical_flow_rad_x = float(getattr(msg, "integrated_x", 0.0))
                self._tel.optical_flow_rad_y = float(getattr(msg, "integrated_y", 0.0))
            elif mtype == "SYS_STATUS":
                rem = int(getattr(msg, "battery_remaining", -1))
                if 0 <= rem <= 100:
                    self._tel.battery_pct = float(rem)
                mv = int(getattr(msg, "voltage_battery", 65535))
                if 0 < mv < 65535:
                    self._tel.battery_voltage_v = round(mv / 1000.0, 2)
            elif mtype == "GPS_RAW_INT":
                self._tel.gps_fix_type = int(getattr(msg, "fix_type", 0))
                sats = int(getattr(msg, "satellites_visible", 255))
                if sats < 255:
                    self._tel.satellites_visible = sats
            elif mtype == "OBSTACLE_DISTANCE_3D":
                frame_id = int(getattr(msg, "frame", _MAV_FRAME_BODY_FRD))
                if frame_id == _MAV_FRAME_BODY_FRD:
                    ox = float(getattr(msg, "x", math.nan))
                    oy = float(getattr(msg, "y", math.nan))
                    oz = float(getattr(msg, "z", math.nan))
                    if math.isfinite(ox) and math.isfinite(oy) and math.isfinite(oz):
                        self._proximity_obstacles.append(
                            {
                                "kind": "point",
                                "obstacle_id": int(getattr(msg, "obstacle_id", 65535)),
                                "x": ox,
                                "y": oy,
                                "z": oz,
                                "frame": "BODY_FRD",
                                "timestamp_s": ts,
                            }
                        )
                        if len(self._proximity_obstacles) > 128:
                            self._proximity_obstacles = self._proximity_obstacles[-128:]
            elif mtype == "OBSTACLE_DISTANCE":
                dists = list(getattr(msg, "distances", []) or [])
                inc_f = float(getattr(msg, "increment_f", 0.0) or 0.0)
                inc_deg = inc_f if inc_f > 0.0 else float(getattr(msg, "increment", 5) or 5)
                off_deg = float(getattr(msg, "angle_offset", 0.0) or 0.0)
                min_cm = int(getattr(msg, "min_distance", 20) or 20)
                max_cm = int(getattr(msg, "max_distance", 1500) or 1500)
                for idx_s, cm in enumerate(dists):
                    if min_cm <= int(cm) <= max_cm:
                        az_rad = math.radians(off_deg + idx_s * inc_deg)
                        rm = float(cm) / 100.0
                        self._proximity_obstacles.append(
                            {
                                "kind": "point",
                                "obstacle_id": idx_s,
                                "x": round(rm * math.cos(az_rad), 3),
                                "y": round(rm * math.sin(az_rad), 3),
                                "z": 0.0,
                                "frame": "BODY_FRD",
                                "timestamp_s": ts,
                            }
                        )
                if len(self._proximity_obstacles) > 128:
                    self._proximity_obstacles = self._proximity_obstacles[-128:]

    def _loop(self) -> None:
        msg_types = [
            "HEARTBEAT",
            "GLOBAL_POSITION_INT",
            "ATTITUDE",
            "MOUNT_ORIENTATION",
            "GIMBAL_DEVICE_ATTITUDE_STATUS",
            "DISTANCE_SENSOR",
            "OPTICAL_FLOW_RAD",
            "SYS_STATUS",
            "GPS_RAW_INT",
            "OBSTACLE_DISTANCE_3D",
            "OBSTACLE_DISTANCE",
        ]
        while not self._stop.is_set() and self._conn is not None:
            try:
                msg = self._conn.recv_match(type=msg_types, blocking=True, timeout=0.5)
            except Exception:
                time.sleep(0.1)
                continue
            if msg is not None:
                self._handle_mavlink_message(msg, now=time.time())

    def latest_telemetry(self) -> DroneTelemetry:
        with self._lock:
            return DroneTelemetry(**asdict(self._tel))

    def latest_proximity_obstacles(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._proximity_obstacles]

    def send_obstacle_distance_3d_batch(
        self,
        obstacles_frd: Sequence[Mapping[str, Any]],
        *,
        time_boot_ms: Optional[int] = None,
        min_dist_m: float = 0.2,
        max_dist_m: float = 15.0,
        sensor_type: int = 0,
        max_items: int = 36,
    ) -> Tuple[bool, str]:
        """
        Emit an atomic batch of MAVLink `OBSTACLE_DISTANCE_3D` (ID 11037) packets to
        ArduPilot `AP_Proximity_MAV` / `AP_OADatabase`.
        Enforces ArduPilot's verified firmware rules:
          1. `frame = MAV_FRAME_BODY_FRD (12)` (all other frames are dropped by ArduPilot)
          2. Identical `time_boot_ms` across every packet in the batch (atomic boundary flush)
          3. Bounded payload (`<= max_items`, default 36) so thin poles aren't evicted from `OA_DB_SIZE`.
        """
        ok, msg = self._require_command_gate("send_obstacle_distance_3d_batch")
        if not ok or self._conn is None:
            return False, msg

        batch_ts_ms = int(time.time() * 1000.0) & 0xFFFFFFFF if time_boot_ms is None else (int(time_boot_ms) & 0xFFFFFFFF)
        sent = 0
        cap = max(1, min(64, int(max_items)))
        for item in list(obstacles_frd)[:cap]:
            ox = float(item.get("x", math.nan))
            oy = float(item.get("y", math.nan))
            oz = float(item.get("z", math.nan))
            if not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(oz)):
                continue
            oid = int(item.get("obstacle_id", 65535)) & 0xFFFF
            self._conn.mav.obstacle_distance_3d_send(
                batch_ts_ms,
                int(sensor_type),
                _MAV_FRAME_BODY_FRD,
                oid,
                ox,
                oy,
                oz,
                float(min_dist_m),
                float(max_dist_m),
            )
            sent += 1
        return True, f"Sent {sent} OBSTACLE_DISTANCE_3D packet(s) in BODY_FRD (t={batch_ts_ms}ms)."

    def send_obstacle_distance_2d(
        self,
        sector_distances_cm: Sequence[int],
        *,
        increment_deg: float = 5.0,
        min_dist_cm: int = 20,
        max_dist_cm: int = 1500,
        angle_offset_deg: float = 0.0,
        sensor_type: int = 0,
    ) -> Tuple[bool, str]:
        """
        Emit standard MAVLink `OBSTACLE_DISTANCE` (ID 330) 72-sector min-distance array
        for PX4 Collision Prevention (`CP_DIST`) and generic MAVLink autopilots.
        """
        ok, msg = self._require_command_gate("send_obstacle_distance_2d")
        if not ok or self._conn is None:
            return False, msg

        raw = [int(v) for v in sector_distances_cm[:72]]
        pad_val = int(max_dist_cm) + 1
        if len(raw) < 72:
            raw.extend([pad_val] * (72 - len(raw)))
        now_us = int(time.time() * 1_000_000)
        self._conn.mav.obstacle_distance_send(
            now_us,
            int(sensor_type),
            raw,
            int(round(float(increment_deg))),
            int(min_dist_cm),
            int(max_dist_cm),
            float(increment_deg),
            float(angle_offset_deg),
            _MAV_FRAME_BODY_FRD,
        )
        return True, f"Sent OBSTACLE_DISTANCE (72 sectors, min={min_dist_cm}cm, max={max_dist_cm}cm)."

    def send_pause(self) -> Tuple[bool, str]:
        ok, msg = self._require_command_gate("send_pause")
        if not ok or self._conn is None:
            return False, msg
        from pymavlink import mavutil

        self._conn.mav.command_long_send(
            self._conn.target_system or 1,
            self._conn.target_component or 1,
            mavutil.mavlink.MAV_CMD_DO_PAUSE_CONTINUE,
            0,
            0, 0, 0, 0, 0, 0, 0,
        )
        return True, "Sent MAV_CMD_DO_PAUSE_CONTINUE (Pause)."

    def send_rth(self) -> Tuple[bool, str]:
        ok, msg = self._require_command_gate("send_rth")
        if not ok or self._conn is None:
            return False, msg
        from pymavlink import mavutil

        self._conn.mav.command_long_send(
            self._conn.target_system or 1,
            self._conn.target_component or 1,
            mavutil.mavlink.MAV_CMD_NAV_RETURN_TO_LAUNCH,
            0,
            0, 0, 0, 0, 0, 0, 0,
        )
        return True, "Sent MAV_CMD_NAV_RETURN_TO_LAUNCH (RTH)."

    def send_roi_location(self, lat: float, lon: float, alt_m: float = 0.0) -> Tuple[bool, str]:
        ok, msg = self._require_command_gate("send_roi_location")
        if not ok or self._conn is None:
            return False, msg
        if not (math.isfinite(lat) and math.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return False, f"Invalid WGS84 ROI coordinates: ({lat}, {lon})"
        from pymavlink import mavutil

        self._conn.mav.command_int_send(
            self._conn.target_system or 1,
            self._conn.target_component or 1,
            mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
            mavutil.mavlink.MAV_CMD_DO_SET_ROI_LOCATION,
            0,
            0,
            0, 0, 0, 0,
            int(round(float(lat) * 1e7)),
            int(round(float(lon) * 1e7)),
            float(alt_m),
        )
        return True, f"Sent MAV_CMD_DO_SET_ROI_LOCATION ({lat:.6f}, {lon:.6f}, {alt_m:.1f}m)."

    def send_roi_none(self) -> Tuple[bool, str]:
        ok, msg = self._require_command_gate("send_roi_none")
        if not ok or self._conn is None:
            return False, msg
        from pymavlink import mavutil

        self._conn.mav.command_int_send(
            self._conn.target_system or 1,
            self._conn.target_component or 1,
            mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
            mavutil.mavlink.MAV_CMD_DO_SET_ROI_NONE,
            0,
            0,
            0, 0, 0, 0,
            0, 0, 0.0,
        )
        return True, "Sent MAV_CMD_DO_SET_ROI_NONE (cleared ROI lock)."

    def set_gps_global_origin(self, lat: float, lon: float, alt_m: float = 0.0) -> Tuple[bool, str]:
        ok, msg = self._require_command_gate("set_gps_global_origin")
        if not ok or self._conn is None:
            return False, msg
        if not (math.isfinite(lat) and math.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return False, f"Invalid WGS84 origin coordinates: ({lat}, {lon})"
        sys_id = self._conn.target_system or 1
        lat_i = int(round(float(lat) * 1e7))
        lon_i = int(round(float(lon) * 1e7))
        alt_mm = int(round(float(alt_m) * 1000.0))
        try:
            self._conn.mav.set_gps_global_origin_send(sys_id, lat_i, lon_i, alt_mm, int(time.time() * 1e6))
        except TypeError:
            self._conn.mav.set_gps_global_origin_send(sys_id, lat_i, lon_i, alt_mm)
        return True, f"Anchored SET_GPS_GLOBAL_ORIGIN at ({lat:.6f}, {lon:.6f}, {alt_m:.1f}m)."

    def set_camera_mode(self, mode: str) -> Tuple[bool, str]:
        mode_u = str(mode or "").strip().upper()
        if mode_u not in ("FRONT", "NADIR"):
            return False, f"Unsupported camera mode '{mode}' (expected 'FRONT' or 'NADIR')."
        ok, msg = self._require_command_gate("set_camera_mode")
        if not ok or self._conn is None:
            return False, msg
        from pymavlink import mavutil

        target_pitch = -90.0 if mode_u == "NADIR" else 0.0
        self._conn.mav.command_long_send(
            self._conn.target_system or 1,
            self._conn.target_component or 1,
            mavutil.mavlink.MAV_CMD_DO_MOUNT_CONTROL,
            0,
            target_pitch,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            mavutil.mavlink.MAV_MOUNT_MODE_MAVLINK_TARGETING,
        )
        with self._lock:
            self._tel.camera_mode = mode_u
            self._tel.gimbal_pitch = target_pitch
        return True, f"Commanded camera mount mode {mode_u} (pitch={target_pitch:.1f}°)."

    def upload_mission(self, waypoints: Sequence[Mapping[str, Any]]) -> Tuple[bool, str]:
        ok, msg = self._require_command_gate("upload_mission")
        if not ok or self._conn is None:
            return False, msg
        if not waypoints:
            return False, "No waypoints provided to upload."
        from pymavlink import mavutil

        sys_id = self._conn.target_system or 1
        comp_id = self._conn.target_component or 1
        frame = mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT
        mtype = mavutil.mavlink.MAV_MISSION_TYPE_MISSION

        # Expand waypoints + optional inline ROI_LOCATION (195) / ROI_NONE (197) items
        items: List[Tuple[int, float, float, float, float, int, int, float]] = []
        roi_active = False
        for idx, wp in enumerate(waypoints):
            action = str(wp.get("action", "WAYPOINT")).upper()
            alt = float(wp.get("altitude_m", 20.0))
            if action == "ROI_LOCATION":
                rlat = float(wp.get("roi_lat", wp.get("lat", 0.0)))
                rlon = float(wp.get("roi_lon", wp.get("lon", 0.0)))
                ralt = float(wp.get("roi_alt_m", 0.0))
                items.append((
                    mavutil.mavlink.MAV_CMD_DO_SET_ROI_LOCATION,
                    0.0, 0.0, 0.0, 0.0,
                    int(round(rlat * 1e7)), int(round(rlon * 1e7)), ralt,
                ))
                roi_active = True
                continue
            if action == "ROI_NONE":
                items.append((mavutil.mavlink.MAV_CMD_DO_SET_ROI_NONE, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0))
                roi_active = False
                continue

            if action == "RTH_LAND" and roi_active:
                items.append((mavutil.mavlink.MAV_CMD_DO_SET_ROI_NONE, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0))
                roi_active = False

            if wp.get("roi_lat") is not None and wp.get("roi_lon") is not None and action != "RTH_LAND":
                items.append((
                    mavutil.mavlink.MAV_CMD_DO_SET_ROI_LOCATION,
                    0.0, 0.0, 0.0, 0.0,
                    int(round(float(wp["roi_lat"]) * 1e7)),
                    int(round(float(wp["roi_lon"]) * 1e7)),
                    float(wp.get("roi_alt_m", 0.0)),
                ))
                roi_active = True

            cmd = (
                mavutil.mavlink.MAV_CMD_NAV_TAKEOFF
                if idx == 0 or action == "TAKEOFF"
                else (
                    mavutil.mavlink.MAV_CMD_NAV_RETURN_TO_LAUNCH
                    if action == "RTH_LAND"
                    else mavutil.mavlink.MAV_CMD_NAV_WAYPOINT
                )
            )
            hold_s = float(wp.get("hold_time_s", 0.0) or 0.0) if cmd == mavutil.mavlink.MAV_CMD_NAV_WAYPOINT else 0.0
            acc_r = float(wp.get("accept_radius_m", 0.0) or 0.0) if cmd == mavutil.mavlink.MAV_CMD_NAV_WAYPOINT else 0.0
            items.append((
                cmd,
                hold_s,
                acc_r,
                0.0,
                0.0,
                int(round(float(wp["lat"]) * 1e7)),
                int(round(float(wp["lon"]) * 1e7)),
                alt,
            ))

        self._conn.mav.mission_count_send(sys_id, comp_id, len(items), mtype)
        for seq, (cmd, p1, p2, p3, p4, x_i, y_i, z_f) in enumerate(items):
            self._conn.mav.mission_item_int_send(
                sys_id,
                comp_id,
                seq,
                frame,
                cmd,
                1 if seq == 0 else 0,
                1,
                p1, p2, p3, p4,
                x_i,
                y_i,
                z_f,
                mtype,
            )
        return True, f"Transmitted {len(items)} MAVLink MISSION_ITEM_INT items ({len(waypoints)} waypoints) to system {sys_id}."

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None


# --------------------------------------------------------------------------- #
# 2. HTTP / JSON Telemetry Transport (ROS 2 REST / DJI Cloud / Companion)
# --------------------------------------------------------------------------- #
class HttpTelemetryTransport(DroneTransport):
    """Pure-stdlib HTTP/JSON telemetry poller for custom companions, ROS 2, or DJI Cloud bridges."""

    def __init__(
        self,
        url: str,
        *,
        poll_interval_s: float = 0.5,
        timeout_s: float = 2.0,
        live_commands_armed: bool = False,
        auto_start: bool = True,
    ) -> None:
        super().__init__(live_commands_armed=live_commands_armed)
        self.url = str(url).rstrip("/")
        self.poll_interval_s = max(0.1, float(poll_interval_s))
        self.timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._tel = DroneTelemetry(protocol="http_json", simulated=False)
        self._thread: Optional[threading.Thread] = None
        if auto_start:
            self.start()

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _poll_once(self) -> None:
        req = urllib.request.Request(self.url, headers={"User-Agent": "DroneSolarWorkshopII-HAL/1.0"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=self.timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if not isinstance(payload, dict):
            return
        now = time.time()
        with self._lock:
            self._tel.heartbeat_ts = now
            self._tel.timestamp = float(payload.get("timestamp") or now)
            if payload.get("latitude") is not None:
                self._tel.latitude = float(payload["latitude"])
            if payload.get("longitude") is not None:
                self._tel.longitude = float(payload["longitude"])
            if payload.get("altitude_m") is not None:
                self._tel.altitude_m = float(payload["altitude_m"])
            self._tel.yaw = float(payload.get("yaw", self._tel.yaw))
            self._tel.pitch = float(payload.get("pitch", self._tel.pitch))
            self._tel.roll = float(payload.get("roll", self._tel.roll))
            self._tel.gimbal_yaw = float(payload.get("gimbal_yaw", self._tel.gimbal_yaw))
            self._tel.gimbal_pitch = float(payload.get("gimbal_pitch", self._tel.gimbal_pitch))
            self._tel.gimbal_roll = float(payload.get("gimbal_roll", self._tel.gimbal_roll))
            if payload.get("battery_pct") is not None:
                self._tel.battery_pct = float(payload["battery_pct"])
            if payload.get("flight_mode"):
                self._tel.flight_mode = str(payload["flight_mode"])
            if payload.get("autopilot_type"):
                self._tel.autopilot_type = str(payload["autopilot_type"]).upper()
            if payload.get("ground_speed_mps") is not None:
                self._tel.ground_speed_mps = float(payload["ground_speed_mps"])
            if payload.get("vertical_speed_mps") is not None:
                self._tel.vertical_speed_mps = float(payload["vertical_speed_mps"])
            if "rangefinder_agl_m" in payload:
                self._tel.rangefinder_agl_m = (
                    float(payload["rangefinder_agl_m"]) if payload["rangefinder_agl_m"] is not None else None
                )
            if "rangefinder_quality" in payload:
                self._tel.rangefinder_quality = (
                    int(payload["rangefinder_quality"]) if payload["rangefinder_quality"] is not None else None
                )
            if "optical_flow_quality" in payload:
                self._tel.optical_flow_quality = (
                    int(payload["optical_flow_quality"]) if payload["optical_flow_quality"] is not None else None
                )
            if payload.get("camera_mode"):
                self._tel.camera_mode = str(payload["camera_mode"]).upper()
            else:
                self._tel.camera_mode = "NADIR" if self._tel.gimbal_pitch <= -65.0 else "FRONT"

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._poll_once()
            except Exception:
                pass
            self._stop.wait(self.poll_interval_s)

    def latest_telemetry(self) -> DroneTelemetry:
        with self._lock:
            return DroneTelemetry(**asdict(self._tel))

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)


# --------------------------------------------------------------------------- #
# 3. Recorded CSV Replay Transport (Honest Simulated Mode)
# --------------------------------------------------------------------------- #
class CsvReplayTransport(DroneTransport):
    """Steps through a recorded flight CSV for bench testing (`simulated=True`)."""

    def __init__(self, csv_path: Path) -> None:
        super().__init__(live_commands_armed=False)
        self._rows: List[Dict[str, str]] = []
        with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
            self._rows = list(csv.DictReader(fh))
        self._idx = 0

    def latest_telemetry(self) -> DroneTelemetry:
        if not self._rows:
            return DroneTelemetry(protocol="csv_replay", simulated=True)
        row = self._rows[min(self._idx, len(self._rows) - 1)]
        self._idx = (self._idx + 1) % len(self._rows)
        return DroneTelemetry(
            latitude=float(row.get("Telemetry_Lat") or row.get("latitude") or math.nan),
            longitude=float(row.get("Telemetry_Lon") or row.get("longitude") or math.nan),
            altitude_m=float(row.get("Telemetry_Alt_AGL_m") or row.get("altitude_m") or math.nan),
            yaw=float(row.get("Drone_Yaw_deg") or 0.0),
            pitch=float(row.get("Drone_Pitch_deg") or 0.0),
            roll=float(row.get("Drone_Roll_deg") or 0.0),
            gimbal_yaw=float(row.get("Gimbal_Yaw_deg") or 0.0),
            gimbal_pitch=float(row.get("Gimbal_Pitch_deg") or -90.0),
            gimbal_roll=float(row.get("Gimbal_Roll_deg") or 0.0),
            timestamp=float(row.get("Timestamp_s") or time.time()),
            heartbeat_ts=0.0,  # Never pretends to be a live hardware heartbeat
            flight_mode="CSV_REPLAY",
            protocol="csv_replay",
            simulated=True,
        )


# --------------------------------------------------------------------------- #
# One-Shot Live Hardware Probe (Dashboard Settings / System Health)
# --------------------------------------------------------------------------- #
def probe_endpoint(
    protocol: str,
    endpoint: str,
    *,
    baud: int = 57600,
    timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """Safely probe a MAVLink or HTTP companion endpoint without sending flight commands."""
    proto = str(protocol or "").strip().lower()
    ep = str(endpoint or "").strip()
    if not ep:
        return {"ok": False, "connected": False, "detail": "No endpoint configured."}

    if proto in ("mavlink", "mavlink_v2"):
        try:
            tr = MavlinkTransport(ep, baud=baud, live_commands_armed=False, auto_start=True)
        except Exception as exc:
            return {"ok": False, "connected": False, "detail": f"MAVLink init failed: {exc}"}
        try:
            deadline = time.time() + max(0.3, float(timeout_s))
            while time.time() < deadline:
                if tr.is_connected():
                    summary = tr.latest_telemetry().to_summary_dict()
                    return {
                        "ok": True,
                        "connected": True,
                        "detail": f"Live MAVLink heartbeat on {ep} (mode={summary['flight_mode']})",
                        "telemetry": summary,
                    }
                time.sleep(0.1)
            return {
                "ok": False,
                "connected": False,
                "detail": f"No MAVLink heartbeat received on {ep} within {timeout_s:.1f}s.",
            }
        finally:
            tr.close()

    if proto in ("http", "http_json"):
        try:
            tr_http = HttpTelemetryTransport(ep, timeout_s=timeout_s, auto_start=False)
            tr_http._poll_once()
            summary = tr_http.latest_telemetry().to_summary_dict()
            return {
                "ok": True,
                "connected": True,
                "detail": f"HTTP telemetry bridge reachable at {ep}",
                "telemetry": summary,
            }
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            return {"ok": False, "connected": False, "detail": f"HTTP endpoint unreachable ({exc})"}

    return {
        "ok": False,
        "connected": False,
        "detail": f"Protocol '{protocol}' uses offline mission export / EXIF ingest (no live RF link).",
    }
