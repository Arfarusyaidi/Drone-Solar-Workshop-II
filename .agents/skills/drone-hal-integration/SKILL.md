---
name: drone-hal-integration
description: >-
  Runbook for adding new drone airframes, camera payloads, autopilot telemetry
  transports (MAVLink 2.0, Gimbal v2, HTTP/JSON, ROS 2), or mission export
  formats (.plan, DJI WPML .kmz, .kml, .csv) to Drone-Solar-Workshop-II while
  preserving Jetson Orin Nano stdlib purity and flight-command safety gates.
---

# Universal Drone HAL Integration Guide

## Adding a New Drone / Camera Profile
1. Add the verified hardware entry to `DEFAULT_DRONE_PROFILES` in `module_c/drone_hal.py` (exact physical `sensor_width_mm`, `sensor_height_mm`, `focal_length_mm`, `image_w`, `image_h`, `gimbal_yaw_is_absolute`, `protocol`, `export_format`).
2. Confirm `dashboard/services/mission_db.py` seeds it via `INSERT OR IGNORE` (or add it live via **Settings → Drone Configuration → Register Custom Drone**).
3. Never set `has_thermal=1` to fabricate thermal fault classifications from RGB YOLO26n detections—it is hardware metadata only.

## Adding a New Telemetry Transport
1. Subclass `DroneTransport` in `module_c/drone_hal.py` and keep top-level imports **pure Python 3.10+ stdlib** (import SDKs like `pymavlink` lazily inside `connect()`).
2. Normalize telemetry into `DroneTelemetry` and provide `to_module_b_pose()` matching `module_b_edge.py` conventions (NED yaw 0°=North CW+, gimbal pitch −90°=nadir).
3. For MAVLink gimbals (PX4 / SIYI A8 Mini / ZR10), support both `GIMBAL_DEVICE_ATTITUDE_STATUS` (quaternion) and legacy `MOUNT_ORIENTATION`.
4. Always enforce the double safety gate (`is_connected()` AND `live_commands_armed=True`) before sending any `upload_mission`, `send_pause`, or `send_rth` command.

## Mission Export Format Mapping
- **ArduPilot / PX4 / Parrot:** QGroundControl `.plan` (`export_qgc_plan`)
- **DJI Enterprise (M3E / M3T / M30T / M350 RTK):** DJI WPML `.kmz` (`export_dji_wpml_kmz`)
- **Autel / Generic GIS:** KML 2.2 (`export_kml_plan`)
- **Litchi / Generic Waypoint Apps:** Waypoint CSV (`export_waypoint_csv`)
