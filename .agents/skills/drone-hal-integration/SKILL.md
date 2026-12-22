---
name: drone-hal-integration
description: >-
  Comprehensive drone engineering and HAL integration runbook for
  Drone-Solar-Workshop-II and general UAV development. Use for airframe/camera
  profiles, flight stacks (ArduPilot, PX4, Betaflight, INAV, DroneForge
  NimbusOS), protocols (MAVLink 2.0, DroneCAN, Cyphal, ROS 2 uXRCE-DDS, DJI
  WPML .kmz), propulsion/RF/video (LiPo vs Li-Ion 21700, DShot/ESC/harmonic
  notch, ExpressLRS, mLRS, OpenIPC/WFB-ng/RubyFPV), sensor fusion (GPS M10,
  RTK/PPK, rangefinder AGL, optical flow), Stop-and-Scan missions,
  photogrammetry, IEC TS 62446-3 solar PV inspection, failsafes, and Remote ID.
---

# Universal Drone HAL Integration Guide

## Adding a New Drone / Camera Profile
1. Add the verified hardware entry to `DEFAULT_DRONE_PROFILES` in `module_c/drone_hal.py` (exact physical `sensor_width_mm`, `sensor_height_mm`, `focal_length_mm`, `image_w`, `image_h`, `gimbal_yaw_is_absolute`, `protocol`, `export_format`).
2. Confirm `dashboard/services/mission_db.py` seeds it via `INSERT OR IGNORE` (or add it live via **Settings → Drone Configuration → Register Custom Drone**).
3. Never set `has_thermal=1` to fabricate thermal fault classifications from RGB YOLO26n detections—it is hardware metadata only.
4. For uncalibrated USB webcams, mark intrinsics as placeholder until OpenCV checkerboard calibration (`fx, fy, cx, cy`) is saved.

## Adding a New Telemetry Transport & Sensor Fusion
1. Subclass `DroneTransport` in `module_c/drone_hal.py` and keep top-level imports **pure Python 3.10+ stdlib** (import SDKs like `pymavlink` lazily inside `connect()`).
2. Normalize telemetry into `DroneTelemetry` and provide `to_module_b_pose()` matching `module_b_edge.py` conventions (NED yaw 0°=North CW+, gimbal pitch −90°=nadir).
3. Support firmware-agnostic **ArduPilot & PX4** MAVLink 2.0 (detect `autopilot` from `HEARTBEAT`):
   - **Gimbals:** `GIMBAL_DEVICE_ATTITUDE_STATUS` (quaternion) + legacy `MOUNT_ORIENTATION`.
   - **Rangefinder AGL:** `DISTANCE_SENSOR` (ID `132`, downward `PITCH_270` / `orientation=25`); prefer valid rangefinder AGL (`0.3–40 m`) over barometer in `to_module_b_pose()`.
   - **Optical Flow + GPS M10:** Parse `OPTICAL_FLOW_RAD` (ID `106`) alongside `GPS_RAW_INT` / `GLOBAL_POSITION_INT`. In GPS-denied tests, anchor a local origin (`SET_GPS_GLOBAL_ORIGIN`) before WGS84 commands.
4. Always enforce the double safety gate (`is_connected()` AND `live_commands_armed=True`) before sending any `upload_mission`, `send_pause`, `send_rth`, or `send_roi_location` command.
5. **MAVLink 2.0 `pymavlink` Signature Gotcha (`OPTICAL_FLOW_RAD`):** When sending `optical_flow_rad_send` in `pymavlink` (`MAVLINK20=1`, `dialect="all"`), enforce exact field order and types: `(time_usec: int, sensor_id: int, integration_time_us: int, integrated_x: float, integrated_y: float, integrated_xgyro: float, integrated_ygyro: float, integrated_zgyro: float, temperature_cdegC: int, quality_0_255: int, time_delta_distance_us: int, distance_m: float)`. Swapping `distance` and `time_delta_distance_us` raises `struct.error`.
6. **Live GCS Map Safety & Ergonomics (QGC / Mission Planner Standard):**
   - **No `(0, 0)` plotting:** Suppress vehicle map markers until a valid 3D GPS fix exists; surface `sats` and `fix_type` clearly while waiting.
   - **Heartbeat staleness states:** Track `last_heartbeat_ts` and transition `LIVE` (≤ 3 s) → `STALE` (3–10 s) → `LINK_LOST` (> 10 s); dim/freeze the marker and lock all flight commands whenever state is not `LIVE`.
   - **Bounded trail & Home separation:** Cap rolling breadcrumb buffers (`deque(maxlen=1500)` + displacement filter), expose a `Clear Track` control, and distinguish actual launch/armed Home (`H`) from offline planned Home.

## Tested Hardware & Dual-Mode Stop-and-Scan Pattern
- **Tested Airframe Stack:** Onboard **D-Robotics RDK X5** + Autopilot FC (ArduPilot/PX4) + **GPS M10** + **Rangefinder + Optical Flow** + **Hardware VTX** + **Dual-Mode Camera (Front transit / Nadir −90° scan)** + **mLRS** controller (`MAVLink 2.0`, `mavlinkx`).
- **Phased Compute Strategy:**
  - **Phase A (Default First):** RDK X5 onboard runs `mavlink-router` + local raw recording; **Offboard Jetson Orin Nano / Laptop** ingests VTX + mLRS MAVLink to run existing YOLO26n TensorRT/PyTorch + Stop-and-Scan controller.
  - **Phase B (Full Onboard):** Quantize YOLO26n `.pt` → ONNX → `.bin` (`hb_mapper`, `bayes-e`, `nv12`) and run `hbm_runtime` + `module_b_edge.py` directly on RDK X5.
- **Cluster Stop-and-Scan Missions:**
  - Generate hover stations per panel cluster (`2×2` / `3×3` panels, `MAV_CMD_NAV_WAYPOINT` `param1 = hold_time_s`, `param2 = accept_radius_m`), optional `MAV_CMD_DO_SET_ROI_LOCATION` (`195`) / `MAV_CMD_DO_SET_ROI_NONE` (`197`), and include hover dwell + settle overhead in battery endurance calculations.
  - Switch camera to **Nadir −90°** only during settled hover (`speed < 0.15 m/s`); keep **Front** mode for transit/obstacle awareness (skipping Module A/B ingestion during transit).
- For full GitHub/hardware specifications, `mavlink-router` + Tailscale templates, SITL/Isaac Sim notes, and the exact file-by-file implementation blueprint, read [references/rdk_x5_stop_and_scan.md](./references/rdk_x5_stop_and_scan.md).

## Mission Export Format Mapping
- **ArduPilot / PX4 / Parrot / mLRS:** QGroundControl `.plan` (`export_qgc_plan`, preserving `param1` hold time, `param2` accept radius, and `ROI` items)
- **DJI Enterprise (M3E / M3T / M30T / M350 RTK):** DJI WPML `.kmz` (`export_dji_wpml_kmz`)
- **Autel / Generic GIS:** KML 2.2 (`export_kml_plan`)
- **Litchi / Generic Waypoint Apps:** Waypoint CSV (`export_waypoint_csv`)

## Drone Engineering Reference Routing Table
Load only the reference manual relevant to the current task (`module_b/module_b_edge.py` `LocalFrame` remains the sole WGS84 source of truth in Workshop-II):

| Topic / Subsystem | Reference Manual | Key Coverage |
|---|---|---|
| RDK X5 & Stop-and-Scan | [rdk_x5_stop_and_scan.md](./references/rdk_x5_stop_and_scan.md) | RDK X5 BPU, `mavlink-router` + Tailscale, Phase A/B architecture, SITL/PegasusSimulator |
| Flight Stacks & Autonomy | [flight_stacks_and_autonomy.md](./references/flight_stacks_and_autonomy.md) | ArduPilot EKF3/Lua/PLND/OA-RTL, PX4 uORB/EKF2/Offboard/CP/SIH, Betaflight, INAV, NimbusOS |
| Protocols & Avionics | [protocols_and_avionics.md](./references/protocols_and_avionics.md) | MAVLink 2.0 signing & microservices, DroneCAN/Cyphal & CAN-FD, ROS 2 uXRCE-DDS/Zenoh, DJI WPML |
| Propulsion, RF & FPV | [propulsion_rf_and_fpv.md](./references/propulsion_rf_and_fpv.md) | LiPo vs Li-Ion 21700, DShot/BiDir/EDT, RPM & harmonic notch filters, ExpressLRS, mLRS, OpenIPC |
| Nav, Photogrammetry & Safety | [navigation_photogrammetry_and_safety.md](./references/navigation_photogrammetry_and_safety.md) | GNSS/RTK/PPK, GSD/overlap/blur, IEC TS 62446-3 solar PV, failsafes, geofences, Remote ID |

**Cross-Skill Links:** See global `ai-hardware-engineering` for Jetson/RDK X5/edge-AI compute sizing and `agentic-ai-architecture` for MCP/agentic orchestration safety gates over MAVLink/ROS 2.
