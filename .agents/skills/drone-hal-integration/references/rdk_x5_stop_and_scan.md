# RDK X5 Hardware Integration & Cluster Stop-and-Scan Reference

Reference companion for `drone-hal-integration/SKILL.md`, capturing verified open-source drone hardware specifications and the finalized **Phase A Cluster Stop-and-Scan** implementation blueprint for `Drone-Solar-Workshop-II`.

---

## 1. Tested Drone Hardware & Locked Project Decisions

| Subsystem | Hardware / Setting | Engineering Rule in `Drone-Solar-Workshop-II` |
|---|---|---|
| **Onboard Companion** | D-Robotics **RDK X5** (8× Cortex-A55, **10 TOPS Bayes-E BPU**, Ubuntu 22.04, 2× MIPI CSI, 4× USB 3.0, CAN FD, 40-pin GPIO) | **Phase A:** Runs `mavlink-router` + local raw frame/telemetry logging. **Phase B:** Runs `.bin` BPU YOLO + `module_b_edge.py` directly onboard. |
| **Offboard Compute (Phase A)** | **NVIDIA Jetson Orin Nano 8GB** (or Laptop GCS) | Receives Hardware VTX video (USB/HDMI capture) + mLRS MAVLink 2.0; runs existing TensorRT FP16 / PyTorch YOLO26n + `ModuleBEdge` + Stop-and-Scan controller with zero model conversion. |
| **Autopilot FC** | ArduPilot Copter **or** PX4 *(firmware-agnostic)* | Auto-detect `autopilot` from `HEARTBEAT` (`MAV_AUTOPILOT_ARDUPILOTMEGA` vs `MAV_AUTOPILOT_PX4`); never hardcode single-stack assumptions. |
| **Navigation Sensors** | **GPS M10** + **Downward Rangefinder** + **Optical Flow** | Prefer valid downward `DISTANCE_SENSOR` AGL (`0.3–40 m`) over barometer in `to_module_b_pose()`. Parse `OPTICAL_FLOW_RAD` for hover stability diagnostics. In GPS-denied tests, anchor `SET_GPS_GLOBAL_ORIGIN`. |
| **Camera Mount** | **Dual-Mode (Front + Straight Down Nadir `-90°`)**, USB UVC webcam (exact sensor TBD) | **Front mode** during transit/obstacle awareness/ROI (Module A/B ingestion skipped). **Nadir `-90°` mode** during settled hover scan. Mark webcam intrinsics as placeholder until OpenCV checkerboard calibration (`fx, fy, cx, cy`). |
| **Telemetry & Video Links** | **mLRS** (LoRa 2.4 GHz / 915 MHz RC + MAVLink 2.0) + **Hardware VTX** + optional **Cellular/Tailscale** | Use `mavlink-router` (`Group` + `DeDuplicationPeriod`) to bond mLRS (local RF backup, `mavlinkx` mode) and Cellular/Tailscale (BVLOS IP + GCS sync). |
| **Mission Pattern** | **Cluster Stop-and-Scan** (`2×2` or `3×3` panels/stop) | Eliminates webcam motion blur while keeping full-array surveys within single-battery endurance. |

---

## 2. Verified Open-Source Repositories & Technical Specs

1. **mLRS (`https://github.com/olliw42/mLRS` | `olliw42/mLRS-docu`):**
   - Requires **MAVLink 2** (`SERIALx_PROTOCOL = 2`; MAVLink v1 unsupported). Typical 2.4 GHz throughput: ~3–5 kB/s alongside 50 Hz RC.
   - Enable **`Rx Ser Link Mode = mavlinkx`** for packet reframing + ~10–20% throughput compression on lossy RF links.
   - Supports **SiK Telemetry Replacement** (`Rx Snd RcChannel = off`, `Tx Ser Dest = serial/serial2`, `Tx Snd RadioStat = 1 Hz`).
2. **mavlink-router (`https://github.com/mavlink-router/mavlink-router`, Apache-2.0, `v4`):**
   - Multi-endpoint C++ router (`mavlink-routerd`) over UART, UDP (`Mode = normal` to Tailscale GCS IP `:14550`, or `Mode = server`), and TCP (default `:5760`).
   - Supports `Group` + `DeDuplicationPeriod` (ms) for redundant mLRS + Cellular/Tailscale links, `AllowMsgIdOut`/`BlockMsgIdOut` to throttle LoRa bandwidth, and onboard `.tlog` logging (`LogTelemetry = true`).
3. **D-Robotics RDK X5 (`https://github.com/D-Robotics/rdk_model_zoo`, `robot_dev_config`, `x5-hobot-spdev`):**
   - **Verified BPU Benchmarks (640×640 NV12, Bayes-E 10 TOPS):** YOLO11n **8.20–8.25 ms** (**121 FPS** 1-thread / **188 FPS** 2-thread); YOLOv8n **9.61 ms** (**103.8 FPS** BPU, **26.1 FPS** C++ end-to-end).
   - **Phase B Conversion (`.pt` → ONNX → `.bin`):**
     1. `export_monkey_patch.py --platform x5 --opset 11` (static batch-1 FP32 NCHW ONNX).
     2. `hb_mapper makertbin` (`rdkx5-yolo-mapper`, `march: bayes-e`, `input_type_rt: nv12`, `compile_mode: latency`, `optimize_level: O3`) → `.bin` loaded by `hbm_runtime.HB_HBMRuntime`.
   - **USB UVC Webcam:** Directly supported via OpenCV `cv2.VideoCapture('/dev/video*')` + BGR→NV12 conversion (`bgr_to_nv12_planes`) + `hbm_runtime`.
4. **QGroundControl Custom Build (`https://github.com/mavlink/qgroundcontrol`):**
   - Qt 6.12 + CMake + GStreamer; customize via `QGCCorePlugin` + QML overlay (`PreFlightCheckList.qml`, `adjustSettingMetaData`) rather than hard-forking core files. Runs alongside Streamlit GCS via `mavlink-router` UDP fan-out.
5. **Simulation (`PX4/PX4-Autopilot` / `ArduPilot/ardupilot` SITL + `https://github.com/PegasusSimulator/PegasusSimulator`):**
   - SITL + Gazebo Terminal exposes MAVLink UDP `14540` (companion/HAL) and `14550` (QGC) for mission/ROI/hover logic tests.
   - **PegasusSimulator** (NVIDIA Isaac Sim `v5.1.0` / `v4.5.1`) connects `PX4MavlinkBackend` on TCP `4560` (lockstep `250 Hz`) with photorealistic `MonocularCamera` + `Lidar` + `ROS2CameraGraph` to validate Module A + Module B over 3D solar farms.

---

## 3. Firmware-Agnostic MAVLink 2.0 Stop-and-Scan Reference

| Message / Command | ID | ArduPilot Copter Behavior | PX4 Multicopter Behavior |
|---|---|---|---|
| `MAV_CMD_NAV_WAYPOINT` | `16` | `param1` = integer hold seconds (max `65535`); `param2` unused (uses `WPNAV_RADIUS` / `WP_RADIUS_M`) | `param1` = `time_inside` hold seconds; acceptance radius governed by `NAV_ACC_RAD` |
| `MAV_CMD_DO_SET_ROI_LOCATION` | `195` | Points gimbal (or yaws vehicle nose if no yaw gimbal) at `(lat*1e7, lon*1e7, alt)` until `MAV_CMD_DO_SET_ROI_NONE` (`197`) | Same in Mission mode; clear with `197` |
| `DISTANCE_SENSOR` | `132` | Downward `PITCH_270` (`25`), `current_distance` in **cm**; used by `SURFTRAK_MODE` / `WPNAV_RFND_USE` | Maps to `DistanceSensor` uORB; `EKF2_RNG_CTRL = 1/2`, `MPC_ALT_MODE = 2` (Terrain Hold) |
| `OPTICAL_FLOW_RAD` | `106` | `EK3_SRC2_VELXY = 5` (switched via `RCx_OPTION=90` or Lua `ahrs-source-gps-optflow.lua`) | `EKF2_OF0_CTRL` fuses simultaneously with GPS (`EKF2_GPS_CTRL = 7`) + dead-reckoning fallback |

---

## 4. Finalized Phase A Cluster Stop-and-Scan Implementation Blueprint

When implementing this plan in `Drone-Solar-Workshop-II`, apply changes in this order:

1. **`module_c/drone_hal.py`:**
   - Add `RDK_X5_SOLAR_SCOUT` profile to `DEFAULT_DRONE_PROFILES` (`usb_uvc`, `mavlink_v2`, `qgc_plan`, placeholder webcam intrinsics).
   - Extend `DroneTelemetry` with `autopilot_type`, `rangefinder_agl_m`, `rangefinder_quality`, `optical_flow_quality`, `camera_mode` (`"FRONT"` | `"NADIR"`).
   - Parse `DISTANCE_SENSOR` (`132`, downward only) & `OPTICAL_FLOW_RAD` (`106`) in `MavlinkTransport._loop()`; prefer valid rangefinder AGL (`0.3–40 m`) in `to_module_b_pose()`.
   - Preserve `hold_time_s` (`param1`) and `accept_radius_m` (`param2`) in `upload_mission()`; add safety-gated `send_roi_location()` (`195`) and `send_roi_none()` (`197`).
2. **`module_c/mission_planner_adapter.py`:**
   - Extend `generate_route_from_constraints()` with `mission_pattern` (`"lawnmower"` | `"stop_and_scan_grid"` | `"stop_and_scan_targets"`), `hold_time_s=3.0`, `accept_radius_m=0.5`, `panels_per_stop=4` (default `2×2` cluster), and `enable_roi=False` using `module_b.LocalFrame`.
   - Update `compute_waypoint_metrics()` to add `num_stops * (hold_time_s + settle_s)` to `estimated_duration_s` and emit battery-endurance warnings against `max_flight_time_min`.
   - Update `export_qgc_plan()` to write `param1`, `param2`, and ROI items (`195` / `197`).
3. **`pipeline/stop_and_scan_controller.py` [NEW] & `pipeline/rdk_x5_mavlink_router.conf.example` [NEW]:**
   - State machine: `IDLE -> TRANSIT (camera=FRONT, skip AI) -> SETTLING (dist < accept_radius_m, speed < 0.15 m/s, rangefinder AGL stable) -> SCANNING (camera=NADIR -90°, capture K=3–5 frames -> YOLO26n -> ModuleBEdge) -> NEXT_STATION -> RTL`.
   - Pluggable backend: `--backend ultralytics` (Phase A Jetson/Laptop) and `--backend rdk_x5_bpu` (Phase B lazy `hbm_runtime`).
4. **`dashboard/views/plan_mission.py`:**
   - Add Flight Pattern selector (`Lawnmower Survey`, `Stop-and-Scan (Cluster Grid)`, `Stop-and-Scan (Flagged Panels)`), dwell time, cluster size, and ROI toggle (keep `run_sim=False`).
5. **`tests/test_stop_and_scan.py` [NEW]:**
   - Verify stdlib purity of `drone_hal.py`, `DISTANCE_SENSOR` AGL preference, cluster Stop-and-Scan route & endurance math, QGC `.plan` `param1`/`param2`/ROI export, and `StopAndScanController` zero-transit-ingestion behavior.

---

## 5. ArduPilot Copter SITL on WSL2 Ubuntu → Windows GCS Runbook

Run ArduPilot SITL inside **WSL2 Ubuntu** (never clone `ardupilot` inside the `Drone-Solar-Workshop-II` Git repo) and stream live MAVLink 2.0 UDP telemetry directly to the Windows Streamlit **Live drone telemetry (real-time)** map (`:14550`) and QGroundControl (`:14551`).

### One-Time Install (inside WSL2 Ubuntu)
```bash
sudo apt update && sudo apt install -y git python3-pip python3-venv python3-dev
cd ~
git clone --recurse-submodules https://github.com/ArduPilot/ardupilot.git
cd ~/ardupilot
Tools/environment_install/install-prereqs-ubuntu.sh -y
. ~/.profile
```

### Launch ArduCopter SITL & Forward to Windows Host
```bash
# Find Windows host IP reachable from WSL2
WIN_IP=$(ip route show | awk '/default/ {print $3}')
echo "Streaming MAVLink to Windows host: $WIN_IP"

cd ~/ardupilot/ArduCopter
../Tools/autotest/sim_vehicle.py \
  --vehicle ArduCopter \
  --frame quad \
  --custom-location=2.3138,102.3190,25,0 \
  --out=udp:${WIN_IP}:14550 \
  --out=udp:${WIN_IP}:14551 \
  --console
```
*(In `--out`, `:14550` feeds Streamlit Live Telemetry and `:14551` optionally feeds QGroundControl in parallel.)*

### Quick Autonomous Flight Test inside MAVProxy Console
```text
mode guided
arm throttle
takeoff 15
```
Then on Windows **Mission Control → Live drone telemetry (real-time)** (`udp:0.0.0.0:14550`), verify the live marker, Home (`H`) anchor, breadcrumb trail, `Pause / Hold`, and `Return to Home`. Stop `sim_vehicle.py` to verify `LIVE → STALE → LINK LOST` gating.
