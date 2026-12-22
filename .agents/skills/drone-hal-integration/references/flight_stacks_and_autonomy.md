# Flight Stacks & Autonomy Reference

Reference manual for `drone-hal-integration/SKILL.md` covering ArduPilot Copter, PX4 Autopilot, Betaflight, INAV, and DroneForge NimbusOS companion autonomy.

> **Workshop-II Guardrails:** `module_c/drone_hal.py` must remain firmware-agnostic (auto-detecting ArduPilot vs PX4 from MAVLink `HEARTBEAT`), keep top-level imports pure Python 3.10+ stdlib, enforce `is_connected() AND live_commands_armed=True` before any flight command, and rely on `module_b/module_b_edge.py` (`LocalFrame`) as the sole WGS84 source of truth.

---

## 1. ArduPilot Copter

### EKF3 Multi-IMU Parallel Core Selection & Source Sets
- EKF3 runs one independent Kalman filter core (lane) per active IMU (`EK3_IMU_MASK`), automatically switching to the healthiest lane based on innovation error ratios while preserving state continuity.
- Configure up to three sensor source sets (`EK3_SRC1_*`, `EK3_SRC2_*`, `EK3_SRC3_*`) switchable in-flight via RC aux switch (`RCx_OPTION = 90`) or Lua script:
  - **`EK3_SRC1_POSXY`:** `0`=None, `3`=GPS, `4`=Beacon, `6`=ExternalNav.
  - **`EK3_SRC1_VELXY`:** `0`=None, `3`=GPS, `4`=Beacon, `5`=OpticalFlow, `6`=ExternalNav, `7`=WheelEncoder.
  - **`EK3_SRC1_POSZ`:** `1`=Baro, `2`=RangeFinder, `3`=GPS, `4`=Beacon, `6`=ExternalNav.
  - **`EK3_OGN_HGT_MASK`:** Bitmask controlling which height sources align/adjust the EKF origin altitude. Setting **`EK3_OGN_HGT_MASK = 5`** (bits 0 + 2: Baro + RangeFinder) aligns EKF origin height cleanly when fusing downward rangefinder AGL over uneven solar terrain.

### `AUTOTUNE` & `QuikTune` Motor/PID Calibration
1. **Motor Linearization (Prerequisite):** Set **`MOT_SPIN_MIN`** (just above reliable motor spin-up, typically `0.10–0.15`), `MOT_SPIN_ARM`, `MOT_SPIN_MAX` (`0.95`), and **`MOT_THST_EXPO`** (`0.55–0.75` depending on prop size; linearizes throttle-to-thrust curve) plus `MOT_THST_HOVER` (`MOT_HOVER_LEARN = 2`).
2. **`QuikTune` (Lua Applet):** Rapidly converges baseline rate PIDs (`ATC_RAT_RLL/PIT/YAW_P/I/D`) during a single calm hover before full `AUTOTUNE`, preventing violent oscillations on newly built airframes.
3. **`AUTOTUNE` Mode:** Flies automated step-response twitches on roll, pitch, and yaw axes (`AUTOTUNE_AXES` bitmask) to optimize angle/rate gains and acceleration limits (`ATC_ACCEL_*_MAX`). Land while still in `AUTOTUNE` (or switch out and back) to save parameters.

### Precision Landing (`PLND_*`)
- Enable with **`PLND_ENABLED = 1`** and select the target backend via **`PLND_TYPE`**:
  - `1` = MAVLink Companion (`LANDING_TARGET` message, e.g., AprilTag/ArUco vision from RDK X5 or Jetson)
  - `2` = IR-LOCK (Pixy/IR beacon over I2C)
  - `3` = Gazebo SITL plugin
  - `4` = SITL simulated target
- Key tuning & safety parameters:
  - **`PLND_YAW_ALIGN`:** Aligns vehicle heading to the target's reported yaw (`0`=Disabled, `1`=Align during descent, `2`=Align before descending).
  - **`PLND_ALT_MAX` / `PLND_ALT_MIN`:** Altitude band (m AGL) where target corrections are applied (ignore noisy detections above max or camera occlusion below min).
  - **`PLND_STRICT`:** `0` = Opportunistic (land anyway if target lost), `1` = Strict (climb/retry search if target lost), `2` = Very Strict (never descend without fresh target lock).
  - **`PLND_OPTIONS`:** Bitmask enabling moving-platform velocity compensation, retry climb behavior, and rangefinder-optional landing.

### Sandboxed Lua Scripting
- Enable with **`SCR_ENABLE = 1`** and place `.lua` scripts on the SD card under **`APM/scripts/`**.
- Runs in a time-sliced, memory-isolated sandbox (configurable via `SCR_HEAP_SIZE`, `SCR_VM_I_COUNT`) suitable for custom sensor switching (e.g., `ahrs-source-gps-optflow.lua`), payload triggers, and mission monitors.
- **Hardware Floor:** Requires flight controllers with **`>= 2 MB` flash and `>= 80 kB` free RAM** (STM32 F7 / H7); **unavailable on STM32 F4** boards due to flash/RAM limits.

### Obstacle-Aware RTL & Path Planning (`OA_*`)
- **`OA_TYPE = 2` (Dijkstra):** Plans shortest safe graph path around static `FENCE` exclusion polygons and circular keep-out zones during `AUTO`, `GUIDED`, and `RTL`.
- **`OA_TYPE = 3` (Dijkstra + BendyRuler):** Combines global Dijkstra routing around static fences with local BendyRuler reactive path bending around dynamic proximity/LiDAR obstacles (configure `OA_MARGIN_MAX` and `OA_BR_LOOKAHEAD`).

---

## 2. PX4 Autopilot

### Architecture: Flight Stack vs Middleware
- **Flight Stack:** Guidance, navigation, and control (GNC) modules—state estimators (`ekf2`), flight mode managers (`navigator`, `flight_mode_manager`), position/attitude/rate controllers (`mc_pos_control`, `mc_att_control`, `mc_rate_control`), and control allocation (`control_allocator`).
- **Middleware:** Hardware device drivers (IMU, GNSS, ESC, rangefinder), internal **uORB** pub/sub messaging bus, external links (`mavlink`, `uxrce_dds_client`), parameter storage, logging (`logger` `.ulg`), and OS abstraction (NuttX RTOS on flight controllers, POSIX/Linux on companion & SITL).

### uORB Pub/Sub Bus
- Asynchronous, multi-producer / multi-consumer IPC defined by strongly typed `.msg` schemas under **`PX4-Autopilot/msg/`** (e.g., `VehicleLocalPosition.msg`, `TrajectorySetpoint.msg`, `ObstacleDistance.msg`).
- Modules publish/subscribe via `uORB::Publication` and `uORB::SubscriptionCallbackWorkItem` with low-latency lock-free rings and zero external serialization overhead.

### EKF2 State Estimator
- **SO(3) Error-State Extended Kalman Filter** operating on an IMU strapdown mechanization (orientation error parameterized on the $SO(3)$ tangent space).
- Uses a **FIFO delayed-fusion horizon** (`EKF2_DELAY_MAX`, per-sensor `EKF2_GPS_DELAY`, `EKF2_EV_DELAY`, `EKF2_OF_DELAY`, `EKF2_RNG_DELAY`): IMU samples are buffered and measurements are fused at their true historical timestamps, then state is propagated forward to current time via output-predictor tracking.

### Offboard Mode (Companion Autonomy)
- Requires a continuous **proof-of-life heartbeat at `>= 2 Hz`** (`OffboardControlMode` over uXRCE-DDS or `SET_POSITION_TARGET_LOCAL_NED` / `SET_ATTITUDE_TARGET` over MAVLink) **before** switching into `OFFBOARD` and throughout flight.
- Key failsafe & headless parameters:
  - **`COM_OF_LOSS_T`:** Timeout (seconds) before declaring offboard signal loss.
  - **`COM_OBL_RC_ACT`:** Action on offboard loss when RC is unavailable (e.g., `0`=Position, `1`=Altitude, `2`=Manual, `3`=Return, `4`=Land, `5`=Hold).
  - **`COM_RC_IN_MODE = 4`:** Disables RC receiver requirement entirely for autonomous companion-only / SITL testing (never use outdoors without an independent safety pilot or compliant termination link).

### Gimbal v2 Protocol Configuration
- **`MNT_MODE_IN` (Control Input):** `-1` = Disabled, `0` = RC, `1` = MAVLink_ROI (`DO_SET_ROI`), `4` = MAVLink_DO_MOUNT / Gimbal v2 Manager, `5` = Auto (accepts RC + MAVLink Gimbal v2).
- **`MNT_MODE_OUT` (Actuator Output):** `0` = AUX PWM servos, `2` = MAVLink Gimbal Device (smart gimbal over serial/UDP).

### Collision Prevention
- Consumes a **36-sector horizontal distance array** (`OBSTACLE_DISTANCE` MAVLink message / `ObstacleDistance` uORB topic, 10° per sector).
- Active in Position mode when **`MPC_POS_MODE`** uses acceleration-based smoothing (`3` = Smooth position or `4` = Acceleration-based).
- Core parameters & staleness failsafe:
  - **`CP_DIST`:** Minimum allowed distance (m) to obstacles (`< 0` disables Collision Prevention).
  - **`CP_DELAY`:** Sensor + pipeline latency compensation (`0.1–0.5 s`).
  - **`CP_GUIDE_ANG`:** Angular search cone (`~30°`) allowing the vehicle to slide around an obstacle rather than halting dead.
  - **`CP_GO_NO_DATA = 0`:** Blocks movement into sectors with missing/unmeasured range data (`1` permits movement into unknown sectors).
  - **Data-Loss Safety:** If `OBSTACLE_DISTANCE` data ages past **`> 0.5 s`**, PX4 commands **zero horizontal velocity**; if lost for **`> 5 s`**, PX4 triggers **`HOLD`** mode.

### Simulation: Gazebo & SIH
- **Gazebo (`gz-physics` / `gz-sim`):** Full physics + sensor SITL (`make px4_sitl gz_x500`) exposing MAVLink UDP `14540` (companion/HAL) and `14550` (QGC).
- **SIH (Simulator-In-Hardware):** Set **`SYS_HITL = 2`** to run the rigid-body multicopter/plane/tail-sitter dynamics model directly inside the real flight controller MCU—validating real NuttX scheduling, parameter sets, and MAVLink/RC I/O without spinning props or needing an external physics engine.

---

## 3. Betaflight (2025.12+)

- **Supported MCUs:** STM32 **F4 / F7 / G4 / H5 / H7**, Artery **AT32F435**, and Raspberry Pi **RP2350**.
- **Flight Plan & Autopilot:** Modern Betaflight (`2025.12+`) extends GPS Rescue into structured **Flight Plan & Autopilot** capabilities supporting GPS waypoint missions uploaded and monitored via Betaflight App, CLI, MAVLink, or **ELRS-MAVLink** links.
- **Companion Control (`MSP_SET_RAW_RC`):** External companion computers can inject synthetic RC stick channels (roll, pitch, throttle, yaw, AUX) over UART MSP using command code **`200` (`MSP_SET_RAW_RC`)** when `RX_MSP` or MSP override is configured.
- **SITL:** Built-in Software-In-The-Loop target (`make TARGET=SITL`) runs the Betaflight flight loop on Linux/WSL over UDP for automated MSP/CLI/filter/autopilot verification.

---

## 4. INAV (v9.1.0)

- **Vehicle Support:** Multirotors, fixed-wing aircraft, VTOLs, rovers, and submarines.
- **GNSS Arming Gate:** Requires **`>= 6` locked satellites** plus horizontal/vertical accuracy checks (**HDOP**, **EPH**, **EPV**) before allowing navigation-mode arming.
- **Core Navigation Modes:** `NAV ALTHOLD`, `NAV POSHOLD`, `NAV MC BRAKING`, `NAV COURSE HOLD`, `NAV CRUISE`, `NAV RTH`, and `NAV WP`.
- **Waypoint & RTH Parameters:**
  - `nav_wp_radius` (waypoint acceptance radius, cm) and `nav_wp_max_safe_distance` (maximum allowed distance to first/next waypoint).
  - **`nav_rth_alt_mode`:** `CURRENT`, `EXTRA`, `FIXED`, `MAX`, `ATLEAST`, `ATLEAST_LINEAR_DESCENT`, `LINEAR`.
- **Fixed-Wing Autoland Sequence:**
  1. Loiters in a **`>= 30 s` wind-estimation circle** to compute true wind vector.
  2. Selects among **4 configured landing approach directions** (best upwind alignment).
  3. Flies **downwind -> base leg (descending to `2/3` approach altitude) -> final approach** using **`Pitch2throttle`** energy control.
  4. Tracks **glide slope -> LiDAR rangefinder flare -> touchdown & auto-disarm**.
- **Geozones:** Supports inclusive Fly Zones (**`FZ`**) and exclusive No-Fly Zones (**`NFZ`**) as polygons or cylinders; requires flight controllers with **`> 512 KB` flash**.

---

## 5. DroneForge / NimbusOS (DF1 Companion Autonomy)

- **Architecture:** Companion-computer autonomy stack exchanging strongly typed **FlatBuffers** messages over **ZeroMQ** sockets:
  - Publish endpoint: **`DF_ZMQ_PUB_ENDPOINT`** (default `tcp://127.0.0.1:7771`)
  - Subscribe endpoint: **`DF_ZMQ_SUB_ENDPOINT`** (default `tcp://127.0.0.1:7772`)
- **Python SDK (`nimbusos_sdk.NimbusClient`):**
  - `latest_camera_frames(receive_hwm=1, max_drain=64)` — drains stale buffered frames to guarantee low-latency perception on the freshest image.
  - `publish_arm_state(...)` — requests arm/disarm state transitions through safety supervision.
  - `publish_autonomy_request(...)` — dispatches high-level actions (`takeoff`, `land`, `relative_waypoint`, `return_home`) with **`mode="override"`** (preempt current action) or **`mode="queue"`** (append sequentially), arrival tolerance **`threshold_m=0.05`**, and station dwell **`hold_time_s`**.
  - `publish_waypoint_speed(speed_mps)` — clamps autonomous transit speed within **`0.05..0.75 m/s`** for safe indoor/close-proximity inspection.
  - `publish_yaw_turn_command(...)` — relative or absolute heading rotation.
  - `publish_camera_overlay(box(...))` — draws bounding-box/telemetry annotations onto the operator live video feed.
- **CLI Inspection & Control Tools:**
  - `nimbusos-subscribe` — inspect live FlatBuffers telemetry topics on the ZMQ bus.
  - `nimbusos-arm` — arm/disarm command utility for bench & field checks.
  - `nimbusos-autonomy-request` — trigger takeoff, relative waypoints, hold, land, or return-home directly from the shell.
