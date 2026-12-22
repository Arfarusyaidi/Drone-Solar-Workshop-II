# Protocols & Avionics Reference

Reference manual for `drone-hal-integration/SKILL.md` covering MAVLink 2.0 wire format and microservices, DroneCAN vs Cyphal over CAN-FD, ROS 2 uXRCE-DDS & Zenoh bridges, and DJI Enterprise WPML `.kmz` mission archives.

> **Workshop-II Guardrails:** `module_c/drone_hal.py` keeps top-level imports pure Python 3.10+ stdlib (importing `pymavlink` lazily inside `connect()`), enforces `is_connected() AND live_commands_armed=True` before any flight command, and delegates all WGS84 ↔ metre math to `module_b/module_b_edge.py` (`LocalFrame`).

---

## 1. MAVLink 2.0 Wire Protocol & Microservices

### Packet Structure (`12–280 B` Unsigned; up to `293 B` Signed)
| Field | Size | Details |
|---|---|---|
| `magic` | 1 B | **`0xFD`** (MAVLink 2.0 start-of-frame marker) |
| `len` | 1 B | Payload length (`0–255 B`) **after** trailing zero-byte truncation |
| `incompat_flags` | 1 B | Must-understand flags; **`0x01` = `MAVLINK_IFLAG_SIGNED`** (13-byte signature appended) |
| `compat_flags` | 1 B | Advisory flags; unknown bits may be ignored safely |
| `seq` | 1 B | Monotonic packet sequence counter (`0–255`) for packet-loss tracking |
| `sysid` / `compid` | 2 B | Sender system ID (`1–255`) and component ID (`MAV_COMP_ID_*`) |
| `msgid` | 3 B | **24-bit** message ID (little-endian, `0–16,777,215`) |
| `payload` | `0–255 B` | Fields **reordered largest-to-smallest** (8B→4B→2B→1B, extension fields appended in XML order) + **trailing zero-byte truncation** (at least 1 byte kept if all-zero on some parsers, standard truncates to 0) |
| `checksum` | 2 B | **`CRC-16/MCRF4XX`** over bytes `1..(9+len)` plus the message-specific **`CRC_EXTRA`** byte (verifies schema compatibility) |
| `signature` | 13 B *(opt)* | Present iff `incompat_flags & 0x01` |

### 13-Byte SHA-256 Packet Signing
- Layout: **`linkID` (8-bit)** + **48-bit monotonic timestamp** (in **`10 us`** ticks since `2015-01-01 00:00:00 UTC`, Unix epoch **`1420070400`**) + **48-bit truncated SHA-256** (`sha256(secret_key[32] || header || payload || crc || linkID || timestamp)[:6]`).
- **Security Property:** Signing **authenticates sender integrity and prevents replay attacks** (monotonic per-`linkID` timestamp window), but **does NOT encrypt the payload**. For confidentiality over IP/LTE, tunnel MAVLink over WireGuard/Tailscale or use encrypted RF links (ExpressLRS/OpenIPC libsodium).

### Core MAVLink 2.0 Microservices
| Microservice | Key Messages / Commands | Engineering Notes |
|---|---|---|
| **Command** | `COMMAND_INT` (75), `COMMAND_LONG` (76), `COMMAND_ACK` (77) | Prefer `COMMAND_INT` for lat/lon (`int32 * 1e7`) to avoid float32 precision loss (~1.1 m error). Always await `COMMAND_ACK`. |
| **Mission** | `MISSION_COUNT`, `MISSION_REQUEST_INT`, `MISSION_ITEM_INT`, `MISSION_ACK` | Supports **3 distinct plans** via **`MAV_MISSION_TYPE`**: `0` = Mission, `1` = Geofence, `2` = Rally Points. |
| **Parameter & Param-over-FTP** | `PARAM_REQUEST_LIST`, `PARAM_VALUE`, `PARAM_SET` | For high-parameter-count FCs (1,000+ params on ArduPilot/PX4), prefer **Parameters-over-FTP** (`@PARAM/param.pck`) to download in seconds over lossy LoRa/mLRS links. |
| **Camera v2** | `CAMERA_INFORMATION`, `CAMERA_SETTINGS`, `CAMERA_IMAGE_CAPTURED` | Uses **XML Camera Definition** files (fetched via HTTP or MAVLink FTP) to expose exposure, white balance, and lens controls dynamically to GCS. |
| **Gimbal v2** | `GIMBAL_MANAGER_INFORMATION`, `GIMBAL_MANAGER_SET_ATTITUDE`, `GIMBAL_DEVICE_ATTITUDE_STATUS` | Splits **Gimbal Manager** (autopilot/arbitrator) from **Gimbal Device** (physical mount); supports multi-client control & quaternion attitude reporting. |
| **FTP** | `FILE_TRANSFER_PROTOCOL` (110) | Burst-read/write filesystem access for logs, Lua scripts (`APM/scripts/`), Camera XML definitions, and parameter packs. |
| **Tunnel** | `TUNNEL` (385) | Transports up to 128 B opaque vendor/custom payloads (`payload_type`) through standard MAVLink routers. |
| **Precision Landing** | `LANDING_TARGET` (149) | Delivers angular/3D target offsets (AprilTag/IR-LOCK) from companion computer to FC estimator (`PLND_TYPE = 1`). |
| **Obstacle Avoidance** | `OBSTACLE_DISTANCE` (330) | Sends 1D/360° range array (`distances[72]`, cm) for PX4 Collision Prevention & ArduPilot BendyRuler. |
| **Remote ID** | `OPEN_DRONE_ID_*` (12900–12919) | Carries ASTM F3411 / ASD-STAN broadcast fields (`BASIC_ID`, `LOCATION`, `SYSTEM`, `OPERATOR_ID`, `ARM_STATUS`). |
| **Time Sync** | `TIMESYNC` (111) | Round-trip nanosecond timestamp exchange aligning companion computer (RDK X5 / Jetson) clocks with FC boot time for accurate camera-pose interpolation. |

---

## 2. DroneCAN (vs Cyphal) & CAN-FD Avionics Bus

### DroneCAN v1 vs Cyphal
- **DroneCAN v1** is the community continuation of **UAVCAN v0** and is the production standard across ArduPilot, PX4, CubePilot, Here GNSS, and smart ESC/BMS ecosystems today.
- **Cyphal** (formerly **UAVCAN v1**) is a clean-sheet successor with redesigned port-ID addressing, session transfer semantics, and DSDL v1 syntax; it is **not wire-compatible** with DroneCAN v1 on the same bus without isolation/bridging.

### 29-Bit Extended CAN ID & Tail Byte
- **Broadcast Frame:** `[Priority:5 | MessageTypeID:16 | ServiceNotMessage=0:1 | SourceNodeID:7]`
- **Anonymous Frame** (unallocated node, `SourceNodeID = 0`): `[Priority:5 | Discriminator:14 | MessageTypeID(low 2 bits):2 | ServiceNotMessage=0:1 | SourceNodeID=0:7]`
- **Service Frame (Req/Resp):** `[Priority:5 | ServiceTypeID:8 | RequestNotResponse:1 | DestinationNodeID:7 | ServiceNotMessage=1:1 | SourceNodeID:7]`
- **Tail Byte (last byte of every CAN payload):** `[SoT:1 | EoT:1 | Toggle:1 | TransferID:5]` — handles single-frame (`SoT=1, EoT=1`) and multi-frame reassembly (`Toggle` flips per frame; `TransferID` increments per transfer; 16-bit CRC-16/CCITT-FALSE prepended to multi-frame payload).

### CAN-FD Operation
- Expands payload from 8 B to **64-byte frames** (drastically reducing multi-frame splitting overhead for GNSS, AHRS, and ESC arrays).
- **No Tail Array Optimization (TAO)** on CAN-FD frames (array lengths are always explicit where required by CAN-FD DroneCAN rules).
- **Bit Rate Switching (BRS):** Arbitration header runs at **`1 Mbps`** while the data payload switches to **`1 / 2 / 4 / 5 / 8 Mbps`** (typically `4` or `5 Mbps` on avionics harnesses).

### Dynamic Node ID Allocation (DNA)
- Supports **`0`** (static node IDs only), **`1`** (single centralized allocator, usually the FC), or **`3`** (redundant Raft-style quorum allocators).
- Unallocated peripherals send anonymous transfers on **`uavcan.protocol.dynamic_node_id.Allocation` (Message ID `1`)** exchanging their 128-bit hardware unique ID in stages until assigned a 7-bit Node ID (`1–125`).

### Standard DroneCAN DSDL Message & Service IDs
| DSDL Type | ID | Kind | Purpose / Key Fields |
|---|---|---|---|
| `uavcan.protocol.dynamic_node_id.Allocation` | `1` | Msg | Dynamic Node ID Allocation handshake |
| `uavcan.protocol.GetNodeInfo` | `1` | Svc | Hardware/firmware versions, unique ID, node name |
| `uavcan.protocol.NodeStatus` | `341` | Msg | Uptime, health (`OK/WARN/ERROR/CRIT`), mode (`OPERATIONAL/MAINT/SW_UPDATE`) |
| `uavcan.equipment.ahrs.Solution` | `1000` | Msg | Orientation quaternion + angular velocity |
| `uavcan.equipment.ahrs.MagneticFieldStrength` / `2` | `1001` / `1002` | Msg | 3-axis magnetometer (`1002` adds `sensor_id` for multi-compass) |
| `uavcan.equipment.air_data.*` | `1020/1021/1025/1027/1028` | Msg | TrueAirspeed (`1020`), IndicatedAirspeed (`1021`), RawAirData (`1025`), StaticPressure (`1027`), StaticTemperature (`1028`) |
| `uavcan.equipment.esc.RawCommand` | `1030` | Msg | Array of signed **`int14` `[-8192, 8191]`** throttle commands |
| `uavcan.equipment.esc.RPMCommand` | `1031` | Msg | Closed-loop target RPM array |
| `uavcan.equipment.esc.Status` | `1034` | Msg | Voltage, current, temperature, RPM, error count per ESC |
| `uavcan.equipment.range_sensor.Measurement` | `1050` | Msg | Downward LiDAR/radar AGL distance & reading type |
| `uavcan.equipment.gnss.Fix2` | `1063` | Msg | High-precision lat/lon/alt, NED vel, PDOP, covariance, status |
| `uavcan.equipment.power.PrimaryPowerSupplyStatus` | `1090` | Msg | Main rail voltage, hours to empty, external power presence |
| `uavcan.equipment.power.BatteryInfo` | `1092` | Msg | Smart BMS voltage, current, temp, SoC %, SoH %, remaining Wh |

### Physical Layer & Avionics Wiring Rules (ISO 11898-2)
- **Topology:** Strict **daisy-chain** twisted pair (`CAN_H` / `CAN_L`); **no star/T-stub junctions**. Maximum allowed tap/stub length is **`0.3 m`**.
- **Termination:** Exactly two **`120 ohm`** resistors—one at each physical end of the bus (measure **`~60 ohm`** between `CAN_H` and `CAN_L` unpowered).
- **Max Bus Length vs Bitrate:** `1000 kbps -> 40 m`, `500 kbps -> 100 m`, `250 kbps -> 250 m`, `125 kbps -> 500 m`.
- **Standard Connectors:** **DE-9** (industrial/UAVCAN standard, `24 V / 3 A`), **M8 5-pin** (rugged IP67 aerospace), **Micro JST-GH 4-pin** (Pixhawk Dronecode standard, **`5 V / 1 A`** power + `CAN_H`/`CAN_L`/`GND`).

---

## 3. ROS 2 uXRCE-DDS & Zenoh

- **Bridge Architecture:** PX4 runs the lightweight **`uxrce_dds_client`** module onboard, communicating over high-speed UART (e.g., `921600`–`3000000` baud) or Ethernet/UDP with **`MicroXRCEAgent`** on the companion computer (RDK X5 / Jetson Orin Nano), exposing uORB topics natively in the ROS 2 DDS graph.
- **Topic Mapping & Definitions:** Enabled publications/subscriptions are declared in **`dds_topics.yaml`** inside `PX4-Autopilot/src/modules/uxrce_dds_client/` and matched against the **`PX4/px4_msgs`** ROS 2 package.
- **PX4 v1.16+ Message Translation Node:** Official translation node converts between PX4 internal message schema revisions and stable ROS 2 topic versions, preventing version lockstep breakage when upgrading PX4 firmware independently of companion autonomy containers.
- **Zenoh Alternative (`rmw_zenoh` / `zenoh-bridge-ros2dds`):** Replaces DDS multicast peer discovery with a routed pub/sub mesh—dramatically reducing discovery traffic and preventing connection drops across Wi-Fi, 4G/5G cellular, Tailscale VPN, or multi-drone swarms.

---

## 4. DJI Enterprise WPML (Cloud API v1.23 / `wpmz/1.0.2`)

Used by `module_c/mission_planner_adapter.py` (`export_dji_wpml_kmz`) for DJI M3E, M3T, M30T, and M350 RTK.

- **`.kmz` Archive Structure:** Standard ZIP archive containing:
  - `wpmz/template.kml` — High-level parametric mission template (edited by Pilot 2 / FlightHub 2).
  - `wpmz/waylines.wpml` — Compiled, executable per-waypoint trajectory & action script flown by the aircraft.
  - `wpmz/res/` — Optional embedded reference media (e.g., `orientedShoot` target thumbnails).
- **`missionConfig` Block:** Global mission envelope (`flyToWaylineMode`, `finishAction` e.g. `goHome`, `exitOnRCLost`, `takeOffSecurityHeight`, `globalTransitionalSpeed`, `droneInfo`, `payloadInfo`).
- **Template Types:**
  - `waypoint` — Freeform 3D waypoint inspection routes.
  - `mapping2d` — Nadir orthomosaic lawnmower grids (solar-farm visual/thermal mapping).
  - `mapping3d` — 5-direction oblique capture (**5 sub-folders**: 1 nadir + 4 orthogonal oblique passes) for 3D reconstruction.
  - `mappingStrip` — Linear corridor surveys (power lines, pipelines, perimeter fences).
- **`heightMode` Options:** `EGM96` (orthometric MSL), `relativeToStartPoint` (takeoff-relative), `aboveGroundLevel` (DEM-based AGL), `realTimeFollowSurface` (live radar/vision terrain following).
- **`positioningType`:** `GPS`, `RTKBaseStation` (D-RTK 2/3), `QianXun` (network RTK), `Custom` (NTRIP).
- **Waypoint Action Vocabulary:** `takePhoto`, `startRecord` / `stopRecord`, `gimbalRotate`, `gimbalEvenlyRotate` (smooth pitch sweep between waypoints), `hover`, `orientedShoot` (repeatable framing from saved pose/lens), `panoShot`, and **`payloadLensIndex`** (`wide`, `zoom`, `ir`, `visable` [sic in WPML schema]).
- **LiDAR Payload Settings (Zenmuse L1/L2):** `returnMode` (`singleReturnFirst`, `dualReturn`, `tripleReturn`), **`samplingRate`** (`60000–240000 Hz`), `scanningMode` (`repetitive` vs `nonRepetitive`).
- **IMU Calibration:** Set **`caliFlightEnable = 1`** to insert automated figure-8 / acceleration IMU calibration legs at the start/end of LiDAR and high-accuracy RTK mapping missions.
