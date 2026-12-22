# Drone Communication Protocols & SDK Reference

Companion manual for `drone-hal-integration/SKILL.md` covering MAVLink 2.0, MAVSDK vs `pymavlink`, DroneCAN/OpenCyphal, and DJI Cloud API / WPML `.kmz`.

---

## 1. MAVLink 2.0 Protocol & Microservices
- **Source:** `https://mavlink.io/en/` | `https://github.com/mavlink/mavlink`
- **Packet Format & Signing:**
  - Binary protocol supporting up to **255-byte payloads**, message extension fields, routing, and backward compatibility with MAVLink 1.0 parsers.
  - **Packet Signing:** Optional **13-byte signature** appended to packets (`link_id` + 48-bit timestamp against replay attacks + SHA-256 hash using a shared 32-byte secret key).
  - **Security Caveat:** MAVLink 2.0 signing provides **authentication and tamper integrity only—NOT encryption** (payloads remain plaintext; tunnel over VPN/Tailscale/WireGuard if confidentiality is required).
- **Core Microservices (Stateful Point-to-Point Protocols):**
  - **Mission Protocol:** Reliable upload, download, and clearing of waypoints, geofences, and rally points with retransmission/ACK state machine.
  - **Command Protocol:** Packages remote actions (`COMMAND_LONG`, `COMMAND_INT`) with asynchronous `COMMAND_ACK` responses.
  - **Parameter Protocol:** Guaranteed read/write and full parameter list synchronization across components.
  - **Camera Protocol v2:** Photo/video capture, streaming config, zoom/focus, storage queries, and XML camera definition files for auto-generated GCS UIs.
  - **Gimbal Protocol v2:** Splits hardware (**Gimbal Device**) from arbitration/control (**Gimbal Manager**) so GCS and companion computers can request attitude/ROI tracking without conflicting.

---

## 2. MAVSDK-Python vs `pymavlink`

| Dimension | MAVSDK-Python (`mavlink/MAVSDK-Python`) | `pymavlink` (`ArduPilot/pymavlink`) |
|---|---|---|
| **Architecture** | High-level async gRPC client talking to a C++ `mavsdk_server` core | Low-level pure-Python direct serial/UDP/TCP MAVLink parser (`mavutil`) |
| **Core Abstractions** | Modular plugins: `Action` (`arm`, `takeoff`, `land`, `return_to_launch`), `Mission`, `Telemetry` (async streams), `Offboard` (~20 Hz heartbeat; stream >=1 setpoint before `start_offboard()`) | Raw MAVLink messages (`HEARTBEAT`, `COMMAND_LONG`, `DISTANCE_SENSOR`, `OPTICAL_FLOW_RAD`, `MISSION_ITEM_INT`) |
| **Autopilot Fit** | Best optimized for **PX4** companion autonomy and AI velocity/offboard tracking | **Universal / firmware-agnostic** across ArduPilot, PX4, QGC, and custom dialects |
| **Workshop II Rule** | Optional for PX4-specific companion prototypes | **Standard in `module_c/drone_hal.py`** (lazy-imported inside `connect()` to preserve stdlib purity) |

---

## 3. DroneCAN & OpenCyphal (Avionics Bus)
- **DroneCAN (`https://github.com/DroneCAN`, DSDL: `https://github.com/DroneCAN/DSDL`):**
  - Lightweight pub-sub CAN bus protocol (formerly UAVCAN v0) widely supported in ArduPilot and PX4.
  - Connects ESCs, GNSS/compass modules, airspeed sensors, rangefinders, and smart power modules over a noise-immune differential bus with dynamic node ID allocation and firmware updates over CAN.
- **OpenCyphal (`https://github.com/OpenCyphal`):**
  - Next-generation deterministic real-time vehicular protocol (formerly UAVCAN v1) targeting CAN FD and Ethernet with strict decentralized pub-sub and client-server semantics.

---

## 4. DJI Cloud API & WPML `.kmz` Mission Format
- **Source:** `https://developer.dji.com/doc/cloud-api-tutorial/en/`
- **Applicable Airframes:** DJI Enterprise fleet (M3E, M3T, M30/M30T, M300/M350 RTK, DJI Dock).
- **Archive Structure:**
  ```text
  mission.kmz
  └── wpmz/
      ├── res/            # Optional target images / custom assets
      ├── template.kml    # Global mission config, polygon/corridor template, RC-loss rules
      └── waylines.wpml   # Executable placemarks, heights, speeds, and actionGroups
  ```
- **Key WPML Fields:**
  - `wpml:missionConfig`: Global speeds, safe RTH altitude, aircraft/payload enum IDs, `exitOnRCLost`, `executeRCLostAction`.
  - `<Placemark>`: WGS84 `<point>`, monotonic `<wpml:index>` (from `0`), `<wpml:executeHeight>`, `<wpml:waypointSpeed>`, `<wpml:waypointHeadingParam>`.
  - `<wpml:executeHeightMode>`: `WGS84` (ellipsoid), `relativeToStartPoint` (takeoff-relative), or `realTimeFollowSurface` (terrain following on supported aircraft).
  - `<wpml:actionGroup>`: Triggers (`reachPoint`, `betweenAdjacentPoints`, `multipleTiming`, `multipleDistance`) driving actions (`takePhoto`, `startRecord`, `stopRecord`, `wpml:gimbalRotate`).
- **Coordinate & RTK Rules:**
  - WPML coordinates must always be **WGS84** (even if a web map renders GCJ-02).
  - Field execution of high-precision `WGS84` / mapping routes requires a **fixed RTK** lock (simulation debug mode bypasses RTK checks).
