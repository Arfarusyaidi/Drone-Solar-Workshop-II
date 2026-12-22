# Solar PV Inspection, Photogrammetry, Compliance & Repo Directory

Companion manual for `drone-hal-integration/SKILL.md` covering IEC TS 62446-3 solar inspection standards, RTK/RTCM3 geolocation, Remote ID/aviation regulations, and authoritative GitHub repositories.

---

## 1. Solar PV Drone Inspection Standard (IEC TS 62446-3)
- **Standard:** *IEC TS 62446-3:2017* — Outdoor infrared (IR) thermography for photovoltaic systems.
- **Mandatory Environmental & Operational Gates:**
  - **Plane-of-Array (POA) Irradiance:** **>= 600 W/m²** (stable sunlight).
  - **Wind Speed:** **<= 5 m/s** (< 4 Beaufort) to avoid convective cooling masking hotspots.
  - **Cloud Cover:** **<= 2 oktas** (minimal passing cloud transients).
  - **Electrical State:** PV plant must be under steady-state grid-connected load.
- **GSD & Overlap Requirements:**
  - **Thermal GSD:** **<= 3 cm/pixel** (minimum ~5 × 5 pixels across a single solar cell for reliable hotspot classification).
  - **RGB Visual GSD:** Sub-centimeter GSD captured alongside thermal to distinguish electrical faults from visual defects (cracked glass, delamination, snail trails, soiling, shading).
  - **Photogrammetry Overlap:** **70%–80%+ forward and side overlap** for orthomosaic stitching and string/module coordinate mapping.
  - **Honesty Guardrail (`Drone-Solar-Workshop-II`):** Never claim IR/thermal fault confirmation from RGB-only detections; `has_thermal` is strictly hardware metadata.

---

## 2. Centimeter-Level Geolocation (RTK, PPK & RTCM3)
- **Why Standard GPS Fails on Solar Farms:** 2–5 m consumer GPS error spans multiple adjacent 1 × 2 m PV modules, making ground-crew repair attribution unreliable.
- **RTK / RTCM3 Pipeline:**
  - Ground base station or NTRIP caster streams binary **RTCM3** corrections to the GCS / companion computer and into the autopilot via MAVLink **`GPS_RTCM_DATA`**.
  - Yields centimeter-level WGS84 image geotags for exact module-and-string mapping.

---

## 3. Remote ID, UTM & Aviation Regulatory Frameworks
- **ASTM F3411 & OpenDroneID:**
  - International standard for Direct Remote Identification (DRI) broadcasting drone ID, GPS position, altitude, velocity, and operator/control-station location locally over Wi-Fi / Bluetooth.
  - **MAVLink Integration:** Flight controllers feed Remote ID broadcast modules via the MAVLink **`OPEN_DRONE_ID_*`** message set.
- **Regional Compliance Quick-Reference:**
  - **Malaysia (CAAM):** Governed by Civil Aviation Regulations (**CAR 2016**) and Civil Aviation Directives (**CAD 6011**); requires appropriate **Authorisation to Fly (ATF)** / Unmanned Aerial Work approvals and alignment with CAAM's digital **UAS Traffic Management System (UAS-TMS)**.
  - **United States (FAA Part 107):** Standard Built-in Remote ID or ASTM F3411 broadcast module required for most operations.
  - **European Union (EASA):** Open/Specific category Direct Remote ID referencing **ASD-STAN prEN 4709-002** alongside ASTM F3411.

---

## 4. Curated Authoritative GitHub & Documentation Directory

| Domain | Project / Ecosystem | Official Repository / Docs |
|---|---|---|
| **Flight Stacks** | ArduPilot | `https://github.com/ArduPilot/ardupilot` \| `https://ardupilot.org/copter/` |
| **Flight Stacks** | PX4 Autopilot | `https://github.com/PX4/PX4-Autopilot` \| `https://docs.px4.io/main/en/` |
| **Flight Stacks** | Betaflight / INAV | `https://github.com/betaflight/betaflight` \| `https://github.com/iNavFlight/inav` |
| **Autonomy SDK** | DroneForge / NimbusOS | `https://github.com/droneforge` \| `https://github.com/Droneforge-Inc/NimbusOS-sdk-sandbox` \| `https://droneforge.gitbook.io/droneforge-docs` |
| **Protocols** | MAVLink / MAVSDK | `https://github.com/mavlink/mavlink` \| `https://github.com/mavlink/MAVSDK` \| `https://mavlink.io/en/` |
| **Protocols** | DroneCAN / OpenCyphal | `https://github.com/DroneCAN/DSDL` \| `https://github.com/OpenCyphal` |
| **GCS & Routing** | QGroundControl / mavlink-router | `https://github.com/mavlink/qgroundcontrol` \| `https://github.com/mavlink-router/mavlink-router` |
| **RF & ESC** | ExpressLRS / mLRS / AM32 | `https://github.com/ExpressLRS/ExpressLRS` \| `https://github.com/olliw42/mLRS` \| `https://github.com/AlmightyMouse/AM32-MultiRotor-ESC-FW` |
| **Digital Video** | OpenIPC / MediaMTX | `https://github.com/OpenIPC/firmware` \| `https://github.com/OpenIPC/majestic` \| `https://github.com/bluenviron/mediamtx` |
| **Simulation** | PegasusSimulator (Isaac Sim) | `https://github.com/PegasusSimulator/PegasusSimulator` |
| **Enterprise API** | DJI Cloud API / WPML | `https://developer.dji.com/doc/cloud-api-tutorial/en/` |
