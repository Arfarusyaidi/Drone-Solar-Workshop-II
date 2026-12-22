# Navigation, Photogrammetry & Safety Reference

Reference manual for `drone-hal-integration/SKILL.md` covering GNSS/RTK/PPK positioning, photogrammetry geometry, IEC TS 62446-3 solar PV inspection standards, autopilot failsafe hierarchies, geofencing, and regulatory/Remote ID compliance.

> **Workshop-II Guardrails:**
> 1. **`module_b/module_b_edge.py` (`LocalFrame`)** is the **sole source of truth** for WGS84 ↔ local metre projections, GSD/overlap constraints, polygon/segment intersection, and GeoJSON validation—never re-implement `111_320 m/deg` math elsewhere.
> 2. **`outputs/module_b_inventory.geojson`** stores ground-level solar panels to be **inspected**, never tall obstacles to dodge by default.
> 3. **Honest Sensor Semantics:** Never fabricate live MAVLink/battery telemetry or claim IR/thermal fault confirmation from RGB YOLO26n detections (`has_thermal` in `module_c/drone_hal.py` is hardware metadata only).

---

## 1. GNSS / RTK / PPK & Photogrammetry Geometry

### Positioning Accuracy Tiers
| Method | Typical Horizontal Accuracy | Mechanism | Best Use Case |
|---|---|---|---|
| **Single-Point GNSS** (e.g., u-blox M10) | `~1–2 m` CEP | Standalone multi-constellation code phase (GPS/Galileo/BeiDou/GLONASS) | General transit, coarse array surveys (pair with downward rangefinder AGL for altitude) |
| **RTK (Real-Time Kinematic)** | **`~1–2 cm`** + 1 ppm | Real-time carrier-phase **RTCM3** corrections via NTRIP or local base station (`MAVLink GPS_RTCM_DATA`) | Tight row-following, repeatable Stop-and-Scan stations, direct georeferencing |
| **PPK (Post-Processed Kinematics)** | **`~1–2 cm`** + 1 ppm | Records raw UBX/RINEX carrier logs onboard + base station; solved post-flight | RF-noisy or BVLOS sites where live RTCM3 telemetry links drop out |

### Core Photogrammetry Equations
- **Ground Sampling Distance (GSD):**
  $$\text{GSD} = \frac{\text{alt} \times \text{sensor\_w}}{\text{focal\_len} \times \text{img\_w}}$$
  *(Keep length units consistent: e.g., `alt` in metres and `sensor_w`, `focal_len` in millimetres yields `GSD` in `m/px`; multiply by `100` for `cm/px`.)*
- **Survey Overlap Targets:**
  - **Front (longitudinal) overlap:** **`75–85%`**
  - **Side (lateral) overlap:** **`65–80%`**
  - *(Higher overlap improves tie-point matching over repetitive solar glass surfaces.)*
- **Motion Blur Limit:**
  $$\text{blur\_px} = \frac{\text{speed} \times \text{exposure}}{\text{GSD}}$$
  - Target **`blur_px <= 0.5–1.0 px`**. When camera exposure is slow (e.g., auto-exposure USB UVC webcams or overcast lighting), either raise shutter speed (`<= 1/1000 s`), reduce cruise speed, or switch to **Cluster Stop-and-Scan** hover stations (`speed < 0.15 m/s` before capture).

---

## 2. Solar PV Inspection Standards (IEC TS 62446-3)

IEC TS 62446-3 defines outdoor infrared thermography and visual inspection requirements for utility and commercial photovoltaic plants:

| Parameter | IEC TS 62446-3 Requirement | Engineering Rationale |
|---|---|---|
| **Plane-of-Array Irradiance** | **`>= 600 W/m^2`** | Ensures sufficient PV current flow so resistive hotspots, cell cracks, and bypass-diode faults produce measurable $\Delta T$. |
| **Thermal (LWIR) GSD** | **`<= 3 cm/px`** | Guarantees minimum `~5×5` thermal pixels across a standard cell so spot-size effect does not under-report peak hotspot temperature. |
| **RGB Visual GSD** | **`<= 0.5 cm/px`** | Resolves fine glass cracks, snail trails, delamination, soiling, bird droppings, and burn marks for root-cause correlation. |
| **Viewing Angle** | **`5–60 deg`** (avoid `0°` direct reflection & `> 60°` grazing angle) | Prevents specular sun/sky reflection off module glass while keeping glass thermal emissivity high and stable. |
| **Sensor Honesty Rule** | Separate RGB visual defects from LWIR thermal anomalies | In `Drone-Solar-Workshop-II`, RGB YOLO26n detections classify **visual surface anomalies only**—never emit thermal hotspot/diode confirmations without a calibrated radiometric LWIR payload. |

---

## 3. Failsafe Hierarchies, Geofencing & Compliance

### PX4 Failsafe Severity Ladder
PX4 enforces a strict monotonic severity hierarchy so a lower-priority condition can never override a higher-severity emergency:

`None < Warning < Hold < Return < Land < Disarm < Flight termination`

- **`COM_FAIL_ACT_T`:** Warning delay (seconds) given to the operator to intervene before an automated failsafe action executes.
- **`PWM_MAIN_FAILn`:** Explicit per-channel actuator output values commanded during `Flight termination` (e.g., motor cut + parachute deployment trigger).

### ArduPilot Core Failsafes
| Subsystem | Key Parameters | Default / Behavior |
|---|---|---|
| **RC / Throttle** | **`RC_FS_TIMEOUT`** (`1 s`), **`FS_THR_ENABLE`** | Triggers after 1 s lost RC (`0`=Disabled, `1`=Always RTL, `2`=Continue Mission, `3`=Always Land, `4`=SmartRTL or RTL, `5`=SmartRTL or Land) |
| **Battery (Low / Crit)** | **`BATT_LOW_VOLT`** (e.g., **`10.5 V`** for 3S, sustained **`> 10 s`** via `BATT_LOW_TIMER`), **`BATT_FS_LOW_ACT`** (`0–6`) | `0`=None, `1`=Land, `2`=RTL, `3`=SmartRTL or RTL, `4`=SmartRTL or Land, `5`=Terminate, `6`=Auto `DO_LAND_START`/RTL; pair with `BATT_CRT_VOLT` / `BATT_FS_CRT_ACT` |
| **GCS Telemetry** | **`FS_GCS_TIMEOUT`** (`5 s`), **`FS_GCS_ENABLE`** | Triggers if GCS `HEARTBEAT` stops for `> 5 s` while armed/flying |
| **EKF / Navigation** | **`FS_EKF_THRESH`** (`0.8`), **`FS_EKF_ACTION`** (`1–3`) | Fires when velocity/pos/compass variance exceeds threshold (`1`=Land, `2`=AltHold, `3`=Land even in Stabilize) |

### Geofencing
- **ArduPilot Fence:** Enable with **`FENCE_ENABLE = 1`**, configure **`FENCE_TYPE`** bitmask (Max Alt, Circle, Inclusion/Exclusion Polygons, Min Alt), buffer distance **`FENCE_MARGIN`** (m), and safe recovery geometry **`RTL_ALT_M`** + **`RTL_CONE_SLOPE`**.
- **INAV Geozones:** Inclusive `FZ` and exclusive `NFZ` polygons/cylinders (`> 512 KB` flash; see [flight_stacks_and_autonomy.md](./flight_stacks_and_autonomy.md)).
- **Workshop-II Software Gate:** `module_c/drone_hal.py` enforces **`is_connected() AND live_commands_armed=True`** before dispatching `upload_mission`, `send_pause`, `send_rth`, or `send_roi_location`.

### Remote ID & Regulatory Pre-Flight Checklists
- **OpenDroneID (`MAVLink OPENDRONEID`):** Implements ASTM F3411 / ASD-STAN prEN 4709-002 direct broadcast (Bluetooth 4/5 Legacy/Long-Range, Wi-Fi NaN, Wi-Fi Beacon) via `OPEN_DRONE_ID_BASIC_ID`, `LOCATION`, `SYSTEM`, `OPERATOR_ID`, `SELF_ID`, and `ARM_STATUS` pre-arm health check.
- **FAA Part 107 (US):**
  - MTOW `< 55 lb` (`25 kg`), Visual Line of Sight (VLOS), max `400 ft` (`122 m`) AGL (or within 400 ft of a structure).
  - Active Remote Pilot Certificate, LAANC / DroneZone controlled-airspace authorization, Remote ID broadcast verified, anti-collision lighting (`3 sm` visibility) for civil twilight/night ops.
- **CAAM Malaysia (CAD 6011):**
  - Authorization to Fly (ATF) / Permit to Fly required for commercial aerial work, MTOW `>= 20 kg`, or operations near controlled airspace/restricted zones.
  - **JUPEM** (Department of Survey and Mapping Malaysia) clearance required for aerial mapping/geospatial data acquisition over Malaysian territory; standard `120 m` (`400 ft`) AGL ceiling and airport separation rules.
- **EASA Open & Specific Categories (EU/UK-aligned):**
  - **Open (`A1`/`A2`/`A3`):** Class-marked aircraft (`C0–C6`), `< 25 kg`, `<= 120 m` AGL, VLOS, Operator Registration ID broadcast via Direct Remote ID.
  - **Specific:** Required for BVLOS, heavier payloads, or complex utility solar-farm ops via **STS** (Standard Scenario), **PDRA**, or full **SORA** risk assessment.
