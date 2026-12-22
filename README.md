# Solar Farm Mission Control — Autonomous UAV Inspection Platform

An integrated four-module autonomous solar farm drone inspection system combining **two-stage YOLO26n computer vision (Module A)**, **stdlib-only geospatial intelligence & multi-frame tracking (Module B)**, **flight telemetry & survey mission planning (Module C)**, and **solar plant analytics + a Streamlit 3D Tactical HUD Ground Control Station (Module D / Dashboard)**.

---

## System Architecture

```text
  module_c/ (Flight Telemetry & Survey Plan)
       │   └─ mission.json + survey bounds
       ▼
  module_a/ (YOLO26n Panel & Condition Detection)
       │   └─ Schema "1.0" JSON packets (bboxes, confidences, poses)
       ▼
  module_b/ (Stdlib-Only Georeferencing, Kalman Tracking & Constraints)
       │   └─ outputs/ (RFC 7946 GeoJSON, geo-state, constraints, SQLite DB)
       ▼
  dashboard/ & module_d/ (Streamlit 1.68 Tactical 3D HUD + Plant Analytics)
```

- **Orchestrators:** [pipeline/run_current_pipeline.py](pipeline/run_current_pipeline.py) (PC/ground-station batch & live inference), [pipeline/stop_and_scan_controller.py](pipeline/stop_and_scan_controller.py) (dual-mode `FRONT` transit / `NADIR -90°` cluster Stop-and-Scan controller with pluggable Ultralytics / RDK X5 BPU backends), and [pipeline/jetson_edge_runner.py](pipeline/jetson_edge_runner.py) (headless NVIDIA Jetson + TensorRT + MAVLink onboard runner).

---

## Quickstart

### 1. Install Dependencies (Ground Station + MAVLink)
```bash
python -m pip install -r requirements.txt
python -m pip install pymavlink pyserial   # Required for live MAVLink 2.0 / USB / radio / UDP links
```

### 2. Launch the Dashboard (Ground Control Station)
- **Windows (1-click):** Double-click [`start_dashboard.bat`](start_dashboard.bat)
- **Linux / macOS / Jetson:**
  ```bash
  ./start_dashboard.sh
  ```
- **Manual CLI:**
  ```bash
  python -m streamlit run dashboard/dashboard.py --server.port 8501
  ```

### 3. Live Drone Telemetry (Real-Time Map) & Simulation
Select **Live drone telemetry (real-time)** in the sidebar → **Mission Control** (or connect from **Settings → Drone Configuration**, which auto-switches to Live Telemetry mode).
- Features a scoped 1 Hz `@st.fragment` viewport, **Tactical 3D HUD** & **Classic 2D Operations**, Home (`H`) anchor, bounded breadcrumb trail + **Clear track**, manual pan override (no snap-back on 1 Hz ticks), no-`(0, 0)` GPS guard, heartbeat staleness states (`LIVE` ≤ 3 s → `STALE` → `LINK LOST`), **live anisotropic 3D XYZ safety envelope & detected 3D pole/obstacle overlay** (`Thin-pole 3D demo` toggle included), and double-gated flight commands (`Pause / Hold`, `RTH`, `ROI`, `upload_mission`).

### 4. Universal 3D XYZ Obstacle Avoidance & Thin-Pole Protection
Hardware-agnostic 3D avoidance across **Depth/RGB-D** (RealSense / OAK-D / MIPI Stereo), **2D/3D LiDAR**, **Rangefinder/Radar rings**, **Monocular RGB depth**, and **MAVLink proximity** (`pipeline/obstacle_perception_3d.py` → pure-stdlib `module_c/reactive_avoidance.py:SafetyEnvelope3D` + `LocalObstacleMap3D` → dual ArduPilot `OBSTACLE_DISTANCE_3D` & PX4 min-distance `OBSTACLE_DISTANCE` in `module_c/drone_hal.py`):
- **Anisotropic XYZ envelope** around the drone (`R_xy = 1.2 m` + velocity braking extension, tighter `R_z_up = 0.6 m`, larger `R_z_down = 1.0 m` for rotor downwash, `+0.25 m` tall-pole buffer).
- **Anti-aliasing thin-pole perception:** 3×3 speckle filter + 2nd-nearest order-statistic min-pooling (no mean-pooling washout) + RGB vertical-edge / stereo-hole booster + automatic tall-pole sidestep preference (`0.0 m` wasted vertical climb).
```bash
python module_c/sim_test.py --scenario thin_pole_gauntlet
```

**Option A — Built-in MAVLink Simulator (no drone or Linux needed):**
```bash
python pipeline/mavlink_sim_bridge.py --target udpout:127.0.0.1:14550 --rate 5.0 --emit-rangefinder --emit-optflow --loop
```
Connect the dashboard to `udp:0.0.0.0:14550`.

**Option B — Full ArduPilot Copter SITL on WSL2 Ubuntu (Windows):**
Clone ArduPilot in `~/ardupilot` (outside this repository) and stream MAVLink to your Windows host IP (`:14550` for Streamlit, `:14551` for QGroundControl):
```bash
WIN_IP=$(ip route show | awk '/default/ {print $3}')
cd ~/ardupilot/ArduCopter
../Tools/autotest/sim_vehicle.py \
  --vehicle ArduCopter --frame quad \
  --custom-location=2.3138,102.3190,25,0 \
  --out=udp:${WIN_IP}:14550 --out=udp:${WIN_IP}:14551 --console
```
Inside MAVProxy: `mode guided` → `arm throttle` → `takeoff 15` → `guided 2.3142 102.3195 15` → `mode rtl`.

**Real Hardware (`RDK X5` + mLRS + Tailscale):**
See [pipeline/rdk_x5_mavlink_router.conf.example](pipeline/rdk_x5_mavlink_router.conf.example) and [docs/DRONE_INTEGRATION_ARCHITECTURE.md](docs/DRONE_INTEGRATION_ARCHITECTURE.md).

### 4. Run the End-to-End Pipeline (CLI)
```bash
# Default batch results + recorded telemetry -> outputs/
python pipeline/run_current_pipeline.py

# Live YOLO26n inference on aerial images -> Module B -> outputs/
python pipeline/run_current_pipeline.py --images img1.jpg img2.jpg --pre-gate
```

### 5. Setup on NVIDIA Jetson Orin Nano (JetPack 6.1)
```bash
# Native JetPack 6.1 (L4T R36.4) venv + TensorRT FP16 export + offline bench test
bash scripts/setup_jetson_orin_nano.sh --export-tensorrt --bench-test
```
See the full JetPack 6.1 setup & field-readiness checklist in [docs/JETSON_ORIN_NANO_SETUP.md](docs/JETSON_ORIN_NANO_SETUP.md), and wireless dongle / Pixhawk drone integration options in [docs/DRONE_INTEGRATION_ARCHITECTURE.md](docs/DRONE_INTEGRATION_ARCHITECTURE.md).

### 7. Run the Automated Regression & E2E Test Suites
```bash
python tests/test_obstacle_avoidance_3d.py
python tests/test_stop_and_scan.py
python tests/test_system_suite.py
```

---

## Repository Directory Index

| Folder | Role | Documentation |
|---|---|---|
| [`module_a/`](module_a/) | Two-stage YOLO26n solar panel & condition detection, EXIF/XMP parser, packet builder | [module_a/README.md](module_a/README.md) |
| [`module_b/`](module_b/) | Pure-stdlib geospatial engine, Kalman tracking, verification, grid analysis & survey constraints | [module_b/README.md](module_b/README.md) |
| [`module_c/`](module_c/) | Flight telemetry CSV, telemetry diagnostics viewer, survey planner & QGC `.plan` export | [module_c/README.md](module_c/README.md) |
| [`module_d/`](module_d/) | Solar plant & inverter historical analytics, clustering, forecasting & anomaly datasets | [module_d/README.md](module_d/README.md) |
| [`dashboard/`](dashboard/) | Streamlit 1.68 GCS UI, 6 pages, **3D Tactical UAV HUD** (MapLibre + Three.js), Leaflet map, SQLite/PDF services | [dashboard/README.md](dashboard/README.md) |
| [`pipeline/`](pipeline/) | End-to-end batch/live runner & headless Jetson TensorRT/MAVLink runner | [pipeline/README.md](pipeline/README.md) |
| [`outputs/`](outputs/) | Active runtime outputs (GeoJSON, `geo_state`, constraints, SQLite DB, logs, reports, saved missions) | — |
| [`docs/`](docs/) | Repository function directory, development status log, master checklist & `.drawio` diagrams | [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) |
| [`tests/`](tests/) | Regression, SQLite lifecycle, failure scenarios & 6-page `AppTest` E2E suite | [tests/test_system_suite.py](tests/test_system_suite.py) |
| [`archive/`](archive/) | Superseded legacy UI scripts preserved for historical reference | [archive/README.md](archive/README.md) |

---

## Key Engineering Guarantees
- **Honest Telemetry & Sensor Scope:** No live MAVLink telemetry or battery SoC is fabricated outside explicit `Legacy CSV replay (simulated)` mode; RGB visual detections never claim IR/thermal fault confirmation.
- **Zero Duplicate Geospatial Math:** All coordinate projection, GSD/overlap calculations, and restricted-zone geometry run through `module_b/module_b_edge.py`.
- **Onboard-Ready Module B:** `module_b/module_b_edge.py` uses Python 3.10+ standard library only (enforced by automated AST import tests).
