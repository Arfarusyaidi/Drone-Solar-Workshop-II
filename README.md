# Solar Farm Mission Control — Autonomous UAV Inspection Platform

An integrated four-module autonomous solar farm drone inspection system combining **two-stage YOLO26n computer vision (Module A)**, **stdlib-only geospatial intelligence & multi-frame tracking (Module B)**, **flight telemetry, 3D avoidance & survey mission planning (Module C)**, and **solar plant analytics + a Guided 4-Step Streamlit 1.68 3D Tactical HUD Ground Control Station with Split-Screen Live Camera Vision & 3-Layer Zero-Dependency APIs (Module D / Dashboard)**.

---

## System Architecture

```text
  module_c/ (Flight Telemetry, 3D Avoidance & Survey Plan)
       │   └─ mission.json + survey bounds + double-gated MAVLink 2.0 HAL
       ▼
  module_a/ (YOLO26n Panel & Condition Detection — Aerial 2-Stage & Direct Stage-2)
       │   └─ Schema "1.0" JSON packets + live annotated frames (calibrated / OOD)
       ▼
  module_b/ (Stdlib-Only Georeferencing, Kalman Tracking, PureJsonGBDT & Constraints)
       │   └─ outputs/ (RFC 7946 GeoJSON, geo-state, constraints, SQLite DB)
       ▼
  dashboard/ & module_d/ (Streamlit 1.68 4-Step Guided GCS + Live Vision + Plant ML)
       │
       └── 3-Layer Pure-Stdlib APIs: Companion Edge (:8765) · Local GCS REST (:8000) · Open-Meteo Weather
```

- **Orchestrators & APIs:** [pipeline/run_current_pipeline.py](pipeline/run_current_pipeline.py) (PC/ground-station batch & live inference), [pipeline/stop_and_scan_controller.py](pipeline/stop_and_scan_controller.py) (dual-mode `FRONT` transit / `NADIR -90°` cluster Stop-and-Scan controller with Ultralytics / decoded RDK X5 BPU backends), [pipeline/monocular_depth_model.py](pipeline/monocular_depth_model.py) (Apache-2.0 `Depth-Anything-V2-Small` native PyTorch `.pth` / ONNX adapter with online metric scale anchoring & stereo-hole thin-pole fusion), [pipeline/jetson_edge_runner.py](pipeline/jetson_edge_runner.py) (headless NVIDIA Jetson + TensorRT + MAVLink + `--indoor-preview` onboard runner), [pipeline/gcs_sync_agent.py](pipeline/gcs_sync_agent.py) (pure-stdlib Companion Edge HTTP `:8765` with read-only `/live/*`), and [pipeline/gcs_rest_api.py](pipeline/gcs_rest_api.py) (pure-stdlib Local GCS REST API `:8000` with OpenAPI 3.1 + offline `/api/v1/docs`).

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

### 3. Spatial Field Workbench (Plan C), Live Camera Vision & 3-Layer API Suite
Built for high-contrast daylight and exhibition-booth clarity: collapsed sidebar by default (`~260 px` wider canvas), crisp `2 px` PV-silicon grid geometry, and a single-row **Instrument Rail** (**`1. Array`** → **`2. Plan`** → **`3. Fly & Cam`** → **`4. Review`**):
- **Closed-Loop Array Triage & Risk-to-Mission:** `Site Overview` leads with a poster-scale **Array Verdict Strip** (`DAMAGED · SOILED · NORMAL` + compact monospaced telemetry), **inline RGB panel crop evidence + 1-click Quick Triage** (`Confirm + Wash`, `Confirm + Replace`, `Clear` directly to SQLite), and Module D's flagged inverter clusters (`CLUSTER11`, `CLUSTER06`) with 1-click **Plan Targeted Inspection** pre-loading `Stop-and-Scan Targets` alongside a keyless, offline-safe **Open-Meteo Pre-Flight Weather Gate** (`GO / CAUTION / NO-GO / OFFLINE`).
- **Swappable Focus Live Drone Operations & Live Camera Vision:** Select **Live Drone Operations** (`Live drone telemetry (real-time)`) in **Mission Control** for a scoped 1 Hz **Tactical 3D HUD / Classic 2D** viewport paired with a 0.5 s `@st.fragment` **Live Camera Vision** panel featuring a 1-click **Viewport focus** switcher (`HUD 70%` | `50 / 50` | `Camera 75%` booth-prop mode), a poster-scale **Live Verdict Banner** (`DAMAGED` / `DIRTY OR SOILED` / `NORMAL` / `SCANNING — NO DEFECT` + calibrated `%` + FPS/ms) inside a `1 px` optical reticle, and setup controls tucked into a **`Camera & AI setup`** popover once streaming (`Companion HTTP :8765`, `Direct RTSP`, `USB / Webcam`, or 100% offline `Offline Exhibition Demo`; `Close-Up Bench (Direct Stage-2)` vs. `Aerial 2-Stage`; frozen `Calibrated SPDD-3K (T=0.5)` vs. `Conservative OOD (T=1.0, thr=0.50)` toggle; `Freeze / Resume` & `Save Snapshot`).
- **Honest Indoor `0-GPS` Bench Anchor & Full Double-Gated Drone Controls:** Renders a compact single-line monospaced `INDOOR BENCH ANCHOR (0-GPS)` status stamp (`0 sats` + live Roll/Pitch/Yaw/Gimbal/Battery) while keeping GPS-dependent commands safely locked, popover-tucked **Map Layers & Advanced** (`Thin-pole 3D demo`, `3D XYZ envelope`, `Clear track`), Pre-Flight Go/No-Go checklist, and double-gated flight/gimbal commands (`Upload Planned Mission`, `ROI`, `Clear ROI`, `NADIR/FORWARD`, `Set Indoor Local Origin`, `Pause / Hold`, `RTH`).
- **3-Layer Pure-Stdlib API Suite (Zero Extra Dependencies):**
  - **Companion Edge HTTP (`:8765`):** `python pipeline/gcs_sync_agent.py --serve --dir outputs/live_preview --port 8765` (`/manifest.json`, `/files/*`, read-only `/live/frame.jpg` & `/live/detections.json`).
  - **Local GCS REST API (`:8000`):** `python pipeline/gcs_rest_api.py --host 127.0.0.1 --port 8000` (OpenAPI 3.1 at `/api/v1/openapi.json`, offline interactive explorer at `/api/v1/docs`, authenticated `PATCH /api/v1/work-orders/{id}` via optional `SOLAR_SCOUT_API_TOKEN`).
  - **Open-Meteo Pre-Flight Weather (`dashboard/services/weather_service.py`):** Keyless wind/gust/rain/irradiance API with `2.5 s` timeout, `10 min` TTL cache, and graceful `OFFLINE` fallback.
- **Exhibition Booth Playbook:** See [docs/EXHIBITION_DEMO_RUNBOOK.md](docs/EXHIBITION_DEMO_RUNBOOK.md) for Jetson/RDK X5/Windows startup commands, 3-minute choreography, Wi-Fi drop recovery ladder, measured OOD diagnostic numbers, and Judge Q&A card.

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

### 5. Run the End-to-End Pipeline (CLI)
```bash
# Default batch results + recorded telemetry -> outputs/
python pipeline/run_current_pipeline.py

# Live YOLO26n inference on aerial images -> Module B -> outputs/
python pipeline/run_current_pipeline.py --images img1.jpg img2.jpg --pre-gate
```

### 6. Setup on NVIDIA Jetson Orin Nano (JetPack 6.1)
```bash
# Native JetPack 6.1 (L4T R36.4) venv + TensorRT FP16 export + offline bench test
bash scripts/setup_jetson_orin_nano.sh --export-tensorrt --bench-test
```
See the full JetPack 6.1 setup & field-readiness checklist in [docs/JETSON_ORIN_NANO_SETUP.md](docs/JETSON_ORIN_NANO_SETUP.md), wireless dongle / Pixhawk drone integration options in [docs/DRONE_INTEGRATION_ARCHITECTURE.md](docs/DRONE_INTEGRATION_ARCHITECTURE.md), and the booth operations guide in [docs/EXHIBITION_DEMO_RUNBOOK.md](docs/EXHIBITION_DEMO_RUNBOOK.md).

### 7. Run the Automated Reliability, API, Regression & E2E Test Suites
```bash
python tests/test_exhibition_vision_core.py
python tests/test_edge_sync_live.py
python tests/test_weather_and_hal_controls.py
python tests/test_gcs_rest_api.py
python tests/test_live_vision_service.py
python tests/test_exhibition_dashboard_e2e.py
python tests/test_system_suite.py
python tests/test_ai_reliability_suite.py
python tests/test_module_d_live_ml.py
python tests/test_obstacle_avoidance_3d.py
python tests/test_stop_and_scan.py
python tests/test_module_a_colab_pipeline.py
```

---

## Live AI & Reliability Summary (All 4 Modules)

| Module | Model / Engine | Key Verified Metrics |
|---|---|---|
| **Module A** (Vision Cascade & Live Bench) | Two-stage YOLO26n (`solar_panel_model_best.pt` → promoted `solar_defect_model_best.pt`) + crop gate (`min_crop_px=24`) + tuned 2×2 SAHI WBF (`tile_conf=0.55`) + Direct Stage-2 close-up mode + NLL temperature scaling (`T=0.5` frozen SPDD-3K / `Conservative OOD` live toggle) | **Promoted Stage-2 (`SPDD-3K` zero-leakage 2400/300/300 unseen test, 308 units):** **`mAP@50 = 0.896`** (`0.8956`), **`mAP@50-95 = 0.760`** (`0.7597`), **`99.34%` 3-class selective acc at `98.7%` coverage**, **`ECE = 0.0342`** (`0.1189 → 0.0342`), `NLL 0.1632 → 0.0981`, binary fault `P = 99.62%` / `F1 = 0.9906` · **Stage-1 (`kwmk` 60 4K UAV frames):** `mAP@50 = 0.1883`, tuned 2×2 SAHI WBF **`F1 = +0.0057`** (`0.2642 → 0.2699`, `-396` FPs vs base SAHI) |
| **Module B** (Geospatial Edge) | Pure-stdlib Kalman + RANSAC/DBSCAN + `PureJsonGBDT` track verifier (80 trees, Platt calibrated) + Hard Physics Safety Shield | **Standard mission holdout (`n=1,207`):** `Acc = 0.9901`, **`F1 = 0.9900`**, `ROC-AUC = 0.9995`, `ECE = 0.0106`, `99.50%` FP suppression · **High-conf ghost stress (`n=1,249`):** `F1 = 0.9934`, **`99.22%` stress FP suppression**, `42.31 µs/track` (`0.0` JSON parity error) |
| **Module C** (3D Avoidance AI) | Pure-stdlib `PureJsonRiskGBDT` + Safety Shield + `Depth-Anything-V2-Small` (24.8M, Apache-2.0, 99.2 MB `.pth` PyTorch / ONNX) | Holdout (`n=1,763`): `F1=0.9964`, `ROC-AUC=0.9987` · Closed-loop (5 unseen gauntlets): **0 collisions (100% safe)**, `5/5` goals, `12.43 µs/cand` |
| **Module D** (Plant ML) | `RandomForest` underperformance clf + `RidgeRegression` energy forecast (90% CI) + directional `StandardScaler → IsolationForest` Pipeline | Clf temporal holdout (`n=2,016`): `Acc=0.9911`, `F1=0.8676`, `ROC-AUC=0.9863` · Reg (`n=26`): `R²=0.9345`, `MAE=1,278 kWh` · Flags `CLUSTER11` & `CLUSTER06` while high-output `CLUSTER13` is properly excluded from P1 drone dispatch |

---

## Repository Directory Index

| Folder | Role | Documentation |
|---|---|---|
| [`module_a/`](module_a/) | Two-stage & direct Stage-2 YOLO26n solar panel & condition detection, EXIF/XMP parser, SPDD-3K zero-leakage builder, packet builder | [module_a/README.md](module_a/README.md) |
| [`module_b/`](module_b/) | Pure-stdlib geospatial engine, Kalman tracking, `PureJsonGBDT` verification, grid analysis & survey constraints | [module_b/README.md](module_b/README.md) |
| [`module_c/`](module_c/) | Flight telemetry CSV, 3D reactive avoidance, multi-vendor Drone HAL, survey planner & QGC/DJI/KML/CSV export | [module_c/README.md](module_c/README.md) |
| [`module_d/`](module_d/) | Solar plant & inverter historical analytics, clustering, forecasting & anomaly datasets | [module_d/README.md](module_d/README.md) |
| [`dashboard/`](dashboard/) | Streamlit 1.68 GCS UI (7 pages + 4-step workflow bar), **3D Tactical UAV HUD**, split-screen Live Vision, Weather Gate, SQLite/PDF services | [dashboard/README.md](dashboard/README.md) |
| [`pipeline/`](pipeline/) | End-to-end runner, headless Jetson TensorRT/MAVLink runner, Companion Edge HTTP (`:8765`), Local GCS REST API (`:8000`) | [pipeline/README.md](pipeline/README.md) |
| [`outputs/`](outputs/) | Active runtime outputs (GeoJSON, `geo_state`, constraints, SQLite DB, logs, reports, saved missions) | — |
| [`docs/`](docs/) | Exhibition demo runbook, repository function directory, architecture guides, master checklist & `.drawio` diagrams | [docs/EXHIBITION_DEMO_RUNBOOK.md](docs/EXHIBITION_DEMO_RUNBOOK.md) · [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) |
| [`tests/`](tests/) | 12 automated suites: vision core, edge sync, weather/HAL gates, REST API, live vision, 7-page `AppTest` E2E & AI reliability | [tests/test_exhibition_dashboard_e2e.py](tests/test_exhibition_dashboard_e2e.py) · [tests/test_system_suite.py](tests/test_system_suite.py) |
| [`archive/`](archive/) | Superseded legacy UI scripts preserved for historical reference | [archive/README.md](archive/README.md) |

---

## Key Engineering Guarantees
- **Honest Telemetry & Sensor Scope:** No live MAVLink telemetry or battery SoC is fabricated outside explicit `Legacy CSV replay (simulated)` mode; indoor `0-GPS` bench mode carries an unmistakable warning banner (`0 sats`); RGB visual detections never claim IR/thermal fault confirmation.
- **Double Safety Gate:** Every active MAVLink command (`Upload Mission`, `Pause / Hold`, `RTH`, `ROI`, `Clear ROI`, `Camera Mode`, `Set Indoor Local Origin`) requires both a fresh `LIVE` heartbeat (`<= 3.0 s`) and explicit operator `Safety Override` arming.
- **Zero Duplicate Geospatial Math & Pure-Stdlib Edge Invariant:** All coordinate projection, GSD/overlap calculations, and restricted-zone geometry run through pure-stdlib `module_b/module_b_edge.py`; `gcs_sync_agent.py`, `gcs_rest_api.py`, `weather_service.py`, `reactive_avoidance.py`, and `drone_hal.py` also enforce 100% Python 3.10+ stdlib-only imports (verified by AST tests).
