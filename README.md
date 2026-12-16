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

- **Orchestrators:** [pipeline/run_current_pipeline.py](pipeline/run_current_pipeline.py) (PC/ground-station batch & live inference) and [pipeline/jetson_edge_runner.py](pipeline/jetson_edge_runner.py) (headless NVIDIA Jetson + TensorRT + MAVLink onboard runner).

---

## Quickstart

### 1. Launch the Dashboard (Ground Control Station)
- **Windows (1-click):** Double-click [`start_dashboard.bat`](start_dashboard.bat)
- **Linux / macOS / Jetson:**
  ```bash
  ./start_dashboard.sh
  ```
- **Manual CLI:**
  ```bash
  python -m streamlit run dashboard/dashboard.py --server.port 8501
  ```

### 2. Run the End-to-End Pipeline (CLI)
```bash
# Default batch results + recorded telemetry -> outputs/
python pipeline/run_current_pipeline.py

# Live YOLO26n inference on aerial images -> Module B -> outputs/
python pipeline/run_current_pipeline.py --images img1.jpg img2.jpg --pre-gate
```

### 3. Setup on NVIDIA Jetson Orin Nano (JetPack 6.1)
```bash
# Native JetPack 6.1 (L4T R36.4) venv + TensorRT FP16 export + offline bench test
bash scripts/setup_jetson_orin_nano.sh --export-tensorrt --bench-test
```
See the full JetPack 6.1 setup & field-readiness checklist in [docs/JETSON_ORIN_NANO_SETUP.md](docs/JETSON_ORIN_NANO_SETUP.md), and wireless dongle / Pixhawk drone integration options in [docs/DRONE_INTEGRATION_ARCHITECTURE.md](docs/DRONE_INTEGRATION_ARCHITECTURE.md).

### 4. Run the Automated Regression & E2E Test Suite
```bash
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
