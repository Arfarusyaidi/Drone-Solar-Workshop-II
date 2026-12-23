# Solar Farm Mission Control — Project Structure & Function Directory

Quick-reference guide for navigating every folder, module, and callable function in the repository.

---

## 1. Repository Layout

```text
Drone-Solar-Workshop-II/
├── README.md                                  # Root project overview, architecture, quickstart & module links
├── start_dashboard.bat / start_dashboard.sh   # 1-click Windows & Linux/Jetson startup scripts
├── requirements.txt                           # Ground-station / VS Code dependencies
├── requirements_jetson.txt                    # Headless NVIDIA Jetson onboard dependencies
├── pyrightconfig.json                         # Editor import paths (VS Code / Pylance / Pyrefly)
├── .streamlit/config.toml                     # Daylight Engineering + Dark theme config
├── .vscode/settings.json                      # Portable VS Code Python extraPaths
│
├── module_a/                                  # MODULE A — Object & Defect Detection (YOLO26n Cascade)
│   ├── README.md                              # Module A documentation & live validation metrics
│   ├── module_a_pipeline.py                   # Inference engine, crop gate, SAHI tiling, calibration, Module B stream
│   ├── evaluate_module_a.py                   # Audit, kwmk Stage-1 val, SPDD-3K Stage-2 alignment & NLL calibration
│   ├── models/                                # calibration.json & module_a_metrics.json
│   ├── solar_panel_model_best.pt              # Model 1 weights (single-class solar panel detector)
│   ├── solar_defect_model_best.pt             # Model 2 weights (7-class condition classifier)
│   ├── module_a_all_results.json              # Real batch inference output
│   └── Solar_AI_Environment.ipynb             # Original notebook
│
├── module_b/                                  # MODULE B — Geospatial Intelligence & Tracking (Stdlib-Only)
│   ├── README.md                              # Module B conventions, GBDT verifier & packet contract
│   ├── module_b_edge.py                       # Direct georeferencing, Kalman tracking, PureJsonGBDT + safety shield
│   ├── geo_verifier_model.py                  # Offline scikit-learn trainer & pure-JSON tree exporter
│   ├── models/                                # track_verifier_model.json & module_b_metrics.json
│   └── examples/                              # Reference schemas & SyntheticFarm selftest outputs
│
├── module_c/                                  # MODULE C — Flight Telemetry, Survey Planning & 3D Avoidance AI
│   ├── README.md                              # Module C telemetry, planner, Depth-V2 & risk model docs
│   ├── module_c_view.py                       # [CORE] Module C telemetry, attitude & opt-in 3D sim replay view
│   ├── mission_planner_adapter.py             # Boundary -> Module B constraints -> route, avoidance preview & QGC .plan
│   ├── reactive_avoidance.py                  # Pure-stdlib 3D LiDAR-orb & safety-shielded PureJsonRiskGBDT planner
│   ├── avoidance_risk_model.py                # Offline trainer over 3D gauntlets & closed-loop benchmark
│   ├── models/                                # avoidance_risk_model.json, module_c_metrics.json & depth_anything_v2_vits.pth
│   ├── sim_test.py                            # Pure-stdlib 3D mission avoidance simulator (uses module_b LocalFrame)
│   ├── run_3d_sim.py                          # Standalone Matplotlib 3D reactive avoidance debugger
│   └── data/
│       └── 2_drone_telemetry_per_frame.csv    # Recorded drone flight telemetry stream
│
├── module_d/                                  # MODULE D — Solar Plant & Inverter Analytics
│   ├── README.md                              # Module D analytics, live ML & dataset documentation
│   ├── plant_ml_engine.py                     # RandomForest clf, Ridge reg (90% CI) & directional IsolationForest Pipeline
│   ├── models/                                # plant_ml_bundle.joblib & plant_ml_metrics.json
│   ├── module_d_backup.py                     # [CORE] Module D solar plant & inverter analytics view
│   └── data/                                  # All 8 plant/inverter CSV/XLSX/JSON datasets
│
├── dashboard/                                 # GROUND CONTROL STATION — Streamlit 1.68 UI & 3D Tactical HUD
│   ├── README.md                              # Dashboard architecture, 6 pages, CCv2 HUD & state rules
│   ├── dashboard.py                           # PRIMARY ENTRY POINT: `streamlit run dashboard/dashboard.py`
│   ├── components/                            # Interactive CCv2 custom map & HUD components
│   │   ├── tactical_hud_component.py          # MapLibre GL 5.2 + AWS Terrarium 3D DEM + Three.js UAV HUD
│   │   └── geo_map_component.py               # Bi-directional Leaflet satellite map & interactive planner canvas
│   ├── services/                              # Persistence, reporting, health probes & pipeline data adapters
│   │   ├── pipeline_adapter.py                # Loads outputs/ & legacy_data/ into DataFrames for views
│   │   ├── mission_db.py                      # SQLite persistence, mission lifecycle state machine & rotating logger
│   │   ├── report_service.py                  # Multi-page PDF & CSV inspection report generator
│   │   └── health_service.py                  # Active health probes for Modules A–D, DB, storage & hardware
│   ├── views/                                 # 6 Operator Dashboard Pages, Design System & Diagnostics
│   │   ├── design_system.py                   # Daylight/Dark palettes, operating mode badges & styles
│   │   ├── state_manager.py                   # Centralized session_state, alerts & HUD payload builder
│   │   ├── ui_components.py                   # Reusable headers, sidebar nav, KPIs, alerts & health panel
│   │   ├── helpers.py                         # Shared formatting, finding categories & map-target builders
│   │   ├── mission_control.py                 # Page 1: Tactical 3D HUD (default) & Classic 2D Operations
│   │   ├── plan_mission.py                    # Page 2: Waze-style visual mission planner
│   │   ├── inspection_findings.py             # Page 3: Unified findings explorer, reviews & PDF/CSV reports
│   │   ├── mission_history.py                 # Page 4: SQLite missions, reports, Module C & Module D analytics
│   │   ├── system_health.py                   # Page 5: Active health probes, DB backup, audit & app logs
│   │   ├── settings.py                        # Page 6: 7 structured operator settings tabs
│   │   ├── mission_control_view.py            # Advanced AI, camera, solar-array, pre-gate & live inference workbench
│   │   ├── module_a_view.py                   # Module A bounding-box & confidence diagnostic view
│   │   ├── module_b_view.py                   # Module B PyDeck polygons, grid analysis & constraints diagnostic view
│   │   └── pages_views.py                     # Backwards-compatible re-export facade for dashboard/views/
│   └── legacy_data/                           # Archived simulated CSVs (only for explicit SIMULATION mode)
│
├── pipeline/                                  # END-TO-END ORCHESTRATION & EDGE RUNNERS
│   ├── README.md                              # CLI usage for batch, live & Jetson runners
│   ├── run_current_pipeline.py                # CLI & Python runner: Module A -> module_b -> outputs/
│   ├── monocular_depth_model.py               # Depth-Anything-V2-Small PyTorch/ONNX adapter & metric anchoring
│   ├── obstacle_perception_3d.py              # Universal 3D sensor obstacle adapters -> LocalObstacleMap3D
│   ├── stop_and_scan_controller.py            # Dual-mode Stop-and-Scan controller + RDK X5 BPU decoder
│   └── jetson_edge_runner.py                  # Headless onboard Jetson runner (TensorRT + MAVLink + CSI/USB camera)
│
├── outputs/                                   # Active Pipeline Outputs (Module A -> Module B) & SQLite DB
│   ├── module_b_inventory.geojson             # Georeferenced solar panel & defect polygons (RFC 7946)
│   ├── module_b_geo_state.json                # Tracking stats, coverage, RANSAC/DBSCAN grid & gates
│   ├── module_b_mission_constraints.json      # Survey GSD, footprint, line/trigger spacing for Module C
│   ├── module_b_events.jsonl                  # Module B tracking/verification event log
│   ├── packets.jsonl                          # Schema "1.0" Module A -> Module B detection packets
│   ├── mission.json                           # Active normalized mission configuration
│   ├── telemetry_used.csv                     # Telemetry paired with the active run
│   ├── mission_control.db                     # SQLite persistence database
│   ├── logs/                                  # Rotating application logs
│   ├── reports/                               # Generated PDF inspection reports
│   └── saved_missions/                        # Saved sites, mission plans & finding reviews
│
├── docs/                                      # Project Documentation & Architecture Diagrams
│   ├── PROJECT_STRUCTURE.md                   # This navigation & function directory
│   ├── PROJECT_STATUS.md                      # Phase-by-phase development & verification log
│   ├── MASTER_CHECKLIST_STATUS.md             # Master checklist status (Sections 1–17)
│   └── diagrams/                              # *.drawio pipeline architecture diagrams
│
├── tests/                                     # Automated Reliability, Regression, Backend, E2E & Failure Tests
│   ├── test_ai_reliability_suite.py           # Unified 4-module AI, AST purity, shield & Depth-V2 verification
│   ├── test_module_d_live_ml.py               # Module D live ML engine verification
│   ├── test_obstacle_avoidance_3d.py          # Module C 3D XYZ envelope & thin-pole gauntlet tests
│   ├── test_stop_and_scan.py                  # Dual-mode Stop-and-Scan controller tests
│   └── test_system_suite.py                   # Master regression, backend & 7-page AppTest E2E suite
│
└── archive/                                   # Superseded Legacy UI Scripts (Historical Reference Only)
    ├── README.md
    ├── dashboard_claude.py
    └── dashboard_theme.py
```

---

## 2. Where to Find Any Function

| Task / Capability | File | Function / Class |
| :--- | :--- | :--- |
| **Run YOLO26n two-stage detection** | `module_a/module_a_pipeline.py` | `ModuleAInference.infer()` |
| **Extract EXIF GPS & DJI XMP attitude/gimbal** | `module_a/module_a_pipeline.py` | `extract_image_metadata()` |
| **Load standard or custom autopilot CSV** | `module_a/module_a_pipeline.py` | `load_telemetry()`, `normalize_telemetry_rows()` |
| **Build schema `"1.0"` packets** | `module_a/module_a_pipeline.py` | `build_packet()`, `build_unprocessed_packet()` |
| **Stream Module A directly into Module B** | `module_a/module_a_pipeline.py` | `stream_to_module_b()` |
| **Validate mission & compute survey constraints** | `module_b/module_b_edge.py` | `validate_mission()`, `generate_mission_constraints()`, `check_survey_plan()` |
| **Pre-capture AOI & gimbal gate** | `module_b/module_b_edge.py` | `ModuleBEdge.should_capture_or_detect()` |
| **Georeference, track, verify & grid-analyze** | `module_b/module_b_edge.py` | `ModuleBEdge.ingest_packet()`, `finalize_inventory()`, `georeference_detection()` |
| **Run batch or live pipeline end-to-end** | `pipeline/run_current_pipeline.py` | `run()`, `run_live()`, `evaluate_mission_plan()`, `test_single_georeference()` |
| **Run onboard Jetson headless flight + MAVLink** | `pipeline/jetson_edge_runner.py` | `run_edge()`, `MavlinkTelemetrySource`, `export_tensorrt_engines()` |
| **Render 3D Tactical UAV HUD (CCv2)** | `dashboard/components/tactical_hud_component.py` | `render_tactical_hud()` |
| **Render interactive satellite map (CCv2)** | `dashboard/components/geo_map_component.py` | `render_geographical_map()` |
| **Generate preview route & QGC `.plan` export** | `module_c/mission_planner_adapter.py` | `generate_route_from_constraints()`, `export_qgc_plan()`, `save_mission_plan()` |
| **Save/load solar sites & finding reviews** | `module_c/mission_planner_adapter.py` | `load_saved_sites()`, `save_site()`, `load_finding_reviews()`, `save_finding_review()` |
| **Load `outputs/` for dashboard** | `dashboard/services/pipeline_adapter.py` | `load_pipeline_output()`, `build_pipeline_data()`, `geojson_to_frames()` |
| **Main dashboard entrypoint & routing** | `dashboard/dashboard.py` | Top-level Streamlit entrypoint |
| **Page 1: Mission Control** | `dashboard/views/mission_control.py` | `render_mission_control_page()` |
| **Page 2: Plan Mission (Waze-style)** | `dashboard/views/plan_mission.py` | `render_plan_mission_page()` |
| **Page 3: Inspection Findings** | `dashboard/views/inspection_findings.py` | `render_findings_page()` |
| **Page 4: Mission History** | `dashboard/views/mission_history.py` | `render_history_page()` |
| **Persist sites/missions/lifecycle/reviews (SQLite)** | `dashboard/services/mission_db.py` | `init_db()`, `save_mission_record()`, `transition_mission_state()`, `backup_database()`, `get_logger()` |
| **Generate PDF & CSV inspection reports** | `dashboard/services/report_service.py` | `generate_inspection_pdf()`, `build_findings_csv()` |
| **Active health checks across Modules A–D & DB** | `dashboard/services/health_service.py` | `collect_system_health()` |
| **Page 5: System Health & Logs** | `dashboard/views/system_health.py` | `render_system_health_page()` |
| **Page 6: Settings & Live Workbench** | `dashboard/views/settings.py` | `render_settings_page()` |
| **Run automated regression/E2E/failure suite** | `tests/test_system_suite.py` | `python tests/test_system_suite.py` |
| **Advanced AI / Camera / Gate Controls** | `dashboard/views/mission_control_view.py` | `render_mission_control_section()`, `collect_user_config()`, `execute_live_inference()` |
| **Module C Telemetry View** | `module_c/module_c_view.py` | `render_module_c_section()` |
| **Module D Plant/Inverter Analytics** | `module_d/module_d_backup.py` | `render_backup_data_section()` |

---

## 3. Quick Commands

```bash
# Run the Ground Station Dashboard
python -m streamlit run dashboard/dashboard.py

# Re-run real Module A -> Module B batch pipeline
python pipeline/run_current_pipeline.py

# Export TensorRT FP16 engines on NVIDIA Jetson
python3 pipeline/jetson_edge_runner.py --export-tensorrt
```
