# Ground Control Station Dashboard (Streamlit 1.68 + 3D Tactical HUD)

The `dashboard/` package is the operator interface unifying **Modules A, B, C, and D** in a Daylight Engineering + toggleable Tactical 3D HUD Ground Control Station.

---

## Structure

```text
dashboard/
├── dashboard.py                    # Main Streamlit entrypoint (`streamlit run dashboard/dashboard.py`)
├── components/                     # Streamlit Custom Components v2 (CCv2)
│   ├── tactical_hud_component.py   # MapLibre GL 5.2 + AWS Terrarium 3D DEM + Three.js UAV HUD (Dark/Light)
│   └── geo_map_component.py        # Bi-directional Leaflet satellite map & interactive AOI/waypoint editor
├── services/                       # Persistence, live telemetry/vision, weather, reporting & health probes
│   ├── pipeline_adapter.py         # Loads outputs/ & legacy_data/ into dashboard DataFrames
│   ├── mission_db.py               # SQLite persistence (outputs/mission_control.db) & rotating logs
│   ├── live_link_service.py        # Thread-safe MAVLink/HTTP singleton, double-gated HAL & pre-flight gate
│   ├── live_vision_service.py      # Thread-safe live camera vision singleton (HTTP/RTSP/USB/offline demo)
│   ├── weather_service.py          # Pure-stdlib Open-Meteo wind/gust/rain/irradiance pre-flight client
│   ├── report_service.py           # Multi-page PDF & CSV inspection report generator (outputs/reports/)
│   └── health_service.py           # Active diagnostics for Python runtime, Modules A–D, SQLite & storage
├── views/                          # 7 Dashboard Pages, Plan C PV-Grid Design System & Module Diagnostics
│   ├── design_system.py            # PV-silicon 2px grid tokens, focus rings, tabular numerals & verdict classes
│   ├── state_manager.py            # Centralized session_state, alerts & Tactical 3D HUD payload builder
│   ├── ui_components.py            # Single-row Instrument Rail, collapsed sidebar nav & health panel
│   ├── helpers.py                  # Shared formatting, finding taxonomy & map-target builders
│   ├── site_overview.py            # Page 0: Poster-scale verdict strip, inline RGB crop triage & Module D risk card
│   ├── mission_control.py          # Page 1: Swappable 70/50/75% Tactical 3D HUD + Live Camera Vision + 0-GPS anchor
│   ├── plan_mission.py             # Page 2: Map-led survey planner, Open-Meteo gate & Module B/C QGC/DJI export
│   ├── inspection_findings.py      # Page 3: Unified Module A+B findings explorer, reviews & PDF/CSV export
│   ├── mission_history.py          # Page 4: SQLite archive, saved missions, Module C & Module D analytics
│   ├── system_health.py            # Page 5: Component probes, DB backup, lifecycle audit & logs
│   ├── settings.py                 # Page 6: 7-tab operator configuration (Data, Drone, AI, Camera, Map/HUD, Prefs, Health)
│   ├── mission_control_view.py     # Advanced AI cascade, camera, solar-array, pre-gate & live inference workbench
│   ├── module_a_view.py            # Module A detection bounding-box visualizer
│   ├── module_b_view.py            # Module B PyDeck & spatial grid diagnostic panel
│   └── pages_views.py              # Backwards-compatible view facade
└── legacy_data/                    # Archived simulated CSVs for explicit `SIMULATION` replay mode only
```

---

## Launch

```bash
python -m streamlit run dashboard/dashboard.py --server.port 8501
```
Or use [`start_dashboard.bat`](../start_dashboard.bat) (Windows) / [`start_dashboard.sh`](../start_dashboard.sh) (Linux/macOS/Jetson).
