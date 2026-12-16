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
├── services/                       # Persistence, reporting, health probes & pipeline data adapters
│   ├── pipeline_adapter.py         # Loads outputs/ & legacy_data/ into dashboard DataFrames
│   ├── mission_db.py               # SQLite persistence (outputs/mission_control.db) & rotating logs
│   ├── report_service.py           # Multi-page PDF & CSV inspection report generator (outputs/reports/)
│   └── health_service.py           # Active diagnostics for Python runtime, Modules A–D, SQLite & storage
├── views/                          # 6 Dashboard Pages, Design System & Module Diagnostics
│   ├── design_system.py            # Daylight Engineering & Dark tokens, operating mode badges, CSS overrides
│   ├── state_manager.py            # Centralized session_state, alerts & Tactical 3D HUD payload builder
│   ├── ui_components.py            # Global header, sidebar nav, KPI strip, alert cards & health panel
│   ├── helpers.py                  # Shared formatting, finding taxonomy & map-target builders
│   ├── mission_control.py          # Page 1: Tactical 3D HUD (default) & Classic 2D Operations toggle
│   ├── plan_mission.py             # Page 2: Map-led survey planner -> Module B/C constraints & QGC export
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
