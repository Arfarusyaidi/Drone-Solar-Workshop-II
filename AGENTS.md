---
description: Architectural guardrails for Drone-Solar-Workshop-II (4-module boundaries, WGS84 geospatial single source of truth, edge stdlib purity, and Git hygiene).
---

# Drone-Solar-Workshop-II — Architectural & Integration Guardrails

Follow these invariants whenever adding, refactoring, or merging code across Modules A–D, `pipeline/`, or `dashboard/`:

1. **Preserve the 4-Module Architecture:**
   - `module_a/` owns YOLO26n detection, EXIF/XMP parsing, and schema `"1.0"` packets.
   - `module_b/` (`module_b_edge.py`) is the **sole source of truth** for WGS84 ↔ local metre projections (`LocalFrame`), GSD/overlap constraints, polygon/segment intersection, tracking, and GeoJSON validation. Never re-implement spherical `111_320 m/deg` math elsewhere.
   - `module_c/` owns flight telemetry, survey route generation, reactive obstacle avoidance (`reactive_avoidance.py`, `sim_test.py`), universal hardware transports & flight-command safety gates (`drone_hal.py`), and multi-vendor mission exports (`.plan`, DJI WPML `.kmz`, `.kml`, `.csv`).
   - `module_d/` & `dashboard/` own plant analytics and the Streamlit Ground Control Station UI.

2. **Edge & Jetson Orin Nano Purity:**
   - Keep `module_b/module_b_edge.py`, `module_c/reactive_avoidance.py`, `module_c/sim_test.py`, `module_c/drone_hal.py` (lazy `pymavlink` only), and `pipeline/gcs_sync_agent.py` **pure Python 3.10+ standard library** (no `matplotlib`, `streamlit`, `pandas`, or `scipy` imports) so they run headlessly on the Jetson Orin Nano.
   - For edge ML inside pure-stdlib modules, train offline (e.g., `scikit-learn` in `geo_verifier_model.py` / `avoidance_risk_model.py`) and export pure-JSON trees (`PureJsonGBDT` / `PureJsonRiskGBDT`). Always enforce deterministic **Hard Physics Safety Shields** around ML outputs (e.g., `n_eff < 2` cannot reach `verified` in Module B; `_ray_clear()` evaluates along the *candidate* heading vector `(b - a)` in Module C).
   - Always resolve repository paths via `Path(__file__).resolve().parent.parent` — never hardcode folder names (`workshop-ii`, `mod_b_edge_V2`).

3. **Honest Sensor & Obstacle Semantics:**
   - `outputs/module_b_inventory.geojson` contains ground-level solar panels to be **inspected**, never tall obstacles to dodge by default. Use `restricted_zones` (or explicit obstacle GeoJSON) for avoidance; gate any inventory-as-obstacle test behind an explicit demo flag.
   - Never fabricate live MAVLink/battery telemetry or claim IR/thermal confirmation from RGB detections.

4. **Streamlit UI & Adapter Cleanliness:**
   - Keep `mission_planner_adapter.generate_route_from_constraints()` fast and side-effect-free (`run_sim=False` by default); trigger heavy simulations from explicit user actions, not during page renders or map drags.
   - Use `width="stretch"` (not deprecated `use_container_width=True`) and preserve the `st.grid` fallback in `dashboard/dashboard.py` for Python 3.10 / Streamlit `1.65.0` on JetPack 6.1.
   - Isolate 1 Hz live telemetry/map updates inside `@st.fragment(run_every=...)` (never full-app `st.rerun(scope="app")` loops or `time.sleep` loops), and never re-center Leaflet/MapLibre viewports on coordinate updates while the operator is manually panning (`follow_drone=False` or post-drag).

5. **Git, Runtime & Test Baseline Hygiene:**
   - Verify the repository root contains `dashboard/dashboard.py` before running CLI or Streamlit commands (this workspace nests the repo under `WORKSHOP-II-main/WORKSHOP-II-main/`); on Windows, invoke `C:\Users\ASUS\AppData\Local\Python\bin\python.exe` if bare `python` hits the Store alias, and set `$env:YOLO_CONFIG_DIR = "$env:TEMP\ultralytics_cfg"` before running Ultralytics/YOLO commands to avoid read-only settings errors.
   - Never commit unregistered nested Git repositories (e.g., `PX4-Autopilot`), virtualenvs, downloaded validation corpora (`module_a/validation_data/`), or ad-hoc simulation outputs (`outputs/sim_3d_*`). Note GitHub warns on files > 50 MB and blocks > 100 MB (e.g., `depth_anything_v2_vits.pth` is 94.62 MB).
   - Do not overwrite baseline `outputs/` regression fixtures (`len(packets) == 6`, `len(cat_df) == 33`) relied on by `tests/test_system_suite.py`.
   - After AI, perception, or pipeline edits, run both `tests/test_ai_reliability_suite.py` and `tests/test_system_suite.py`.
