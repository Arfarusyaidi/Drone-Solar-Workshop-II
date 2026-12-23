# Module B (Edge) — Geospatial Intelligence

`module_b_edge.py` is one self-contained Python file for the drone's companion computer
(Raspberry Pi / Jetson Nano class). **Python 3.10+, standard library only, no network.**

> **Status: tested on synthetic data only. Nothing here has run on drone hardware.**
> The timings below were measured on a 1-core x86 Linux sandbox, not on a Raspberry Pi or Jetson.
> Positions in the outputs are *estimates*; real accuracy depends on your drone's GPS, attitude
> and timing. Test on real flights and compare against surveyed points before relying on it.
> The code was checked for Python 3.10 syntax compatibility but only *run* on Python 3.12.

## 1. What Module B does and does not do

| Module | Owns |
|---|---|
| A | image inference: panels, condition (Normal / Dirty-Soiled / Damaged), boxes, confidence |
| **B** | **georeferencing, tracking, verification, array analysis, map data, camera/survey constraints** |
| C | route planning and flight execution |
| D | mission monitoring, alerts, Streamlit 3D HUD & Leaflet maps |

Module B never plans a route, runs a detector, or draws a map. Everything crossing a module
boundary is JSON.

```
mission_target.json ──► B ──► module_b_mission_constraints.json ──► C
C ──images──► A ──module_a_packet.json──► B ──► module_b_inventory.geojson ──► D
                                          └───► module_b_geo_state.json ─────► D
                                          └───► module_b_events.jsonl (optional log)
```

## 2. Quick start

├── module_b_edge.py           # Pure Python stdlib engine (no external dependencies)
└── examples/                  # Reference JSON/GeoJSON schemas & selftest outputs
    ├── mission_target_example.json
    ├── module_a_packet_example.json
    ├── module_b_mission_constraints.json
    ├── module_b_inventory.geojson
    ├── module_b_geo_state.json
    ├── selftest_results.json
    └── benchmark_results.json
```

```bash
python3 module_b/module_b_edge.py selftest --out out --bench     # 39 checks + timing
python3 module_b/module_b_edge.py constraints --mission module_b/examples/mission_target_example.json --out out/module_b_mission_constraints.json
python3 module_b/module_b_edge.py run --mission module_b/examples/mission_target_example.json --packets packets.jsonl --out out \
        --checkpoint out/checkpoint.json --checkpoint-every 100
```

From Python (other modules only need dicts and file paths, never B's classes):

```python
import module_b_edge as b
b.load_mission("mission_target.json")
b.export_mission_constraints("module_b_mission_constraints.json")   # for Module C
for packet in packets_from_module_a:                                 # dicts, see section 4
    result = b.ingest_packet(packet)                                 # never raises on bad input
b.finalize_inventory()
b.export_geojson("module_b_inventory.geojson")                       # for Module D
b.export_geo_state("module_b_geo_state.json")
```

For several missions or tests use `ModuleBEdge(mission_dict, ...)` directly; the module-level
functions are thin wrappers around one default engine.

## 3. Mission input and constraints

`examples/mission_target_example.json` is the reference mission. Two AOI formats are supported:
centre + width + length + heading, or an explicit polygon of `[lat, lon]` vertices.

* **Heading** is clockwise from true north. The AOI *length* runs along `grid_heading_deg`; the
  *width* runs across it, to the right of the heading.
* **Altitude** is above ground level (AGL). If `target_gsd_cm_px` is set it decides the altitude
  (clamped to the altitude limits, with an error if the GSD is unreachable).
* `line_spacing = footprint_across × (1 − side_overlap)`,
  `trigger_spacing = footprint_along × (1 − forward_overlap)`.
* `validate_mission` reports errors (module refuses the mission) and warnings. It also checks
  speed vs overlap, motion blur, panel size in pixels and tracking frames.
* `check_survey_plan(camera, altitude_m=…, line_spacing_m=…, speed_mps=…, fps=…)` lets Module C test
  its own plan.

**Your example mission has an inconsistency:** a 13.2 × 8.8 mm sensor is 3:2 but the image is
4000 × 3000 (4:3), which implies non-square pixels (GSD 0.99 × 0.88 cm/px). Module B warns about
it and uses the numbers as given. Check your real sensor size.

The example output (`examples/module_b_mission_constraints.json`): 30 m altitude → GSD 0.99 cm/px,
footprint 39.6 × 26.4 m, line spacing 11.88 m, trigger spacing 5.28 m, about 7 flight lines. At
3 m/s and 10 fps the forward overlap is 98.9 %; the motion-blur limit is 4.95 m/s.

## 4. Module A → Module B packet

See `examples/module_a_packet_example.json`. Required: `schema_version` ("1.x"), `frame_id`, `timestamp`,
`image.width/height`, `frame_status.processed`, `drone_pose`. Detections keep the original
`[x1, y1, x2, y2, confidence, class_id, class_name]` format (an object form with `panel_id` is
accepted too). Pixels are in the original image.

What happens to a packet, in order (each step is counted):

1. Invalid packet, wrong mission, or out-of-order frame → rejected / skipped.
2. `frame_status.processed == false` → counted, telemetry kept, **no track is penalised**.
3. **Classification gate** (no geometry is computed): `non_solar` or `is_solar_pattern=false` →
   `skipped_non_solar`; `scene_confidence < min_scene_conf` → `skipped_low_scene_confidence`.
4. Invalid telemetry → `skipped_invalid_telemetry`.
5. Telemetry is synchronised to the image timestamp (interpolated or extrapolated from a bounded
   buffer; stale telemetry is refused).
6. `gimbal_pitch > −25°` → `skipped_horizon_gate`; the camera footprint cannot touch the AOI (cheap
   bounding-box test first) → `skipped_outside_aoi`. A drone outside the boundary is fine if its
   footprint overlaps the AOI.
7. Detections are georeferenced, tracked, coverage is updated. A valid frame with no detections is
   counted in `frames_without_detections`, and tracks that *should* have been visible are missed.

A track is only "missed" when its predicted position was inside the image (with a border margin).
Rejected frames never cause misses.

## 5. Mathematical conventions

* Camera frame: X right, Y down, Z forward. Body frame: FRD (forward, right, down). NED: north,
  east, down. Camera → body: `body = (cam_z, cam_x, cam_y)`.
* Euler order ZYX: `R = Rz(yaw) · Ry(pitch) · Rx(roll)`. Yaw 0 = north, clockwise positive.
  Pitch + = nose up. Roll + = right wing down (a down-looking camera then looks to the *left*).
* Gimbal pitch 0 = horizon, −90 = straight down. Gimbal yaw/roll are relative to the airframe unless
  `gimbal_yaw_is_absolute=True`.
* Ray: `d = R_attitude · R_gimbal · C · K⁻¹ [u v 1]ᵀ`; ground hit `t = (altitude − mount_height) / d_down`.
  Rays flatter than 3° below the horizon are rejected. A ray that misses the ground gives
  `valid: false` — **no position or size is ever invented**.
* Local metres use WGS84 radii of curvature, not a sphere. The earlier code's spherical Earth gave
  about 0.56 % north–south scale error at 2° latitude (≈0.5 m per 100 m).
* Object size comes from the four box corners. It equals the true size only when the panel edges are
  parallel to the image axes; for a panel rotated in the image the axis-aligned box over-states it.
* `panel_mount_height_m` moves the intersection plane up to panel height. `panel_tilt_deg` only adds an
  estimate of the sloped surface area (ground area ÷ cos tilt). There is no terrain model.
* The reported `position_sigma_m` comes from an assumed error budget (`ErrorBudget`: GPS 1.5 m,
  attitude 0.7°, gimbal 0.3°, altitude 1 m, pixel 2 px). It is not a measured accuracy.
  `relative_sigma_m` is the filter's own spread and ignores the shared GPS error.

## 6. The Edge-AI & Verification Components

1. **Pure-JSON GBDT Track Verifier (`geo_verifier_model.py` → `models/track_verifier_model.json`)**:
   - Trained offline with scikit-learn `GradientBoostingClassifier` + Platt sigmoid calibration on a strict mission-level holdout (7 train / 2 calibration / 3 unseen test missions with injected glare/flicker ghosts), then exported as pure JSON for zero-dependency execution (`PureJsonGBDT`) inside `module_b_edge.py`.
   - **Verified holdout (`n=1,293`):** `Acc=0.9760`, `Prec=0.9923`, `Rec=0.9741`, `F1=0.9831`, `ROC-AUC=0.9865`, `ECE=0.0121`, **98.09% FP suppression**, parity error `6.00e-08`, stdlib inference latency `9.22 µs/track`.
   - **Hard Physics Safety Shield:** Single-viewpoint flicker (`n_eff < 2`) is never allowed to reach `verified` even if the ML score is `0.99`.
2. **Temporal verification** (`tentative → provisional → verified`, or `rejected`). Log-odds of
   confidence, class agreement, position consistency (chi-square test on the Kalman innovation) and
   georeferencing quality. Frames that are close in time *and* distance (default < 1 s and < 1 m of
   drone travel) count as **one** view, so a slow drone does not manufacture certainty.
3. **Kalman smoothing**, constant velocity, state `[N, E, vN, vE]`, variable time step, configurable
   process/measurement noise. Both the raw (weighted mean) and filtered positions are output.
4. **Solar-array spatial intelligence**: RANSAC for the grid orientation and lattice (bounded
   iterations), DBSCAN-style clustering with a hash grid, expected-cell analysis. A missing panel is
   reported only as a **candidate**, and only inside the observed array **and** where at least 3
   frames saw the cell. Unreliable geometry returns `insufficient_evidence`.

Tracking uses the Hungarian algorithm per connected group of candidate pairs, ego-motion
compensated IoU, class-aware matching, and a distance gate (default 0.35 × the smaller panel pitch).
Boxes cut by the image border only confirm existing tracks (they never start one or move a position,
because their centre is biased).

## 7. Outputs

* `module_b_inventory.geojson` — RFC 7946, `[lon, lat]`, closed counter-clockwise rings, strict JSON.
  Per feature: catalog ID, track ID, merged track IDs, class, panel condition, confidence,
  verification state, lat/lon (filtered and raw), width, length, area, four-corner footprint, first
  and last timestamps.
* `module_b_geo_state.json` — drone location, AOI, active tracks, verified inventory, defects,
  missing-panel candidates, spatial anomalies, grid analysis, coverage statistics, processing and
  rejection counters. IDs are separate: Module A panel ID candidate, Module B track ID, catalog ID.
* `module_b_events.jsonl` — optional, size-bounded (rotates once).
* Checkpoints are written atomically; `ModuleBEdge.load_checkpoint(path)` resumes a mission.

The example GeoJSON and state files come from the synthetic two-pass mission described below.

## 8. Memory and runtime limits

All configurable: detections per frame, active tracks (default 3000), observations per track,
archived tracks, telemetry buffer, event log size. Rejected frames cost about 10–15 µs. Expensive
work (`finalize_inventory`, grid analysis) is outside the per-frame path.

## 9. Self-test results (synthetic data, 39 of 39 pass)

The synthetic mission is a 12 × 10 panel array (120 panels, 3 never detected, plus a hotspot and a
crack), flown in two opposite passes with GPS bias, pixel noise, dropouts and flickering false
positives, plus rejected frames of every kind. The image projection in the test generator is written
independently of the module's rotation chain.

| Result | Value |
|---|---|
| Position error vs ground truth | mean 1.3 cm, max 2.3 cm (119 of 119 objects found) |
| Width / length error | mean 0.8 cm / 0.6 cm |
| Grid recovered | along-axis 89.97° (true 90°), pitch 1.851 / 1.150 m (true 1.85 / 1.15) |
| Hidden panels | 3 candidates for 3 hidden panels, position error 1 cm; 0 where coverage is insufficient |
| Cross-pass | 155 tracks → 119 objects; with tracks expired between passes 273 → 119 (117 of 117 panels merged) |
| Bounded memory | 27,072 tracks created; active ≤ 150, archive ≤ 400, heap flat |

These errors are small because the synthetic pose noise is tiny (2 cm) — they check the maths, not
real GPS accuracy. Full list: `selftest_results.json`.

## 10. Performance (this sandbox, not drone hardware)

Machine: x86_64, 1 CPU core, Python 3.12.3. Per frame, including packet validation:

| Detections / frame | Mean | 95th percentile | Max | Heap peak |
|---|---|---|---|---|
| 31 | 1.1 ms | 1.2 ms | 1.3 ms | 0.3 MB |
| 102 | 4.0 ms | 4.7 ms | 6.2 ms | 1.1 MB |
| 194 | 9.1 ms | 11.4 ms | 19.1 ms | 1.9 MB |

A Raspberry Pi or Jetson Nano will be slower by an unknown factor. **Measure on your target hardware**
(`python3 module_b_edge.py selftest --bench`) before choosing a frame rate.

## 11. Known limits

* Flat ground only; no terrain model.
* Consumer GPS (±1–2 m) cannot resolve a 1.15 m panel pitch from absolute positions alone. Matching
  and de-duplication need positions consistent to well under half the pitch (RTK, or an
  autopilot-fused position). Test this on a real flight first.
* Whether your autopilot reports gimbal yaw as relative or absolute, and its attitude sign conventions,
  must match section 5 (`gimbal_yaw_is_absolute` switches one of them). A mismatch shifts every position;
  check it on a real flight over a known object.
* Dimensions of panels rotated in the image are over-estimated (see section 5).
* Missing-panel inference needs a regular grid and cannot find panels at the edge of the observed
  array unless `expected_region="aoi"` is used (which assumes the array fills the AOI).
* Unknown classification methods are accepted and counted (`unknown_classification_method`) rather
  than rejected.

## 12. Decisions and differences from the previous Module B

* Removed: LLM backends, SciPy/NumPy paths, Excel export, the agent layer.
* Kept and refactored: camera model, pose, direct georeferencing, four-corner footprints,
  ego-motion-compensated tracking, Hungarian matching, de-duplication, GSD / footprint / survey
  validation, GeoJSON.
* Fixed: spherical-Earth scale error; silent nadir-GSD fallback for sizes; tracks missed on any
  unmatched frame; unbounded history; per-pair great-circle distances in the inner loop.
* New: mission/AOI/constraints, classification and AOI gates, telemetry sync, Kalman filter, temporal
  verification, RANSAC/DBSCAN array analysis with coverage, checkpoints, bounded event log.
