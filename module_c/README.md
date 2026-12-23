# Module C — Flight Telemetry, Survey Planning & Safety-Shielded 3D Avoidance

Module C owns the UAV flight telemetry interface, survey route generation from Module B's computed constraints, restricted no-fly zone geometry checks, autopilot mission exports, and AI-assisted 3D obstacle avoidance (`Depth-Anything-V2-Small` + pure-stdlib `PureJsonRiskGBDT`).

---

## Contents

| Path | Purpose |
|---|---|
| [`module_c_view.py`](module_c_view.py) | Telemetry table, flight-path summary, cumulative distance, altitude/attitude view, and opt-in 3D avoidance simulation replay (rendered inside **Mission History → Module C Telemetry**) |
| [`mission_planner_adapter.py`](mission_planner_adapter.py) | Thin adapter connecting drawn AOI polygons & restricted zones to `module_b` (`validate_mission`, `generate_mission_constraints`, `check_survey_plan`), generating lawnmower survey waypoints, running opt-in `run_avoidance_preview()`, and exporting `mission_target.json`, constraints, and QGroundControl `.plan` files |
| [`reactive_avoidance.py`](reactive_avoidance.py) | Pure-stdlib reactive 3D LiDAR-orb contour detour & safety-shielded `PureJsonRiskGBDT` maneuver scorer (`SafetyEnvelope3D`, `LocalObstacleMap3D`, `ReactiveGeoJsonPlanner`, `DetourRecord`) — Jetson Orin Nano ready |
| [`avoidance_risk_model.py`](avoidance_risk_model.py) | Offline trainer over 24 randomized 3D thin-pole/box gauntlets (16 train / 3 cal / 5 unseen test), Platt calibration, pure-JSON export & closed-loop safety benchmark |
| `models/avoidance_risk_model.json` | Exported 40-tree pure-JSON maneuver risk model (`12.43 µs/candidate`, parity error `1.3e-07`) |
| `models/module_c_metrics.json` | Verified holdout & closed-loop safety metrics (`F1=0.9964`, `ROC-AUC=0.9987`, **0 collisions / 100% safe**, 5/5 goals reached) |
| `models/depth_anything_v2_vits.pth` | Apache-2.0 `Depth-Anything-V2-Small` (24.8M, 99.2 MB) native PyTorch weights loaded by `pipeline/monocular_depth_model.py` (`strict=True`, supports `export_to_onnx()`) |
| [`sim_test.py`](sim_test.py) | Pure-stdlib 3D mission & reactive avoidance simulator delegating WGS84 ENU projections to `module_b_edge.LocalFrame`; avoids drawn restricted no-fly zones (plus optional demo inventory obstacles) and exports `outputs/sim_3d_*` |
| [`run_3d_sim.py`](run_3d_sim.py) | Standalone desktop Matplotlib 3D visualization debugger for reactive avoidance trajectories |
| `data/2_drone_telemetry_per_frame.csv` | Primary 30-frame recorded UAV flight telemetry log (WGS84 lat/lon, altitude AGL, yaw/pitch/roll, gimbal angles, timestamps) |

---

## Hardware vs. Replay Scope

- **Ground-Station Replay / Planning:** Fully operational using recorded telemetry (`data/2_drone_telemetry_per_frame.csv`) and user-uploaded autopilot CSVs.
- **Neural Monocular Depth:** `pipeline/monocular_depth_model.py` automatically loads `models/depth_anything_v2_small.onnx` (preferred on Jetson/TensorRT) or `models/depth_anything_v2_vits.pth` (native pure-PyTorch ViT-S/14 + DPTHead, live-verified on CPU/CUDA), performs online AGL or sparse stereo/LiDAR metric scale anchoring, and fills stereo invalid-depth holes on thin poles/wires.
- **Live Flight Hardware:** Hardware commands (**Return to Home**, **Abort Mission**) remain safely locked in the dashboard until an onboard MAVLink link is connected (supported via `pipeline/jetson_edge_runner.py --mavlink ...`).

