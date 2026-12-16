# Module C — Flight Telemetry & Survey Mission Planning

Module C owns the UAV flight telemetry interface, survey route generation from Module B's computed constraints, restricted no-fly zone geometry checks, and autopilot mission exports.

---

## Contents

| Path | Purpose |
|---|---|
| [`module_c_view.py`](module_c_view.py) | Telemetry table, flight-path summary, cumulative distance, altitude/attitude view, and opt-in 3D avoidance simulation replay (rendered inside **Mission History → Module C Telemetry**) |
| [`mission_planner_adapter.py`](mission_planner_adapter.py) | Thin adapter connecting drawn AOI polygons & restricted zones to `module_b` (`validate_mission`, `generate_mission_constraints`, `check_survey_plan`), generating lawnmower survey waypoints, running opt-in `run_avoidance_preview()`, and exporting `mission_target.json`, constraints, and QGroundControl `.plan` files |
| [`reactive_avoidance.py`](reactive_avoidance.py) | Pure-stdlib reactive 3D LiDAR-orb contour detour & nominal-line rejoin planner (`ReactiveGeoJsonPlanner`, `LidarOrbState`, `DetourRecord`) — Jetson Orin Nano ready |
| [`sim_test.py`](sim_test.py) | Pure-stdlib 3D mission & reactive avoidance simulator delegating WGS84 ENU projections to `module_b_edge.LocalFrame`; avoids drawn restricted no-fly zones (plus optional demo inventory obstacles) and exports `outputs/sim_3d_*` |
| [`run_3d_sim.py`](run_3d_sim.py) | Standalone desktop Matplotlib 3D visualization debugger for reactive avoidance trajectories |
| `data/2_drone_telemetry_per_frame.csv` | Primary 30-frame recorded UAV flight telemetry log (WGS84 lat/lon, altitude AGL, yaw/pitch/roll, gimbal angles, timestamps) |

---

## Hardware vs. Replay Scope

- **Ground-Station Replay / Planning:** Fully operational using recorded telemetry (`data/2_drone_telemetry_per_frame.csv`) and user-uploaded autopilot CSVs.
- **Live Flight Hardware:** Hardware commands (**Return to Home**, **Abort Mission**) remain safely locked in the dashboard until an onboard MAVLink link is connected (supported via `pipeline/jetson_edge_runner.py --mavlink ...`).

