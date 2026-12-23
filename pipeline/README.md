# End-to-End & Edge Pipeline Runners

Standalone CLI and Python orchestrators wiring **Module A** (`module_a/`), **Module B** (`module_b/`), and **Module C** (`module_c/data/`) to produce verified outputs in [`outputs/`](../outputs/).

---

## Scripts

| File | Environment | Purpose |
|---|---|---|
| [`run_current_pipeline.py`](run_current_pipeline.py) | Ground station / PC / Dashboard backend | Runs batch detection results (`module_a_all_results.json`) OR real aerial image paths (`--images`) through `module_a` + `module_b`, enforces AOI/gimbal pre-gates, and exports GeoJSON, `geo_state`, constraints, events, packets, mission config, and summary to `outputs/` |
| [`monocular_depth_model.py`](monocular_depth_model.py) | Edge / Ground station (PyTorch or ONNX) | Apache-2.0 `Depth-Anything-V2-Small` adapter supporting native `.pth` ViT-S/14 (`depth_anything_v2_vits.pth`) and ONNX/TensorRT (`export_to_onnx()`), online AGL/sparse metric scale anchoring, and stereo-hole thin-pole fusion |
| [`obstacle_perception_3d.py`](obstacle_perception_3d.py) | Edge / Ground station | Universal 3D obstacle perception adapters (Depth/RGB-D, 2D/3D LiDAR, rangefinder rings, monocular depth) feeding `LocalObstacleMap3D` |
| [`stop_and_scan_controller.py`](stop_and_scan_controller.py) | Edge / Ground station | Dual-mode `FRONT` transit / `NADIR -90°` cluster Stop-and-Scan controller with Ultralytics and decoded `RdkX5BpuBackend.decode_yolo_bpu_output()` tensor decoder |
| [`jetson_edge_runner.py`](jetson_edge_runner.py) | NVIDIA Jetson companion computer | Headless onboard runner supporting TensorRT FP16 `.engine` export (`--export-tensorrt`), live camera capture (CSI/USB/RTSP/video), live MAVLink telemetry (`--mavlink /dev/ttyTHS1` or `udp:0.0.0.0:14550`), periodic checkpoints, and atomic GeoJSON snapshots |
| [`mavlink_sim_bridge.py`](mavlink_sim_bridge.py) | Bench / Lab Simulator (PC or Jetson) | Replays recorded telemetry CSV as live MAVLink 2.0 UDP/Serial packets (`HEARTBEAT`, `GLOBAL_POSITION_INT`, `ATTITUDE`, `MOUNT_ORIENTATION`) to test `jetson_edge_runner.py --mavlink` without a physical drone |
| [`gcs_sync_agent.py`](gcs_sync_agent.py) | Pure-stdlib Air-to-Ground Sync (Jetson ↔ GCS) | Lightweight HTTP snapshot server (`--serve`) & GCS poller (`--pull`) + pre-flight mission uploader (`--push-mission`) for syncing `outputs/` over Wi-Fi / 4G / IP dongle links |

---

## Quick CLI Reference

```bash
# 1. Batch run -> outputs/
python pipeline/run_current_pipeline.py

# 2. Direct YOLO26n image inference + AOI pre-gate -> outputs/
python pipeline/run_current_pipeline.py --images photo1.jpg photo2.jpg --pre-gate --conf 0.30

# 3. Export TensorRT FP16 engines on Jetson
python pipeline/jetson_edge_runner.py --export-tensorrt

# 4. Headless bench test on recorded telemetry CSV
python pipeline/jetson_edge_runner.py --mission outputs/mission.json --telemetry module_c/data/2_drone_telemetry_per_frame.csv --video flight.mp4 --max-frames 30
```
