# End-to-End & Edge Pipeline Runners

Standalone CLI and Python orchestrators wiring **Module A** (`module_a/`), **Module B** (`module_b/`), and **Module C** (`module_c/data/`) to produce verified outputs in [`outputs/`](../outputs/).

---

## Scripts

| File | Environment | Purpose |
|---|---|---|
| [`run_current_pipeline.py`](run_current_pipeline.py) | Ground station / PC / Dashboard backend | Runs batch detection results (`module_a_all_results.json`) OR real aerial image paths (`--images`) through `module_a` + `module_b`, enforces AOI/gimbal pre-gates, and exports GeoJSON, `geo_state`, constraints, events, packets, mission config, and summary to `outputs/` |
| [`jetson_edge_runner.py`](jetson_edge_runner.py) | NVIDIA Jetson companion computer | Headless onboard runner supporting TensorRT FP16 `.engine` export (`--export-tensorrt`), live camera capture (CSI/USB/RTSP/video), live MAVLink telemetry (`--mavlink /dev/ttyTHS1`), periodic checkpoints, and atomic GeoJSON snapshots |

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
