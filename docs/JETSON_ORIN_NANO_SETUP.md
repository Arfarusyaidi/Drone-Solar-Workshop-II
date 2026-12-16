# Jetson Orin Nano 8GB (JetPack 6.1) — Setup & Field-Readiness Checklist

Tailored guide for deploying **Solar Farm Mission Control (`Drone-Solar-Workshop-II`)** on an **NVIDIA Jetson Orin Nano 8GB Dev Kit** running **JetPack 6.1 (L4T R36.4, CUDA 12.6, TensorRT 10.3, Python 3.10)** using a native Python virtual environment (`--system-site-packages`).

---

## 1. Pre-Flight System Checklist (Run Before Installing)

- [ ] **Verify JetPack 6.1 (L4T R36.4) & Architecture:**
  ```bash
  uname -m                       # Expect: aarch64
  cat /etc/nv_tegra_release      # Expect: # R36 (release), REVISION: 4.x
  python3 --version              # Expect: Python 3.10.x
  ```
- [ ] **Check Free Storage (NVMe SSD strongly recommended over microSD):**
  ```bash
  df -h .                        # Ensure >= 6 GB free (TensorRT export + TorchVision build + outputs/)
  ```
- [ ] **Enable 4–8 GB Swap (Recommended for 8 GB Orin Nano during TorchVision build & TensorRT export):**
  ```bash
  free -h
  # If swap < 4 GB, create a 6 GB swapfile:
  sudo fallocate -l 6G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  ```
- [ ] **Set Power Mode & Monitoring (`nvpmodel`, `jetson_clocks`, `jtop`):**
  ```bash
  sudo nvpmodel -q               # Check active power mode (15W / MAXN)
  sudo nvpmodel -m 0             # Select max performance mode (15W on Orin Nano 8GB)
  sudo jetson_clocks             # Lock clocks for consistent YOLO/TensorRT latency
  sudo pip3 install -U jetson-stats   # Optional: run `jtop` to watch GPU/RAM/temps
  ```

---

## 2. Automated Installation (Native JetPack 6.1 + `.venv`)

Clone the repository onto the Jetson Orin Nano and run [`scripts/setup_jetson_orin_nano.sh`](../scripts/setup_jetson_orin_nano.sh):

### Option A — Headless Edge + TensorRT FP16 Export + Offline Bench Test (Recommended)
```bash
git clone https://github.com/Arfarusyaidi/Drone-Solar-Workshop-II.git
cd Drone-Solar-Workshop-II
bash scripts/setup_jetson_orin_nano.sh --export-tensorrt --bench-test
```

### Option B — Edge Setup + Optional Streamlit Dashboard (for Ground Demos)
```bash
bash scripts/setup_jetson_orin_nano.sh --with-dashboard --export-tensorrt --bench-test
```
> **Note:** Do **not** run Streamlit (`./start_dashboard.sh`) onboard during live flight—keep flight execution strictly on `pipeline/jetson_edge_runner.py`.

### What the Setup Script Automates
1. Installs APT system libraries (`python3-venv`, `python3-opencv` with GStreamer, `gstreamer1.0-tools`, `v4l-utils`, `libopenblas-dev`, FFmpeg dev headers).
2. Installs NVIDIA `libcusparselt0` + `libcusparselt-dev` (prevents `ImportError: libcusparseLt.so.0` on JetPack 6.1).
3. Creates `.venv` with `--system-site-packages` so JetPack's `tensorrt` and GStreamer `python3-opencv` remain accessible.
4. Installs NVIDIA's official JetPack 6.1 PyTorch 2.5 wheel (`cp310`, CUDA 12.6) and builds matching `torchvision==0.20.0` from source without replacing CUDA PyTorch.
5. Installs [`requirements_jetson.txt`](../requirements_jetson.txt) (`ultralytics>=8.4.0` for YOLO26n, `numpy<2.0`, `onnx`, `onnxslim`, `Pillow`, `pymavlink`, `pyserial`) and ensures PyPI `opencv-python` does not shadow JetPack's GStreamer OpenCV.
6. Runs a diagnostic verification table, optionally compiles both `.pt` models to FP16 `.engine`, and runs an offline bench test.

---

## 3. Immediate Bench Verification Checklist (No Camera / No Drone Needed)

Run these anytime after activating `.venv` (`source .venv/bin/activate`):

- [ ] **1. Verify CUDA, TensorRT, YOLO26n & GStreamer OpenCV:**
  ```bash
  python3 -c "import torch, torchvision, ultralytics, tensorrt, cv2; \
  print('Torch:', torch.__version__, 'CUDA:', torch.cuda.is_available()); \
  print('Ultralytics:', ultralytics.__version__, 'TRT:', tensorrt.__version__); \
  print('OpenCV GStreamer:', 'GStreamer:                   YES' in cv2.getBuildInformation())"
  ```
- [ ] **2. Benchmark Module B (pure-stdlib geospatial/Kalman engine) on Orin Nano ARM CPU:**
  ```bash
  python3 module_b/module_b_edge.py selftest --bench
  ```
  *Expect:* `39/39` checks pass and per-frame latency/heap report for choosing your target `--fps`.
- [ ] **3. Export TensorRT FP16 Engines (must be built on the Orin Nano, never copied from x86):**
  ```bash
  python3 pipeline/jetson_edge_runner.py --export-tensorrt
  ls -lh module_a/*.engine
  ```
  *Expect:* `module_a/solar_panel_model_best.engine` and `module_a/solar_defect_model_best.engine`.
- [ ] **4. Run End-to-End Offline Pipeline (Recorded Batch + Telemetry):**
  ```bash
  python3 pipeline/run_current_pipeline.py
  ```
- [ ] **5. Run `jetson_edge_runner.py` Against an Image Folder or Test Video + Recorded CSV:**
  ```bash
  python3 pipeline/jetson_edge_runner.py \
      --mission outputs/mission.json \
      --telemetry module_c/data/2_drone_telemetry_per_frame.csv \
      --images-dir /path/to/test_images \
      --max-frames 20 \
      --out outputs/jetson_bench_test
  ```
  *(Use `--video flight.mp4` instead of `--images-dir` if testing with a recorded drone video.)*

---

## 4. Future Hardware Integration Checklists

Complete these sections when you add your camera and flight controller.

### A. Camera Integration Checklist (CSI, USB, or RTSP)

#### Option 1: MIPI CSI Camera (e.g., IMX219 / IMX477)
- [ ] Connect ribbon cable with power off; configure CSI overlay if not auto-detected:
  ```bash
  sudo /opt/nvidia/jetson-io/jetson-io.py
  ```
- [ ] Verify Argus daemon & GStreamer capture:
  ```bash
  sudo systemctl status nvargus-daemon
  gst-launch-1.0 nvarguscamerasrc num-buffers=30 ! 'video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1' ! fakesink
  ```
- [ ] Run `jetson_edge_runner.py` with the CSI GStreamer pipeline:
  ```bash
  python3 pipeline/jetson_edge_runner.py \
      --mission outputs/mission.json \
      --telemetry module_c/data/2_drone_telemetry_per_frame.csv \
      --camera "nvarguscamerasrc ! video/x-raw(memory:NVMM),width=1280,height=720,framerate=10/1 ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=1" \
      --fps 2.0 --pre-gate --out outputs
  ```

#### Option 2: USB / UVC Camera (Webcam or USB Gimbal Capture Card)
- [ ] Verify device node:
  ```bash
  v4l2-ctl --list-devices
  ```
- [ ] Run with `--camera 0` (or the detected `/dev/videoN` index).

#### Option 3: RTSP / IP Gimbal Camera
- [ ] Test stream reachability (`gst-launch-1.0` or `ffprobe`), then pass `--camera "rtsp://<user>:<pass>@<ip>:<port>/<stream>"`.

---

### B. Flight Controller / MAVLink Integration Checklist (Pixhawk / ArduPilot / PX4)

- [ ] **Grant Serial Port Access (once, then log out/in):**
  ```bash
  sudo usermod -aG dialout "$USER"
  ```
- [ ] **Identify Active Port:**
  - **40-pin UART:** `ls -l /dev/ttyTHS*` (commonly `/dev/ttyTHS1` on Orin Nano; ensure serial console `nvgetty` is disabled on that UART: `sudo systemctl disable --now nvgetty`).
  - **USB to Pixhawk:** `ls -l /dev/ttyACM* /dev/ttyUSB*`.
  - **UDP Multiplexing (optional):** Use `mavlink-router` or `mavproxy` to split telemetry to both `jetson_edge_runner.py` (`--mavlink udp:127.0.0.1:14550`) and a Ground Control Station.
- [ ] **Verify Live MAVLink Telemetry + Attitude Conventions:**
  - Confirm `GLOBAL_POSITION_INT`, `ATTITUDE`, and `MOUNT_ORIENTATION` messages are streaming from your flight controller.
  - Check whether your gimbal reports absolute compass yaw (`--gimbal-yaw-abs`) or body-relative yaw (default) per [`module_b/README.md`](../module_b/README.md#5-mathematical-conventions).
- [ ] **Full Onboard Flight Command:**
  ```bash
  python3 pipeline/jetson_edge_runner.py \
      --mission outputs/mission.json \
      --mavlink /dev/ttyTHS1 --baud 57600 \
      --camera "<your-camera-index-or-gstreamer-pipeline>" \
      --fps 2.0 --pre-gate --gimbal-yaw-abs --out outputs
  ```

---

## 5. Troubleshooting (JetPack 6.1 Specific)

| Symptom | Root Cause | Fix |
|---|---|---|
| `ImportError: libcusparseLt.so.0` on `import torch` | Base JetPack 6.1 lacks `libcusparselt0` | Re-run script without `--skip-apt` or install `libcusparselt0` from NVIDIA's tegra deb repo |
| `RuntimeError: operator torchvision::nms does not exist` or `torch.cuda.is_available()` is `False` | `pip install ultralytics` overwrote NVIDIA's JP 6.1 `torch` wheel with PyPI `torch` (e.g. `2.14.1+cu130`) | Restore NVIDIA JP 6.1 wheel without rebuilding `torchvision`: `pip install --force-reinstall --no-deps --no-cache-dir <JP61_TORCH_WHL>` |
| `ultralytics` fails loading `solar_panel_model_best.pt` | `ultralytics` < 8.4.0 does not support YOLO26n | Run `pip install -U "ultralytics>=8.4.0" "numpy>=1.24.0,<2.0"` (then verify CUDA `torch`) |
| `cv2.VideoCapture(..., cv2.CAP_GSTREAMER)` fails on CSI | PyPI `opencv-python` shadowed JetPack's `python3-opencv` | Run `pip uninstall -y opencv-python opencv-python-headless` inside `.venv` |
| `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x` | `pandas`/`matplotlib` upgraded NumPy to 2.x over JetPack 6.1 bindings | Run `pip install "numpy>=1.24.0,<2.0"` (always include this pin in `pip install` commands) |
| `AttributeError: module 'streamlit' has no attribute 'grid'` | JetPack 6.1 runs Python 3.10, capping Streamlit at `1.65.0` (`st.grid` needs `1.66+`) | Handled automatically by the `hasattr(st, "grid")` fallback in `dashboard/dashboard.py` |
| `bash: ./start_dashboard.sh: Permission denied` | `.sh` file lacked `+x` mode bit | Run `chmod +x start_dashboard.sh` (or `git pull` to pick up `100755` mode from repo) |
| `pip` warns `mediapipe` / `wandb` require `protobuf<5` | Pre-installed system packages on Jetson not used by `Drone-Solar-Workshop-II` | Harmless for `Drone-Solar-Workshop-II`; ignore unless you need `mediapipe` or `wandb` |
| Jetson freezes / OOM killed during `--export-tensorrt` | 8 GB shared RAM exhausted during TRT build | Enable 6 GB swapfile (Section 1), close desktop browser/GUI, and export one model at a time |
