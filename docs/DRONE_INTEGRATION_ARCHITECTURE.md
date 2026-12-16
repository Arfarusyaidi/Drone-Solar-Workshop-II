# Drone & Wireless Dongle Integration Guide (`Drone-Solar-Workshop-II`)

How to connect your **NVIDIA Jetson Orin Nano 8GB** (`pipeline/jetson_edge_runner.py`), **drone flight controller** (Pixhawk / ArduPilot / PX4), and **Ground Control Station (GCS)** laptop—using wireless dongle architectures similar to a lab TurtleBot setup—plus how to test the entire live loop **today without a physical drone**.

---

## 1. Why Onboard Edge AI Keeps the Wireless Link Lightweight

Because **Module A (TensorRT YOLO26n)** and **Module B (georeferencing + Kalman tracking)** run onboard the Jetson Orin Nano, you do **not** need to stream raw 4K video over the air. You only transmit:
1. **MAVLink Telemetry & Safety Commands** (`GLOBAL_POSITION_INT`, `ATTITUDE`, `MOUNT_ORIENTATION`, RTL/Abort, QGC `.plan` upload) — ~2–5 KB/s.
2. **Inspection Snapshots (`outputs/`)** (`module_b_inventory.geojson`, `module_b_geo_state.json`, `pipeline_summary.json`) — ~10–100 KB every N frames.

---

## 2. Comparison of Wireless Dongle & Link Methods

| Method | Hardware ("Dongle") | Range | Bandwidth | Live 3D HUD? | Best For |
|---|---|---|---|---|---|
| **A. Single IP Dongle (Closest to Lab TurtleBot)** | Wi-Fi USB dongle / portable 5 GHz router / 4G LTE USB dongle (+ Tailscale/VPN) on Jetson & GCS | 100–300 m (Wi-Fi) or Unlimited (4G LTE) | 10–100 Mbps | **Yes** (real-time GeoJSON + MAVLink UDP + optional RTSP) | **Lab prototyping, campus flights & demos** — identical IP networking model to TurtleBot |
| **B. Dual-Link (Recommended Outdoor Standard)** | **1)** SiK 433/915 MHz USB Telemetry Radio Dongle (GCS ↔ Pixhawk `TELEM1`) + **2)** Wi-Fi/4G IP link (Jetson ↔ GCS) | 1–5 km (RF) + LTE/Wi-Fi | Dual (RF safety + IP payload) | **Yes** (flight safety stays alive even if Wi-Fi drops) | **Real outdoor solar farm inspections** |
| **C. SiK Telemetry Radio Dongle Only (No IP)** | 433/915 MHz SiK USB dongle on GCS ↔ Air radio on Pixhawk | 1–5 km | ~57600 baud | Alerts only (`STATUSTEXT`); full GeoJSON synced after landing | Remote solar farms with zero cellular/Wi-Fi coverage |
| **D. DJI Drone (No Pixhawk)** | DJI OcuSync / RC (no onboard Jetson) | 2–10 km | Proprietary | Post-flight EXIF/DJI-XMP ingest (`module_a_pipeline.py`) | Quickest field collection without building a custom Pixhawk drone |

**Recommended progression:** Start with **Method A** on your lab Wi-Fi (test today using `mavlink_sim_bridge.py` + `gcs_sync_agent.py`), wire Pixhawk `TELEM2` → Jetson UART for first flights, and add a \$40–\$60 **SiK 433/915 MHz telemetry radio dongle** (**Method B**) before outdoor solar farm operations.

---

## 3. Test Live Integration Today (No Drone Required)

You can test the exact air-to-ground UDP + IP-dongle architecture right now between your **Windows laptop (GCS)** and **Jetson Orin Nano** over lab Wi-Fi/LAN.

### Step 1 — Stream Simulated MAVLink Telemetry to the Jetson
On your **laptop** (or in Terminal 1 on the Jetson using `127.0.0.1`):
```bash
# Replace <JETSON_IP> with your Jetson's IP (check via `hostname -I` on Jetson)
python pipeline/mavlink_sim_bridge.py --target udpout:<JETSON_IP>:14550 --rate 5.0 --loop
```

### Step 2 — Run `jetson_edge_runner.py` Listening for Live MAVLink on the Jetson
In **Terminal 1 on the Jetson** (inside `.venv`):
```bash
source ~/Drone-Solar-Workshop-II/.venv/bin/activate

# Prepare a small test folder if you don't have a camera yet
mkdir -p /tmp/bench_imgs
python3 -c "import numpy as np, cv2; [cv2.imwrite(f'/tmp/bench_imgs/f_{i:03d}.jpg', np.full((720,1280,3),120,np.uint8)) for i in range(10)]"

python3 pipeline/jetson_edge_runner.py \
    --mavlink udp:0.0.0.0:14550 \
    --mission outputs/mission.json \
    --images-dir /tmp/bench_imgs \
    --export-every 2 \
    --fps 2.0 \
    --out outputs/live_sim_test
```

### Step 3 — Sync Snapshots from Jetson → Laptop 3D HUD
In **Terminal 2 on the Jetson**:
```bash
python3 pipeline/gcs_sync_agent.py --serve --dir outputs/live_sim_test --port 8765
```

On your **Ground Station laptop**:
```bash
# Terminal 1: pull live GeoJSON / geo_state snapshots into local outputs/
python pipeline/gcs_sync_agent.py --pull http://<JETSON_IP>:8765 --out outputs --interval 2

# Terminal 2: launch the Ground Control Station 3D HUD
python -m streamlit run dashboard/dashboard.py
```

*(You can also upload a newly planned `mission.json` from the laptop to the Jetson before flight:)*
```bash
python pipeline/gcs_sync_agent.py --push-mission outputs/mission.json --to http://<JETSON_IP>:8765
```

---

## 4. Transitioning to a Real Pixhawk / ArduPilot / PX4 Drone

### A. Hardware Wiring: Pixhawk `TELEM2` ↔ Jetson Orin Nano 40-Pin Header
| Pixhawk `TELEM2` Pin | Jetson Orin Nano 40-Pin Header | Signal |
|---|---|---|
| `TX` (Pin 2) | **Pin 10** (`UART1_RXD`) | Pixhawk → Jetson |
| `RX` (Pin 3) | **Pin 8** (`UART1_TXD`) | Jetson → Pixhawk |
| `GND` (Pin 6) | **Pin 6** (`GND`) | Common ground *(do NOT connect 5V between Pixhawk and Jetson)* |

*(Alternative: connect a USB cable from Pixhawk micro-USB/USB-C to a Jetson USB port → `/dev/ttyACM0`, or use a USB-to-TTL FTDI dongle → `/dev/ttyUSB0`.)*

### B. Configure Pixhawk Parameters (in QGroundControl / Mission Planner)
* `SERIAL2_PROTOCOL = 2` (MAVLink 2)
* `SERIAL2_BAUD = 921` (921600 baud, or `57` for 57600)
* `SR2_POSITION = 5`, `SR2_EXTRA1 = 5` (5 Hz `GLOBAL_POSITION_INT` + `ATTITUDE`)

### C. Enable UART & `mavlink-router` on Jetson Orin Nano
On the Jetson, disable the serial login console on UART and grant `dialout` access:
```bash
sudo systemctl disable --now nvgetty
sudo usermod -aG dialout "$USER"
ls -l /dev/ttyTHS*   # Typically /dev/ttyTHS1 on Orin Nano
```

Use **`mavlink-router`** so both `jetson_edge_runner.py` (onboard) and QGroundControl (on your laptop via Wi-Fi/4G dongle) share the Pixhawk telemetry cleanly. Example `/etc/mavlink-router/main.conf`:
```ini
[General]
TcpServerPort = 5760

[UartEndpoint pixhawk]
Device = /dev/ttyTHS1
Baud = 921600

[UdpEndpoint local_edge_runner]
Mode = Normal
Address = 127.0.0.1
Port = 14550

[UdpEndpoint gcs_laptop]
Mode = Normal
Address = <GCS_LAPTOP_IP>
Port = 14550
```

Then run `jetson_edge_runner.py` against the local `mavlink-router` UDP endpoint (`--mavlink udp:127.0.0.1:14550`)—the exact same command you already validated in Section 3!

---

## 5. Multi-Vendor Drone Hardware Profiles & Mission Exports (`module_c/drone_hal.py`)

`Drone-Solar-Workshop-II` ships with **11 verified preloaded drone profiles** in `module_c/drone_hal.py` (synced to SQLite) plus a **Register Custom Drone** form in **Settings → Drone Configuration**, and exports missions in **4 universal formats** from **Plan Mission**:

| Ecosystem | Preloaded Profiles | Native Protocol / Telemetry | Mission Export Format |
|---|---|---|---|
| **Open-Source MAVLink + Jetson** | `SCOUT_01`, `HOLYBRO_X500_SIYI_A8`, `HOLYBRO_X500_IMX477`, `PX4_GENERIC_MAVLINK` | MAVLink 2.0 (UART / USB / SiK / UDP) + Gimbal v2 (`GIMBAL_DEVICE_ATTITUDE_STATUS`) | **QGC `.plan`** |
| **DJI Enterprise** | `DJI_M3E`, `DJI_M3T`, `DJI_M30T`, `DJI_M350_P1` | DJI Pilot 2 WPML + EXIF/`drone-dji:*` XMP ingest | **DJI WPML `.kmz`** |
| **DJI Prosumer** | `DJI_AIR2S` | EXIF/XMP ingest | **Waypoint `.csv`** (Litchi / generic) |
| **Autel Enterprise** | `AUTEL_EVO2_PRO` | Autel Explorer + EXIF ingest | **KML 2.2 `.kml`** |
| **Parrot / NDAA** | `PARROT_ANAFI_USA` | MAVLink / RTSP / KML | **QGC `.plan`** or **`.kml`** |
| **Custom Companion / ROS 2 / Cloud** | Register via **Settings → Drone Configuration** | `HttpTelemetryTransport` (`--http-telemetry <URL>`) or MAVLink 2.0 | Any of the 4 formats |

*On the Jetson Orin Nano, pass `--profile <DRONE_ID>` to `pipeline/jetson_edge_runner.py` to auto-apply camera intrinsics and gimbal yaw frame conventions.*
