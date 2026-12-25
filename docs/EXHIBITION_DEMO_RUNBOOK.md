# Solar Scout AI — Exhibition Live Demo Runbook & Operator Field Guide

**Target Event Readiness:** Before 6 January 2027 · **Dashboard Stack:** Streamlit 1.68 + MapLibre/Three.js 3D Tactical HUD + YOLO26n + Pure-Stdlib APIs

This runbook is the single booth-side reference for wiring, launching, choreographing, recovering, and defending the **Solar Scout AI** Ground Control Station (GCS) and airborne companion stack.

---

## 1. Booth Hardware Wiring & Exact Startup Commands

### A. NVIDIA Jetson Orin Nano (Primary Onboard Edge AI + Preview Server)

**Hardware Wiring (Pixhawk `TELEM2` ↔ Jetson 40-Pin Header):**
- `Pixhawk TELEM2 TX (Pin 2)` → `Jetson Pin 10 (UART1_RXD)`
- `Pixhawk TELEM2 RX (Pin 3)` → `Jetson Pin 8 (UART1_TXD)`
- `Pixhawk TELEM2 GND (Pin 6)` → `Jetson Pin 6 (GND)` *(never bridge 5V between Pixhawk and Jetson)*
- *Alternative bench link:* USB cable from Pixhawk directly to Jetson (`/dev/ttyACM0`) or GCS laptop (`COMx`), plus CSI/USB camera attached to Jetson.

**Exact Onboard Commands (2 Terminals on Jetson):**

```bash
# Terminal 1 — Indoor 0-GPS Close-Up Bench Vision (writes ONLY latest_frame.jpg + latest_detections.json)
# Safe for exhibition booths: NEVER overwrites outputs/module_b_inventory.geojson or mission_control.db
source ~/Drone-Solar-Workshop-II/.venv/bin/activate
python3 pipeline/jetson_edge_runner.py \
  --indoor-preview \
  --save-preview \
  --vision-mode direct_stage2 \
  --camera 0 \
  --fps 2.0 \
  --preview-max-width 960 \
  --out outputs/live_preview
```

```bash
# Terminal 2 — Companion Edge HTTP Server (Port :8765, 100% pure Python stdlib)
source ~/Drone-Solar-Workshop-II/.venv/bin/activate
python3 pipeline/gcs_sync_agent.py --serve --dir outputs/live_preview --port 8765
```

> **Note:** On Jetson with exported TensorRT engines (`python3 pipeline/jetson_edge_runner.py --export-tensorrt`), `jetson_edge_runner.py` automatically prefers `.engine` FP16 weights over `.pt`.

---

### B. D-Robotics RDK X5 (Lightweight Airborne Relay: Raw RTSP/USB + `mavlink-router`)

For Jan 6 booth demos on the **RDK X5**, keep the board focused on low-latency telemetry routing + raw video streaming while the Windows GCS laptop runs `live_vision_service.py`:

**Hardware Wiring:**
- Pixhawk `TELEM2` → RDK X5 UART (`/dev/ttyS1 @ 921600`)
- Optional mLRS LoRa RF dongle (`/dev/ttyUSB0 @ 115200`) + Wi-Fi/Tailscale UDP to Windows GCS `:14550`
- USB/MIPI camera streamed via raw RTSP (`rtsp://<RDK_IP>:8554/stream`) or plugged directly via USB UVC into the GCS laptop

**Exact RDK X5 Commands:**

```bash
# 1. Configure bonded MAVLink router (update <GCS_LAPTOP_IP> inside main.conf)
sudo cp pipeline/rdk_x5_mavlink_router.conf.example /etc/mavlink-router/main.conf
sudo systemctl enable --now mavlink-router

# 2. Stream raw RTSP video to Windows GCS (example with MediaMTX / GStreamer / FFmpeg)
#    Then in GCS Live Vision panel select "Direct RTSP" -> rtsp://<RDK_IP>:8554/stream
#    (or connect USB UVC camera directly to laptop and select "USB / Webcam" -> 0)
```

---

### C. Windows GCS Laptop (Mission Control Dashboard + Optional Local REST API)

**Terminal 1 — Streamlit Ground Control Station (`:8501`):**
```powershell
$env:YOLO_CONFIG_DIR = "$env:TEMP\ultralytics_cfg"
python -m streamlit run dashboard/dashboard.py --server.port 8501
```
*(Or double-click `start_dashboard.bat` from the repository root.)*

**Terminal 2 — Optional Local GCS REST API (`:8000`, Pure Stdlib + OpenAPI 3.1):**
```powershell
# Localhost-only (default, safe for single-laptop judge browser/curl demo):
python pipeline/gcs_rest_api.py --host 127.0.0.1 --port 8000

# Optional LAN demo (Bearer token REQUIRED for non-localhost bind):
$env:SOLAR_SCOUT_API_TOKEN = "demo-secret-token"
python pipeline/gcs_rest_api.py --host 0.0.0.0 --port 8000
```
Open **`http://127.0.0.1:8000/api/v1/docs`** in any browser for the 100% offline interactive OpenAPI 3.1 explorer.

**Terminal 3 (Optional) — Built-In MAVLink Simulator (No Physical Pixhawk Powered):**
```powershell
python pipeline/mavlink_sim_bridge.py --target udpout:127.0.0.1:14550 --rate 5.0 --emit-rangefinder --emit-optflow --loop
```
Then connect the GCS in **Settings → Drone Configuration** to `udp:0.0.0.0:14550`.

---

### D. 3-Layer Zero-Dependency API Reference (`:8765`, `:8000`, Open-Meteo)

All three API layers require **zero additional `pip install` packages** (`ThreadingHTTPServer` + `urllib.request`, pure Python 3.10+ stdlib verified by AST tests).

| Layer | Service & Port | Key Endpoints | Auth / Caching / Fail-Safe Behavior |
|---|---|---|---|
| **Layer 1: Companion Edge HTTP** | `pipeline/gcs_sync_agent.py` **(`:8765`)** | `GET /health`, `GET /manifest.json`, `GET /files/{name}`<br>`GET /live/frame.jpg` *(read-only, `image/jpeg`)*<br>`GET /live/detections.json` *(read-only, `application/json`)*<br>`POST /mission` *(pre-flight mission upload)* | Read-only `/live/*` endpoints (`POST /live/*` → `405`), `Cache-Control: no-store`, atomic `os.replace` writes. Returns `404` JSON if preview not yet generated. |
| **Layer 2: Local GCS REST API** | `pipeline/gcs_rest_api.py` **(`:8000`)** | `GET /api/v1/health`, `GET /api/v1/status`<br>`GET /api/v1/telemetry`, `GET /api/v1/weather`<br>`GET /api/v1/live/frame.jpg`, `GET /api/v1/live/detections`<br>`GET /api/v1/missions`, `GET /api/v1/missions/{id}`<br>`GET /api/v1/findings`, `GET /api/v1/findings/{id}`<br>`GET /api/v1/work-orders`, `PATCH /api/v1/work-orders/{id}`<br>`GET /api/v1/openapi.json`, `GET /api/v1/docs` | Binds `127.0.0.1:8000` by default. `PATCH` enforces strict enum validation (`400`), `64 KiB` body limit (`413`), optional `Authorization: Bearer <token>` (`401`), and persists directly to SQLite. `/api/v1/docs` has zero external CDN links. |
| **Layer 3: Pre-Flight Weather API** | `dashboard/services/weather_service.py` **(Open-Meteo)** | `GET https://api.open-meteo.com/v1/forecast`<br>*(wind `10m`, gusts `10m`, precip, cloud cover, shortwave irradiance, temp)* | Keyless, `2.5 s` strict timeout, `10 min` in-memory TTL cache. Limits: `GO` (`<= 8 m/s` wind, `<= 11 m/s` gust, `0 mm` rain), `CAUTION` (`8–11 m/s` wind / `11–14 m/s` gust / `<= 0.2 mm` rain), `NO-GO` (`> 11 m/s` wind / `> 14 m/s` gust / `> 0.2 mm` rain). Degrades to `OFFLINE` without blocking UI. |

**Quick Judge Verification Commands (PowerShell):**
```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/status | ConvertTo-Json -Depth 4
Invoke-RestMethod "http://127.0.0.1:8000/api/v1/findings?condition=Damaged" | ConvertTo-Json -Depth 3
```

---

## 2. 3-Minute Live Demo Choreography (Plan C Instrument Rail)

Follow the single-row **Instrument Rail** across the top of the dashboard (`1. Array` → `2. Plan` → `3. Fly & Cam` → `4. Review`; the sidebar starts collapsed to maximize screen space):

| Time | Workflow Step | Operator Actions | Key Talking Points for Judges |
|---|---|---|---|
| **0:00 – 0:35** | **`1. Array`**<br>*(Site Overview)* | 1. Point out the poster-scale **Array Verdict Strip** (`DAMAGED · SOILED · NORMAL` + mono telemetry) readable from 2 m away.<br>2. Click any panel to show **inline RGB crop evidence + 1-click Quick Triage** (`Confirm + Wash`, `Confirm + Replace`, `Clear`).<br>3. Highlight the **Module D Inverter Risk & Yield Alert Card** flagging `CLUSTER11` & `CLUSTER06` (excluding high-output `CLUSTER13`), then click **`Plan Targeted Inspection`** (`ov_plan_targeted_btn`). | *"We close the loop between plant SCADA analytics and drone dispatch—instead of blindly flying the entire solar farm, Module D tells the pilot exactly which inverter clusters need inspection."* |
| **0:35 – 1:10** | **`2. Plan`**<br>*(Plan Mission)* | 1. Show that `Stop-and-Scan Targets` + `Defects only` pre-loaded automatically.<br>2. Point to the **Live Weather & Pre-Flight Gate** (Open-Meteo wind/gust/rain/irradiance `GO / CAUTION / NO-GO / OFFLINE` pill).<br>3. Click **`Generate Route`** (`plan_generate_route_btn`) to show Module B polygon & restricted-zone segment validation.<br>4. Click **`Launch in Live Drone Operations`** (`plan_launch_live_ops_btn`). | *"Module B validates every polygon and checks route segments—not just vertices—against restricted zones before exporting universal QGC `.plan`, DJI `.kmz`, `.kml`, or `.csv` missions."* |
| **1:10 – 2:25** | **`3. Fly & Cam`**<br>*(Mission Control — Live Drone Operations)* | 1. Toggle **`Indoor bench anchor (0-GPS)`** (`ON`) and physically tilt/rotate the Pixhawk so the 3D Tactical HUD responds live with the compact single-line **`INDOOR BENCH ANCHOR (0-GPS)`** telemetry stamp (`0 sats` + live Roll/Pitch/Yaw/Gimbal/Battery).<br>2. Open **`Map layers & advanced`** popover → toggle **`Thin-pole 3D demo`** to show the anisotropic 3D XYZ safety envelope.<br>3. In the **Live Camera Vision** panel, select **`Close-Up Bench (Direct Stage-2)`** + **`Conservative OOD (T=1.0, thr=0.50)`**, click **`Start Live Vision`**, then switch **Viewport focus** to **`Camera 75%`** so judges see the poster-scale **Live Verdict Banner** (`DAMAGED` / `DIRTY OR SOILED` / `NORMAL`) and setup tucked neatly inside the **`Camera & AI setup`** popover.<br>4. Click **`Freeze`** → **`Save Snapshot`**, then show the **Pre-Flight Go/No-Go Pill** and double-gated MAVLink deck (`Upload Mission`, `ROI`, `NADIR/FORWARD`, `Set Indoor Origin`, `Pause`, `RTH`). | *"Zero faked GPS indoors—real MAVLink attitude is anchored visually while GPS-dependent flight commands stay locked. One click swaps Live YOLO26n Vision to 75% width for tabletop solar panel props with instant Freeze/Snapshot and double safety-gated hardware commands."* |
| **2:25 – 3:00** | **`4. Review`**<br>*(Inspection Findings + Optional `:8000`)* | 1. Click **`4. Review`** in the Instrument Rail.<br>2. Select a flagged panel, update review status / severity / work order (persisted to SQLite).<br>3. Click **`Generate PDF Report`** and highlight the honest RGB-only disclaimer.<br>4. *(Optional)* Switch to browser tab `http://127.0.0.1:8000/api/v1/docs` to show the live OpenAPI 3.1 REST API. | *"Every detection flows through Module B's multi-frame verifier into SQLite work orders, audit-ready PDFs, and a zero-dependency REST API ready for CMMS or mobile maintenance crews."* |

---

## 3. Wi-Fi Drop Recovery Ladder & OOD Calibration Recommendation

### A. 4-Tier Live Vision Failover Ladder (Zero Dashboard Restart Required)

If exhibition hall Wi-Fi drops, stalls, or suffers RF congestion, switch the **Source** selector in the Live Camera Vision panel down the ladder in under 5 seconds:

1. **Tier 1 — `Companion HTTP (:8765)` *(Primary Jetson Mode)*:** Pulls pre-annotated `/live/frame.jpg` + `/live/detections.json` from Jetson Orin Nano (`live_vision_service.py` runs zero local YOLO). On Wi-Fi loss, enters `RECONNECTING` cleanly within `2.0 s` without blocking Streamlit.
2. **Tier 2 — `Direct RTSP` *(RDK X5 / IP Camera Mode)*:** Connects directly to `rtsp://<IP>:8554/stream` with `CAP_PROP_BUFFERSIZE = 1` (lowest latency) and runs local YOLO26n on the GCS laptop with `2.0 s` auto-reconnect.
3. **Tier 3 — `USB / Webcam` *(Wired Fail-Safe)*:** Plug a USB webcam (index `0`) directly into the GCS laptop — **100% immune to venue Wi-Fi**.
4. **Tier 4 — `Offline Exhibition Demo` (`demo_fallback`, *Guaranteed Ultimate Fallback*):** Cycles local SPDD-3K / `kwmk` validation frames (or deterministic synthetic fallback frame) through **real live YOLO26n inference** — **100% offline**, zero Wi-Fi and zero camera hardware required.

> **Weather API fail-safe:** Open-Meteo enforces a `2.5 s` timeout and degrades to `OFFLINE` automatically without freezing `Plan Mission` or `Mission Control`.

---

### B. Measured Read-Only OOD Calibration Diagnostic (`calibrated_spdd3k` vs. `conservative_ood`)

`module_a/models/calibration.json` (`temperature = 0.5`, `threshold_ratio`, `class_thresholds = 0.35`) is **kept frozen** as our verified in-distribution SPDD-3K production benchmark (`mAP@50 = 0.896`, `mAP@50-95 = 0.760`, `99.34%` 3-class selective accuracy at `98.7%` coverage, `ECE = 0.0342` on 300 unseen SPDD-3K test frames).

To verify behavior under **out-of-distribution (OOD) domain shift** (high-altitude aerial UAV imagery from a different sensor/lighting domain), we executed a read-only diagnostic comparing **`calibrated_spdd3k` (`T=0.5, thr=0.35`)** against **`conservative_ood` (`T=1.0, thr=0.50`)** using the promoted Stage-2 checkpoint (`module_a/solar_defect_model_best.pt`, 7 classes) on **20 sample aerial UAV images** from `module_a/validation_data/kwmk_solar_panel_val/images/val/` and **27 extracted GT panel crops** (`min(w,h) >= 24 px`, `12%` context pad):

| Evaluation Slice (`kwmk` OOD Aerial Samples) | Profile | Total Detections / Classified | Mean Calibrated Conf | Class Distribution | Abstention (`None` / `Uncertain`) | Observed OOD Effect |
|---|---|---:|---:|---|---|---|
| **Direct Stage-2 on 20 Full Aerial Frames** (`infer_direct_stage2`) | `calibrated_spdd3k` (`T=0.5, thr=0.35`) | `3` dets (`3/20` frames) | `0.6165` | `Damaged: 3` (`Defective: 3`) | `17/20` frames (`85.0%`) | Baseline OOD false-alarm rate |
| **Direct Stage-2 on 20 Full Aerial Frames** (`infer_direct_stage2`) | `conservative_ood` (`T=1.0, thr=0.50`) | `2` dets (`2/20` frames) | `0.6183` | `Damaged: 2` (`Defective: 2`) | `18/20` frames (`90.0%`) | **`-33.3%` OOD full-frame detections** (`3 → 2`) |
| **Direct Stage-2 on 27 GT Aerial Panel Crops** (`>=24 px, 12% pad`) | `calibrated_spdd3k` (`T=0.5, thr=0.35`) | `3` dets (`3/27` crops) | `0.8112` | `Damaged: 2, Normal: 1` | `24/27` crops (`88.9%`) | `T=0.5` sharpens OOD confidence upward |
| **Direct Stage-2 on 27 GT Aerial Panel Crops** (`>=24 px, 12% pad`) | `conservative_ood` (`T=1.0, thr=0.50`) | `3` dets (`3/27` crops) | `0.7189` | `Damaged: 2, Normal: 1` | `24/27` crops (`88.9%`) | **`-0.0923` lower OOD overconfidence** (`0.8112 → 0.7189`) |
| **2-Stage Aerial Cascade on 20 Frames** (`infer()`, `71` Stage-1 panels) | `calibrated_spdd3k` (`T=0.5, thr=0.35`) | `15` classified / `71` panels | — | `Damaged: 13, Normal: 2` | `56/71` `Uncertain` (`78.9%`) | More borderline OOD panels flagged `Damaged` |
| **2-Stage Aerial Cascade on 20 Frames** (`infer()`, `71` Stage-1 panels) | `conservative_ood` (`T=1.0, thr=0.50`) | `13` classified / `71` panels | — | `Damaged: 11, Normal: 2` | `58/71` `Uncertain` (`81.7%`) | **`-15.4%` OOD `Damaged` alarms** (`13 → 11`); `Normal` preserved (`2/2`) |

**Exhibition Booth Calibration Recommendation:**
- Use **`Calibrated SPDD-3K (T=0.5)`** when demonstrating on **in-distribution SPDD-3K close-up solar panel imagery** (matching the verified `99.34%` selective accuracy / `0.0342` ECE benchmark).
- Switch the live UI toggle to **`Conservative OOD (T=1.0, thr=0.50)`** whenever pointing a **live webcam or drone camera at physical booth panels, posters, or harsh exhibition hall lighting** — this removes `T=0.5` confidence sharpening (`-0.092` mean confidence shift on OOD crops) and cuts borderline OOD `Damaged` false alarms by `15.4%–33.3%` while keeping `calibration.json` 100% frozen.

---

## 4. Evidence-Backed Judge Q&A Card

### Q1: *"Can your RGB camera detect electrical hot spots or internal cell faults?"*
**Honest Answer:** **No — and our system explicitly enforces that boundary.** RGB YOLO26n detects *visible* surface conditions (`Normal`, `Dirty or soiled` via `Bird Drop`/`Dusty`, and `Damaged` via visible cracks/breakage). It never claims thermal/IR fault confirmation. Every generated PDF inspection report (`dashboard/services/report_service.py`) prints an explicit RGB-only scope disclaimer, and high-severity findings recommend `Physical & IR Verification` or dual-sensor payloads (`DJI_M3T` / `DJI_M30T` profiles are already supported in `drone_hal.py`).

### Q2: *"How do you know your 99.34% Stage-2 accuracy isn't data leakage from augmented crops?"*
**Evidence:** `module_a/prepare_spdd3k_dataset.py` enforces strict **zero-leakage manifest partitioning** using tracked Zenodo split manifests (`10.5281/zenodo.21280336`) over Mendeley SPDD-3K (`10.17632/8x7wjsr94v.1`): **`2,400 train / 300 val / 300 unseen test`** with an automated assertion that pairwise overlaps are `0`. Hybrid crop augmentation and oversampling are generated strictly inside `train`; temperature scaling (`T = 0.5`) and `threshold_ratio` (`0.35`) are fit on `val` only (`329` units) and evaluated out-of-sample on `test` (`308` unseen units): `mAP@50 = 0.8956`, `mAP@50-95 = 0.7597`, `99.34%` 3-class selective accuracy at `98.7%` coverage, `ECE = 0.0342`, `NLL = 0.0981`.

### Q3: *"Why is the drone appearing on the solar farm map indoors when there is no GPS?"*
**Honest Answer:** Indoors, Pixhawk reports `0` GPS satellites (`has_gps_fix = False`). We never spoof GPS packets. When the operator explicitly enables **`Indoor bench anchor (0-GPS)`**, the dashboard displays an unmistakable **`INDOOR BENCH ANCHOR (0-GPS)`** warning banner, keeps `0 sats` in the telemetry strip, and keeps GPS-dependent flight commands (`Upload Planned Mission`) disabled—anchoring *only* the visual 3D HUD drone marker at the site reference coordinates so judges can watch real MAVLink Roll/Pitch/Yaw/Gimbal/Battery respond live as we tilt the airframe.

### Q4: *"How does your 3D avoidance handle thin poles or overhead wires that standard depth averaging misses?"*
**Evidence:** `pipeline/obstacle_perception_3d.py` feeds pure-stdlib `module_c/reactive_avoidance.py` (`SafetyEnvelope3D` + `LocalObstacleMap3D` + `PureJsonRiskGBDT`) and supports RGB-D, LiDAR, rangefinder rings, and Apache-2.0 `Depth-Anything-V2-Small` (24.8M, 99.2 MB). Instead of mean-pooling depth (which erases thin poles), it applies a **3×3 speckle filter + 2nd-nearest order-statistic min-pooling** plus an **RGB vertical-edge / stereo-hole booster**. The anisotropic XYZ envelope (`R_xy = 1.2 m` + velocity braking, `R_z_up = 0.6 m`, `R_z_down = 1.0 m`, `+0.25 m` tall-pole buffer) automatically chooses lateral sidestepping (`0.0 m` wasted vertical climb). Verified at `F1 = 0.9964`, `ROC-AUC = 0.9987`, **`0` collisions across `5/5` unseen gauntlets**, and `12.43 µs/candidate`.

### Q5: *"Can this integrate with an existing solar O&M CMMS, ERP, or mobile crew app?"*
**Evidence:** Yes. `pipeline/gcs_rest_api.py` runs a standalone, zero-dependency **OpenAPI 3.1 REST API** on `:8000` (pure Python stdlib, offline interactive `/api/v1/docs`) exposing telemetry, weather, missions, findings, live annotated frames, and work orders. External apps can update maintenance assignments via `PATCH /api/v1/work-orders/{id}` (with strict enum validation, `64 KiB` body cap, and optional Bearer token authentication via `SOLAR_SCOUT_API_TOKEN`), writing directly into the same SQLite database (`outputs/mission_control.db`) read by the Streamlit GCS.

### Q6: *"What is the practical ROI of combining Module D plant analytics with the drone?"*
**Evidence:** Blindly flying an entire utility-scale solar farm wastes battery cycles and operator hours on healthy strings. Module D's strictly causal temporal-holdout models (`RandomForest` next-day underperformance `Acc = 0.9911`, `F1 = 0.8676`, `ROC-AUC = 0.9863`; `RidgeRegression` daily energy forecast `R² = 0.9345`, `MAE = 1,278 kWh` with 90% CI; directional `StandardScaler → IsolationForest` across 13 clusters) flag only true underperformers (`CLUSTER11`, `CLUSTER06`) while properly excluding high-output outlier `CLUSTER13`. One click on **`Plan Targeted Inspection`** dispatches a focused **Stop-and-Scan** mission directly to high-risk clusters, turning periodic sweeps into yield-prioritized predictive maintenance.
