# Drone Hardware, Propulsion, RF Links & Video Reference

Companion manual for `drone-hal-integration/SKILL.md` covering battery/propulsion engineering, ESC protocols, RC/telemetry links, and low-latency digital video pipelines.

---

## 1. Propulsion & Power Systems (LiPo vs Li-Ion 21700)

| Metric | LiPo Pouch Cells (40C–70C+) | Li-Ion 21700 Cylindrical (Molicel P42A/P45B, Samsung 50S) |
|---|---|---|
| **Cell / Pack Energy Density** | ~150–180 Wh/kg cell / ~130–160 Wh/kg pack | ~240–270 Wh/kg cell / ~200–240 Wh/kg pack |
| **Nominal / Max Voltage** | 3.7 V / 4.2 V per cell | 3.6 V / 4.2 V per cell |
| **Continuous Discharge** | 25C–70C+ (high burst power) | 5C–11C (~20–50 A per cell) |
| **Internal Resistance ($R_{int}$)** | Very low (2–5 mΩ) — minimal voltage sag | Moderate (12–25 mΩ) — pronounced sag if overdrawn |
| **Cycle Life** | ~150–300 cycles | ~500–1,000+ cycles |

- **Multirotor Hover vs VTOL Quadplane Trade-Off:**
  - Multirotor hover typically draws **3C–6C continuous**; aggressive wind rejection or heavy payload transitions favor **LiPo** to maintain high Thrust-to-Weight Ratio (TWR) without tripping low-voltage failsafes.
  - VTOL quadplane fixed-wing cruise drops to **0.5C–1.5C**, where high-drain **Li-Ion 21700** packs (e.g., 6S2P–6S4P using Molicel P42A/P45B or Samsung 50S) deliver **30–50% longer net endurance** and 3× longer cycle life. Avoid low-drain 21700 cells (e.g., Samsung 50E, ~1–2C max) for VTOL/multirotor hover.

---

## 2. ESC & Motor Control Protocols
- **DShot (`DShot150` / `300` / `600` / `1200`):** Digital, CRC-checked motor throttle protocol replacing analog PWM/OneShot/MultiShot (no ESC throttle calibration drift).
- **Bidirectional DShot:** Returns per-motor eRPM telemetry over the same signal wire, enabling dynamic **RPM Harmonic Notch Filtering** in ArduPilot, PX4, and Betaflight.
- **AM32 Open-Source ESC Firmware (`https://github.com/AlmightyMouse/AM32-MultiRotor-ESC-FW`):** Modern 32-bit open ESC firmware supporting Bidirectional DShot, sine startup, and telemetry across STM32/AT32/GD32 ESC hardware.

---

## 3. RC & Telemetry RF Links
- **ExpressLRS (`https://github.com/ExpressLRS/ExpressLRS`):**
  - Open-source, ultra-low-latency, long-range RC link built on Semtech LoRa chips (2.4 GHz SX1280 / sub-GHz SX1276).
  - Connects to flight controllers over serial **CRSF (Crossfire)** protocol; ideal for manual FPV/safety pilot override and NimbusOS/Betaflight stacks.
- **mLRS (`https://github.com/olliw42/mLRS` | `https://github.com/olliw42/mLRS-docu`):**
  - Open-source long-range LoRa link combining **RC + bidirectional MAVLink 2.0 telemetry** (~3–5 kB/s on 2.4 GHz alongside 50 Hz RC).
  - Supports `mavlinkx` framing compression, SiK telemetry replacement, and serial/DroneCAN transports (see [rdk_x5_stop_and_scan.md](./rdk_x5_stop_and_scan.md) for Workshop II bonding with Tailscale via `mavlink-router`).

---

## 4. Low-Latency Digital Video & Relay Pipelines
- **OpenIPC (`https://github.com/OpenIPC/firmware` | `https://github.com/OpenIPC/majestic`):**
  - Open-source Linux firmware for IP camera SoCs (SigmaStar, Hisilicon, Goke, Ingenic, Allwinner). Its **Majestic** streamer outputs hardware-encoded H.264/H.265 over RTSP, RTMP, WebRTC, and snapshots.
- **RubyFPV & OpenIPC Companion (`https://github.com/OpenIPC/companion`):**
  - Open-source digital FPV ground station and telemetry system paired with OpenIPC air units over custom Wi-Fi/wfb-ng RF modulation for minimal glass-to-glass latency.
- **GStreamer & MediaMTX (`https://github.com/bluenviron/mediamtx`):**
  - **GStreamer** handles hardware-accelerated decode/encode and stream pushing (`rtspclientsink`, `whipclientsink`) on companion computers or ground stations.
  - **MediaMTX** (single-binary Go media router) ingests RTSP/WHIP/SRT/RTMP from the ground relay or drone and fans out sub-second **WebRTC** or LL-HLS streams to GCS web dashboards and multiple viewers simultaneously.
