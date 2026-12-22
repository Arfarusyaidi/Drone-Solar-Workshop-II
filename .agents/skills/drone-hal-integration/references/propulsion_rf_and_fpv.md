# Propulsion, RF & Digital FPV Reference

Reference manual for `drone-hal-integration/SKILL.md` covering battery/propulsion sizing, DShot & Bidirectional ESC telemetry, vibration/harmonic notch filtering, and RF/telemetry/digital FPV links (ExpressLRS, mLRS, OpenIPC/WFB-ng/RubyFPV).

---

## 1. Battery & Propulsion Sizing

### LiPo vs Li-Ion 21700 Trade-Off
| Chemistry | Gravimetric Energy | Continuous Discharge | Voltage Sag | Best Role |
|---|---|---|---|---|
| **LiPo** (e.g., 4S/6S pouch) | **`~150–180 Wh/kg`** | High (`25C–100C` burst) | Low under gusts & climbs | Heavy-lift inspection, windy solar farms, agile recovery maneuvers |
| **Li-Ion 21700** (e.g., Molicel P42A/P45B/P50B) | **`~240–260 Wh/kg`** | Lower (`~5C–10C`, typically `30–45 A`/cell max) | Higher under hard throttle transients | Long-endurance mapping, smooth cruise, Stop-and-Scan low-C hover profiles |

### Airframe Thrust, KV & Power Rail Rules
- **Thrust-to-Weight Ratio (TWR):** Target **hover throttle `<= 50%`** (`>= 2:1` TWR minimum; `>= 2.5:1` recommended for gust margin and emergency climb on inspection multirotors).
- **Motor KV, Prop & Cell Matching:** No-load speed scales as $\text{RPM}_{\text{no-load}} \approx \text{KV} \times V_{\text{nom}}$. Pair **larger-diameter, lower-pitch propellers** with **lower-KV motors** and higher voltage (`6S`/`12S`) to minimize copper ($I^2R$) losses and maximize hover efficiency (g/W).
- **Isolated BEC Power Rails:** Never power a flight controller, high-torque gimbal servo, and companion computer (RDK X5 / Jetson Orin Nano) from a single shared linear or under-rated BEC. Use **separate regulated switching BECs** with bulk capacitance / LC filtering so motor current spikes or servo stalls cannot brown out the FC or Linux SBC.

---

## 2. Digital ESCs, DShot & Bidirectional Telemetry

### Standard 16-Bit DShot Frame
- **Bit Layout:** `[Throttle:11 | TelemetryReq:1 | CRC:4]`
  - **Throttle (`11 bits`):** `0` = Disarm, `1–47` = Special commands (beep, reverse direction, 3D mode, save settings), **`48–2047`** = 2,000 linear throttle steps.
  - **Telemetry bit (`1 bit`):** Requests UART/EDT status telemetry frame.
  - **CRC (`4 bits`):** 4-bit XOR checksum over the upper three nibbles: `crc = (val ^ (val >> 4) ^ (val >> 8)) & 0x0F`.
- **DShot600 Timing (`600 kbps`):**
  - Bit period = **`1.67 us`**
  - Logic `0` high pulse: **`T0H = 625 ns`** (`37.5%` duty)
  - Logic `1` high pulse: **`T1H = 1250 ns`** (`75.0%` duty)
  - *(DShot300 doubles all timings: `3.33 us` period, `1250 ns` / `2500 ns`—often preferred on noisy long-arm inspection builds.)*

### Bidirectional DShot (eRPM Feedback)
- **Line Polarity & Turnaround:** Idle state is **inverted (`idle = 1`)**; pulses pull low. After receiving a frame, the FC releases the line and waits **`~30 us`** for the ESC reply on the same signal wire.
- **12-Bit e-Period Encoding:** Reply encodes `eee mmmmmmmmm` (3-bit exponent `E`, 9-bit mantissa `M`), where electrical rotation period in microseconds is **`e-period = M << E` us** (`0xFFF` = motor stopped). Divide electrical RPM by `motor_poles / 2` to obtain mechanical RPM.
- **Wire Encoding & Bitrate:** The 12-bit value + **inverted 4-bit XOR CRC** (16 bits total) is mapped via **4-to-5-bit GCR** into **20 bits**, then **NRZI-encoded into 21 bits** (starting with a leading `0`) and transmitted back at **`5/4x` forward DShot bitrate**:
  - DShot300 → **`375 kbps`** reply
  - DShot600 → **`750 kbps`** reply

### Extended DShot Telemetry (EDT) & Firmware Support
- **EDT v1.0:** Time-multiplexes ESC health metrics directly inside the Bidirectional DShot return channel (no extra telemetry wire): **Temperature (`T`)**, **Voltage (`V`)**, **Current (`I`)**, and stress/debug status.
- **EDT v2.0:** Adds real-time fault & diagnostic flags for **motor demag**, **desync**, **stall**, and extended status reporting.
- **Supported ESC Firmwares:** **BLHeli_32 (`>= 32.7.0`)**, **AM32** (open-source STM32/AT32), **Bluejay** (open-source 8-bit EFM8), and **JESC**.

---

## 3. Vibration & Filter Tuning

### Betaflight: 36-Notch RPM Filtering & Dynamic Idle
- **RPM Filtering:** Uses live per-motor eRPM from Bidirectional DShot to place **36 dynamic narrow notch filters** (**3 harmonics × 4 motors × 3 gyro axes**) directly over motor/propeller noise peaks, cutting gyro phase lag dramatically compared to wide static low-pass filters.
- **Dynamic Idle:** Closed-loop PID controller maintaining a minimum motor RPM floor (e.g., `25–35` hundred RPM) during zero-throttle descents or aggressive flips, preventing airmode desyncs and improving propwash authority.

### ArduPilot: Dynamic Harmonic Notch & Static PID Notches
- **Dynamic Harmonic Notch (`INS_HNTCH_*`):**
  - **`INS_HNTCH_MODE`:** `0` = Disabled, `1` = Throttle-based, `2` = RPM sensor, `3` = **ESC Telemetry / BiDir DShot** (preferred when supported), `4` = **Dynamic FFT** (in-flight spectrum peak tracking), `5` = RPM2 sensor.
  - **`INS_HNTCH_HMNCS`:** Bitmask selecting tracked harmonics (e.g., `1`=fundamental, `3`=1st+2nd, `7`=1st+2nd+3rd).
  - **`INS_HNTCH_OPTS`:** Bitmask enabling **double/triple notch** width, **per-motor independent notches** (with ESC telemetry), and dynamic bandwidth scaling.
- **Static / Structural Notches:** ArduPilot also supports a secondary harmonic notch (`INS_HNTC2_*`) plus up to **8 static PID/gyro notches** to suppress fixed frame arm or camera-mast resonant modes identified in DataFlash batch FFT logs (`INS_LOG_BAT_MASK`).

---

## 4. RF, Telemetry & Digital FPV Links

### ExpressLRS (v4.1.0)
| Band / Mode | Transceiver | Packet Rate & Sensitivity Range | Notes |
|---|---|---|---|
| **2.4 GHz** | SX128x / LR1121 | **`50 Hz` (`-115 dBm`)** → **`F1000` / `K1000` (`-103 dBm`)** | High refresh rate, compact antennas; `F1000` (FLRC) / `K1000` (FSK) for ultra-low latency |
| **900 MHz** | SX127x / LR1121 | **`25 Hz` (`-123 dBm`)** → **`K1000 Full` (`-101 dBm`)** | Maximum diffraction/penetration and long-range link margin |
| **GemX (Dual-Band)** | Dual-band LR1121 | **`X150Hz`** / **`X100Hz Full`** | Simultaneous 900 MHz + 2.4 GHz dual-band diversity for interference immunity |
| **Gemini (Dual-Channel)** | Dual same-band TX/RX | Same-band simultaneous dual-frequency | True RF diversity eliminating single-channel multipath fades |

- **MAVLink-over-ELRS:** Uses the ESP **Stubborn Sender** reliable framing transport over ELRS telemetry/link channels, scaling from **`~50 B/s`** (long-range low-rate LoRa) up to **`8,845 B/s`** on high-rate Gemini modes—suitable for QGC/Mission Planner telemetry, parameter tweaks, and compact waypoint uploads.

### mLRS (Workshop-II Tested Link)
- Open-source LoRa 2.4 GHz / 915 MHz combined RC + **MAVLink 2.0** link (~3–5 kB/s with `Rx Ser Link Mode = mavlinkx` compression alongside 50 Hz RC).
- For full mLRS configuration, SiK telemetry replacement, and `mavlink-router` bonding with Cellular/Tailscale on the RDK X5, see [rdk_x5_stop_and_scan.md](./rdk_x5_stop_and_scan.md).

### OpenIPC + WFB-ng / RubyFPV Digital Video
- **Air-Unit SoCs & Streamers:** **SigmaStar `SSC338Q`** or **Goke `GK7205`** camera modules running **`Majestic`** or **`Waybeam`** H.264/H.265 streamers at up to **`144 fps`** with slice-based low-latency encoding.
- **RF Front-End:** USB/PCIe Wi-Fi adapters based on **`RTL8812EU`** (preferred high-power/sensitivity) or **`RTL8812AU`** operating in raw **802.11 monitor + packet injection** mode (no Wi-Fi association or ACK stalls).
- **WFB-ng / RubyFPV Link Layer:**
  - **SIMD Smart FEC:** High-throughput Reed-Solomon forward error correction recovering lost air packets without retransmission latency.
  - **`adaptive-link`:** Dynamically adapts encoder bitrate, Wi-Fi MCS index, FEC ratio, and TX power in real time from ground-station SNR/RSSI/FEC feedback.
  - **Security & Telemetry:** **`libsodium`** stream encryption & authentication; native **MAVLink packet aggregation** multiplexed onto the same digital RF link.
- **Ground Playback:** **PixelPilot** (Android/RK3566/Radxa/Linux) achieves **`~26–67 ms` glass-to-glass** latency (hardware decode + direct display pipeline).
