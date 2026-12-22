#!/usr/bin/env python3
"""
mavlink_sim_bridge.py - Live MAVLink 2.0 Telemetry Simulator for Bench & Dongle Testing
=======================================================================================
Replays a recorded flight telemetry CSV (e.g., module_c/data/2_drone_telemetry_per_frame.csv)
as real MAVLink packets over UDP or Serial so you can test `pipeline/jetson_edge_runner.py`
in `--mavlink` mode over Wi-Fi / LAN / USB-TTL dongle without owning a physical Pixhawk yet.

Emitted MAVLink Messages (matching `MavlinkTelemetrySource` in `jetson_edge_runner.py`):
  - HEARTBEAT
  - GLOBAL_POSITION_INT  (lat, lon, relative_alt, hdg)
  - ATTITUDE             (roll, pitch, yaw in radians)
  - MOUNT_ORIENTATION    (gimbal roll, pitch, yaw in degrees)

Examples
  # 1. Loopback test on the Jetson itself
  python3 pipeline/mavlink_sim_bridge.py --target udpout:127.0.0.1:14550 --loop

  # 2. Stream from Ground Station laptop -> Jetson Orin Nano over Wi-Fi / IP dongle
  python pipeline/mavlink_sim_bridge.py --target udpout:192.168.1.50:14550 --rate 5.0 --loop
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "module_a"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import module_a_pipeline as mod_a  # noqa: E402

DEFAULT_CSV = ROOT / "module_c" / "data" / "2_drone_telemetry_per_frame.csv"


def _send_pose(
    conn,
    pose: Dict[str, float],
    boot_ms: int,
    *,
    autopilot: str = "ardupilot",
    emit_rangefinder: bool = False,
    emit_optflow: bool = False,
) -> None:
    """Emit HEARTBEAT, GLOBAL_POSITION_INT, ATTITUDE, MOUNT_ORIENTATION, and optional
    downward DISTANCE_SENSOR (132) + OPTICAL_FLOW_RAD (106) for one DronePose."""
    from pymavlink import mavutil

    lat_e7 = int(round(float(pose["latitude"]) * 1e7))
    lon_e7 = int(round(float(pose["longitude"]) * 1e7))
    alt_m = float(pose["altitude_m"])
    alt_mm = int(round(alt_m * 1000.0))
    hdg_cdeg = int(round((float(pose.get("yaw", 0.0)) % 360.0) * 100.0))
    ap_enum = (
        mavutil.mavlink.MAV_AUTOPILOT_PX4
        if str(autopilot).strip().lower() == "px4"
        else mavutil.mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA
    )

    conn.mav.heartbeat_send(
        mavutil.mavlink.MAV_TYPE_QUADROTOR,
        ap_enum,
        mavutil.mavlink.MAV_MODE_FLAG_GUIDED_ENABLED,
        0,
        mavutil.mavlink.MAV_STATE_ACTIVE,
    )
    conn.mav.global_position_int_send(
        boot_ms,
        lat_e7,
        lon_e7,
        alt_mm,   # AMSL placeholder = AGL for bench sim
        alt_mm,   # relative_alt (AGL in mm)
        0, 0, 0,  # vx, vy, vz (0 cm/s settled hover)
        hdg_cdeg,
    )
    conn.mav.attitude_send(
        boot_ms,
        math.radians(float(pose.get("roll", 0.0))),
        math.radians(float(pose.get("pitch", 0.0))),
        math.radians(float(pose.get("yaw", 0.0))),
        0.0, 0.0, 0.0,
    )
    conn.mav.mount_orientation_send(
        boot_ms,
        float(pose.get("gimbal_roll", 0.0)),
        float(pose.get("gimbal_pitch", -90.0)),
        float(pose.get("gimbal_yaw", 0.0)),
        float(pose.get("gimbal_yaw", 0.0)),
    )
    if emit_rangefinder:
        cur_cm = max(20, min(4000, int(round(alt_m * 100.0))))
        conn.mav.distance_sensor_send(
            boot_ms,
            20,     # min_distance (cm)
            4000,   # max_distance (cm)
            cur_cm, # current_distance (cm)
            mavutil.mavlink.MAV_DISTANCE_SENSOR_LASER,
            0,
            mavutil.mavlink.MAV_SENSOR_ROTATION_PITCH_270,  # 25 = downward AGL
            0,
        )
    if emit_optflow:
        conn.mav.optical_flow_rad_send(
            boot_ms * 1000,               # time_usec (uint64)
            0,                            # sensor_id (uint8)
            20000,                        # integration_time_us (uint32)
            0.0,                          # integrated_x (rad)
            0.0,                          # integrated_y (rad)
            0.0,                          # integrated_xgyro (rad)
            0.0,                          # integrated_ygyro (rad)
            0.0,                          # integrated_zgyro (rad)
            2500,                         # temperature (int16, cdegC = 25.0 C)
            210,                          # quality (uint8, 0..255)
            20000,                        # time_delta_distance_us (uint32)
            max(0.3, min(40.0, alt_m)),   # distance (float, m)
        )


def run_simulator(args: argparse.Namespace) -> int:
    os.environ.setdefault("MAVLINK20", "1")
    try:
        from pymavlink import mavutil
    except ImportError as exc:
        raise RuntimeError("pymavlink is required: pip install pymavlink") from exc

    csv_path = Path(args.csv)
    rows = mod_a.load_telemetry(csv_path)
    if not rows:
        raise RuntimeError(f"No telemetry rows found in {csv_path}")

    poses: List[Dict[str, float]] = [mod_a.pose_from_row(r) for r in rows]
    period_s = 1.0 / max(float(args.rate), 0.1)

    print(
        f"[MAVLink-Sim] Streaming {len(poses)} poses from {csv_path.name} -> {args.target} "
        f"at {args.rate:.1f} Hz (loop={args.loop})"
    )
    conn = mavutil.mavlink_connection(
        args.target,
        baud=args.baud,
        source_system=args.sysid,
        source_component=args.compid,
    )

    t0 = time.monotonic()
    sent = 0
    try:
        while True:
            for idx, pose in enumerate(poses):
                boot_ms = int((time.monotonic() - t0) * 1000.0) & 0xFFFFFFFF
                _send_pose(
                    conn,
                    pose,
                    boot_ms,
                    autopilot=args.autopilot,
                    emit_rangefinder=bool(args.emit_rangefinder),
                    emit_optflow=bool(args.emit_optflow),
                )
                sent += 1
                if args.verbose or (sent == 1) or (sent % max(1, int(args.rate * 2)) == 0):
                    print(
                        f"  [tx #{sent:>5} | row {idx:>3}/{len(poses)}] "
                        f"lat={pose['latitude']:.6f} lon={pose['longitude']:.6f} "
                        f"alt={pose['altitude_m']:.1f}m yaw={pose['yaw']:.1f}deg "
                        f"gimbal_pitch={pose['gimbal_pitch']:.1f}deg"
                    )
                time.sleep(period_s)
            if not args.loop:
                break
    except KeyboardInterrupt:
        print(f"\n[MAVLink-Sim] Stopped after {sent} telemetry frames.")
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Replay recorded flight telemetry CSV as live MAVLink 2.0 packets over UDP or Serial"
    )
    ap.add_argument(
        "--target",
        default="udpout:127.0.0.1:14550",
        help="MAVLink target endpoint (e.g. udpout:127.0.0.1:14550, udpout:<JETSON_IP>:14550, or /dev/ttyUSB0)",
    )
    ap.add_argument("--baud", type=int, default=57600, help="Serial baud rate if --target is a UART/USB device")
    ap.add_argument("--csv", default=str(DEFAULT_CSV), help="Path to telemetry CSV")
    ap.add_argument("--rate", type=float, default=5.0, help="Publish rate in Hz (default: 5.0)")
    ap.add_argument("--loop", action="store_true", help="Loop continuously over the CSV until Ctrl+C")
    ap.add_argument("--sysid", type=int, default=1, help="MAVLink source system ID (default: 1)")
    ap.add_argument("--compid", type=int, default=1, help="MAVLink source component ID (default: 1)")
    ap.add_argument(
        "--autopilot",
        choices=("ardupilot", "px4"),
        default="ardupilot",
        help="Simulated autopilot stack advertised in HEARTBEAT",
    )
    ap.add_argument(
        "--emit-rangefinder",
        action="store_true",
        help="Also emit downward DISTANCE_SENSOR (ID 132, PITCH_270) AGL packets",
    )
    ap.add_argument(
        "--emit-optflow",
        action="store_true",
        help="Also emit OPTICAL_FLOW_RAD (ID 106) hover-stability packets",
    )
    ap.add_argument("--verbose", action="store_true", help="Print every transmitted pose")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run_simulator(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
