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


def _send_pose(conn, pose: Dict[str, float], boot_ms: int) -> None:
    """Emit HEARTBEAT, GLOBAL_POSITION_INT, ATTITUDE, and MOUNT_ORIENTATION for one DronePose."""
    from pymavlink import mavutil

    lat_e7 = int(round(float(pose["latitude"]) * 1e7))
    lon_e7 = int(round(float(pose["longitude"]) * 1e7))
    alt_mm = int(round(float(pose["altitude_m"]) * 1000.0))
    hdg_cdeg = int(round((float(pose.get("yaw", 0.0)) % 360.0) * 100.0))

    conn.mav.heartbeat_send(
        mavutil.mavlink.MAV_TYPE_QUADROTOR,
        mavutil.mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA,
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
        0, 0, 0,  # vx, vy, vz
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
                _send_pose(conn, pose, boot_ms)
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
    ap.add_argument("--verbose", action="store_true", help="Print every transmitted pose")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run_simulator(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
