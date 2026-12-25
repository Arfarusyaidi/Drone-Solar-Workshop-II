#!/usr/bin/env python3
"""
gcs_sync_agent.py - Pure-Stdlib Air-to-Ground Snapshot Sync Bridge (Jetson <-> GCS)
===================================================================================
Syncs lightweight inspection outputs (GeoJSON, geo_state, mission, telemetry, summary)
between the onboard Jetson Orin Nano and the Ground Control Station (Streamlit 3D HUD)
over any Wi-Fi, 4G LTE, Mesh, or TurtleBot-style IP dongle link.

Zero external dependencies (Python 3.10+ standard library only).

Modes
  1. Onboard Server (run on Jetson Orin Nano alongside `jetson_edge_runner.py`):
       python3 pipeline/gcs_sync_agent.py --serve --dir outputs --port 8765

  2. Ground Station Poller (run on GCS laptop alongside `dashboard/dashboard.py`):
       python pipeline/gcs_sync_agent.py --pull http://<JETSON_IP>:8765 --out outputs --interval 3

  3. Pre-Flight Mission Push (upload planned `mission.json` from GCS -> Jetson):
       python pipeline/gcs_sync_agent.py --push-mission outputs/mission.json --to http://<JETSON_IP>:8765
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

SYNC_FILES: Tuple[str, ...] = (
    "module_b_inventory.geojson",
    "module_b_geo_state.json",
    "module_b_mission_constraints.json",
    "mission.json",
    "pipeline_summary.json",
    "telemetry_used.csv",
)

LIVE_FRAME_FILENAME = "latest_frame.jpg"
LIVE_DETECTIONS_FILENAME = "latest_detections.json"
LIVE_ENDPOINTS: Dict[str, Tuple[str, str]] = {
    "live/frame.jpg": (LIVE_FRAME_FILENAME, "image/jpeg"),
    "live/detections.json": (LIVE_DETECTIONS_FILENAME, "application/json; charset=utf-8"),
}


def _file_manifest(root: Path) -> Dict[str, Dict[str, object]]:
    files: Dict[str, Dict[str, object]] = {}
    for name in SYNC_FILES:
        p = root / name
        if p.is_file():
            data = p.read_bytes()
            files[name] = {
                "size": len(data),
                "mtime": round(p.stat().st_mtime, 3),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
    return {
        "server_time": round(time.time(), 3),
        "dir": str(root),
        "files": files,
    }


def _atomic_write(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def _make_handler(serve_dir: Path, allow_mission_upload: bool):
    class SyncHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            # Keep onboard logs concise
            return

        def _send_json(self, code: int, payload: Dict[str, object]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].strip("/")
            if path in ("", "health", "manifest.json"):
                self._send_json(HTTPStatus.OK, _file_manifest(serve_dir))
                return
            if path in LIVE_ENDPOINTS:
                filename, ctype = LIVE_ENDPOINTS[path]
                target = serve_dir / filename
                try:
                    data = target.read_bytes()
                except FileNotFoundError:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"live preview missing: {filename}"})
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            if path.startswith("files/"):
                name = path[len("files/"):]
                if name not in SYNC_FILES:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"file not allowed: {name}"})
                    return
                target = serve_dir / name
                if not target.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"file missing: {name}"})
                    return
                data = target.read_bytes()
                ctype = "text/csv; charset=utf-8" if name.endswith(".csv") else "application/json; charset=utf-8"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].strip("/")
            if path == "live" or path.startswith("live/"):
                # Drain small unread POST bodies so Windows TCP stacks do not send RST before client reads 405
                try:
                    unread = int(self.headers.get("Content-Length", "0") or 0)
                    if 0 < unread <= 65_536:
                        self.rfile.read(unread)
                except ValueError:
                    pass
                raw = json.dumps({"error": "live endpoints are read-only"}, ensure_ascii=False).encode("utf-8")
                self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
                self.send_header("Allow", "GET")
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
                return
            if path != "mission":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknown POST endpoint"})
                return
            if not allow_mission_upload:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "mission upload disabled on server"})
                return
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0 or length > 2_000_000:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid payload size"})
                return
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
                if not isinstance(parsed, dict) or "mission_id" not in parsed:
                    raise ValueError("JSON must be a mission object containing 'mission_id'")
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid mission JSON: {exc}"})
                return
            _atomic_write(serve_dir / "mission.json", raw)
            print(f"[GCS-Sync] Received mission.json (mission_id={parsed.get('mission_id')}, {len(raw)} bytes)")
            self._send_json(HTTPStatus.OK, {"status": "saved", "mission_id": parsed.get("mission_id")})

    return SyncHandler


def create_server(
    serve_dir: Path,
    host: str = "0.0.0.0",
    port: int = 8765,
    allow_mission_upload: bool = True,
) -> ThreadingHTTPServer:
    serve_dir.mkdir(parents=True, exist_ok=True)
    return ThreadingHTTPServer((host, port), _make_handler(serve_dir, allow_mission_upload))


def run_server(serve_dir: Path, host: str, port: int, allow_mission_upload: bool) -> int:
    server = create_server(serve_dir, host=host, port=port, allow_mission_upload=allow_mission_upload)
    print(f"[GCS-Sync] Serving snapshots from {serve_dir} on http://{host}:{port} (mission_upload={allow_mission_upload})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[GCS-Sync] Server stopped.")
    finally:
        server.server_close()
    return 0


def _http_get(url: str, timeout: float = 5.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "WORKSHOP-II-GCSSync/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def run_poller(base_url: str, out_dir: Path, interval: float, once: bool) -> int:
    base = base_url.rstrip("/")
    out_dir.mkdir(parents=True, exist_ok=True)
    known_hashes: Dict[str, str] = {}
    print(f"[GCS-Sync] Polling {base} -> {out_dir} every {interval:.1f}s (once={once})")
    try:
        while True:
            try:
                manifest = json.loads(_http_get(f"{base}/manifest.json").decode("utf-8"))
                files = manifest.get("files") or {}
                updated = []
                for name, meta in files.items():
                    sha = str(meta.get("sha256", ""))
                    if sha and known_hashes.get(name) == sha:
                        continue
                    data = _http_get(f"{base}/files/{name}")
                    _atomic_write(out_dir / name, data)
                    known_hashes[name] = sha
                    updated.append(f"{name} ({len(data)} B)")
                if updated:
                    ts = time.strftime("%H:%M:%S")
                    print(f"  [{ts}] Synced: {', '.join(updated)}")
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                ts = time.strftime("%H:%M:%S")
                print(f"  [{ts}] Link waiting ({exc})")
            if once:
                break
            time.sleep(max(0.5, interval))
    except KeyboardInterrupt:
        print("\n[GCS-Sync] Poller stopped.")
    return 0


def run_push_mission(mission_path: Path, base_url: str) -> int:
    raw = mission_path.read_bytes()
    parsed = json.loads(raw.decode("utf-8"))
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/mission",
        data=raw,
        method="POST",
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        body = resp.read().decode("utf-8")
    print(f"[GCS-Sync] Uploaded {mission_path.name} (mission_id={parsed.get('mission_id')}) -> {body}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Pure-stdlib air-to-ground snapshot sync bridge (Jetson <-> GCS)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serve", action="store_true", help="Run onboard snapshot server on the Jetson")
    mode.add_argument("--pull", metavar="URL", help="Run GCS poller pulling snapshots from http://<JETSON_IP>:8765")
    mode.add_argument("--push-mission", metavar="PATH", help="Upload a mission.json file to the onboard Jetson server")

    ap.add_argument("--dir", default="outputs", help="Directory to serve in --serve mode (default: outputs)")
    ap.add_argument("--host", default="0.0.0.0", help="Bind host for --serve mode (default: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8765, help="Bind port for --serve mode (default: 8765)")
    ap.add_argument("--no-mission-upload", action="store_true", help="Disable POST /mission endpoint in --serve mode")
    ap.add_argument("--out", default="outputs", help="Local destination directory for --pull mode (default: outputs)")
    ap.add_argument("--interval", type=float, default=3.0, help="Poll interval in seconds for --pull mode (default: 3.0)")
    ap.add_argument("--once", action="store_true", help="Sync once and exit in --pull mode")
    ap.add_argument("--to", default="http://127.0.0.1:8765", help="Target server URL for --push-mission")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.serve:
        return run_server(Path(args.dir), args.host, args.port, not args.no_mission_upload)
    if args.pull:
        return run_poller(args.pull, Path(args.out), args.interval, args.once)
    return run_push_mission(Path(args.push_mission), args.to)


if __name__ == "__main__":
    sys.exit(main())
