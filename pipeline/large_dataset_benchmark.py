#!/usr/bin/env python3
"""
large_dataset_benchmark.py — Large-Dataset Pipeline Stress-Tester & Public Web Dataset Runner
=============================================================================================
Tests the completed Module A (YOLO26n) -> Module B (ModuleBEdge) -> Dashboard pipeline at scale
without modifying any core module logic or overwriting baseline `outputs/`.

Two isolated benchmark dataset tracks (written under `outputs/datasets/<profile>/`):

  1. `synthetic-large` (`outputs/datasets/large_synthetic_1800/`):
     Uses `module_b_edge.SyntheticFarm` (independent nadir pinhole camera projection with realistic
     GPS/IMU noise, bbox pixel jitter, detection dropout, flickering false positives, missing-panel
     gaps, dirty/soiled panels, and damaged panels) across a multi-swath lawnmower survey (~1,500
     frames over 1,800 ground-truth solar panels, ~25,000+ raw frame detections).

  2. `public-web` (`outputs/datasets/public_web_solar/`):
     Downloads publicly licensed aerial/UAV solar PV RGB imagery over direct HTTPS (Hugging Face
     Datasets Server REST API / Hugging Face Hub public dataset files — zero login, API key, or
     CAPTCHA), runs real `ModuleAInference` (YOLO26n two-stage cascade), pairs a continuous survey
     flight telemetry track, and streams schema "1.0" packets through `ModuleBEdge`.

Usage:
    python pipeline/large_dataset_benchmark.py synthetic-large --nx 60 --ny 30
    python pipeline/large_dataset_benchmark.py public-web --max-frames 120
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
import tracemalloc
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "pipeline", ROOT / "module_a", ROOT / "module_b"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import module_a_pipeline as mod_a  # noqa: E402
import module_b_edge as mod_b      # noqa: E402
import run_current_pipeline as rcp # noqa: E402

DATASETS_ROOT = ROOT / "outputs" / "datasets"

# Public, unauthenticated Hugging Face aerial/UAV solar panel datasets (queried via HF public APIs)
PUBLIC_HF_CANDIDATES: Sequence[Tuple[str, str, str]] = (
    ("Manishsahu53/Solar-Panel-Thermal-Drone-UAV-Images", "default", "train"),
    ("alkzar90/CC6204-Hackaton-Cubiertas-Solares", "default", "train"),
    ("segments/sidewalk-semantic", "default", "train"),  # not used unless solar query matches; kept out below
)

PUBLIC_HF_SOLAR_REPOS: Sequence[str] = (
    "AIDroneMap/aidm-solar-park",
    "seyeddd/Solar-Panel-Thermal-Drone-UAV-Images",
    "Manishsahu53/Solar-Panel-Thermal-Drone-UAV-Images",
)

PUBLIC_ZENODO_RECORDS: Sequence[str] = (
    "15833446",  # DJI Mavic 3T UAV PV farm panel & fault detection dataset (~15.2 MB zip)
)


# --------------------------------------------------------------------------- #
# Track B: Utility-Scale Multi-Swath Synthetic Solar Farm (1,800+ Panels)
# --------------------------------------------------------------------------- #
def _build_lawnmower_mission(
    *,
    mission_id: str,
    target_lat: float,
    target_lon: float,
    nx: int,
    ny: int,
    altitude_m: float = 28.0,
    speed_mps: float = 3.5,
    fps: float = 4.0,
    panel_pitch_x_m: float = 1.15,
    panel_pitch_y_m: float = 1.90,
) -> Dict[str, Any]:
    array_w = nx * panel_pitch_x_m
    array_l = ny * panel_pitch_y_m
    margin = 26.0
    aoi_w = round(array_w + 2.0 * margin, 1)
    aoi_l = round(array_l + 2.0 * margin, 1)
    frame = mod_b.LocalFrame(target_lat, target_lon)
    hw, hl = aoi_w / 2.0, aoi_l / 2.0
    poly = [
        list(frame.to_ll(-hl, -hw)),
        list(frame.to_ll(-hl, hw)),
        list(frame.to_ll(hl, hw)),
        list(frame.to_ll(hl, -hw)),
    ]
    return {
        "mission_id": mission_id,
        "aoi": {
            "target_lat": target_lat,
            "target_lon": target_lon,
            "area_width_m": None,
            "area_length_m": None,
            "grid_heading_deg": 0.0,
            "polygon": poly,
        },
        "survey": {
            "altitude_m": altitude_m,
            "target_gsd_cm_px": None,
            "forward_overlap": 0.78,
            "side_overlap": 0.65,
            "drone_speed_mps": speed_mps,
            "camera_fps": fps,
            "exposure_s": 0.001,
            "altitude_min_m": 10.0,
            "altitude_max_m": 80.0,
        },
        "camera": {
            "focal_length_mm": 10.0,
            "sensor_width_mm": 13.2,
            "sensor_height_mm": 8.8,
            "image_w": 2400,
            "image_h": 1600,
            "cx": None,
            "cy": None,
        },
        "solar_array": {
            "panel_width_m": 1.0,
            "panel_length_m": 1.72,
            "panel_pitch_x_m": panel_pitch_x_m,
            "panel_pitch_y_m": panel_pitch_y_m,
        },
        "processing": {
            "max_active_tracks": max(3000, nx * ny + 500),
            "max_detections_per_frame": 250,
            "max_obs_per_track": 10,
        },
    }


def _evaluate_ground_truth(
    farm: mod_b.SyntheticFarm,
    all_objs: Sequence[Mapping[str, Any]],
    inventory: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Fast spatial-grid ground-truth matcher in local metres for multi-thousand-panel farms."""
    truth_panels = [o for o in all_objs if o["visible"] and o["kind"] == "panel"]
    inv_panels = [it for it in inventory if it.get("object_kind") == "panel"]
    if not truth_panels or not inv_panels:
        return {"truth_panels": len(truth_panels), "inventory_panels": len(inv_panels), "matched": 0}

    grid = mod_b.GridIndex(1.0)
    inv_ne: List[Tuple[float, float, Mapping[str, Any]]] = []
    for it in inv_panels:
        n, e = farm.frame.to_ne(float(it["latitude"]), float(it["longitude"]))
        inv_ne.append((n, e, it))
        grid.add(n, e)

    errs_m: List[float] = []
    class_exact = 0
    for o in truth_panels:
        best_d = 1e9
        best_it = None
        for idx in grid.near(float(o["n"]), float(o["e"]), 0.6):
            in_n, in_e, cand = inv_ne[idx]
            d = math.hypot(in_n - float(o["n"]), in_e - float(o["e"]))
            if d < best_d:
                best_d = d
                best_it = cand
        if best_it is not None and best_d <= 0.45:
            errs_m.append(best_d)
            if int(best_it.get("class_id", -1)) == int(o["cls"]):
                class_exact += 1

    errs_sorted = sorted(errs_m)
    n_m = len(errs_sorted)
    return {
        "truth_panels": len(truth_panels),
        "inventory_panels": len(inv_panels),
        "matched": n_m,
        "recall_pct": round(100.0 * n_m / max(1, len(truth_panels)), 2),
        "class_accuracy_pct": round(100.0 * class_exact / max(1, n_m), 2),
        "pos_error_mean_cm": round(100.0 * statistics.fmean(errs_sorted), 2) if n_m else None,
        "pos_error_p95_cm": round(100.0 * errs_sorted[int(0.95 * (n_m - 1))], 2) if n_m else None,
        "pos_error_max_cm": round(100.0 * errs_sorted[-1], 2) if n_m else None,
    }


def run_synthetic_large(
    *,
    nx: int = 60,
    ny: int = 30,
    altitude_m: float = 14.0,
    speed_mps: float = 3.2,
    min_frames: int = 1400,
    seed: int = 42,
    profile_name: Optional[str] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate and benchmark a utility-scale multi-swath synthetic solar farm dataset."""
    total_slots = nx * ny
    prof = profile_name or f"large_synthetic_{total_slots}"
    dest = Path(out_dir) if out_dir is not None else (DATASETS_ROOT / prof)
    dest.mkdir(parents=True, exist_ok=True)

    mission_id = f"BENCH_SYN_{total_slots}"
    mission = _build_lawnmower_mission(
        mission_id=mission_id,
        target_lat=2.313800,
        target_lon=102.319000,
        nx=nx,
        ny=ny,
        altitude_m=altitude_m,
        speed_mps=speed_mps,
    )

    rng = random.Random(seed)
    hidden = set()
    while len(hidden) < max(4, min(24, total_slots // 120)):
        hidden.add((rng.randrange(1, max(2, nx - 1)), rng.randrange(1, max(2, ny - 1))))

    t_gen0 = time.perf_counter()
    farm = mod_b.SyntheticFarm(
        mission,
        nx=nx,
        ny=ny,
        seed=seed,
        hidden=tuple(sorted(hidden)),
        pixel_sigma=1.8,
        pose_sigma_m=0.025,
        yaw_sigma_deg=0.12,
        drop_rate=0.04,
        false_positive_rate=0.015,
    )

    # Assign realistic solar panel condition distribution (~83% normal, ~10% dirty, ~7% damaged)
    # Remove the 2 default sub-panel defect point objects so catalog tracks represent physical panels cleanly
    panel_objs: List[Dict[str, Any]] = [o for o in farm.objs if o["kind"] == "panel"]
    for o in panel_objs:
        roll = rng.random()
        if roll < 0.068:
            o["cls"], o["name"] = 2, "damaged"
        elif roll < 0.170:
            o["cls"], o["name"] = 1, "dirty"
        else:
            o["cls"], o["name"] = 0, "solar_panel"

    # Spatial bucket index so packet projection is O(visible) instead of O(total_panels) per frame
    bucket_size = 12.0
    buckets: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for o in panel_objs:
        bk = (int(math.floor(float(o["n"]) / bucket_size)), int(math.floor(float(o["e"]) / bucket_size)))
        buckets.setdefault(bk, []).append(o)

    cam = farm.cam
    fov_w_m = (cam.sensor_width_mm / cam.focal_length_mm) * altitude_m
    fov_h_m = (cam.sensor_height_mm / cam.focal_length_mm) * altitude_m
    swath_step_m = max(3.2, fov_w_m * 0.42)       # ~58% side overlap -> multiple independent views per panel

    px_m = float(mission["solar_array"]["panel_pitch_x_m"])
    py_m = float(mission["solar_array"]["panel_pitch_y_m"])
    half_e = 0.5 * nx * px_m + 3.0
    half_n = 0.5 * ny * py_m + 4.0

    num_swaths = max(2, int(math.ceil((2.0 * half_e) / swath_step_m)) + 1)
    # Choose along-track frame spacing to meet both >=76% overlap and min_frames target
    target_per_swath = max(2, int(math.ceil(max(1, min_frames) / num_swaths)))
    along_step_m = min(max(0.45, fov_h_m * 0.24), (2.0 * half_n) / max(1, target_per_swath - 1))
    swath_es = [-half_e + i * (2.0 * half_e / max(1, num_swaths - 1)) for i in range(num_swaths)]

    packets: List[Dict[str, Any]] = []
    poses_used: List[Dict[str, float]] = []
    t0 = 1_790_000_000.0
    t_cur = t0
    fid = 0
    rad_n = int(math.ceil((0.65 * max(fov_w_m, fov_h_m) + 4.0) / bucket_size))

    for s_idx, e_pos in enumerate(swath_es):
        reverse = (s_idx % 2) == 1
        yaw_deg = 180.0 if reverse else 0.0
        n_steps = max(2, int(math.ceil((2.0 * half_n) / along_step_m)) + 1)
        for k in range(n_steps):
            frac = k / max(1, n_steps - 1)
            n_pos = (half_n - frac * 2.0 * half_n) if reverse else (-half_n + frac * 2.0 * half_n)
            bn = int(math.floor(n_pos / bucket_size))
            be = int(math.floor(e_pos / bucket_size))
            nearby: List[Dict[str, Any]] = []
            for dn_b in range(-rad_n, rad_n + 1):
                for de_b in range(-rad_n, rad_n + 1):
                    nearby.extend(buckets.get((bn + dn_b, be + de_b), ()))
            farm.objs = nearby
            alt_now = altitude_m + 0.35 * math.sin(0.06 * fid)
            pk = farm.packet(fid, t_cur, (n_pos, e_pos), yaw_deg, alt_now)
            # Attach Module A enrichment metadata so dashboard findings & tables display rich fields
            mod_a_dets = []
            for d_idx, det in enumerate(pk["detections"]):
                pid = f"F{fid:04d}_P{d_idx:03d}"
                cname = str(det[6])
                cond_str = "Damaged" if cname == "damaged" else ("Dirty or soiled" if cname == "dirty" else "Normal")
                det_with_id = list(det) + [pid]
                pk["detections"][d_idx] = det_with_id
                mod_a_dets.append({
                    "panel_id": pid,
                    "bbox": det[:4],
                    "condition": cond_str,
                    "status": "Confirmed",
                    "model1_confidence": det[4],
                    "condition_confidence": det[4],
                    "confidence_source": "synthetic_benchmark",
                    "condition_detail": cname,
                })
            pk["module_a"] = {
                "image_id": f"SYN_SWATH{s_idx + 1:02d}_F{fid:04d}",
                "source": "SyntheticFarm multi-swath pinhole benchmark",
                "detections": mod_a_dets,
            }
            packets.append(pk)
            poses_used.append(dict(pk["drone_pose"]))
            fid += 1
            t_cur += along_step_m / max(0.5, speed_mps)

        # Smooth cross-swath turnaround arc (2 transition frames between passes)
        if s_idx < len(swath_es) - 1:
            next_e = swath_es[s_idx + 1]
            turn_n = (-half_n - 2.0) if reverse else (half_n + 2.0)
            for tf in (0.35, 0.75):
                te = e_pos + tf * (next_e - e_pos)
                farm.objs = []
                pk_t = farm.packet(fid, t_cur, (turn_n, te), 90.0, altitude_m + 0.4)
                pk_t["module_a"] = {
                    "image_id": f"SYN_TURN{s_idx + 1:02d}_F{fid:04d}",
                    "source": "SyntheticFarm turnaround",
                    "detections": [],
                }
                packets.append(pk_t)
                poses_used.append(dict(pk_t["drone_pose"]))
                fid += 1
                t_cur += (0.5 * swath_step_m) / max(0.5, speed_mps)

    farm.objs = panel_objs
    gen_s = time.perf_counter() - t_gen0

    # Stream all packets through real untouched ModuleBEdge and benchmark latency + peak memory
    cfg, tracker_note = rcp.tracker_for("flight", mission)
    cfg.max_active_tracks = max(cfg.max_active_tracks, total_slots + 500)
    cfg.max_archive = max(cfg.max_archive, total_slots * 4)

    eng = mod_b.ModuleBEdge(
        mission,
        tracker_config=cfg,
        event_log_path=dest / "module_b_events.jsonl",
    )

    frame_times_ms: List[float] = []
    ingest_results: List[Dict[str, Any]] = []
    tracemalloc.start()
    t_ing0 = time.perf_counter()
    for pk in packets:
        tf0 = time.perf_counter()
        res = eng.ingest_packet(pk)
        frame_times_ms.append((time.perf_counter() - tf0) * 1000.0)
        ingest_results.append(res)

    t_fin0 = time.perf_counter()
    inventory = eng.finalize_inventory()
    fin_ms = (time.perf_counter() - t_fin0) * 1000.0
    _cur_mem, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_ing_s = time.perf_counter() - t_ing0

    gt_eval = _evaluate_ground_truth(farm, panel_objs, inventory)
    times_sorted = sorted(frame_times_ms)
    raw_det_total = sum(len(pk["detections"]) for pk in packets)

    bench_metrics = {
        "profile": prof,
        "dataset_kind": "synthetic_benchmark",
        "grid_shape": [nx, ny],
        "ground_truth_slots": total_slots,
        "missing_panel_slots": len(hidden),
        "frames_total": len(packets),
        "swaths": num_swaths,
        "raw_detections_streamed": raw_det_total,
        "generation_time_s": round(gen_s, 3),
        "module_b_total_time_s": round(total_ing_s, 3),
        "frame_ms_mean": round(statistics.fmean(times_sorted), 3) if times_sorted else 0.0,
        "frame_ms_median": round(statistics.median(times_sorted), 3) if times_sorted else 0.0,
        "frame_ms_p95": round(times_sorted[int(0.95 * (len(times_sorted) - 1))], 3) if times_sorted else 0.0,
        "frame_ms_max": round(times_sorted[-1], 3) if times_sorted else 0.0,
        "sustained_fps": round(1000.0 / max(1e-6, statistics.fmean(times_sorted)), 1) if times_sorted else 0.0,
        "finalize_ms": round(fin_ms, 2),
        "python_heap_peak_mb": round(peak_mem_bytes / 1e6, 2),
        "accuracy_vs_ground_truth": gt_eval,
    }

    notes = {
        "dataset_kind": "synthetic_benchmark",
        "dataset_label": f"Synthetic Utility-Scale Solar Farm ({gt_eval['inventory_panels']} panels · {len(packets)} frames)",
        "module_a_source": f"SyntheticFarm multi-swath pinhole projection ({nx}x{ny} grid, seed={seed})",
        "image_size": [cam.image_w, cam.image_h],
        "image_size_source": "SyntheticFarm camera intrinsics (2400x1600 px)",
        "telemetry_source": f"Multi-swath boustrophedon flight ({num_swaths} passes at {altitude_m:.1f} m AGL)",
        "benchmark_metrics": bench_metrics,
    }
    summary = rcp._summarize_engine(eng, packets, ingest_results, tracker_note, notes=notes)
    rcp._export_outputs(eng, packets, summary, dest, telemetry_rows=rcp.poses_to_telemetry_rows(poses_used))
    mod_b.atomic_write_text(dest / "benchmark_metrics.json", mod_b.dumps_strict(bench_metrics, indent=2) + "\n")
    return {"out_dir": str(dest), "summary": summary, "benchmark_metrics": bench_metrics}


# --------------------------------------------------------------------------- #
# Track A: Public Web UAV/Aerial Solar RGB Dataset -> Real YOLO26n -> Module B
# --------------------------------------------------------------------------- #
def _http_get_json(url: str, timeout: float = 15.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "SolarFarmMissionControl-Benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_download_file(url: str, dest: Path, timeout: float = 20.0) -> bool:
    req = urllib.request.Request(url, headers={"User-Agent": "SolarFarmMissionControl-Benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    if len(data) < 512:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return True


def download_public_solar_images(images_dir: Path, *, target_count: int = 60) -> Dict[str, Any]:
    """Download public open-access aerial/UAV solar PV RGB images from Hugging Face without keys or login."""
    images_dir.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    existing = sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    sources_used: List[str] = []
    errors: List[str] = []

    if len(existing) >= target_count:
        return {
            "downloaded_now": 0,
            "total_images": len(existing),
            "sources": ["cached_local_downloads"],
            "errors": [],
        }

    downloaded = 0
    for repo in PUBLIC_HF_SOLAR_REPOS:
        if len(existing) + downloaded >= target_count:
            break
        # Method 1: Hugging Face Datasets Server /first-rows or /rows REST endpoint
        try:
            splits_url = f"https://datasets-server.huggingface.co/splits?dataset={urllib.parse.quote(repo)}"
            sp_data = _http_get_json(splits_url, timeout=12.0)
            splits = sp_data.get("splits") or []
            for sp in splits[:2]:
                if len(existing) + downloaded >= target_count:
                    break
                cfg_name = sp.get("config", "default")
                split_name = sp.get("split", "train")
                need = min(100, target_count - (len(existing) + downloaded) + 10)
                rows_url = (
                    "https://datasets-server.huggingface.co/rows?"
                    f"dataset={urllib.parse.quote(repo)}"
                    f"&config={urllib.parse.quote(cfg_name)}"
                    f"&split={urllib.parse.quote(split_name)}"
                    f"&offset=0&length={need}"
                )
                rdata = _http_get_json(rows_url, timeout=18.0)
                for row_wrap in rdata.get("rows") or []:
                    if len(existing) + downloaded >= target_count:
                        break
                    row = row_wrap.get("row") or {}
                    img_src = None
                    for val in row.values():
                        if isinstance(val, Mapping) and isinstance(val.get("src"), str) and val["src"].startswith("http"):
                            img_src = val["src"]
                            break
                        if isinstance(val, list):
                            for item in val:
                                if isinstance(item, Mapping) and isinstance(item.get("src"), str):
                                    img_src = item["src"]
                                    break
                    if not img_src:
                        continue
                    fname = f"hf_{repo.split('/')[-1][:18]}_{row_wrap.get('row_idx', downloaded):04d}.jpg"
                    out_p = images_dir / fname
                    if out_p.exists():
                        continue
                    if _http_download_file(img_src, out_p):
                        downloaded += 1
                        if repo not in sources_used:
                            sources_used.append(repo)
        except Exception as exc:
            errors.append(f"{repo} (datasets-server): {exc}")

        if len(existing) + downloaded >= target_count:
            break

        # Method 2: Hugging Face Hub git tree listing for direct image files
        try:
            tree_url = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
            items = _http_get_json(tree_url, timeout=15.0)
            if isinstance(items, list):
                img_entries = [
                    it for it in items
                    if isinstance(it, Mapping)
                    and it.get("type") == "file"
                    and Path(str(it.get("path", ""))).suffix.lower() in exts
                ]
                for idx_e, it in enumerate(img_entries):
                    if len(existing) + downloaded >= target_count:
                        break
                    rel_path = str(it["path"])
                    quoted_rel = "/".join(urllib.parse.quote(seg) for seg in rel_path.split("/"))
                    raw_url = f"https://huggingface.co/datasets/{repo}/resolve/main/{quoted_rel}"
                    ext = Path(rel_path).suffix.lower() or ".jpg"
                    out_p = images_dir / f"hf_tree_{repo.split('/')[-1][:16]}_{idx_e:04d}{ext}"
                    if out_p.exists():
                        continue
                    if _http_download_file(raw_url, out_p, timeout=30.0):
                        downloaded += 1
                        if repo not in sources_used:
                            sources_used.append(repo)
        except Exception as exc:
            errors.append(f"{repo} (hub-tree): {exc}")

    # Method 3: Zenodo open-access UAV PV inspection record (.zip archive extraction)
    for rec_id in PUBLIC_ZENODO_RECORDS:
        if len(existing) + downloaded >= target_count:
            break
        try:
            rec_data = _http_get_json(f"https://zenodo.org/api/records/{rec_id}", timeout=18.0)
            for f_entry in rec_data.get("files") or []:
                fname = str(f_entry.get("key") or "")
                dl_url = ((f_entry.get("links") or {}).get("self")) or ""
                size_b = int(f_entry.get("size") or 0)
                if fname.lower().endswith(".zip") and dl_url and 0 < size_b <= 60_000_000:
                    tmp_zip = images_dir / f"_zenodo_{rec_id}.zip"
                    if _http_download_file(dl_url, tmp_zip, timeout=45.0):
                        with zipfile.ZipFile(tmp_zip, "r") as zf:
                            members = [
                                m for m in zf.namelist()
                                if not m.endswith("/") and Path(m).suffix.lower() in exts
                                and "__MACOSX" not in m
                            ]
                            for idx_z, m in enumerate(members):
                                if len(existing) + downloaded >= target_count:
                                    break
                                raw_bytes = zf.read(m)
                                if len(raw_bytes) < 512:
                                    continue
                                ext = Path(m).suffix.lower() or ".jpg"
                                out_p = images_dir / f"zenodo_{rec_id}_{idx_z:04d}{ext}"
                                if not out_p.exists():
                                    out_p.write_bytes(raw_bytes)
                                    downloaded += 1
                                    ztag = f"zenodo:{rec_id}"
                                    if ztag not in sources_used:
                                        sources_used.append(ztag)
                        tmp_zip.unlink(missing_ok=True)
        except Exception as exc:
            errors.append(f"zenodo:{rec_id}: {exc}")

    final_imgs = sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    return {
        "downloaded_now": downloaded,
        "total_images": len(final_imgs),
        "sources": sources_used,
        "errors": errors,
    }


def run_public_web_benchmark(
    *,
    max_frames: int = 120,
    download_only: bool = False,
    skip_download: bool = False,
    conf: float = 0.25,
    condition_conf: float = 0.25,
    profile_name: str = "public_web_solar",
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run real Module A YOLO26n inference + ModuleBEdge tracking on downloaded public web solar imagery."""
    dest = Path(out_dir) if out_dir is not None else (DATASETS_ROOT / profile_name)
    images_dir = dest / "raw_images"
    dest.mkdir(parents=True, exist_ok=True)

    dl_info: Dict[str, Any] = {"downloaded_now": 0, "total_images": 0, "sources": [], "errors": []}
    if not skip_download:
        dl_info = download_public_solar_images(images_dir, target_count=min(max_frames, 80))
    if download_only:
        return {"out_dir": str(dest), "download": dl_info}

    import cv2

    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    raw_files = sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    if not raw_files:
        raise RuntimeError(
            f"No public solar images found in {images_dir}. "
            f"Run `python pipeline/large_dataset_benchmark.py public-web --download-only` with network enabled first. "
            f"Download errors: {dl_info.get('errors')}"
        )

    valid_bgrs: List[Tuple[str, Any]] = []
    for p in raw_files:
        img = cv2.imread(str(p))
        if img is not None and img.shape[0] >= 64 and img.shape[1] >= 64:
            valid_bgrs.append((p.stem, img))
    if not valid_bgrs:
        raise RuntimeError(f"Downloaded files in {images_dir} could not be decoded by OpenCV.")

    # Standardize frame dimensions to 640x640 so mission camera intrinsics stay consistent across diverse web photos
    target_w, target_h = 640, 640
    frames_stream: List[Tuple[str, Any]] = []
    aug_modes = ("orig", "flip_h", "flip_v", "rot180")
    idx = 0
    while len(frames_stream) < max_frames:
        base_name, base_bgr = valid_bgrs[idx % len(valid_bgrs)]
        aug = aug_modes[(idx // len(valid_bgrs)) % len(aug_modes)]
        resized = cv2.resize(base_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        if aug == "flip_h":
            resized = cv2.flip(resized, 1)
        elif aug == "flip_v":
            resized = cv2.flip(resized, 0)
        elif aug == "rot180":
            resized = cv2.rotate(resized, cv2.ROTATE_180)
        tag = base_name if aug == "orig" else f"{base_name}_{aug}"
        frames_stream.append((f"{idx:04d}_{tag}", resized))
        idx += 1

    # Build a clean multi-swath survey trajectory over UTeM Solar Farm spaced so frames cover distinct array zones
    mission_id = "PUBLIC_WEB_SOLAR_01"
    n_frames = len(frames_stream)
    swaths = max(3, int(round(math.sqrt(n_frames / 3.0))))
    per_swath = int(math.ceil(n_frames / swaths))
    lat0, lon0 = 2.313800, 102.319000
    lf = mod_b.LocalFrame(lat0, lon0)
    step_along_m = 6.5
    step_across_m = 14.0
    half_n = 0.5 * max(1, per_swath - 1) * step_along_m
    half_e = 0.5 * max(1, swaths - 1) * step_across_m
    margin = 35.0
    poly = [
        list(lf.to_ll(-half_n - margin, -half_e - margin)),
        list(lf.to_ll(-half_n - margin, half_e + margin)),
        list(lf.to_ll(half_n + margin, half_e + margin)),
        list(lf.to_ll(half_n + margin, -half_e - margin)),
    ]
    mission = {
        "mission_id": mission_id,
        "aoi": {
            "target_lat": lat0,
            "target_lon": lon0,
            "area_width_m": None,
            "area_length_m": None,
            "grid_heading_deg": 0.0,
            "polygon": poly,
        },
        "survey": {
            "altitude_m": 24.0,
            "forward_overlap": 0.72,
            "side_overlap": 0.60,
            "drone_speed_mps": 3.2,
            "camera_fps": 1.0,
            "altitude_min_m": 8.0,
            "altitude_max_m": 80.0,
        },
        "camera": {
            "focal_length_mm": 10.0,
            "sensor_width_mm": 13.2,
            "sensor_height_mm": 13.2,
            "image_w": target_w,
            "image_h": target_h,
        },
        "solar_array": {
            "panel_width_m": 1.0,
            "panel_length_m": 1.7,
            "panel_pitch_x_m": 1.15,
            "panel_pitch_y_m": 1.85,
        },
        "processing": {
            "max_active_tracks": 3000,
            "max_detections_per_frame": 200,
            "max_obs_per_track": 10,
        },
    }

    t_load0 = time.perf_counter()
    eng_a = mod_a.ModuleAInference()
    model_load_s = time.perf_counter() - t_load0

    # Because each web image is a separate non-overlapping aerial still, use min_hits=1 so single-frame panels catalog cleanly
    cfg, tracker_note = rcp.tracker_for("batch", mission, min_hits_override=1)
    eng_b = mod_b.ModuleBEdge(
        mission,
        tracker_config=cfg,
        event_log_path=dest / "module_b_events.jsonl",
    )

    packets: List[Dict[str, Any]] = []
    poses_used: List[Dict[str, float]] = []
    ingest_results: List[Dict[str, Any]] = []
    yolo_ms_list: List[float] = []
    modb_ms_list: List[float] = []
    t_epoch = 1_790_100_000.0

    for fid, (img_id, bgr) in enumerate(frames_stream):
        s_idx = fid // per_swath
        k_idx = fid % per_swath
        rev = (s_idx % 2) == 1
        e_m = -half_e + s_idx * step_across_m
        n_m = (half_n - k_idx * step_along_m) if rev else (-half_n + k_idx * step_along_m)
        lat, lon = lf.to_ll(n_m, e_m)
        ts = t_epoch + fid * 2.0
        pose = {
            "latitude": lat,
            "longitude": lon,
            "altitude_m": 24.0,
            "yaw": 180.0 if rev else 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "gimbal_yaw": 0.0,
            "gimbal_pitch": -90.0,
            "gimbal_roll": 0.0,
            "timestamp": ts,
        }

        ty0 = time.perf_counter()
        res_a = eng_a.infer(bgr, image_id=img_id, conf=conf, condition_conf=condition_conf)
        yolo_ms_list.append((time.perf_counter() - ty0) * 1000.0)

        pk = mod_a.build_packet(
            res_a,
            frame_id=fid,
            timestamp=ts,
            pose=pose,
            image_size=(target_w, target_h),
            mission_id=mission_id,
            source=f"public web solar dataset ({eng_a.device})",
            fallback_floor=conf,
        )
        tb0 = time.perf_counter()
        ing = eng_b.ingest_packet(pk)
        modb_ms_list.append((time.perf_counter() - tb0) * 1000.0)

        packets.append(pk)
        poses_used.append(pose)
        ingest_results.append(ing)

    eng_b.finalize_inventory()
    raw_dets = sum(len(pk["detections"]) for pk in packets)
    inferred_sources = list(dl_info.get("sources") or [])
    if not inferred_sources:
        if any(p.name.startswith("hf_aidm-solar-park") for p in raw_files):
            inferred_sources.append("AIDroneMap/aidm-solar-park (Hugging Face — DJI Mavic 3M RTK UAV RGB)")
        if any(p.name.startswith("zenodo_") for p in raw_files):
            inferred_sources.append("Zenodo Open UAV PV Dataset")
        if not inferred_sources:
            inferred_sources.append("cached_public_web_images")

    bench_metrics = {
        "profile": profile_name,
        "dataset_kind": "public_web_real_inference",
        "unique_downloaded_images": len(valid_bgrs),
        "sources": inferred_sources,
        "frames_processed_yolo26n": len(packets),
        "device": str(eng_a.device),
        "model_load_s": round(model_load_s, 3),
        "raw_detections_yolo26n": raw_dets,
        "yolo26n_ms_mean": round(statistics.fmean(yolo_ms_list), 2) if yolo_ms_list else 0.0,
        "yolo26n_ms_p95": round(sorted(yolo_ms_list)[int(0.95 * (len(yolo_ms_list) - 1))], 2) if yolo_ms_list else 0.0,
        "module_b_ms_mean": round(statistics.fmean(modb_ms_list), 3) if modb_ms_list else 0.0,
    }
    notes = {
        "dataset_kind": "public_web_real_inference",
        "dataset_label": f"Public Web Aerial Solar Dataset ({len(valid_bgrs)} web photos · {len(packets)} YOLO26n frames)",
        "module_a_source": f"Real YOLO26n cascade on public web solar imagery ({len(valid_bgrs)} unique photos, device={eng_a.device})",
        "image_size": [target_w, target_h],
        "image_size_source": "standardized 640x640 RGB frames from public web aerial solar dataset",
        "telemetry_source": "Paired lawnmower survey grid poses over UTeM reference frame (no embedded UAV GNSS in public web JPEGs)",
        "benchmark_metrics": bench_metrics,
    }
    summary = rcp._summarize_engine(eng_b, packets, ingest_results, tracker_note, notes=notes)
    rcp._export_outputs(eng_b, packets, summary, dest, telemetry_rows=rcp.poses_to_telemetry_rows(poses_used))
    mod_b.atomic_write_text(dest / "benchmark_metrics.json", mod_b.dumps_strict(bench_metrics, indent=2) + "\n")
    return {"out_dir": str(dest), "summary": summary, "benchmark_metrics": bench_metrics, "download": dl_info}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Large-Dataset Benchmark & Public Web Solar Dataset Runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_syn = sub.add_parser("synthetic-large", help="Generate & benchmark utility-scale multi-swath synthetic solar farm")
    p_syn.add_argument("--nx", type=int, default=60, help="Columns of solar panels across array (default 60)")
    p_syn.add_argument("--ny", type=int, default=30, help="Rows of solar panels along array (default 30)")
    p_syn.add_argument("--altitude", type=float, default=14.0, help="Survey altitude AGL in metres (default 14.0)")
    p_syn.add_argument("--speed", type=float, default=3.2, help="Survey speed in m/s")
    p_syn.add_argument("--min-frames", type=int, default=1400, help="Minimum total telemetry frames across survey")
    p_syn.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_syn.add_argument("--profile", default=None, help="Output profile folder name under outputs/datasets/")

    p_web = sub.add_parser("public-web", help="Download public web aerial solar images and run real YOLO26n -> Module B")
    p_web.add_argument("--max-frames", type=int, default=120, help="Number of frames to process through YOLO26n -> Module B")
    p_web.add_argument("--download-only", action="store_true", help="Only download public web images (network step)")
    p_web.add_argument("--skip-download", action="store_true", help="Use already-downloaded images without network calls")
    p_web.add_argument("--conf", type=float, default=0.25, help="YOLO26n Model 1 panel confidence threshold")
    p_web.add_argument("--condition-conf", type=float, default=0.25, help="YOLO26n Model 2 condition confidence threshold")
    p_web.add_argument("--profile", default="public_web_solar", help="Output profile folder name under outputs/datasets/")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "synthetic-large":
        res = run_synthetic_large(
            nx=args.nx,
            ny=args.ny,
            altitude_m=args.altitude,
            speed_mps=args.speed,
            min_frames=args.min_frames,
            seed=args.seed,
            profile_name=args.profile,
        )
        bm = res["benchmark_metrics"]
        gt = bm["accuracy_vs_ground_truth"]
        print(
            f"[synthetic-large] Wrote {res['out_dir']}\n"
            f"  Frames: {bm['frames_total']} ({bm['swaths']} swaths) | Raw detections: {bm['raw_detections_streamed']}\n"
            f"  Cataloged panels: {gt['inventory_panels']} / {gt['truth_panels']} truth (recall {gt['recall_pct']}%)\n"
            f"  WGS84 accuracy: mean {gt['pos_error_mean_cm']} cm, p95 {gt['pos_error_p95_cm']} cm, max {gt['pos_error_max_cm']} cm\n"
            f"  Module B latency: mean {bm['frame_ms_mean']} ms/frame, p95 {bm['frame_ms_p95']} ms ({bm['sustained_fps']} FPS) | Peak heap: {bm['python_heap_peak_mb']} MB"
        )
        return 0

    if args.cmd == "public-web":
        res = run_public_web_benchmark(
            max_frames=args.max_frames,
            download_only=args.download_only,
            skip_download=args.skip_download,
            conf=args.conf,
            condition_conf=args.condition_conf,
            profile_name=args.profile,
        )
        if args.download_only:
            dl = res["download"]
            print(
                f"[public-web --download-only] {dl['total_images']} public images ready in {res['out_dir']}/raw_images "
                f"(newly downloaded: {dl['downloaded_now']}, sources: {dl['sources']})"
            )
            if dl.get("errors"):
                print("  Notes:", "; ".join(dl["errors"][:4]))
        else:
            bm = res["benchmark_metrics"]
            sm = res["summary"]
            print(
                f"[public-web] Wrote {res['out_dir']}\n"
                f"  Unique public web photos: {bm['unique_downloaded_images']} (sources: {bm['sources']})\n"
                f"  YOLO26n frames processed: {bm['frames_processed_yolo26n']} on {bm['device']} "
                f"(mean {bm['yolo26n_ms_mean']} ms/img, raw detections: {bm['raw_detections_yolo26n']})\n"
                f"  Module B georeferenced features: {sm['geojson_features']} | GeoJSON problems: {len(sm['geojson_problems'])}"
            )
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
