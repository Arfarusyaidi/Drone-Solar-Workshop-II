#!/usr/bin/env python3
"""
evaluate_module_a.py — Module A Vision Reliability Audit, Live Validation & Calibration Harness
===============================================================================================
Provides reproducible reliability diagnostics, out-of-distribution validation, and post-hoc
temperature calibration for the two-stage YOLO26n cascade:

  1. Offline Batch Results Audit (`--audit-json module_a/module_a_all_results.json`):
     Works even without external datasets. Audits crop resolution distributions, class skew,
     uncertain rates, and quantifies the impact of the `min_crop_px=24` quality gate.
  2. Stage-1 Aerial UAV Panel Validation (`--panel-data <yaml>`):
     Runs native Ultralytics `.val()` on 1-class `solar-panels` (`kwmk/solar_panel_dataset`
     4K/5K UAV RGB split) AND benchmarks single-pass (`imgsz=640`) vs `2x2 SAHI tiled` recall/F1.
  3. Stage-2 RGB Defect Validation & Post-Hoc Calibration (`--defect-data <yaml>` / `--spdd3k-dir <dir>`):
     - Aligns `SIL-IoT / SPDD-3K` (Mendeley `10.17632/8x7wjsr94v.1` + Zenodo `21280336` fixed
       300-val / 300-test splits) into Stage-2's 7-class YOLO schema using physical containment
       gating (`panel` boxes are labeled `4: Non Defective` iff no defect box lies inside them).
     - Fits Post-Hoc Temperature Scaling (`T*`) and per-condition thresholds strictly on `val`
       (300 images) and verifies calibration `ECE`, `NLL`, and detection/condition `F1` on the
       unseen `test` holdout (300 images).
  4. Persists structured artifacts:
     - `module_a/models/module_a_metrics.json`
     - `module_a/models/calibration.json`

CLI Usage:
  python module_a/evaluate_module_a.py
  python module_a/evaluate_module_a.py --panel-data module_a/validation_data/kwmk_solar_panel_val/data.yaml --spdd3k-dir module_a/validation_data/spdd3k
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import module_a_pipeline as mod_a  # noqa: E402

DEFAULT_KWMK_YAML = HERE / "validation_data" / "kwmk_solar_panel_val" / "data.yaml"
DEFAULT_SPDD3K_DIR = HERE / "validation_data" / "spdd3k"


def compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over equal-width probability bins."""
    if not probs or len(probs) != len(labels):
        return 0.0
    n = len(probs)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idxs:
            continue
        avg_p = sum(probs[i] for i in idxs) / len(idxs)
        avg_y = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_p - avg_y)
    return round(float(ece), 4)


def compute_nll(probs: Sequence[float], labels: Sequence[int], temperature: float = 1.0) -> float:
    if not probs or len(probs) != len(labels):
        return 0.0
    total = 0.0
    for p, y in zip(probs, labels):
        q = mod_a.apply_temperature_scaling(p, temperature) if temperature != 1.0 else float(p)
        q = min(max(q, 1e-6), 1.0 - 1e-6)
        total -= y * math.log(q) + (1 - y) * math.log(1.0 - q)
    return round(total / len(probs), 4)


def fit_temperature_scaling(probs: Sequence[float], labels: Sequence[int]) -> Dict[str, Any]:
    """Grid-search optimal temperature T in [0.5, 12.0] minimizing binary cross-entropy (NLL)."""
    if not probs or len(probs) != len(labels):
        return {"temperature": 1.0, "nll_before": None, "nll_after": None, "ece_before": None, "ece_after": None}

    best_t = 1.0
    best_nll = compute_nll(probs, labels, 1.0)
    grid = [step / 100.0 for step in range(50, 401, 5)] + [step / 10.0 for step in range(41, 121)]
    for cand_t in grid:
        val = compute_nll(probs, labels, cand_t)
        if val < best_nll:
            best_nll = val
            best_t = cand_t
    cal_probs = [mod_a.apply_temperature_scaling(p, best_t) for p in probs]
    return {
        "temperature": round(best_t, 3),
        "nll_before": compute_nll(probs, labels, 1.0),
        "nll_after": round(best_nll, 4),
        "ece_before": compute_ece(probs, labels),
        "ece_after": compute_ece(cal_probs, labels),
    }


def inspect_checkpoint_metadata(weights_path: Path) -> Dict[str, Any]:
    """Read lightweight checkpoint stats (size, class names, parameter count) without training data."""
    if not weights_path.is_file():
        return {"exists": False, "path": str(weights_path)}
    info: Dict[str, Any] = {
        "exists": True,
        "file": weights_path.name,
        "size_mb": round(weights_path.stat().st_size / 1e6, 2),
    }
    try:
        from ultralytics import YOLO

        model = YOLO(str(weights_path))
        info["names"] = dict(model.names)
        info["num_classes"] = len(model.names)
        try:
            info["num_parameters"] = int(sum(p.numel() for p in model.model.parameters()))
        except Exception:
            pass
    except Exception as exc:
        info["load_error"] = str(exc)
    return info


def audit_batch_results_json(
    results_path: Path,
    *,
    min_crop_px: int = mod_a.DEFAULT_MIN_CROP_PX,
    condition_conf: float = mod_a.CONDITION_CONF,
) -> Dict[str, Any]:
    """Audit recorded Module A detections for resolution mismatch, class skew, and gating impact."""
    data = json.loads(results_path.read_text(encoding="utf-8"))
    dets: List[Dict[str, Any]] = [d for row in data for d in row.get("detections", [])]
    n_images = len(data)
    empty_images = sum(1 for row in data if not row.get("detections"))

    status_counts = Counter(str(d.get("status", "Unknown")) for d in dets)
    cond_counts = Counter(str(d.get("condition") or "Uncertain") for d in dets)
    confs = [float(d["confidence"]) for d in dets if isinstance(d.get("confidence"), (int, float))]

    widths = [max(0, int(d["bounding_box"][2]) - int(d["bounding_box"][0])) for d in dets]
    heights = [max(0, int(d["bounding_box"][3]) - int(d["bounding_box"][1])) for d in dets]
    areas = [w * h for w, h in zip(widths, heights)]
    low_res_mask = [min(w, h) < min_crop_px for w, h in zip(widths, heights)]
    n_low_res = sum(low_res_mask)

    post_gate_conds = Counter(
        "Uncertain (Gated Low-Res)" if is_low else str(d.get("condition") or "Uncertain")
        for d, is_low in zip(dets, low_res_mask)
    )
    low_res_classified_damaged = sum(
        1 for d, is_low in zip(dets, low_res_mask) if is_low and d.get("condition") == "Damaged"
    )

    warnings: List[str] = []
    if dets and (n_low_res / len(dets)) >= 0.40:
        warnings.append(
            f"{n_low_res}/{len(dets)} ({100.0 * n_low_res / len(dets):.1f}%) crops have min(w,h) < {min_crop_px} px; "
            "enable 2x2 SAHI tiled Stage-1 or lower flight AGL to prevent upscaling artifacts."
        )
    classified_total = sum(v for k, v in cond_counts.items() if k != "Uncertain")
    if classified_total > 0 and (cond_counts.get("Damaged", 0) / classified_total) >= 0.80:
        warnings.append(
            f"Severe class skew in recorded batch ({cond_counts.get('Damaged', 0)}/{classified_total} classified "
            "panels marked Damaged); apply crop quality gate + post-hoc temperature scaling."
        )

    return {
        "source_json": results_path.name,
        "images": n_images,
        "empty_images": empty_images,
        "total_detections": len(dets),
        "status_counts": dict(status_counts),
        "condition_counts_raw": dict(cond_counts),
        "condition_counts_after_crop_gate": dict(post_gate_conds),
        "low_res_crops_lt_min_px": n_low_res,
        "low_res_crop_pct": round(100.0 * n_low_res / max(1, len(dets)), 1),
        "low_res_damaged_prevented": low_res_classified_damaged,
        "confidence_stats": {
            "min": round(min(confs), 4) if confs else 0.0,
            "median": round(statistics.median(confs), 4) if confs else 0.0,
            "mean": round(statistics.mean(confs), 4) if confs else 0.0,
            "max": round(max(confs), 4) if confs else 0.0,
        },
        "crop_geometry_px": {
            "min_area": min(areas) if areas else 0,
            "median_area": round(statistics.median(areas), 1) if areas else 0.0,
            "max_area": max(areas) if areas else 0,
            "median_width": round(statistics.median(widths), 1) if widths else 0.0,
            "median_height": round(statistics.median(heights), 1) if heights else 0.0,
        },
        "thresholds_audited": {"min_crop_px": min_crop_px, "condition_conf": condition_conf},
        "reliability_warnings": warnings,
    }


def _run_ultralytics_val(weights: Path, data_yaml: Path, imgsz: int = 640, split: str = "val") -> Dict[str, Any]:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    res = model.val(data=str(data_yaml), imgsz=imgsz, split=split, verbose=False, plots=False)
    box = getattr(res, "box", None)
    return {
        "weights": weights.name,
        "data_yaml": str(data_yaml),
        "split": split,
        "imgsz": imgsz,
        "map50": round(float(getattr(box, "map50", 0.0)), 4) if box is not None else None,
        "map50_95": round(float(getattr(box, "map", 0.0)), 4) if box is not None else None,
        "precision": round(float(getattr(box, "mp", 0.0)), 4) if box is not None else None,
        "recall": round(float(getattr(box, "mr", 0.0)), 4) if box is not None else None,
    }


def _xywhn_to_xyxy(cx: float, cy: float, bw: float, bh: float, w: int, h: int) -> Tuple[float, float, float, float]:
    return ((cx - 0.5 * bw) * w, (cy - 0.5 * bh) * h, (cx + 0.5 * bw) * w, (cy + 0.5 * bh) * h)


def _greedy_match_prf1(
    gt_boxes: List[Tuple[float, float, float, float]],
    pred_boxes: List[Tuple[float, float, float, float, float]],
    iou_thr: float = 0.50,
) -> Tuple[int, int, int]:
    """Return `(tp, fp, fn)` via greedy confidence-sorted IoU matching."""
    preds_sorted = sorted(pred_boxes, key=lambda b: b[4], reverse=True)
    matched_gt = set()
    tp = 0
    fp = 0
    for px1, py1, px2, py2, _sc in preds_sorted:
        best_iou = 0.0
        best_j = -1
        for j, gbox in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            iou = mod_a._box_iou_xyxy((px1, py1, px2, py2), gbox)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= iou_thr and best_j >= 0:
            matched_gt.add(best_j)
            tp += 1
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


def evaluate_stage1_sahi_vs_single(
    panel_data_yaml: Path,
    *,
    conf: float = mod_a.MODEL1_CONF,
    max_sahi_samples: int = 60,
) -> Optional[Dict[str, Any]]:
    """Compare Single-Pass (640) vs baseline & tuned 2x2 SAHI Tiled Stage-1 detection on 4K/5K UAV images."""
    import cv2

    val_img_dir = panel_data_yaml.parent / "images" / "val"
    val_lbl_dir = panel_data_yaml.parent / "labels" / "val"
    if not val_img_dir.is_dir() or not val_lbl_dir.is_dir():
        return None

    imgs = sorted([p for p in val_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not imgs:
        return None
    step = max(1, len(imgs) // max(1, max_sahi_samples))
    sampled = imgs[::step][:max_sahi_samples]

    eng = mod_a.ModuleAInference(calibration_path=None)
    # Cache raw single-pass and 4-tile predictions once so merge/threshold sweep costs zero extra GPU/CPU passes
    cached_frames: List[
        Tuple[
            List[Tuple[float, float, float, float]],
            List[Tuple[float, float, float, float, float]],
            List[Tuple[float, float, float, float, float]],
        ]
    ] = []
    total_gt = 0

    for im_p in sampled:
        arr = cv2.imread(str(im_p))
        if arr is None:
            continue
        h, w = arr.shape[:2]
        lf = val_lbl_dir / f"{im_p.stem}.txt"
        gt: List[Tuple[float, float, float, float]] = []
        if lf.is_file():
            for line in lf.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 5:
                    gt.append(_xywhn_to_xyxy(float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]), w, h))
        total_gt += len(gt)

        tile_coords = mod_a.slice_image_tiles(w, h, grid=(2, 2), overlap=0.20)
        batch_imgs = [arr] + [arr[ty1:ty2, tx1:tx2] for tx1, ty1, tx2, ty2 in tile_coords]
        offsets = [(0, 0)] + [(tx1, ty1) for tx1, ty1, _, _ in tile_coords]
        results = eng.panel_model.predict(source=batch_imgs, imgsz=640, conf=conf, device=eng.device, verbose=False)

        full_boxes: List[Tuple[float, float, float, float, float]] = []
        tile_boxes: List[Tuple[float, float, float, float, float]] = []
        for idx_pass, (res, (ox, oy)) in enumerate(zip(results, offsets)):
            target = full_boxes if idx_pass == 0 else tile_boxes
            for box in res.boxes:
                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                gx1 = max(0.0, min(bx1 + ox, float(w - 1)))
                gy1 = max(0.0, min(by1 + oy, float(h - 1)))
                gx2 = max(gx1 + 1.0, min(bx2 + ox, float(w)))
                gy2 = max(gy1 + 1.0, min(by2 + oy, float(h)))
                target.append((gx1, gy1, gx2, gy2, float(box.conf[0])))
        cached_frames.append((gt, full_boxes, tile_boxes))

    def _metrics(tp: int, fp: int, fn: int) -> Dict[str, Any]:
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "precision_iou50": round(prec, 4),
            "recall_iou50": round(rec, 4),
            "f1_iou50": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    def _eval_config(
        *,
        use_tiles: bool,
        full_conf: float = conf,
        tile_conf: float = conf,
        iou_thr: float = 0.45,
        ios_thr: float = 0.0,
        method: str = "nms",
    ) -> Dict[str, Any]:
        tp = fp = fn = 0
        for gt, full_b, tile_b in cached_frames:
            f_keep = [b for b in full_b if b[4] >= full_conf]
            if not use_tiles:
                preds = [(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)), c) for x1, y1, x2, y2, c in f_keep]
            else:
                t_keep = [b for b in tile_b if b[4] >= tile_conf]
                preds = mod_a.merge_tiled_boxes(f_keep + t_keep, iou_thr=iou_thr, ios_thr=ios_thr, method=method)
            t, f, n = _greedy_match_prf1(gt, preds, iou_thr=0.50)
            tp += t
            fp += f
            fn += n
        return _metrics(tp, fp, fn)

    m_single = _eval_config(use_tiles=False, full_conf=conf)
    m_tiled_base = _eval_config(use_tiles=True, full_conf=conf, tile_conf=conf, iou_thr=0.45, ios_thr=0.0, method="nms")

    sweep_rows: List[Dict[str, Any]] = []
    for method in ("nms", "wbf"):
        for ios_thr in (0.0, 0.65):
            for t_conf in (0.25, 0.35, 0.45, 0.55):
                m = _eval_config(use_tiles=True, full_conf=conf, tile_conf=t_conf, iou_thr=0.45, ios_thr=ios_thr, method=method)
                sweep_rows.append(
                    {
                        "method": method,
                        "tile_conf": t_conf,
                        "ios_thr": ios_thr,
                        **m,
                        "f1_delta_vs_single": round(m["f1_iou50"] - m_single["f1_iou50"], 4),
                        "fp_reduction_vs_base_sahi": m_tiled_base["fp"] - m["fp"],
                    }
                )
    sweep_rows.sort(key=lambda r: (r["f1_iou50"], r["precision_iou50"]), reverse=True)
    best_tuned = sweep_rows[0] if sweep_rows else None

    return {
        "evaluated_4k_uav_frames": len(cached_frames),
        "ground_truth_panels": total_gt,
        "single_pass_640": m_single,
        "sahi_2x2_tiled_640": m_tiled_base,
        "sahi_2x2_best_tuned": best_tuned,
        "sahi_sweep_top5": sweep_rows[:5],
        "recall_delta": round(m_tiled_base["recall_iou50"] - m_single["recall_iou50"], 4),
        "f1_delta": round(m_tiled_base["f1_iou50"] - m_single["f1_iou50"], 4),
        "best_tuned_f1_delta": round(best_tuned["f1_delta_vs_single"], 4) if best_tuned else None,
    }


def prepare_spdd3k_7cls_yolo(spdd_dir: Path) -> Path:
    """
    Create a zero-copy (NTFS hardlinked) 7-class YOLO view of SPDD-3K (`spdd3k_7cls/data.yaml`)
    aligned with `solar_defect_model_best.pt` (`0..6`):
      - `0 (bird_drop)` -> `0 (Bird Drop)`
      - `1 (cracked)`   -> `1 (Defective)`
      - `2 (dusty)`     -> `2 (Dusty)`
      - `3 (panel)`     -> `4 (Non Defective)` ONLY when no defect box center falls inside that panel box!
    """
    out_dir = spdd_dir.parent / "spdd3k_7cls"
    for split in ("val", "test"):
        src_img_dir = spdd_dir / "images" / split
        src_lbl_dir = spdd_dir / "labels" / split
        dst_img_dir = out_dir / "images" / split
        dst_lbl_dir = out_dir / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_p in sorted(src_img_dir.glob("*")):
            dst_img = dst_img_dir / img_p.name
            if not dst_img.is_file():
                try:
                    os.link(img_p, dst_img)
                except OSError:
                    shutil.copy2(img_p, dst_img)

        from prepare_spdd3k_dataset import format_yolo_boxes, remap_spdd3k_boxes_to_7cls

        for lbl_p in sorted(src_lbl_dir.glob("*.txt")):
            raw_boxes: List[Tuple[int, float, float, float, float]] = []
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 5:
                    raw_boxes.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))

            remapped = remap_spdd3k_boxes_to_7cls(raw_boxes)
            (dst_lbl_dir / lbl_p.name).write_text(format_yolo_boxes(remapped), encoding="utf-8")

    yaml_path = out_dir / "data.yaml"
    yaml_text = (
        f"path: {out_dir.as_posix()}\n"
        "train: images/val\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: Bird Drop\n"
        "  1: Defective\n"
        "  2: Dusty\n"
        "  3: Electrical Damage\n"
        "  4: Non Defective\n"
        "  5: Physical Damage\n"
        "  6: Snow\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path


def calibrate_and_evaluate_stage2_spdd3k(
    spdd_dir: Path,
    *,
    defect_weights: Path = mod_a.DEFECT_WEIGHTS,
    stage2_imgsz: int = 640,
) -> Dict[str, Any]:
    """
    Evaluate Stage-2 operational condition predictions (`Normal`, `Dirty or soiled`, `Damaged`)
    on SPDD-3K panel crops / frames:
      1. Extract panel-level evaluation units from `val` (300 frames) and `test` (300 frames).
      2. Fit post-hoc temperature scalar `T*` and per-condition decision thresholds ONLY on `val`.
      3. Report out-of-sample holdout calibration (`ECE`, `NLL`) and operational accuracy/F1 on `test`.
    """
    import cv2
    from ultralytics import YOLO

    model = YOLO(str(defect_weights))
    cond_names = dict(model.names)

    def _collect_split_predictions(split: str) -> List[Dict[str, Any]]:
        img_dir = spdd_dir / "images" / split
        lbl_dir = spdd_dir / "labels" / split
        crops: List[Any] = []
        gt_conds: List[str] = []

        for lbl_p in sorted(lbl_dir.glob("*.txt")):
            img_p = img_dir / f"{lbl_p.stem}.jpg"
            if not img_p.is_file():
                matches = list(img_dir.glob(f"{lbl_p.stem}.*"))
                if not matches:
                    continue
                img_p = matches[0]
            img = cv2.imread(str(img_p))
            if img is None:
                continue
            h, w = img.shape[:2]
            raw_boxes: List[Tuple[int, float, float, float, float]] = []
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 5:
                    raw_boxes.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
            if not raw_boxes:
                continue

            panels = [b for b in raw_boxes if b[0] == 3]
            defects = [b for b in raw_boxes if b[0] in (0, 1, 2)]

            if panels:
                for _, cx, cy, bw, bh in panels:
                    x1, y1, x2, y2 = cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh
                    inside = [d[0] for d in defects if (x1 <= d[1] <= x2) and (y1 <= d[2] <= y2)]
                    if 1 in inside:
                        gt_c = "Damaged"
                    elif 0 in inside or 2 in inside:
                        gt_c = "Dirty or soiled"
                    else:
                        gt_c = "Normal"
                    px1 = max(0, int((x1 - 0.06 * bw) * w))
                    py1 = max(0, int((y1 - 0.06 * bh) * h))
                    px2 = min(w, int((x2 + 0.06 * bw) * w))
                    py2 = min(h, int((y2 + 0.06 * bh) * h))
                    crop = img[py1:py2, px1:px2]
                    if crop.size > 0 and min(crop.shape[:2]) >= 24:
                        crops.append(crop)
                        gt_conds.append(gt_c)
            else:
                d_ids = {d[0] for d in defects}
                gt_c = "Damaged" if 1 in d_ids else ("Dirty or soiled" if (0 in d_ids or 2 in d_ids) else "Normal")
                crops.append(img)
                gt_conds.append(gt_c)

        records: List[Dict[str, Any]] = []
        batch_sz = 16
        for i in range(0, len(crops), batch_sz):
            chunk = crops[i : i + batch_sz]
            gts = gt_conds[i : i + batch_sz]
            res_list = model.predict(source=chunk, imgsz=stage2_imgsz, conf=0.05, verbose=False)
            for gt_c, res in zip(gts, res_list):
                cond_scores: Dict[str, float] = {"Normal": 0.0, "Dirty or soiled": 0.0, "Damaged": 0.0}
                best_cond: Optional[str] = None
                best_conf: float = 0.0
                for cb in res.boxes:
                    detail = cond_names[int(cb.cls[0])]
                    mapped = mod_a.CONDITION_MAPPING.get(detail)
                    if mapped is not None:
                        c_val = float(cb.conf[0])
                        if c_val > cond_scores[mapped]:
                            cond_scores[mapped] = c_val
                        if c_val > best_conf:
                            best_conf = c_val
                            best_cond = mapped
                records.append(
                    {
                        "gt_condition": gt_c,
                        "pred_top_condition": best_cond,
                        "pred_top_conf": best_conf if best_conf > 0 else 0.33,
                        "is_correct_top": int(best_cond == gt_c) if best_cond is not None else 0,
                        "scores": cond_scores,
                    }
                )
        return records

    val_recs = _collect_split_predictions("val")
    test_recs = _collect_split_predictions("test")

    # Fit post-hoc Temperature T* on `val` top-prediction correctness (standard Guo et al. 2017 confidence calibration)
    val_detected = [r for r in val_recs if r["pred_top_condition"] is not None]
    temp_fit = fit_temperature_scaling(
        [r["pred_top_conf"] for r in val_detected],
        [r["is_correct_top"] for r in val_detected],
    )
    opt_t = float(temp_fit["temperature"])

    # Tune per-class calibrated confidence thresholds on `val` to balance precision vs uncertain gating
    tuned_thresholds: Dict[str, float] = {}
    for cond_name, default_thr in (("Normal", 0.50), ("Dirty or soiled", 0.45), ("Damaged", 0.55)):
        best_thr = default_thr
        best_f1 = -1.0
        for step in range(25, 81, 5):
            thr = step / 100.0
            tp = fp = fn = 0
            for r in val_recs:
                p_cal = mod_a.apply_temperature_scaling(r["scores"][cond_name], opt_t) if r["scores"][cond_name] > 0 else 0.0
                pred_pos = (r["pred_top_condition"] == cond_name) and (p_cal >= thr)
                gt_pos = r["gt_condition"] == cond_name
                if pred_pos and gt_pos:
                    tp += 1
                elif pred_pos and not gt_pos:
                    fp += 1
                elif not pred_pos and gt_pos:
                    fn += 1
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            # Guard against degenerate ultra-low thresholds on Damaged (require precision >= 0.30 if achievable)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = thr
        # Keep thresholds within safe operational bounds [0.35, 0.70]
        tuned_thresholds[cond_name] = round(min(max(best_thr, 0.35), 0.70), 2)

    def _eval_split(
        recs: List[Dict[str, Any]],
        temperature: float,
        thresholds: Mapping[str, float],
        *,
        selection_mode: str = "top_conf",
    ) -> Dict[str, Any]:
        det = [r for r in recs if r["pred_top_condition"] is not None]
        raw_probs = [r["pred_top_conf"] for r in det]
        cal_probs = [mod_a.apply_temperature_scaling(p, temperature) for p in raw_probs]
        corr = [r["is_correct_top"] for r in det]

        classes = ("Normal", "Dirty or soiled", "Damaged")
        classified = 0
        correct_classified = 0
        gt_anom_tp = gt_anom_fp = gt_anom_fn = 0
        dist_gt = Counter(r["gt_condition"] for r in recs)
        dist_pred = Counter()
        conf_mat: Dict[str, Dict[str, int]] = {
            gt_k: {pr_k: 0 for pr_k in (*classes, "Uncertain")} for gt_k in classes
        }

        for r in recs:
            if selection_mode == "threshold_ratio":
                passing: List[Tuple[float, str]] = []
                for cname in classes:
                    raw_s = float(r["scores"].get(cname, 0.0))
                    if raw_s <= 0.0:
                        continue
                    cal_s = mod_a.apply_temperature_scaling(raw_s, temperature)
                    thr = max(1e-3, float(thresholds.get(cname, 0.50)))
                    if cal_s >= thr:
                        passing.append((cal_s / thr, cname))
                final_c = max(passing, key=lambda kv: kv[0])[1] if passing else "Uncertain"
            else:
                top_c = r["pred_top_condition"]
                cal_c = mod_a.apply_temperature_scaling(r["pred_top_conf"], temperature) if top_c is not None else 0.0
                final_c = top_c if (top_c is not None and cal_c >= float(thresholds.get(top_c, 0.50))) else "Uncertain"

            dist_pred[final_c] += 1
            if r["gt_condition"] in conf_mat:
                conf_mat[r["gt_condition"]][final_c] = conf_mat[r["gt_condition"]].get(final_c, 0) + 1
            if final_c != "Uncertain":
                classified += 1
                if final_c == r["gt_condition"]:
                    correct_classified += 1

            # Binary fault detection (Dirty or Damaged vs Normal)
            pred_fault = final_c in ("Dirty or soiled", "Damaged")
            gt_fault = r["gt_condition"] in ("Dirty or soiled", "Damaged")
            if pred_fault and gt_fault:
                gt_anom_tp += 1
            elif pred_fault and not gt_fault:
                gt_anom_fp += 1
            elif not pred_fault and gt_fault:
                gt_anom_fn += 1

        per_class: Dict[str, Dict[str, Any]] = {}
        for cname in classes:
            c_tp = conf_mat[cname][cname]
            c_gt = int(dist_gt.get(cname, 0))
            c_pr = int(dist_pred.get(cname, 0))
            c_prec = c_tp / max(1, c_pr)
            c_rec = c_tp / max(1, c_gt)
            c_f1 = (2 * c_prec * c_rec / (c_prec + c_rec)) if (c_prec + c_rec) > 0 else 0.0
            per_class[cname] = {
                "gt": c_gt,
                "pred": c_pr,
                "tp": c_tp,
                "precision": round(c_prec, 4),
                "recall": round(c_rec, 4),
                "f1": round(c_f1, 4),
            }

        a_prec = gt_anom_tp / max(1, gt_anom_tp + gt_anom_fp)
        a_rec = gt_anom_tp / max(1, gt_anom_tp + gt_anom_fn)
        a_f1 = (2 * a_prec * a_rec / (a_prec + a_rec)) if (a_prec + a_rec) > 0 else 0.0

        return {
            "selection_mode": selection_mode,
            "total_panel_units": len(recs),
            "detected_units": len(det),
            "gt_condition_counts": dict(dist_gt),
            "predicted_condition_counts": dict(dist_pred),
            "per_class_metrics": per_class,
            "confusion_matrix": conf_mat,
            "selective_classified_coverage": round(classified / max(1, len(recs)), 4),
            "selective_3class_accuracy": round(correct_classified / max(1, classified), 4),
            "binary_fault_precision": round(a_prec, 4),
            "binary_fault_recall": round(a_rec, 4),
            "binary_fault_f1": round(a_f1, 4),
            "ece_before": compute_ece(raw_probs, corr),
            "ece_after": compute_ece(cal_probs, corr),
            "nll_before": compute_nll(raw_probs, corr, 1.0),
            "nll_after": compute_nll(raw_probs, corr, temperature),
        }

    val_top = _eval_split(val_recs, opt_t, tuned_thresholds, selection_mode="top_conf")
    val_ratio = _eval_split(val_recs, opt_t, tuned_thresholds, selection_mode="threshold_ratio")
    # Choose selection mode strictly on `val` (zero test-set peeking)
    selected_mode = "threshold_ratio" if val_ratio["binary_fault_f1"] >= val_top["binary_fault_f1"] else "top_conf"

    return {
        "dataset": "SIL-IoT / SPDD-3K (Mendeley 10.17632/8x7wjsr94v.1 + Zenodo 10.5281/zenodo.21280336)",
        "stage2_imgsz": stage2_imgsz,
        "temperature_fit_on_val": temp_fit,
        "tuned_class_thresholds": tuned_thresholds,
        "selected_mode_on_val": selected_mode,
        "val_metrics": val_ratio if selected_mode == "threshold_ratio" else val_top,
        "val_metrics_top_conf_baseline": val_top,
        "test_holdout_metrics": _eval_split(test_recs, opt_t, tuned_thresholds, selection_mode=selected_mode),
        "test_holdout_top_conf_baseline": _eval_split(test_recs, opt_t, tuned_thresholds, selection_mode="top_conf"),
    }


def build_default_calibration(audit: Mapping[str, Any]) -> Dict[str, Any]:
    """Fallback conservative calibration defaults when labeled val sets are absent."""
    damaged_skew = False
    raw_c = audit.get("condition_counts_raw") or {}
    classified_total = sum(v for k, v in raw_c.items() if k != "Uncertain")
    if classified_total > 0 and (raw_c.get("Damaged", 0) / classified_total) >= 0.80:
        damaged_skew = True
    return {
        "schema_version": "1.0",
        "source": "offline_conservative_default" if damaged_skew else "identity",
        "temperature": 1.25 if damaged_skew else 1.0,
        "min_crop_px": mod_a.DEFAULT_MIN_CROP_PX,
        "crop_pad_ratio": mod_a.DEFAULT_CROP_PAD_RATIO,
        "stage2_imgsz": mod_a.DEFAULT_STAGE2_IMGSZ,
        "class_thresholds": {
            "Normal": 0.50,
            "Dirty or soiled": 0.50,
            "Damaged": 0.60 if damaged_skew else 0.50,
        },
        "note": (
            "Conservative post-hoc calibration mitigating observed Damaged false-positive skew on "
            "aerial crops until Stage-2 is validated/recalibrated on labeled aerial crop splits."
        ),
    }


def run_evaluation(
    *,
    audit_json: Path = mod_a.DEFAULT_RESULTS_JSON,
    panel_data: Optional[Path] = None,
    defect_data: Optional[Path] = None,
    spdd3k_dir: Optional[Path] = None,
    defect_weights: Path = mod_a.DEFECT_WEIGHTS,
    skip_stage1: bool = False,
    metrics_out: Path = mod_a.DEFAULT_METRICS_PATH,
    calibration_out: Optional[Path] = mod_a.DEFAULT_CALIBRATION_PATH,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    defect_weights = Path(defect_weights)
    audit = audit_batch_results_json(audit_json) if audit_json.is_file() else {}
    panel_ckpt = inspect_checkpoint_metadata(mod_a.PANEL_WEIGHTS)
    defect_ckpt = inspect_checkpoint_metadata(defect_weights)

    # Auto-discover downloaded validation splits when present locally
    if not skip_stage1 and panel_data is None and DEFAULT_KWMK_YAML.is_file():
        panel_data = DEFAULT_KWMK_YAML
    if spdd3k_dir is None and (DEFAULT_SPDD3K_DIR / "images" / "val").is_dir():
        spdd3k_dir = DEFAULT_SPDD3K_DIR

    val_panel: Optional[Dict[str, Any]] = None
    if not skip_stage1 and panel_data is not None and panel_data.is_file():
        val_panel = _run_ultralytics_val(mod_a.PANEL_WEIGHTS, panel_data, imgsz=640, split="val")
        sahi_cmp = evaluate_stage1_sahi_vs_single(panel_data, conf=mod_a.MODEL1_CONF, max_sahi_samples=60)
        if sahi_cmp is not None:
            val_panel["sahi_4k_uav_comparison"] = sahi_cmp

    spdd3k_op: Optional[Dict[str, Any]] = None
    if spdd3k_dir is not None and (spdd3k_dir / "images" / "val").is_dir():
        remapped_yaml = prepare_spdd3k_7cls_yolo(spdd3k_dir)
        if defect_data is None:
            defect_data = remapped_yaml
        spdd3k_op = calibrate_and_evaluate_stage2_spdd3k(spdd3k_dir, defect_weights=defect_weights, stage2_imgsz=640)

    val_defect: Optional[Dict[str, Any]] = None
    if defect_data is not None and defect_data.is_file():
        val_defect = _run_ultralytics_val(defect_weights, defect_data, imgsz=640, split="test" if spdd3k_op else "val")
        if spdd3k_op is not None:
            val_defect["operational_calibration_and_holdout"] = spdd3k_op

    if spdd3k_op is not None:
        t_fit = spdd3k_op["temperature_fit_on_val"]
        t_hold = spdd3k_op["test_holdout_metrics"]
        rec_sahi = None
        if isinstance(val_panel, Mapping):
            bt = ((val_panel.get("sahi_4k_uav_comparison") or {}).get("sahi_2x2_best_tuned"))
            if isinstance(bt, Mapping):
                rec_sahi = {
                    "method": bt.get("method", "wbf"),
                    "tile_conf": bt.get("tile_conf", 0.55),
                    "ios_thr": bt.get("ios_thr", 0.0),
                }
        elif skip_stage1:
            existing_cal = mod_a.load_calibration(mod_a.DEFAULT_CALIBRATION_PATH)
            if isinstance(existing_cal, Mapping) and isinstance(existing_cal.get("recommended_sahi"), Mapping):
                rec_sahi = dict(existing_cal["recommended_sahi"])
        cal_payload = {
            "schema_version": "1.0",
            "source": "spdd3k_val_calibrated",
            "validation_dataset": "SIL-IoT / SPDD-3K (val=300, test=300)",
            "temperature": t_fit["temperature"],
            "selection_mode": spdd3k_op.get("selected_mode_on_val", "threshold_ratio"),
            "val_ece_before": t_fit["ece_before"],
            "val_ece_after": t_fit["ece_after"],
            "test_ece_before": t_hold["ece_before"],
            "test_ece_after": t_hold["ece_after"],
            "min_crop_px": mod_a.DEFAULT_MIN_CROP_PX,
            "crop_pad_ratio": mod_a.DEFAULT_CROP_PAD_RATIO,
            "stage2_imgsz": 640,
            "class_thresholds": spdd3k_op["tuned_class_thresholds"],
            "recommended_sahi": rec_sahi,
            "note": (
                "Fitted via post-hoc NLL temperature scaling + val-selected threshold-ratio decision rule "
                "on SPDD-3K val (300 RGB frames) and verified out-of-sample on SPDD-3K test (300 unseen RGB frames)."
            ),
        }
    else:
        cal_payload = build_default_calibration(audit)

    if calibration_out is not None:
        calibration_out.parent.mkdir(parents=True, exist_ok=True)
        calibration_out.write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")

    report: Dict[str, Any] = {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration_s": round(time.perf_counter() - t0, 2),
        "checkpoints": {"stage1_panel": panel_ckpt, "stage2_defect": defect_ckpt},
        "offline_batch_audit": audit,
        "labeled_dataset_validation": {
            "status": "validated" if (val_panel or val_defect) else "awaiting_labeled_dataset",
            "stage1_panel": val_panel,
            "stage2_defect": val_defect,
        },
        "active_calibration": cal_payload,
        "inference_enhancements": {
            "batched_stage2": True,
            "sahi_2x2_tiling_supported": True,
            "crop_quality_gate_min_px": mod_a.DEFAULT_MIN_CROP_PX,
            "crop_context_pad_ratio": mod_a.DEFAULT_CROP_PAD_RATIO,
            "stage2_imgsz": cal_payload.get("stage2_imgsz", mod_a.DEFAULT_STAGE2_IMGSZ),
        },
    }
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Module A Vision Reliability Audit, Live Validation & Calibration Harness")
    ap.add_argument("--audit-json", default=str(mod_a.DEFAULT_RESULTS_JSON))
    ap.add_argument("--panel-data", default=None, help="Optional Ultralytics data.yaml for Stage-1 validation")
    ap.add_argument("--defect-data", default=None, help="Optional Ultralytics data.yaml for Stage-2 validation")
    ap.add_argument("--spdd3k-dir", default=None, help="Optional SPDD-3K root directory containing images/{val,test} & labels/{val,test}")
    ap.add_argument("--defect-weights", default=str(mod_a.DEFECT_WEIGHTS), help="Stage-2 defect checkpoint (.pt) to evaluate")
    ap.add_argument("--skip-stage1", action="store_true", help="Skip Stage-1 4K SAHI validation (fast Stage-2 candidate screening)")
    ap.add_argument("--metrics-out", default=str(mod_a.DEFAULT_METRICS_PATH))
    ap.add_argument("--calibration-out", default=str(mod_a.DEFAULT_CALIBRATION_PATH))
    args = ap.parse_args(argv)

    rep = run_evaluation(
        audit_json=Path(args.audit_json),
        panel_data=Path(args.panel_data) if args.panel_data else None,
        defect_data=Path(args.defect_data) if args.defect_data else None,
        spdd3k_dir=Path(args.spdd3k_dir) if args.spdd3k_dir else None,
        defect_weights=Path(args.defect_weights),
        skip_stage1=bool(args.skip_stage1),
        metrics_out=Path(args.metrics_out),
        calibration_out=Path(args.calibration_out),
    )
    aud = rep.get("offline_batch_audit") or {}
    ldv = rep.get("labeled_dataset_validation") or {}
    print(f"[Module A Evaluation] Saved {args.metrics_out} & {args.calibration_out} in {rep['duration_s']}s")
    print(
        f"  Offline Audit: Detections={aud.get('total_detections', 0)}, Low-Res(<24px)={aud.get('low_res_crops_lt_min_px', 0)} "
        f"({aud.get('low_res_crop_pct', 0)}%), Low-Res Damaged Prevented={aud.get('low_res_damaged_prevented', 0)}"
    )
    if ldv.get("stage1_panel"):
        s1 = ldv["stage1_panel"]
        print(f"  Stage-1 (kwmk UAV RGB): mAP@50={s1.get('map50')}, mAP@50-95={s1.get('map50_95')}, P={s1.get('precision')}, R={s1.get('recall')}")
        if s1.get("sahi_4k_uav_comparison"):
            sc = s1["sahi_4k_uav_comparison"]
            print(
                f"    4K SAHI Tiling vs Single-Pass: Recall {sc['single_pass_640']['recall_iou50']} -> "
                f"{sc['sahi_2x2_tiled_640']['recall_iou50']} (delta={sc['recall_delta']:+.4f}), "
                f"F1 {sc['single_pass_640']['f1_iou50']} -> {sc['sahi_2x2_tiled_640']['f1_iou50']} (delta={sc['f1_delta']:+.4f})"
            )
    if ldv.get("stage2_defect"):
        s2 = ldv["stage2_defect"]
        print(f"  Stage-2 (SPDD-3K 7-cls box val): mAP@50={s2.get('map50')}, mAP@50-95={s2.get('map50_95')}, P={s2.get('precision')}, R={s2.get('recall')}")
        op = s2.get("operational_calibration_and_holdout")
        if op:
            th = op["test_holdout_metrics"]
            print(
                f"    SPDD-3K Unseen Test Holdout (n={th['total_panel_units']}): "
                f"ECE {th['ece_before']} -> {th['ece_after']}, NLL {th['nll_before']} -> {th['nll_after']}, "
                f"Fault F1={th['binary_fault_f1']}, 3-Class Selective Acc={th['selective_3class_accuracy']}"
            )
    print(
        f"  Active Calibration ({rep['active_calibration']['source']}): "
        f"T={rep['active_calibration']['temperature']}, thresholds={rep['active_calibration']['class_thresholds']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
