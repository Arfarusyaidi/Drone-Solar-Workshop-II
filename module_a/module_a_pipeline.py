#!/usr/bin/env python3
"""
MODULE A PIPELINE - two-stage YOLO26n cascade + direct module_b bridge
=======================================================================
Extracted from ``Solar_AI_Environment.ipynb`` (``inspect_solar_panels``) so that the notebook logic
runs from scripts, CLI pipelines, and the Mission Control dashboard, wired directly to ``module_b``.

    Model 1  solar_panel_model_best.pt   single class "solar-panels"  -> panel bounding boxes
    Model 2  solar_defect_model_best.pt  7 classes, run on every panel crop -> condition

Condition mapping (identical to the notebook; Snow is excluded)
    Non Defective                                   -> Normal
    Bird Drop, Dusty                                -> Dirty or soiled
    Defective, Electrical Damage, Physical Damage   -> Damaged
    Snow / best prediction below threshold / none   -> Uncertain (condition = None)

Real-data modes (no synthetic detections are ever created here)
    A. Direct image inference      ModuleAInference.infer(image, conf=..., condition_conf=...)
    B. Batch results adapter       results_json_to_packets(...)   -> Module B "1.0" packets
    C. Direct Module A -> B stream stream_to_module_b(...)        -> ModuleBEdge (module_b)

Honest limits
    * There is NO separate scene pre-classifier in this repository. The packet "classification" block is
      derived from Model 1 only: ``solar_grid`` if at least one panel was detected, else ``non_solar``.
      ``method`` and ``scene_confidence`` are left null so Module B does not gate on a number nobody measured.
    * ``module_a_all_results.json`` stores only the Model 2 confidence, not Model 1's. When a detection comes
      from that file, Model 1's confidence is unknown; it is known to be >= MODEL1_CONF (the threshold used
      when the file was produced). See ``detection_confidence`` for exactly what is sent to Module B.

Heavy libraries (torch, ultralytics, cv2, PIL) are imported lazily, so the packet adapter works without them.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MOD_B_DIR = ROOT / "module_b"
PANEL_WEIGHTS = HERE / "solar_panel_model_best.pt"
DEFECT_WEIGHTS = HERE / "solar_defect_model_best.pt"
DEFAULT_RESULTS_JSON = HERE / "module_a_all_results.json"
MODELS_DIR = HERE / "models"
DEFAULT_CALIBRATION_PATH = MODELS_DIR / "calibration.json"
DEFAULT_METRICS_PATH = MODELS_DIR / "module_a_metrics.json"

SCHEMA_VERSION = "1.0"
DEFAULT_EPOCH_S = 1_700_000_000.0     # recorded telemetry starts at t=0 s; Module B needs a positive timestamp

# default thresholds from the notebook's inspect_solar_panels()
MODEL1_CONF = 0.25
MODEL2_CONF = 0.10
CONDITION_CONF = 0.50
DEFAULT_MIN_CROP_PX = 24
DEFAULT_CROP_PAD_RATIO = 0.12
DEFAULT_STAGE2_IMGSZ = 320
DEFAULT_STAGE2_BATCH = 16

CONDITION_MAPPING: Dict[str, Optional[str]] = {
    "Non Defective": "Normal",
    "Bird Drop": "Dirty or soiled",
    "Dusty": "Dirty or soiled",
    "Defective": "Damaged",
    "Electrical Damage": "Damaged",
    "Physical Damage": "Damaged",
    "Snow": None,
}

# Module A condition -> (class_id, class_name) understood by module_b_edge.DEFAULT_SEVERITY / condition_of()
B_CLASS: Dict[Optional[str], Tuple[int, str]] = {
    "Normal": (0, "solar_panel"),
    "Dirty or soiled": (1, "dirty"),
    "Damaged": (2, "damaged"),
    None: (0, "solar_panel"),          # Uncertain: still a detected panel, condition kept in metadata
}

# Daylight-readable BGR colors for live vision HUD and bounding boxes
CONDITION_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Normal": (246, 130, 59),           # #3B82F6
    "Dirty or soiled": (11, 158, 245),  # #F59E0B
    "Damaged": (68, 68, 239),           # #EF4444
    "Uncertain": (247, 85, 168),        # #A855F7
}


def load_mod_b_module():
    """Import module_b/module_b_edge.py without modifying it."""
    if str(MOD_B_DIR) not in sys.path:
        sys.path.insert(0, str(MOD_B_DIR))
    import module_b_edge as mod_b
    return mod_b


def load_calibration(path: Optional[Union[str, Path]] = None) -> Optional[Dict[str, Any]]:
    """Load optional post-hoc calibration parameters (temperature scalar & per-class thresholds)."""
    cand = Path(path) if path is not None else DEFAULT_CALIBRATION_PATH
    if not cand.is_file():
        return None
    try:
        data = json.loads(cand.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def apply_temperature_scaling(prob: float, temperature: float = 1.0) -> float:
    """Calibrate a probability in (0, 1) using logit temperature scaling (T > 1 softens overconfidence)."""
    t = max(0.05, float(temperature))
    p = min(max(float(prob), 1e-6), 1.0 - 1e-6)
    if abs(t - 1.0) < 1e-6:
        return p
    logit = math.log(p / (1.0 - p))
    scaled = max(-30.0, min(30.0, logit / t))
    return 1.0 / (1.0 + math.exp(-scaled))


def _box_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def _box_ios_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over Smaller box (IoS): catches tile-border fragments nested inside larger detections."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = min(area_a, area_b)
    return inter / denom if denom > 0.0 else 0.0


def merge_tiled_boxes(
    boxes: Sequence[Tuple[float, float, float, float, float]],
    *,
    iou_thr: float = 0.45,
    ios_thr: float = 0.0,
    min_box_px: int = 0,
    method: str = "nms",
) -> List[Tuple[int, int, int, int, float]]:
    """Merge SAHI-style overlapping tile boxes using greedy NMS or Weighted Boxes Fusion (WBF),
    with optional IoS containment suppression and minimum box-size noise filtering.
    Input: (x1, y1, x2, y2, conf)."""
    filtered: List[Tuple[float, float, float, float, float]] = []
    for x1, y1, x2, y2, c in boxes:
        if min_box_px > 0 and min(x2 - x1, y2 - y1) < min_box_px:
            continue
        filtered.append((float(x1), float(y1), float(x2), float(y2), float(c)))
    ordered = sorted(filtered, key=lambda b: b[4], reverse=True)

    def _matches(a: Sequence[float], b: Sequence[float]) -> bool:
        if _box_iou_xyxy(a, b) >= iou_thr:
            return True
        if ios_thr > 0.0 and _box_ios_xyxy(a, b) >= ios_thr:
            return True
        return False

    if str(method).lower() == "wbf":
        clusters: List[List[Tuple[float, float, float, float, float]]] = []
        fused_boxes: List[Tuple[float, float, float, float, float]] = []
        for cand in ordered:
            best_idx = -1
            best_score = -1.0
            for idx, rep in enumerate(fused_boxes):
                iou = _box_iou_xyxy(cand, rep)
                ios = _box_ios_xyxy(cand, rep) if ios_thr > 0.0 else 0.0
                if iou >= iou_thr or (ios_thr > 0.0 and ios >= ios_thr):
                    sc = max(iou, ios)
                    if sc > best_score:
                        best_score = sc
                        best_idx = idx
            if best_idx < 0:
                clusters.append([cand])
                fused_boxes.append(cand)
            else:
                clusters[best_idx].append(cand)
                cl = clusters[best_idx]
                wsum = sum(max(1e-6, b[4]) for b in cl)
                fx1 = sum(b[0] * max(1e-6, b[4]) for b in cl) / wsum
                fy1 = sum(b[1] * max(1e-6, b[4]) for b in cl) / wsum
                fx2 = sum(b[2] * max(1e-6, b[4]) for b in cl) / wsum
                fy2 = sum(b[3] * max(1e-6, b[4]) for b in cl) / wsum
                fconf = max(b[4] for b in cl)
                fused_boxes[best_idx] = (fx1, fy1, fx2, fy2, fconf)
        fused_boxes.sort(key=lambda b: b[4], reverse=True)
        return [
            (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)), float(c))
            for x1, y1, x2, y2, c in fused_boxes
        ]

    kept: List[Tuple[float, float, float, float, float]] = []
    for cand in ordered:
        if not any(_matches(cand, prev) for prev in kept):
            kept.append(cand)
    return [(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)), float(c)) for x1, y1, x2, y2, c in kept]


def slice_image_tiles(
    width: int,
    height: int,
    *,
    grid: Tuple[int, int] = (2, 2),
    overlap: float = 0.20,
) -> List[Tuple[int, int, int, int]]:
    """Generate overlapping (x1, y1, x2, y2) SAHI-style tile windows covering an image."""
    cols, rows = max(1, int(grid[0])), max(1, int(grid[1]))
    ov = max(0.0, min(0.45, float(overlap)))
    tile_w = int(math.ceil(width / max(1.0, cols - ov * (cols - 1))))
    tile_h = int(math.ceil(height / max(1.0, rows - ov * (rows - 1))))
    step_x = max(1, int(round(tile_w * (1.0 - ov))))
    step_y = max(1, int(round(tile_h * (1.0 - ov))))
    tiles: List[Tuple[int, int, int, int]] = []
    for r in range(rows):
        y1 = min(r * step_y, max(0, height - tile_h))
        y2 = min(height, y1 + tile_h)
        for c in range(cols):
            x1 = min(c * step_x, max(0, width - tile_w))
            x2 = min(width, x1 + tile_w)
            tiles.append((int(x1), int(y1), int(x2), int(y2)))
    return tiles


# --------------------------------------------------------------------------- #
# Direct inference (Model 1 -> quality gate + padded crop -> batched Model 2)
# --------------------------------------------------------------------------- #
class ModuleAInference:
    """Loads both .pt/.engine weights once (CUDA if available, else CPU) and runs the cascade."""

    def __init__(
        self,
        panel_weights: Path = PANEL_WEIGHTS,
        defect_weights: Path = DEFECT_WEIGHTS,
        device: Optional[str] = None,
        calibration_path: Optional[Path] = DEFAULT_CALIBRATION_PATH,
    ) -> None:
        import torch
        from ultralytics import YOLO
        for w in (panel_weights, defect_weights):
            if not Path(w).is_file():
                raise FileNotFoundError(f"Module A weights not found: {w}")
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.panel_model = YOLO(str(panel_weights))
        self.condition_model = YOLO(str(defect_weights))
        self.panel_names = dict(self.panel_model.names)
        self.condition_names = dict(self.condition_model.names)
        self.calibration = load_calibration(calibration_path) if calibration_path is not None else None

    @staticmethod
    def _read(image: Any):
        import cv2
        if isinstance(image, (str, Path)):
            arr = cv2.imread(str(image))
            if arr is None:
                raise ValueError(f"Could not read image: {image}")
            return arr
        return image                      # assumed BGR ndarray

    def _predict_stage1_boxes(
        self,
        img: Any,
        *,
        conf: float,
        tiled: bool = False,
        tile_overlap: float = 0.20,
        tile_iou_thr: float = 0.45,
        tile_conf: Optional[float] = None,
        tile_ios_thr: float = 0.65,
        tile_min_box_px: int = 0,
        tile_merge_method: str = "nms",
    ) -> List[Tuple[int, int, int, int, float]]:
        height, width = img.shape[:2]
        if not tiled:
            panel_res = self.panel_model.predict(source=img, imgsz=640, conf=conf, device=self.device, verbose=False)
            out: List[Tuple[int, int, int, int, float]] = []
            for box in panel_res[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(x1 + 1, min(x2, width))
                y2 = max(y1 + 1, min(y2, height))
                out.append((x1, y1, x2, y2, float(box.conf[0])))
            return out

        # Batched 2x2 SAHI-style tiles + full-frame context pass
        eff_tile_conf = float(tile_conf) if tile_conf is not None else float(conf)
        min_pred_conf = min(float(conf), eff_tile_conf)
        tile_coords = slice_image_tiles(width, height, grid=(2, 2), overlap=tile_overlap)
        batch_imgs = [img] + [img[ty1:ty2, tx1:tx2] for tx1, ty1, tx2, ty2 in tile_coords]
        offsets = [(0, 0)] + [(tx1, ty1) for tx1, ty1, _, _ in tile_coords]
        results = self.panel_model.predict(source=batch_imgs, imgsz=640, conf=min_pred_conf, device=self.device, verbose=False)
        raw_boxes: List[Tuple[float, float, float, float, float]] = []
        for idx_pass, (res, (ox, oy)) in enumerate(zip(results, offsets)):
            pass_thr = float(conf) if idx_pass == 0 else eff_tile_conf
            for box in res.boxes:
                bconf = float(box.conf[0])
                if bconf < pass_thr:
                    continue
                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                gx1 = max(0.0, min(bx1 + ox, float(width - 1)))
                gy1 = max(0.0, min(by1 + oy, float(height - 1)))
                gx2 = max(gx1 + 1.0, min(bx2 + ox, float(width)))
                gy2 = max(gy1 + 1.0, min(by2 + oy, float(height)))
                raw_boxes.append((gx1, gy1, gx2, gy2, bconf))
        return merge_tiled_boxes(
            raw_boxes,
            iou_thr=tile_iou_thr,
            ios_thr=tile_ios_thr,
            min_box_px=tile_min_box_px,
            method=tile_merge_method,
        )

    def infer(
        self,
        image: Any,
        image_id: str = "image",
        conf: float = MODEL1_CONF,
        condition_conf: float = CONDITION_CONF,
        model2_conf: float = MODEL2_CONF,
        *,
        min_crop_px: int = DEFAULT_MIN_CROP_PX,
        crop_pad_ratio: float = DEFAULT_CROP_PAD_RATIO,
        tiled: bool = False,
        tile_overlap: float = 0.20,
        tile_conf: Optional[float] = None,
        tile_ios_thr: float = 0.65,
        tile_merge_method: str = "nms",
        stage2_imgsz: Optional[int] = None,
        stage2_batch_size: int = DEFAULT_STAGE2_BATCH,
        calibration: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run the upgraded cascade on one image (path or BGR array):
        - Optional 2x2 SAHI-style tiled Stage-1 pass for small aerial panels.
        - Crop quality gate (`min_crop_px`) + context padding (`crop_pad_ratio`) so sub-24px boxes
          are never upscaled into hallucinated defects.
        - Batched Stage-2 inference over all valid crops + optional temperature/class calibration."""
        conf = float(max(0.01, min(0.99, conf)))
        condition_conf = float(max(0.01, min(0.99, condition_conf)))
        model2_conf = float(max(0.01, min(condition_conf, model2_conf)))
        min_crop_px = max(0, int(min_crop_px))
        pad_ratio = max(0.0, min(0.5, float(crop_pad_ratio)))
        stage2_batch_size = max(1, int(stage2_batch_size))

        cal = calibration if calibration is not None else self.calibration
        eff_imgsz = stage2_imgsz if stage2_imgsz is not None else (cal.get("stage2_imgsz", DEFAULT_STAGE2_IMGSZ) if isinstance(cal, Mapping) else DEFAULT_STAGE2_IMGSZ)
        stage2_imgsz = max(64, int(eff_imgsz))
        temperature = float(cal.get("temperature", 1.0)) if isinstance(cal, Mapping) else 1.0
        class_thresholds = dict(cal.get("class_thresholds", {})) if isinstance(cal, Mapping) else {}
        selection_mode = str(cal.get("selection_mode", "top_conf")) if isinstance(cal, Mapping) else "top_conf"
        rec_sahi = cal.get("recommended_sahi") if isinstance(cal, Mapping) else None
        eff_tile_conf = tile_conf
        eff_tile_ios = tile_ios_thr
        eff_tile_method = tile_merge_method
        if tiled and isinstance(rec_sahi, Mapping):
            if eff_tile_conf is None and rec_sahi.get("tile_conf") is not None:
                eff_tile_conf = float(rec_sahi["tile_conf"])
            if tile_ios_thr == 0.65 and rec_sahi.get("ios_thr") is not None:
                eff_tile_ios = float(rec_sahi["ios_thr"])
            if tile_merge_method == "nms" and rec_sahi.get("method"):
                eff_tile_method = str(rec_sahi["method"])

        img = self._read(image)
        height, width = img.shape[:2]
        stage1_boxes = self._predict_stage1_boxes(
            img,
            conf=conf,
            tiled=tiled,
            tile_overlap=tile_overlap,
            tile_conf=eff_tile_conf,
            tile_ios_thr=eff_tile_ios,
            tile_merge_method=eff_tile_method,
        )

        # Prepare detection slots + collect crops that pass resolution gate for batched Stage-2 inference
        detections: List[Dict[str, Any]] = []
        valid_indices: List[int] = []
        valid_crops: List[Any] = []
        gated_low_res = 0

        for i, (x1, y1, x2, y2, m1_conf) in enumerate(stage1_boxes):
            bw, bh = x2 - x1, y2 - y1
            entry: Dict[str, Any] = {
                "panel_id": f"P{i + 1:03d}",
                "condition": None,
                "status": "Uncertain",
                "confidence": 0.0,
                "bounding_box": [x1, y1, x2, y2],
                "model1_confidence": round(float(m1_conf), 4),
                "condition_detail": None,
                "crop_size": [int(bw), int(bh)],
            }
            if bw <= 0 or bh <= 0:
                entry["skip_reason"] = "empty_crop"
                detections.append(entry)
                continue
            if min(bw, bh) < min_crop_px:
                entry["skip_reason"] = "crop_too_small"
                gated_low_res += 1
                detections.append(entry)
                continue

            pad_x = int(round(bw * pad_ratio))
            pad_y = int(round(bh * pad_ratio))
            px1 = max(0, x1 - pad_x)
            py1 = max(0, y1 - pad_y)
            px2 = min(width, x2 + pad_x)
            py2 = min(height, y2 + pad_y)
            crop = img[py1:py2, px1:px2]
            if crop.size == 0:
                entry["skip_reason"] = "empty_crop"
                detections.append(entry)
                continue

            valid_indices.append(len(detections))
            valid_crops.append(crop)
            detections.append(entry)

        # Batched Stage-2 condition inference across all quality-gated crops
        for start in range(0, len(valid_crops), stage2_batch_size):
            chunk_crops = valid_crops[start : start + stage2_batch_size]
            chunk_idxs = valid_indices[start : start + stage2_batch_size]
            cond_results = self.condition_model.predict(
                source=chunk_crops,
                imgsz=stage2_imgsz,
                conf=model2_conf,
                device=self.device,
                verbose=False,
            )
            for det_idx, cond_res in zip(chunk_idxs, cond_results):
                valid: List[Tuple[str, float, float, str]] = []
                for cb in cond_res.boxes:
                    detail = self.condition_names[int(cb.cls[0])]
                    mapped = CONDITION_MAPPING.get(detail)
                    if mapped is not None:                       # Snow (None) is ignored
                        raw_c = float(cb.conf[0])
                        cal_c = apply_temperature_scaling(raw_c, temperature)
                        valid.append((mapped, cal_c, raw_c, detail))
                if valid:
                    if selection_mode == "threshold_ratio":
                        passing = [
                            (cal_c / max(1e-3, float(class_thresholds.get(m, condition_conf))), m, cal_c, raw_c, det)
                            for m, cal_c, raw_c, det in valid
                            if cal_c >= float(class_thresholds.get(m, condition_conf))
                        ]
                        if passing:
                            _, best, cal_conf, raw_conf, detail_name = max(passing, key=lambda v: v[0])
                            detections[det_idx]["confidence"] = round(cal_conf, 4)
                            detections[det_idx]["raw_condition_confidence"] = round(raw_conf, 4)
                            detections[det_idx]["condition_detail"] = detail_name
                            detections[det_idx]["condition"] = best
                            detections[det_idx]["status"] = "Classified"
                        else:
                            best, cal_conf, raw_conf, detail_name = max(valid, key=lambda v: v[1])
                            detections[det_idx]["confidence"] = round(cal_conf, 4)
                            detections[det_idx]["raw_condition_confidence"] = round(raw_conf, 4)
                            detections[det_idx]["condition_detail"] = detail_name
                    else:
                        best, cal_conf, raw_conf, detail_name = max(valid, key=lambda v: v[1])
                        cls_thr = float(class_thresholds.get(best, condition_conf))
                        detections[det_idx]["confidence"] = round(cal_conf, 4)
                        detections[det_idx]["raw_condition_confidence"] = round(raw_conf, 4)
                        detections[det_idx]["condition_detail"] = detail_name
                        if cal_conf >= cls_thr:
                            detections[det_idx]["condition"] = best
                            detections[det_idx]["status"] = "Classified"

        return {
            "image_id": Path(str(image_id)).stem if isinstance(image, (str, Path)) else str(image_id),
            "image_size": [int(width), int(height)],
            "detections": detections,
            "quality_summary": {
                "total_panels": len(detections),
                "stage2_evaluated": len(valid_crops),
                "gated_low_res": gated_low_res,
                "tiled": bool(tiled),
                "temperature": round(temperature, 4),
            },
            "thresholds": {
                "model1_conf": conf,
                "model2_conf": model2_conf,
                "condition_conf": condition_conf,
                "min_crop_px": min_crop_px,
                "stage2_imgsz": stage2_imgsz,
            },
        }

    def infer_direct_stage2(
        self,
        image: Any,
        *,
        image_id: Optional[str] = None,
        model2_conf: float = MODEL2_CONF,
        condition_conf: float = CONDITION_CONF,
        calibration: Optional[Mapping[str, Any]] = None,
        stage2_imgsz: Optional[int] = None,
        emit_uncertain: bool = False,
    ) -> Dict[str, Any]:
        """Run Stage-2 defect/condition detector directly on a close-up frame (bypassing Stage-1).

        Applies post-hoc temperature scaling & per-class thresholds, excludes ``Snow`` per
        ``CONDITION_MAPPING``, suppresses ``Non Defective`` ("Normal") boxes whose bbox contains
        the center of any surviving defect box ("Dirty or soiled" or "Damaged"), and computes
        ``frame_condition`` using severity precedence: Damaged > Dirty or soiled > Normal > None.
        """
        condition_conf = float(max(0.01, min(0.99, condition_conf)))
        model2_conf = float(max(0.01, min(condition_conf, model2_conf)))

        cal = calibration if calibration is not None else self.calibration
        eff_imgsz = stage2_imgsz if stage2_imgsz is not None else (
            cal.get("stage2_imgsz", DEFAULT_STAGE2_IMGSZ) if isinstance(cal, Mapping) else DEFAULT_STAGE2_IMGSZ
        )
        stage2_imgsz = max(64, int(eff_imgsz))
        temperature = float(cal.get("temperature", 1.0)) if isinstance(cal, Mapping) else 1.0
        class_thresholds = dict(cal.get("class_thresholds", {})) if isinstance(cal, Mapping) else {}

        img = self._read(image)
        height, width = img.shape[:2]
        if image_id is not None:
            resolved_id = str(image_id)
        elif isinstance(image, (str, Path)):
            resolved_id = Path(str(image)).stem
        else:
            resolved_id = "frame"

        cond_results = self.condition_model.predict(
            source=img,
            imgsz=stage2_imgsz,
            conf=model2_conf,
            device=self.device,
            verbose=False,
        )
        raw_boxes = cond_results[0].boxes if (cond_results and cond_results[0].boxes is not None) else []

        candidates: List[Dict[str, Any]] = []
        for cb in raw_boxes:
            cls_id = int(cb.cls[0])
            raw_class = str(self.condition_names.get(cls_id, str(cls_id)))
            mapped = CONDITION_MAPPING.get(raw_class)
            if mapped is None:
                continue  # Snow or unmapped class ignored per CONDITION_MAPPING

            raw_conf = float(cb.conf[0])
            cal_conf = apply_temperature_scaling(raw_conf, temperature)
            cls_thr = float(class_thresholds.get(mapped, condition_conf))
            if cal_conf >= cls_thr:
                panel_condition = mapped
            elif emit_uncertain:
                panel_condition = "Uncertain"
            else:
                continue

            x1, y1, x2, y2 = map(float, cb.xyxy[0].tolist())
            ix1 = max(0, min(int(round(x1)), width - 1))
            iy1 = max(0, min(int(round(y1)), height - 1))
            ix2 = max(ix1 + 1, min(int(round(x2)), width))
            iy2 = max(iy1 + 1, min(int(round(y2)), height))
            candidates.append({
                "bbox_xyxy": [ix1, iy1, ix2, iy2],
                "raw_class": raw_class,
                "panel_condition": panel_condition,
                "confidence": round(raw_conf, 4),
                "calibrated_confidence": round(cal_conf, 4),
            })

        # Physical containment dedup: suppress Normal boxes containing any surviving defect center
        defect_centers = [
            ((d["bbox_xyxy"][0] + d["bbox_xyxy"][2]) * 0.5, (d["bbox_xyxy"][1] + d["bbox_xyxy"][3]) * 0.5)
            for d in candidates
            if d["panel_condition"] in ("Dirty or soiled", "Damaged")
        ]
        surviving: List[Dict[str, Any]] = []
        for d in candidates:
            if d["panel_condition"] == "Normal" and defect_centers:
                nx1, ny1, nx2, ny2 = d["bbox_xyxy"]
                if any(nx1 <= cx <= nx2 and ny1 <= cy <= ny2 for cx, cy in defect_centers):
                    continue
            surviving.append(d)
        surviving.sort(key=lambda d: d["calibrated_confidence"], reverse=True)

        counts: Dict[str, int] = {
            "Normal": 0,
            "Dirty or soiled": 0,
            "Damaged": 0,
            "Uncertain": 0,
        }
        for d in surviving:
            cond = d["panel_condition"]
            if cond in counts:
                counts[cond] += 1

        if counts["Damaged"] > 0:
            frame_condition: Optional[str] = "Damaged"
        elif counts["Dirty or soiled"] > 0:
            frame_condition = "Dirty or soiled"
        elif counts["Normal"] > 0:
            frame_condition = "Normal"
        else:
            frame_condition = None

        return {
            "image_id": resolved_id,
            "image_size": [int(width), int(height)],
            "vision_mode": "direct_stage2_closeup",
            "frame_condition": frame_condition,
            "counts": counts,
            "detections": surviving,
            "thresholds": {
                "model2_conf": model2_conf,
                "condition_conf": condition_conf,
                "stage2_imgsz": stage2_imgsz,
                "temperature": round(temperature, 4),
                "emit_uncertain": bool(emit_uncertain),
            },
        }


def annotate_detections_bgr(
    bgr_image: np.ndarray,
    result: Mapping[str, Any],
    *,
    mode_badge: Optional[str] = None,
    fps: Optional[float] = None,
    max_width: int = 960,
) -> np.ndarray:
    """Render daylight-readable condition bounding boxes and a compact top-left HUD bar onto a BGR frame.

    Supports both ``infer_direct_stage2()`` and ``infer()`` result dicts. Resizes down to
    ``width <= max_width`` preserving aspect ratio and BGR ``uint8`` shape without mutating input.
    """
    import cv2
    import numpy as np

    img = np.asarray(bgr_image)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    orig_h, orig_w = img.shape[:2]
    if max_width is not None and int(max_width) > 0 and orig_w > int(max_width):
        target_w = int(max_width)
        target_h = max(1, int(round(orig_h * (target_w / float(orig_w)))))
        canvas = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
    else:
        canvas = img.copy()

    new_h, new_w = canvas.shape[:2]
    scale_x = new_w / float(max(1, orig_w))
    scale_y = new_h / float(max(1, orig_h))

    dets = list(result.get("detections") or []) if isinstance(result, Mapping) else []
    counts: Dict[str, int] = {"Normal": 0, "Dirty or soiled": 0, "Damaged": 0, "Uncertain": 0}
    raw_counts = result.get("counts") if isinstance(result, Mapping) else None
    if isinstance(raw_counts, Mapping):
        for k in counts:
            counts[k] = int(raw_counts.get(k, 0) or 0)
    else:
        for d in dets:
            cond = d.get("panel_condition") if "panel_condition" in d else d.get("condition")
            if cond not in counts:
                cond = "Uncertain"
            counts[cond] += 1

    frame_cond = result.get("frame_condition") if isinstance(result, Mapping) else None
    if frame_cond is None:
        if counts["Damaged"] > 0:
            frame_cond = "Damaged"
        elif counts["Dirty or soiled"] > 0:
            frame_cond = "Dirty or soiled"
        elif counts["Normal"] > 0:
            frame_cond = "Normal"

    font = cv2.FONT_HERSHEY_SIMPLEX
    box_thick = 2 if new_w >= 480 else 1
    font_scale = 0.48 if new_w >= 640 else 0.40

    for d in dets:
        bbox = d.get("bbox_xyxy") or d.get("bounding_box")
        if not bbox or len(bbox) < 4:
            continue
        x1 = max(0, min(int(round(float(bbox[0]) * scale_x)), new_w - 1))
        y1 = max(0, min(int(round(float(bbox[1]) * scale_y)), new_h - 1))
        x2 = max(x1 + 1, min(int(round(float(bbox[2]) * scale_x)), new_w - 1))
        y2 = max(y1 + 1, min(int(round(float(bbox[3]) * scale_y)), new_h - 1))

        cond = d.get("panel_condition") if "panel_condition" in d else d.get("condition")
        if cond not in CONDITION_COLORS_BGR:
            cond = "Uncertain"
        color = CONDITION_COLORS_BGR[cond]

        if box_thick >= 2:
            cv2.rectangle(
                canvas,
                (max(0, x1 - 1), max(0, y1 - 1)),
                (min(new_w - 1, x2 + 1), min(new_h - 1, y2 + 1)),
                (15, 23, 42),
                1,
            )
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thick)

        conf_val = d.get("calibrated_confidence")
        if conf_val is None:
            conf_val = d.get("confidence")
        if conf_val is None:
            conf_val = d.get("model1_confidence", 0.0)
        raw_cls = d.get("raw_class") or d.get("condition_detail")
        if raw_cls and raw_cls not in (cond, "Non Defective"):
            label = f"{cond} ({raw_cls}) {float(conf_val):.0%}"
        else:
            label = f"{cond} {float(conf_val):.0%}"

        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)
        pad_x, pad_y = 4, 3
        pill_h = th + baseline + pad_y * 2
        pill_y1 = y1 - pill_h if (y1 - pill_h) >= 40 else y1
        pill_y2 = min(new_h - 1, pill_y1 + pill_h)
        pill_x1 = x1
        pill_x2 = min(new_w - 1, x1 + tw + pad_x * 2)
        cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), color, -1)
        text_bgr = (15, 23, 42) if cond == "Dirty or soiled" else (255, 255, 255)
        cv2.putText(
            canvas,
            label,
            (pill_x1 + pad_x, min(new_h - 2, pill_y2 - baseline - pad_y + 1)),
            font,
            font_scale,
            text_bgr,
            1,
            cv2.LINE_AA,
        )

    # Compact top-left HUD bar
    badge = mode_badge
    if not badge:
        vmode = result.get("vision_mode") if isinstance(result, Mapping) else None
        badge = "CLOSE-UP" if vmode == "direct_stage2_closeup" else "AERIAL 2-STAGE"
    parts = [str(badge)]
    total = sum(counts.values())
    if total == 0:
        parts.append("NO DETECTIONS")
    else:
        count_bits = [
            f"DMG:{counts['Damaged']}",
            f"DIRTY:{counts['Dirty or soiled']}",
            f"OK:{counts['Normal']}",
        ]
        if counts["Uncertain"] > 0:
            count_bits.append(f"UNC:{counts['Uncertain']}")
        parts.append(" ".join(count_bits))
    if fps is not None:
        parts.append(f"{float(fps):.1f} FPS")
    hud_text = "  |  ".join(parts)

    hud_scale = 0.50 if new_w >= 640 else 0.40
    (hw, hh), hbase = cv2.getTextSize(hud_text, font, hud_scale, 1)
    hx1, hy1 = 8, 8
    accent_w = 5
    hx2 = min(new_w - 8, hx1 + accent_w + hw + 18)
    hy2 = min(new_h - 8, hy1 + hh + hbase + 14)
    if hx2 > hx1 + 4 and hy2 > hy1 + 4:
        roi = canvas[hy1:hy2, hx1:hx2]
        bg = np.full_like(roi, (42, 23, 15), dtype=np.uint8)
        cv2.addWeighted(bg, 0.78, roi, 0.22, 0.0, dst=roi)
        accent_bgr = CONDITION_COLORS_BGR.get(frame_cond or "", (184, 163, 148))
        cv2.rectangle(canvas, (hx1, hy1), (min(hx2, hx1 + accent_w), hy2), accent_bgr, -1)
        cv2.rectangle(canvas, (hx1, hy1), (hx2, hy2), (90, 100, 115), 1)
        cv2.putText(
            canvas,
            hud_text,
            (hx1 + accent_w + 8, hy1 + hh + 7),
            font,
            hud_scale,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )

    return canvas


# --------------------------------------------------------------------------- #
# Real image EXIF / DJI XMP metadata extractor (GPS, AGL altitude, gimbal, camera)
# --------------------------------------------------------------------------- #
def _rat_to_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(float(v)) else None
    if hasattr(v, "numerator") and hasattr(v, "denominator"):
        return float(v.numerator) / float(v.denominator) if v.denominator else None
    if isinstance(v, (tuple, list)) and len(v) == 2:
        num, den = v
        return float(num) / float(den) if den else None
    try:
        val = float(v)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def _dms_to_deg(dms: Any, ref: Optional[str]) -> Optional[float]:
    if not isinstance(dms, (tuple, list)) or len(dms) < 3:
        return None
    d, m, s = _rat_to_float(dms[0]), _rat_to_float(dms[1]), _rat_to_float(dms[2])
    if d is None or m is None or s is None:
        return None
    deg = d + m / 60.0 + s / 3600.0
    if isinstance(ref, (bytes, bytearray)):
        ref = ref.decode("ascii", errors="ignore")
    if isinstance(ref, str) and ref.strip().upper().startswith(("S", "W")):
        deg = -deg
    return deg


_XMP_TAG_RE = {
    "rel_alt": re.compile(r"drone-dji:RelativeAltitude=[\"']([+-]?\d+(?:\.\d+)?)[\"']|"
                          r"<drone-dji:RelativeAltitude>([+-]?\d+(?:\.\d+)?)</drone-dji:RelativeAltitude>"),
    "flight_yaw": re.compile(r"drone-dji:FlightYawDegree=[\"']([+-]?\d+(?:\.\d+)?)[\"']|"
                             r"<drone-dji:FlightYawDegree>([+-]?\d+(?:\.\d+)?)</drone-dji:FlightYawDegree>"),
    "flight_pitch": re.compile(r"drone-dji:FlightPitchDegree=[\"']([+-]?\d+(?:\.\d+)?)[\"']|"
                               r"<drone-dji:FlightPitchDegree>([+-]?\d+(?:\.\d+)?)</drone-dji:FlightPitchDegree>"),
    "flight_roll": re.compile(r"drone-dji:FlightRollDegree=[\"']([+-]?\d+(?:\.\d+)?)[\"']|"
                              r"<drone-dji:FlightRollDegree>([+-]?\d+(?:\.\d+)?)</drone-dji:FlightRollDegree>"),
    "gimbal_yaw": re.compile(r"drone-dji:GimbalYawDegree=[\"']([+-]?\d+(?:\.\d+)?)[\"']|"
                             r"<drone-dji:GimbalYawDegree>([+-]?\d+(?:\.\d+)?)</drone-dji:GimbalYawDegree>"),
    "gimbal_pitch": re.compile(r"drone-dji:GimbalPitchDegree=[\"']([+-]?\d+(?:\.\d+)?)[\"']|"
                               r"<drone-dji:GimbalPitchDegree>([+-]?\d+(?:\.\d+)?)</drone-dji:GimbalPitchDegree>"),
    "gimbal_roll": re.compile(r"drone-dji:GimbalRollDegree=[\"']([+-]?\d+(?:\.\d+)?)[\"']|"
                              r"<drone-dji:GimbalRollDegree>([+-]?\d+(?:\.\d+)?)</drone-dji:GimbalRollDegree>"),
    "xmp_lat": re.compile(r"drone-dji:GpsLatitude=[\"']([+-]?\d+(?:\.\d+)?)[\"']|"
                          r"<drone-dji:GpsLatitude>([+-]?\d+(?:\.\d+)?)</drone-dji:GpsLatitude>"),
    "xmp_lon": re.compile(r"drone-dji:GpsLongitude=[\"']([+-]?\d+(?:\.\d+)?)[\"']|"
                          r"<drone-dji:GpsLongitude>([+-]?\d+(?:\.\d+)?)</drone-dji:GpsLongitude>"),
}


def extract_image_metadata(source: Union[str, Path, bytes, bytearray]) -> Dict[str, Any]:
    """Read real EXIF GPS / focal-length and DJI XMP drone attitude/gimbal tags from an image file or bytes.
    Never invents missing values: only tags present in the image are returned."""
    from PIL import Image
    raw_bytes: bytes
    if isinstance(source, (str, Path)):
        raw_bytes = Path(source).read_bytes()
    else:
        raw_bytes = bytes(source)
    out: Dict[str, Any] = {}
    with Image.open(io.BytesIO(raw_bytes)) as im:
        out["width"], out["height"] = int(im.width), int(im.height)
        try:
            exif = im.getexif()
        except Exception:
            exif = None
        if exif:
            # Exif sub-IFD (0x8769): DateTimeOriginal (36867), FocalLength (37386)
            sub = {}
            try:
                sub = exif.get_ifd(0x8769) or {}
            except Exception:
                sub = {}
            fl = _rat_to_float(sub.get(37386) or exif.get(37386))
            if fl and fl > 0:
                out["focal_length_mm"] = round(fl, 3)
            dt_raw = sub.get(36867) or exif.get(306)
            if isinstance(dt_raw, (bytes, bytearray)):
                dt_raw = dt_raw.decode("ascii", errors="ignore")
            if isinstance(dt_raw, str):
                for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
                    try:
                        parsed = dt.datetime.strptime(dt_raw.strip().rstrip("\x00"), fmt)
                        out["timestamp"] = parsed.replace(tzinfo=dt.timezone.utc).timestamp()
                        break
                    except ValueError:
                        continue
            # GPS sub-IFD (0x8825)
            gps = {}
            try:
                gps = exif.get_ifd(0x8825) or {}
            except Exception:
                gps = {}
            if gps:
                lat = _dms_to_deg(gps.get(2), gps.get(1))
                lon = _dms_to_deg(gps.get(4), gps.get(3))
                if lat is not None and lon is not None and (-90.0 <= lat <= 90.0) and (-180.0 <= lon <= 180.0):
                    out["latitude"] = round(lat, 8)
                    out["longitude"] = round(lon, 8)
                    out["gps_source"] = "exif_gps"
                alt = _rat_to_float(gps.get(6))
                if alt is not None and alt > 0:
                    if gps.get(5) in (1, b"\x01"):
                        alt = -alt
                    if alt > 0:
                        out["altitude_m"] = round(alt, 3)
                        out["altitude_source"] = "exif_gps_altitude"
        xmp_blob = im.info.get("xmp") or im.info.get("XML:com.adobe.xmp")
    # Also scan raw header bytes for XMP packet (fast, bounded to first 256 KB)
    text_xmp = ""
    if isinstance(xmp_blob, (bytes, bytearray)):
        text_xmp = xmp_blob.decode("utf-8", errors="ignore")
    elif isinstance(xmp_blob, str):
        text_xmp = xmp_blob
    else:
        head = raw_bytes[:262_144]
        start = head.find(b"<x:xmpmeta")
        if start >= 0:
            end = head.find(b"</x:xmpmeta>", start)
            text_xmp = head[start:(end + 12 if end > start else start + 65536)].decode("utf-8", errors="ignore")
    if text_xmp:
        vals: Dict[str, float] = {}
        for key, rx in _XMP_TAG_RE.items():
            m = rx.search(text_xmp)
            if m:
                s = m.group(1) or m.group(2)
                try:
                    vals[key] = float(s)
                except (TypeError, ValueError):
                    pass
        if "xmp_lat" in vals and "xmp_lon" in vals and "latitude" not in out:
            out["latitude"] = round(vals["xmp_lat"], 8)
            out["longitude"] = round(vals["xmp_lon"], 8)
            out["gps_source"] = "dji_xmp"
        if "rel_alt" in vals and vals["rel_alt"] > 0:
            out["altitude_m"] = round(vals["rel_alt"], 3)
            out["altitude_source"] = "dji_xmp_agl"
        for src_k, dst_k in (("flight_yaw", "yaw"), ("flight_pitch", "pitch"), ("flight_roll", "roll"),
                             ("gimbal_yaw", "gimbal_yaw"), ("gimbal_pitch", "gimbal_pitch"),
                             ("gimbal_roll", "gimbal_roll")):
            if src_k in vals:
                out[dst_k] = round(vals[src_k], 3)
        if "gimbal_yaw" in vals:
            out["gimbal_yaw_is_absolute_hint"] = True
    return out


# --------------------------------------------------------------------------- #
# Packet construction (Module A -> Module B, schema "1.0")
# --------------------------------------------------------------------------- #
def detection_confidence(det: Mapping[str, Any], fallback_floor: float = MODEL1_CONF) -> Tuple[float, str]:
    """Confidence sent to Module B for one Module A detection, and where it came from.

    1. Model 1 box confidence when known (direct inference). It is the confidence that the box is a panel, which
       is what Module B tracks; Model 2 being unsure about the *condition* must not remove a real panel.
    2. Otherwise (results JSON): the Model 2 confidence when Classified (>= 0.50).
    3. Otherwise (Uncertain in results JSON): Model 1's threshold MODEL1_CONF, the proven lower bound. Using the
       Model 2 value (often 0.0-0.4) would make Module B drop real panels below its 0.25 floor.
    """
    m1 = det.get("model1_confidence")
    if isinstance(m1, (int, float)) and m1 > 0:
        return float(m1), "model1"
    if det.get("status") == "Classified" and isinstance(det.get("confidence"), (int, float)):
        return float(det["confidence"]), "model2_classified"
    return float(fallback_floor), "model1_lower_bound"


def b_detection(det: Mapping[str, Any], fallback_floor: float = MODEL1_CONF) -> Dict[str, Any]:
    """One Module A detection -> Module B detection (object form; bbox in original image pixels)."""
    cid, cname = B_CLASS.get(det.get("condition"), B_CLASS[None])
    conf, _ = detection_confidence(det, fallback_floor=fallback_floor)
    return {"bbox": [float(v) for v in det["bounding_box"]], "confidence": round(conf, 4),
            "class_id": cid, "class_name": cname, "panel_id": det.get("panel_id")}


def build_packet(result: Mapping[str, Any], *, frame_id: int, timestamp: float, pose: Mapping[str, Any],
                 image_size: Tuple[int, int], mission_id: str, source: str,
                 fallback_floor: float = MODEL1_CONF) -> Dict[str, Any]:
    """Strict schema-"1.0" packet for ModuleBEdge.ingest_packet(), plus a ``module_a`` metadata block that
    Module B ignores and the dashboard uses (original condition, status, both confidences)."""
    dets = list(result.get("detections", []))
    meta = []
    for d in dets:
        conf, conf_src = detection_confidence(d, fallback_floor=fallback_floor)
        meta.append({"panel_id": d.get("panel_id"), "condition": d.get("condition"), "status": d.get("status"),
                     "condition_confidence": d.get("confidence"), "model1_confidence": d.get("model1_confidence"),
                     "condition_detail": d.get("condition_detail"), "bounding_box": d["bounding_box"],
                     "confidence_sent_to_module_b": round(conf, 4), "confidence_source": conf_src})
    has_panels = bool(dets)
    return {
        "schema_version": SCHEMA_VERSION,
        "mission_id": mission_id,
        "frame_id": int(frame_id),
        "timestamp": float(timestamp),
        "image": {"width": int(image_size[0]), "height": int(image_size[1])},
        "frame_status": {"processed": True, "panel_detected": has_panels},
        "classification": {"method": None, "scene_class": "solar_grid" if has_panels else "non_solar",
                           "is_solar_pattern": has_panels, "scene_confidence": None, "active_tiles": None,
                           "derived_from": "model1_detections (no separate scene classifier exists)"},
        "drone_pose": dict(pose),
        "detections": [b_detection(d, fallback_floor=fallback_floor) for d in dets],
        "module_a": {"image_id": result.get("image_id"), "source": source, "detections": meta,
                     "thresholds": result.get("thresholds")},
    }


def build_unprocessed_packet(*, frame_id: int, timestamp: float, pose: Mapping[str, Any],
                             image_size: Tuple[int, int], mission_id: str, image_id: str,
                             source: str, reason: str = "pre_gated_by_module_b") -> Dict[str, Any]:
    """Schema-"1.0" packet for a frame skipped before running YOLO because ModuleBEdge.should_capture_or_detect(pose)
    returned False. Module B records telemetry without penalising active tracks."""
    return {
        "schema_version": SCHEMA_VERSION,
        "mission_id": mission_id,
        "frame_id": int(frame_id),
        "timestamp": float(timestamp),
        "image": {"width": int(image_size[0]), "height": int(image_size[1])},
        "frame_status": {"processed": False, "panel_detected": False},
        "classification": None,
        "drone_pose": dict(pose),
        "detections": [],
        "module_a": {"image_id": image_id, "source": source, "skipped_reason": reason, "detections": []},
    }


# --------------------------------------------------------------------------- #
# Telemetry (recorded or user-uploaded CSV stream) and pairing
# --------------------------------------------------------------------------- #
_COL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "Frame_Index": ("frame_index", "frame_id", "frame", "index", "idx"),
    "Timestamp_s": ("timestamp_s", "time_s", "elapsed_s", "timestamp", "time", "t_s"),
    "Telemetry_Lat": ("telemetry_lat", "latitude", "lat", "gps_lat", "drone_lat"),
    "Telemetry_Lon": ("telemetry_lon", "longitude", "lon", "lng", "gps_lon", "drone_lon"),
    "Telemetry_Alt_AGL_m": ("telemetry_alt_agl_m", "altitude_m", "alt_agl_m", "relative_alt_m", "rel_alt", "alt", "altitude"),
    "Drone_Yaw_deg": ("drone_yaw_deg", "yaw_deg", "yaw", "heading_deg", "heading", "flight_yaw"),
    "Drone_Pitch_deg": ("drone_pitch_deg", "pitch_deg", "pitch", "flight_pitch"),
    "Drone_Roll_deg": ("drone_roll_deg", "roll_deg", "roll", "flight_roll"),
    "Gimbal_Yaw_deg": ("gimbal_yaw_deg", "gimbal_yaw"),
    "Gimbal_Pitch_deg": ("gimbal_pitch_deg", "gimbal_pitch"),
    "Gimbal_Roll_deg": ("gimbal_roll_deg", "gimbal_roll"),
    "True_Lat": ("true_lat",),
    "True_Lon": ("true_lon",),
    "True_Alt_AGL_m": ("true_alt_agl_m", "true_alt"),
}


def normalize_telemetry_rows(raw_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, float]]:
    """Normalize telemetry rows from standard Module C CSVs or user autopilot CSV logs into the canonical
    column schema expected by Module B and Module C. Never fabricates True_* ground truth (left as NaN if absent)."""
    if not raw_rows:
        raise ValueError("telemetry CSV contains no rows")
    sample_keys = {str(k).strip().lower(): str(k) for k in raw_rows[0].keys() if k is not None}
    col_map: Dict[str, Optional[str]] = {}
    for canonical, aliases in _COL_ALIASES.items():
        col_map[canonical] = next((sample_keys[a] for a in aliases if a in sample_keys), None)
    for req in ("Telemetry_Lat", "Telemetry_Lon", "Telemetry_Alt_AGL_m"):
        if col_map[req] is None:
            raise ValueError(f"telemetry CSV is missing required column for {req} "
                             f"(accepted names: {', '.join(_COL_ALIASES[req])})")

    def _f(row: Mapping[str, Any], key: Optional[str], default: float) -> float:
        if key is None:
            return default
        v = row.get(key)
        if v in (None, ""):
            return default
        try:
            val = float(v)
            return val if math.isfinite(val) else default
        except (TypeError, ValueError):
            return default

    rows: List[Dict[str, float]] = []
    for idx, r in enumerate(raw_rows):
        rows.append({
            "Frame_Index": _f(r, col_map["Frame_Index"], float(idx)),
            "Timestamp_s": _f(r, col_map["Timestamp_s"], float(idx) * 0.5),
            "True_Lat": _f(r, col_map["True_Lat"], math.nan),
            "True_Lon": _f(r, col_map["True_Lon"], math.nan),
            "True_Alt_AGL_m": _f(r, col_map["True_Alt_AGL_m"], math.nan),
            "Telemetry_Lat": _f(r, col_map["Telemetry_Lat"], math.nan),
            "Telemetry_Lon": _f(r, col_map["Telemetry_Lon"], math.nan),
            "Telemetry_Alt_AGL_m": _f(r, col_map["Telemetry_Alt_AGL_m"], math.nan),
            "Drone_Yaw_deg": _f(r, col_map["Drone_Yaw_deg"], 0.0),
            "Drone_Pitch_deg": _f(r, col_map["Drone_Pitch_deg"], 0.0),
            "Drone_Roll_deg": _f(r, col_map["Drone_Roll_deg"], 0.0),
            "Gimbal_Yaw_deg": _f(r, col_map["Gimbal_Yaw_deg"], 0.0),
            "Gimbal_Pitch_deg": _f(r, col_map["Gimbal_Pitch_deg"], -90.0),
            "Gimbal_Roll_deg": _f(r, col_map["Gimbal_Roll_deg"], 0.0),
        })
    rows.sort(key=lambda r: r["Frame_Index"])
    # If timestamps were Unix epoch seconds, rebase Timestamp_s to start at 0 for Module C display while keeping deltas
    t0 = rows[0]["Timestamp_s"]
    if t0 > 1_000_000_000.0:
        for r in rows:
            r["Timestamp_s"] = round(r["Timestamp_s"] - t0, 4)
    return rows


def load_telemetry(source: Union[str, Path, bytes, bytearray, io.TextIOBase]) -> List[Dict[str, float]]:
    """Load telemetry rows from a CSV path, uploaded bytes, or text stream, sorted by Frame_Index."""
    if isinstance(source, (str, Path)):
        text = Path(source).read_text(encoding="utf-8-sig")
    elif isinstance(source, (bytes, bytearray)):
        text = bytes(source).decode("utf-8-sig")
    else:
        text = source.read()
    raw_rows = list(csv.DictReader(io.StringIO(text)))
    if not raw_rows:
        raise ValueError(f"no telemetry rows in {source!r}")
    return normalize_telemetry_rows(raw_rows)


def pose_from_row(row: Mapping[str, float], epoch_s: float = DEFAULT_EPOCH_S) -> Dict[str, float]:
    """Telemetry row -> Module B ``drone_pose`` (the *reported* telemetry, never the True_* ground truth)."""
    return {
        "latitude": row["Telemetry_Lat"], "longitude": row["Telemetry_Lon"], "altitude_m": row["Telemetry_Alt_AGL_m"],
        "yaw": row["Drone_Yaw_deg"], "pitch": row["Drone_Pitch_deg"], "roll": row["Drone_Roll_deg"],
        "gimbal_yaw": row["Gimbal_Yaw_deg"], "gimbal_pitch": row["Gimbal_Pitch_deg"],
        "gimbal_roll": row["Gimbal_Roll_deg"], "timestamp": epoch_s + row["Timestamp_s"],
    }


def pair_indices(n_images: int, n_telemetry: int) -> List[int]:
    """Telemetry row for each image, spread evenly over the flight (first image at start, last at end)."""
    if n_images <= 0:
        return []
    if n_images == 1:
        return [0]
    return [round(i * (n_telemetry - 1) / (n_images - 1)) for i in range(n_images)]


def _natural_key(image_id: str) -> Tuple[Any, ...]:
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(image_id)))


def results_json_to_packets(results: Sequence[Mapping[str, Any]], telemetry: Sequence[Mapping[str, float]], *,
                            image_size: Tuple[int, int], mission_id: str = "REAL_001",
                            epoch_s: float = DEFAULT_EPOCH_S, source: str = "module_a_all_results.json",
                            fallback_floor: float = MODEL1_CONF) -> List[Dict[str, Any]]:
    """Batch results adapter: stored Module A results + telemetry -> "1.0" packets. No detection is added,
    moved or removed; images are ordered by their video-frame number (natural sort) and paired with poses."""
    ordered = sorted(results, key=lambda r: _natural_key(r.get("image_id", "")))
    idx = pair_indices(len(ordered), len(telemetry))
    packets = []
    for res, ti in zip(ordered, idx):
        row = telemetry[ti]
        pose = pose_from_row(row, epoch_s)
        packets.append(build_packet(res, frame_id=int(row["Frame_Index"]), timestamp=pose["timestamp"], pose=pose,
                                    image_size=image_size, mission_id=mission_id, source=source,
                                    fallback_floor=fallback_floor))
    return packets


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    return path


def infer_images_to_packets(images: Sequence[Path], telemetry: Sequence[Mapping[str, float]], *,
                            mission_id: str = "REAL_001", epoch_s: float = DEFAULT_EPOCH_S,
                            engine: Optional[ModuleAInference] = None, conf: float = MODEL1_CONF,
                            condition_conf: float = CONDITION_CONF, model2_conf: float = MODEL2_CONF,
                            tiled: bool = False, tile_conf: Optional[float] = None,
                            pre_gate_fn: Optional[Callable[[Mapping[str, Any]], bool]] = None) -> List[Dict[str, Any]]:
    """Direct inference on real image files, each paired with a telemetry pose.
    If ``pre_gate_fn`` (e.g. ``ModuleBEdge.should_capture_or_detect``) is supplied and returns False for a pose,
    YOLO inference is skipped for that frame and an unprocessed packet is emitted for Module B."""
    from PIL import Image
    engine = engine or ModuleAInference()
    ordered = sorted(images, key=lambda p: _natural_key(p.name))
    idx = pair_indices(len(ordered), len(telemetry))
    packets = []
    for path, ti in zip(ordered, idx):
        row = telemetry[ti]
        pose = pose_from_row(row, epoch_s)
        fid = int(row["Frame_Index"])
        if pre_gate_fn is not None and not pre_gate_fn(pose):
            with Image.open(path) as im:
                sz = (int(im.width), int(im.height))
            packets.append(build_unprocessed_packet(frame_id=fid, timestamp=pose["timestamp"], pose=pose,
                                                    image_size=sz, mission_id=mission_id, image_id=path.stem,
                                                    source="pre-gated by ModuleBEdge.should_capture_or_detect"))
            continue
        res = engine.infer(path, image_id=path.name, conf=conf, condition_conf=condition_conf,
                           model2_conf=model2_conf, tiled=tiled, tile_conf=tile_conf)
        packets.append(build_packet(res, frame_id=fid, timestamp=pose["timestamp"], pose=pose,
                                    image_size=tuple(res["image_size"]), mission_id=mission_id,
                                    source=f"yolo26n cascade ({engine.device})", fallback_floor=conf))
    return packets


def stream_to_module_b(items: Sequence[Tuple[str, Any]], poses: Sequence[Mapping[str, Any]], *,
                       engine_b: Any, engine_a: Optional[ModuleAInference] = None,
                       frame_ids: Optional[Sequence[int]] = None, conf: float = MODEL1_CONF,
                       condition_conf: float = CONDITION_CONF, model2_conf: float = MODEL2_CONF,
                       tiled: bool = False, tile_conf: Optional[float] = None,
                       pre_gate: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Closed-loop Module A -> module_b frame stream:
    1. Optional pre-capture gate via ``engine_b.should_capture_or_detect(pose)`` before YOLO inference.
    2. Two-stage YOLO26n cascade (Model 1 -> panel crop -> Model 2) via ``ModuleAInference``.
    3. Schema-"1.0" packet construction -> ``engine_b.ingest_packet(packet)``.
    4. ``engine_b.finalize_inventory()`` after the stream completes.
    Returns ``(packets, ingest_results)``."""
    if len(items) != len(poses):
        raise ValueError(f"items ({len(items)}) and poses ({len(poses)}) must have equal length")
    engine_a = engine_a or ModuleAInference()
    mission_id = str(engine_b.mission["mission_id"])
    fids = list(frame_ids) if frame_ids is not None else list(range(len(items)))
    packets: List[Dict[str, Any]] = []
    ingest_results: List[Dict[str, Any]] = []
    for (name, img), pose, fid in zip(items, poses, fids):
        ts = float(pose["timestamp"])
        if pre_gate and not engine_b.should_capture_or_detect(pose):
            if hasattr(img, "shape"):
                sz = (int(img.shape[1]), int(img.shape[0]))
            else:
                from PIL import Image
                with Image.open(img) as im:
                    sz = (int(im.width), int(im.height))
            pk = build_unprocessed_packet(frame_id=int(fid), timestamp=ts, pose=pose, image_size=sz,
                                          mission_id=mission_id, image_id=Path(str(name)).stem,
                                          source="pre-gated by ModuleBEdge.should_capture_or_detect")
        else:
            res = engine_a.infer(img, image_id=name, conf=conf, condition_conf=condition_conf,
                                 model2_conf=model2_conf, tiled=tiled, tile_conf=tile_conf)
            pk = build_packet(res, frame_id=int(fid), timestamp=ts, pose=pose,
                              image_size=tuple(res["image_size"]), mission_id=mission_id,
                              source=f"yolo26n cascade ({engine_a.device})", fallback_floor=conf)
        ing = engine_b.ingest_packet(pk)
        packets.append(pk)
        ingest_results.append(ing)
    engine_b.finalize_inventory()
    return packets, ingest_results


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Module A pipeline: YOLO26n cascade and module_b packet bridge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("batch", help="convert module_a_all_results.json + telemetry CSV into packets.jsonl")
    b.add_argument("--results", default=str(DEFAULT_RESULTS_JSON))
    b.add_argument("--telemetry", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--image-size", default="640x640")
    b.add_argument("--mission-id", default="REAL_001")
    i = sub.add_parser("infer", help="run both .pt models on real images and write packets.jsonl")
    i.add_argument("--images", nargs="+", required=True)
    i.add_argument("--telemetry", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--conf", type=float, default=MODEL1_CONF)
    i.add_argument("--condition-conf", type=float, default=CONDITION_CONF)
    i.add_argument("--tiled", action="store_true", help="enable 2x2 SAHI tiled Stage-1 detection")
    i.add_argument("--tile-conf", type=float, default=None, help="optional higher confidence threshold for SAHI tiles")
    i.add_argument("--mission-id", default="REAL_001")
    rb = sub.add_parser("run-b", help="stream real images directly through Module A -> module_b")
    rb.add_argument("--images", nargs="+", required=True)
    rb.add_argument("--telemetry", required=True)
    rb.add_argument("--mission", required=True, help="path to mission_target.json")
    rb.add_argument("--out", required=True, help="output directory for GeoJSON, geo_state, constraints, packets")
    rb.add_argument("--conf", type=float, default=MODEL1_CONF)
    rb.add_argument("--condition-conf", type=float, default=CONDITION_CONF)
    rb.add_argument("--tiled", action="store_true", help="enable 2x2 SAHI tiled Stage-1 detection")
    rb.add_argument("--tile-conf", type=float, default=None, help="optional higher confidence threshold for SAHI tiles")
    rb.add_argument("--pre-gate", action="store_true", help="skip YOLO when ModuleBEdge.should_capture_or_detect is False")
    args = ap.parse_args(argv)
    tel = load_telemetry(Path(args.telemetry))
    if args.cmd == "batch":
        w, h = (int(v) for v in args.image_size.lower().split("x"))
        data = json.loads(Path(args.results).read_text(encoding="utf-8"))
        pk = results_json_to_packets(data, tel, image_size=(w, h), mission_id=args.mission_id)
        write_jsonl(Path(args.out), pk)
        print(f"wrote {len(pk)} packets -> {args.out}")
        return 0
    if args.cmd == "infer":
        t0 = time.perf_counter()
        pk = infer_images_to_packets([Path(p) for p in args.images], tel, mission_id=args.mission_id,
                                     conf=args.conf, condition_conf=args.condition_conf,
                                     tiled=args.tiled, tile_conf=args.tile_conf)
        print(f"inference: {len(pk)} image(s) in {time.perf_counter() - t0:.1f} s")
        write_jsonl(Path(args.out), pk)
        print(f"wrote {len(pk)} packets -> {args.out}")
        return 0
    # Direct Module A -> module_b stream
    mod_b = load_mod_b_module()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    mission = json.loads(Path(args.mission).read_text(encoding="utf-8"))
    eng_b = mod_b.ModuleBEdge(mission, event_log_path=out_dir / "module_b_events.jsonl")
    ordered = sorted([Path(p) for p in args.images], key=lambda p: _natural_key(p.name))
    idx = pair_indices(len(ordered), len(tel))
    items = [(p.name, p) for p in ordered]
    poses = [pose_from_row(tel[ti]) for ti in idx]
    fids = [int(tel[ti]["Frame_Index"]) for ti in idx]
    packets, _ = stream_to_module_b(items, poses, engine_b=eng_b, frame_ids=fids, conf=args.conf,
                                    condition_conf=args.condition_conf, tiled=args.tiled,
                                    tile_conf=args.tile_conf, pre_gate=args.pre_gate)
    eng_b.export_mission_constraints(out_dir / "module_b_mission_constraints.json")
    eng_b.export_geojson(out_dir / "module_b_inventory.geojson")
    eng_b.export_geo_state(out_dir / "module_b_geo_state.json")
    eng_b._close_event_log()
    write_jsonl(out_dir / "packets.jsonl", packets)
    print(f"streamed {len(packets)} packets -> {out_dir} (features={len(eng_b.geojson()['features'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
