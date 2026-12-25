#!/usr/bin/env python3
"""
tests/test_exhibition_vision_core.py — Unit tests for Task 1 Exhibition Vision Core
===================================================================================
Verifies:
  1. ModuleAInference.infer_direct_stage2():
     - Return schema: image_id, vision_mode, frame_condition, counts, detections.
     - Threshold filtering & emit_uncertain toggle.
     - Snow class ignored per CONDITION_MAPPING (even when emit_uncertain=True).
     - Calibration temperature scaling & per-class thresholds.
     - Physical containment dedup (Non Defective containing defect center suppressed;
       separate Non Defective and distinct localized defect boxes preserved).
     - frame_condition severity precedence: Damaged > Dirty or soiled > Normal > None.
  2. annotate_detections_bgr():
     - Resizes 1920x1080 input down to width <= 960, preserves BGR uint8 shape.
     - Does not mutate input frame.
     - Handles empty detections cleanly and draws compact top-left HUD bar.
     - Draws daylight-readable BGR colors for Normal (#3B82F6), Dirty or soiled (#F59E0B),
       Damaged (#EF4444), and Uncertain (#A855F7).
     - Supports both direct Stage-2 and 2-stage cascade detection dicts.

Run: python tests/test_exhibition_vision_core.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "module_a"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import module_a_pipeline as MOD_A  # noqa: E402


CONDITION_NAMES = {
    0: "Bird Drop",
    1: "Defective",
    2: "Dusty",
    3: "Electrical Damage",
    4: "Non Defective",
    5: "Physical Damage",
    6: "Snow",
}


class _FakeBox:
    def __init__(self, xyxy: Sequence[float], conf: float, cls_id: int) -> None:
        self.xyxy = np.array([xyxy], dtype=np.float32)
        self.conf = np.array([conf], dtype=np.float32)
        self.cls = np.array([cls_id], dtype=np.float32)


class _FakeRes:
    def __init__(self, boxes: List[_FakeBox]) -> None:
        self.boxes = boxes


class _FakeConditionModel:
    def __init__(self, boxes: List[_FakeBox]) -> None:
        self._boxes = boxes
        self.last_kwargs: dict[str, Any] = {}

    def predict(self, source: Any, **kwargs: Any) -> List[_FakeRes]:
        self.last_kwargs = dict(kwargs)
        return [_FakeRes(self._boxes)]


def _make_stub_engine(
    boxes: List[_FakeBox],
    calibration: dict[str, Any] | None = None,
) -> MOD_A.ModuleAInference:
    eng = object.__new__(MOD_A.ModuleAInference)
    eng.device = "cpu"
    eng.panel_model = None
    eng.condition_model = _FakeConditionModel(boxes)
    eng.panel_names = {0: "solar-panels"}
    eng.condition_names = dict(CONDITION_NAMES)
    eng.calibration = calibration
    return eng


def test_1_thresholds_snow_and_emit_uncertain() -> None:
    print("[1/5] Testing infer_direct_stage2 thresholds, Snow exclusion, calibration & emit_uncertain...")
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    boxes = [
        _FakeBox([40, 40, 180, 180], conf=0.80, cls_id=1),   # Defective -> Damaged (passes)
        _FakeBox([220, 40, 340, 180], conf=0.22, cls_id=2),  # Dusty -> below threshold
        _FakeBox([380, 40, 500, 180], conf=0.96, cls_id=6),  # Snow -> always ignored
    ]
    cal = {
        "temperature": 1.5,
        "stage2_imgsz": 640,
        "class_thresholds": {"Normal": 0.45, "Dirty or soiled": 0.45, "Damaged": 0.45},
    }
    eng = _make_stub_engine(boxes, calibration=cal)

    # emit_uncertain=False: below-threshold Dusty dropped, Snow ignored
    res_strict = eng.infer_direct_stage2(
        img,
        image_id="bench_strict",
        model2_conf=0.10,
        condition_conf=0.50,
        emit_uncertain=False,
    )
    assert res_strict["image_id"] == "bench_strict"
    assert res_strict["vision_mode"] == "direct_stage2_closeup"
    assert res_strict["frame_condition"] == "Damaged"
    assert res_strict["counts"] == {
        "Normal": 0,
        "Dirty or soiled": 0,
        "Damaged": 1,
        "Uncertain": 0,
    }, res_strict["counts"]
    assert len(res_strict["detections"]) == 1, res_strict["detections"]
    det = res_strict["detections"][0]
    for key in ("bbox_xyxy", "raw_class", "panel_condition", "confidence", "calibrated_confidence"):
        assert key in det, f"Missing key {key} in {det}"
    assert det["raw_class"] == "Defective"
    assert det["panel_condition"] == "Damaged"
    assert abs(det["confidence"] - 0.80) < 1e-3
    expected_cal = MOD_A.apply_temperature_scaling(0.80, 1.5)
    assert abs(det["calibrated_confidence"] - expected_cal) < 1e-3, (det, expected_cal)
    assert eng.condition_model.last_kwargs.get("imgsz") == 640

    # emit_uncertain=True: below-threshold Dusty emitted as Uncertain, Snow still ignored
    res_unc = eng.infer_direct_stage2(
        img,
        image_id="bench_unc",
        model2_conf=0.10,
        condition_conf=0.50,
        stage2_imgsz=320,
        emit_uncertain=True,
    )
    assert eng.condition_model.last_kwargs.get("imgsz") == 320
    assert res_unc["counts"] == {
        "Normal": 0,
        "Dirty or soiled": 0,
        "Damaged": 1,
        "Uncertain": 1,
    }, res_unc["counts"]
    raw_classes = {d["raw_class"] for d in res_unc["detections"]}
    assert "Snow" not in raw_classes, raw_classes
    unc_dets = [d for d in res_unc["detections"] if d["panel_condition"] == "Uncertain"]
    assert len(unc_dets) == 1 and unc_dets[0]["raw_class"] == "Dusty", unc_dets

    # Only Uncertain boxes -> frame_condition must be None
    eng_only_low = _make_stub_engine([_FakeBox([10, 10, 100, 100], conf=0.15, cls_id=2)], calibration={"temperature": 1.0})
    res_only_unc = eng_only_low.infer_direct_stage2(img, condition_conf=0.50, emit_uncertain=True)
    assert res_only_unc["counts"]["Uncertain"] == 1
    assert res_only_unc["frame_condition"] is None, res_only_unc
    print("       PASS")


def test_2_containment_deduplication() -> None:
    print("[2/5] Testing physical containment deduplication...")
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    boxes = [
        # Large Non Defective enclosing both localized defects -> MUST be suppressed
        _FakeBox([50, 50, 350, 350], conf=0.89, cls_id=4),
        # Localized Bird Drop inside [50, 50, 350, 350] (center 130, 130) -> preserved
        _FakeBox([100, 100, 160, 160], conf=0.72, cls_id=0),
        # Localized Physical Damage inside [50, 50, 350, 350] (center 255, 235) -> preserved
        _FakeBox([220, 200, 290, 270], conf=0.76, cls_id=5),
        # Separate Non Defective panel outside all defects -> MUST be preserved
        _FakeBox([400, 60, 600, 340], conf=0.91, cls_id=4),
    ]
    eng = _make_stub_engine(boxes, calibration={"temperature": 1.0, "class_thresholds": {}})
    res = eng.infer_direct_stage2(img, image_id="dedup_test", condition_conf=0.50)

    assert res["counts"] == {
        "Normal": 1,
        "Dirty or soiled": 1,
        "Damaged": 1,
        "Uncertain": 0,
    }, res["counts"]
    assert res["frame_condition"] == "Damaged"
    assert len(res["detections"]) == 3, res["detections"]

    normal_dets = [d for d in res["detections"] if d["panel_condition"] == "Normal"]
    assert len(normal_dets) == 1
    assert normal_dets[0]["bbox_xyxy"][0] >= 399, f"Expected separate Normal box to survive, got {normal_dets[0]}"
    defect_raw = {d["raw_class"] for d in res["detections"] if d["panel_condition"] != "Normal"}
    assert defect_raw == {"Bird Drop", "Physical Damage"}, defect_raw
    print("       PASS")


def test_3_frame_condition_severity_precedence() -> None:
    print("[3/5] Testing frame_condition precedence (Damaged > Dirty or soiled > Normal > None)...")
    img = np.zeros((320, 320, 3), dtype=np.uint8)
    cal = {"temperature": 1.0, "class_thresholds": {}}

    # Damaged beats Dirty or soiled and Normal
    res_dmg = _make_stub_engine(
        [
            _FakeBox([10, 10, 80, 80], 0.85, cls_id=4),    # Normal
            _FakeBox([100, 10, 180, 80], 0.82, cls_id=2),  # Dirty or soiled
            _FakeBox([200, 10, 280, 80], 0.70, cls_id=3),  # Electrical Damage -> Damaged
        ],
        calibration=cal,
    ).infer_direct_stage2(img, condition_conf=0.50)
    assert res_dmg["frame_condition"] == "Damaged", res_dmg

    # Dirty or soiled beats Normal
    res_dirty = _make_stub_engine(
        [
            _FakeBox([10, 10, 80, 80], 0.92, cls_id=4),    # Normal
            _FakeBox([100, 10, 180, 80], 0.65, cls_id=0),  # Bird Drop -> Dirty or soiled
        ],
        calibration=cal,
    ).infer_direct_stage2(img, condition_conf=0.50)
    assert res_dirty["frame_condition"] == "Dirty or soiled", res_dirty

    # Normal beats None
    res_norm = _make_stub_engine(
        [_FakeBox([10, 10, 80, 80], 0.80, cls_id=4)],
        calibration=cal,
    ).infer_direct_stage2(img, condition_conf=0.50)
    assert res_norm["frame_condition"] == "Normal", res_norm

    # Empty -> None
    res_empty = _make_stub_engine([], calibration=cal).infer_direct_stage2(img, condition_conf=0.50)
    assert res_empty["frame_condition"] is None, res_empty
    assert res_empty["counts"] == {"Normal": 0, "Dirty or soiled": 0, "Damaged": 0, "Uncertain": 0}
    print("       PASS")


def test_4_annotate_detections_bgr_resize_and_colors() -> None:
    print("[4/5] Testing annotate_detections_bgr resizing, non-mutation, HUD, and daylight colors...")
    src = np.zeros((1080, 1920, 3), dtype=np.uint8)
    src_copy = src.copy()

    result = {
        "image_id": "hd_frame",
        "vision_mode": "direct_stage2_closeup",
        "frame_condition": "Damaged",
        "counts": {"Normal": 1, "Dirty or soiled": 1, "Damaged": 1, "Uncertain": 1},
        "detections": [
            {
                "bbox_xyxy": [100, 200, 420, 520],
                "raw_class": "Non Defective",
                "panel_condition": "Normal",
                "confidence": 0.91,
                "calibrated_confidence": 0.91,
            },
            {
                "bbox_xyxy": [520, 200, 840, 520],
                "raw_class": "Bird Drop",
                "panel_condition": "Dirty or soiled",
                "confidence": 0.82,
                "calibrated_confidence": 0.82,
            },
            {
                "bbox_xyxy": [940, 200, 1260, 520],
                "raw_class": "Physical Damage",
                "panel_condition": "Damaged",
                "confidence": 0.88,
                "calibrated_confidence": 0.88,
            },
            {
                "bbox_xyxy": [1360, 200, 1680, 520],
                "raw_class": "Dusty",
                "panel_condition": "Uncertain",
                "confidence": 0.28,
                "calibrated_confidence": 0.28,
            },
        ],
    }

    annotated = MOD_A.annotate_detections_bgr(
        src,
        result,
        mode_badge="CLOSE-UP BENCH",
        fps=14.5,
        max_width=960,
    )
    assert isinstance(annotated, np.ndarray)
    assert annotated.dtype == np.uint8
    assert annotated.ndim == 3 and annotated.shape[2] == 3
    assert annotated.shape[1] <= 960 and annotated.shape == (540, 960, 3), annotated.shape
    # Input image must not be mutated
    assert np.array_equal(src, src_copy), "annotate_detections_bgr must not mutate input image"

    # Compact top-left HUD bar must draw visible pixels
    assert int(annotated[:56, :320].sum()) > 0, "Expected visible HUD pixels in top-left corner"

    # Verify exact daylight-readable BGR colors appear for all 4 classes
    expected_bgr = {
        "Normal": (246, 130, 59),           # #3B82F6
        "Dirty or soiled": (11, 158, 245),  # #F59E0B
        "Damaged": (68, 68, 239),           # #EF4444
        "Uncertain": (247, 85, 168),        # #A855F7
    }
    for cond_name, bgr in expected_bgr.items():
        mask = np.all(annotated == np.array(bgr, dtype=np.uint8), axis=2)
        assert int(mask.sum()) > 20, f"Expected daylight color {bgr} for '{cond_name}' in annotated frame"

    # Small input should not be upscaled
    small = np.zeros((480, 640, 3), dtype=np.uint8)
    small_out = MOD_A.annotate_detections_bgr(small, result, max_width=960)
    assert small_out.shape == (480, 640, 3), small_out.shape
    print("       PASS")


def test_5_annotate_empty_and_cascade_compat() -> None:
    print("[5/5] Testing annotate_detections_bgr empty detections & cascade schema compatibility...")
    hd_empty = np.zeros((1080, 1920, 3), dtype=np.uint8)
    empty_res = {
        "image_id": "empty_frame",
        "vision_mode": "direct_stage2_closeup",
        "frame_condition": None,
        "counts": {"Normal": 0, "Dirty or soiled": 0, "Damaged": 0, "Uncertain": 0},
        "detections": [],
    }
    out_empty = MOD_A.annotate_detections_bgr(hd_empty, empty_res, mode_badge="DEMO", fps=2.0, max_width=960)
    assert out_empty.shape == (540, 960, 3) and out_empty.dtype == np.uint8
    assert int(out_empty[:56, :320].sum()) > 0, "HUD bar should still render when detections are empty"

    # Cascade `infer()` result schema uses bounding_box + condition (including None -> Uncertain)
    cascade_res = {
        "image_id": "aerial_01",
        "detections": [
            {"panel_id": "P001", "condition": "Damaged", "confidence": 0.87, "bounding_box": [100, 100, 300, 300]},
            {"panel_id": "P002", "condition": None, "confidence": 0.12, "bounding_box": [350, 100, 550, 300]},
        ],
    }
    aerial = np.zeros((480, 640, 3), dtype=np.uint8)
    out_cascade = MOD_A.annotate_detections_bgr(aerial, cascade_res, mode_badge="AERIAL 2-STAGE")
    assert out_cascade.shape == (480, 640, 3) and out_cascade.dtype == np.uint8
    damaged_mask = np.all(out_cascade == np.array((68, 68, 239), dtype=np.uint8), axis=2)
    unc_mask = np.all(out_cascade == np.array((247, 85, 168), dtype=np.uint8), axis=2)
    assert int(damaged_mask.sum()) > 20 and int(unc_mask.sum()) > 20
    print("       PASS")


if __name__ == "__main__":
    test_1_thresholds_snow_and_emit_uncertain()
    test_2_containment_deduplication()
    test_3_frame_condition_severity_precedence()
    test_4_annotate_detections_bgr_resize_and_colors()
    test_5_annotate_empty_and_cascade_compat()
    print("\nEXHIBITION_VISION_CORE_TESTS_PASSED")
