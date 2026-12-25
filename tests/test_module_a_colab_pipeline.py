#!/usr/bin/env python3
"""
TDD Suite for Module A Stage-2 Colab Fine-Tuning Pipeline & Pareto Promotion Gate.
Covers:
  - Task 1: SPDD-3K manifests, nested zip extraction, 4->7 remapping, hybrid crop clamping/padding, oversampling
  - Task 2: Two-phase T4 trainer config, schema check, disconnect --resume state machine, --dry-run
  - Task 3: Candidate-aware evaluate_module_a.py, Pareto + healthy-panel floor gate, atomic rollback
  - Task 4: Colab archive packaging, verify_drive.py, run_experiment.py routing, notebook JSON/syntax
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "module_a", ROOT / "colab" / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# =============================================================================
# TASK 1: SPDD-3K Manifests, Nested Zip Extraction & Hybrid Dataset Builder
# =============================================================================


def test_remap_spdd3k_boxes_to_7cls() -> None:
    import prepare_spdd3k_dataset as prep

    raw_boxes = [
        (0, 0.25, 0.25, 0.05, 0.05),  # bird_drop inside panel A
        (1, 0.75, 0.25, 0.10, 0.10),  # cracked inside panel B
        (2, 0.75, 0.75, 0.12, 0.12),  # dusty inside panel C
        (3, 0.25, 0.25, 0.30, 0.30),  # panel A (has defect -> dropped)
        (3, 0.75, 0.25, 0.30, 0.30),  # panel B (has defect -> dropped)
        (3, 0.25, 0.75, 0.30, 0.30),  # panel D (clean -> class 4 Non Defective)
    ]
    remapped = prep.remap_spdd3k_boxes_to_7cls(raw_boxes)
    cls_ids = [b[0] for b in remapped]
    assert cls_ids == [0, 1, 2, 4], f"Unexpected remapped classes: {remapped}"
    # Verify panel D coordinates preserved for class 4
    assert abs(remapped[-1][1] - 0.25) < 1e-6 and abs(remapped[-1][2] - 0.75) < 1e-6


def test_load_split_manifests_rejects_overlap() -> None:
    import prepare_spdd3k_dataset as prep

    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td)
        (mdir / "train_manifest.txt").write_text("100\n101\n102\n", encoding="utf-8")
        (mdir / "val_manifest.txt").write_text("102\n200\n", encoding="utf-8")
        (mdir / "test_manifest.txt").write_text("300\n", encoding="utf-8")
        try:
            prep.load_split_manifests(mdir)
            raise AssertionError("Expected ValueError on overlapping train/val stem")
        except ValueError as exc:
            assert "overlap" in str(exc).lower()


def test_extract_mendeley_nested_zip_and_missing_stem() -> None:
    import prepare_spdd3k_dataset as prep

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        img = np.full((80, 80, 3), 128, dtype=np.uint8)
        ok, jpg_bytes = cv2.imencode(".jpg", img)
        assert ok
        ok2, png_bytes = cv2.imencode(".png", img)
        assert ok2

        inner_zip = tmp / "datasets.zip"
        with zipfile.ZipFile(inner_zip, "w") as zf:
            zf.writestr("datasets/train/images/s1.jpg", jpg_bytes.tobytes())
            zf.writestr("datasets/train/labels/s1.txt", "3 0.5 0.5 0.6 0.6\n")
            zf.writestr("datasets/val/images/s2.png", png_bytes.tobytes())
            zf.writestr("datasets/val/labels/s2.txt", "2 0.5 0.5 0.4 0.4\n")
            zf.writestr("datasets/test/images/s3.jpg", jpg_bytes.tobytes())
            zf.writestr("datasets/test/labels/s3.txt", "1 0.5 0.5 0.4 0.4\n")

        outer_zip = tmp / "mendeley_outer.zip"
        with zipfile.ZipFile(outer_zip, "w") as zf:
            zf.write(inner_zip, "Solar panel anomaly dataset/datasets.zip")

        raw_dir = tmp / "raw"
        extracted_root = prep.extract_mendeley_archive(outer_zip, raw_dir)
        assert extracted_root.is_dir()

        mdir = tmp / "manifests"
        mdir.mkdir()
        (mdir / "train_manifest.txt").write_text("s1\nmissing_stem\n", encoding="utf-8")
        (mdir / "val_manifest.txt").write_text("s2\n", encoding="utf-8")
        (mdir / "test_manifest.txt").write_text("s3\n", encoding="utf-8")

        try:
            prep.prepare_hybrid_spdd3k_dataset(
                raw_dir=extracted_root,
                output_dir=tmp / "out_fail",
                manifests_dir=mdir,
                allow_missing=False,
            )
            raise AssertionError("Expected error when manifest stem is missing")
        except (FileNotFoundError, ValueError) as exc:
            assert "missing" in str(exc).lower()


def test_extract_panel_crop_samples_clamping_and_padding() -> None:
    import prepare_spdd3k_dataset as prep

    img = np.zeros((200, 200, 3), dtype=np.uint8)
    raw_boxes = [
        # Panel 0: centered at (0.5, 0.5), size (0.4, 0.4) -> 80x80 px
        (3, 0.50, 0.50, 0.40, 0.40),
        # Defect overflowing right edge of padded crop (center inside panel)
        (1, 0.65, 0.50, 0.30, 0.20),
        # Tiny 1px sliver defect (center inside panel, must be dropped < 2px)
        (0, 0.45, 0.45, 0.004, 0.004),
        # Panel 1: clean panel at (0.15, 0.15), size (0.20, 0.20) -> 40x40 px
        (3, 0.15, 0.15, 0.20, 0.20),
        # Panel 2: tiny panel (< 24px -> must be skipped)
        (3, 0.90, 0.90, 0.05, 0.05),
    ]
    samples = prep.extract_panel_crop_samples(
        img, raw_boxes, stem="frame1", rng=random.Random(42), pad_range=(0.06, 0.12), min_crop_px=24, min_box_px=2
    )
    assert len(samples) == 2, f"Expected 2 valid panel crops (skipping tiny panel), got {len(samples)}"

    # Crop 0 has only the surviving clamped cracked defect (class 1), tiny sliver dropped
    name0, crop0, boxes0 = samples[0]
    assert name0 == "frame1__panel_0"
    assert min(crop0.shape[:2]) >= 80
    assert len(boxes0) == 1 and boxes0[0][0] == 1, f"Unexpected crop0 boxes: {boxes0}"
    _, cx, cy, bw, bh = boxes0[0]
    assert 0.0 <= cx - 0.5 * bw <= 1.0 and 0.0 <= cx + 0.5 * bw <= 1.0
    assert 0.0 <= cy - 0.5 * bh <= 1.0 and 0.0 <= cy + 0.5 * bh <= 1.0
    assert bw > 0.0 and bh > 0.0

    # Crop 1 is a clean panel -> single class 4 (Non Defective) box
    name1, crop1, boxes1 = samples[1]
    assert name1 == "frame1__panel_1"
    assert len(boxes1) == 1 and boxes1[0][0] == 4, f"Expected clean panel class 4, got {boxes1}"


def test_prepare_hybrid_spdd3k_dataset_zero_leakage_and_oversampling() -> None:
    import prepare_spdd3k_dataset as prep

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        raw = tmp / "raw_ds"
        for sub in ("train", "val", "test"):
            (raw / sub / "images").mkdir(parents=True)
            (raw / sub / "labels").mkdir(parents=True)

        img = np.full((120, 120, 3), 200, dtype=np.uint8)
        samples = {
            "train": {
                "t_clean": "3 0.5 0.5 0.5 0.5\n",
                "t_bird": "3 0.5 0.5 0.5 0.5\n0 0.5 0.5 0.1 0.1\n",
                "t_dusty": "3 0.5 0.5 0.5 0.5\n2 0.5 0.5 0.3 0.3\n",
                "t_crack": "1 0.5 0.5 0.3 0.3\n",
            },
            "val": {"v1": "3 0.5 0.5 0.5 0.5\n2 0.5 0.5 0.2 0.2\n"},
            "test": {"te1": "3 0.5 0.5 0.5 0.5\n1 0.5 0.5 0.2 0.2\n"},
        }
        for split, mapping in samples.items():
            for stem, lbl in mapping.items():
                cv2.imwrite(str(raw / split / "images" / f"{stem}.jpg"), img)
                (raw / split / "labels" / f"{stem}.txt").write_text(lbl, encoding="utf-8")

        mdir = tmp / "manifests"
        mdir.mkdir()
        (mdir / "train_manifest.txt").write_text("\n".join(samples["train"].keys()) + "\n", encoding="utf-8")
        (mdir / "val_manifest.txt").write_text("v1\n", encoding="utf-8")
        (mdir / "test_manifest.txt").write_text("te1\n", encoding="utf-8")

        out = tmp / "hybrid"
        audit = prep.prepare_hybrid_spdd3k_dataset(
            raw_dir=raw,
            output_dir=out,
            manifests_dir=mdir,
            include_panel_crops=True,
            oversample_dusty=2,
            oversample_cracked=2,
            seed=42,
        )
        assert audit["leakage_check_passed"] is True
        assert audit["splits"]["train"]["full_images"] == 4
        assert audit["splits"]["train"]["panel_crops"] == 3  # t_clean, t_bird, t_dusty had panel boxes
        assert audit["splits"]["val"]["images"] == 1
        assert audit["splits"]["test"]["images"] == 1

        # val and test must have zero panel crop files
        assert not list((out / "images" / "val").glob("*__panel_*"))
        assert not list((out / "images" / "test").glob("*__panel_*"))

        # train.txt oversamples dusty & cracked entries 2x, clean & bird_drop stay 1x
        train_lines = [ln.strip() for ln in (out / "train.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        counts = {}
        for ln in train_lines:
            stem = Path(ln).stem
            counts[stem] = counts.get(stem, 0) + 1
        assert counts["t_clean"] == 1
        assert counts["t_bird"] == 1
        assert counts["t_dusty"] == 2
        assert counts["t_dusty__panel_0"] == 2
        assert counts["t_crack"] == 2

        yaml_text = (out / "data.yaml").read_text(encoding="utf-8")
        assert "train: train.txt" in yaml_text
        for idx, name in prep.SPDD3K_7CLS_NAMES.items():
            assert f"{idx}: {name}" in yaml_text


# =============================================================================
# TASK 2: Two-Phase T4-Safe Stage-2 Trainer
# =============================================================================


def _write_valid_7cls_yaml(path: Path) -> Path:
    import prepare_spdd3k_dataset as prep

    lines = [
        f"path: {path.parent.as_posix()}",
        "train: train.txt",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    for cid, cname in prep.SPDD3K_7CLS_NAMES.items():
        lines.append(f"  {cid}: {cname}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_validate_stage2_schema_rejects_mismatch() -> None:
    import prepare_spdd3k_dataset as prep
    import train_stage2_defect as tr

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        dummy_w = tmp / "weights.pt"
        dummy_w.write_bytes(b"pt")
        good_yaml = _write_valid_7cls_yaml(tmp / "good.yaml")
        info = tr.validate_stage2_schema(good_yaml, dummy_w, weight_names=prep.SPDD3K_7CLS_NAMES)
        assert info["num_classes"] == 7

        bad_yaml = tmp / "bad.yaml"
        bad_yaml.write_text("path: .\ntrain: a\nval: b\nnames:\n  0: Bird Drop\n  1: Wrong\n", encoding="utf-8")
        try:
            tr.validate_stage2_schema(bad_yaml, dummy_w, weight_names=prep.SPDD3K_7CLS_NAMES)
            raise AssertionError("Expected ValueError on schema mismatch")
        except ValueError as exc:
            assert "7" in str(exc) or "mismatch" in str(exc).lower()


def test_build_phase_configs_t4_defaults() -> None:
    import train_stage2_defect as tr

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        p1, p2 = tr.build_phase_configs(
            data_yaml=tmp / "data.yaml",
            base_weights=tmp / "base.pt",
            project_dir=tmp / "exp",
        )
        assert p1["freeze"] == 10
        assert p1["epochs"] == 5
        assert abs(p1["lr0"] - 1e-3) < 1e-9
        assert p1["optimizer"] == "AdamW"
        assert p1["amp"] is True
        assert p1["cos_lr"] is True
        assert p1["imgsz"] == 640
        assert p1["save_period"] == 5

        assert p2["freeze"] == 0
        assert p2["epochs"] == 60
        assert abs(p2["lr0"] - 3e-4) < 1e-9
        assert p2["patience"] == 15
        assert abs(p2["cls"] - 1.2) < 1e-9
        assert p2["close_mosaic"] == 10
        assert p2["amp"] is True
        assert p2["save_period"] == 5


def test_resolve_resume_state_transitions() -> None:
    import train_stage2_defect as tr

    with tempfile.TemporaryDirectory() as td:
        exp = Path(td) / "exp"
        exp.mkdir()

        # 1. Fresh empty project dir -> start_phase1
        st1 = tr.resolve_resume_state(exp)
        assert st1["action"] == "start_phase1" and st1["phase"] == 1

        # 2. Interrupted during phase 1 (last.pt exists, no phase1_complete.flag)
        p1_w = exp / "phase1_warmup" / "weights"
        p1_w.mkdir(parents=True)
        (p1_w / "last.pt").write_bytes(b"p1_last")
        st2 = tr.resolve_resume_state(exp)
        assert st2["action"] == "resume_phase1" and st2["weights"] == p1_w / "last.pt"

        # 3. Phase 1 finished (best.pt + phase1_complete.flag), phase 2 not started
        (p1_w / "best.pt").write_bytes(b"p1_best")
        (exp / "phase1_complete.flag").write_text("ok\n", encoding="utf-8")
        st3 = tr.resolve_resume_state(exp)
        assert st3["action"] == "start_phase2" and st3["weights"] == p1_w / "best.pt"

        # 4. Phase 2 interrupted mid-run (phase2 last.pt exists, no phase2_complete.flag)
        p2_w = exp / "phase2_finetune" / "weights"
        p2_w.mkdir(parents=True)
        (p2_w / "last.pt").write_bytes(b"p2_last")
        (p2_w / "best.pt").write_bytes(b"p2_best_partial")
        st4 = tr.resolve_resume_state(exp)
        assert st4["action"] == "resume_phase2" and st4["weights"] == p2_w / "last.pt"

        # 5. Phase 2 complete + exported candidate exists
        (exp / "phase2_complete.flag").write_text("ok\n", encoding="utf-8")
        (exp / "exported").mkdir(parents=True)
        (exp / "exported" / "solar_defect_candidate.pt").write_bytes(b"final")
        st5 = tr.resolve_resume_state(exp)
        assert st5["action"] == "complete"


def test_run_two_phase_training_dry_run_and_mocked_export() -> None:
    import prepare_spdd3k_dataset as prep
    import train_stage2_defect as tr

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        data_yaml = _write_valid_7cls_yaml(tmp / "data.yaml")
        base_w = tmp / "solar_defect_model_best.pt"
        base_w.write_bytes(b"base")
        exp = tmp / "exp"

        calls = []

        class FakeYOLO:
            def __init__(self, w_path: Path):
                self.w_path = Path(w_path)
                self.names = dict(prep.SPDD3K_7CLS_NAMES)

            def train(self, **kwargs):
                calls.append((self.w_path.name, kwargs))
                out_w = Path(kwargs["project"]) / kwargs["name"] / "weights"
                out_w.mkdir(parents=True, exist_ok=True)
                (out_w / "last.pt").write_bytes(f"last_{kwargs['name']}".encode("utf-8"))
                (out_w / "best.pt").write_bytes(f"best_{kwargs['name']}".encode("utf-8"))
                return {"ok": True}

        dry_res = tr.run_two_phase_training(
            data_yaml=data_yaml,
            base_weights=base_w,
            project_dir=exp,
            dry_run=True,
            trainer_factory=FakeYOLO,
        )
        assert dry_res["dry_run"] is True
        assert len(calls) == 0

        res = tr.run_two_phase_training(
            data_yaml=data_yaml,
            base_weights=base_w,
            project_dir=exp,
            resume=True,
            dry_run=False,
            trainer_factory=FakeYOLO,
        )
        assert len(calls) == 2
        assert calls[0][1]["name"] == "phase1_warmup" and calls[0][1]["freeze"] == 10
        assert calls[1][1]["name"] == "phase2_finetune" and calls[1][1]["freeze"] == 0
        cand = exp / "exported" / "solar_defect_candidate.pt"
        meta = exp / "exported" / "train_metadata.json"
        assert cand.is_file() and cand.read_bytes() == b"best_phase2_finetune"
        assert meta.is_file()
        meta_json = json.loads(meta.read_text(encoding="utf-8"))
        assert meta_json["schema"]["num_classes"] == 7
        assert res["candidate_weights"] == str(cand)


# =============================================================================
# TASK 3: Candidate-Aware Evaluation & Strict Pareto Promotion Gate
# =============================================================================


def _make_mock_metrics(
    *,
    binary_fault_f1: float,
    binary_fault_precision: float,
    dirty_f1: float,
    damaged_f1: float,
    normal_recall: float,
    selective_3class_accuracy: float,
    ece_after: float,
) -> dict:
    return {
        "labeled_dataset_validation": {
            "stage2_defect": {
                "operational_calibration_and_holdout": {
                    "test_holdout_metrics": {
                        "binary_fault_f1": binary_fault_f1,
                        "binary_fault_precision": binary_fault_precision,
                        "selective_3class_accuracy": selective_3class_accuracy,
                        "ece_after": ece_after,
                        "per_class_metrics": {
                            "Normal": {"recall": normal_recall, "f1": 0.40},
                            "Dirty or soiled": {"recall": 0.50, "f1": dirty_f1},
                            "Damaged": {"recall": 0.35, "f1": damaged_f1},
                        },
                    }
                }
            }
        }
    }


def test_evaluate_pareto_gate_passes_strict_improvement() -> None:
    import promote_candidate as pc

    base = _make_mock_metrics(
        binary_fault_f1=0.5602,
        binary_fault_precision=0.9386,
        dirty_f1=0.4818,
        damaged_f1=0.4304,
        normal_recall=0.80,
        selective_3class_accuracy=0.4803,
        ece_after=0.2263,
    )
    cand = _make_mock_metrics(
        binary_fault_f1=0.70,
        binary_fault_precision=0.92,
        dirty_f1=0.65,
        damaged_f1=0.45,
        normal_recall=0.75,
        selective_3class_accuracy=0.62,
        ece_after=0.14,
    )
    res = pc.evaluate_pareto_gate(base, cand)
    assert res["passed"] is True, res
    assert res["failed_checks"] == []


def test_evaluate_pareto_gate_rejects_always_dirty_degenerate() -> None:
    import promote_candidate as pc

    base = _make_mock_metrics(
        binary_fault_f1=0.5602,
        binary_fault_precision=0.9386,
        dirty_f1=0.4818,
        damaged_f1=0.4304,
        normal_recall=0.80,
        selective_3class_accuracy=0.4803,
        ece_after=0.2263,
    )
    # Degenerate "always-dirty" model: passes old 4 checks, fails Normal recall floor
    always_dirty = _make_mock_metrics(
        binary_fault_f1=0.9306,
        binary_fault_precision=0.89,
        dirty_f1=0.8330,
        damaged_f1=0.4557,
        normal_recall=0.0,
        selective_3class_accuracy=0.70,
        ece_after=0.12,
    )
    res1 = pc.evaluate_pareto_gate(base, always_dirty)
    assert res1["passed"] is False, res1
    assert "normal_recall" in res1["failed_checks"]

    # Low precision model: passes normal recall, fails binary_fault_precision floor
    low_prec = _make_mock_metrics(
        binary_fault_f1=0.75,
        binary_fault_precision=0.85,
        dirty_f1=0.68,
        damaged_f1=0.45,
        normal_recall=0.70,
        selective_3class_accuracy=0.60,
        ece_after=0.15,
    )
    res2 = pc.evaluate_pareto_gate(base, low_prec)
    assert res2["passed"] is False, res2
    assert "binary_fault_precision" in res2["failed_checks"]


def test_evaluate_pareto_gate_rejects_damaged_regression_and_ece_spike() -> None:
    import promote_candidate as pc

    base = _make_mock_metrics(
        binary_fault_f1=0.5602,
        binary_fault_precision=0.9386,
        dirty_f1=0.4818,
        damaged_f1=0.4304,
        normal_recall=0.80,
        selective_3class_accuracy=0.4803,
        ece_after=0.2263,
    )
    bad = _make_mock_metrics(
        binary_fault_f1=0.65,
        binary_fault_precision=0.91,
        dirty_f1=0.60,
        damaged_f1=0.40,  # drop 0.0304 > 0.02
        normal_recall=0.75,
        selective_3class_accuracy=0.55,
        ece_after=0.25,  # > 0.2263
    )
    res = pc.evaluate_pareto_gate(base, bad)
    assert res["passed"] is False
    assert "damaged_f1" in res["failed_checks"]
    assert "ece_after" in res["failed_checks"]


def test_promote_candidate_dry_run_never_touches_production() -> None:
    import prepare_spdd3k_dataset as prep
    import promote_candidate as pc

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        prod_w = tmp / "solar_defect_model_best.pt"
        prod_m = tmp / "models" / "module_a_metrics.json"
        prod_c = tmp / "models" / "calibration.json"
        prod_m.parent.mkdir(parents=True)
        prod_w.write_bytes(b"OLD_WEIGHTS")
        base_m = _make_mock_metrics(
            binary_fault_f1=0.5602,
            binary_fault_precision=0.9386,
            dirty_f1=0.4818,
            damaged_f1=0.4304,
            normal_recall=0.80,
            selective_3class_accuracy=0.4803,
            ece_after=0.2263,
        )
        prod_m.write_text(json.dumps(base_m), encoding="utf-8")
        prod_c.write_text('{"temperature": 12.0}', encoding="utf-8")

        cand_w = tmp / "cand" / "solar_defect_candidate.pt"
        cand_w.parent.mkdir()
        cand_w.write_bytes(b"NEW_WEIGHTS")

        good_cand_m = _make_mock_metrics(
            binary_fault_f1=0.72,
            binary_fault_precision=0.93,
            dirty_f1=0.66,
            damaged_f1=0.46,
            normal_recall=0.78,
            selective_3class_accuracy=0.64,
            ece_after=0.12,
        )

        def fake_eval(**kwargs):
            Path(kwargs["metrics_out"]).write_text(json.dumps(good_cand_m), encoding="utf-8")
            Path(kwargs["calibration_out"]).write_text('{"temperature": 2.0}', encoding="utf-8")
            return good_cand_m

        def fake_inspector(p: Path):
            return {"exists": True, "num_classes": 7, "names": dict(prep.SPDD3K_7CLS_NAMES), "size_mb": 5.4}

        out = pc.promote_candidate(
            candidate_weights=cand_w,
            baseline_metrics_path=prod_m,
            production_weights_path=prod_w,
            production_calibration_path=prod_c,
            apply=False,
            eval_fn=fake_eval,
            inspector=fake_inspector,
        )
        assert out["gate"]["passed"] is True
        assert out["promoted"] is False
        assert prod_w.read_bytes() == b"OLD_WEIGHTS"
        assert (cand_w.parent / "promotion_report.json").is_file()


def test_promote_candidate_apply_rolls_back_on_verification_failure() -> None:
    import prepare_spdd3k_dataset as prep
    import promote_candidate as pc

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        prod_w = tmp / "solar_defect_model_best.pt"
        prod_m = tmp / "models" / "module_a_metrics.json"
        prod_c = tmp / "models" / "calibration.json"
        prod_m.parent.mkdir(parents=True)
        prod_w.write_bytes(b"OLD_WEIGHTS")
        base_m = _make_mock_metrics(
            binary_fault_f1=0.5602,
            binary_fault_precision=0.9386,
            dirty_f1=0.4818,
            damaged_f1=0.4304,
            normal_recall=0.80,
            selective_3class_accuracy=0.4803,
            ece_after=0.2263,
        )
        old_metrics_text = json.dumps(base_m)
        old_cal_text = '{"temperature": 12.0}'
        prod_m.write_text(old_metrics_text, encoding="utf-8")
        prod_c.write_text(old_cal_text, encoding="utf-8")

        cand_w = tmp / "cand" / "solar_defect_candidate.pt"
        cand_w.parent.mkdir()
        cand_w.write_bytes(b"NEW_WEIGHTS")

        good_cand_m = _make_mock_metrics(
            binary_fault_f1=0.72,
            binary_fault_precision=0.93,
            dirty_f1=0.66,
            damaged_f1=0.46,
            normal_recall=0.78,
            selective_3class_accuracy=0.64,
            ece_after=0.12,
        )

        def fake_eval(**kwargs):
            Path(kwargs["metrics_out"]).write_text(json.dumps(good_cand_m), encoding="utf-8")
            Path(kwargs["calibration_out"]).write_text('{"temperature": 2.0}', encoding="utf-8")
            return good_cand_m

        def fake_inspector(p: Path):
            return {"exists": True, "num_classes": 7, "names": dict(prep.SPDD3K_7CLS_NAMES), "size_mb": 5.4}

        def failing_verify():
            return (1, "Simulated reliability regression")

        out = pc.promote_candidate(
            candidate_weights=cand_w,
            baseline_metrics_path=prod_m,
            production_weights_path=prod_w,
            production_calibration_path=prod_c,
            apply=True,
            eval_fn=fake_eval,
            verify_fn=failing_verify,
            inspector=fake_inspector,
        )
        assert out["promoted"] is False
        assert out["rolled_back"] is True
        assert prod_w.read_bytes() == b"OLD_WEIGHTS"
        assert prod_m.read_text(encoding="utf-8") == old_metrics_text
        assert prod_c.read_text(encoding="utf-8") == old_cal_text
        backups = list((tmp / "models").glob("backup_*"))
        assert len(backups) == 1 and (backups[0] / "solar_defect_model_best.pt").read_bytes() == b"OLD_WEIGHTS"


def test_evaluate_module_a_cli_accepts_defect_weights_and_skip_stage1() -> None:
    import inspect
    import evaluate_module_a as eval_a

    sig = inspect.signature(eval_a.run_evaluation)
    assert "defect_weights" in sig.parameters, f"Missing defect_weights param: {sig}"
    assert "skip_stage1" in sig.parameters, f"Missing skip_stage1 param: {sig}"


# =============================================================================
# TASK 4: Thin Colab Packaging, Harness Routing & Free T4 Notebook
# =============================================================================


def test_build_colab_archive_includes_manifests_and_excludes_heavy_data() -> None:
    import build_colab_archive as bca

    with tempfile.TemporaryDirectory() as td:
        summary = bca.build_archive(ROOT, Path(td) / "test.zip", dry_run=True)
        included = set(summary["included_files"])
        excluded = set(summary["excluded_files"])
        for expected in (
            "module_a/manifests/spdd3k/train_manifest.txt",
            "module_a/manifests/spdd3k/val_manifest.txt",
            "module_a/manifests/spdd3k/test_manifest.txt",
            "module_a/solar_defect_model_best.pt",
            "module_a/prepare_spdd3k_dataset.py",
            "module_a/train_stage2_defect.py",
        ):
            assert expected in included, f"Missing from Colab archive: {expected}"
        assert not any(p.startswith("module_a/validation_data/") for p in included)
        assert "module_c/models/depth_anything_v2_vits.pth" in excluded


def test_run_experiment_routes_module_a_train() -> None:
    import run_experiment as rexp

    cmd = rexp.build_module_command("A", "train", data_yaml="/tmp/data.yaml", project_dir="/tmp/exp")
    joined = " ".join(cmd)
    assert "train_stage2_defect.py" in joined, cmd
    assert "--data-yaml" in cmd and "/tmp/data.yaml" in cmd
    assert "--project-dir" in cmd and "/tmp/exp" in cmd
    assert "--resume" in cmd


def test_verify_drive_includes_datasets_folder() -> None:
    src = (ROOT / "colab" / "scripts" / "verify_drive.py").read_text(encoding="utf-8")
    for folder in ('"datasets"', '"experiments"', '"models"', '"logs"', '"exports"'):
        assert folder in src, f"verify_drive.py missing {folder}"


def test_colab_notebook_schema_and_python_syntax() -> None:
    import ast

    nb_path = ROOT / "colab" / "notebooks" / "train_module_a_stage2.ipynb"
    assert nb_path.is_file(), f"Notebook missing: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells") or []
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 6, f"Expected >= 6 code cells, got {len(code_cells)}"

    full_source = "\n".join("".join(c.get("source") or []) for c in cells)
    for token in (
        "nvidia-smi",
        "drive.mount",
        "SYNC_MODE",
        "ultralytics>=8.4.0",
        "prepare_spdd3k_dataset.py",
        "train_stage2_defect.py",
        "--resume",
        "promote_candidate.py",
    ):
        assert token in full_source, f"Notebook missing required workflow token: {token}"

    for idx, cell in enumerate(code_cells):
        src_lines = "".join(cell.get("source") or []).splitlines()
        py_only = "\n".join(ln for ln in src_lines if not ln.lstrip().startswith(("!", "%")))
        ast.parse(py_only, filename=f"cell_{idx}.py")


# =============================================================================
# FINAL REVIEW FIX PASS: TDD Regression Tests for 3 Critical + 6 Important Findings
# =============================================================================


def test_review_c1_zipslip_prefix_bypass_rejected() -> None:
    import prepare_spdd3k_dataset as prep

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        bad_zip = tmp / "evil.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            # Sibling prefix attack: dest is .../raw/_outer, member targets .../raw/_outer_evil/pwn.txt
            zf.writestr("../_outer_evil/pwn.txt", "evil")
        try:
            prep.extract_mendeley_archive(bad_zip, tmp / "raw")
            raise AssertionError("Expected ValueError for ZipSlip sibling-prefix traversal")
        except ValueError as exc:
            assert "unsafe" in str(exc).lower()


def test_review_c2_c3_i6_notebook_streaming_gpu_cwd_and_run_id() -> None:
    nb_path = ROOT / "colab" / "notebooks" / "train_module_a_stage2.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = ["".join(c.get("source") or []) for c in nb["cells"] if c.get("cell_type") == "code"]

    # C3: Cell 1 guards missing nvidia-smi before invoking it
    assert "which(\"nvidia-smi\")" in code_cells[0] or "FileNotFoundError" in code_cells[0]
    # I6 + C1: Cell 2 chdirs away before rmtree and validates zip members safely
    assert 'os.chdir("/content")' in code_cells[1]
    assert "is_relative_to" in code_cells[1]
    # C2 + I1: Cell 4 streams output via Popen and extracts onto local SSD (--extract-dir)
    assert "Popen" in code_cells[3] and "--extract-dir" in code_cells[3]
    # C2 + I6: Cell 5 streams output via Popen and shares RUN_ID via env var
    assert "Popen" in code_cells[4] and "SOLAR_SCOUT_RUN_ID" in code_cells[4]
    # I6: Cell 6 reads shared RUN_ID and raises if candidate export is missing
    assert "SOLAR_SCOUT_RUN_ID" in code_cells[5] and "FileNotFoundError" in code_cells[5]


def test_review_i1_i4_extract_sentinel_stale_cleanup_and_missing_label_audit() -> None:
    import prepare_spdd3k_dataset as prep

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        img = np.full((80, 80, 3), 128, dtype=np.uint8)
        ok, jpg_bytes = cv2.imencode(".jpg", img)
        assert ok

        zpath = tmp / "spdd.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr("datasets/train/images/a1.jpg", jpg_bytes.tobytes())
            # Intentionally omit a1.txt to verify missing_label_files tracking
            zf.writestr("datasets/val/images/v1.jpg", jpg_bytes.tobytes())
            zf.writestr("datasets/val/labels/v1.txt", "3 0.5 0.5 0.5 0.5\n")
            zf.writestr("datasets/test/images/t1.jpg", jpg_bytes.tobytes())
            zf.writestr("datasets/test/labels/t1.txt", "1 0.5 0.5 0.5 0.5\n")

        raw_dir = tmp / "raw"
        extracted = prep.extract_mendeley_archive(zpath, raw_dir)
        assert (raw_dir / ".extract_complete.flag").is_file()

        mdir = tmp / "manifests"
        mdir.mkdir()
        (mdir / "train_manifest.txt").write_text("a1\n", encoding="utf-8")
        (mdir / "val_manifest.txt").write_text("v1\n", encoding="utf-8")
        (mdir / "test_manifest.txt").write_text("t1\n", encoding="utf-8")

        out = tmp / "out"
        # Plant a stale file in out/images/val that must be cleaned on rebuild
        (out / "images" / "val").mkdir(parents=True)
        stale = out / "images" / "val" / "stale_old.jpg"
        stale.write_bytes(b"stale")

        audit = prep.prepare_hybrid_spdd3k_dataset(raw_dir=extracted, output_dir=out, manifests_dir=mdir)
        assert not stale.exists(), "Stale image in output_dir/images/val was not cleaned"
        assert audit["splits"]["train"]["missing_label_files"] == 1


def test_review_i2_resume_finished_checkpoint_and_p1_last_start_phase2() -> None:
    import prepare_spdd3k_dataset as prep
    import train_stage2_defect as tr

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        data_yaml = _write_valid_7cls_yaml(tmp / "data.yaml")
        base_w = tmp / "base.pt"
        base_w.write_bytes(b"base")
        exp = tmp / "exp"

        # Case A: Phase 1 finished training (last.pt exists, Ultralytics raises "is finished, nothing to resume")
        # before phase1_complete.flag was written -> must advance cleanly to Phase 2!
        p1_w = exp / "phase1_warmup" / "weights"
        p1_w.mkdir(parents=True)
        (p1_w / "last.pt").write_bytes(b"p1_last_done")
        seen_starts = []

        class FinishedResumeFakeYOLO:
            def __init__(self, w_path: Path):
                self.w_path = Path(w_path)
                self.names = dict(prep.SPDD3K_7CLS_NAMES)

            def train(self, **kwargs):
                seen_starts.append((self.w_path.name, kwargs.get("resume", False), kwargs.get("name")))
                if kwargs.get("resume") and self.w_path == p1_w / "last.pt":
                    raise AssertionError("training to 5 epochs is finished, nothing to resume.")
                out_w = Path(kwargs["project"]) / kwargs["name"] / "weights"
                out_w.mkdir(parents=True, exist_ok=True)
                (out_w / "best.pt").write_bytes(b"p2_best_after_p1_last")
                return {"ok": True}

        res = tr.run_two_phase_training(
            data_yaml=data_yaml,
            base_weights=base_w,
            project_dir=exp,
            resume=True,
            trainer_factory=FinishedResumeFakeYOLO,
        )
        assert (exp / "phase1_complete.flag").is_file()
        assert (exp / "phase2_complete.flag").is_file()
        # Verify Phase 2 started from p1_last_done (state["weights"]) rather than un-warmed base.pt
        p2_calls = [c for c in seen_starts if c[2] == "phase2_finetune"]
        assert len(p2_calls) == 1 and p2_calls[0][0] == "last.pt", f"Phase 2 ignored p1 last.pt: {seen_starts}"
        assert Path(res["candidate_weights"]).read_bytes() == b"p2_best_after_p1_last"


def test_review_i3_run_experiment_archive_and_stage2_export() -> None:
    import run_experiment as rexp

    src = (ROOT / "colab" / "scripts" / "run_experiment.py").read_text(encoding="utf-8")
    assert "solar_scout_training.zip" in src
    assert "is_relative_to" in src
    assert "solar_defect_candidate.pt" in src


def test_review_i5_promote_load_error_snapshot_isolation_and_pre_absent_rollback() -> None:
    import prepare_spdd3k_dataset as prep
    import promote_candidate as pc

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cand_w = tmp / "cand" / "solar_defect_candidate.pt"
        cand_w.parent.mkdir()
        cand_w.write_bytes(b"corrupt")

        # 1. Surface load_error clearly instead of misleading schema mismatch
        try:
            pc.validate_candidate_checkpoint(
                cand_w,
                inspector=lambda p: {"exists": True, "size_mb": 5.0, "load_error": "zip header corrupt"},
            )
            raise AssertionError("Expected RuntimeError/ValueError surfacing load_error")
        except (RuntimeError, ValueError) as exc:
            assert "zip header corrupt" in str(exc).lower()

        # 2. Separate baseline snapshot from production_metrics_path + delete pre-absent files on rollback
        baseline_snap = tmp / "baseline_snapshot.json"
        prod_w = tmp / "prod" / "solar_defect_model_best.pt"
        prod_m = tmp / "prod" / "models" / "module_a_metrics.json"
        prod_c = tmp / "prod" / "models" / "calibration.json"
        prod_m.parent.mkdir(parents=True)
        prod_w.write_bytes(b"OLD_W")
        # Deliberately leave prod_c absent before --apply to verify rollback removes newly created prod_c
        base_m = _make_mock_metrics(
            binary_fault_f1=0.5602,
            binary_fault_precision=0.9386,
            dirty_f1=0.4818,
            damaged_f1=0.4304,
            normal_recall=0.80,
            selective_3class_accuracy=0.4803,
            ece_after=0.2263,
        )
        snap_text = json.dumps(base_m)
        baseline_snap.write_text(snap_text, encoding="utf-8")
        prod_m.write_text(snap_text, encoding="utf-8")

        good_m = _make_mock_metrics(
            binary_fault_f1=0.72,
            binary_fault_precision=0.93,
            dirty_f1=0.66,
            damaged_f1=0.46,
            normal_recall=0.78,
            selective_3class_accuracy=0.64,
            ece_after=0.12,
        )

        def fake_eval(**kwargs):
            Path(kwargs["metrics_out"]).write_text(json.dumps(good_m), encoding="utf-8")
            Path(kwargs["calibration_out"]).write_text('{"temperature": 2.0}', encoding="utf-8")
            return good_m

        out = pc.promote_candidate(
            candidate_weights=cand_w,
            baseline_metrics_path=baseline_snap,
            production_metrics_path=prod_m,
            production_weights_path=prod_w,
            production_calibration_path=prod_c,
            apply=True,
            eval_fn=fake_eval,
            verify_fn=lambda: (1, "boom"),
            inspector=lambda p: {"exists": True, "num_classes": 7, "names": dict(prep.SPDD3K_7CLS_NAMES), "size_mb": 5.4},
        )
        assert out["rolled_back"] is True
        assert baseline_snap.read_text(encoding="utf-8") == snap_text, "Custom baseline snapshot was overwritten!"
        assert not prod_c.exists(), "Rollback failed to remove newly created pre-absent calibration file!"


def test_mendeley_api_url_uses_folder_id_root_and_handles_error_payload() -> None:
    import prepare_spdd3k_dataset as prep

    urls = prep.mendeley_api_candidates("8x7wjsr94v", version=1)
    assert any("folder_id=root" in u and "version=1" in u for u in urls), urls
    assert any(u.endswith("/datasets/8x7wjsr94v") for u in urls), urls

    # Extract download URL from real Mendeley dataset response shape
    sample_resp = {
        "id": "8x7wjsr94v",
        "files": [
            {
                "filename": "datasets.zip",
                "content_details": {
                    "size": 1196008019,
                    "download_url": "https://data.mendeley.com/public-files/datasets/8x7wjsr94v/files/abc/file_downloaded",
                },
            }
        ],
    }
    entry = prep.parse_mendeley_zip_entry(sample_resp, default_name="fallback.zip")
    assert entry is not None and entry[0] == "datasets.zip" and "file_downloaded" in entry[1]

    # Error payload like {"error": 400} must return None cleanly (so fallback URL is tried)
    assert prep.parse_mendeley_zip_entry({"error": 400}, default_name="fallback.zip") is None


def run_all() -> int:
    tests = [
        test_remap_spdd3k_boxes_to_7cls,
        test_load_split_manifests_rejects_overlap,
        test_extract_mendeley_nested_zip_and_missing_stem,
        test_extract_panel_crop_samples_clamping_and_padding,
        test_prepare_hybrid_spdd3k_dataset_zero_leakage_and_oversampling,
        test_validate_stage2_schema_rejects_mismatch,
        test_build_phase_configs_t4_defaults,
        test_resolve_resume_state_transitions,
        test_run_two_phase_training_dry_run_and_mocked_export,
        test_evaluate_pareto_gate_passes_strict_improvement,
        test_evaluate_pareto_gate_rejects_always_dirty_degenerate,
        test_evaluate_pareto_gate_rejects_damaged_regression_and_ece_spike,
        test_promote_candidate_dry_run_never_touches_production,
        test_promote_candidate_apply_rolls_back_on_verification_failure,
        test_evaluate_module_a_cli_accepts_defect_weights_and_skip_stage1,
        test_build_colab_archive_includes_manifests_and_excludes_heavy_data,
        test_run_experiment_routes_module_a_train,
        test_verify_drive_includes_datasets_folder,
        test_colab_notebook_schema_and_python_syntax,
        test_review_c1_zipslip_prefix_bypass_rejected,
        test_review_c2_c3_i6_notebook_streaming_gpu_cwd_and_run_id,
        test_review_i1_i4_extract_sentinel_stale_cleanup_and_missing_label_audit,
        test_review_i2_resume_finished_checkpoint_and_p1_last_start_phase2,
        test_review_i3_run_experiment_archive_and_stage2_export,
        test_review_i5_promote_load_error_snapshot_isolation_and_pre_absent_rollback,
        test_mendeley_api_url_uses_folder_id_root_and_handles_error_payload,
    ]
    for idx, fn in enumerate(tests, 1):
        print(f"[{idx}/{len(tests)}] {fn.__name__}...")
        fn()
        print("       PASS")
    print(f"\nALL_{len(tests)}_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
