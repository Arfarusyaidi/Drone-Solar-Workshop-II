#!/usr/bin/env python3
"""
train_stage2_defect.py — Disconnect-Safe Two-Phase YOLO26n Stage-2 Trainer (Free T4 / Local)
============================================================================================
Warm-starts from `module_a/solar_defect_model_best.pt` preserving the exact 7-class schema:
  - Phase 1 (Warmup):   5 epochs, frozen backbone (`freeze=10`), `AdamW`, `lr0=1e-3`, `amp=True`
  - Phase 2 (Finetune): up to 60 epochs, `freeze=0`, `AdamW`, `lr0=3e-4`, `cls=1.2`, `patience=15`,
                        `cos_lr=True`, `close_mosaic=10`, `amp=True`, `save_period=5`

Checkpoints are written directly inside `--project-dir` (e.g. Google Drive) with phase-completion
flags (`phase1_complete.flag`, `phase2_complete.flag`) so `--resume` survives Free Colab T4 disconnects.

CLI Usage:
  python module_a/train_stage2_defect.py --data-yaml /content/spdd3k_hybrid/data.yaml \
      --project-dir /content/drive/MyDrive/SolarScoutAI/experiments/module_a/run_01 --resume
  python module_a/train_stage2_defect.py --data-yaml module_a/validation_data/spdd3k_7cls/data.yaml \
      --project-dir /tmp/dryrun --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from prepare_spdd3k_dataset import SPDD3K_7CLS_NAMES  # noqa: E402

try:
    from module_a_pipeline import DEFECT_WEIGHTS
except Exception:
    DEFECT_WEIGHTS = HERE / "solar_defect_model_best.pt"


def _parse_yaml_names(data_yaml: Path) -> Dict[int, str]:
    """Extract `{int_id: class_name}` from an Ultralytics `data.yaml` file."""
    text = Path(data_yaml).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text) or {}
        raw_names = loaded.get("names")
        if isinstance(raw_names, dict):
            return {int(k): str(v) for k, v in raw_names.items()}
        if isinstance(raw_names, list):
            return {i: str(v) for i, v in enumerate(raw_names)}
    except Exception:
        pass

    # Stdlib fallback parser for simple YAML `names:` mapping blocks
    names: Dict[int, str] = {}
    in_names = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("names:"):
            in_names = True
            continue
        if in_names:
            if not line.startswith((" ", "\t")):
                break
            m = re.match(r"^(\d+)\s*:\s*(.+?)\s*$", stripped)
            if m:
                names[int(m.group(1))] = m.group(2).strip().strip("'\"")
    return names


def _inspect_weight_names(base_weights: Path, trainer_factory: Optional[Callable[[Path], Any]] = None) -> Dict[int, str]:
    """Inspect class names embedded inside the base `.pt` checkpoint."""
    if trainer_factory is not None:
        model = trainer_factory(base_weights)
    else:
        from ultralytics import YOLO

        model = YOLO(str(base_weights))
    raw = getattr(model, "names", None) or {}
    if isinstance(raw, list):
        return {i: str(v) for i, v in enumerate(raw)}
    return {int(k): str(v) for k, v in dict(raw).items()}


def validate_stage2_schema(
    data_yaml: Path,
    base_weights: Path,
    *,
    weight_names: Optional[Mapping[int, str]] = None,
    trainer_factory: Optional[Callable[[Path], Any]] = None,
) -> Dict[str, Any]:
    """Verify `data.yaml` and `base_weights` both match the exact 7-class `SPDD3K_7CLS_NAMES` schema."""
    data_yaml = Path(data_yaml)
    base_weights = Path(base_weights)
    if not data_yaml.is_file():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")
    if not base_weights.is_file():
        raise FileNotFoundError(f"Base Stage-2 weights not found: {base_weights}")

    yaml_names = _parse_yaml_names(data_yaml)
    if len(yaml_names) != 7 or yaml_names != SPDD3K_7CLS_NAMES:
        raise ValueError(
            f"data.yaml class schema mismatch (expected 7 classes {SPDD3K_7CLS_NAMES}, got {yaml_names})"
        )

    ckpt_names = (
        {int(k): str(v) for k, v in weight_names.items()}
        if weight_names is not None
        else _inspect_weight_names(base_weights, trainer_factory=trainer_factory)
    )
    if len(ckpt_names) != 7 or ckpt_names != SPDD3K_7CLS_NAMES:
        raise ValueError(
            f"Base checkpoint class schema mismatch (expected 7 classes {SPDD3K_7CLS_NAMES}, got {ckpt_names})"
        )

    return {
        "num_classes": 7,
        "names": dict(SPDD3K_7CLS_NAMES),
        "data_yaml": str(data_yaml.resolve()),
        "base_weights": str(base_weights.resolve()),
    }


def resolve_resume_state(project_dir: Path) -> Dict[str, Any]:
    """
    Determine exact resume state inside `project_dir` after a Colab T4 disconnect:
      - `complete`:      `phase2_complete.flag` + `exported/solar_defect_candidate.pt` exist
      - `resume_phase2`: `phase1_complete.flag` + `phase2_finetune/weights/last.pt` exist
      - `start_phase2`:  `phase1_complete.flag` + `phase1_warmup/weights/best.pt` exist
      - `resume_phase1`: `phase1_warmup/weights/last.pt` exists (without `phase1_complete.flag`)
      - `start_phase1`:  fresh run
    """
    project_dir = Path(project_dir)
    p1_flag = project_dir / "phase1_complete.flag"
    p2_flag = project_dir / "phase2_complete.flag"
    p1_last = project_dir / "phase1_warmup" / "weights" / "last.pt"
    p1_best = project_dir / "phase1_warmup" / "weights" / "best.pt"
    p2_last = project_dir / "phase2_finetune" / "weights" / "last.pt"
    p2_best = project_dir / "phase2_finetune" / "weights" / "best.pt"
    exported = project_dir / "exported" / "solar_defect_candidate.pt"

    if p2_flag.is_file() and exported.is_file():
        return {"action": "complete", "phase": 2, "weights": exported}
    if p2_flag.is_file() and p2_best.is_file():
        return {"action": "export_only", "phase": 2, "weights": p2_best}
    if p1_flag.is_file():
        if p2_last.is_file():
            return {"action": "resume_phase2", "phase": 2, "weights": p2_last}
        if p1_best.is_file():
            return {"action": "start_phase2", "phase": 2, "weights": p1_best}
        if p1_last.is_file():
            return {"action": "start_phase2", "phase": 2, "weights": p1_last}
    if p1_last.is_file():
        return {"action": "resume_phase1", "phase": 1, "weights": p1_last}
    return {"action": "start_phase1", "phase": 1, "weights": None}


def build_phase_configs(
    *,
    data_yaml: Path,
    base_weights: Path,
    project_dir: Path,
    warmup_epochs: int = 5,
    finetune_epochs: int = 60,
    patience: int = 15,
    imgsz: int = 640,
    batch: int = 16,
    workers: int = 2,
    save_period: int = 5,
    seed: int = 42,
    device: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build deterministic Phase 1 (frozen-backbone warmup) and Phase 2 (full fine-tune) Ultralytics configs."""
    common: Dict[str, Any] = {
        "data": str(Path(data_yaml).resolve()),
        "project": str(Path(project_dir).resolve()),
        "imgsz": int(imgsz),
        "batch": int(batch),
        "workers": int(workers),
        "optimizer": "AdamW",
        "cos_lr": True,
        "amp": True,
        "save": True,
        "save_period": int(save_period),
        "seed": int(seed),
        "exist_ok": True,
        "plots": True,
        "val": True,
    }
    if device is not None:
        common["device"] = device

    phase1_cfg = {
        **common,
        "name": "phase1_warmup",
        "epochs": int(warmup_epochs),
        "freeze": 10,
        "lr0": 1e-3,
        "lrf": 0.2,
        "weight_decay": 5e-4,
        "cls": 1.0,
        "patience": int(warmup_epochs),
        "base_weights": str(Path(base_weights).resolve()),
    }
    phase2_cfg = {
        **common,
        "name": "phase2_finetune",
        "epochs": int(finetune_epochs),
        "freeze": 0,
        "lr0": 3e-4,
        "lrf": 0.01,
        "weight_decay": 5e-4,
        "cls": 1.2,
        "patience": int(patience),
        "mosaic": 0.8,
        "close_mosaic": 10,
        "hsv_h": 0.015,
        "hsv_s": 0.5,
        "hsv_v": 0.35,
        "fliplr": 0.5,
        "flipud": 0.2,
        "degrees": 10.0,
    }
    return phase1_cfg, phase2_cfg


def _default_trainer_factory(weights: Path) -> Any:
    from ultralytics import YOLO

    return YOLO(str(weights))


def _runtime_versions() -> Dict[str, Any]:
    info: Dict[str, Any] = {"python": sys.version.split()[0]}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
    except Exception:
        info["torch"] = None
    try:
        import ultralytics

        info["ultralytics"] = ultralytics.__version__
    except Exception:
        info["ultralytics"] = None
    return info


def run_two_phase_training(
    *,
    data_yaml: Path,
    base_weights: Path = DEFECT_WEIGHTS,
    project_dir: Path,
    warmup_epochs: int = 5,
    finetune_epochs: int = 60,
    patience: int = 15,
    imgsz: int = 640,
    batch: int = 16,
    workers: int = 2,
    save_period: int = 5,
    seed: int = 42,
    device: Optional[str] = None,
    resume: bool = False,
    dry_run: bool = False,
    trainer_factory: Optional[Callable[[Path], Any]] = None,
) -> Dict[str, Any]:
    """Execute (or dry-run) the disconnect-safe two-phase Stage-2 YOLO26n fine-tune and export candidate artifacts."""
    t0 = time.perf_counter()
    data_yaml = Path(data_yaml)
    base_weights = Path(base_weights)
    project_dir = Path(project_dir)

    schema = validate_stage2_schema(data_yaml, base_weights, trainer_factory=trainer_factory)
    phase1_cfg, phase2_cfg = build_phase_configs(
        data_yaml=data_yaml,
        base_weights=base_weights,
        project_dir=project_dir,
        warmup_epochs=warmup_epochs,
        finetune_epochs=finetune_epochs,
        patience=patience,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        save_period=save_period,
        seed=seed,
        device=device,
    )
    state = resolve_resume_state(project_dir) if resume else {"action": "start_phase1", "phase": 1, "weights": None}

    if dry_run:
        return {
            "dry_run": True,
            "schema": schema,
            "resume_state": {k: (str(v) if isinstance(v, Path) else v) for k, v in state.items()},
            "phase1_config": phase1_cfg,
            "phase2_config": phase2_cfg,
            "runtime": _runtime_versions(),
        }

    project_dir.mkdir(parents=True, exist_ok=True)
    factory = trainer_factory or _default_trainer_factory

    p1_flag = project_dir / "phase1_complete.flag"
    p2_flag = project_dir / "phase2_complete.flag"
    p1_best = project_dir / "phase1_warmup" / "weights" / "best.pt"
    p2_best = project_dir / "phase2_finetune" / "weights" / "best.pt"
    exported_dir = project_dir / "exported"
    exported_weights = exported_dir / "solar_defect_candidate.pt"
    exported_meta = exported_dir / "train_metadata.json"

    action = state["action"]
    if action == "complete":
        return {
            "dry_run": False,
            "resumed_action": "complete",
            "candidate_weights": str(exported_weights),
            "metadata_path": str(exported_meta),
            "duration_s": round(time.perf_counter() - t0, 2),
        }

    def _is_finished_resume_error(exc: BaseException) -> bool:
        msg = str(exc).lower()
        return "nothing to resume" in msg or ("finished" in msg and "resume" in msg)

    # --- Phase 1: Frozen-backbone warmup ---
    if action in ("start_phase1", "resume_phase1"):
        p1_train_kwargs = {k: v for k, v in phase1_cfg.items() if k != "base_weights"}
        if action == "resume_phase1":
            model1 = factory(Path(state["weights"]))
            resume_kw: Dict[str, Any] = {"resume": True}
            if device is not None:
                resume_kw["device"] = device
            try:
                model1.train(**resume_kw)
            except AssertionError as exc:
                if not _is_finished_resume_error(exc):
                    raise
        else:
            model1 = factory(base_weights)
            model1.train(**p1_train_kwargs)
        p1_flag.write_text(f"completed_at={time.strftime('%Y-%m-%d %H:%M:%S')}\n", encoding="utf-8")
        action = "start_phase2"

    # --- Phase 2: Unfrozen fine-tuning ---
    if action in ("start_phase2", "resume_phase2"):
        if action == "resume_phase2":
            model2 = factory(Path(state["weights"]))
            resume_kw2: Dict[str, Any] = {"resume": True}
            if device is not None:
                resume_kw2["device"] = device
            try:
                model2.train(**resume_kw2)
            except AssertionError as exc:
                if not _is_finished_resume_error(exc):
                    raise
        else:
            p1_last = project_dir / "phase1_warmup" / "weights" / "last.pt"
            if p1_best.is_file():
                start_w = p1_best
            elif state.get("weights") and Path(state["weights"]).is_file():
                start_w = Path(state["weights"])
            elif p1_last.is_file():
                start_w = p1_last
            else:
                start_w = base_weights
            model2 = factory(start_w)
            model2.train(**phase2_cfg)
        p2_flag.write_text(f"completed_at={time.strftime('%Y-%m-%d %H:%M:%S')}\n", encoding="utf-8")

    # --- Export candidate checkpoint & provenance metadata ---
    src_best = p2_best if p2_best.is_file() else (project_dir / "phase2_finetune" / "weights" / "last.pt")
    if not src_best.is_file():
        raise FileNotFoundError(f"Expected trained Phase 2 checkpoint not found: {src_best}")

    exported_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_best, exported_weights)

    dataset_audit = None
    audit_candidate = data_yaml.parent / "dataset_audit.json"
    if audit_candidate.is_file():
        try:
            dataset_audit = json.loads(audit_candidate.read_text(encoding="utf-8"))
        except Exception:
            dataset_audit = None

    metadata = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration_s": round(time.perf_counter() - t0, 2),
        "schema": schema,
        "initial_resume_action": state["action"],
        "phase1_config": phase1_cfg,
        "phase2_config": phase2_cfg,
        "dataset_audit_summary": {
            "manifest_sha256_16": dataset_audit.get("manifest_sha256_16"),
            "leakage_check_passed": dataset_audit.get("leakage_check_passed"),
            "splits": dataset_audit.get("splits"),
        }
        if isinstance(dataset_audit, dict)
        else None,
        "candidate_weights": str(exported_weights),
        "candidate_size_mb": round(exported_weights.stat().st_size / (1024 * 1024), 2),
        "runtime": _runtime_versions(),
    }
    exported_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "dry_run": False,
        "resumed_action": state["action"],
        "candidate_weights": str(exported_weights),
        "metadata_path": str(exported_meta),
        "duration_s": metadata["duration_s"],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Two-phase T4-safe YOLO26n Stage-2 Defect Fine-Tuner")
    ap.add_argument("--data-yaml", required=True, help="Path to hybrid 7-class SPDD-3K data.yaml")
    ap.add_argument("--base-weights", default=str(DEFECT_WEIGHTS), help="Base 7-class solar_defect_model_best.pt")
    ap.add_argument("--project-dir", required=True, help="Experiment directory (on Drive for Colab disconnect safety)")
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--finetune-epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--save-period", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None, help="Ultralytics device (e.g. '0' on Colab T4, 'cpu' locally)")
    ap.add_argument("--resume", action="store_true", help="Resume from latest Phase 1/2 checkpoint inside --project-dir")
    ap.add_argument("--dry-run", action="store_true", help="Validate schema and print resolved Phase 1/2 configs without training")
    args = ap.parse_args(argv)

    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(os.environ.get("TEMP", "/tmp")) / "ultralytics_cfg"))
    result = run_two_phase_training(
        data_yaml=Path(args.data_yaml),
        base_weights=Path(args.base_weights),
        project_dir=Path(args.project_dir),
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        save_period=args.save_period,
        seed=args.seed,
        device=args.device,
        resume=args.resume,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
