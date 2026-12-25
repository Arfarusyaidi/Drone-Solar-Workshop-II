import os
import sys
import json
import shutil
import zipfile
import subprocess
from pathlib import Path
from datetime import datetime
from typing import List, Optional

ARCHIVE_CANDIDATES = [
    Path("/content/drive/MyDrive/SolarScoutAI/solar_scout_training.zip"),
    Path("/content/solar_scout_training.zip"),
    Path("/content/solar_scout_project.zip"),
]
WORKSPACE = Path("/content/solar_scout_workspace")
PROJECT = WORKSPACE / "project"
DRIVE = Path("/content/drive/MyDrive/SolarScoutAI")

MODULE = os.getenv("MODULE", "").upper()
TASK = os.getenv("TASK", "train").lower()


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.infolist():
            target = (dest_resolved / member.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe zip member path detected: {member.filename}")
            archive.extract(member, dest_resolved)


def prepare_project():
    if not PROJECT.exists():
        archive_path = next((p for p in ARCHIVE_CANDIDATES if p.is_file()), None)
        if archive_path is None:
            raise FileNotFoundError(
                f"Project archive not found in any of: {[str(p) for p in ARCHIVE_CANDIDATES]}"
            )
        _safe_extract_zip(archive_path, PROJECT)

    required = ["module_a", "module_b", "module_c", "module_d"]
    missing = [name for name in required if not (PROJECT / name).is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing project folders: {missing}")


def build_module_command(
    module: str,
    task: str,
    *,
    data_yaml: Optional[str] = None,
    project_dir: Optional[str] = None,
) -> List[str]:
    mod = module.upper()
    tsk = task.lower()
    if mod not in {"A", "B", "C", "D"}:
        raise ValueError("MODULE must be A, B, C or D")
    if tsk not in {"train", "evaluate"}:
        raise ValueError("TASK must be train or evaluate")

    if mod == "A" and tsk == "train":
        resolved_yaml = data_yaml or os.getenv("DATA_YAML", "/content/spdd3k_hybrid/data.yaml")
        resolved_proj = project_dir or os.getenv(
            "PROJECT_DIR",
            str(DRIVE / "experiments" / "module_a" / "stage2_default"),
        )
        return [
            sys.executable,
            "module_a/train_stage2_defect.py",
            "--data-yaml",
            str(resolved_yaml),
            "--project-dir",
            str(resolved_proj),
            "--resume",
        ]

    commands = {
        "A": [
            sys.executable,
            "module_a/evaluate_module_a.py",
        ],
        "B": [
            sys.executable,
            "module_b/geo_verifier_model.py",
            tsk,
        ],
        "C": [
            sys.executable,
            "module_c/avoidance_risk_model.py",
            tsk,
        ],
        "D": [
            sys.executable,
            "module_d/plant_ml_engine.py",
            tsk,
        ],
    }
    return commands[mod]


def save_results(module, *, stage2_project_dir: Optional[Path] = None):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    destination = DRIVE / "experiments" / f"module_{module.lower()}" / timestamp
    destination.mkdir(parents=True, exist_ok=True)

    source = PROJECT / f"module_{module.lower()}"
    copied = []

    if module.upper() == "A" and TASK == "train" and stage2_project_dir is not None:
        exp_export = Path(stage2_project_dir) / "exported"
        for fname in ("solar_defect_candidate.pt", "train_metadata.json"):
            src_f = exp_export / fname
            if src_f.is_file():
                shutil.copy2(src_f, destination / fname)
                copied.append(f"exported/{fname}")

    models = source / "models"
    if models.is_dir():
        shutil.copytree(
            models,
            destination / "models",
            dirs_exist_ok=True
        )
        copied.append("models/")

    for path in source.rglob("*.json"):
        if any(word in path.name.lower() for word in (
            "metric", "result", "calibration", "benchmark"
        )):
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            copied.append(str(path.relative_to(source)))

    (destination / "run_info.json").write_text(
        json.dumps({
            "module": module,
            "task": TASK,
            "timestamp": timestamp,
            "copied_artifacts": copied
        }, indent=2),
        encoding="utf-8"
    )

    print(f"\nSaved experiment artifacts to: {destination}")


def main():
    stage2_proj = Path(
        os.getenv("PROJECT_DIR", str(DRIVE / "experiments" / "module_a" / "stage2_default"))
    )
    cmd = build_module_command(MODULE, TASK, project_dir=str(stage2_proj))
    prepare_project()

    print(f"Project: {PROJECT}")
    print(f"Module: {MODULE}")
    print(f"Task: {TASK}")
    print(f"Command: {' '.join(cmd)}")

    subprocess.run(
        cmd,
        cwd=PROJECT,
        check=True
    )

    save_results(MODULE, stage2_project_dir=stage2_proj if MODULE == "A" and TASK == "train" else None)
    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
