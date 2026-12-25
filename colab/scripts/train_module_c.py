from pathlib import Path
from datetime import datetime
import subprocess
import shutil
import sys
import json

project = Path("/content/solar_scout_workspace/project")
module_c = project / "module_c"
trainer = module_c / "avoidance_risk_model.py"

drive = Path("/content/drive/MyDrive/SolarScoutAI")

if not trainer.is_file():
    raise FileNotFoundError(trainer)

if not (drive / "experiments").is_dir():
    raise RuntimeError("Google Drive is not mounted.")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
experiment = drive / "experiments" / "module_c" / timestamp
model_archive = drive / "models" / "module_c"

experiment.mkdir(parents=True, exist_ok=True)
model_archive.mkdir(parents=True, exist_ok=True)

print("Starting Module C training...")
print("Training script:", trainer)

result = subprocess.run(
    [sys.executable, str(trainer), "train"],
    cwd=str(project),
    capture_output=True,
    text=True
)

log = result.stdout + "\n" + result.stderr
(experiment / "training.log").write_text(log, encoding="utf-8")

print(log)

if result.returncode != 0:
    raise RuntimeError(
        f"Module C training failed. Check {experiment / 'training.log'}"
    )

artifacts = [
    "avoidance_risk_model.json",
    "module_c_metrics.json"
]

for filename in artifacts:
    source = module_c / "models" / filename

    if not source.is_file():
        raise FileNotFoundError(f"Expected output missing: {source}")

    shutil.copy2(source, experiment / filename)
    shutil.copy2(source, model_archive / filename)

metrics = json.loads(
    (module_c / "models" / "module_c_metrics.json").read_text(
        encoding="utf-8"
    )
)

summary = {
    "module": "C",
    "experiment_id": timestamp,
    "training_status": "SUCCESS",
    "trained_at": metrics.get("trained_at"),
    "train_duration_s": metrics.get("train_duration_s"),
    "model": metrics.get("model"),
    "metrics": metrics.get("metrics"),
    "closed_loop_safety": metrics.get("closed_loop_safety"),
    "runtime_verification": metrics.get("runtime_verification")
}

(experiment / "experiment_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nMODULE C TRAINING COMPLETED")
print("Experiment:", experiment)
print("Persistent models:", model_archive)
print("Saved artifacts:")
for filename in artifacts:
    print(" -", filename)
print(" - training.log")
print(" - experiment_summary.json")