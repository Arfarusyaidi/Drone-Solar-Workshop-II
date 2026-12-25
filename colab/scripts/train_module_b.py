from pathlib import Path
from datetime import datetime
import subprocess
import shutil
import sys
import json

project = Path("/content/solar_scout_workspace/project")
module_b = project / "module_b"
trainer = module_b / "geo_verifier_model.py"

drive = Path("/content/drive/MyDrive/SolarScoutAI")
if not (drive / "experiments").is_dir():
    raise RuntimeError("Google Drive is not mounted.")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
experiment = drive / "experiments" / "module_b" / timestamp
model_archive = drive / "models" / "module_b"

experiment.mkdir(parents=True, exist_ok=True)
model_archive.mkdir(parents=True, exist_ok=True)

print("Starting Module B training...")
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
        f"Module B training failed. See {experiment / 'training.log'}"
    )

artifacts = [
    "track_verifier_model.json",
    "module_b_metrics.json"
]

for filename in artifacts:
    source = module_b / "models" / filename

    if not source.is_file():
        raise FileNotFoundError(f"Expected output missing: {source}")

    shutil.copy2(source, experiment / filename)
    shutil.copy2(source, model_archive / filename)

metrics_path = module_b / "models" / "module_b_metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

summary = {
    "module": "B",
    "experiment_id": timestamp,
    "training_status": "SUCCESS",
    "trained_at": metrics.get("trained_at"),
    "train_duration_s": metrics.get("train_duration_s"),
    "model": metrics.get("model"),
    "metrics": metrics.get("metrics"),
    "runtime_verification": metrics.get("runtime_verification")
}

(experiment / "experiment_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nMODULE B TRAINING COMPLETED")
print("Experiment:", experiment)
print("Persistent models:", model_archive)
print("Saved artifacts:")
for filename in artifacts:
    print(" -", filename)
print(" - training.log")
print(" - experiment_summary.json")