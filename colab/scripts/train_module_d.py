from pathlib import Path
from datetime import datetime
import sys
import json
import shutil
import traceback
import contextlib

project = Path("/content/solar_scout_workspace/project")
drive = Path("/content/drive/MyDrive/SolarScoutAI")

sys.path.insert(0, str(project))

from module_d.plant_ml_engine import train_and_save_plant_models

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
experiment = drive / "experiments" / "module_d" / timestamp
experiment.mkdir(parents=True, exist_ok=True)

bundle_path = experiment / "plant_ml_bundle.joblib"
metrics_path = experiment / "plant_ml_metrics.json"
log_path = experiment / "training.log"

print("=== MODULE D TRAINING ===")
print("Experiment:", experiment)
print("Existing project model will NOT be overwritten.")

try:
    with open(log_path, "w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            result = train_and_save_plant_models(
                data_dir=project / "module_d" / "data",
                bundle_path=bundle_path,
                metrics_path=metrics_path
            )

    print("\n=== TRAINING LOG ===")
    print(log_path.read_text(encoding="utf-8"))

    print("\n=== TRAINING SUMMARY ===")
    print(json.dumps(result, indent=2, default=str))

    print("\n=== ARTIFACT VERIFICATION ===")
    for path in [bundle_path, metrics_path, log_path]:
        print(
            path.name,
            "EXISTS" if path.is_file() else "MISSING",
            f"{path.stat().st_size / 1024:.2f} KB" if path.is_file() else ""
        )

    if not bundle_path.is_file() or not metrics_path.is_file():
        raise RuntimeError("Training artifacts are incomplete.")

    print("\nMODULE D TRAINING FINISHED.")

except Exception:
    print("\nMODULE D TRAINING FAILED:")
    traceback.print_exc()
    raise