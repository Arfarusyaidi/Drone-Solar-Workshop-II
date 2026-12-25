from pathlib import Path
import sys
import subprocess
import importlib.metadata as metadata

project = Path("/content/solar_scout_workspace/project")
module_d = project / "module_d"
trainer = module_d / "plant_ml_engine.py"
data_dir = module_d / "data"

if not trainer.is_file():
    raise FileNotFoundError(trainer)

print("=== DEPENDENCIES ===")
for package in ["numpy", "pandas", "scikit-learn", "joblib"]:
    try:
        print(f"{package}: {metadata.version(package)}")
    except metadata.PackageNotFoundError:
        print(f"{package}: MISSING")

print("\n=== MODULE D CLI ===")
result = subprocess.run(
    [sys.executable, str(trainer), "--help"],
    cwd=str(project),
    capture_output=True,
    text=True
)
print(result.stdout)
if result.stderr:
    print(result.stderr)
print("Exit code:", result.returncode)

print("\n=== REQUIRED DATASETS ===")
required = [
    "underperf_days.csv",
    "test_predictions_all.csv",
    "daily_cluster_input.csv"
]

for filename in required:
    path = data_dir / filename
    print(f"{filename}: {'FOUND' if path.is_file() else 'MISSING'}")
    if path.is_file():
        print(f"  Size: {path.stat().st_size / 1024:.2f} KB")

print("\n=== TRAINING FUNCTION AND OUTPUT PATHS ===")
lines = trainer.read_text(encoding="utf-8").splitlines()

keywords = [
    "def train_and_save_plant_models",
    "def main",
    "add_argument",
    "bundle_path",
    "metrics_path",
    "data_dir",
    "DEFAULT_"
]

for i, line in enumerate(lines):
    if any(word.lower() in line.lower() for word in keywords):
        start = max(0, i - 2)
        end = min(len(lines), i + 5)
        print(f"\n--- Lines {start + 1}-{end} ---")
        for j in range(start, end):
            print(f"{j + 1}: {lines[j]}")