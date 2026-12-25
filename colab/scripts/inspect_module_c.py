from pathlib import Path
import sys
import subprocess
import importlib.metadata as metadata

project = Path("/content/solar_scout_workspace/project")
module_c = project / "module_c"
trainer = module_c / "avoidance_risk_model.py"

if not trainer.is_file():
    raise FileNotFoundError(trainer)

print("=== DEPENDENCIES ===")
for package in ["numpy", "scikit-learn", "joblib"]:
    try:
        print(f"{package}: {metadata.version(package)}")
    except metadata.PackageNotFoundError:
        print(f"{package}: MISSING")

print("\n=== MODULE C CLI ===")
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

print("\n=== OUTPUT PATHS AND TRAINING FUNCTIONS ===")
lines = trainer.read_text(encoding="utf-8").splitlines()

keywords = [
    "DEFAULT_MODEL", "DEFAULT_METRICS", "MODELS_DIR",
    "def train_and_export_risk_model",
    "def main", "add_argument", "if __name__"
]

for i, line in enumerate(lines):
    if any(word.lower() in line.lower() for word in keywords):
        start = max(0, i - 2)
        end = min(len(lines), i + 6)
        print(f"\n--- Lines {start + 1}-{end} ---")
        for j in range(start, end):
            print(f"{j + 1}: {lines[j]}")