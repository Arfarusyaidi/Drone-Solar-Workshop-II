import sys
import subprocess
from pathlib import Path
import importlib.metadata as metadata

project = Path("/content/solar_scout_workspace/project")
module_b = project / "module_b"
script = module_b / "geo_verifier_model.py"

if not script.is_file():
    raise FileNotFoundError(script)

print("Python:", sys.version)

for package in ["numpy", "scikit-learn", "joblib"]:
    try:
        print(f"{package}: {metadata.version(package)}")
    except metadata.PackageNotFoundError:
        print(f"{package}: MISSING")

print("\nModule B CLI options:")
result = subprocess.run(
    [sys.executable, str(script), "--help"],
    cwd=str(project),
    text=True,
    capture_output=True
)

print(result.stdout)
if result.stderr:
    print("STDERR:", result.stderr)

print("Help command exit code:", result.returncode)