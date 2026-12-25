import sys
import inspect
from pathlib import Path

ROOT = Path("/content/solar_scout_workspace/project")
sys.path.insert(0, str(ROOT))

from module_d import plant_ml_engine as engine

functions = [
    "load_plant_ml_bundle",
    "read_saved_metrics",
    "predict_inverter_underperf_risk",
    "predict_cluster_energy_kwh",
    "score_cluster_profile",
    "score_uploaded_underperf_csv",
]

print("=== MODULE D FUNCTION SIGNATURES ===")

for name in functions:
    fn = getattr(engine, name, None)

    if fn is None:
        print(f"\n{name}: NOT FOUND")
        continue

    print(f"\n{name}{inspect.signature(fn)}")
    print(inspect.getdoc(fn) or "No docstring")

print("\n=== LOADER AND PREDICTION IMPLEMENTATIONS ===")

for name in functions:
    fn = getattr(engine, name, None)

    if fn is None:
        continue

    print(f"\n--- {name} ---")
    try:
        print(inspect.getsource(fn))
    except Exception as exc:
        print("Could not read source:", exc)

print("\n=== DEFAULT PATHS ===")
for name in ["DEFAULT_BUNDLE_PATH", "DEFAULT_METRICS_PATH", "MODELS_DIR"]:
    if hasattr(engine, name):
        print(name, "=", getattr(engine, name))

print("\nInspection completed.")