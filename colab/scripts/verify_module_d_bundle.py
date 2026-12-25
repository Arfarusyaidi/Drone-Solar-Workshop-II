from pathlib import Path
import joblib
import json

experiment = Path(
    "/content/drive/MyDrive/SolarScoutAI/experiments/module_d/20261224_053936"
)

bundle_path = experiment / "plant_ml_bundle.joblib"
metrics_path = experiment / "plant_ml_metrics.json"

print("=== LOAD MODEL BUNDLE ===")
bundle = joblib.load(bundle_path)

print("Bundle loaded successfully.")
print("Bundle type:", type(bundle).__name__)

if isinstance(bundle, dict):
    print("Bundle keys:", list(bundle.keys()))

    for key, value in bundle.items():
        print(f"{key}: {type(value).__name__}")

print("\n=== METRICS FILE ===")
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

for component in ["classifier", "regressor", "anomaly"]:
    print(f"{component}:",
          "FOUND" if component in metrics else "MISSING")

print("\n=== VERIFICATION ===")
assert isinstance(bundle, dict)
assert all(k in metrics for k in ["classifier", "regressor", "anomaly"])

print("Module D artifact loading: PASSED")