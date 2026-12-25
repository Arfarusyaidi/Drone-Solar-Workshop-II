from pathlib import Path
import json

base = Path("/content/drive/MyDrive/SolarScoutAI")
folder = base / "experiments/module_b/20261224_053033"

metrics_file = folder / "module_b_metrics.json"
model_file = folder / "track_verifier_model.json"
summary_file = folder / "experiment_summary.json"

for path in [metrics_file, model_file, summary_file]:
    print(f"{path.name}: {'FOUND' if path.is_file() else 'MISSING'}")

if not metrics_file.is_file():
    raise FileNotFoundError(metrics_file)

data = json.loads(metrics_file.read_text(encoding="utf-8"))

print("\n=== TRAINING INFORMATION ===")
for key in ["trained_at", "train_duration_s", "model", "split_strategy",
            "n_train", "n_cal", "n_test"]:
    if key in data:
        print(f"{key}: {data[key]}")

print("\n=== PERFORMANCE METRICS ===")
print(json.dumps(data.get("metrics", {}), indent=2))

print("\n=== RUNTIME VERIFICATION ===")
print(json.dumps(data.get("runtime_verification", {}), indent=2))

print("\n=== MODEL SIZE ===")
if model_file.exists():
    print(f"{model_file.stat().st_size / 1024:.2f} KB")

print("\n=== GOOGLE DRIVE VERIFICATION ===")
for path in sorted((base / "models/module_b").glob("*")):
    print(path.name, f"({path.stat().st_size / 1024:.2f} KB)")