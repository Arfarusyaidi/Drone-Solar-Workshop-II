from pathlib import Path
import json

base = Path("/content/drive/MyDrive/SolarScoutAI")
folder = base / "experiments/module_c/20261224_053327"

metrics_file = folder / "module_c_metrics.json"
if not metrics_file.is_file():
    raise FileNotFoundError(metrics_file)

data = json.loads(metrics_file.read_text(encoding="utf-8"))

for section in ["metrics", "closed_loop_safety", "runtime_verification"]:
    print(f"\n=== {section.upper()} ===")
    print(json.dumps(data.get(section, {}), indent=2))

print("\n=== SAVED MODEL ===")
model = folder / "avoidance_risk_model.json"
print("Exists:", model.is_file())
if model.is_file():
    print("Size:", round(model.stat().st_size / 1024, 2), "KB")