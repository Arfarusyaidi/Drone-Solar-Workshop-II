from pathlib import Path
import ast
import inspect
import json
import joblib

ROOT = Path("/content/solar_scout_workspace/project")
EXPERIMENT = Path(
    "/content/drive/MyDrive/SolarScoutAI/experiments/module_d/20261224_053936"
)

print("=== 1. DASHBOARD REFERENCES ===")

for path in ROOT.rglob("*.py"):
    if any(x in path.parts for x in [".git", "__pycache__", ".venv", "venv"]):
        continue

    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        continue

    matches = [
        (i + 1, line.strip())
        for i, line in enumerate(lines)
        if any(term in line.lower() for term in [
            "plant_ml_bundle",
            "plant_ml_engine",
            "cluster_anomaly",
            "predict_underperformance",
            "predict_energy",
        ])
    ]

    if matches:
        print(f"\nFILE: {path.relative_to(ROOT)}")
        for number, line in matches:
            print(f"  L{number}: {line}")

print("\n=== 2. MODULE D PUBLIC FUNCTIONS ===")

engine_path = ROOT / "module_d" / "plant_ml_engine.py"

if engine_path.exists():
    source = engine_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            if isinstance(node, ast.FunctionDef):
                print("FUNCTION:", node.name)
            else:
                print("CLASS:", node.name)
else:
    print("plant_ml_engine.py NOT FOUND")

print("\n=== 3. NEW BUNDLE PIPELINES ===")

bundle = joblib.load(EXPERIMENT / "plant_ml_bundle.joblib")

for name, pipeline in bundle.items():
    print(f"\n{name}: {type(pipeline).__name__}")

    if hasattr(pipeline, "named_steps"):
        print("Pipeline steps:", list(pipeline.named_steps.keys()))

    if hasattr(pipeline, "feature_names_in_"):
        print("Input features:", list(pipeline.feature_names_in_))

print("\n=== 4. METRICS STRUCTURE ===")

metrics = json.loads(
    (EXPERIMENT / "plant_ml_metrics.json").read_text(encoding="utf-8")
)

for key, value in metrics.items():
    print(f"{key}: {type(value).__name__}")
    if isinstance(value, dict):
        print("  Keys:", list(value.keys()))

print("\nInspection completed.")