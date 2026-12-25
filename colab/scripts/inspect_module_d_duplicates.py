from pathlib import Path
import pandas as pd
import json

project = Path("/content/solar_scout_workspace/project")
module_d = project / "module_d"

# Inspect duplicated cluster input
path = module_d / "data" / "daily_cluster_input.csv"
df = pd.read_csv(path)

print("=== DUPLICATE CLUSTER ROWS ===")
duplicates = df[df.duplicated(keep=False)]
print(duplicates.to_string(index=True))

print("\n=== DUPLICATE COUNTS ===")
print("Exact duplicate rows:", int(df.duplicated().sum()))
print("Unique rows:", len(df.drop_duplicates()))

# Inspect existing metrics
metrics_path = module_d / "models" / "plant_ml_metrics.json"

print("\n=== EXISTING MODEL METRICS ===")
if metrics_path.exists():
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        print(json.dumps(metrics, indent=2, default=str))
    except Exception as e:
        print("Could not read metrics:", repr(e))
else:
    print("No existing metrics file.")

# Inspect how the cluster input is used
source = (module_d / "plant_ml_engine.py").read_text(encoding="utf-8").splitlines()

print("\n=== CLUSTER INPUT USAGE ===")
for i, line in enumerate(source):
    if "daily_cluster_input" in line or "cluster_df" in line.lower():
        start = max(0, i - 3)
        end = min(len(source), i + 5)
        print(f"\nLines {start + 1}-{end}:")
        for j in range(start, end):
            print(f"{j + 1}: {source[j]}")