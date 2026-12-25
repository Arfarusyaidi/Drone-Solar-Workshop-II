from pathlib import Path
import pandas as pd

project = Path("/content/solar_scout_workspace/project")
data_dir = project / "module_d" / "data"
drive = Path("/content/drive/MyDrive/SolarScoutAI")

print("=== GOOGLE DRIVE ===")
print("Mounted:", drive.is_dir())

if not drive.is_dir():
    raise RuntimeError("Google Drive is not mounted. Run: colab drivemount -s 1664de")

files = [
    "underperf_days.csv",
    "test_predictions_all.csv",
    "daily_cluster_input.csv"
]

print("\n=== DATASET QUALITY CHECK ===")

for filename in files:
    path = data_dir / filename
    df = pd.read_csv(path)

    print(f"\n--- {filename} ---")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Missing cells:", int(df.isna().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))
    print("Column names:", list(df.columns))

    if "Date" in df.columns:
        dates = pd.to_datetime(df["Date"], errors="coerce")
        print("Date range:", dates.min(), "to", dates.max())
        print("Invalid dates:", int(dates.isna().sum()))

print("\n=== EXISTING MODULE D MODELS ===")
models = project / "module_d" / "models"

for filename in ["plant_ml_bundle.joblib", "plant_ml_metrics.json"]:
    path = models / filename
    print(filename, "EXISTS" if path.is_file() else "NOT FOUND")
    if path.is_file():
        print("Size:", round(path.stat().st_size / 1024, 2), "KB")

print("\nPreflight completed.")