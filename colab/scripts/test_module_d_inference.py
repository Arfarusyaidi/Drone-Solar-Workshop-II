import sys
import math
import joblib
from pathlib import Path

ROOT = Path("/content/solar_scout_workspace/project")
EXPERIMENT = Path(
    "/content/drive/MyDrive/SolarScoutAI/experiments/module_d/20261224_053936"
)

sys.path.insert(0, str(ROOT))

from module_d import plant_ml_engine as engine

print("=== LOAD EXPERIMENTAL BUNDLE ===")
bundle = joblib.load(EXPERIMENT / "plant_ml_bundle.joblib")

assert all(k in bundle for k in [
    "classifier", "regressor", "cluster_anomaly", "metrics"
])

print("Bundle loaded:", list(bundle.keys()))

print("\n=== TEST 1: INVERTER UNDERPERFORMANCE ===")
risk = engine.predict_inverter_underperf_risk(
    bundle,
    cluster="CLUSTER01",
    lag1_perf_ratio=0.95,
    lag2_perf_ratio=0.97,
    roll3_perf_ratio=0.96,
    roll7_perf_ratio=0.98,
)

print(risk)
assert 0 <= risk["risk_prob"] <= 1
assert risk["prediction"] in [0, 1]
print("Classifier inference: PASSED")

print("\n=== TEST 2: ENERGY FORECAST ===")
forecast = engine.predict_cluster_energy_kwh(
    bundle,
    cluster="CLUSTER01",
    irradiance_whm2=4200,
    irradiance_max_wm2=900,
    ambient_mean=42,
    ambient_max=50,
    pvtemp_mean=35,
    pvtemp_max=52,
    lag1_kwh=18500,
    lag2_kwh=18000,
    roll3_kwh=18200,
    roll7_kwh=16500,
    weekday=2,
)

print(forecast)
assert math.isfinite(forecast["predicted_energy_kwh"])
assert forecast["predicted_energy_kwh"] >= 0
assert forecast["pred_ci90_high_kwh"] >= forecast["pred_ci90_low_kwh"]
print("Regressor inference: PASSED")

print("\n=== TEST 3: CLUSTER ANOMALY ===")
anomaly = engine.score_cluster_profile(
    bundle,
    mean_rel_output=0.95,
    min_rel_output=0.90,
    std_rel_output=0.04,
    underperf_rate_pct=20.0,
    p10_perf_ratio=0.88,
)

print(anomaly)
assert isinstance(anomaly["is_statistical_outlier"], bool)
assert isinstance(anomaly["is_underperforming_fault"], bool)
print("Anomaly inference: PASSED")

print("\n=== TEST 4: BATCH CSV SCORING ===")
csv_candidates = list(ROOT.rglob("underperf_days.csv"))

if csv_candidates:
    import pandas as pd

    csv_path = csv_candidates[0]
    df = pd.read_csv(csv_path)

    print("Input CSV:", csv_path)
    print("Input rows:", len(df))

    scored = engine.score_uploaded_underperf_csv(bundle, df)

    print("Scored rows:", len(scored))
    print("Output columns:", list(scored.columns))
    print(scored.head(5).to_string(index=False))

    assert "Predicted_Risk_%" in scored.columns
    assert "Priority" in scored.columns
    assert scored["Predicted_Risk_%"].between(0, 100).all()

    print("Batch CSV inference: PASSED")
else:
    print("Batch CSV test skipped: underperf_days.csv not found.")

print("\n=== FINAL RESULT ===")
print("Module D experimental bundle inference tests completed.")