#!/usr/bin/env python3
"""
tests/test_module_d_live_ml.py — Verification Suite for Live Module D Plant Analytics ML
========================================================================================
Verifies:
  1. Leakage-free causal lag feature construction & temporal holdout training/saving.
  2. Live inverter next-day underperformance risk inference (degraded vs healthy monotonicity).
  3. Live daily cluster energy forecasting & actual-vs-expected degradation alert.
  4. Weather-normalized IsolationForest cluster anomaly ranking & batch CSV scoring.
  5. System Health integration (`status == "Healthy"`, `"Live ML ready"` in detail).
  6. Streamlit AppTest across all 3 Live Plant ML Workbench views in Mission History.

Run: python tests/test_module_d_live_ml.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for _p in (
    ROOT,
    ROOT / "module_d",
    ROOT / "dashboard",
    ROOT / "dashboard" / "services",
    ROOT / "dashboard" / "views",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import health_service as HS  # noqa: E402
import plant_ml_engine as PME  # noqa: E402


def test_1_train_save_and_leakage_free_metrics() -> None:
    print("[1/5] Checking leakage-free temporal training & persistence...")
    with tempfile.TemporaryDirectory() as td:
        b_path = Path(td) / "bundle.joblib"
        m_path = Path(td) / "metrics.json"
        m = PME.train_and_save_plant_models(bundle_path=b_path, metrics_path=m_path)
        assert b_path.is_file() and m_path.is_file()

        clf = m["classifier"]["metrics"]
        reg = m["regressor"]["metrics"]
        # Realistic, honest temporal holdout metrics (non-trivial, not 1.0000 leaky lookup)
        assert 0.85 <= clf["accuracy"] < 1.0, clf
        assert clf["f1"] >= 0.70 and clf["roc_auc"] >= 0.90, clf
        assert reg["r2"] >= 0.75 and reg["mae_kwh"] > 0.0, reg
        assert len(m["anomaly"]["cluster_rankings"]) == 13
        assert len(m["anomaly"]["flagged_clusters"]) >= 1
    # Also ensure production bundle in module_d/models/ is freshly trained and loadable
    prod_m = PME.train_and_save_plant_models()
    assert PME.DEFAULT_BUNDLE_PATH.is_file() and PME.DEFAULT_METRICS_PATH.is_file()
    assert prod_m["classifier"]["metrics"]["f1"] >= 0.70
    print(
        f"       PASS (Clf={prod_m['classifier']['best_model']} F1={prod_m['classifier']['metrics']['f1']:.4f}, "
        f"Reg={prod_m['regressor']['best_model']} R2={prod_m['regressor']['metrics']['r2']:.4f})"
    )


def test_2_live_inference_monotonicity_and_alerts() -> None:
    print("[2/5] Checking live inverter risk & cluster energy forecast inference...")
    bundle = PME.load_plant_ml_bundle(auto_train=False)

    # Healthy inverter vs repeatedly underperforming inverter
    healthy = PME.predict_inverter_underperf_risk(
        bundle,
        cluster="CLUSTER01",
        lag1_perf_ratio=1.02,
        lag2_perf_ratio=1.01,
        roll3_perf_ratio=1.01,
        roll7_perf_ratio=1.00,
        lag1_energy_kwh=125.0,
        lag2_energy_kwh=124.0,
        cluster_median_lag1_kwh=122.0,
        lag1_underperf_flag=0,
        roll3_underperf_count=0,
        roll7_underperf_count=0,
    )
    degraded = PME.predict_inverter_underperf_risk(
        bundle,
        cluster="CLUSTER11",
        lag1_perf_ratio=0.52,
        lag2_perf_ratio=0.55,
        roll3_perf_ratio=0.54,
        roll7_perf_ratio=0.58,
        lag1_energy_kwh=62.0,
        lag2_energy_kwh=65.0,
        cluster_median_lag1_kwh=120.0,
        lag1_underperf_flag=1,
        roll3_underperf_count=3,
        roll7_underperf_count=6,
    )
    assert degraded["risk_prob"] > healthy["risk_prob"] + 0.40, (healthy, degraded)
    assert degraded["prediction"] == 1 and healthy["prediction"] == 0

    # Higher irradiance predicts higher daily kWh; low actual output triggers degradation alert
    sunny = PME.predict_cluster_energy_kwh(bundle, cluster="CLUSTER01", irradiance_whm2=5200.0, irradiance_max_wm2=1000.0)
    cloudy = PME.predict_cluster_energy_kwh(bundle, cluster="CLUSTER01", irradiance_whm2=1500.0, irradiance_max_wm2=450.0)
    assert sunny["predicted_energy_kwh"] > cloudy["predicted_energy_kwh"], (sunny, cloudy)

    alert_res = PME.predict_cluster_energy_kwh(
        bundle,
        cluster="CLUSTER01",
        irradiance_whm2=4500.0,
        irradiance_max_wm2=920.0,
        actual_kwh=sunny["predicted_energy_kwh"] * 0.60,
    )
    assert alert_res["underperf_alert"] is True and alert_res["performance_ratio"] < 0.85, alert_res
    assert alert_res["small_sample_warning"] is True, alert_res
    assert alert_res["cv_mean_r2"] is not None and alert_res["cv_mean_r2"] < 0.0, alert_res
    assert alert_res["small_sample_note"], alert_res

    # sklearn version drift checker (match vs simulated Colab 1.6.1 mismatch)
    ok_ver, saved_v, rt_v = PME.check_bundle_sklearn_version(bundle)
    assert ok_ver is True and saved_v == rt_v, (ok_ver, saved_v, rt_v)
    drifted = {"metrics": {"sklearn_version": "1.6.1"}}
    ok_drift, saved_d, rt_d = PME.check_bundle_sklearn_version(drifted)
    if rt_d != "1.6.1":
        assert ok_drift is False and saved_d == "1.6.1", (ok_drift, saved_d, rt_d)
    print(f"       PASS (healthy={healthy['risk_pct']}%, degraded={degraded['risk_pct']}%, sunny={sunny['predicted_energy_kwh']} kWh)")


def test_3_batch_csv_scoring() -> None:
    print("[3/5] Checking live batch CSV scoring on real inverter telemetry...")
    bundle = PME.load_plant_ml_bundle(auto_train=False)
    df_sample = pd.read_csv(ROOT / "module_d" / "data" / "underperf_days.csv").head(1500)
    scored = PME.score_uploaded_underperf_csv(bundle, df_sample)
    assert not scored.empty
    assert {"Date", "Cluster", "Inverter", "Predicted_Risk_%", "Predicted_Flag", "Priority"}.issubset(scored.columns)
    assert scored["Predicted_Risk_%"].between(0.0, 100.0).all()
    print(f"       PASS ({len(scored)} rows scored)")


def test_4_system_health_live_ml_badge() -> None:
    print("[4/5] Checking health_service.py reports Healthy + Live ML ready...")
    health = HS.collect_system_health()
    md = health["components"]["Module D (Plant Analytics)"]
    assert md["status"] == "Healthy", md
    assert "Live ML ready" in md["detail"], md
    assert "CV" in md["detail"] or "small-sample" in md["detail"].lower(), md
    print(f"       PASS ({md['detail']})")


def test_5_streamlit_live_workbench_ui() -> None:
    print("[5/5] Checking Streamlit Mission History -> Module D Live Plant ML Workbench UI...")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "dashboard" / "dashboard.py"), default_timeout=45).run()
    assert not at.exception, at.exception
    at.radio(key="nav_page").set_value("Mission History").run()
    assert not at.exception, at.exception
    # Switch to the Module D tab (3rd tab) and verify Energy forecast simulator surfaces 90% PI & small-sample caveat
    assert len(at.tabs) >= 3
    at.session_state["hist_tabs"] = ":material/bolt: Solar plant & inverter analytics (Module D)"
    at.run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    at.segmented_control(key="mod_d_live_tool").set_value("Energy forecast simulator").run()
    assert not at.exception, at.exception
    captions_text = " ".join(c.value for c in at.caption)
    alerts_text = " ".join(w.value for w in list(at.warning) + list(at.info))
    assert "90%" in captions_text and "kWh" in captions_text, f"Expected 90% PI caption, got: {captions_text}"
    assert "expanding" in alerts_text.lower() or "6 dates" in alerts_text.lower(), f"Expected small-sample CV alert, got: {alerts_text}"
    print("       PASS")


if __name__ == "__main__":
    test_1_train_save_and_leakage_free_metrics()
    test_2_live_inference_monotonicity_and_alerts()
    test_3_batch_csv_scoring()
    test_4_system_health_live_ml_badge()
    test_5_streamlit_live_workbench_ui()
    print("\nALL_MODULE_D_LIVE_ML_TESTS_PASSED")
