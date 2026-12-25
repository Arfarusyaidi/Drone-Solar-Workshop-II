#!/usr/bin/env python3
"""
tests/test_ai_reliability_suite.py — Unified 4-Module Trustworthy AI Verification Suite
=======================================================================================
Verifies every upgraded AI component across Modules A, B, C, and D:

  1. Module A: Batched Stage-2 crop quality gate (`min_crop_px=24`), SAHI 2x2 tile slicing &
     NMS merging, temperature scaling calibration, offline batch audit, and RDK X5 BPU tensor
     decoding (non-empty real detections instead of silent stub).
  2. Module B: 100% pure-stdlib AST compliance of `module_b_edge.py`, `PureJsonGBDT` parity
     with scikit-learn (`< 1e-4`), holdout F1/ECE thresholds, and Hard Physics Safety Shield
     (single-viewpoint flicker cannot reach `verified` even with high ML score).
  3. Module C: 100% pure-stdlib AST compliance of `reactive_avoidance.py`, `PureJsonRiskGBDT`
     0-collision closed-loop safety, `Depth-Anything-V2-Small` online AGL/sparse scale anchoring
     (< 8% error), and stereo-hole thin-pole neural fusion.
  4. Module D: Directional anomaly gating (`CLUSTER13` over-performance is NOT marked P1),
     persisted `StandardScaler -> IsolationForest` Pipeline live scoring, and regressor 90%
     prediction intervals.
  5. System Health: Unified reliability reporting for all 4 modules.

Run: python tests/test_ai_reliability_suite.py
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (
    ROOT,
    ROOT / "module_a",
    ROOT / "module_b",
    ROOT / "module_c",
    ROOT / "module_d",
    ROOT / "pipeline",
    ROOT / "dashboard",
    ROOT / "dashboard" / "services",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import evaluate_module_a as EVA  # noqa: E402
import health_service as HS  # noqa: E402
import module_a_pipeline as MOD_A  # noqa: E402
import module_b_edge as MOD_B  # noqa: E402
import monocular_depth_model as MDM  # noqa: E402
import obstacle_perception_3d as OP3D  # noqa: E402
import plant_ml_engine as PME  # noqa: E402
import reactive_avoidance as RA  # noqa: E402
import stop_and_scan_controller as SSC  # noqa: E402


def test_1_module_a_reliability() -> None:
    print("[1/5] Checking Module A (crop gate, SAHI merge, calibration, audit, BPU decoder)...")
    # Temperature scaling monotonicity & softening (T > 1 reduces overconfident logits toward 0.5)
    p_raw = 0.85
    p_soft = MOD_A.apply_temperature_scaling(p_raw, temperature=1.5)
    assert 0.5 < p_soft < p_raw, (p_raw, p_soft)
    assert abs(MOD_A.apply_temperature_scaling(p_raw, 1.0) - p_raw) < 1e-6

    # SAHI tiling covers entire frame & NMS/IoS/WBF deduplicates overlapping & border-clipped boxes
    tiles = MOD_A.slice_image_tiles(1280, 720, grid=(2, 2), overlap=0.20)
    assert len(tiles) == 4
    merged = MOD_A.merge_tiled_boxes(
        [(100, 100, 160, 160, 0.90), (104, 102, 162, 159, 0.78), (400, 300, 460, 360, 0.82)],
        iou_thr=0.45,
    )
    assert len(merged) == 2 and abs(merged[0][4] - 0.90) < 1e-6, merged

    # Containment (IoS) suppresses tile-border fragment nested inside full-frame box (IoU < 0.45, IoS = 1.0)
    merged_ios = MOD_A.merge_tiled_boxes(
        [(100, 100, 200, 200, 0.88), (110, 110, 145, 145, 0.72), (10, 10, 22, 22, 0.65)],
        iou_thr=0.45,
        ios_thr=0.65,
        min_box_px=20,
    )
    assert len(merged_ios) == 1 and merged_ios[0][:4] == (100, 100, 200, 200), merged_ios

    # Weighted Boxes Fusion (WBF) blends overlapping coordinates weighted by confidence
    merged_wbf = MOD_A.merge_tiled_boxes(
        [(100, 100, 160, 160, 0.90), (110, 100, 170, 160, 0.90)],
        iou_thr=0.45,
        method="wbf",
    )
    assert len(merged_wbf) == 1 and 104 <= merged_wbf[0][0] <= 106 and 164 <= merged_wbf[0][2] <= 166, merged_wbf

    # Temperature scaling search is not artificially capped at T=4.0 for severely overconfident logits
    overconf_probs = [0.95] * 20
    overconf_labels = [1] * 11 + [0] * 9
    t_res = EVA.fit_temperature_scaling(overconf_probs, overconf_labels)
    assert t_res["temperature"] > 4.0 and t_res["nll_after"] < t_res["nll_before"], t_res

    # Offline batch audit & saved calibration artifacts
    assert MOD_A.DEFAULT_METRICS_PATH.is_file() and MOD_A.DEFAULT_CALIBRATION_PATH.is_file()
    m_a = json.loads(MOD_A.DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    assert m_a["offline_batch_audit"]["low_res_damaged_prevented"] > 0

    # Mocked Stage-1/Stage-2 verify tiny (<24px) crops are gated while large crops run batched
    class _FakeBox:
        def __init__(self, xyxy, conf, cls_id=0):
            self.xyxy = np.array([xyxy], dtype=np.float32)
            self.conf = np.array([conf], dtype=np.float32)
            self.cls = np.array([cls_id], dtype=np.float32)

    class _FakeRes:
        def __init__(self, boxes):
            self.boxes = boxes

    class _FakePanelModel:
        def predict(self, source, **kw):
            return [_FakeRes([_FakeBox([10, 10, 22, 25], 0.88), _FakeBox([100, 100, 180, 190], 0.92)])]

    class _FakeCondModel:
        calls = 0

        def predict(self, source, **kw):
            _FakeCondModel.calls += 1
            assert isinstance(source, list) and len(source) == 1, "Only the >=24px crop should reach Stage 2"
            return [_FakeRes([_FakeBox([0, 0, 50, 50], 0.78, cls_id=0)])]

    eng = object.__new__(MOD_A.ModuleAInference)
    eng.device = "cpu"
    eng.panel_model = _FakePanelModel()
    eng.condition_model = _FakeCondModel()
    eng.panel_names = {0: "solar-panels"}
    eng.condition_names = {0: "Non Defective"}
    eng.calibration = {"temperature": 1.0, "class_thresholds": {}}

    dummy_img = np.zeros((320, 320, 3), dtype=np.uint8)
    out = eng.infer(dummy_img, image_id="unit_test", min_crop_px=24)
    assert out["quality_summary"]["gated_low_res"] == 1
    assert out["quality_summary"]["stage2_evaluated"] == 1
    assert _FakeCondModel.calls == 1
    assert out["detections"][0]["skip_reason"] == "crop_too_small" and out["detections"][0]["status"] == "Uncertain"
    assert out["detections"][1]["condition"] == "Normal" and out["detections"][1]["status"] == "Classified"

    # threshold_ratio selection prevents Dirty or soiled from being drowned out by higher-threshold Normal boxes
    class _FakeDualCondModel:
        def predict(self, source, **kw):
            # Box 0: Non Defective (raw 0.52 -> cal@T=12 ~0.5017, ratio vs 0.50 = 1.003)
            # Box 1: Dusty        (raw 0.45 -> cal@T=12 ~0.4958, ratio vs 0.35 = 1.417) -> must win!
            return [_FakeRes([_FakeBox([0, 0, 50, 50], 0.52, cls_id=0), _FakeBox([5, 5, 45, 45], 0.45, cls_id=1)])]

    eng.condition_model = _FakeDualCondModel()
    eng.condition_names = {0: "Non Defective", 1: "Dusty"}
    out_ratio = eng.infer(
        dummy_img,
        image_id="ratio_test",
        min_crop_px=24,
        calibration={
            "temperature": 12.0,
            "selection_mode": "threshold_ratio",
            "class_thresholds": {"Normal": 0.50, "Dirty or soiled": 0.35, "Damaged": 0.55},
        },
    )
    assert out_ratio["detections"][1]["condition"] == "Dirty or soiled", out_ratio["detections"][1]
    assert out_ratio["detections"][1]["status"] == "Classified", out_ratio["detections"][1]

    # RDK X5 BPU YOLO head decoder decodes (1, 5, N) tensor cleanly
    raw_bpu = np.zeros((1, 5, 4), dtype=np.float32)
    raw_bpu[0, :, 0] = [320.0, 240.0, 80.0, 60.0, 0.86]
    raw_bpu[0, :, 1] = [322.0, 241.0, 78.0, 62.0, 0.74]  # duplicate -> suppressed by NMS
    raw_bpu[0, :, 2] = [100.0, 100.0, 40.0, 40.0, 0.10]  # below threshold
    decoded = SSC.RdkX5BpuBackend.decode_yolo_bpu_output(raw_bpu, orig_w=1280, orig_h=720, input_size=640, conf_thr=0.25)
    assert len(decoded) == 1 and decoded[0]["model1_confidence"] >= 0.85, decoded
    print("       PASS")


def test_2_module_b_verifier_and_shield() -> None:
    print("[2/5] Checking Module B (stdlib AST purity, PureJsonGBDT metrics, Hard Physics Shield)...")
    tree = ast.parse((ROOT / "module_b" / "module_b_edge.py").read_text(encoding="utf-8"))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(n.name.split(".")[0] for n in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    assert not (imports - sys.stdlib_module_names), f"Non-stdlib import: {imports - sys.stdlib_module_names}"

    m_path = ROOT / "module_b" / "models" / "module_b_metrics.json"
    w_path = ROOT / "module_b" / "models" / "track_verifier_model.json"
    assert m_path.is_file() and w_path.is_file()
    bm = json.loads(m_path.read_text(encoding="utf-8"))
    assert bm["metrics"]["f1"] >= 0.90, bm["metrics"]
    assert bm["metrics"]["ece"] <= 0.08, bm["metrics"]
    assert bm["runtime_verification"]["pure_json_parity_max_err"] < 1e-4

    # Feature diversity & high-confidence ghost stress test (must not over-rely on mean_conf alone)
    assert bm["feature_importances"].get("mean_conf", 1.0) <= 0.75, bm["feature_importances"]
    stress = bm.get("high_conf_ghost_stress_test") or {}
    assert stress.get("fp_suppression_pct", 0.0) >= 85.0, stress
    assert stress.get("f1", 0.0) >= 0.85, stress

    # Loaded PureJsonGBDT must reject a high-confidence (0.88) unstable/jittery ghost track
    pure_verifier = MOD_B.PureJsonGBDT.from_file(w_path)
    # Features order: n_eff, n_obs, miss_ratio, mean_conf, conf_std, mean_nis, class_agreement,
    #                 trunc_ratio, dim_cv, sigma_last, gmc_residual_m, aspect_ratio_err
    high_conf_jittery_ghost = [1.0, 2.0, 0.75, 0.88, 0.14, 18.0, 0.5, 0.0, 0.45, 0.85, 0.35, 1.4]
    ghost_p = pure_verifier.predict_proba(high_conf_jittery_ghost)
    assert ghost_p < 0.50, f"High-conf jittery ghost should be rejected (<0.50), got {ghost_p:.4f}"

    # Hard Physics Safety Shield: even if ML verifier always returns 0.99, a single-viewpoint track CANNOT be verified
    class _AlwaysHighML:
        def predict_proba(self, _feats):
            return 0.99

    vcfg = MOD_B.VerifyConfig(use_ml_verifier=True, ml_verifier=_AlwaysHighML())
    det = MOD_B.Detection(100.0, 100.0, 200.0, 260.0, 0.95, 0, "solar_panel")
    gd = MOD_B.GeoDet(det, 1.0, 1.0, ((0, 0), (1, 0), (1, 1), (0, 1)), 1.0, 1.6, 0.2, 0.1, 0.1, False)
    trk = MOD_B.Track(1, 0, 1000.0, gd, kf_q=0.02, kf_v0=0.5, kf_max_dt=10.0, sigma_floor=0.05, max_obs=12, max_frames=32)
    trk.observe(0, 1000.0, gd, (0.0, 0.0), vcfg, sigma_floor=0.05, first=True)
    assert trk.n_eff == 1 and trk.vstate == "tentative", (trk.n_eff, trk.vstate)
    print(f"       PASS (F1={bm['metrics']['f1']:.4f}, ECE={bm['metrics']['ece']:.4f}, Shield enforced)")


def test_3_module_c_depth_and_risk_model() -> None:
    print("[3/5] Checking Module C (stdlib AST purity, 0-collision risk model, depth scale anchor & hole fusion)...")
    mc_tree = ast.parse((ROOT / "module_c" / "reactive_avoidance.py").read_text(encoding="utf-8"))
    mc_imports = set()
    for node in ast.walk(mc_tree):
        if isinstance(node, ast.Import):
            mc_imports.update(n.name.split(".")[0] for n in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mc_imports.add(node.module.split(".")[0])
    bad = mc_imports - sys.stdlib_module_names - {"sim_test"}
    assert not bad, f"Non-stdlib import in reactive_avoidance.py: {bad}"

    cm_path = ROOT / "module_c" / "models" / "module_c_metrics.json"
    cw_path = ROOT / "module_c" / "models" / "avoidance_risk_model.json"
    assert cm_path.is_file() and cw_path.is_file()
    cm = json.loads(cm_path.read_text(encoding="utf-8"))
    assert cm["closed_loop_safety"]["collisions"] == 0, cm["closed_loop_safety"]
    assert cm["metrics"]["roc_auc"] >= 0.90, cm["metrics"]

    # Online sparse-sensor scale anchoring accuracy (< 5% median relative error)
    rng = np.random.default_rng(42)
    true_depth = rng.uniform(2.0, 12.0, size=(120, 160)).astype(np.float32)
    # Simulated inverse relative disparity from Depth-Anything-V2-Small
    rel_inv = (18.0 / true_depth) + rng.normal(0.0, 0.02, size=true_depth.shape).astype(np.float32)
    sparse_stereo = true_depth.copy()
    # Punch a 4-pixel-wide stereo invalid-depth hole on a thin pole at 4.0 m
    true_depth[:, 78:82] = 4.0
    rel_inv[:, 78:82] = 18.0 / 4.0
    sparse_stereo[:, 78:82] = np.nan

    fused, info = MDM.fuse_stereo_with_neural_depth(sparse_stereo, rel_inv, output_mode="inverse")
    assert info["anchor_mode"] == "sparse_metric_sensor", info
    pole_est = float(np.median(fused[:, 78:82]))
    rel_err = abs(pole_est - 4.0) / 4.0
    assert rel_err < 0.08, f"Pole depth estimate {pole_est:.2f}m too far from 4.0m (err={rel_err:.2%})"

    # Feed fused depth directly into UniversalObstacleIngestor -> LocalObstacleMap3D -> pole detected!
    omap = RA.LocalObstacleMap3D()
    ing = OP3D.UniversalObstacleIngestor(omap)
    added = ing.ingest_monocular_depth(
        fused, fx=260.0, fy=260.0, cx=80.0, cy=60.0, drone_pos_enu=(0.0, 0.0, 6.0), alt_agl_m=6.0
    )
    assert added > 0 and len(omap) > 0

    # Adapter status & live Depth-Anything-V2-Small forward-pass check when weights are present
    da = MDM.DepthAnythingV2Adapter()
    da_status = da.status()
    assert da_status["license"] == "Apache-2.0"
    if da_status["pth_present"] or da_status["onnx_present"]:
        assert da.is_ready, da_status
        # Synthetic textured RGB scene (sky top, textured solar field bottom + dark vertical pole)
        test_rgb = np.zeros((180, 240, 3), dtype=np.uint8)
        test_rgb[:90, :, :] = (210, 175, 135)
        test_rgb[90:, :, :] = (55, 75, 95)
        test_rgb[95:, ::12, :] = (160, 165, 170)
        test_rgb[30:175, 114:126, :] = (35, 35, 35)
        metric_d, d_info = da.predict_metric_depth(test_rgb, alt_agl_m=6.0, fy=220.0)
        assert metric_d.shape == (180, 240) and np.all(np.isfinite(metric_d)), d_info
        assert float(metric_d.min()) >= 0.35 and float(metric_d.max()) <= 15.0, d_info
        live_tag = f", live {da_status['provider']} depth=[{metric_d.min():.2f}..{metric_d.max():.2f}]m"
    else:
        live_tag = ""
    print(f"       PASS (0 collisions, pole depth est={pole_est:.2f}m vs 4.00m, {added} 3D obs{live_tag})")


def test_4_module_d_directional_anomaly_and_intervals() -> None:
    print("[4/5] Checking Module D (directional anomaly gate, persisted Pipeline scaler, 90% CI)...")
    bundle = PME.load_plant_ml_bundle(auto_train=False)
    metrics = bundle["metrics"]
    rankings = {r["Cluster"]: r for r in metrics["anomaly"]["cluster_rankings"]}

    # CLUSTER13 over-performs (mean_rel_output > 1.10) -> must NOT be dispatched as P1 fault!
    c13 = rankings["CLUSTER13"]
    assert c13["is_anomaly"] is False, c13
    assert "Dispatch Drone" not in c13["priority"], c13
    assert "CLUSTER13" not in metrics["anomaly"]["flagged_clusters"]
    assert "CLUSTER11" in metrics["anomaly"]["flagged_clusters"]

    # Live cluster scoring via persisted Pipeline(StandardScaler -> IsolationForest)
    high_out = PME.score_cluster_profile(
        bundle, mean_rel_output=1.15, min_rel_output=1.05, std_rel_output=0.04, underperf_rate_pct=5.0, p10_perf_ratio=0.90
    )
    assert high_out["is_underperforming_fault"] is False, high_out

    # Regressor 90% prediction interval sanity
    fc = PME.predict_cluster_energy_kwh(bundle, cluster="CLUSTER01", irradiance_whm2=4200.0)
    assert 0.0 <= fc["pred_ci90_low_kwh"] < fc["predicted_energy_kwh"] < fc["pred_ci90_high_kwh"], fc
    print(f"       PASS (CLUSTER13='{c13['priority']}', CI90=[{fc['pred_ci90_low_kwh']}, {fc['pred_ci90_high_kwh']}] kWh)")


def test_5_unified_system_health() -> None:
    print("[5/5] Checking unified System Health reliability badges across Modules A, B, C, D...")
    health = HS.collect_system_health()
    comps = health["components"]
    assert "Calibrated" in comps["Module A (YOLO26n Vision)"]["detail"], comps["Module A (YOLO26n Vision)"]
    assert "Pure-JSON Verifier ready" in comps["Module B (Geospatial Edge)"]["detail"], comps["Module B (Geospatial Edge)"]
    assert "3D Risk ML ready" in comps["Module C (Scanner & Telemetry)"]["detail"], comps["Module C (Scanner & Telemetry)"]
    assert "Live ML ready" in comps["Module D (Plant Analytics)"]["detail"], comps["Module D (Plant Analytics)"]
    print("       PASS")


if __name__ == "__main__":
    test_1_module_a_reliability()
    test_2_module_b_verifier_and_shield()
    test_3_module_c_depth_and_risk_model()
    test_4_module_d_directional_anomaly_and_intervals()
    test_5_unified_system_health()
    print("\nALL_4_MODULE_AI_RELIABILITY_TESTS_PASSED")
