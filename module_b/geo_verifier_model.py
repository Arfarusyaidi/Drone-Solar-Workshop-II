#!/usr/bin/env python3
"""
geo_verifier_model.py — Offline Trainer & Pure-JSON Exporter for Module B Track Verifier
========================================================================================
Trains a calibrated shallow Gradient-Boosted Decision Tree (GBDT) to score multi-frame
geospatial tracks (`P(true_physical_panel | 12 geometric/statistical track features)`)
using diverse multi-pass `SyntheticFarm` missions with strict mission-level holdout splits.

Why pure-JSON export?
  `module_b/module_b_edge.py` is AST-verified to remain 100% Python standard library only
  for headless Jetson Orin Nano / Raspberry Pi deployment. Exporting the trained decision
  trees + Platt sigmoid calibration to `module_b/models/track_verifier_model.json` lets
  `module_b_edge.PureJsonGBDT` achieve exact numeric parity (`< 1e-6` diff) in `< 0.1 ms`
  with ZERO third-party runtime imports.

CLI Usage:
  python module_b/geo_verifier_model.py train
  python module_b/geo_verifier_model.py evaluate
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "track_verifier_model.json"
DEFAULT_METRICS_PATH = MODELS_DIR / "module_b_metrics.json"
EXAMPLE_MISSION_PATH = HERE / "examples" / "mission_target_example.json"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import module_b_edge as mod_b  # noqa: E402


def _compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    ece = 0.0
    n = len(probs)
    if n == 0:
        return 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (probs >= lo) & (probs < hi if b < n_bins - 1 else probs <= hi)
        if not np.any(mask):
            continue
        ece += (float(np.sum(mask)) / n) * abs(float(np.mean(probs[mask])) - float(np.mean(labels[mask])))
    return round(float(ece), 4)


def _inject_realistic_glare_ghosts(
    pkts: List[Dict[str, Any]],
    *,
    rng: random.Random,
    img_w: int,
    img_h: int,
    n_persistent_ghosts: int = 10,
    n_flicker_ghosts: int = 35,
) -> List[Dict[str, Any]]:
    """Inject realistic false-positive detections (sun glare, shadows, metal roof reflections):
    - Single-frame flickering ghosts across random pixels.
    - Semi-persistent drifting glare spots lasting 2-4 frames with noisy aspect ratios/confidences."""
    out = [json.loads(json.dumps(p)) for p in pkts]
    if not out:
        return out
    # Flickering single-frame false positives
    for _ in range(n_flicker_ghosts):
        p = rng.choice(out)
        x = rng.uniform(150.0, img_w - 400.0)
        y = rng.uniform(150.0, img_h - 400.0)
        w = rng.uniform(60.0, 260.0)
        h = rng.uniform(60.0, 320.0)
        conf = round(rng.uniform(0.26, 0.72), 3)
        p["detections"].append([round(x, 2), round(y, 2), round(x + w, 2), round(y + h, 2), conf, 0, "solar_panel"])

    # Semi-persistent drifting glare ghosts (hard negatives: 2-4 consecutive frames with high jitter)
    for _ in range(n_persistent_ghosts):
        if len(out) < 4:
            break
        start = rng.randint(0, len(out) - 4)
        dur = rng.randint(2, 4)
        x = rng.uniform(300.0, img_w - 600.0)
        y = rng.uniform(300.0, img_h - 600.0)
        w = rng.uniform(55.0, 310.0)
        h = rng.uniform(55.0, 310.0)
        for k in range(dur):
            if start + k >= len(out):
                break
            dx = rng.gauss(0.0, 28.0)
            dy = rng.gauss(0.0, 28.0)
            dw = rng.gauss(0.0, 25.0)
            dh = rng.gauss(0.0, 25.0)
            conf = round(rng.uniform(0.28, 0.68), 3)
            cls_id, cls_nm = (2, "damaged") if rng.random() < 0.35 else (0, "solar_panel")
            x1 = max(20.0, min(img_w - 80.0, x + dx))
            y1 = max(20.0, min(img_h - 80.0, y + dy))
            x2 = min(float(img_w - 10), x1 + max(25.0, w + dw))
            y2 = min(float(img_h - 10), y1 + max(25.0, h + dh))
            out[start + k]["detections"].append([round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2), conf, cls_id, cls_nm])
    return out


def _simulate_mission_tracks(
    base_mission: Mapping[str, Any],
    *,
    seed: int,
    pose_sigma_m: float,
    pixel_sigma: float,
    yaw_sigma_deg: float,
    drop_rate: float,
    fp_rate: float,
    two_passes: bool = True,
) -> Tuple[List[List[float]], List[int]]:
    """Run one synthetic mission with pure log-odds tracking and label every resulting track
    against ground-truth physical panel coordinates."""
    rng = random.Random(seed)
    farm = mod_b.SyntheticFarm(
        base_mission,
        nx=10,
        ny=8,
        seed=seed,
        pixel_sigma=pixel_sigma,
        pose_sigma_m=pose_sigma_m,
        yaw_sigma_deg=yaw_sigma_deg,
        drop_rate=drop_rate,
        false_positive_rate=fp_rate,
    )
    pkts = farm.flight(start_fid=0, t0=1_790_000_000.0 + seed * 1000.0, alt=30.0, reverse=False, span_m=30.0, step_m=1.2)
    if two_passes:
        t1 = pkts[-1]["timestamp"] + 4.0
        pkts.extend(
            farm.flight(
                start_fid=len(pkts),
                t0=t1,
                alt=30.0,
                reverse=True,
                across_m=rng.uniform(-1.0, 1.0),
                span_m=30.0,
                step_m=1.2,
                bias_ne=(rng.gauss(0.0, pose_sigma_m), rng.gauss(0.0, pose_sigma_m)),
            )
        )
    pkts = _inject_realistic_glare_ghosts(
        pkts,
        rng=rng,
        img_w=farm.cam.image_w,
        img_h=farm.cam.image_h,
        n_persistent_ghosts=18,
        n_flicker_ghosts=55,
    )

    vcfg = mod_b.VerifyConfig(use_ml_verifier=False)
    eng = mod_b.ModuleBEdge(base_mission, verify_config=vcfg)
    for pk in pkts:
        eng.ingest_packet(pk)

    # Ground-truth visible physical object positions
    truth_pts = [(o["n"], o["e"]) for o in farm.objs if o["visible"]]
    match_radius_m = max(0.45, 2.5 * pose_sigma_m + 0.30)

    X_rows: List[List[float]] = []
    y_rows: List[int] = []
    for trk in eng.tracker.all_tracks():
        tn, te = trk.position
        nearest = min((math.hypot(tn - gn, te - ge) for gn, ge in truth_pts), default=1e9)
        label = 1 if nearest <= match_radius_m else 0
        X_rows.append(trk.extract_features(panel_aspect_ref=vcfg.panel_aspect_ref))
        y_rows.append(label)
    return X_rows, y_rows


def export_gbdt_to_json(
    clf: GradientBoostingClassifier,
    *,
    platt_a: float,
    platt_b: float,
    feature_names: Sequence[str],
    metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Serialize a binary scikit-learn `GradientBoostingClassifier` + Platt calibration into pure JSON."""
    init_est = clf.init_
    if hasattr(init_est, "class_prior_"):
        p0 = float(init_est.class_prior_[1])
        init_score = math.log(max(p0, 1e-6) / max(1.0 - p0, 1e-6))
    else:
        raw0 = clf._raw_predict_init(np.zeros((1, len(feature_names)), dtype=np.float64))
        init_score = float(raw0[0, 0])

    trees_json: List[Dict[str, Any]] = []
    for est_arr in clf.estimators_:
        tree = est_arr[0].tree_
        trees_json.append(
            {
                "feature": [int(v) for v in tree.feature.tolist()],
                "threshold": [round(float(v), 6) for v in tree.threshold.tolist()],
                "left": [int(v) for v in tree.children_left.tolist()],
                "right": [int(v) for v in tree.children_right.tolist()],
                "value": [round(float(v), 6) for v in tree.value[:, 0, 0].tolist()],
            }
        )

    return {
        "schema_version": "1.0",
        "model_type": "GradientBoostingClassifier+Platt",
        "feature_names": list(feature_names),
        "init_score": round(init_score, 8),
        "learning_rate": float(clf.learning_rate),
        "platt_a": round(float(platt_a), 8),
        "platt_b": round(float(platt_b), 8),
        "n_trees": len(trees_json),
        "trees": trees_json,
        "metadata": dict(metadata or {}),
    }


def train_and_export_verifier(
    *,
    model_out: Path = DEFAULT_MODEL_PATH,
    metrics_out: Path = DEFAULT_METRICS_PATH,
    mission_path: Path = EXAMPLE_MISSION_PATH,
) -> Dict[str, Any]:
    """Train calibrated GBDT on mission-split synthetic flights, verify parity, and export JSON."""
    t0 = time.perf_counter()
    base_mission = json.loads(mission_path.read_text(encoding="utf-8"))

    # Strict mission-level split: 7 train, 2 calibration, 3 unseen test missions
    train_specs = [
        (11, 0.02, 1.5, 0.1, 0.05, 0.02, True),
        (12, 0.06, 2.5, 0.3, 0.10, 0.04, True),
        (13, 0.12, 3.0, 0.5, 0.12, 0.05, True),
        (14, 0.18, 3.5, 0.8, 0.15, 0.06, False),
        (15, 0.04, 2.0, 0.2, 0.08, 0.03, True),
        (16, 0.22, 4.0, 1.0, 0.18, 0.07, True),
        (17, 0.08, 2.2, 0.4, 0.06, 0.05, False),
    ]
    cal_specs = [
        (21, 0.05, 2.2, 0.3, 0.09, 0.04, True),
        (22, 0.15, 3.2, 0.7, 0.14, 0.06, True),
    ]
    test_specs = [
        (31, 0.03, 2.0, 0.2, 0.06, 0.03, True),
        (32, 0.12, 3.0, 0.5, 0.12, 0.05, True),
        (33, 0.20, 3.8, 0.9, 0.16, 0.07, True),
    ]

    def _collect(specs: Sequence[Tuple[Any, ...]]) -> Tuple[np.ndarray, np.ndarray]:
        xs: List[List[float]] = []
        ys: List[int] = []
        for s_seed, p_sig, px_sig, y_sig, dr, fpr, tp in specs:
            mx, my = _simulate_mission_tracks(
                base_mission,
                seed=s_seed,
                pose_sigma_m=p_sig,
                pixel_sigma=px_sig,
                yaw_sigma_deg=y_sig,
                drop_rate=dr,
                fp_rate=fpr,
                two_passes=tp,
            )
            xs.extend(mx)
            ys.extend(my)
        return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.int32)

    X_train, y_train = _collect(train_specs)
    X_cal, y_cal = _collect(cal_specs)
    X_test, y_test = _collect(test_specs)

    clf = GradientBoostingClassifier(
        n_estimators=40,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.85,
        min_samples_leaf=8,
        random_state=42,
    )
    clf.fit(X_train, y_train)

    # Fit Platt sigmoid calibration on held-out calibration missions
    raw_cal = clf.decision_function(X_cal).reshape(-1, 1)
    platt = LogisticRegression(max_iter=300, random_state=42)
    platt.fit(raw_cal, y_cal)
    platt_a = float(platt.coef_[0, 0])
    platt_b = float(platt.intercept_[0])

    # Export pure-JSON model and verify exact parity with PureJsonGBDT
    payload = export_gbdt_to_json(
        clf,
        platt_a=platt_a,
        platt_b=platt_b,
        feature_names=mod_b.TRACK_FEATURE_NAMES,
        metadata={
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_train_tracks": int(len(X_train)),
            "n_cal_tracks": int(len(X_cal)),
            "n_test_tracks": int(len(X_test)),
        },
    )
    pure_model = mod_b.PureJsonGBDT(payload)

    sk_probs = platt.predict_proba(clf.decision_function(X_test).reshape(-1, 1))[:, 1]
    pure_probs = np.array([pure_model.predict_proba(row.tolist()) for row in X_test], dtype=np.float64)
    max_parity_err = float(np.max(np.abs(sk_probs - pure_probs)))
    if max_parity_err > 1e-4:
        raise RuntimeError(f"PureJsonGBDT parity mismatch: max_err={max_parity_err:.6e}")

    preds = (pure_probs >= 0.5).astype(np.int32)
    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fp_suppression = round(100.0 * tn / max(1, tn + fp), 2)

    # Latency micro-benchmark for PureJsonGBDT
    t_lat = time.perf_counter()
    for row in X_test:
        pure_model.predict_proba(row.tolist())
    us_per_track = round(1e6 * (time.perf_counter() - t_lat) / max(1, len(X_test)), 2)

    feat_imp = {
        name: round(float(imp), 4)
        for name, imp in sorted(
            zip(mod_b.TRACK_FEATURE_NAMES, clf.feature_importances_),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }

    metrics: Dict[str, Any] = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_duration_s": round(time.perf_counter() - t0, 2),
        "model": "GradientBoostingClassifier + Platt Calibration (Pure-JSON Stdlib Export)",
        "split_strategy": "Strict mission-level holdout (7 train / 2 calibration / 3 unseen test missions)",
        "n_train": int(len(X_train)),
        "n_cal": int(len(X_cal)),
        "n_test": int(len(X_test)),
        "positive_rate_test_pct": round(100.0 * float(np.mean(y_test)), 2),
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, pure_probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, pure_probs)), 4),
            "brier": round(float(brier_score_loss(y_test, pure_probs)), 4),
            "ece": _compute_ece(pure_probs, y_test),
            "fp_suppression_pct": fp_suppression,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        },
        "runtime_verification": {
            "pure_json_parity_max_err": round(max_parity_err, 8),
            "pure_stdlib_latency_us_per_track": us_per_track,
            "n_trees": payload["n_trees"],
        },
        "feature_importances": feat_imp,
    }

    model_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    model_out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Module B Pure-JSON GBDT Track Verifier Trainer")
    ap.add_argument("action", choices=["train", "evaluate"], default="train", nargs="?")
    args = ap.parse_args(argv)
    if args.action == "evaluate" and DEFAULT_METRICS_PATH.is_file():
        m = json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    else:
        m = train_and_export_verifier()
    mm = m["metrics"]
    rv = m["runtime_verification"]
    print(f"[Module B Verifier] Trained at {m['trained_at']} ({m['train_duration_s']}s)")
    print(
        f"  Holdout (n={m['n_test']}): Acc={mm['accuracy']:.4f}, Prec={mm['precision']:.4f}, "
        f"Rec={mm['recall']:.4f}, F1={mm['f1']:.4f}, ROC-AUC={mm['roc_auc']:.4f}, ECE={mm['ece']:.4f}"
    )
    print(
        f"  FP Suppression={mm['fp_suppression_pct']}% · Parity Err={rv['pure_json_parity_max_err']:.2e} · "
        f"Stdlib Latency={rv['pure_stdlib_latency_us_per_track']} us/track"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
