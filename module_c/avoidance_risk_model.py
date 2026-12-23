#!/usr/bin/env python3
"""
avoidance_risk_model.py — Offline Trainer & Pure-JSON Exporter for Module C Maneuver Risk Model
================================================================================================
Trains a calibrated shallow Gradient-Boosted Decision Tree (GBDT) that scores candidate 3D
avoidance rollouts (`P(high_clearance_efficient_maneuver | 10 local-body features)`) across
randomized 3D thin-pole gauntlets, narrow gates, cluttered fields, and varying cruise speeds.

Hard Safety Shield Architecture:
  Inspired by SOTA UAV autonomy (`HKU-Mars ROG-Map/SUPER`, `ZJU-FAST-Lab EGO-Planner-v2`,
  and `NavRL`'s safety shield), this model NEVER replaces collision checking. It is exported
  to `module_c/models/avoidance_risk_model.json` and executed in pure Python stdlib (<0.1 ms)
  STRICTLY on candidates that already passed `SafetyEnvelope3D` + `LocalObstacleMap3D._ray_clear()`.

CLI Usage:
  python module_c/avoidance_risk_model.py train
  python module_c/avoidance_risk_model.py evaluate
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
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "avoidance_risk_model.json"
DEFAULT_METRICS_PATH = MODELS_DIR / "module_c_metrics.json"

for _p in (HERE, HERE.parent / "module_b"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import reactive_avoidance as RA  # noqa: E402


CANDIDATE_DIRS: List[Tuple[float, float, str]] = [
    (0.0, 0.0, "ROLLOUT_FWD"),
    (15.0, 0.0, "ROLLOUT_SIDESTEP_LEFT"),
    (-15.0, 0.0, "ROLLOUT_SIDESTEP_RIGHT"),
    (30.0, 0.0, "ROLLOUT_SIDESTEP_LEFT"),
    (-30.0, 0.0, "ROLLOUT_SIDESTEP_RIGHT"),
    (50.0, 0.0, "ROLLOUT_SIDESTEP_LEFT"),
    (-50.0, 0.0, "ROLLOUT_SIDESTEP_RIGHT"),
    (70.0, 0.0, "ROLLOUT_SIDESTEP_LEFT"),
    (-70.0, 0.0, "ROLLOUT_SIDESTEP_RIGHT"),
    (90.0, 0.0, "ROLLOUT_SIDESTEP_LEFT"),
    (-90.0, 0.0, "ROLLOUT_SIDESTEP_RIGHT"),
    (0.0, 15.0, "ROLLOUT_CLIMB"),
    (30.0, 15.0, "ROLLOUT_3D_CLIMB_LEFT"),
    (-30.0, 15.0, "ROLLOUT_3D_CLIMB_RIGHT"),
    (0.0, -15.0, "ROLLOUT_DESCEND"),
    (30.0, -15.0, "ROLLOUT_3D_DESC_LEFT"),
    (-30.0, -15.0, "ROLLOUT_3D_DESC_RIGHT"),
]


def _build_random_3d_scenario(seed: int) -> Tuple[RA.LocalObstacleMap3D, Tuple[float, float, float], Tuple[float, float, float], float]:
    """Generate a randomized 3D solar-farm obstacle gauntlet (thin poles, double gates, inverter boxes)."""
    rng = random.Random(seed)
    omap = RA.LocalObstacleMap3D()
    start = (0.0, 0.0, rng.uniform(5.0, 10.0))
    goal = (rng.uniform(28.0, 42.0), rng.uniform(-6.0, 6.0), start[2])
    speed = rng.uniform(1.8, 4.8)

    n_poles = rng.randint(6, 14)
    for k in range(n_poles):
        px = rng.uniform(5.0, goal[0] - 4.0)
        py = rng.uniform(-7.0, 7.0)
        radius = rng.uniform(0.04, 0.14)
        top_unknown = rng.random() < 0.70
        z_max = start[2] + rng.uniform(3.0, 12.0)
        omap.add_pole(
            px,
            py,
            z_min=0.0,
            z_max=z_max,
            radius_m=radius,
            top_unknown=top_unknown,
            persistent=True,
            obstacle_id=f"pole_{seed}_{k}",
        )

    # Also place 1-2 direct centerline poles to force genuine avoidance decisions
    for k in range(rng.randint(1, 3)):
        frac = rng.uniform(0.22, 0.78)
        cx = start[0] + frac * (goal[0] - start[0])
        cy = start[1] + frac * (goal[1] - start[1]) + rng.uniform(-0.8, 0.8)
        omap.add_pole(
            cx,
            cy,
            z_min=0.0,
            z_max=start[2] + 8.0,
            radius_m=rng.uniform(0.05, 0.12),
            top_unknown=True,
            persistent=True,
            obstacle_id=f"center_pole_{seed}_{k}",
        )

    # Add 1-2 low ground inverter/combiner boxes
    for k in range(rng.randint(1, 2)):
        bx = rng.uniform(8.0, goal[0] - 6.0)
        by = rng.uniform(-5.0, 5.0)
        omap.add_box(
            bx,
            by,
            half_x_m=rng.uniform(0.6, 1.4),
            half_y_m=rng.uniform(0.6, 1.4),
            z_min=0.0,
            z_max=start[2] + rng.uniform(-1.5, 1.5),
            persistent=True,
            obstacle_id=f"box_{seed}_{k}",
        )
    return omap, start, goal, speed


def _collect_rollout_dataset(seeds: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate heuristic rollouts across scenarios and label every collision-free candidate
    using a receding-horizon 3-step safety & efficiency oracle."""
    X_rows: List[List[float]] = []
    y_rows: List[int] = []

    for seed in seeds:
        omap, start, goal, speed = _build_random_3d_scenario(seed)
        env = RA.SafetyEnvelope3D()
        planner = RA.ReactiveGeoJsonPlanner(
            ref_lat=2.3138,
            ref_lon=102.3190,
            orb_radius_m=1.2,
            safety_margin_m=0.2,
            envelope_3d=env,
            obstacle_map_3d=omap,
            cruise_speed_mps=speed,
            use_ml_risk_scorer=False,
        )
        pos = start
        step_m = 1.0
        for _ in range(55):
            if math.dist(pos, goal) <= 1.5:
                break
            keepout_r = planner.orb_radius_m + planner.safety_margin_m
            active_env = planner._active_envelope_3d(keepout_r)
            look_d = max(step_m * 2.5, min(planner.lookahead_m, math.dist(pos, goal)))
            gx, gy = goal[0] - pos[0], goal[1] - pos[1]
            base_ang = math.atan2(gy, gx) if math.hypot(gx, gy) > 1e-6 else 0.0
            prev_hx, prev_hy = planner._last_heading_xy
            has_prev = math.hypot(prev_hx, prev_hy) > 1e-6
            prev_ang = math.atan2(prev_hy, prev_hx) if has_prev else base_ang

            nearby = omap.query_nearby(pos, look_d + 2.0)
            nearby_cnt = len(nearby)
            near_top_unk = any(bool(o.top_unknown) for o in nearby)

            # Evaluate each collision-free candidate with a 3-step lookahead oracle
            for yaw_off, pitch_off, _ in CANDIDATE_DIRS:
                ang = base_ang + math.radians(yaw_off)
                p_rad = math.radians(pitch_off)
                dx_u = math.cos(ang) * math.cos(p_rad)
                dy_u = math.sin(ang) * math.cos(p_rad)
                dz_u = math.sin(p_rad)
                end_pt = (pos[0] + dx_u * look_d, pos[1] + dy_u * look_d, pos[2] + dz_u * look_d)
                if end_pt[2] < planner.min_alt_m or end_pt[2] > planner.max_overpass_alt_m:
                    continue
                if not planner._ray_clear(pos, end_pt, keepout_r):
                    continue

                mid_pt = (0.5 * (pos[0] + end_pt[0]), 0.5 * (pos[1] + end_pt[1]), 0.5 * (pos[2] + end_pt[2]))
                _, a_mid, _, _, _, _ = omap.evaluate_point(mid_pt, active_env, heading_xy=(dx_u, dy_u), speed_mps=speed)
                _, a_end, _, _, _, _ = omap.evaluate_point(end_pt, active_env, heading_xy=(dx_u, dy_u), speed_mps=speed)
                min_a_mid = 4.0 if a_mid is None else float(a_mid)
                min_a_end = 4.0 if a_end is None else float(a_end)
                ang_diff = abs(((ang - prev_ang + math.pi) % (2.0 * math.pi)) - math.pi) if has_prev else 0.0

                feats = planner.extract_maneuver_features(
                    pos=pos,
                    end_pt=end_pt,
                    nominal_target=goal,
                    look_d=look_d,
                    speed_mps=speed,
                    yaw_off_deg=yaw_off,
                    pitch_off_deg=pitch_off,
                    ang_diff_rad=ang_diff,
                    min_aniso_mid=min_a_mid,
                    min_aniso_end=min_a_end,
                    near_top_unknown=near_top_unk,
                    nearby_count=nearby_cnt,
                )

                # Oracle label: realistic 2-step receding-horizon clearance + wind-gust perturbation
                rng_o = random.Random(seed * 10000 + len(X_rows))
                nxt = planner._move_toward(pos, end_pt, step_m)
                gust_pt = (
                    nxt[0] + dx_u * (look_d * 0.65) + rng_o.gauss(0.0, 0.22),
                    nxt[1] + dy_u * (look_d * 0.65) + rng_o.gauss(0.0, 0.22),
                    nxt[2] + dz_u * (look_d * 0.65),
                )
                follow_clear = planner._ray_clear(nxt, gust_pt, keepout_r)
                progress_ok = (math.dist(pos, goal) - math.dist(end_pt, goal)) > 0.12 * look_d
                clearance_ok = min(min_a_mid, min_a_end) >= 1.25
                no_wasted_climb = not (near_top_unk and abs(pitch_off) > 5.0)
                smooth_turn = ang_diff <= math.radians(65.0)
                label = 1 if (follow_clear and progress_ok and clearance_ok and no_wasted_climb and smooth_turn) else 0

                X_rows.append(feats)
                y_rows.append(label)

            # Advance state along heuristic step
            nxt_pos, _ = planner.plan_3d_rollout_step(pos, goal, step_m, speed_mps=speed)
            planner._advance_heading(pos, nxt_pos)
            if math.dist(nxt_pos, pos) < 1e-3:
                break
            pos = nxt_pos

    return np.asarray(X_rows, dtype=np.float64), np.asarray(y_rows, dtype=np.int32)


def _export_gbdt_json(
    clf: GradientBoostingClassifier,
    *,
    platt_a: float,
    platt_b: float,
    metadata: Mapping[str, Any],
) -> Dict[str, Any]:
    init_est = clf.init_
    if hasattr(init_est, "class_prior_"):
        p0 = float(init_est.class_prior_[1])
        init_score = math.log(max(p0, 1e-6) / max(1.0 - p0, 1e-6))
    else:
        raw0 = clf._raw_predict_init(np.zeros((1, len(RA.MANEUVER_FEATURE_NAMES)), dtype=np.float64))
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
        "model_type": "GradientBoostingClassifier+Platt (Safety-Shielded Maneuver Risk)",
        "feature_names": list(RA.MANEUVER_FEATURE_NAMES),
        "init_score": round(init_score, 8),
        "learning_rate": float(clf.learning_rate),
        "platt_a": round(float(platt_a), 8),
        "platt_b": round(float(platt_b), 8),
        "n_trees": len(trees_json),
        "trees": trees_json,
        "metadata": dict(metadata),
    }


def _benchmark_closed_loop(seeds: Sequence[int], model_path: Path) -> Dict[str, Any]:
    """Run closed-loop 3D rollout simulations on held-out gauntlets verifying 0 collisions."""
    collisions = 0
    reached = 0
    min_clearances: List[float] = []
    vert_excursions: List[float] = []

    for seed in seeds:
        omap, start, goal, speed = _build_random_3d_scenario(seed)
        env = RA.SafetyEnvelope3D()
        planner = RA.ReactiveGeoJsonPlanner(
            ref_lat=2.3138,
            ref_lon=102.3190,
            orb_radius_m=1.2,
            safety_margin_m=0.2,
            envelope_3d=env,
            obstacle_map_3d=omap,
            cruise_speed_mps=speed,
            use_ml_risk_scorer=True,
            ml_risk_model_path=str(model_path),
        )
        pos = start
        min_d_aniso = 99.0
        max_dz = 0.0
        for _ in range(70):
            if math.dist(pos, goal) <= 1.5:
                reached += 1
                break
            nxt, lbl = planner.plan_3d_rollout_step(pos, goal, 1.0, speed_mps=speed)
            hx, hy = nxt[0] - pos[0], nxt[1] - pos[1]
            step_speed = 0.0 if lbl == "HOVER_BRAKE" or math.hypot(hx, hy) < 1e-3 else speed
            h_vec = (hx, hy) if math.hypot(hx, hy) > 1e-6 else (1.0, 0.0)
            intruded, d_a, _, _, _, _ = omap.evaluate_point(nxt, env, heading_xy=h_vec, speed_mps=step_speed)
            if intruded:
                collisions += 1
            if d_a is not None:
                min_d_aniso = min(min_d_aniso, float(d_a))
            max_dz = max(max_dz, abs(nxt[2] - start[2]))
            planner._advance_heading(pos, nxt)
            if math.dist(nxt, pos) < 1e-3:
                break
            pos = nxt
        min_clearances.append(min_d_aniso)
        vert_excursions.append(max_dz)

    return {
        "scenarios_tested": len(seeds),
        "collisions": collisions,
        "collision_free_rate_pct": round(100.0 * (len(seeds) - min(collisions, len(seeds))) / max(1, len(seeds)), 1),
        "goals_reached": reached,
        "min_anisotropic_clearance": round(min(min_clearances), 3) if min_clearances else None,
        "mean_vertical_excursion_m": round(float(np.mean(vert_excursions)), 3) if vert_excursions else 0.0,
    }


def train_and_export_risk_model(
    *,
    model_out: Path = DEFAULT_MODEL_PATH,
    metrics_out: Path = DEFAULT_METRICS_PATH,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    train_seeds = list(range(101, 117))  # 16 scenarios
    cal_seeds = [201, 202, 203]          # 3 calibration scenarios
    test_seeds = [301, 302, 303, 304, 305]  # 5 strictly unseen scenarios

    X_train, y_train = _collect_rollout_dataset(train_seeds)
    X_cal, y_cal = _collect_rollout_dataset(cal_seeds)
    X_test, y_test = _collect_rollout_dataset(test_seeds)

    clf = GradientBoostingClassifier(
        n_estimators=40,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.85,
        min_samples_leaf=10,
        random_state=42,
    )
    clf.fit(X_train, y_train)

    raw_cal = clf.decision_function(X_cal).reshape(-1, 1)
    platt = LogisticRegression(max_iter=300, random_state=42)
    platt.fit(raw_cal, y_cal)
    platt_a = float(platt.coef_[0, 0])
    platt_b = float(platt.intercept_[0])

    payload = _export_gbdt_json(
        clf,
        platt_a=platt_a,
        platt_b=platt_b,
        metadata={
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_train": int(len(X_train)),
            "n_cal": int(len(X_cal)),
            "n_test": int(len(X_test)),
        },
    )
    pure = RA.PureJsonRiskGBDT(payload)
    sk_probs = platt.predict_proba(clf.decision_function(X_test).reshape(-1, 1))[:, 1]
    pure_probs = np.array([pure.predict_safe_prob(r.tolist()) for r in X_test], dtype=np.float64)
    parity_err = float(np.max(np.abs(sk_probs - pure_probs)))
    if parity_err > 1e-4:
        raise RuntimeError(f"PureJsonRiskGBDT parity mismatch: {parity_err:.6e}")

    t_lat = time.perf_counter()
    for r in X_test:
        pure.predict_safe_prob(r.tolist())
    us_per_cand = round(1e6 * (time.perf_counter() - t_lat) / max(1, len(X_test)), 2)

    model_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    model_out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    closed_loop = _benchmark_closed_loop(test_seeds, model_out)
    preds = (pure_probs >= 0.5).astype(np.int32)

    feat_imp = {
        name: round(float(imp), 4)
        for name, imp in sorted(
            zip(RA.MANEUVER_FEATURE_NAMES, clf.feature_importances_),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }

    metrics: Dict[str, Any] = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_duration_s": round(time.perf_counter() - t0, 2),
        "model": "Safety-Shielded Maneuver Risk GBDT (Pure-JSON Stdlib) + Depth-Anything-V2-Small Adapter",
        "split_strategy": "Strict scenario-level holdout (16 train / 3 cal / 5 unseen 3D gauntlets)",
        "n_train": int(len(X_train)),
        "n_cal": int(len(X_cal)),
        "n_test": int(len(X_test)),
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, pure_probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, pure_probs)), 4),
            "brier": round(float(brier_score_loss(y_test, pure_probs)), 4),
        },
        "closed_loop_safety": closed_loop,
        "runtime_verification": {
            "pure_json_parity_max_err": round(parity_err, 8),
            "pure_stdlib_latency_us_per_candidate": us_per_cand,
            "n_trees": payload["n_trees"],
        },
        "feature_importances": feat_imp,
    }
    metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Module C Safety-Shielded Maneuver Risk Model Trainer")
    ap.add_argument("action", choices=["train", "evaluate"], default="train", nargs="?")
    args = ap.parse_args(argv)
    if args.action == "evaluate" and DEFAULT_METRICS_PATH.is_file():
        m = json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    else:
        m = train_and_export_risk_model()
    mm = m["metrics"]
    cl = m["closed_loop_safety"]
    rv = m["runtime_verification"]
    print(f"[Module C Risk Model] Trained at {m['trained_at']} ({m['train_duration_s']}s)")
    print(
        f"  Holdout (n={m['n_test']}): Acc={mm['accuracy']:.4f}, F1={mm['f1']:.4f}, "
        f"ROC-AUC={mm['roc_auc']:.4f}, Brier={mm['brier']:.4f}"
    )
    print(
        f"  Closed-loop ({cl['scenarios_tested']} gauntlets): Collisions={cl['collisions']} "
        f"({cl['collision_free_rate_pct']}% safe), Goals={cl['goals_reached']}/{cl['scenarios_tested']}, "
        f"MinClearance={cl['min_anisotropic_clearance']}, Latency={rv['pure_stdlib_latency_us_per_candidate']} us/cand"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
