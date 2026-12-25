#!/usr/bin/env python3
"""
plant_ml_engine.py — Live Trainable & Runnable Solar Plant Analytics ML Engine (Module D)
=========================================================================================
Turns Module D from static saved CSV outputs into a live, leakage-free scikit-learn ML
subsystem covering three real operational tasks:

  1. Next-Day Inverter Underperformance Classifier (strictly causal lag features from
     `underperf_days.csv`, temporal holdout split 2024-06-01..24 -> 2024-06-25..30,
     zero same-day Perf_Ratio leakage).
  2. Cluster Daily Energy Forecast Regressor (weather + lag energy features from
     `test_predictions_all.csv`, temporal holdout split, excluding pre-baked `y_pred_*`).
  3. Unsupervised Cluster Anomaly Detector (`IsolationForest` over weather-normalized
     cluster output ratios from `daily_cluster_input.csv`) ranking priority drone targets.

CLI Usage:
  python module_d/plant_ml_engine.py train
  python module_d/plant_ml_engine.py evaluate
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODULE_D_DIR = Path(__file__).resolve().parent
DATA_DIR = MODULE_D_DIR / "data"
MODELS_DIR = MODULE_D_DIR / "models"
DEFAULT_BUNDLE_PATH = MODELS_DIR / "plant_ml_bundle.joblib"
DEFAULT_METRICS_PATH = MODELS_DIR / "plant_ml_metrics.json"

CLASSIFIER_NUM_FEATURES = [
    "lag1_energy_kWh",
    "lag2_energy_kWh",
    "lag1_perf_ratio",
    "lag2_perf_ratio",
    "roll3_perf_ratio",
    "roll7_perf_ratio",
    "lag1_underperf_flag",
    "roll3_underperf_count",
    "roll7_underperf_count",
    "cluster_median_lag1_kWh",
    "weekday",
]
CLASSIFIER_CAT_FEATURES = ["Cluster"]

REGRESSOR_NUM_FEATURES = [
    "Irradiance_Whm2",
    "Irradiance_max_Wm2",
    "Ambient_mean",
    "Ambient_max",
    "PVTemp_mean",
    "PVTemp_max",
    "lag1_kWh",
    "lag2_kWh",
    "roll3_kWh",
    "roll7_kWh",
    "weekday",
    "is_weekend",
]
REGRESSOR_CAT_FEATURES = ["Cluster"]


def _resolve_data_file(filename: str, data_dir: Optional[Path] = None) -> Path:
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    for cand in (base / filename, MODULE_D_DIR / "data" / filename, MODULE_D_DIR / filename):
        if cand.is_file():
            return cand
    return base / filename


def build_causal_underperf_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Build strictly causal next-day forecasting features for each `(Cluster, Inverter)`.
    Every feature on day `t` uses ONLY observations from days `<= t - 1` (zero same-day
    `Energy_kWh` or `Perf_Ratio` leakage into `Underperf_Flag`).
    """
    df = df_raw.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Cluster", "Inverter", "Date"]).reset_index(drop=True)
    grp = df.groupby(["Cluster", "Inverter"], sort=False)

    df["lag1_energy_kWh"] = grp["Energy_kWh"].shift(1)
    df["lag2_energy_kWh"] = grp["Energy_kWh"].shift(2)
    df["lag1_perf_ratio"] = grp["Perf_Ratio"].shift(1)
    df["lag2_perf_ratio"] = grp["Perf_Ratio"].shift(2)
    df["roll3_perf_ratio"] = grp["Perf_Ratio"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    df["roll7_perf_ratio"] = grp["Perf_Ratio"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    df["lag1_underperf_flag"] = grp["Underperf_Flag"].shift(1)
    df["roll3_underperf_count"] = grp["Underperf_Flag"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).sum())
    df["roll7_underperf_count"] = grp["Underperf_Flag"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum())
    df["cluster_median_lag1_kWh"] = grp["Cluster_Median_kWh"].shift(1)
    df["weekday"] = df["Date"].dt.day_of_week.astype(float)

    # Drop the first 2 days per inverter where lag1/lag2 are undefined
    feat_df = df.dropna(subset=["lag1_energy_kWh", "lag2_energy_kWh", "lag1_perf_ratio"]).reset_index(drop=True)
    return feat_df


def _make_preprocessor(num_cols: List[str], cat_cols: List[str], *, dense_ohe: bool = False) -> ColumnTransformer:
    num_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense_ohe)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def _train_underperf_classifier(
    underperf_df: pd.DataFrame,
) -> Tuple[Pipeline, Dict[str, Any], List[Dict[str, Any]]]:
    feat_df = build_causal_underperf_features(underperf_df)
    dates = sorted(feat_df["Date"].unique())
    # Temporal 80/20 holdout split (strictly future dates in test set -> zero leakage)
    split_idx = max(1, int(round(len(dates) * 0.80)))
    split_date = dates[min(split_idx, len(dates) - 1)]

    train_df = feat_df[feat_df["Date"] < split_date].copy()
    test_df = feat_df[feat_df["Date"] >= split_date].copy()
    if train_df.empty or test_df.empty:
        cut = max(1, int(len(feat_df) * 0.80))
        train_df, test_df = feat_df.iloc[:cut].copy(), feat_df.iloc[cut:].copy()

    cols = CLASSIFIER_NUM_FEATURES + CLASSIFIER_CAT_FEATURES
    X_train, y_train = train_df[cols], train_df["Underperf_Flag"].astype(int).to_numpy()
    X_test, y_test = test_df[cols], test_df["Underperf_Flag"].astype(int).to_numpy()

    candidates = {
        "RandomForest": Pipeline(
            [
                ("prep", _make_preprocessor(CLASSIFIER_NUM_FEATURES, CLASSIFIER_CAT_FEATURES, dense_ohe=True)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=140,
                        max_depth=10,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("prep", _make_preprocessor(CLASSIFIER_NUM_FEATURES, CLASSIFIER_CAT_FEATURES, dense_ohe=True)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=140,
                        max_depth=6,
                        learning_rate=0.06,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "LogisticRegression": Pipeline(
            [
                ("prep", _make_preprocessor(CLASSIFIER_NUM_FEATURES, CLASSIFIER_CAT_FEATURES, dense_ohe=True)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=500,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    leaderboard: List[Dict[str, Any]] = []
    fitted: Dict[str, Pipeline] = {}
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
        roc = float(roc_auc_score(y_test, proba)) if len(np.unique(y_test)) > 1 else 0.0
        pr = float(average_precision_score(y_test, proba)) if len(np.unique(y_test)) > 1 else 0.0
        leaderboard.append(
            {
                "model": name,
                "accuracy": round(float(accuracy_score(y_test, pred)), 4),
                "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
                "roc_auc": round(roc, 4),
                "pr_auc": round(pr, 4),
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
            }
        )

    leaderboard.sort(key=lambda r: (r["f1"], r["pr_auc"], r["accuracy"]), reverse=True)
    best_row = leaderboard[0]
    best_model = fitted[best_row["model"]]

    meta = {
        "best_model": best_row["model"],
        "task": "Next-day inverter underperformance risk (leakage-free lag features)",
        "split_strategy": f"Temporal holdout (train < {str(split_date)[:10]}, test >= {str(split_date)[:10]})",
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "positive_rate_test_pct": round(100.0 * float(y_test.mean()), 2),
        "metrics": best_row,
        "leaderboard": leaderboard,
        "features": cols,
        "clusters": sorted(feat_df["Cluster"].astype(str).unique().tolist()),
    }
    return best_model, meta, leaderboard


def _train_energy_regressor(
    reg_df_raw: pd.DataFrame,
) -> Tuple[Pipeline, Dict[str, Any], List[Dict[str, Any]]]:
    df = reg_df_raw.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Date", "Cluster"]).reset_index(drop=True)
    dates = sorted(df["Date"].unique())

    # Temporal split: first ~67% dates train, final ~33% future dates test (e.g., 4 days train, 2 days test)
    split_idx = max(1, int(round(len(dates) * 0.67)))
    split_date = dates[min(split_idx, len(dates) - 1)]
    train_df = df[df["Date"] < split_date].copy()
    test_df = df[df["Date"] >= split_date].copy()
    if train_df.empty or test_df.empty:
        cut = max(1, int(len(df) * 0.70))
        train_df, test_df = df.iloc[:cut].copy(), df.iloc[cut:].copy()

    cols = REGRESSOR_NUM_FEATURES + REGRESSOR_CAT_FEATURES
    X_train, y_train = train_df[cols], train_df["Energy_kWh"].astype(float).to_numpy()
    X_test, y_test = test_df[cols], test_df["Energy_kWh"].astype(float).to_numpy()

    candidates = {
        "RidgeRegression": Pipeline(
            [
                ("prep", _make_preprocessor(REGRESSOR_NUM_FEATURES, REGRESSOR_CAT_FEATURES, dense_ohe=True)),
                ("reg", Ridge(alpha=1.0, random_state=42)),
            ]
        ),
        "RandomForestRegressor": Pipeline(
            [
                ("prep", _make_preprocessor(REGRESSOR_NUM_FEATURES, REGRESSOR_CAT_FEATURES, dense_ohe=True)),
                ("reg", RandomForestRegressor(n_estimators=140, max_depth=8, random_state=42, n_jobs=-1)),
            ]
        ),
        "HistGradientBoostingRegressor": Pipeline(
            [
                ("prep", _make_preprocessor(REGRESSOR_NUM_FEATURES, REGRESSOR_CAT_FEATURES, dense_ohe=True)),
                ("reg", HistGradientBoostingRegressor(max_iter=120, max_depth=5, learning_rate=0.06, random_state=42)),
            ]
        ),
    }

    leaderboard: List[Dict[str, Any]] = []
    fitted: Dict[str, Pipeline] = {}
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        pred = pipe.predict(X_test)
        mae = float(mean_absolute_error(y_test, pred))
        rmse = float(root_mean_squared_error(y_test, pred))
        r2 = float(r2_score(y_test, pred))
        denom = np.maximum(1.0, np.abs(y_test))
        mape = float(np.mean(np.abs((y_test - pred) / denom)) * 100.0)
        leaderboard.append(
            {
                "model": name,
                "r2": round(r2, 4),
                "mae_kwh": round(mae, 2),
                "rmse_kwh": round(rmse, 2),
                "mape_pct": round(mape, 2),
            }
        )

    leaderboard.sort(key=lambda r: (r["r2"], -r["mae_kwh"]), reverse=True)
    best_row = leaderboard[0]
    best_model = fitted[best_row["model"]]
    holdout_pred = best_model.predict(X_test)
    holdout_resid_std = float(np.std(y_test - holdout_pred, ddof=1)) if len(y_test) > 1 else float(best_row["rmse_kwh"])

    # Expanding-window temporal cross-validation across unique dates for small-sample honesty
    cv_maes: List[float] = []
    cv_r2s: List[float] = []
    oof_resids: List[float] = []
    if len(dates) >= 4:
        for d_idx in range(2, len(dates)):
            d_cut = dates[d_idx]
            tr_cv = df[df["Date"] < d_cut]
            te_cv = df[df["Date"] == d_cut]
            if tr_cv.empty or te_cv.empty:
                continue
            cv_pipe = Pipeline(
                [
                    ("prep", _make_preprocessor(REGRESSOR_NUM_FEATURES, REGRESSOR_CAT_FEATURES, dense_ohe=True)),
                    ("reg", Ridge(alpha=1.0, random_state=42)),
                ]
            )
            cv_pipe.fit(tr_cv[cols], tr_cv["Energy_kWh"].astype(float).to_numpy())
            p_cv = cv_pipe.predict(te_cv[cols])
            y_cv = te_cv["Energy_kWh"].astype(float).to_numpy()
            cv_maes.append(float(mean_absolute_error(y_cv, p_cv)))
            if len(y_cv) > 1 and np.std(y_cv) > 1e-6:
                cv_r2s.append(float(r2_score(y_cv, p_cv)))
            oof_resids.extend((y_cv - p_cv).tolist())
    resid_std_kwh = float(np.std(oof_resids, ddof=1)) if len(oof_resids) > 2 else holdout_resid_std

    # Keep holdout metrics strictly from the unseen future split, then refit final live estimator on all rows.
    final_model = candidates[best_row["model"]]
    final_model.fit(df[cols], df["Energy_kWh"].astype(float).to_numpy())

    meta = {
        "best_model": best_row["model"],
        "task": "Cluster daily Energy_kWh forecasting from weather & lag telemetry",
        "split_strategy": f"Temporal holdout (train < {str(split_date)[:10]}, test >= {str(split_date)[:10]})",
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_total_refit": int(len(df)),
        "metrics": best_row,
        "expanding_cv": {
            "n_folds": len(cv_maes),
            "cv_mean_mae_kwh": round(float(np.mean(cv_maes)), 2) if cv_maes else None,
            "cv_mean_r2": round(float(np.mean(cv_r2s)), 4) if cv_r2s else None,
            "residual_std_kwh": round(resid_std_kwh, 2),
        },
        "small_sample_note": (
            f"Trained on {len(df)} cluster-days ({len(dates)} dates); 90% prediction intervals "
            f"(+/- {round(1.645 * resid_std_kwh, 0):.0f} kWh) are reported alongside point forecasts."
        ),
        "leaderboard": leaderboard,
        "features": cols,
        "clusters": sorted(df["Cluster"].astype(str).unique().tolist()),
        "feature_medians": {c: round(float(df[c].median()), 3) for c in REGRESSOR_NUM_FEATURES},
    }
    return final_model, meta, leaderboard


def _train_cluster_anomaly_detector(
    cluster_df_raw: pd.DataFrame,
    underperf_df: pd.DataFrame,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Train a persisted `Pipeline(StandardScaler -> IsolationForest)` on weather-normalized
    daily cluster performance ratios (cluster kWh / daily plant median kWh).

    Applies directional reliability gating so ONLY underperforming anomalous clusters are
    dispatched as `P1 — Dispatch Drone` (high-output outliers like CLUSTER13 are labeled
    `Outlier (High Output — Verify Meter)` instead of wasting a drone sortie).
    """
    cdf = cluster_df_raw.copy()
    cluster_cols = [c for c in cdf.columns if str(c).upper().startswith("CLUSTER")]
    vals = cdf[cluster_cols].apply(pd.to_numeric, errors="coerce")
    daily_med = vals.median(axis=1).replace(0.0, np.nan)
    ratios = vals.div(daily_med, axis=0).fillna(1.0)

    # Build per-cluster summary profile features
    inv_stats = (
        underperf_df.groupby("Cluster", as_index=False)
        .agg(
            underperf_rate=("Underperf_Flag", "mean"),
            mean_perf_ratio=("Perf_Ratio", "mean"),
            p10_perf_ratio=("Perf_Ratio", lambda s: float(np.percentile(s, 10))),
        )
        .set_index("Cluster")
    )

    rows: List[Dict[str, Any]] = []
    for cname in cluster_cols:
        col_r = ratios[cname].to_numpy(dtype=np.float64)
        u_rate = float(inv_stats.loc[cname, "underperf_rate"]) if cname in inv_stats.index else 0.0
        mean_pr = float(inv_stats.loc[cname, "mean_perf_ratio"]) if cname in inv_stats.index else float(np.mean(col_r))
        p10_pr = float(inv_stats.loc[cname, "p10_perf_ratio"]) if cname in inv_stats.index else float(np.percentile(col_r, 10))
        rows.append(
            {
                "Cluster": cname,
                "mean_rel_output": round(float(np.mean(col_r)), 4),
                "min_rel_output": round(float(np.min(col_r)), 4),
                "std_rel_output": round(float(np.std(col_r)), 4),
                "underperf_rate_pct": round(100.0 * u_rate, 2),
                "mean_perf_ratio": round(mean_pr, 4),
                "p10_perf_ratio": round(p10_pr, 4),
            }
        )

    prof_df = pd.DataFrame(rows)
    feat_cols = ["mean_rel_output", "min_rel_output", "std_rel_output", "underperf_rate_pct", "p10_perf_ratio"]
    X = prof_df[feat_cols].to_numpy(dtype=np.float64)

    iso_pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            ("iso", IsolationForest(n_estimators=160, contamination=0.20, random_state=42)),
        ]
    )
    iso_pipe.fit(X)
    raw_scores = -iso_pipe.decision_function(X)  # higher = more anomalous
    preds = iso_pipe.predict(X)  # -1 = anomaly, 1 = normal

    # Normalize anomaly score 0..100 for intuitive operator priority ranking
    s_min, s_max = float(raw_scores.min()), float(raw_scores.max())
    span = max(1e-6, s_max - s_min)
    prof_df["anomaly_score_0_100"] = [round(100.0 * float((s - s_min) / span), 1) for s in raw_scores]
    prof_df["is_statistical_outlier"] = [bool(p == -1) for p in preds]

    # Directional fault gating: only underperforming outliers trigger drone dispatch!
    is_underperf_list: List[bool] = []
    priority_list: List[str] = []
    for is_out, m_rel, min_rel, ur, sc in zip(
        prof_df["is_statistical_outlier"],
        prof_df["mean_rel_output"],
        prof_df["min_rel_output"],
        prof_df["underperf_rate_pct"],
        prof_df["anomaly_score_0_100"],
    ):
        underperforming = (float(m_rel) < 0.97) or (float(min_rel) < 0.94) or (float(ur) >= 15.0)
        is_fault = bool((is_out and underperforming) or float(ur) >= 15.0)
        is_underperf_list.append(is_fault)
        if is_fault:
            priority_list.append("P1 — Dispatch Drone")
        elif is_out and not underperforming:
            priority_list.append("Outlier (High Output — Verify Meter)")
        elif float(sc) >= 55.0 and underperforming:
            priority_list.append("P2 — Monitor")
        else:
            priority_list.append("Normal")

    prof_df["is_anomaly"] = is_underperf_list
    prof_df["priority"] = priority_list
    prof_df = prof_df.sort_values(["is_anomaly", "anomaly_score_0_100", "underperf_rate_pct"], ascending=False).reset_index(drop=True)

    high_out = prof_df[prof_df["priority"].str.startswith("Outlier")]["Cluster"].tolist()
    meta = {
        "model": "Pipeline(StandardScaler -> IsolationForest) + Directional Underperformance Gate",
        "feature_cols": feat_cols,
        "n_clusters": int(len(prof_df)),
        "flagged_clusters": prof_df[prof_df["is_anomaly"]]["Cluster"].tolist(),
        "high_output_outliers": high_out,
        "cluster_rankings": prof_df.to_dict("records"),
    }
    return iso_pipe, meta


def train_and_save_plant_models(
    *,
    data_dir: Optional[Path] = None,
    bundle_path: Optional[Path] = None,
    metrics_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train all 3 live Module D ML models from `module_d/data/` and persist bundle + JSON metrics."""
    t0 = time.perf_counter()
    u_path = _resolve_data_file("underperf_days.csv", data_dir)
    r_path = _resolve_data_file("test_predictions_all.csv", data_dir)
    c_path = _resolve_data_file("daily_cluster_input.csv", data_dir)

    for req_p in (u_path, r_path, c_path):
        if not req_p.is_file():
            raise FileNotFoundError(f"Required Module D dataset not found: {req_p}")

    u_df = pd.read_csv(u_path)
    r_df = pd.read_csv(r_path)
    c_df = pd.read_csv(c_path)

    clf_model, clf_meta, _ = _train_underperf_classifier(u_df)
    reg_model, reg_meta, _ = _train_energy_regressor(r_df)
    iso_model, iso_meta = _train_cluster_anomaly_detector(c_df, u_df)

    # Also store latest per-(Cluster, Inverter) history snapshot for 1-click live risk lookup
    feat_df = build_causal_underperf_features(u_df)
    latest_inv = (
        feat_df.sort_values("Date")
        .groupby(["Cluster", "Inverter"], as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
    X_latest = latest_inv[CLASSIFIER_NUM_FEATURES + CLASSIFIER_CAT_FEATURES]
    latest_inv["risk_prob"] = clf_model.predict_proba(X_latest)[:, 1]
    latest_inv["risk_pct"] = (latest_inv["risk_prob"] * 100.0).round(1)
    top_risk_inverters = (
        latest_inv[["Cluster", "Inverter", "Date", "lag1_perf_ratio", "roll7_perf_ratio", "roll7_underperf_count", "risk_pct"]]
        .sort_values("risk_pct", ascending=False)
        .head(25)
    )
    top_risk_inverters["Date"] = top_risk_inverters["Date"].dt.strftime("%Y-%m-%d")

    train_s = round(time.perf_counter() - t0, 2)
    trained_at = time.strftime("%Y-%m-%d %H:%M:%S")

    metrics_payload: Dict[str, Any] = {
        "trained_at": trained_at,
        "train_duration_s": train_s,
        "sklearn_version": getattr(__import__("sklearn"), "__version__", "unknown"),
        "legacy_benchmark_warning": (
            "Static legacy CSVs (benchmark_summary.csv acc=1.0, model_comparison.csv R2=0.9996, "
            "overall_summary.json 65.2% anomaly rate) are preserved as archived historical artifacts only "
            "and are superseded by these strictly causal temporal-holdout models."
        ),
        "classifier": clf_meta,
        "regressor": reg_meta,
        "anomaly": iso_meta,
        "top_risk_inverters": top_risk_inverters.to_dict("records"),
    }

    b_path = Path(bundle_path) if bundle_path is not None else DEFAULT_BUNDLE_PATH
    m_path = Path(metrics_path) if metrics_path is not None else DEFAULT_METRICS_PATH
    b_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "classifier": clf_model,
        "regressor": reg_model,
        "cluster_anomaly": iso_model,
        "metrics": metrics_payload,
    }
    joblib.dump(bundle, b_path)
    m_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def check_bundle_sklearn_version(bundle: Mapping[str, Any]) -> Tuple[bool, str, str]:
    """Compare the scikit-learn version recorded in a Module D bundle against runtime sklearn."""
    runtime_ver = str(getattr(__import__("sklearn"), "__version__", "unknown"))
    saved_ver = str(((bundle.get("metrics") or {}).get("sklearn_version")) or "unknown")
    ok = saved_ver != "unknown" and saved_ver == runtime_ver
    return ok, saved_ver, runtime_ver


def load_plant_ml_bundle(
    *,
    bundle_path: Optional[Path] = None,
    auto_train: bool = True,
) -> Dict[str, Any]:
    """Load saved live ML bundle (training automatically on first run if `auto_train=True`)."""
    b_path = Path(bundle_path) if bundle_path is not None else DEFAULT_BUNDLE_PATH
    if not b_path.is_file():
        if not auto_train:
            raise FileNotFoundError(f"Module D ML bundle not found: {b_path}")
        train_and_save_plant_models(bundle_path=b_path)
    bundle = joblib.load(b_path)
    if isinstance(bundle, Mapping):
        ok, saved_ver, runtime_ver = check_bundle_sklearn_version(bundle)
        if not ok and saved_ver != "unknown":
            warnings.warn(
                f"Module D bundle was trained with scikit-learn {saved_ver}, "
                f"but runtime is {runtime_ver}. Retrain or align scikit-learn versions to avoid pickle drift.",
                UserWarning,
                stacklevel=2,
            )
    return bundle


def read_saved_metrics(metrics_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    m_path = Path(metrics_path) if metrics_path is not None else DEFAULT_METRICS_PATH
    if not m_path.is_file():
        return None
    try:
        return json.loads(m_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def predict_inverter_underperf_risk(
    bundle: Mapping[str, Any],
    *,
    cluster: str = "CLUSTER01",
    lag1_perf_ratio: float = 0.95,
    lag2_perf_ratio: float = 0.97,
    roll3_perf_ratio: float = 0.96,
    roll7_perf_ratio: float = 0.98,
    lag1_energy_kwh: float = 110.0,
    lag2_energy_kwh: float = 115.0,
    cluster_median_lag1_kwh: float = 118.0,
    lag1_underperf_flag: int = 0,
    roll3_underperf_count: int = 0,
    roll7_underperf_count: int = 0,
    weekday: int = 2,
) -> Dict[str, Any]:
    """Run live inference for next-day inverter underperformance risk."""
    row = pd.DataFrame(
        [
            {
                "lag1_energy_kWh": float(lag1_energy_kwh),
                "lag2_energy_kWh": float(lag2_energy_kwh),
                "lag1_perf_ratio": float(lag1_perf_ratio),
                "lag2_perf_ratio": float(lag2_perf_ratio),
                "roll3_perf_ratio": float(roll3_perf_ratio),
                "roll7_perf_ratio": float(roll7_perf_ratio),
                "lag1_underperf_flag": float(lag1_underperf_flag),
                "roll3_underperf_count": float(roll3_underperf_count),
                "roll7_underperf_count": float(roll7_underperf_count),
                "cluster_median_lag1_kWh": float(cluster_median_lag1_kwh),
                "weekday": float(weekday),
                "Cluster": str(cluster),
            }
        ]
    )
    clf = bundle["classifier"]
    prob = float(clf.predict_proba(row)[0, 1])
    risk_pct = round(prob * 100.0, 1)
    if prob >= 0.65:
        label, action = "High Underperformance Risk", "Dispatch Drone Inspection (P1)"
    elif prob >= 0.35:
        label, action = "Elevated Risk — Monitor", "Schedule Follow-Up Check (P2)"
    else:
        label, action = "Normal Operation Expected", "Routine Monitoring"
    return {
        "cluster": str(cluster),
        "risk_prob": round(prob, 4),
        "risk_pct": risk_pct,
        "prediction": int(prob >= 0.5),
        "label": label,
        "recommended_action": action,
        "model": (bundle.get("metrics") or {}).get("classifier", {}).get("best_model", "Classifier"),
    }


def predict_cluster_energy_kwh(
    bundle: Mapping[str, Any],
    *,
    cluster: str = "CLUSTER01",
    irradiance_whm2: float = 4200.0,
    irradiance_max_wm2: float = 900.0,
    ambient_mean: float = 42.0,
    ambient_max: float = 50.0,
    pvtemp_mean: float = 35.0,
    pvtemp_max: float = 52.0,
    lag1_kwh: float = 18500.0,
    lag2_kwh: float = 18000.0,
    roll3_kwh: float = 18200.0,
    roll7_kwh: float = 16500.0,
    weekday: int = 2,
    actual_kwh: Optional[float] = None,
) -> Dict[str, Any]:
    """Run live inference for daily cluster energy forecast (and optional actual-vs-expected gap)."""
    row = pd.DataFrame(
        [
            {
                "Irradiance_Whm2": float(irradiance_whm2),
                "Irradiance_max_Wm2": float(irradiance_max_wm2),
                "Ambient_mean": float(ambient_mean),
                "Ambient_max": float(ambient_max),
                "PVTemp_mean": float(pvtemp_mean),
                "PVTemp_max": float(pvtemp_max),
                "lag1_kWh": float(lag1_kwh),
                "lag2_kWh": float(lag2_kwh),
                "roll3_kWh": float(roll3_kwh),
                "roll7_kWh": float(roll7_kwh),
                "weekday": float(weekday),
                "is_weekend": float(1 if int(weekday) >= 5 else 0),
                "Cluster": str(cluster),
            }
        ]
    )
    reg = bundle["regressor"]
    pred_kwh = max(0.0, float(reg.predict(row)[0]))
    reg_meta = (bundle.get("metrics") or {}).get("regressor") or {}
    exp_cv = reg_meta.get("expanding_cv") or {}
    resid_std = float(exp_cv.get("residual_std_kwh") or 1500.0)
    cv_mean_r2 = exp_cv.get("cv_mean_r2")
    n_total_refit = int(reg_meta.get("n_total_refit") or 0)
    n_clusters = max(1, len(reg_meta.get("clusters") or []))
    est_dates = (n_total_refit // n_clusters) if n_total_refit > 0 else 0
    small_sample_warn = bool((cv_mean_r2 is not None and float(cv_mean_r2) < 0.0) or (0 < est_dates < 14))
    ci90_half = 1.645 * max(0.0, resid_std)
    out: Dict[str, Any] = {
        "cluster": str(cluster),
        "predicted_energy_kwh": round(pred_kwh, 2),
        "pred_ci90_low_kwh": round(max(0.0, pred_kwh - ci90_half), 2),
        "pred_ci90_high_kwh": round(pred_kwh + ci90_half, 2),
        "model": reg_meta.get("best_model", "Regressor"),
        "cv_mean_r2": float(cv_mean_r2) if cv_mean_r2 is not None else None,
        "small_sample_warning": small_sample_warn,
        "small_sample_note": str(reg_meta.get("small_sample_note") or ""),
    }
    if actual_kwh is not None and math.isfinite(float(actual_kwh)) and float(actual_kwh) >= 0.0:
        act = float(actual_kwh)
        ratio = act / max(1.0, pred_kwh)
        out["actual_energy_kwh"] = round(act, 2)
        out["delta_kwh"] = round(act - pred_kwh, 2)
        out["performance_ratio"] = round(ratio, 3)
        out["underperf_alert"] = bool(ratio < 0.85)
    return out


def score_cluster_profile(
    bundle: Mapping[str, Any],
    *,
    mean_rel_output: float,
    min_rel_output: float,
    std_rel_output: float,
    underperf_rate_pct: float,
    p10_perf_ratio: float,
) -> Dict[str, Any]:
    """Score a single cluster profile live using the persisted `StandardScaler -> IsolationForest` pipeline
    with directional underperformance gating."""
    pipe = bundle["cluster_anomaly"]
    X = np.array([[mean_rel_output, min_rel_output, std_rel_output, underperf_rate_pct, p10_perf_ratio]], dtype=np.float64)
    is_out = bool(pipe.predict(X)[0] == -1)
    raw_score = float(-pipe.decision_function(X)[0])
    underperforming = (mean_rel_output < 0.97) or (min_rel_output < 0.94) or (underperf_rate_pct >= 15.0)
    is_fault = bool((is_out and underperforming) or underperf_rate_pct >= 15.0)
    if is_fault:
        priority = "P1 — Dispatch Drone"
    elif is_out and not underperforming:
        priority = "Outlier (High Output — Verify Meter)"
    else:
        priority = "Normal"
    return {
        "is_statistical_outlier": is_out,
        "is_underperforming_fault": is_fault,
        "raw_anomaly_score": round(raw_score, 4),
        "priority": priority,
    }


def score_uploaded_underperf_csv(bundle: Mapping[str, Any], df_uploaded: pd.DataFrame) -> pd.DataFrame:
    """Run live batch underperformance risk scoring on an uploaded inverter CSV."""
    required = {"Date", "Cluster", "Inverter", "Energy_kWh", "Cluster_Median_kWh", "Perf_Ratio", "Underperf_Flag"}
    missing = sorted(required - set(df_uploaded.columns))
    if missing:
        raise ValueError(f"Uploaded CSV is missing required columns: {', '.join(missing)}")
    feat_df = build_causal_underperf_features(df_uploaded)
    if feat_df.empty:
        raise ValueError("Uploaded CSV needs at least 3 daily rows per inverter to build lag features.")
    X = feat_df[CLASSIFIER_NUM_FEATURES + CLASSIFIER_CAT_FEATURES]
    probs = bundle["classifier"].predict_proba(X)[:, 1]
    out = feat_df[["Date", "Cluster", "Inverter", "lag1_perf_ratio", "roll7_perf_ratio", "roll7_underperf_count"]].copy()
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    out["Predicted_Risk_%"] = (probs * 100.0).round(1)
    out["Predicted_Flag"] = (probs >= 0.5).astype(int)
    out["Priority"] = [
        "P1 — Dispatch Drone" if p >= 0.65 else ("P2 — Monitor" if p >= 0.35 else "Normal")
        for p in probs
    ]
    return out.sort_values("Predicted_Risk_%", ascending=False).reset_index(drop=True)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Module D Live Solar Plant ML Engine")
    parser.add_argument("action", choices=["train", "evaluate"], default="train", nargs="?")
    args = parser.parse_args(argv)
    if args.action == "train":
        m = train_and_save_plant_models()
    else:
        m = read_saved_metrics() or train_and_save_plant_models()
    clf = m["classifier"]["metrics"]
    reg = m["regressor"]["metrics"]
    print(f"[Module D Live ML] Trained at {m['trained_at']} ({m['train_duration_s']}s)")
    print(
        f"  Classifier ({clf['model']}): acc={clf['accuracy']:.4f}, F1={clf['f1']:.4f}, "
        f"prec={clf['precision']:.4f}, rec={clf['recall']:.4f}, ROC-AUC={clf['roc_auc']:.4f}, PR-AUC={clf['pr_auc']:.4f}"
    )
    print(
        f"  Regressor  ({reg['model']}): R2={reg['r2']:.4f}, MAE={reg['mae_kwh']} kWh, "
        f"RMSE={reg['rmse_kwh']} kWh, MAPE={reg['mape_pct']}%"
    )
    print(f"  Anomalies  ({m['anomaly']['model']}): flagged={m['anomaly']['flagged_clusters']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
