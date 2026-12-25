#!/usr/bin/env python3
"""
promote_candidate.py — Strict Local Pareto Promotion Gate for Module A Stage-2 Checkpoints
===========================================================================================
Screens a Colab-trained Stage-2 YOLO26n candidate checkpoint against the active production
baseline on the unseen SPDD-3K test split (n=308 panel units) WITHOUT touching production
weights unless `--apply` is explicitly supplied AND every gate passes.

Strict Pareto + Anti-Degeneracy Healthy-Panel Gate:
  1. `binary_fault_f1`           >  baseline (`0.5602`)
  2. `Dirty or soiled` F1        >  baseline (`0.4818`)
  3. `Damaged` F1                >= baseline - 0.02 (`0.4104`)
  4. `ece_after`                 <= baseline (`0.2263`)
  5. `Normal` recall             >= 0.65 (prevents "always-dirty" degeneracy on 87%-faulty test)
  6. `binary_fault_precision`    >= 0.88 (prevents false-alarm inflation on healthy panels)
  7. `selective_3class_accuracy` >= baseline (`0.4803`)

On `--apply`:
  - Creates a timestamped backup under `module_a/models/backup_<YYYYMMDD_HHMMSS>/`
  - Installs candidate into `module_a/solar_defect_model_best.pt`
  - Re-runs full `evaluate_module_a.py` + `tests/test_ai_reliability_suite.py`
  - Automatically rolls back byte-for-byte from backup on any failure.

CLI Usage:
  python module_a/promote_candidate.py --candidate-weights path/to/solar_defect_candidate.pt
  python module_a/promote_candidate.py --candidate-weights path/to/solar_defect_candidate.pt --apply
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import evaluate_module_a as eval_a  # noqa: E402
import module_a_pipeline as mod_a  # noqa: E402
from prepare_spdd3k_dataset import SPDD3K_7CLS_NAMES  # noqa: E402


def _extract_test_holdout(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract `test_holdout_metrics` dict from a `module_a_metrics.json` payload."""
    ldv = metrics.get("labeled_dataset_validation") or {}
    s2 = ldv.get("stage2_defect") or {}
    op = s2.get("operational_calibration_and_holdout") or {}
    th = op.get("test_holdout_metrics")
    if not isinstance(th, Mapping):
        raise ValueError("Metrics payload is missing labeled_dataset_validation.stage2_defect.operational_calibration_and_holdout.test_holdout_metrics")
    return dict(th)


def validate_candidate_checkpoint(
    candidate_weights: Path,
    *,
    max_size_mb: float = 15.0,
    inspector: Optional[Callable[[Path], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Verify candidate `.pt` exists, fits Jetson Nano size budget, and matches the exact 7-class schema."""
    candidate_weights = Path(candidate_weights)
    if not candidate_weights.is_file():
        raise FileNotFoundError(f"Candidate checkpoint not found: {candidate_weights}")

    inspect_fn = inspector or eval_a.inspect_checkpoint_metadata
    meta = inspect_fn(candidate_weights)
    if not meta.get("exists"):
        raise FileNotFoundError(f"Candidate checkpoint unreadable: {candidate_weights}")
    if meta.get("load_error"):
        raise RuntimeError(f"Candidate checkpoint failed to load ({candidate_weights}): {meta['load_error']}")

    size_mb = float(meta.get("size_mb", candidate_weights.stat().st_size / (1024 * 1024)))
    if size_mb > max_size_mb:
        raise ValueError(f"Candidate checkpoint size {size_mb:.2f} MB exceeds Jetson Nano guard ({max_size_mb:.1f} MB)")

    raw_names = meta.get("names") or {}
    norm_names = {int(k): str(v) for k, v in dict(raw_names).items()}
    if int(meta.get("num_classes", len(norm_names))) != 7 or norm_names != SPDD3K_7CLS_NAMES:
        raise ValueError(f"Candidate class schema mismatch: expected {SPDD3K_7CLS_NAMES}, got {norm_names}")
    return dict(meta)


def evaluate_pareto_gate(
    baseline_metrics: Mapping[str, Any],
    candidate_metrics: Mapping[str, Any],
    *,
    min_normal_recall: float = 0.65,
    min_fault_precision: float = 0.88,
    max_damaged_f1_drop: float = 0.02,
) -> Dict[str, Any]:
    """Compare baseline vs. candidate unseen SPDD-3K test holdout metrics against strict Pareto + anti-degeneracy rules."""
    base_th = _extract_test_holdout(baseline_metrics)
    cand_th = _extract_test_holdout(candidate_metrics)

    base_pc = base_th.get("per_class_metrics") or {}
    cand_pc = cand_th.get("per_class_metrics") or {}

    base_bf1 = float(base_th["binary_fault_f1"])
    cand_bf1 = float(cand_th["binary_fault_f1"])

    base_bprec = float(base_th["binary_fault_precision"])
    cand_bprec = float(cand_th["binary_fault_precision"])

    base_dirty = float((base_pc.get("Dirty or soiled") or {})["f1"])
    cand_dirty = float((cand_pc.get("Dirty or soiled") or {})["f1"])

    base_damaged = float((base_pc.get("Damaged") or {})["f1"])
    cand_damaged = float((cand_pc.get("Damaged") or {})["f1"])

    base_norm_rec = float((base_pc.get("Normal") or {})["recall"])
    cand_norm_rec = float((cand_pc.get("Normal") or {})["recall"])

    base_sel_acc = float(base_th["selective_3class_accuracy"])
    cand_sel_acc = float(cand_th["selective_3class_accuracy"])

    base_ece = float(base_th["ece_after"])
    cand_ece = float(cand_th["ece_after"])

    checks: Dict[str, Dict[str, Any]] = {
        "binary_fault_f1": {
            "baseline": base_bf1,
            "candidate": cand_bf1,
            "rule": f"> {base_bf1:.4f}",
            "passed": cand_bf1 > base_bf1,
        },
        "dirty_f1": {
            "baseline": base_dirty,
            "candidate": cand_dirty,
            "rule": f"> {base_dirty:.4f}",
            "passed": cand_dirty > base_dirty,
        },
        "damaged_f1": {
            "baseline": base_damaged,
            "candidate": cand_damaged,
            "rule": f">= {base_damaged - max_damaged_f1_drop:.4f} (max drop {max_damaged_f1_drop:.2f})",
            "passed": cand_damaged >= (base_damaged - max_damaged_f1_drop - 1e-12),
        },
        "ece_after": {
            "baseline": base_ece,
            "candidate": cand_ece,
            "rule": f"<= {base_ece:.4f}",
            "passed": cand_ece <= (base_ece + 1e-12),
        },
        "normal_recall": {
            "baseline": base_norm_rec,
            "candidate": cand_norm_rec,
            "rule": f">= {min_normal_recall:.4f} (anti-degeneracy floor)",
            "passed": cand_norm_rec >= (min_normal_recall - 1e-12),
        },
        "binary_fault_precision": {
            "baseline": base_bprec,
            "candidate": cand_bprec,
            "rule": f">= {min_fault_precision:.4f} (false-alarm floor)",
            "passed": cand_bprec >= (min_fault_precision - 1e-12),
        },
        "selective_3class_accuracy": {
            "baseline": base_sel_acc,
            "candidate": cand_sel_acc,
            "rule": f">= {base_sel_acc:.4f}",
            "passed": cand_sel_acc >= (base_sel_acc - 1e-12),
        },
    }

    failed = [name for name, item in checks.items() if not item["passed"]]
    return {
        "passed": len(failed) == 0,
        "failed_checks": failed,
        "checks": checks,
    }


def format_comparison_markdown(gate_result: Mapping[str, Any]) -> str:
    """Format a readable side-by-side baseline vs. candidate Markdown summary table."""
    lines = [
        "| Check | Baseline | Candidate | Gate Rule | Status |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for name, item in (gate_result.get("checks") or {}).items():
        status = "PASS" if item.get("passed") else "FAIL"
        lines.append(
            f"| `{name}` | {item['baseline']:.4f} | {item['candidate']:.4f} | `{item['rule']}` | **{status}** |"
        )
    verdict = "PASSED — eligible for `--apply` promotion" if gate_result.get("passed") else (
        f"REJECTED — failed: {', '.join(gate_result.get('failed_checks') or [])}"
    )
    lines.append(f"\n**Verdict:** {verdict}")
    return "\n".join(lines)


def _default_verify_reliability_suite() -> Tuple[int, str]:
    env = dict(os.environ)
    env.setdefault("YOLO_CONFIG_DIR", str(Path(env.get("TEMP", "/tmp")) / "ultralytics_cfg"))
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "test_ai_reliability_suite.py")],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, output.strip()


def _atomic_copy(src: Path, dst: Path) -> None:
    """Copy `src` to `dst` via sibling temp file + `os.replace()` for atomic file replacement."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.tmp_{os.getpid()}_{time.time_ns()}")
    try:
        shutil.copy2(src, tmp_dst)
        os.replace(tmp_dst, dst)
    finally:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)


def promote_candidate(
    *,
    candidate_weights: Path,
    baseline_metrics_path: Path = mod_a.DEFAULT_METRICS_PATH,
    production_metrics_path: Optional[Path] = None,
    production_weights_path: Path = mod_a.DEFECT_WEIGHTS,
    production_calibration_path: Path = mod_a.DEFAULT_CALIBRATION_PATH,
    apply: bool = False,
    min_normal_recall: float = 0.65,
    min_fault_precision: float = 0.88,
    max_damaged_f1_drop: float = 0.02,
    eval_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    verify_fn: Optional[Callable[[], Tuple[int, str]]] = None,
    inspector: Optional[Callable[[Path], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Evaluate `candidate_weights` in isolation and compare against `baseline_metrics_path`.
    When `apply=True` and the Pareto gate passes, promotes weights with timestamped backup
    and atomic rollback if full evaluation or `tests/test_ai_reliability_suite.py` fails.
    """
    candidate_weights = Path(candidate_weights)
    baseline_metrics_path = Path(baseline_metrics_path)
    prod_metrics_path = Path(production_metrics_path) if production_metrics_path is not None else baseline_metrics_path
    production_weights_path = Path(production_weights_path)
    production_calibration_path = Path(production_calibration_path)

    ckpt_meta = validate_candidate_checkpoint(candidate_weights, inspector=inspector)
    if not baseline_metrics_path.is_file():
        raise FileNotFoundError(f"Baseline metrics not found: {baseline_metrics_path}")
    baseline_metrics = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))

    cand_dir = candidate_weights.parent
    cand_metrics_out = cand_dir / "candidate_metrics.json"
    cand_cal_out = cand_dir / "candidate_calibration.json"

    run_eval = eval_fn or eval_a.run_evaluation
    candidate_metrics = run_eval(
        defect_weights=candidate_weights,
        skip_stage1=True,
        metrics_out=cand_metrics_out,
        calibration_out=cand_cal_out,
    )

    gate = evaluate_pareto_gate(
        baseline_metrics,
        candidate_metrics,
        min_normal_recall=min_normal_recall,
        min_fault_precision=min_fault_precision,
        max_damaged_f1_drop=max_damaged_f1_drop,
    )
    table_md = format_comparison_markdown(gate)

    report: Dict[str, Any] = {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "candidate_weights": str(candidate_weights.resolve()),
        "checkpoint_metadata": ckpt_meta,
        "gate": gate,
        "comparison_markdown": table_md,
        "apply_requested": bool(apply),
        "promoted": False,
        "rolled_back": False,
        "backup_dir": None,
        "verify_returncode": None,
        "verify_output_tail": None,
    }

    if apply and gate["passed"]:
        ts = f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000:06d}"
        backup_dir = prod_metrics_path.parent / f"backup_{ts}"
        backup_dir.mkdir(parents=True, exist_ok=False)
        report["backup_dir"] = str(backup_dir)

        managed_files = [
            (production_weights_path, backup_dir / production_weights_path.name, production_weights_path.is_file()),
            (prod_metrics_path, backup_dir / prod_metrics_path.name, prod_metrics_path.is_file()),
            (production_calibration_path, backup_dir / production_calibration_path.name, production_calibration_path.is_file()),
        ]
        for prod_p, bak_p, existed in managed_files:
            if existed:
                shutil.copy2(prod_p, bak_p)

        def _rollback() -> None:
            for prod_p, bak_p, existed in managed_files:
                if existed and bak_p.is_file():
                    _atomic_copy(bak_p, prod_p)
                elif not existed and prod_p.exists():
                    prod_p.unlink(missing_ok=True)
            report["promoted"] = False
            report["rolled_back"] = True

        try:
            _atomic_copy(candidate_weights, production_weights_path)
            # Re-run full evaluation (including Stage-1) to keep production metrics & calibration 100% consistent
            run_eval(
                defect_weights=production_weights_path,
                skip_stage1=False,
                metrics_out=prod_metrics_path,
                calibration_out=production_calibration_path,
            )
            verifier = verify_fn or _default_verify_reliability_suite
            rc, verify_out = verifier()
            report["verify_returncode"] = int(rc)
            report["verify_output_tail"] = verify_out[-1500:] if verify_out else ""
            if rc != 0:
                _rollback()
            else:
                report["promoted"] = True
        except Exception as exc:
            report["verify_output_tail"] = f"Exception during promotion: {exc}"
            _rollback()

    report_path = cand_dir / "promotion_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Screen and safely promote a Colab Stage-2 candidate checkpoint")
    ap.add_argument("--candidate-weights", required=True, help="Path to downloaded solar_defect_candidate.pt")
    ap.add_argument("--baseline-metrics", default=str(mod_a.DEFAULT_METRICS_PATH))
    ap.add_argument("--production-metrics", default=str(mod_a.DEFAULT_METRICS_PATH), help="Target production metrics path updated on --apply")
    ap.add_argument("--apply", action="store_true", help="Promote candidate to production if all Pareto + reliability gates pass")
    ap.add_argument("--min-normal-recall", type=float, default=0.65)
    ap.add_argument("--min-fault-precision", type=float, default=0.88)
    ap.add_argument("--max-damaged-f1-drop", type=float, default=0.02)
    args = ap.parse_args(argv)

    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(os.environ.get("TEMP", "/tmp")) / "ultralytics_cfg"))
    res = promote_candidate(
        candidate_weights=Path(args.candidate_weights),
        baseline_metrics_path=Path(args.baseline_metrics),
        production_metrics_path=Path(args.production_metrics),
        apply=bool(args.apply),
        min_normal_recall=args.min_normal_recall,
        min_fault_precision=args.min_fault_precision,
        max_damaged_f1_drop=args.max_damaged_f1_drop,
    )
    print(res["comparison_markdown"])
    print(f"\nReport saved to: {res['report_path']}")
    if args.apply:
        if res["promoted"]:
            print(f"PROMOTED successfully. Backup saved at: {res['backup_dir']}")
            return 0
        if res["rolled_back"]:
            print(f"ROLLED BACK automatically due to verification failure! Backup preserved at: {res['backup_dir']}")
            return 1
        print("NOT PROMOTED: Pareto gate rejected candidate.")
        return 1
    return 0 if res["gate"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
