---
name: module-a-validation
description: >-
  Runs Module A YOLO26n offline audits, live RGB validation against kwmk/solar_panel_dataset
  (Stage 1) and SIL-IoT/SPDD-3K (Stage 2), 4K SAHI tiling comparisons, and post-hoc NLL
  temperature calibration. Use when validating, recalibrating, or swapping Module A weights.
---

# Module A Validation & Calibration Runbook

## Prerequisites (Windows)
- Use `C:\Users\ASUS\AppData\Local\Python\bin\python.exe` if bare `python` hits the Store alias.
- Redirect Ultralytics config to a writable temp folder:
  `$env:YOLO_CONFIG_DIR = "$env:TEMP\ultralytics_cfg"`

## Steps
1. Ensure validation data lives under gitignored `module_a/validation_data/` (`kwmk_solar_panel_val/` and `spdd3k/`).
2. Run the evaluation & calibration harness from the repository root (`WORKSHOP-II-main/WORKSHOP-II-main/`):
   `& "C:\Users\ASUS\AppData\Local\Python\bin\python.exe" module_a/evaluate_module_a.py`
   - Auto-discovers `kwmk_solar_panel_val/data.yaml` (Stage-1 `.val()` + 4K 2×2 SAHI vs single-pass comparison).
   - Builds zero-copy NTFS hardlinked `spdd3k_7cls/` (`bird_drop -> 0`, `cracked -> 1`, `dusty -> 2`, `panel -> 4: Non Defective` only when no defect center lies inside it).
   - Fits post-hoc temperature scaling `T*` and per-class thresholds strictly on `val` (300 frames) and verifies `ECE`/`NLL` and fault precision on unseen `test` (300 frames).
   - Outputs `module_a/models/module_a_metrics.json` and `module_a/models/calibration.json`.
3. Verify end-to-end health & reliability:
   `& "C:\Users\ASUS\AppData\Local\Python\bin\python.exe" tests/test_ai_reliability_suite.py`
4. Optional: To evaluate different datasets, pass `--panel-data <yaml>` and/or `--defect-data <yaml>`.

## Known Gotchas
- `Solar-panels-taxvb` (Roboflow) is thermal IR, not RGB; `solar-panel-t6sxh` applies grayscale + static crops.
- `module_a_pipeline.py` automatically reads `stage2_imgsz`, `temperature`, and `class_thresholds` from `module_a/models/calibration.json`.
