# Module A — Solar Panel & Condition Detection (YOLO26n Cascade)

Module A detects solar panels from aerial drone imagery and classifies their visible condition using a two-stage YOLO26n cascade with batched Stage-2 inference, a resolution quality gate (`min_crop_px=24`), optional 2×2 SAHI-style tiling, and post-hoc temperature calibration.

---

## Contents

| File | Purpose |
|---|---|
| [`module_a_pipeline.py`](module_a_pipeline.py) | Inference engine (`ModuleAInference`), batched Stage-2 crop inference + `min_crop_px=24` gate + `crop_pad_ratio=0.12`, optional 2×2 SAHI tiling (`slice_image_tiles`, `merge_tiled_boxes`), post-hoc temperature scaling (`apply_temperature_scaling`), EXIF GPS & DJI XMP parser, and direct `module_b` bridge (`stream_to_module_b`) |
| [`evaluate_module_a.py`](evaluate_module_a.py) | Offline batch audit, live Stage-1 (`kwmk/solar_panel_dataset`) Ultralytics `.val()` + 4K SAHI-vs-single-pass benchmark, Stage-2 (`SIL-IoT / SPDD-3K`) zero-copy 7-class alignment + NLL temperature calibration on `val` & holdout evaluation on unseen `test` |
| `models/calibration.json` | Active post-hoc calibration (`source="spdd3k_val_calibrated"`, `T=4.0`, `stage2_imgsz=640`, per-class thresholds) |
| `models/module_a_metrics.json` | Saved offline audit, Stage-1 UAV metrics, Stage-2 SPDD-3K holdout metrics & calibration diagnostics |
| `solar_panel_model_best.pt` | Model 1 weights — single-class solar panel detector (`0: solar-panels`, 2.53M params) |
| `solar_defect_model_best.pt` | Model 2 weights — 7-class condition detector (`0..6`, 2.54M params) |
| `module_a_all_results.json` | Recorded batch inference detections paired with flight telemetry |
| `Solar_AI_Environment.ipynb` | Original training and experiment notebook |

---

## Condition Mapping & Quality Gating

- **Model 1 (`MODEL1_CONF = 0.25`, optional `tiled=True` 2×2 SAHI):** Locates solar panel bounding boxes.
- **Crop Quality Gate (`min_crop_px = 24`, `crop_pad_ratio = 0.12`):** Sub-24 px crops skip Stage-2 and are marked `Uncertain` (`skip_reason="crop_too_small"`) to prevent upscaling hallucinations (prevents **13 low-res `Damaged` false positives** on the recorded batch, where 24/38 crops are `<24 px`).
- **Model 2 (`MODEL2_CONF = 0.10`, `stage2_imgsz = 640`, calibrated via `models/calibration.json`):**
  - `Non Defective` → `Normal` (calibrated threshold `0.60`)
  - `Bird Drop`, `Dusty` → `Dirty or soiled` (calibrated threshold `0.35`)
  - `Defective`, `Electrical Damage`, `Physical Damage` → `Damaged` (calibrated threshold `0.60`)
  - `Snow` (excluded) or below calibrated threshold → `Uncertain` (`condition = None`)

---

## Live Validation & Calibration Results

| Benchmark | Split | Key Metrics |
|---|---|---|
| **Stage 1** (`kwmk/solar_panel_dataset`, 4K/5K UAV RGB) | 149 valid `val` frames (418 GT panels) | `mAP@50=0.1883`, `mAP@50-95=0.1087`, `P=0.3962`, `R=0.2632` (`63.4 ms/frame` CPU) |
| **Stage 1 SAHI 2×2 Tiling** (60 4K UAV frames, 238 GT panels) | `val` subset | Recall `@ IoU≥0.50`: `0.2857 → 0.4412` (**`+15.55%`** recall gain on small aerial panels) |
| **Stage 2 Box Val** (`SIL-IoT / SPDD-3K` 7-class aligned) | 300 unseen `test` frames (2,104 GT boxes) | `P=0.6835`, `R=0.2370`, `mAP@50=0.2225`, `mAP@50-95=0.1977` (`43.3 ms/frame` CPU) |
| **Stage 2 Post-Hoc Calibration** (`T=4.0` fitted on `val=300`) | 338 unseen `test` panel units | `ECE: 0.5146 → 0.3133` (**`-39.1%`**), `NLL: 1.1855 → 0.7605` (**`-35.8%`**), Binary Fault Precision **`96.59%`**, Selective 3-Class Acc `47.37%` (`50.6%` coverage) |

*(Downloaded validation images under `module_a/validation_data/` are gitignored.)*

---

## CLI Usage

```bash
# Run offline audit + live validation & post-hoc calibration (auto-discovers validation_data/)
python module_a/evaluate_module_a.py

# Convert batch results JSON + Module C telemetry CSV to schema "1.0" packets
python module_a/module_a_pipeline.py batch --telemetry module_c/data/2_drone_telemetry_per_frame.csv --out outputs/packets.jsonl

# Stream real aerial images directly into module_b/module_b_edge.py
python module_a/module_a_pipeline.py run-b --images img1.jpg img2.jpg --telemetry module_c/data/2_drone_telemetry_per_frame.csv --mission outputs/mission.json --out outputs
```

To run the full configurable workflow (custom AOI, camera optics, overlap, pre-gating), use [`pipeline/run_current_pipeline.py`](../pipeline/README.md).
