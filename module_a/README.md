# Module A — Solar Panel & Condition Detection (YOLO26n Cascade)

Module A detects solar panels from aerial drone imagery and classifies their visible condition using a two-stage YOLO26n cascade.

---

## Contents

| File | Purpose |
|---|---|
| [`module_a_pipeline.py`](module_a_pipeline.py) | Inference engine (`ModuleAInference`), EXIF GPS & DJI XMP parser, telemetry CSV normalizer, schema `"1.0"` packet builder, and direct `module_b` bridge (`stream_to_module_b`) |
| `solar_panel_model_best.pt` | Model 1 weights — single-class solar panel detector (`solar-panels`) |
| `solar_defect_model_best.pt` | Model 2 weights — 7-class condition classifier |
| `module_a_all_results.json` | Recorded batch inference detections paired with flight telemetry |
| `Solar_AI_Environment.ipynb` | Original training and experiment notebook |

---

## Condition Mapping

- **Model 1 (`MODEL1_CONF = 0.25`):** Locates solar panel bounding boxes.
- **Model 2 (`MODEL2_CONF = 0.10`, `CONDITION_CONF = 0.50`):** Evaluates cropped panel regions:
  - `Non Defective` → `Normal`
  - `Bird Drop`, `Dusty` → `Dirty or soiled`
  - `Defective`, `Electrical Damage`, `Physical Damage` → `Damaged`
  - `Snow` (excluded) or `< 0.50` confidence → `Uncertain` (`condition = None`)

---

## CLI Usage

```bash
# Convert batch results JSON + Module C telemetry CSV to schema "1.0" packets
python module_a/module_a_pipeline.py batch --telemetry module_c/data/2_drone_telemetry_per_frame.csv --out outputs/packets.jsonl

# Stream real aerial images directly into module_b/module_b_edge.py
python module_a/module_a_pipeline.py run-b --images img1.jpg img2.jpg --telemetry module_c/data/2_drone_telemetry_per_frame.csv --mission outputs/mission.json --out outputs
```

To run the full configurable workflow (custom AOI, camera optics, overlap, pre-gating), use [`pipeline/run_current_pipeline.py`](../pipeline/README.md).
