# Module D — Solar Plant & Inverter Analytics

Module D provides historical solar plant performance analytics, daily cluster classification, inverter health summaries, underperformance detection, and energy regression benchmark diagnostics.

---

## Contents

| Path | Purpose |
|---|---|
| [`module_d_backup.py`](module_d_backup.py) | Streamlit visualization panel rendered in **Mission History → Module D Plant Analytics** (core analytics logic preserved intact) |
| `data/clustered_energy_daily_final.xlsx` | Daily clustered solar energy output workbook |
| `data/daily_cluster_input.csv` | Input features for daily operational clustering |
| `data/inverter_health_summary.csv` | Per-inverter health classification & metrics |
| `data/underperf_days.csv` | Detected underperforming days across inverter arrays |
| `data/overall_summary.json` | Plant-level anomaly & energy summary statistics |
| `data/test_predictions_all.csv` | Energy regression model test predictions |
| `data/model_comparison.csv` | Regression model evaluation comparison table |
| `data/benchmark_summary.csv` | Classifier benchmark summary metrics |

---

## Dashboard Integration

`dashboard/services/health_service.py` actively verifies all 8 dataset files inside `module_d/data/` and reports `Module D (Plant Analytics)` status on the **System Health** page and global header.
