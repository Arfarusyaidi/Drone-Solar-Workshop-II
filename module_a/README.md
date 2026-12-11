# Module A – Universal Object and Target Detection

## Overview
Module A is responsible for detecting solar panels from drone images and analysing their visible conditions.

## Models
- Model 1: Solar Panel Detection
- Model 2: Solar Panel Condition Detection

## Final Condition Categories
- Normal
- Damaged
- Dirty or soiled

Predictions are accepted when their confidence is at least 0.50. Otherwise, the panel is marked as Uncertain. Snow is excluded from the final output.

## Output
The module generates JSON results containing:
- Image ID
- Panel ID
- Condition
- Classification status
- Confidence score
- Bounding-box coordinates

The JSON output is intended for integration with Module B.
