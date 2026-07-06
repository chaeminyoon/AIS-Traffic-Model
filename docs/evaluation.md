# Evaluation

## Principle

The model is trained in scaled space, but final comparison is performed in actual AIS traffic scale.

This matters because scaled loss alone does not directly explain whether the predicted grid has the right traffic volume, sparse occupancy, or spatial structure.

## Evaluation Flow

1. Load the model version and its saved scalers.
2. Load `eval_sample.npz` when available; otherwise use the validation sample.
3. Run the model and obtain scaled predictions.
4. Inverse-transform both `y_true` and `y_pred`.
5. Apply the same sparse-grid threshold used in serving.
6. Compute metrics on actual inflow/outflow grids.

## Metrics

| Metric | Meaning | Direction |
|---|---|---|
| MAE | Average absolute traffic-volume error | Lower is better |
| R2 | Global explanatory power against actual grids | Higher is better |
| SSIM | Structural similarity between actual and predicted traffic maps | Higher is better |
| Occupancy F1 | Overlap between actual and predicted traffic cells | Higher is better |
| Correlation | Spatial pattern correlation | Higher is better |

## Result Summary

| Metric | Best version | Best value | Final v16 |
|---|---:|---:|---:|
| R2 | v16 | `0.4972` | `0.4972` |
| SSIM | v16 | `0.7751` | `0.7751` |
| Occupancy F1 | v15 | `0.5608` | `0.5485` |
| Inflow MAE | v11 | `0.0232` | `0.0398` |
| Outflow MAE | v9 | `0.0191` | `0.0300` |

## Caveat

Early versions were evaluated on validation samples while later streaming versions include holdout samples. The exported metrics keep the evaluation source, and the README emphasizes R2, SSIM, and F1 because they are more informative across architecture and loss-function changes than raw `val_loss`.
