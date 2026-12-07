<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">AIS Traffic Model</h1>

<p align="center">Companion model-evolution study for AIS-Traffic-Ops: evolving ConvLSTM baselines into a gated spatial U-Net on 66x66 maritime traffic grids.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/TensorFlow-2.15-orange.svg" alt="TensorFlow 2.15">
  <img src="https://img.shields.io/badge/Forecasting-spatiotemporal-green.svg" alt="Spatiotemporal forecasting">
  <img src="https://img.shields.io/badge/Models-v1%20%E2%86%92%20v16-purple.svg" alt="Models v1 to v16">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

This repository documents the modeling experiments behind [`AIS-Traffic-Ops`](https://github.com/chaeminyoon/AIS-Traffic-Ops). While `AIS-Traffic-Ops` covers FastAPI serving, symlink hot-reload, MLflow, and monitoring, this companion repository tracks the architecture progression (`v1`–`v16`), custom loss design, and actual-grid evaluation findings.

## Problem Formulation

Each sample takes 12 historical AIS frames at 5-minute intervals across five input channels (`inflow`, `outflow`, `route occupancy mask`, `time-of-day sine`, `time-of-day cosine`) and predicts the next `66 x 66 x 2` inflow/outflow grid.

Because most grid cells are empty, standard pixel regression losses can drop while missing occupied shipping lanes. Predictions and targets are therefore inverse-transformed to raw traffic scale and thresholded at `0.05` to rank architectures by `R2`, `SSIM`, and `Occupancy F1`.

## Model Evolution & Findings (`v1`–`v16`)

| Stage | Architecture & Loss Idea | Data Scale | Key Outcome |
|---|---|---|---|
| `v1` | ConvLSTM + last-frame context decoder | 14 files (10 eval) | Stable initial baseline (`F1 0.3246`, `SSIM 0.7200`, `R2 0.3475`) |
| `v3` | Flatten ReLU (3 epochs) | 14 files (10 eval) | Lightweight lower bound (`F1 0.1653`, `SSIM 0.5550`, `R2 0.0511`) |
| `v4`–`v9` | Temporal multi-head attention + sparse BCE / Tversky / CBAM | 14 files (10 eval) | Explicit occupancy pressure improved cell detection (`v9` best outflow MAE `0.0191`) |
| `v10`–`v13` | Spatial U-Net + route mask / time channels + gated output | 120 files (60 eval) | Preserved route geometry; separated *"where traffic exists"* from *"how much traffic"* |
| `v14`–`v16` | Larger data + gated spatial U-Net + deeper ConvLSTM + `val_ssim` monitor | 365 files (60 eval) | `v15` reached top `F1` (`0.5608`); **`v16`** reached top `R2` (`0.4972`) and `SSIM` (`0.7751`) |

### Production Candidate (`v16`) & Quantitative Results

`v16` (`multihead_spatial_unet_gated`, `335,741` params, `false_positive_volume_bce` loss, `val_ssim` monitor, best epoch `24/38`):

| Metric | v1 (ConvLSTM) | Worst (lower bound) | Best | v16 | v16 vs v1 | v16 vs worst |
|---|---:|---:|---:|---:|---:|---:|
| R2 | `0.3475` | v3 `0.0511` | v16 `0.4972` | `0.4972` | `+43.1%` | `+873.8%` |
| SSIM | `0.7200` | v3 `0.5550` | v16 `0.7751` | `0.7751` | `+7.6%` | `+39.6%` |
| Occupancy F1 | `0.3246` | v3 `0.1653` | v15 `0.5608` | `0.5485` | `+69.0%` | `+231.7%` |
| Inflow MAE | `0.0402` | v7 `0.0508` | v11 `0.0232` | `0.0398` | `1.0%` lower | `21.6%` lower |
| Outflow MAE | `0.0260` | v11 `0.0759` | v9 `0.0191` | `0.0300` | `15.4%` higher | `60.5%` lower |

> **Confounding & eval-set note**: Training data grew across phases (`14` files with `10` holdout samples for `v1`–`v9` -> `120` / `60` for `v10`–`v13` -> `365` / `60` for `v14`–`v16`). Improvements from `v1` to `v16` combine architectural changes (gated spatial U-Net, occupancy-volume decoupling, mask/time priors) with the `26x` increase in training files.

### Key Takeaways & Error Localization

1. **Sparse spatiotemporal maps behave differently from dense images**: Optimizing pixel MSE alone fails to reward sparse lane occupancy; pairing BCE occupancy pressure with a gated volume head resolved this trade-off.
2. **Spatial U-Net skip connections preserve shipping lanes**: Flattened or pooled decoders smeared narrow coastal corridors that spatial skip connections retained.
3. **Errors concentrate at dynamic transition frames**: In the `v16` timeline, MAE spikes cluster around frames `5`, `18`, `31`, and `49` near port approaches and route boundaries where a 1–2 cell spatial shift lowers exact overlap even when patterns look visually aligned.

## Architecture, Training & Visual Verification

| Model architecture | Training convergence |
|---|---|
| ![Model architecture](media/03_model_architecture.png) | ![Training convergence](media/04_training_analysis.png) |

Satellite overlay comparing inverse-transformed actual vs. predicted inflow grids and error density frame by frame:

![Satellite overlay actual vs predicted timeline](media/v16_inflow_satellite_overlay_timeline.gif)

![Actual vs predicted traffic grid timeline](media/v16_inflow_actual_vs_predicted_timeline.gif)

## Local Usage & Layout

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[train]'
```

```python
from ais_traffic.models.short_term import create_short_term_model

model = create_short_term_model(
    input_shape=(12, 66, 66, 5),
    filters=24,
    learning_rate=1e-4,
    variant="multihead_spatial_unet_gated",
    loss="false_positive_volume_bce",
    loss_config={
        "positive_weight": 5.0,
        "false_positive_weight": 2.0,
        "volume_weight": 0.1,
        "occupancy_weight": 1.0,
        "occupancy_alpha": 5.0,
        "zero_points": [0.0, 0.0],
    },
    num_heads=4,
    key_dim=4,
    convlstm_layers=2,
)
```

```text
.
├── src/ais_traffic/      # data, model factory, and actual-grid evaluation utilities
├── configs/              # experiment configs (v1 through v16)
├── docs/                 # model_journey.md, architecture_notes.md, evaluation.md, lessons_learned.md
├── reports/              # model_metrics.csv, improvement_summary.json
└── media/                # architecture, convergence, and timeline GIFs
```

- Serving & MLOps repo: [AIS-Traffic-Ops](https://github.com/chaeminyoon/AIS-Traffic-Ops) · License: [MIT](LICENSE)
