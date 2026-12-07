<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">AIS Traffic Model</h1>

<p align="center">A model evolution study for forecasting short-term maritime traffic from AIS grid sequences.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/TensorFlow-2.15-orange.svg" alt="TensorFlow 2.15">
  <img src="https://img.shields.io/badge/Forecasting-spatiotemporal-green.svg" alt="Spatiotemporal forecasting">
  <img src="https://img.shields.io/badge/Models-v1%20%E2%86%92%20v16-purple.svg" alt="Models v1 to v16">
</p>

AIS Traffic Model focuses on the modeling side of short-term maritime traffic forecasting. It documents how AIS inflow/outflow grids were converted into supervised time-series samples, how model architectures evolved from ConvLSTM baselines to gated spatial U-Net variants, and how each version was evaluated on actual traffic grids.

This repository is paired with [`AIS-Traffic-Ops`](https://github.com/chaeminyoon/AIS-Traffic-Ops). The Ops repository explains serving, monitoring, reload, and dashboard workflows. This repository explains the model journey.

## Problem

Each sample uses 12 historical AIS frames at 5-minute intervals and predicts the next inflow/outflow traffic map on a fixed 66x66 grid.

```text
Input:  12 x 66 x 66 x channels
Target:      66 x 66 x 2
Output:      66 x 66 x 2
```

The final experiments use five input channels:

- inflow
- outflow
- route occupancy mask
- time-of-day sine
- time-of-day cosine

## Model Journey

| Version range | Main idea | Data scale | What changed |
|---|---|---:|---|
| v1 | Context last-frame decoder | 14 files | Initial ConvLSTM production-style baseline |
| v3 | Flatten ReLU baseline | 14 files | Lightweight baseline for comparison |
| v4-v9 | Multi-head attention family | 14 files | MHA, occupancy-volume head, BCE, Tversky, CBAM |
| v10-v13 | Spatial U-Net family | 120 files | Streaming data, holdout samples, mask/time channels, gated decoder |
| v14-v16 | Larger-data experiments | 365-file setting | Larger training regime, gated U-Net, deeper ConvLSTM, SSIM monitor |

## Retrospective

The first working model was not designed as a final answer. It was a stable baseline that proved the grid representation could learn short-term traffic movement. After that, the work became a sequence of questions: whether temporal attention could improve the forecast, whether sparse traffic cells needed a separate learning signal, whether preserving spatial structure mattered more than adding dense layers, and whether a larger data regime would change the best architecture.

The most important lesson was that this problem behaves less like ordinary dense image regression and more like sparse spatiotemporal map prediction. A model could reduce loss while still putting traffic in the wrong cells. That made actual-grid evaluation, occupancy F1, and SSIM more useful than looking at training loss alone.

The final `v16` model came from that path rather than from a single jump. The gated spatial U-Net kept the route structure visible, the occupancy-volume head made sparse traffic explicit, the mask/time channels added prior context, and SSIM-based selection favored maps that looked closer to the real traffic pattern.

## Current Best Model

The production candidate from the experiment set is `v16`.

| Field | Value |
|---|---|
| Version | `v16` |
| Variant | `multihead_spatial_unet_gated` |
| Parameters | `335,741` |
| Input shape | `12 x 66 x 66 x 5` |
| Loss | `false_positive_volume_bce` |
| Monitor | `val_ssim` |
| Best epoch | `24` |
| Epochs trained | `38` |

## Results

Metrics are calculated after inverse-transforming predictions and labels back to the original AIS traffic scale. The serving threshold is then applied before comparing actual and predicted grids.

| Metric | v1 (ConvLSTM) | Worst (lower bound) | Best | v16 | v16 vs v1 | v16 vs worst |
|---|---:|---:|---:|---:|---:|---:|
| R2 | `0.3475` | v3 `0.0511` | v16 `0.4972` | `0.4972` | `+43.1%` | `+873.8%` |
| SSIM | `0.7200` | v3 `0.5550` | v16 `0.7751` | `0.7751` | `+7.6%` | `+39.6%` |
| Occupancy F1 | `0.3246` | v3 `0.1653` | v15 `0.5608` | `0.5485` | `+69.0%` | `+231.7%` |
| Inflow MAE | `0.0402` | v7 `0.0508` | v11 `0.0232` | `0.0398` | `1.0%` lower | `21.6%` lower |
| Outflow MAE | `0.0260` | v11 `0.0759` | v9 `0.0191` | `0.0300` | `15.4%` higher | `60.5%` lower |

> Note: `v1`–`v9` were evaluated on `10` holdout samples (`14`-file regime) whereas `v10`–`v16` were evaluated on `60` holdout samples (`120`/`365`-file regime); `v3` is the 3-epoch flatten lower bound.

`v16` reached the best R2 and SSIM. `v15` produced the strongest occupancy F1, while `v16` stayed close and offered the best overall structural fit.

## Architecture And Training

| Model architecture | Training convergence |
|---|---|
| ![Model architecture](media/03_model_architecture.png) | ![Training convergence](media/04_training_analysis.png) |

## Repository Layout

```text
.
├── src/ais_traffic/      # data, model, and evaluation utilities
├── configs/              # experiment configs from v1 through v16
├── docs/                 # model journey, architecture, evaluation notes
├── reports/              # exported metrics and improvement summaries
└── media/                # model-focused dashboard captures
```

## Local Usage

Install the base package:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Install training dependencies when TensorFlow experiments are needed:

```bash
pip install -e '.[train]'
```

Build a model from the factory:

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

## More Details

- [Model journey](docs/model_journey.md)
- [Architecture notes](docs/architecture_notes.md)
- [Evaluation](docs/evaluation.md)
- [Lessons learned](docs/lessons_learned.md)
- [Model metrics CSV](reports/model_metrics.csv)
- [Improvement summary JSON](reports/improvement_summary.json)

## Result Interpretation

The best overall model was `v16`. It produced the strongest R2 (`0.4972`) and SSIM (`0.7751`), which means it gave the best global fit and the most similar spatial traffic-map structure. `v15` was the best occupancy model with F1 `0.5608`, but `v16` stayed close at `0.5485` while improving the broader map quality.

The main improvements came from different model decisions. Multi-head attention helped the model use the recent time window more selectively. BCE-style sparse occupancy pressure improved whether traffic cells were detected at all. The spatial U-Net decoder preserved route-shaped structure better than flattened or pooled decoders. The gated occupancy-volume head made the model learn "where traffic exists" and "how much traffic exists" separately. The route mask and time channels added useful prior context, and selecting by `val_ssim` favored predictions that looked closer to the real traffic map.

| Stage | What helped | Performance signal |
|---|---|---|
| `v1` | ConvLSTM plus last-frame context made the first stable grid forecast possible. | Strong baseline before larger architectural changes. |
| `v3` | Flattened baseline simplified the problem enough to expose the lower bound. | Lowest R2, SSIM, and F1; useful as the weakest comparator. |
| `v4-v9` | Temporal multi-head attention and sparse BCE losses improved occupied-cell detection. | `v6`/`v9` raised F1 sharply, and `v9` gave the best outflow MAE. |
| `v10-v13` | Spatial U-Net, mask/time channels, and gated output preserved route-shaped structure. | R2 and SSIM improved on larger holdout samples. |
| `v14-v16` | Larger data, gated U-Net, deeper ConvLSTM, and SSIM monitoring balanced occupancy and map structure. | `v15` reached best F1; `v16` reached best R2 and SSIM. |

Frame-level error was not uniform. In the v16 timeline, the largest combined MAE spikes appeared around frames `5`, `18`, `31`, and `49`; the last 10-frame block also had the lowest average correlation and R2. These are likely moments where sparse traffic appears or shifts quickly around route boundaries, port approaches, or coastal cells. In those cases a small spatial offset can look minor visually, but it increases MAE/RMSE because the true and predicted occupied cells no longer overlap exactly.

## Actual vs Predicted

The final check is whether the predicted traffic grid resembles the real traffic grid after inverse transform and serving-style thresholding. The GIF below overlays actual, predicted, and error density on the same satellite basemap so the temporal similarity can be inspected frame by frame.

![Satellite overlay actual vs predicted timeline](media/v16_inflow_satellite_overlay_timeline.gif)

Grid-only comparison:

![Actual vs predicted traffic grid timeline](media/v16_inflow_actual_vs_predicted_timeline.gif)
