<h1 align="center">AIS Traffic Model</h1>

<p align="center">AIS grid sequence로 단기 해상교통을 예측하기 위한 모델 진화 기록입니다.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/TensorFlow-2.15-orange.svg" alt="TensorFlow 2.15">
  <img src="https://img.shields.io/badge/Forecasting-spatiotemporal-green.svg" alt="Spatiotemporal forecasting">
  <img src="https://img.shields.io/badge/Models-v1%20%E2%86%92%20v16-purple.svg" alt="Models v1 to v16">
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

AIS Traffic Model은 단기 해상교통 예측의 모델링 측면을 정리한 레포지토리입니다. AIS inflow/outflow grid를 supervised time-series sample로 변환하고, ConvLSTM baseline에서 gated spatial U-Net 계열까지 모델을 어떻게 개선했는지, 그리고 각 버전을 실제 교통량 격자 기준으로 어떻게 평가했는지를 설명합니다.

이 레포지토리는 [`AIS-Traffic-Ops`](https://github.com/chaeminyoon/AIS-Traffic-Ops)와 짝을 이룹니다. Ops 레포지토리는 serving, monitoring, reload, dashboard 운영 흐름을 설명하고, 이 레포지토리는 모델 설계와 실험 여정을 설명합니다.

## 문제 정의

각 sample은 5분 간격 AIS frame 12개를 입력으로 사용하고, 다음 시점의 inflow/outflow traffic map을 66x66 grid 위에서 예측합니다.

```text
Input:  12 x 66 x 66 x channels
Target:      66 x 66 x 2
Output:      66 x 66 x 2
```

최종 실험은 다섯 개 입력 채널을 사용합니다.

- inflow
- outflow
- route occupancy mask
- time-of-day sine
- time-of-day cosine

## 모델 여정

| Version range | Main idea | Data scale | What changed |
|---|---|---:|---|
| v1 | Context last-frame decoder | 14 files | 초기 ConvLSTM production-style baseline |
| v3 | Flatten ReLU baseline | 14 files | 비교용 경량 baseline |
| v4-v9 | Multi-head attention family | 14 files | MHA, occupancy-volume head, BCE, Tversky, CBAM |
| v10-v13 | Spatial U-Net family | 120 files | Streaming data, holdout sample, mask/time channels, gated decoder |
| v14-v16 | Larger-data experiments | 365-file setting | 더 큰 학습 규모, gated U-Net, deeper ConvLSTM, SSIM monitor |

## 현재 최고 모델

실험군의 production candidate는 `v16`입니다.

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

## 결과

지표는 예측값과 실제값을 각 모델의 scaler로 원래 AIS 교통량 scale로 복원한 뒤 계산했습니다. 이후 serving과 동일한 threshold를 적용하고 실제 격자와 예측 격자를 비교했습니다.

| Metric | Worst | Best | v16 | v16 vs worst |
|---|---:|---:|---:|---:|
| R2 | v3 `0.0511` | v16 `0.4972` | `0.4972` | `+873.8%` |
| SSIM | v3 `0.5550` | v16 `0.7751` | `0.7751` | `+39.6%` |
| Occupancy F1 | v3 `0.1653` | v15 `0.5608` | `0.5485` | `+231.7%` |
| Inflow MAE | v7 `0.0508` | v11 `0.0232` | `0.0398` | `+21.6%` reduction |
| Outflow MAE | v11 `0.0759` | v9 `0.0191` | `0.0300` | `+60.5%` reduction |

`v16`은 R2와 SSIM에서 가장 강했고, `v15`는 occupancy F1에서 가장 강했습니다. `v16`은 F1을 거의 유지하면서 전체 구조적 적합도를 가장 높인 모델입니다.

## 시각 자료

| Model architecture | Training convergence |
|---|---|
| ![Model architecture](media/03_model_architecture.png) | ![Training convergence](media/04_training_analysis.png) |

| Prediction comparison |
|---|
| ![Prediction comparison](media/05_prediction_comparison.png) |

## 저장소 구조

```text
.
├── src/ais_traffic/      # data, model, evaluation utilities
├── configs/              # v1부터 v16까지의 실험 config
├── docs/                 # 모델 여정, architecture, evaluation notes
├── reports/              # exported metrics and improvement summaries
└── media/                # 모델 중심 dashboard captures
```

## 로컬 사용

기본 패키지 설치:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

TensorFlow 실험이 필요할 때:

```bash
pip install -e '.[train]'
```

## 더 보기

- [Model journey](docs/model_journey.md)
- [Architecture notes](docs/architecture_notes.md)
- [Evaluation](docs/evaluation.md)
- [Lessons learned](docs/lessons_learned.md)
- [Model metrics CSV](reports/model_metrics.csv)
- [Improvement summary JSON](reports/improvement_summary.json)
