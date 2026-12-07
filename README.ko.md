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

## 회고

첫 번째 모델은 최종 답을 찾기 위한 모델이라기보다, 66x66 grid 표현이 실제로 단기 교통 흐름을 학습할 수 있는지 확인하는 기준점이었습니다. 그 다음부터는 하나씩 질문을 세워 실험했습니다. 시간 attention이 도움이 되는지, sparse traffic cell을 별도 신호로 다뤄야 하는지, 단순 decoder보다 공간 구조를 보존하는 구조가 필요한지, 더 큰 데이터로 가면 어떤 architecture가 살아남는지 확인했습니다.

가장 크게 배운 점은 이 문제가 일반적인 dense image regression이라기보다 sparse spatiotemporal map prediction에 가깝다는 점입니다. loss가 줄어도 실제 통항 cell을 잘못 짚으면 좋은 예측이라고 보기 어려웠습니다. 그래서 실제값으로 복원한 grid 기준 평가, occupancy F1, SSIM이 단순 training loss보다 더 중요한 판단 기준이 되었습니다.

최종 `v16`은 한 번에 나온 모델이 아니라 이런 실험의 누적 결과입니다. gated spatial U-Net은 route 구조를 보존했고, occupancy-volume head는 sparse traffic 여부를 명시적으로 학습하게 했고, mask/time channel은 항로와 시간대 prior를 넣어주었고, SSIM 기반 선택은 실제 교통 패턴과 더 비슷한 map을 고르게 만들었습니다.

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

| Metric | v1 (ConvLSTM) | Worst (lower bound) | Best | v16 | v16 vs v1 | v16 vs worst |
|---|---:|---:|---:|---:|---:|---:|
| R2 | `0.3475` | v3 `0.0511` | v16 `0.4972` | `0.4972` | `+43.1%` | `+873.8%` |
| SSIM | `0.7200` | v3 `0.5550` | v16 `0.7751` | `0.7751` | `+7.6%` | `+39.6%` |
| Occupancy F1 | `0.3246` | v3 `0.1653` | v15 `0.5608` | `0.5485` | `+69.0%` | `+231.7%` |
| Inflow MAE | `0.0402` | v7 `0.0508` | v11 `0.0232` | `0.0398` | `+1.0%` | `+21.6%` reduction |
| Outflow MAE | `0.0260` | v11 `0.0759` | v9 `0.0191` | `0.0300` | `-15.4%` | `+60.5%` reduction |

> 참고: `v1`–`v9`는 `10`개 홀드아웃 샘플(`14`파일 설정), `v10`–`v16`은 `60`개 홀드아웃 샘플(`120`/`365`파일 설정)에서 평가되었으며 `v3`는 3에폭 flatten 하한 비교군입니다.

`v16`은 R2와 SSIM에서 가장 강했고, `v15`는 occupancy F1에서 가장 강했습니다. `v16`은 F1을 거의 유지하면서 전체 구조적 적합도를 가장 높인 모델입니다.

## Architecture And Training

| Model architecture | Training convergence |
|---|---|
| ![Model architecture](media/03_model_architecture.png) | ![Training convergence](media/04_training_analysis.png) |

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

## 결과 해석

종합적으로 가장 좋은 모델은 `v16`입니다. `v16`은 R2 `0.4972`, SSIM `0.7751`로 가장 높았고, 전체 교통량 분포와 공간 구조를 가장 잘 맞춘 모델입니다. `v15`는 Occupancy F1 `0.5608`로 점유 cell 탐지에 가장 강했지만, `v16`도 F1 `0.5485`로 큰 차이 없이 따라가면서 전체 map quality를 더 좋게 만들었습니다.

성능을 끌어올린 요소는 단계마다 달랐습니다. Multi-head attention은 최근 시간 window 중 중요한 시점을 더 잘 고르게 했고, BCE 계열 sparse occupancy loss는 교통이 있는 cell을 직접 맞추도록 압력을 줬습니다. Spatial U-Net decoder는 flatten/pooling 계열보다 항로 형태의 공간 구조를 더 잘 보존했습니다. Gated occupancy-volume head는 "어디에 교통이 있는가"와 "얼마나 많은가"를 분리해서 학습하게 했고, route mask와 time channel은 항로/시간대 prior를 넣어줬습니다. 마지막으로 `val_ssim`을 기준으로 선택하면서 실제 traffic map과 구조적으로 더 비슷한 모델이 선택됐습니다.

| Stage | 성능에 기여한 부분 | 결과 신호 |
|---|---|---|
| `v1` | ConvLSTM과 last-frame context로 첫 안정적인 grid 예측 기준점을 만들었습니다. | 이후 모델과 비교할 수 있는 강한 baseline이 됐습니다. |
| `v3` | 구조를 단순화한 flatten baseline으로 lower bound를 확인했습니다. | R2, SSIM, F1이 가장 낮아 최저 모델 기준이 됐습니다. |
| `v4-v9` | Temporal multi-head attention과 sparse BCE loss가 occupied cell 탐지를 강화했습니다. | `v6`/`v9`에서 F1이 크게 올랐고, `v9`는 outflow MAE가 가장 좋았습니다. |
| `v10-v13` | Spatial U-Net, mask/time channel, gated output이 항로형 공간 구조를 보존했습니다. | 더 큰 holdout sample에서 R2와 SSIM이 개선됐습니다. |
| `v14-v16` | 더 큰 데이터, gated U-Net, deeper ConvLSTM, SSIM monitor가 occupancy와 map structure의 균형을 맞췄습니다. | `v15`는 최고 F1, `v16`은 최고 R2와 SSIM을 기록했습니다. |

frame별 오류는 균일하지 않았습니다. v16 timeline에서 combined MAE가 크게 튄 구간은 대략 frame `5`, `18`, `31`, `49`였고, 마지막 10-frame 구간은 평균 correlation과 R2가 가장 낮았습니다. 이런 구간은 항로 경계, 항만 접근부, 해안 인접 cell 주변에서 sparse traffic이 빠르게 생기거나 이동하는 시점일 가능성이 큽니다. 이때 실제값과 예측값이 한두 cell만 어긋나도 시각적으로는 비슷해 보여도 occupied cell overlap이 줄어 MAE/RMSE가 커질 수 있습니다.

## 실제값 vs 예측값

마지막 확인은 inverse transform과 serving-style thresholding 이후, 예측된 traffic grid가 실제 traffic grid와 얼마나 비슷한지 보는 것입니다. 아래 GIF는 실제값, 예측값, error density를 같은 위성 배경 위에 올려 시간 흐름에 따른 유사도를 frame 단위로 볼 수 있게 만든 결과입니다.

![Satellite overlay actual vs predicted timeline](media/v16_inflow_satellite_overlay_timeline.gif)

Grid-only comparison:

![Actual vs predicted traffic grid timeline](media/v16_inflow_actual_vs_predicted_timeline.gif)
