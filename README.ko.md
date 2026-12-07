<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">AIS Traffic Model</h1>

<p align="center">AIS-Traffic-Ops의 모델 진화 실험 동반 레포: 66x66 해상교통 격자 예측에서 ConvLSTM 베이스라인을 gated spatial U-Net으로 발전시킨 기록</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/TensorFlow-2.15-orange.svg" alt="TensorFlow 2.15">
  <img src="https://img.shields.io/badge/Forecasting-spatiotemporal-green.svg" alt="Spatiotemporal forecasting">
  <img src="https://img.shields.io/badge/Models-v1%20%E2%86%92%20v16-purple.svg" alt="Models v1 to v16">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

이 저장소는 [`AIS-Traffic-Ops`](https://github.com/chaeminyoon/AIS-Traffic-Ops)의 모델링 실험 기록입니다. `AIS-Traffic-Ops`가 FastAPI 서빙, 심링크 hot-reload, MLflow, 모니터링 운영을 다룬다면, 이 동반 레포는 `v1`–`v16` 아키텍처 진화, 커스텀 손실 설계, 실제 격자 기준 평가 결과를 정리합니다.

## 문제 정의

각 샘플은 5분 간격 AIS 프레임 12개와 5개 입력 채널(`inflow`, `outflow`, `route occupancy mask`, `time-of-day sine`, `time-of-day cosine`)을 받아 다음 시점의 `66 x 66 x 2` inflow/outflow 격자를 예측합니다.

대부분의 격자 셀이 비어 있어 단순 픽셀 회귀 loss만으로는 항로 점유 정확도를 판단하기 어렵습니다. 따라서 예측값과 실제값을 원래 교통량 스케일로 역변환하고 서빙 임계값 `0.05`를 적용해 `R2`, `SSIM`, `Occupancy F1` 기준으로 모델을 비교했습니다.

## 모델 진화 및 주요 발견 (`v1`–`v16`)

| 단계 | 아키텍처 및 손실 아이디어 | 데이터 규모 | 핵심 결과 |
|---|---|---|---|
| `v1` | ConvLSTM + last-frame context decoder | 14파일 (평가 10) | 초기 안정적 베이스라인 (`F1 0.3246`, `SSIM 0.7200`, `R2 0.3475`) |
| `v3` | Flatten ReLU (3 에폭) | 14파일 (평가 10) | 경량 하한 비교군 (`F1 0.1653`, `SSIM 0.5550`, `R2 0.0511`) |
| `v4`–`v9` | Temporal MHA + sparse BCE / Tversky / CBAM | 14파일 (평가 10) | 점유 셀 탐지 개선 (`v9` 최고 outflow MAE `0.0191`) |
| `v10`–`v13` | Spatial U-Net + 항로 마스크/시간 채널 + gated 출력 | 120파일 (평가 60) | 항로 기하 구조 보존, *"어디에 교통이 있는가"*와 *"교통량 규모"* 분리 학습 |
| `v14`–`v16` | 대규모 데이터 + gated spatial U-Net + deeper ConvLSTM + `val_ssim` 모니터 | 365파일 (평가 60) | `v15` 최고 `F1`(`0.5608`), **`v16`** 최고 `R2`(`0.4972`)·`SSIM`(`0.7751`) |

### 최종 후보 모델 (`v16`) 및 정량 비교

`v16` (`multihead_spatial_unet_gated`, 파라미터 `335,741`, 손실 `false_positive_volume_bce`, 모니터 `val_ssim`, best epoch `24/38`):

| Metric | v1 (ConvLSTM) | Worst (lower bound) | Best | v16 | v16 vs v1 | v16 vs worst |
|---|---:|---:|---:|---:|---:|---:|
| R2 | `0.3475` | v3 `0.0511` | v16 `0.4972` | `0.4972` | `+43.1%` | `+873.8%` |
| SSIM | `0.7200` | v3 `0.5550` | v16 `0.7751` | `0.7751` | `+7.6%` | `+39.6%` |
| Occupancy F1 | `0.3246` | v3 `0.1653` | v15 `0.5608` | `0.5485` | `+69.0%` | `+231.7%` |
| Inflow MAE | `0.0402` | v7 `0.0508` | v11 `0.0232` | `0.0398` | `1.0%` 감소 | `21.6%` 감소 |
| Outflow MAE | `0.0260` | v11 `0.0759` | v9 `0.0191` | `0.0300` | `15.4%` 증가 | `60.5%` 감소 |

> **데이터 규모 교란 및 평가셋 참고**: 실험 단계가 진행되면서 데이터 규모도 함께 확장되었습니다(`v1`–`v9`: `14`파일 / 홀드아웃 `10`개 -> `v10`–`v13`: `120`파일 / `60`개 -> `v14`–`v16`: `365`파일 / `60`개). `v1 -> v16` 성능 향상은 gated spatial U-Net 구조와 함께 학습 데이터 `26배` 증가가 결합된 결과입니다.

### 핵심 교훈 및 프레임별 오차 분포

1. **희소 시공간 격자는 일반 밀집 이미지 회귀와 다릅니다**: 픽셀 MSE 최소화만으로는 희소 항로 점유를 학습하지 못해 BCE 점유 압력과 gated volume head 결합이 효과적이었습니다.
2. **Spatial U-Net skip connection이 항로 구조를 지킵니다**: flatten/pooling 디코더가 뭉개던 좁은 연안 항로 패턴을 공간 연결이 보존했습니다.
3. **오차는 항로 경계와 전환 프레임에 집중됩니다**: `v16` 타임라인에서 MAE 스파이크는 프레임 `5`, `18`, `31`, `49` 부근에 몰려 있으며, 항만 접근부에서 예측 격자가 1~2셀만 어긋나도 overlap 감소로 MAE/RMSE가 커집니다.

## 아키텍처·학습 및 실제값 비교

| Model architecture | Training convergence |
|---|---|
| ![Model architecture](media/03_model_architecture.png) | ![Training convergence](media/04_training_analysis.png) |

역변환 및 서빙 임계값 적용 후 위성 배경 위 실제값·예측값·오차 밀도 프레임별 비교:

![Satellite overlay actual vs predicted timeline](media/v16_inflow_satellite_overlay_timeline.gif)

![Actual vs predicted traffic grid timeline](media/v16_inflow_actual_vs_predicted_timeline.gif)

## 로컬 실행 및 구조

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[train]'
```

```text
.
├── src/ais_traffic/      # 데이터, 모델 팩토리, 실제 격자 평가 유틸리티
├── configs/              # v1–v16 실험 설정 YAML
├── docs/                 # model_journey.md, architecture_notes.md, evaluation.md, lessons_learned.md
├── reports/              # model_metrics.csv, improvement_summary.json
└── media/                # 아키텍처, 수렴 곡선, 예측 비교 GIF
```

- 운영·서빙 메인 레포: [AIS-Traffic-Ops](https://github.com/chaeminyoon/AIS-Traffic-Ops) · 라이선스: [MIT](LICENSE)
