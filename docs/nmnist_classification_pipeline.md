# N-MNIST (Neuromorphic MNIST) 분류 파이프라인

## 개요

DVS 이벤트 카메라로 촬영한 MNIST 숫자 데이터셋(N-MNIST)을 Spiking Neural Network(SNN)으로
분류하는 파이프라인.

**DVS Gesture 학습 전 검증 단계**로 사용하며, 동일한 이벤트→프레임 전처리 파이프라인을
더 빠르고 풍부한 데이터셋에서 먼저 검증한다.

---

## 데이터셋

### N-MNIST (Neuromorphic MNIST)

| 항목 | 내용 |
|------|------|
| 출처 | Orchard et al., 2015 (tonic 라이브러리로 자동 다운로드) |
| 센서 | DVS128 이벤트 카메라 (34×34 픽셀) |
| 클래스 | 10개 (숫자 0~9) |
| 학습 샘플 | 60,000개 |
| 테스트 샘플 | 10,000개 |
| 데이터 형식 | 이벤트 스트림 `(x, y, t, p)` |
| 저장 위치 | `data/nmnist/` |

### DVS Gesture와의 비교

| | N-MNIST | DVS Gesture |
|--|---------|-------------|
| 센서 크기 | **34×34** | 128×128 |
| 클래스 수 | 10 | 11 |
| 학습 샘플 | **60,000** | 1,077 |
| 다운샘플 필요 | ❌ 불필요 | ✅ 필요 (→ 32×32) |
| 학습 안정성 | ✅ 빠르고 안정적 | 데이터 부족으로 어려움 |

---

## 전처리 파이프라인

```
원시 이벤트 스트림 (x, y, t, p)
         ↓
ToFrame(sensor_size=(34,34,2), n_time_bins=16)
  이벤트 스트림을 16개 시간 bin으로 균일 분할
  출력: [16, 2, 34, 34]
  (다운샘플 불필요 — 이미 34×34)
         ↓
DiskCachedDataset
  변환 결과를 data/nmnist/cache/ 에 캐싱
         ↓
DataLoader + PadTensors(batch_first=False)
  배치 패딩 → [T, B, 2, 34, 34]
```

### 전처리 파라미터

| 파라미터 | 값 | 설명 |
|----------|-----|------|
| `n_time_bins` | 16 | 시간 분할 수 = SNN timestep |
| `spatial_factor` | 없음 | 다운샘플 불필요 |
| `batch_first` | False | `[T, B, C, H, W]` 형태 반환 |

---

## 모델 구조

`NMNISTSpikingNet` — Spiking Convolutional Neural Network

```
입력: [T, B, 2, 34, 34]

  ┌─────────────────────────────────────────────────────────┐
  │ for t in range(T):                                      │
  │   x_t = x[t]  →  [B, 2, 34, 34]                       │
  │                                                         │
  │   Conv2d(2→16, 3×3, pad=1) + BN + MaxPool(2)           │
  │   LIF   →  [B, 16, 17, 17]                             │
  │                                                         │
  │   Conv2d(16→32, 3×3, pad=1) + BN + MaxPool(2)          │
  │   LIF   →  [B, 32, 8, 8]                               │
  │                                                         │
  │   Flatten → [B, 2048]                                  │
  │   Linear(2048→256)                                     │
  │   LIF   →  [B, 256]                                    │
  │                                                         │
  │   Linear(256→10)                                       │
  │   LIF   →  [B, 10]   (spk_rec[t] 저장)                │
  └─────────────────────────────────────────────────────────┘

출력: [T, B, 10]  (각 timestep의 스파이크 레코드)
```

### 모델 설정

| 파라미터 | 값 | 설명 |
|----------|-----|------|
| `beta` | 0.9 | LIF 막 전압 감쇠 계수 |
| `spike_grad` | `fast_sigmoid(slope=25)` | 서러게이트 그래디언트 |
| `bias` | False | 모든 Linear/Conv에서 bias 제거 |
| `BatchNorm2d` | 각 Conv 뒤 | 학습 안정성 향상 |

> DVS Gesture 모델(Conv 3블록, 1.1M 파라미터)보다 단순한 Conv 2블록 구조. N-MNIST 수준의 태스크에는 충분.

---

## 학습 설정

| 파라미터 | 값 |
|----------|-----|
| `batch_size` | 64 |
| `num_epochs` | 30 |
| `num_steps` | 16 |
| `learning_rate` | 2e-3 |
| `optimizer` | Adam (β₁=0.9, β₂=0.999) |
| `scheduler` | CosineAnnealingLR |
| `loss` | `mse_count_loss(correct_rate=0.8, incorrect_rate=0.2)` |

---

## 파일 구조

```
spike_nn/
├── config.py                         ← NMNIST_* 경로 상수
├── dataset/
│   └── nmnist_dataset.py             ← 데이터 로더 (tonic 기반)
├── model/
│   └── nmnist_spiking_net.py         ← NMNISTSpikingNet
├── train/
│   └── train_nmnist.py               ← 학습 스크립트
├── model_weights/
│   └── nmnist/
│       └── best_nmnist_snn.pth       ← 학습된 모델 저장
└── data/
    └── nmnist/
        ├── N-MNIST/                  ← tonic 자동 다운로드
        └── cache/                    ← DiskCachedDataset 캐시
```

---

## 실행 방법

```bash
cd spike_nn
python train/train_nmnist.py
```

최초 실행 시 데이터셋 자동 다운로드 및 프레임 변환 캐싱 (수 분 소요).
이후 실행부터는 캐시에서 즉시 로딩.

---

## 학습 순서 (권장)

```
N-MNIST (이 파이프라인)
    ↓  파이프라인 검증 & 하이퍼파라미터 확인
DVS Gesture (dvs_gesture_classification_pipeline.md)
```

---

## 참고

- [tonic N-MNIST 문서](https://tonic.readthedocs.io/en/latest/reference/datasets.html#tonic.datasets.NMNIST)
- [N-MNIST 논문 (Orchard et al., 2015)](https://www.frontiersin.org/articles/10.3389/fnins.2015.00437/full)
- [dvs_gesture_classification_pipeline.md](file:///Users/gwshin/Dev/Nanolatis/spike_nn/docs/dvs_gesture_classification_pipeline.md)
