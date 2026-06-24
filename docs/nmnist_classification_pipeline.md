# N-MNIST (Neuromorphic MNIST) 분류 파이프라인

## 개요

DVS 이벤트 카메라로 촬영한 MNIST 숫자 데이터셋(N-MNIST)을 SNN으로 분류하는 파이프라인.

DVS Gesture 학습 전 **이벤트 기반 전처리 파이프라인 검증 단계**로 활용합니다.
샘플 수가 많고(60k) 입력이 작아(34×34) 빠르게 실험할 수 있습니다.

---

## 데이터셋

| 항목 | 내용 |
|------|------|
| 출처 | Orchard et al., 2015 (tonic 자동 다운로드) |
| 센서 크기 | 34×34 (2 polarities: ON/OFF) |
| 클래스 | 10개 (숫자 0~9) |
| 학습 | 60,000개 |
| 테스트 | 10,000개 |
| 저장 위치 | `data/nmnist/` |

### DVS Gesture와의 비교

| | N-MNIST | DVS Gesture |
|--|---------|-------------|
| 센서 크기 | **34×34** (다운샘플 불필요) | 128×128 → 32×32 |
| 클래스 | 10 | 11 |
| 학습 샘플 | **60,000** | 1,077 |
| 수렴 속도 | **빠름** | 느림 |

---

## 전처리 파이프라인

```
이벤트 스트림 (x, y, t, p)
  → ToFrame(sensor_size=(34,34,2), n_time_bins=16)
      이벤트를 16개 시간 bin으로 균일 분할
      출력: [16, 2, 34, 34]
  → DiskCachedDataset
      data/nmnist/cache/ 에 변환 결과 캐싱
  → DataLoader + PadTensors(batch_first=False)
      배치 패딩 → [T, B, 2, 34, 34]
```

### 전처리 파라미터

| 파라미터 | 값 | 설명 |
|----------|----|------|
| `n_time_bins` | 16 | 시간 분할 수 = SNN timestep |
| `spatial_factor` | 없음 | 다운샘플 불필요 (이미 34×34) |
| `batch_first` | False | `[T, B, C, H, W]` 형태 반환 |

---

## 모델 구조

`NMNISTSpikingNet` — Spiking Convolutional Neural Network

```
입력: [T, B, 2, 34, 34]

  for t in range(T):
    x_t = x[t]  →  [B, 2, 34, 34]

    Conv2d(2→16, 3×3, pad=1) + BN + MaxPool(2)
    LIF   →  [B, 16, 17, 17]

    Conv2d(16→32, 3×3, pad=1) + BN + MaxPool(2)
    LIF   →  [B, 32, 8, 8]

    Flatten → [B, 2048]
    Linear(2048→256) + LIF
    Linear(256→10)   + LIF (output)

출력: [T, B, 10]
```

---

## 학습 설정

| 파라미터 | 값 |
|----------|----|
| `batch_size` | 64 |
| `num_epochs` | 30 |
| `num_steps` | 16 |
| `learning_rate` | 2e-3 |
| `optimizer` | Adam (β₁=0.9, β₂=0.999) |
| `scheduler` | CosineAnnealingLR |
| `loss` | `SF.mse_count_loss(correct_rate=0.8, incorrect_rate=0.2)` |

---

## 파일 구조

```
spike_nn/
├── dataset/nmnist_dataset.py         # 데이터 로더 (tonic 기반)
├── model/nmnist_spiking_net.py       # NMNISTSpikingNet 정의
├── train/train_nmnist.py             # 학습 스크립트
└── model_weights/nmnist/
    └── best_nmnist_snn.pth
```

---

## 실행 방법

```bash
cd spike_nn
python train/train_nmnist.py
```

최초 실행 시 `data/nmnist/` 에 데이터셋이 자동 다운로드되고 캐시가 생성됩니다.
이후 실행은 캐시에서 즉시 로딩됩니다.

---

## 학습 순서 (권장)

```
N-MNIST (이 파이프라인)       ← 이벤트 파이프라인 검증
        ↓
DVS Gesture                   ← 실제 제스처 분류 태스크
```

---

## 참고

- [tonic N-MNIST 문서](https://tonic.readthedocs.io/en/latest/reference/datasets.html#tonic.datasets.NMNIST)
- [N-MNIST 논문 (Orchard et al., 2015)](https://www.frontiersin.org/articles/10.3389/fnins.2015.00437/full)
