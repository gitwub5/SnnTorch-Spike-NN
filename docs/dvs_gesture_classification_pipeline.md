# DVS Gesture 분류 파이프라인

## 개요

IBM DVS Gesture 데이터셋을 이벤트 카메라의 이진 이벤트 스트림으로 받아,
Spiking Neural Network(SNN)으로 11가지 손 제스처를 분류하는 파이프라인.

기존 CIFAR-10 / Drift Gas 패턴을 동일하게 따르며, DVS 이벤트 데이터 특성에 맞는
전처리 파이프라인과 모델 구조를 추가한다.

---

## 데이터셋

### IBM DVS Gesture

| 항목 | 내용 |
|------|------|
| 출처 | IBM Research (tonic 라이브러리로 자동 다운로드) |
| 센서 | DVS128 이벤트 카메라 (128×128 픽셀) |
| 클래스 | 11가지 손 제스처 |
| 학습 샘플 | 1,077개 |
| 테스트 샘플 | 264개 |
| 조명 조건 | 실내 3가지 조명 환경 |
| 데이터 형식 | 이벤트 스트림 `(x, y, t, p)` |

### 클래스 목록

| ID | 제스처 |
|----|--------|
| 0 | Hand Clap |
| 1 | Right Hand Wave |
| 2 | Left Hand Wave |
| 3 | Right Arm CW (시계 방향) |
| 4 | Right Arm CCW (반시계 방향) |
| 5 | Left Arm CW |
| 6 | Left Arm CCW |
| 7 | Arm Roll |
| 8 | Air Drums |
| 9 | Air Guitar |
| 10 | Other gestures |

---

## 전처리 파이프라인

```
원시 이벤트 스트림 (x, y, t, p)
         ↓
Downsample(spatial_factor=0.25)
  128×128 → 32×32로 공간 좌표 축소
         ↓
ToFrame(n_time_bins=16)
  이벤트 스트림을 16개 시간 bin으로 분할
  출력: [16, 2, 32, 32]
  (2채널: ON-polarity / OFF-polarity)
         ↓
DiskCachedDataset
  변환 결과를 data/dvsgesture/cache/ 에 캐싱
         ↓
DataLoader + PadTensors(batch_first=False)
  배치 패딩 → [T, B, 2, 32, 32]
```

### 전처리 파라미터

| 파라미터 | 값 | 설명 |
|----------|-----|------|
| `spatial_factor` | 0.25 | 공간 다운샘플 비율 (128→32) |
| `n_time_bins` | 16 | 시간 분할 수 = SNN timestep |
| `batch_first` | False | `[T, B, C, H, W]` 형태 반환 |

---

## 모델 구조

`DVSGestureSpikingNet` — Spiking Convolutional Neural Network

```
입력: [T, B, 2, 32, 32]

  ┌─────────────────────────────────────────────────────────┐
  │ for t in range(T):                                      │
  │   x_t = x[t]  →  [B, 2, 32, 32]                       │
  │                                                         │
  │   Conv2d(2→32, 3×3, pad=1) + BN + MaxPool(2)           │
  │   LIF   →  [B, 32, 16, 16]                             │
  │                                                         │
  │   Conv2d(32→64, 3×3, pad=1) + BN + MaxPool(2)          │
  │   LIF   →  [B, 64, 8, 8]                               │
  │                                                         │
  │   Conv2d(64→128, 3×3, pad=1) + BN + MaxPool(2)         │
  │   LIF   →  [B, 128, 4, 4]                              │
  │                                                         │
  │   Flatten → [B, 2048]                                  │
  │   Linear(2048→512)                                     │
  │   LIF   →  [B, 512]                                    │
  │                                                         │
  │   Linear(512→11)                                       │
  │   LIF   →  [B, 11]   (spk_rec[t] 저장)                │
  └─────────────────────────────────────────────────────────┘

출력: [T, B, 11]  (각 timestep의 스파이크 레코드)
```

### 모델 설정

| 파라미터 | 값 | 설명 |
|----------|-----|------|
| `beta` | 0.9 | LIF 막 전압 감쇠 계수 |
| `spike_grad` | `fast_sigmoid(slope=25)` | 서러게이트 그래디언트 |
| `bias` | False | 모든 Linear/Conv에서 bias 제거 |
| `BatchNorm2d` | 각 Conv 뒤 | 학습 안정성 향상 |

---

## 학습 설정

| 파라미터 | 값 |
|----------|-----|
| `batch_size` | 16 |
| `num_epochs` | 50 |
| `num_steps` | 16 |
| `learning_rate` | 2e-3 |
| `optimizer` | Adam (β₁=0.9, β₂=0.999) |
| `scheduler` | CosineAnnealingLR |
| `loss` | `mse_count_loss(correct_rate=0.8, incorrect_rate=0.2)` |

---

## 파일 구조

```
spike_nn/
├── config.py                            ← DVS_GESTURE_* 경로 상수
├── dataset/
│   └── dvs_gesture_dataset.py           ← 데이터 로더 (tonic 기반)
├── model/
│   └── dvs_gesture_spiking_net.py       ← DVSGestureSpikingNet
├── train/
│   └── train_dvs_gesture.py             ← 학습 스크립트
├── model_weights/
│   └── dvsgesture/
│       └── best_dvs_gesture_snn.pth     ← 학습된 모델 저장
└── data/
    └── dvsgesture/
        ├── DVSGesture/                  ← tonic 자동 다운로드
        └── cache/                       ← DiskCachedDataset 캐시
```

---

## 실행 방법

### 1. 의존성 설치

```bash
cd spike_nn
pip install tonic
# 또는
pip install -r requirements.txt
```

### 2. 학습 실행

```bash
cd spike_nn
python train/train_dvs_gesture.py
```

최초 실행 시 데이터셋 자동 다운로드 및 프레임 변환 캐싱이 진행됩니다 (수 분 소요).
이후 실행부터는 캐시에서 빠르게 로딩됩니다.

### 3. 데이터 로더 단독 테스트

```bash
python dataset/dvs_gesture_dataset.py
```

### 4. 모델 shape 확인

```bash
python model/dvs_gesture_spiking_net.py
```

---

## 참고

- [tonic 라이브러리](https://tonic.readthedocs.io/)
- [DVS Gesture 데이터셋 논문](https://openaccess.thecvf.com/content_cvpr_2017/papers/Amir_A_Low_Power_CVPR_2017_paper.pdf)
- `.npx-xarvis/npx_trainer/npx_data_manager.py` — tonic 기반 DVSGesture 로딩 참고
