# DVS Gesture 분류 파이프라인

## 개요

IBM DVS Gesture 데이터셋을 이용해 11가지 손 제스처를 SNN으로 분류하는 파이프라인.

이벤트 카메라의 ON/OFF 극성 스트림을 프레임으로 변환하여
Spiking Convolutional Network로 처리합니다.

> 이벤트 파이프라인 검증은 **N-MNIST 파이프라인**을 먼저 실행하는 것을 권장합니다.

---

## 데이터셋

| 항목 | 내용 |
|------|------|
| 출처 | IBM Research (tonic 자동 다운로드) |
| 센서 | DVS128 이벤트 카메라 (128×128 픽셀) |
| 클래스 | 11가지 손 제스처 |
| 학습 | 1,077개 |
| 테스트 | 264개 |
| 저장 위치 | `data/dvsgesture/` |

### 클래스 목록

| ID | 제스처 | ID | 제스처 |
|----|--------|----|--------|
| 0 | Hand Clap | 6 | Left Arm CCW |
| 1 | Right Hand Wave | 7 | Arm Roll |
| 2 | Left Hand Wave | 8 | Air Drums |
| 3 | Right Arm CW | 9 | Air Guitar |
| 4 | Right Arm CCW | 10 | Other |
| 5 | Left Arm CW | | |

---

## 전처리 파이프라인

```
이벤트 스트림 (x, y, t, p)
  → Downsample(spatial_factor=0.25)
      128×128 → 32×32 공간 좌표 축소
  → ToFrame(sensor_size=(32,32,2), n_time_bins=16)
      이벤트를 16개 시간 bin으로 균일 분할
      출력: [16, 2, 32, 32]
  → DiskCachedDataset
      data/dvsgesture/cache/ 에 변환 결과 캐싱
  → DataLoader + PadTensors(batch_first=False)
      배치 패딩 → [T, B, 2, 32, 32]
```

### 전처리 파라미터

| 파라미터 | 값 | 설명 |
|----------|----|------|
| `spatial_factor` | 0.25 | 공간 다운샘플 비율 (128→32) |
| `n_time_bins` | 16 | 시간 분할 수 = SNN timestep |
| `batch_first` | False | `[T, B, C, H, W]` 형태 반환 |

---

## 모델 구조

`DVSGestureSpikingNet` — Spiking Convolutional Neural Network

```
입력: [T, B, 2, 32, 32]

  for t in range(T):
    x_t = x[t]  →  [B, 2, 32, 32]

    Conv2d(2→32, 3×3, pad=1) + BN + MaxPool(2)
    LIF   →  [B, 32, 16, 16]

    Conv2d(32→64, 3×3, pad=1) + BN + MaxPool(2)
    LIF   →  [B, 64, 8, 8]

    Conv2d(64→128, 3×3, pad=1) + BN + MaxPool(2)
    LIF   →  [B, 128, 4, 4]

    Flatten → [B, 2048]
    Linear(2048→512) + LIF
    Linear(512→11)   + LIF (output)

출력: [T, B, 11]
```

| 파라미터 | 값 |
|----------|----|
| `beta` | 0.9 |
| `spike_grad` | `fast_sigmoid(slope=25)` |
| 학습 파라미터 | 약 1.1M |

---

## 학습 설정

| 파라미터 | 값 |
|----------|----|
| `batch_size` | 16 |
| `num_epochs` | 50 |
| `num_steps` | 16 |
| `learning_rate` | 2e-3 |
| `optimizer` | Adam (β₁=0.9, β₂=0.999) |
| `scheduler` | CosineAnnealingLR |
| `loss` | `SF.mse_count_loss(correct_rate=0.8, incorrect_rate=0.2)` |

---

## 파일 구조

```
spike_nn/
├── dataset/dvs_gesture_dataset.py      # 데이터 로더 (tonic 기반)
├── model/dvs_gesture_spiking_net.py    # DVSGestureSpikingNet 정의
├── train/train_dvs_gesture.py          # 학습 스크립트
└── model_weights/dvsgesture/
    └── best_dvs_gesture_snn.pth
```

---

## 실행 방법

```bash
cd spike_nn
python train/train_dvs_gesture.py
```

최초 실행 시 `data/dvsgesture/` 에 데이터셋이 자동 다운로드되고 캐시가 생성됩니다.
이후 실행은 캐시에서 즉시 로딩됩니다.

---

## 참고

- [tonic 라이브러리](https://tonic.readthedocs.io/)
- [DVS Gesture 논문 (Amir et al., CVPR 2017)](https://openaccess.thecvf.com/content_cvpr_2017/papers/Amir_A_Low_Power_CVPR_2017_paper.pdf)
- [nmnist_classification_pipeline.md](file:///Users/gwshin/Dev/Nanolatis/spike_nn/docs/nmnist_classification_pipeline.md)
