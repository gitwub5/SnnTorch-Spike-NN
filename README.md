# Spike-NN

**snnTorch** 기반 Spiking Neural Network(SNN) 학습 프레임워크.

다양한 데이터셋(정적 이미지 / DVS 이벤트 카메라 / 센서 시계열)에 대해
통일된 구조로 SNN 모델을 정의하고 학습시킵니다.

---

## 개요

생물학적 뉴런의 스파이크(spike) 방식을 모델링한 **Spiking Neural Network(SNN)**은
기존 ANN 대비 다음과 같은 특성을 가집니다:

- **시간적 처리**: 입력을 여러 timestep에 걸쳐 순차적으로 처리
- **이진 활성화**: 뉴런이 임계값 초과 시에만 스파이크(0 또는 1) 발생
- **뉴로모픽 하드웨어 호환**: 저전력 엣지 추론 (NPX 칩 등) 에 적합

본 프로젝트는 [snnTorch](https://snntorch.readthedocs.io/) 라이브러리를 사용하며,
BPTT(Backpropagation Through Time) + Surrogate Gradient 방식으로 학습합니다.

---

## 지원 데이터셋

| 데이터셋 | 입력 형태 | 클래스 | 비고 |
|----------|-----------|--------|------|
| **CIFAR-10** | 정적 이미지 32×32 (RGB) | 10 | 표준 벤치마크 |
| **Drift Gas Sensor** | 1D 센서 벡터 (128-feature) | 6 | 시간 드리프트 포함 |
| **N-MNIST** | DVS 이벤트 34×34 | 10 | Neuromorphic MNIST |
| **DVS Gesture** | DVS 이벤트 128×128 → 32×32 | 11 | 손 제스처 분류 |

---

## 프로젝트 구조

```
spike_nn/
├── config.py                    # 전체 경로 상수 (데이터/모델/분석 디렉토리)
├── requirements.txt
│
├── dataset/                     # 데이터 로더
│   ├── cifar10_dataset.py
│   ├── drift_gas_dataset.py
│   ├── nmnist_dataset.py        # N-MNIST (tonic 기반)
│   └── dvs_gesture_dataset.py  # DVS Gesture (tonic 기반)
│
├── model/                       # SNN 모델 정의
│   ├── spiking_net.py           # 기본 FC-SNN
│   ├── cifar10_spiking_net.py   # Conv-SNN (CIFAR-10)
│   ├── nmnist_spiking_net.py    # Conv-SNN (N-MNIST)
│   └── dvs_gesture_spiking_net.py  # Conv-SNN (DVS Gesture)
│
├── train/                       # 학습 스크립트
│   ├── train_cifar10.py
│   ├── train_drift_gas.py
│   ├── train_drift_gas_npx.py
│   ├── train_nmnist.py
│   └── train_dvs_gesture.py
│
├── docs/                        # 파이프라인 문서
│   ├── cifar10_classification_pipeline.md
│   ├── drift_gas_classification_pipeline.md
│   ├── nmnist_classification_pipeline.md
│   └── dvs_gesture_classification_pipeline.md
│
├── data/                        # 데이터셋 저장 (자동 생성)
├── model_weights/               # 학습된 모델 저장 (자동 생성)
└── analyze/                     # 분석 결과 저장
```

---

## 빠른 시작

### 1. 환경 설치

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. 학습 실행

```bash
# N-MNIST (DVS 파이프라인 검증용 — 권장 시작점)
python train/train_nmnist.py

# DVS Gesture
python train/train_dvs_gesture.py

# CIFAR-10
python train/train_cifar10.py

# Drift Gas Sensor (NPX 호환 구조)
python train/train_drift_gas_npx.py
```

> 최초 실행 시 데이터셋이 `data/` 디렉토리에 자동으로 다운로드됩니다.

---

## 학습 방식

### Surrogate Gradient (BPTT)

스파이크 함수는 불연속(non-differentiable)이므로 역전파가 불가능합니다.
snnTorch의 **Surrogate Gradient** (기본: `fast_sigmoid`)를 사용하여
스파이크 함수의 미분을 근사합니다.

### Loss Function

- **정적 데이터** (CIFAR-10, Drift Gas): `SF.ce_rate_loss()` 또는 `SF.mse_count_loss()`
- **DVS 이벤트 데이터** (N-MNIST, DVS Gesture): `SF.mse_count_loss(correct_rate=0.8, incorrect_rate=0.2)`

### DVS 이벤트 전처리

`tonic` 라이브러리를 사용하여 이벤트 스트림을 프레임으로 변환합니다:

```
이벤트 스트림 (x, y, t, p)
  → [Downsample]   공간 축소 (DVS Gesture만 해당: 128→32)
  → [ToFrame]      n_time_bins 개의 프레임으로 분할
  → [DiskCache]    디스크 캐싱 (재실행 최적화)
  → [PadTensors]   배치 패딩 → [T, B, 2, H, W]
```

---

## NPX 칩 호환

`.npx-xarvis/npx_trainer/` 에는 NPX 뉴로모픽 칩용 모델 변환 도구가 포함되어 있습니다.

- `drift_gas_app.cfg` — 모델 아키텍처 정의 (cfg 기반)
- `npx_trainer.py` — 학습 + 양자화 + 테스트벡터 생성

---

## 의존성

| 패키지 | 용도 |
|--------|------|
| `torch` | 딥러닝 프레임워크 |
| `snntorch` | SNN 레이어 (LIF 뉴런, Surrogate Gradient) |
| `tonic` | DVS 이벤트 데이터셋 로딩 및 전처리 |
| `torchvision` | CIFAR-10 등 정적 이미지 데이터셋 |
| `scikit-learn` | Drift Gas 전처리 (StandardScaler) |
