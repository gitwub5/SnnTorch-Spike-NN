# CIFAR-10 분류 파이프라인

## 개요

CIFAR-10 (32×32 RGB 이미지, 10 클래스)을 **Spiking Convolutional Neural Network(CSNN)**으로 분류하는 파이프라인.

정적 이미지 입력을 여러 timestep에 걸쳐 반복 주입하고,
각 timestep의 출력 스파이크를 합산하여 클래스를 결정합니다.

---

## 데이터셋

| 항목 | 내용 |
|------|------|
| 데이터셋 | CIFAR-10 (torchvision 자동 다운로드) |
| 입력 크기 | 32×32 (RGB 3채널) |
| 클래스 | 10 (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck) |
| 학습 | 50,000장 |
| 테스트 | 10,000장 |

### 데이터 증강 (학습용)

```
RandomCrop(32, padding=4)
RandomHorizontalFlip()
ToTensor()
Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010))
```

---

## 모델 구조

`CIFAR10SpikingNet` — VGG-style Spiking Convolutional Network

```
입력: [B, 3, 32, 32]  (매 timestep마다 동일한 이미지 입력)

  Conv2d(3→64, 3×3) + MaxPool(2) + LIF    → [B, 64, 16, 16]
  Conv2d(64→128, 3×3) + MaxPool(2) + LIF  → [B, 128, 8, 8]
  Conv2d(128→256, 3×3) + MaxPool(2) + LIF → [B, 256, 4, 4]
  Flatten → Linear(4096→1024) + LIF
  Linear(1024→10) + LIF (output=True)

출력: [T, B, 10]  (각 timestep의 스파이크 레코드)
```

### LIF 뉴런 설정

| 파라미터 | 값 |
|----------|----|
| `beta` | 0.9 |
| `spike_grad` | `fast_sigmoid()` |
| `output` | 마지막 레이어만 `True` |

---

## 학습 설정

| 파라미터 | 값 |
|----------|----|
| `batch_size` | 128 |
| `num_epochs` | 50 |
| `num_steps` | 25 |
| `learning_rate` | 1e-3 |
| `optimizer` | Adam |
| `scheduler` | CosineAnnealingLR |
| `loss` | `SF.ce_rate_loss()` |

### Forward Pass 패턴

정적 이미지는 매 timestep마다 동일한 값을 반복 입력합니다 (Constant Current 방식):

```python
for step in range(num_steps):
    spk, mem = net(data, num_steps)   # 동일한 data를 T번 반복
```

---

## 파일 구조

```
spike_nn/
├── dataset/cifar10_dataset.py        # 데이터 로더 (torchvision 기반)
├── model/cifar10_spiking_net.py      # CIFAR10SpikingNet 정의
├── train/train_cifar10.py            # 학습 스크립트
└── model_weights/cifar10/
    └── best_cifar10_snn.pth          # 최고 성능 모델 저장
```

---

## 실행 방법

```bash
cd spike_nn
python train/train_cifar10.py
```

학습 중 에폭별 Train/Test Accuracy 및 Learning Rate가 출력되며,
Test Accuracy 기준으로 최고 성능 모델이 자동 저장됩니다.
