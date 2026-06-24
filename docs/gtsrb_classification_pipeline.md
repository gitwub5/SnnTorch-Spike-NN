# GTSRB (German Traffic Sign Recognition Benchmark) 분류 파이프라인

## 개요

독일 교통 표지판 이미지 데이터셋(GTSRB)을 **LeNet-5 변형 구조의 Spiking Neural Network(SNN)**를 활용해 분류하는 파이프라인.
본 파이프라인은 5-Fold 교차 검증(Cross Validation) 학습 방식을 지원하여 데이터의 일반화 성능을 정밀하게 확보하며, `npx_data_manager.py`의 전처리 요구조건을 동일하게 준수합니다.

---

## 데이터셋

| 항목 | 내용 |
|------|------|
| 데이터셋 | GTSRB (torchvision.datasets.GTSRB 자동 다운로드) |
| 입력 크기 | 32×32 (RGB 3채널) |
| 클래스 | 43개 (다양한 교통 표지판 범주) |
| 학습 샘플 | 39,209장 |
| 테스트 샘플 | 12,630장 |
| 저장 위치 | `data/gtsrb/` |

---

## 전처리 파이프라인

정적 교통 표지판 이미지를 SNN 학습에 적합하도록 정규화 및 스케일링을 진행합니다.

```
정적 RGB 이미지 [Batch, 3, H_raw, W_raw]
  → Resize((32, 32))
  → ToTensor() (픽셀 범위 [0, 1] 변환)
  → Normalize((0, 0, 0), (1, 1, 1))
```

### 시간 도메인 입력 생성 (Constant Current)
이벤트 카메라와 달리 정적 이미지이므로, 지정된 타임스텝 수(`timesteps=4`) 동안 **동일한 입력 이미지 텐서**를 첫 번째 합성곱 레이어에 반복 입력(Direct Step Generation)하여 뉴런의 전압을 누적시킵니다.

---

## 모델 구조 (`GTSRBSpikingNet`)

LeNet-5 구조를 SNN 형태로 변형한 CSNN 모델입니다.

```
입력: [Batch, 3, 32, 32]  (매 timestep마다 반복 주입)

  Conv2d(3→6, 5×5, stride=1, padding=0) + MaxPool(2) + Leaky LIF    → [Batch, 6, 14, 14]
  Conv2d(6→16, 5×5, stride=1, padding=0) + MaxPool(2) + Leaky LIF   → [Batch, 16, 5, 5]
  Flatten → Linear(400→120) + Leaky LIF                              → [Batch, 120]
  Linear(120→84) + Leaky LIF                                         → [Batch, 84]
  Linear(84→43) + Leaky LIF (output=True)                           → [Batch, 43] (최종 출력)

출력: [T=4, Batch, 43]
```

### 뉴런 파라미터 (q8ssi 구조)
- **뉴런 타입**: `snn.Leaky` (LIF 모델)
* **막전압 감쇄 계수 (BETA)**: `1.0` (방전이 일어나지 않는 완전 적분 형태)
* **재설정 메커니즘 (reset_mechanism)**: `'subtract'` (임계값 도달 시 스파이크 전압을 감산)
* **임계값 학습 여부 (learn_threshold)**: `False` (고정 임계값 1.0 사용)
* **대리 그래디언트**: `surrogate.fast_sigmoid(slope=25)`

---

## 학습 설정

| 파라미터 | 값 | 설명 |
|----------|----|------|
| `batch_size` | 128 | 배치 크기 |
| `num_epochs` | 30 | Fold별 최대 학습 에포크 |
| `num_steps` | 4 | 시간축 스텝 수 (timesteps) |
| `kfold` | 5 | 교차 검증 Fold 수 |
| `learning_rate`| 1e-3 | Adam 최적화 도구 학습률 |
| `scheduler` | CosineAnnealingLR | 코사인 스케줄 기반 학습률 감쇄 |
| `loss` | `SF.ce_rate_loss()` | 크로스 엔트로피 레이트 손실 함수 |

---

## 파일 구조

```
spike_nn/
├── dataset/gtsrb_dataset.py       # 전처리 및 K-Fold 분할 데이터 로더
├── model/gtsrb_spiking_net.py     # GTSRBSpikingNet 정의 (LeNet-5 SNN)
├── train/train_gtsrb.py           # 5-Fold 교차 검증 학습 실행 스크립트
├── utils/gtsrb/
│   ├── analyze_gtsrb.py           # 레이어 가중치 히스토그램 및 혼동 행렬 시각화
│   └── infer_gtsrb.py             # 다양한 클래스 무작위 시각화 추론
└── model_weights/gtsrb/
    └── best_gtsrb_snn_fold{0~4}.pth # Fold별 최고 모델 가중치 저장 폴더
```

---

## 실행 방법

### 1. 학습 실행 (5-Fold Cross Validation)
```bash
python train/train_gtsrb.py
```
- 실행 시 데이터셋이 `data/gtsrb/`에 자동 다운로드되며, 5개 Fold의 교차 검증 학습이 에포크마다 진행됩니다.
- 학습 결과 최고 검증 성능 가중치는 `model_weights/gtsrb/`에 저장됩니다.

### 2. 가중치 및 에러율 분석
```bash
python utils/gtsrb/analyze_gtsrb.py
```
- Fold 0 가중치(`best_gtsrb_snn_fold0.pth`)를 기반으로 각 Conv 및 FC 레이어 가중치의 수렴 형태(히스토그램)와 전체 테스트셋 오차행렬(`confusion_matrix.png`)을 `analyze/gtsrb/` 경로에 저장합니다.

### 3. 무작위 클래스 다중 추론 시각화
```bash
python utils/gtsrb/infer_gtsrb.py
```
- 무작위로 선별된 6개의 서로 다른 교통 표지판 테스트 이미지를 SNN 모델에 주입하여, 출력 뉴런들의 타임스텝별 스파이크 발생 패턴(Raster Plot) 및 누적 발화 빈도 비교막대를 시각화한 결과(`inference_results.png`)를 저장합니다.
