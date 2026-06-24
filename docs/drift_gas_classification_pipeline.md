# Drift Gas Sensor 분류 파이프라인

## 개요

UCI **Gas Sensor Array Drift Dataset**을 이용해 6가지 가스를 분류하는 SNN 파이프라인.

센서는 시간이 지남에 따라 반응이 미세하게 틀어지는 **Drift 현상**이 발생합니다.
초기 수집 데이터로 학습하고 나중 데이터로 테스트하여 Drift 영향을 분석합니다.

---

## 데이터셋

| 항목 | 내용 |
|------|------|
| 출처 | UCI Gas Sensor Array Drift Dataset |
| 특징 | 16개 센서 × 8개 통계값 = **128차원 벡터** |
| 클래스 | 6개 (Ethanol, Ethylene, Ammonia, Acetaldehyde, Acetone, Toluene) |
| 배치 | 총 10 batch (36개월간 시간순 수집) |
| 저장 위치 | `data_raw/drift_gas_sensor/batch1.dat ~ batch10.dat` |

### 학습/테스트 분할

| 구분 | 배치 |
|------|------|
| 학습 | Batch 1 (센서가 신선한 초기 데이터) |
| 테스트 | Batch 2 (미세한 드리프트 시작) |

---

## 전처리

```
raw 이벤트 (128-feature 벡터, LIBSVM 포맷)
  → StandardScaler (학습 데이터 기준 정규화)
  → torch.Tensor [N, 128]
  → DataLoader
```

---

## 모델 구조

`GasSensorSNN` — 3층 FC Spiking Network

```
입력: [B, 128]  (매 timestep마다 동일한 벡터 입력)

  Linear(128→256, bias=False) + LIF (β=0.95, reset=subtract)
  Linear(256→128, bias=False) + LIF (β=0.95, reset=subtract)
  Linear(128→6,   bias=False) + LIF (β=0.95, reset=subtract)

출력: [T, B, 6]
```

### Forward Pass 패턴

정적 벡터 데이터를 T=50 timestep 동안 동일하게 반복 주입합니다 (Constant Current):

```python
utils.reset(net)
for step in range(num_steps):   # T = 50
    spk_out = net(data)         # 매번 동일한 data 입력
    spk_rec.append(spk_out)
spk_rec = torch.stack(spk_rec)  # [50, B, 6]
```

입력값이 클수록 막전압이 빠르게 쌓여 스파이크를 자주 발생시키고,
작은 값은 드물게 발생시켜 자연스러운 내부 인코딩이 이루어집니다.

---

## 학습 설정

| 파라미터 | 값 |
|----------|----|
| `batch_size` | 64 |
| `num_epochs` | 20 |
| `num_steps` | 50 |
| `optimizer` | Adam |
| `loss` | `SF.mse_count_loss(correct_rate=0.8, incorrect_rate=0.2)` |

### Loss 함수 설명

`mse_count_loss`는 각 클래스 뉴런의 총 스파이크 카운트 기반 MSE Loss:
- **정답 클래스** — 전체 timestep의 80% 만큼 스파이크 유도
- **오답 클래스** — 전체 timestep의 20% 만큼 억제

---

## 파일 구조

```
spike_nn/
├── data_raw/drift_gas_sensor/         # 원본 데이터 (batch1.dat ~ batch10.dat)
├── dataset/drift_gas_dataset.py       # DataLoader + StandardScaler
├── train/train_drift_gas.py           # 학습 스크립트
├── utils/drift_gas_sensor/
│   ├── visualize_drift_gas.py         # PCA 시각화
│   └── visualize_drift_prediction.py  # Batch별 정확도 시각화
├── analyze/drift_gas_sensor/          # 시각화 결과
└── model_weights/drift_gas_sensor/
    └── best_drift_gas_snn.pth
```

---

## 실행 방법

### 1. 데이터 시각화 (선택)

```bash
python utils/drift_gas_sensor/visualize_drift_gas.py
```

`analyze/drift_gas_sensor/` 에 PCA 시각화 결과가 저장됩니다.

### 2. 학습

```bash
python train/train_drift_gas.py
```

### 3. Drift 정확도 시각화 (선택)

```bash
python utils/drift_gas_sensor/visualize_drift_prediction.py
```

학습된 모델로 Batch 1~10 전체를 평가하여 시간에 따른 정확도 하락을 시각화합니다.

---

## 실험 결과 예시

| Batch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|-------|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| Acc % | 96.4 | 89.9 | 76.4 | 54.0 | 35.5 | 26.8 | 26.1 | 14.0 | 45.7 | 46.9 |

Batch 1 학습 모델이 시간이 흐를수록 센서 드리프트로 인해 정확도가 급격히 하락합니다.

---

## 튜닝 포인트

| 항목 | 기본값 | 조정 방향 |
|------|--------|-----------|
| `num_steps` | 50 | 늘릴수록 스파이크 카운트 정밀도 향상 |
| `train_batches` | `[1]` | `[1,2,...,5]`로 확장 시 일반화 성능 향상 |
| `beta` | 0.95 | 높을수록 과거 입력 영향 오래 지속 |
| `correct_rate` | 0.8 | 조정 시 스파이크 분포 변경 |
