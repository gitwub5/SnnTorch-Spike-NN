"""
DVS Gesture SNN 학습 스크립트 (오리지널 단일 파이프라인, 100 에포크).

IBM DVS Gesture 데이터셋에 대해 Spiking ConvNet을 학습합니다.
사용자 요청에 따라 K-Fold를 완전히 제거하고 1,077개 전체 데이터를 사용하는 오리지널 단일 학습 파이프라인으로 롤백하였습니다.
- 입력 크기: [T=32, B, 2, 64, 64] (다운샘플링 spatial_factor=0.5)
- 출력: 11가지 손 제스처 분류
- 학습 후 최고 성능 모델을 model_weights/dvsgesture/ 에 저장
- 학습 완료 후 analyze/dvsgesture/ 에 요약 리포트 작성

사용법:
  cd spike_nn
  python train/train_dvs_gesture.py
"""

import sys
import datetime
from pathlib import Path
import torch
from snntorch import functional as SF

# 프로젝트 루트를 sys.path에 추가
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import DVS_GESTURE_MODEL_WEIGHTS_DIR, DVS_GESTURE_ANALYZE_DIR
from dataset.dvs_gesture_dataset import (
    get_dvs_gesture_dataloaders,
    CLASS_NAMES,
    NUM_CLASSES,
    N_TIME_BINS,
)
from model.dvs_gesture_spiking_net import DVSGestureSpikingNet
from utils.quantize_utils import quantize_beta


# ── 하이퍼파라미터 ─────────────────────────────────────────────────────────────
BATCH_SIZE    = 16      # DVS 프레임 데이터 크기 고려
NUM_EPOCHS    = 100     # 50 -> 100 상향 조정
NUM_STEPS     = N_TIME_BINS   # 32 (dataset n_time_bins와 일치)
LEARNING_RATE = 2e-3
BETA          = quantize_beta(0.9)  # 0.8984375 (npx-trainer와 동일한 양자화)
SPATIAL_FACTOR = 0.5   # 128×128 → 64×64
INPUT_H = int(128 * SPATIAL_FACTOR)   # 64
INPUT_W = int(128 * SPATIAL_FACTOR)   # 64


def select_device() -> torch.device:
    """MPS → CUDA → CPU 우선순위로 디바이스 선택."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def forward_pass(net: DVSGestureSpikingNet, data: torch.Tensor):
    """DVS 데이터를 모델에 통과시켜 spike 레코드 반환."""
    spk_rec, _ = net(data)
    return spk_rec


def train():
    device = select_device()
    print(f"Using device: {device}")

    # ── 저장 경로 준비 ──────────────────────────────────────────────────────
    DVS_GESTURE_MODEL_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    DVS_GESTURE_ANALYZE_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = DVS_GESTURE_MODEL_WEIGHTS_DIR / "best_dvs_gesture_snn.pth"

    # ── 학습 기록 리스트 ───────────────────────────────────────────────────
    history = []

    # ── 데이터 로더 ─────────────────────────────────────────────────────────
    print("\n데이터셋 로딩 중... (최초 실행 시 다운로드 + 변환 캐싱)")
    train_loader, test_loader, sensor_size = get_dvs_gesture_dataloaders(
        batch_size=BATCH_SIZE,
        n_time_bins=NUM_STEPS,
        spatial_factor=SPATIAL_FACTOR,
        num_workers=0,  # Mac MPS 환경에서는 0 권장
    )

    # ── 모델 ────────────────────────────────────────────────────────────────
    net = DVSGestureSpikingNet(
        num_classes=NUM_CLASSES,
        beta=BETA,
        input_h=INPUT_H,
        input_w=INPUT_W,
    ).to(device)

    total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"\n모델 파라미터 수: {total_params:,}")

    # ── 옵티마이저 & 손실 함수 ───────────────────────────────────────────
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=LEARNING_RATE,
        betas=(0.9, 0.999),
    )
    loss_fn = SF.mse_count_loss(correct_rate=0.8, incorrect_rate=0.2)

    best_acc = 0.0

    print(f"\n{'='*60}")
    print(f" DVS Gesture SNN 학습 시작 (원래 단일 분할 파이프라인, 100 에포크)")
    print(f"  Epochs: {NUM_EPOCHS}, Batch: {BATCH_SIZE}, Timesteps: {NUM_STEPS}")
    print(f"  Input shape: [{NUM_STEPS}, B, 2, {INPUT_H}, {INPUT_W}]")
    print(f"{'='*60}\n")

    for epoch in range(NUM_EPOCHS):

        # ── Training ──────────────────────────────────────────────────────
        net.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_idx, (data, targets) in enumerate(train_loader):
            data    = data.float().to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            spk_rec = forward_pass(net, data)

            loss = loss_fn(spk_rec, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = spk_rec.sum(dim=0).max(1)
            train_correct += (predicted == targets).sum().item()
            train_total   += targets.size(0)

        train_acc = 100.0 * train_correct / train_total

        # ── Evaluation ────────────────────────────────────────────────────
        net.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for data, targets in test_loader:
                data    = data.float().to(device)
                targets = targets.to(device)

                spk_rec = forward_pass(net, data)
                loss = loss_fn(spk_rec, targets)

                test_loss    += loss.item()
                _, predicted  = spk_rec.sum(dim=0).max(1)
                test_correct += (predicted == targets).sum().item()
                test_total   += targets.size(0)

        test_acc = 100.0 * test_correct / test_total

        print(
            f"Epoch [{epoch+1:>3}/{NUM_EPOCHS}] | "
            f"Train Loss: {train_loss/len(train_loader):.4f} | "
            f"Train Acc: {train_acc:6.2f}% | "
            f"Test Acc: {test_acc:6.2f}% | "
            f"LR: {LEARNING_RATE:.2e}"
        )

        # ── 최고 모델 저장 ─────────────────────────────────────────────────
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": net.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "test_acc": test_acc,
                    "hyperparams": {
                        "num_classes": NUM_CLASSES,
                        "beta": BETA,
                        "num_steps": NUM_STEPS,
                        "spatial_factor": SPATIAL_FACTOR,
                        "input_h": INPUT_H,
                        "input_w": INPUT_W,
                    },
                },
                best_model_path,
            )
            print(f"  → Best model saved! (Test Acc: {best_acc:.2f}%)")

        # 에포크 기록 저장
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss / len(train_loader),
            "train_acc": train_acc,
            "test_loss": test_loss / len(test_loader),
            "test_acc": test_acc
        })

    # ── 결과 저장 및 요약 리포트 작성 ──────────────────────────────────────────
    # 1. train_history.csv 저장
    csv_path = DVS_GESTURE_ANALYZE_DIR / "train_history.csv"
    with open(csv_path, mode="w", encoding="utf-8") as f:
        f.write("epoch,train_loss,train_acc,test_loss,test_acc\n")
        for h in history:
            f.write(f"{h['epoch']},{h['train_loss']:.6f},{h['train_acc']:.2f},{h['test_loss']:.6f},{h['test_acc']:.2f}\n")

    # 2. report.txt 저장 (이어붙이기 추가 기록 모드 유지)
    report_path = DVS_GESTURE_ANALYZE_DIR / "report.txt"
    file_exists = report_path.exists()
    
    with open(report_path, mode="a", encoding="utf-8") as f:
        if file_exists:
            f.write("\n\n" + "="*80 + "\n\n")
        f.write("============================================================\n")
        f.write(" DVS Gesture SNN 학습 요약 리포트 (원래 단일 분할 파이프라인)\n")
        f.write("============================================================\n")
        f.write(f"학습 일시: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"최고 Test 정확도 (Best Acc): {best_acc:.2f}%\n")
        f.write(f"최종 에포크: {NUM_EPOCHS}\n")
        f.write("\n[하이퍼파라미터]\n")
        f.write(f"- Batch Size: {BATCH_SIZE}\n")
        f.write(f"- Epochs: {NUM_EPOCHS}\n")
        f.write(f"- Timesteps (Steps): {NUM_STEPS}\n")
        f.write(f"- Learning Rate: {LEARNING_RATE} (Fixed)\n")
        f.write(f"- Beta (Decay rate): {BETA}\n")
        f.write(f"- Spatial Factor: {SPATIAL_FACTOR}\n")
        f.write(f"- Input Size: {INPUT_H}x{INPUT_W}\n")
        f.write("============================================================\n")

    print(f"\n{'='*60}")
    print(f" 학습 완료!")
    print(f" Best Test Acc: {best_acc:.2f}%")
    print(f" 모델 저장 위치: {best_model_path}")
    print(f" 로그 저장 위치: {DVS_GESTURE_ANALYZE_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    train()
