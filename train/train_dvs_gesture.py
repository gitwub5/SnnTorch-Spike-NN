"""
DVS Gesture SNN 학습 스크립트.

IBM DVS Gesture 데이터셋에 대해 Spiking ConvNet을 학습합니다.
- 이벤트 카메라 입력: [T=16, B, 2, 32, 32]
- 출력: 11가지 손 제스처 분류
- 학습 후 최고 성능 모델을 model_weights/dvsgesture/ 에 저장

사용법:
  cd spike_nn
  python train/train_dvs_gesture.py
"""

import sys
from pathlib import Path
import torch
from snntorch import functional as SF

# 프로젝트 루트를 sys.path에 추가
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import DVS_GESTURE_MODEL_WEIGHTS_DIR
from dataset.dvs_gesture_dataset import (
    get_dvs_gesture_dataloaders,
    CLASS_NAMES,
    NUM_CLASSES,
    N_TIME_BINS,
)
from model.dvs_gesture_spiking_net import DVSGestureSpikingNet


# ── 하이퍼파라미터 ─────────────────────────────────────────────────────────────
BATCH_SIZE    = 16      # DVS 프레임 데이터 크기 고려
NUM_EPOCHS    = 50
NUM_STEPS     = N_TIME_BINS   # 16 (dataset n_time_bins와 일치)
LEARNING_RATE = 2e-3
BETA          = 0.9
SPATIAL_FACTOR = 0.25   # 128×128 → 32×32
INPUT_H = int(128 * SPATIAL_FACTOR)   # 32
INPUT_W = int(128 * SPATIAL_FACTOR)   # 32


def select_device() -> torch.device:
    """MPS → CUDA → CPU 우선순위로 디바이스 선택."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def forward_pass(net: DVSGestureSpikingNet, data: torch.Tensor):
    """
    DVS 데이터를 모델에 통과시켜 spike 레코드 반환.

    Args:
        net: DVSGestureSpikingNet
        data: [T, B, 2, H, W] — collate 후 텐서

    Returns:
        spk_rec: [T, B, num_classes]
    """
    spk_rec, _ = net(data)
    return spk_rec


def train():
    device = select_device()
    print(f"Using device: {device}")

    # ── 저장 경로 준비 ──────────────────────────────────────────────────────
    DVS_GESTURE_MODEL_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = DVS_GESTURE_MODEL_WEIGHTS_DIR / "best_dvs_gesture_snn.pth"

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

    # ── 옵티마이저 & 손실 함수 ───────────────────────────────────────────────
    # npx_trainer의 dvsgesture 설정과 동일한 Adam 하이퍼파라미터
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=LEARNING_RATE,
        betas=(0.9, 0.999),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS
    )
    # MSE Count Loss: 정답 클래스에 correct_rate 비율, 나머지에 incorrect_rate 비율의 스파이크 유도
    loss_fn = SF.mse_count_loss(correct_rate=0.8, incorrect_rate=0.2)

    best_acc = 0.0

    print(f"\n{'='*60}")
    print(f" DVS Gesture SNN 학습 시작")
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
            # data:    [T, B, 2, H, W] (PadTensors, batch_first=False)
            # targets: [B]
            data    = data.float().to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            spk_rec = forward_pass(net, data)     # [T, B, 11]

            loss = loss_fn(spk_rec, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = spk_rec.sum(dim=0).max(1)
            train_correct += (predicted == targets).sum().item()
            train_total   += targets.size(0)

            if (batch_idx + 1) % 20 == 0:
                print(
                    f"  Epoch [{epoch+1}/{NUM_EPOCHS}] "
                    f"Step [{batch_idx+1}/{len(train_loader)}] "
                    f"Loss: {loss.item():.4f}"
                )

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
            f"Train Acc: {train_acc:6.2f}% | "
            f"Test Acc: {test_acc:6.2f}% | "
            f"LR: {scheduler.get_last_lr()[0]:.2e}"
        )

        scheduler.step()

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

    print(f"\n{'='*60}")
    print(f" 학습 완료!")
    print(f" Best Test Acc: {best_acc:.2f}%")
    print(f" 모델 저장 위치: {best_model_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    train()
