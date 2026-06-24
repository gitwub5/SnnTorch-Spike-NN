"""
N-MNIST SNN 학습 스크립트.

DVS 이벤트 기반 숫자 분류 (0~9, 10 클래스).
DVS Gesture 학습 전 파이프라인 검증 및 하이퍼파라미터 탐색용.

N-MNIST vs DVS Gesture:
  - 입력: 34×34 (다운샘플 불필요)
  - 클래스: 10
  - 샘플: 60k/10k (DVS Gesture의 ~55배)
  - 수렴 빠름 → SNN timestep 처리 방식 검증에 적합

사용법:
  cd spike_nn
  python train/train_nmnist.py
"""

import sys
from pathlib import Path
import torch
from snntorch import functional as SF

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import NMNIST_MODEL_WEIGHTS_DIR
from dataset.nmnist_dataset import (
    get_nmnist_dataloaders,
    NUM_CLASSES,
    N_TIME_BINS,
    SENSOR_SIZE,
)
from model.nmnist_spiking_net import NMNISTSpikingNet


# ── 하이퍼파라미터 ─────────────────────────────────────────────────────────────
BATCH_SIZE    = 64
NUM_EPOCHS    = 30
NUM_STEPS     = N_TIME_BINS   # 16
LEARNING_RATE = 2e-3
BETA          = 0.9
INPUT_H = SENSOR_SIZE[1]   # 34
INPUT_W = SENSOR_SIZE[0]   # 34


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train():
    device = select_device()
    print(f"Using device: {device}")

    # ── 저장 경로 ────────────────────────────────────────────────────────────
    NMNIST_MODEL_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = NMNIST_MODEL_WEIGHTS_DIR / "best_nmnist_snn.pth"

    # ── 데이터 로더 ──────────────────────────────────────────────────────────
    print("\n데이터셋 로딩 중... (최초 실행 시 다운로드 + 변환 캐싱)")
    train_loader, test_loader = get_nmnist_dataloaders(
        batch_size=BATCH_SIZE,
        n_time_bins=NUM_STEPS,
        num_workers=0,
    )

    # ── 모델 ─────────────────────────────────────────────────────────────────
    net = NMNISTSpikingNet(
        num_classes=NUM_CLASSES,
        beta=BETA,
        input_h=INPUT_H,
        input_w=INPUT_W,
    ).to(device)

    total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"\n모델 파라미터 수: {total_params:,}")

    # ── 옵티마이저 & 손실 ────────────────────────────────────────────────────
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=LEARNING_RATE,
        betas=(0.9, 0.999),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS
    )
    loss_fn = SF.mse_count_loss(correct_rate=0.8, incorrect_rate=0.2)

    best_acc = 0.0

    print(f"\n{'='*60}")
    print(f" N-MNIST SNN 학습 시작")
    print(f"  Epochs: {NUM_EPOCHS}, Batch: {BATCH_SIZE}, Timesteps: {NUM_STEPS}")
    print(f"  Input shape: [{NUM_STEPS}, B, 2, {INPUT_H}, {INPUT_W}]")
    print(f"{'='*60}\n")

    for epoch in range(NUM_EPOCHS):

        # ── Training ────────────────────────────────────────────────────────
        net.train()
        train_loss    = 0.0
        train_correct = 0
        train_total   = 0

        for batch_idx, (data, targets) in enumerate(train_loader):
            # data:    [T, B, 2, 34, 34]  (PadTensors, batch_first=False)
            # targets: [B]
            data    = data.float().to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            spk_rec, _ = net(data)       # [T, B, 10]

            loss = loss_fn(spk_rec, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = spk_rec.sum(dim=0).max(1)
            train_correct += (predicted == targets).sum().item()
            train_total   += targets.size(0)

            if (batch_idx + 1) % 100 == 0:
                print(
                    f"  Epoch [{epoch+1}/{NUM_EPOCHS}] "
                    f"Step [{batch_idx+1}/{len(train_loader)}] "
                    f"Loss: {loss.item():.4f}"
                )

        train_acc = 100.0 * train_correct / train_total

        # ── Evaluation ──────────────────────────────────────────────────────
        net.eval()
        test_loss    = 0.0
        test_correct = 0
        test_total   = 0

        with torch.no_grad():
            for data, targets in test_loader:
                data    = data.float().to(device)
                targets = targets.to(device)

                spk_rec, _ = net(data)
                loss = loss_fn(spk_rec, targets)

                test_loss    += loss.item()
                _, predicted  = spk_rec.sum(dim=0).max(1)
                test_correct += (predicted == targets).sum().item()
                test_total   += targets.size(0)

        test_acc = 100.0 * test_correct / test_total

        print(
            f"Epoch [{epoch+1:>2}/{NUM_EPOCHS}] | "
            f"Train Acc: {train_acc:6.2f}% | "
            f"Test Acc: {test_acc:6.2f}% | "
            f"LR: {scheduler.get_last_lr()[0]:.2e}"
        )

        scheduler.step()

        # ── 최고 모델 저장 ───────────────────────────────────────────────────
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
