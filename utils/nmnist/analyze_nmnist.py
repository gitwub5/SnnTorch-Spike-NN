"""
N-MNIST SNN 학습 결과 분석 스크립트.

저장된 모델 가중치를 불러와 다음을 분석합니다:
  1. 가중치 분포 (레이어별 히스토그램)
  2. 혼동 행렬 (Confusion Matrix)
  3. 레이어별 가중치 통계 요약 (mean, std, max)

결과는 results/nmnist/ 에 저장됩니다.

사용법:
  cd spike_nn
  python utils/nmnist/analyze_nmnist.py
"""

import sys
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import NMNIST_MODEL_WEIGHTS_DIR, NMNIST_RESULTS_DIR
from dataset.nmnist_dataset import get_nmnist_dataloaders, CLASS_NAMES, NUM_CLASSES, N_TIME_BINS, SENSOR_SIZE
from model.nmnist_spiking_net import NMNISTSpikingNet

MODEL_PATH = NMNIST_MODEL_WEIGHTS_DIR / "best_nmnist_snn.pth"


def load_model(device):
    """체크포인트에서 모델 로드."""
    if not MODEL_PATH.exists():
        print(f"[ERROR] 모델 없음: {MODEL_PATH}")
        print("  → 먼저 python train/train_nmnist.py 를 실행하세요.")
        sys.exit(1)

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    hp = checkpoint.get("hyperparams", {})

    net = NMNISTSpikingNet(
        num_classes=hp.get("num_classes", NUM_CLASSES),
        beta=hp.get("beta", 0.9),
        input_h=hp.get("input_h", SENSOR_SIZE[1]),
        input_w=hp.get("input_w", SENSOR_SIZE[0]),
    ).to(device)
    net.load_state_dict(checkpoint["model_state_dict"])
    net.eval()

    epoch = checkpoint.get("epoch", "?")
    test_acc = checkpoint.get("test_acc", 0.0)
    print(f"[모델 로드] epoch={epoch}, best_test_acc={test_acc:.2f}%")
    return net


# ── 1. 가중치 분포 히스토그램 ──────────────────────────────────────────────────
def plot_weight_histograms(net, save_path):
    """레이어별 가중치 분포를 히스토그램으로 시각화."""
    layers = {
        "Conv1": net.conv1.weight.data.cpu().numpy().flatten(),
        "Conv2": net.conv2.weight.data.cpu().numpy().flatten(),
        "FC1":   net.fc1.weight.data.cpu().numpy().flatten(),
        "FC2":   net.fc2.weight.data.cpu().numpy().flatten(),
    }

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle("N-MNIST SNN — Weight Distributions by Layer", fontsize=13, fontweight="bold")

    for ax, (name, weights) in zip(axes, layers.items()):
        ax.hist(weights, bins=60, color="#4C8BF5", edgecolor="none", alpha=0.85)
        ax.axvline(weights.mean(), color="red",    linestyle="--", linewidth=1.2, label=f"mean={weights.mean():.3f}")
        ax.axvline(0,              color="gray",   linestyle=":",  linewidth=1.0)
        ax.set_title(f"{name}\n(n={len(weights):,})", fontsize=10)
        ax.set_xlabel("Weight value")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[저장] 가중치 히스토그램 → {save_path}")


# ── 2. 가중치 통계 요약 출력 ───────────────────────────────────────────────────
def print_weight_stats(net):
    """레이어별 가중치 통계를 콘솔에 출력."""
    print("\n[가중치 통계 요약]")
    print(f"{'Layer':<10} {'shape':<22} {'mean':>8} {'std':>8} {'min':>8} {'max':>8}")
    print("-" * 70)

    named_layers = [
        ("Conv1", net.conv1.weight.data),
        ("Conv2", net.conv2.weight.data),
        ("FC1",   net.fc1.weight.data),
        ("FC2",   net.fc2.weight.data),
    ]
    for name, w in named_layers:
        w = w.cpu()
        print(f"{name:<10} {str(tuple(w.shape)):<22} "
              f"{w.mean().item():>8.4f} {w.std().item():>8.4f} "
              f"{w.min().item():>8.4f} {w.max().item():>8.4f}")


# ── 3. 혼동 행렬 ──────────────────────────────────────────────────────────────
def plot_confusion_matrix(net, test_loader, device, save_path):
    """테스트 데이터 전체에 대한 혼동 행렬 시각화."""
    print("\n[혼동 행렬 계산 중...]")
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)

    with torch.no_grad():
        for data, targets in test_loader:
            data    = data.float().to(device)
            targets = targets.to(device)
            spk_rec, _ = net(data)
            _, preds = spk_rec.sum(dim=0).max(1)
            for t, p in zip(targets.cpu().numpy(), preds.cpu().numpy()):
                cm[t][p] += 1

    # 정규화 (행별 비율)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, fontsize=10)
    ax.set_yticklabels(CLASS_NAMES, fontsize=10)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    ax.set_title("N-MNIST SNN — Confusion Matrix (normalized)", fontsize=12, fontweight="bold")

    # 셀에 정확도 값 표시
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            color = "white" if cm_norm[i, j] > 0.6 else "black"
            ax.text(j, i, f"{cm_norm[i,j]:.2f}", ha="center", va="center",
                    fontsize=9, color=color)

    overall_acc = np.diag(cm).sum() / cm.sum() * 100
    fig.suptitle(f"Overall Test Accuracy: {overall_acc:.2f}%", fontsize=11, y=1.01)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[저장] 혼동 행렬 → {save_path}")
    print(f"       Overall Test Acc: {overall_acc:.2f}%")


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    NMNIST_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = (torch.device("mps")  if torch.backends.mps.is_available()  else
              torch.device("cuda") if torch.cuda.is_available()           else
              torch.device("cpu"))
    print(f"Device: {device}")

    net = load_model(device)
    print_weight_stats(net)

    _, test_loader = get_nmnist_dataloaders(batch_size=128, num_workers=0)

    plot_weight_histograms(net, NMNIST_RESULTS_DIR / "weight_histograms.png")
    plot_confusion_matrix(net, test_loader, device, NMNIST_RESULTS_DIR / "confusion_matrix.png")

    print(f"\n분석 결과 저장 위치: {NMNIST_RESULTS_DIR}")


if __name__ == "__main__":
    main()
