"""
GTSRB SNN 학습 결과 분석 스크립트.

저장된 모델 가중치(Fold 0 기준)를 불러와 다음을 분석합니다:
  1. 가중치 분포 (레이어별 히스토그램)
  2. 혼동 행렬 (Confusion Matrix, 43개 클래스)
  3. 레이어별 가중치 통계 요약 (mean, std, max)

결과는 results/gtsrb/ 에 저장됩니다.

사용법:
  cd spike_nn
  python utils/gtsrb/analyze_gtsrb.py
"""

import sys
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import GTSRB_MODEL_WEIGHTS_DIR, GTSRB_RESULTS_DIR
from dataset.gtsrb_dataset import get_gtsrb_kfold_loaders
from model.gtsrb_spiking_net import GTSRBSpikingNet

MODEL_PATH = GTSRB_MODEL_WEIGHTS_DIR / "best_gtsrb_snn_fold0.pth"
NUM_CLASSES = 43


def load_model(device):
    """체크포인트에서 모델 로드."""
    if not MODEL_PATH.exists():
        print(f"[ERROR] 모델 파일 없음: {MODEL_PATH}")
        print("  → 먼저 python train/train_gtsrb.py 를 실행해 학습을 마쳐주세요.")
        sys.exit(1)

    state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    net = GTSRBSpikingNet(beta=1.0).to(device)
    net.load_state_dict(state_dict)
    net.eval()

    print(f"[모델 로드 완료] 가중치 위치: {MODEL_PATH}")
    return net


# ── 1. 가중치 분포 히스토그램 ──────────────────────────────────────────────────
def plot_weight_histograms(net, save_path):
    """레이어별 가중치 분포를 히스토그램으로 시각화."""
    layers = {
        "Conv1": net.conv1.weight.data.cpu().numpy().flatten(),
        "Conv2": net.conv2.weight.data.cpu().numpy().flatten(),
        "FC1":   net.fc1.weight.data.cpu().numpy().flatten(),
        "FC2":   net.fc2.weight.data.cpu().numpy().flatten(),
        "FC3":   net.fc3.weight.data.cpu().numpy().flatten(),
    }

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle("GTSRB SNN — Weight Distributions by Layer", fontsize=14, fontweight="bold")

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
        ("FC3",   net.fc3.weight.data),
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
            data = data.to(device)
            # GTSRB 모델은 [T, B, C, H, W]가 아닌 [B, C, H, W]를 받아 내부 루프에서 T스텝 시뮬레이션
            spk_rec, _ = net(data, num_steps=4)
            _, preds = spk_rec.sum(dim=0).max(1)
            for t, p in zip(targets.cpu().numpy(), preds.cpu().numpy()):
                cm[t][p] += 1

    # 정규화 (행별 비율, 나눗셈 에러 방지용으로 분모에 1e-6 추가)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-6)

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 43개 클래스이므로 축 단위를 5간격으로 표시하여 가독성 증대
    ticks = np.arange(0, NUM_CLASSES, 5)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(ticks, fontsize=9)
    ax.set_yticklabels(ticks, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    ax.set_title("GTSRB SNN — Confusion Matrix (normalized)", fontsize=12, fontweight="bold")

    overall_acc = np.diag(cm).sum() / cm.sum() * 100
    fig.suptitle(f"Overall Test Accuracy: {overall_acc:.2f}%", fontsize=11, y=1.01)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[저장] 혼동 행렬 → {save_path}")
    print(f"       Overall Test Acc: {overall_acc:.2f}%")


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    GTSRB_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = (torch.device("mps")  if torch.backends.mps.is_available()  else
              torch.device("cuda") if torch.cuda.is_available()           else
              torch.device("cpu"))
    print(f"Device: {device}")

    net = load_model(device)
    print_weight_stats(net)

    # Fold 0의 데이터 로더를 이용해 테스트 로더 로드
    _, _, test_loader = get_gtsrb_kfold_loaders(kfold_index=0, batch_size=128)

    plot_weight_histograms(net, GTSRB_RESULTS_DIR / "weight_histograms.png")
    plot_confusion_matrix(net, test_loader, device, GTSRB_RESULTS_DIR / "confusion_matrix.png")

    print(f"\n분석 결과 저장 위치: {GTSRB_RESULTS_DIR}")


if __name__ == "__main__":
    main()
