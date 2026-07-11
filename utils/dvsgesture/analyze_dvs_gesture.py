"""
DVS Gesture SNN 학습 결과 분석 스크립트.

저장된 모델 가중치를 불러와 다음 분석을 수행하고 보고서용 이미지를 생성합니다:
  1. 가중치 분포 시각화 (각 레이어별 가중치 히스토그램)
  2. 혼동 행렬 (Confusion Matrix, 11가지 클래스 분류 정확도)
  3. 레이어별 가중치 기초 통계량 요약 출력 (Shape, Mean, Std, Min, Max)

결과물은 analyze/dvsgesture/ 에 저장됩니다.

사용법:
  cd spike_nn
  python utils/dvsgesture/analyze_dvs_gesture.py
"""

import sys
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt

# 프로젝트 루트 경로 추가
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import DVS_GESTURE_MODEL_WEIGHTS_DIR, DVS_GESTURE_ANALYZE_DIR
from dataset.dvs_gesture_dataset import (
    get_dvs_gesture_dataloaders,
    CLASS_NAMES,
    NUM_CLASSES,
    N_TIME_BINS,
    SENSOR_SIZE_DOWNSAMPLED,
)
from model.dvs_gesture_spiking_net import DVSGestureSpikingNet

MODEL_PATH = DVS_GESTURE_MODEL_WEIGHTS_DIR / "best_dvs_gesture_snn.pth"


def load_model(device):
    """체크포인트에서 모델 로드."""
    if not MODEL_PATH.exists():
        print(f"[ERROR] 모델 파일이 존재하지 않습니다: {MODEL_PATH}")
        print("  → 먼저 python train/train_dvs_gesture.py 를 실행하여 학습을 완료하세요.")
        sys.exit(1)

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    hp = checkpoint.get("hyperparams", {})

    net = DVSGestureSpikingNet(
        num_classes=hp.get("num_classes", NUM_CLASSES),
        beta=hp.get("beta", 0.9),
        input_h=hp.get("input_h", SENSOR_SIZE_DOWNSAMPLED[1]),
        input_w=hp.get("input_w", SENSOR_SIZE_DOWNSAMPLED[0]),
    ).to(device)
    net.load_state_dict(checkpoint["model_state_dict"])
    net.eval()

    epoch = checkpoint.get("epoch", "?")
    test_acc = checkpoint.get("test_acc", 0.0)
    print(f"[모델 로드 성공] Epoch: {epoch} | Best Test Acc: {test_acc:.2f}%")
    return net


# ── 1. 가중치 분포 히스토그램 시각화 ──────────────────────────────────────────
def plot_weight_histograms(net, save_path):
    """레이어별 가중치 분포를 1x5 서브플롯 히스토그램으로 시각화."""
    layers = {
        "Conv1": net.conv1.weight.data.cpu().numpy().flatten(),
        "Conv2": net.conv2.weight.data.cpu().numpy().flatten(),
        "Conv3": net.conv3.weight.data.cpu().numpy().flatten(),
        "FC1":   net.fc1.weight.data.cpu().numpy().flatten(),
        "FC2":   net.fc2.weight.data.cpu().numpy().flatten(),
    }

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle("DVS Gesture SNN — Weight Distributions by Layer", fontsize=14, fontweight="bold", y=1.02)

    for ax, (name, weights) in zip(axes, layers.items()):
        ax.hist(weights, bins=60, color="#4C8BF5", edgecolor="none", alpha=0.85)
        # 평균값 가이드라인선
        ax.axvline(weights.mean(), color="red", linestyle="--", linewidth=1.2, label=f"mean={weights.mean():.3f}")
        ax.axvline(0, color="gray", linestyle=":", linewidth=1.0)
        
        ax.set_title(f"{name}\n(n={len(weights):,})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Weight value", fontsize=8)
        ax.set_ylabel("Count", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[저장 완료] 가중치 히스토그램 → {save_path}")


# ── 2. 가중치 통계 요약 콘솔 출력 ─────────────────────────────────────────────
def print_weight_stats(net):
    """레이어별 가중치 텐서 형상 및 통계 요약을 출력."""
    print("\n[가중치 기초 통계량 요약]")
    print(f"{'Layer':<12} {'shape':<22} {'mean':>8} {'std':>8} {'min':>8} {'max':>8}")
    print("-" * 72)

    named_layers = [
        ("Conv1", net.conv1.weight.data),
        ("Conv2", net.conv2.weight.data),
        ("Conv3", net.conv3.weight.data),
        ("FC1",   net.fc1.weight.data),
        ("FC2",   net.fc2.weight.data),
    ]
    for name, w in named_layers:
        w_cpu = w.cpu()
        print(f"{name:<12} {str(tuple(w_cpu.shape)):<22} "
              f"{w_cpu.mean().item():>8.4f} {w_cpu.std().item():>8.4f} "
              f"{w_cpu.min().item():>8.4f} {w_cpu.max().item():>8.4f}")


# ── 3. 혼동 행렬 시각화 ──────────────────────────────────────────────────────
def plot_confusion_matrix(net, test_loader, device, save_path):
    """테스트 데이터 전체를 예측해 혼동 행렬 시각화."""
    print("\n[혼동 행렬 계산 및 성능 측정 진행 중...]")
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)

    with torch.no_grad():
        for data, targets in test_loader:
            data    = data.float().to(device)
            targets = targets.to(device)
            spk_rec, _ = net(data)
            # 총 타임스텝의 스파이크 수를 합산하여 최대값을 가진 클래스 예측
            _, preds = spk_rec.sum(dim=0).max(1)
            for t, p in zip(targets.cpu().numpy(), preds.cpu().numpy()):
                cm[t][p] += 1

    # 정규화 적용 (각 행의 합으로 나누어 비율 계산)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, fontsize=8, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES, fontsize=8)
    ax.set_xlabel("Predicted Label", fontsize=10)
    ax.set_ylabel("True Label", fontsize=10)
    ax.set_title("DVS Gesture SNN — Confusion Matrix (Normalized)", fontsize=12, fontweight="bold")

    # 각 그리드 셀 마다 확률 값 텍스트 표시
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            # 배경색 명도에 따라 텍스트 글씨 색 지정
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color=color)

    overall_acc = np.diag(cm).sum() / cm.sum() * 100
    fig.suptitle(f"Overall Test Accuracy: {overall_acc:.2f}%", fontsize=11, y=1.01)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[저장 완료] 혼동 행렬 → {save_path}")
    print(f"  → 계산된 전체 Test Acc: {overall_acc:.2f}%")


def main():
    DVS_GESTURE_ANALYZE_DIR.mkdir(parents=True, exist_ok=True)

    device = (torch.device("mps")  if torch.backends.mps.is_available()  else
              torch.device("cuda") if torch.cuda.is_available()           else
              torch.device("cpu"))
    print(f"Device: {device}")

    # 모델 가중치 복원
    net = load_model(device)
    
    # 1. 가중치 통계 출력
    print_weight_stats(net)

    # 데이터 로더 셋업 (테스트)
    _, test_loader, _ = get_dvs_gesture_dataloaders(
        batch_size=32,
        n_time_bins=N_TIME_BINS,
        spatial_factor=0.5, # 64x64 해상도
        num_workers=0,
    )

    # 2. 가중치 분포 시각화
    plot_weight_histograms(net, DVS_GESTURE_ANALYZE_DIR / "weight_histograms.png")
    
    # 3. 오차 행렬 시각화
    plot_confusion_matrix(net, test_loader, device, DVS_GESTURE_ANALYZE_DIR / "confusion_matrix.png")

    print(f"\n모든 분석 이미지와 결과는 {DVS_GESTURE_ANALYZE_DIR} 에 성공적으로 저장되었습니다.")


if __name__ == "__main__":
    main()
