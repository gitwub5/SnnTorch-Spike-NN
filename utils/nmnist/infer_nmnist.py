"""
N-MNIST SNN 추론 시각화 스크립트.

저장된 모델 가중치로 테스트 샘플을 추론하고 시각화합니다:
  1. DVS 이벤트 프레임 (ON/OFF polarity 채널)
  2. 타임스텝별 출력 스파이크 레코드 (raster plot)
  3. 최종 예측 결과 (True vs Predicted)

결과는 analyze/nmnist/ 에 저장됩니다.

사용법:
  cd spike_nn
  python utils/nmnist/infer_nmnist.py
"""

import sys
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import NMNIST_MODEL_WEIGHTS_DIR, NMNIST_ANALYZE_DIR
from dataset.nmnist_dataset import get_nmnist_dataloaders, CLASS_NAMES, NUM_CLASSES, N_TIME_BINS, SENSOR_SIZE
from model.nmnist_spiking_net import NMNISTSpikingNet

MODEL_PATH = NMNIST_MODEL_WEIGHTS_DIR / "best_nmnist_snn.pth"
NUM_SAMPLES = 6   # 시각화할 샘플 수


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

    test_acc = checkpoint.get("test_acc", 0.0)
    print(f"[모델 로드] best_test_acc={test_acc:.2f}%")
    return net


def run_inference(net, data, device):
    """
    단일 샘플 또는 배치에 대해 추론 실행.

    Args:
        data: [T, B, 2, H, W]

    Returns:
        spk_rec:    [T, B, num_classes] — 타임스텝별 스파이크
        pred_class: [B] — 예측 클래스 인덱스
    """
    data = data.float().to(device)
    with torch.no_grad():
        spk_rec, _ = net(data)   # [T, B, 10]
    _, pred_class = spk_rec.sum(dim=0).max(1)
    return spk_rec.cpu(), pred_class.cpu()


def plot_inference_panel(frames, spk_rec, true_label, pred_label, ax_frames, ax_raster, ax_bar):
    """
    하나의 샘플에 대해 3개 subplot을 그립니다:
      - ax_frames : DVS 프레임 (ON채널 합산)
      - ax_raster : 출력 뉴런 스파이크 raster
      - ax_bar    : 누적 스파이크 카운트 막대그래프
    """
    T = frames.shape[0]  # [T, 2, H, W]

    # ① DVS 프레임 — ON polarity 채널을 시간 합산
    on_channel = frames[:, 0, :, :].sum(dim=0).numpy()   # [H, W]
    ax_frames.imshow(on_channel, cmap="hot", interpolation="nearest")
    is_correct = (true_label == pred_label)
    color = "lime" if is_correct else "red"
    label_str = f"True: {true_label}\nPred: {pred_label}"
    ax_frames.set_title(label_str, fontsize=8, color=color, fontweight="bold")
    ax_frames.axis("off")

    # ② 스파이크 raster — [T, num_classes]
    spk_np = spk_rec.numpy()   # [T, 10]
    for cls_idx in range(NUM_CLASSES):
        t_spikes = np.where(spk_np[:, cls_idx] > 0)[0]
        ax_raster.scatter(t_spikes, [cls_idx] * len(t_spikes),
                          s=8, color="#4C8BF5", zorder=2)
    ax_raster.set_yticks(range(NUM_CLASSES))
    ax_raster.set_yticklabels(CLASS_NAMES, fontsize=6)
    ax_raster.set_xlim(-0.5, T - 0.5)
    ax_raster.set_xlabel("Timestep", fontsize=7)
    ax_raster.set_title("Spike Raster", fontsize=8)
    ax_raster.grid(axis="x", alpha=0.3)

    # ③ 누적 스파이크 카운트 막대그래프
    spike_counts = spk_np.sum(axis=0)   # [10]
    bar_colors = ["#4C8BF5"] * NUM_CLASSES
    pred_idx = int(pred_label) if not isinstance(pred_label, int) else pred_label
    bar_colors[pred_idx] = "lime" if is_correct else "red"
    ax_bar.bar(range(NUM_CLASSES), spike_counts, color=bar_colors, edgecolor="none")
    ax_bar.set_xticks(range(NUM_CLASSES))
    ax_bar.set_xticklabels(CLASS_NAMES, fontsize=6)
    ax_bar.set_ylabel("Spike Count", fontsize=7)
    ax_bar.set_title("Total Spikes", fontsize=8)


def plot_inference_grid(samples, save_path):
    """
    N개의 샘플에 대해 그리드 형태의 추론 결과를 출력.

    samples: list of (frames [T,2,H,W], spk_rec [T,10], true_label_str, pred_label_str)
    """
    n = len(samples)
    # 각 샘플마다 세로로 3개의 subplot (DVS frame / raster / bar)
    fig = plt.figure(figsize=(n * 3.5, 9))
    fig.suptitle("N-MNIST SNN — Inference Results", fontsize=14, fontweight="bold", y=1.01)

    for col, (frames, spk_rec, true_str, pred_str) in enumerate(samples):
        gs = gridspec.GridSpec(3, n, figure=fig, hspace=0.45, wspace=0.35)

        ax_frames = fig.add_subplot(gs[0, col])
        ax_raster = fig.add_subplot(gs[1, col])
        ax_bar    = fig.add_subplot(gs[2, col])

        plot_inference_panel(frames, spk_rec, true_str, pred_str,
                             ax_frames, ax_raster, ax_bar)

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[저장] 추론 결과 → {save_path}")


def main():
    NMNIST_ANALYZE_DIR.mkdir(parents=True, exist_ok=True)

    device = (torch.device("mps")  if torch.backends.mps.is_available()  else
              torch.device("cuda") if torch.cuda.is_available()           else
              torch.device("cpu"))
    print(f"Device: {device}")

    net = load_model(device)

    _, test_loader = get_nmnist_dataloaders(batch_size=32, num_workers=0)

    # 각 클래스(0~9)별로 테스트 샘플을 하나씩 수집
    samples_dict = {}
    for data, targets in test_loader:
        for i in range(targets.size(0)):
            lbl = targets[i].item()
            if lbl not in samples_dict:
                samples_dict[lbl] = (data[:, i], lbl)
            if len(samples_dict) == NUM_CLASSES:
                break
        if len(samples_dict) == NUM_CLASSES:
            break

    # NUM_SAMPLES개의 서로 다른 클래스 선택 (다양성을 위해 무작위로 선택)
    all_available_classes = list(samples_dict.keys())
    selected_classes = sorted(np.random.choice(all_available_classes, size=NUM_SAMPLES, replace=False))

    # 선택된 클래스의 샘플들을 배치 형태로 결합
    data_batch = torch.stack([samples_dict[cls][0] for cls in selected_classes], dim=1)
    targets_batch = torch.tensor([samples_dict[cls][1] for cls in selected_classes])

    spk_rec_batch, preds_batch = run_inference(net, data_batch, device)
    # spk_rec_batch: [T, B, 10]

    print(f"\n[추론 결과] (첫 {NUM_SAMPLES}개 샘플)")
    print(f"{'#':<4} {'True':>6} {'Pred':>6} {'Correct':>8}")
    print("-" * 30)

    samples = []
    for i in range(min(NUM_SAMPLES, data_batch.shape[1])):
        true_idx = targets_batch[i].item()
        pred_idx = preds_batch[i].item()
        true_str = CLASS_NAMES[true_idx]
        pred_str = CLASS_NAMES[pred_idx]
        correct  = "✓" if true_idx == pred_idx else "✗"
        print(f"{i:<4} {true_str:>6} {pred_str:>6} {correct:>8}")

        frames  = data_batch[:, i, :, :, :]   # [T, 2, H, W]
        spk_rec = spk_rec_batch[:, i, :]       # [T, 10]
        samples.append((frames, spk_rec, true_str, pred_str))

    plot_inference_grid(samples, NMNIST_ANALYZE_DIR / "inference_results.png")
    print(f"\n분석 결과 저장 위치: {NMNIST_ANALYZE_DIR}")


if __name__ == "__main__":
    main()
