"""
GTSRB SNN 추론 시각화 스크립트.

저장된 모델 가중치(Fold 0 기준)로 테스트 샘플을 추론하고 시각화합니다:
  1. 원본 교통 표지판 이미지 (RGB)
  2. 타임스텝별 출력 뉴런 스파이크 레코드 (raster plot)
  3. 최종 예측 결과 (True vs Predicted, 43개 클래스 스파이크 카운트)

결과는 analyze/gtsrb/ 에 저장됩니다.

사용법:
  cd spike_nn
  python utils/gtsrb/infer_gtsrb.py
"""

import sys
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import GTSRB_MODEL_WEIGHTS_DIR, GTSRB_ANALYZE_DIR
from dataset.gtsrb_dataset import get_gtsrb_kfold_loaders
from model.gtsrb_spiking_net import GTSRBSpikingNet

MODEL_PATH = GTSRB_MODEL_WEIGHTS_DIR / "best_gtsrb_snn_fold0.pth"
NUM_SAMPLES = 6
NUM_CLASSES = 43
NUM_STEPS = 4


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


def run_inference(net, data, device):
    """
    배치 데이터에 대해 추론 실행.
    """
    data = data.to(device)
    with torch.no_grad():
        spk_rec, _ = net(data, num_steps=NUM_STEPS)   # [T, B, 43]
    _, pred_class = spk_rec.sum(dim=0).max(1)
    return spk_rec.cpu(), pred_class.cpu()


def plot_inference_panel(img, spk_rec, true_label, pred_label, ax_frames, ax_raster, ax_bar):
    """
    하나의 샘플에 대한 3개 서브플롯 시각화:
      - ax_frames : 원본 RGB 이미지
      - ax_raster : 출력 뉴런 스파이크 raster
      - ax_bar    : 누적 스파이크 카운트 막대그래프
    """
    # ① 원본 이미지 그리기
    # img: [3, 32, 32] -> [32, 32, 3]로 전환
    img_np = np.transpose(img.numpy(), (1, 2, 0))
    # Normalize((0,0,0), (1,1,1)) 전처리를 거쳤으므로 범위는 이미 [0, 1]
    ax_frames.imshow(np.clip(img_np, 0, 1))
    
    is_correct = (true_label == pred_label)
    color = "lime" if is_correct else "red"
    label_str = f"True: Class {true_label}\nPred: Class {pred_label}"
    ax_frames.set_title(label_str, fontsize=8, color=color, fontweight="bold")
    ax_frames.axis("off")

    # ② 스파이크 raster - [T, 43]
    spk_np = spk_rec.numpy()
    for cls_idx in range(NUM_CLASSES):
        t_spikes = np.where(spk_np[:, cls_idx] > 0)[0]
        ax_raster.scatter(t_spikes, [cls_idx] * len(t_spikes),
                          s=12, color="#4C8BF5", zorder=2)
    ax_raster.set_yticks(np.arange(0, NUM_CLASSES, 5))
    ax_raster.set_xlim(-0.5, NUM_STEPS - 0.5)
    ax_raster.set_xticks(range(NUM_STEPS))
    ax_raster.set_xlabel("Timestep", fontsize=7)
    ax_raster.set_ylabel("Class Index", fontsize=7)
    ax_raster.set_title("Spike Raster", fontsize=8)
    ax_raster.grid(axis="both", alpha=0.3)

    # ③ 누적 스파이크 카운트 막대그래프
    spike_counts = spk_np.sum(axis=0)
    bar_colors = ["#4C8BF5"] * NUM_CLASSES
    
    # 예측된 클래스 바에 색상 강조
    pred_idx = int(pred_label)
    bar_colors[pred_idx] = "lime" if is_correct else "red"
    
    ax_bar.bar(range(NUM_CLASSES), spike_counts, color=bar_colors, edgecolor="none")
    ax_bar.set_xticks(np.arange(0, NUM_CLASSES, 5))
    ax_bar.set_xlabel("Class Index", fontsize=7)
    ax_bar.set_ylabel("Spikes", fontsize=7)
    ax_bar.set_title("Total Spikes", fontsize=8)


def plot_inference_grid(samples, save_path):
    """
    N개의 샘플에 대해 그리드 형태의 추론 결과를 출력.
    """
    n = len(samples)
    fig = plt.figure(figsize=(n * 3.5, 9))
    fig.suptitle("GTSRB SNN — Inference Results", fontsize=14, fontweight="bold", y=1.01)

    for col, (img, spk_rec, true_lbl, pred_lbl) in enumerate(samples):
        gs = gridspec.GridSpec(3, n, figure=fig, hspace=0.45, wspace=0.35)

        ax_frames = fig.add_subplot(gs[0, col])
        ax_raster = fig.add_subplot(gs[1, col])
        ax_bar    = fig.add_subplot(gs[2, col])

        plot_inference_panel(img, spk_rec, true_lbl, pred_lbl,
                             ax_frames, ax_raster, ax_bar)

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[저장] 추론 결과 → {save_path}")


def main():
    GTSRB_ANALYZE_DIR.mkdir(parents=True, exist_ok=True)

    device = (torch.device("mps")  if torch.backends.mps.is_available()  else
              torch.device("cuda") if torch.cuda.is_available()           else
              torch.device("cpu"))
    print(f"Device: {device}")

    net = load_model(device)

    # 테스트셋 가져오기
    _, _, test_loader = get_gtsrb_kfold_loaders(kfold_index=0, batch_size=64)

    # 1. 서로 다른 클래스의 샘플을 다양하게 NUM_SAMPLES개 수집
    samples_dict = {}
    for data, targets in test_loader:
        for i in range(targets.size(0)):
            lbl = targets[i].item()
            if lbl not in samples_dict:
                samples_dict[lbl] = (data[i], lbl)
            if len(samples_dict) == NUM_CLASSES:
                break
        if len(samples_dict) == NUM_CLASSES:
            break

    # 무작위로 서로 다른 NUM_SAMPLES개 클래스 선택
    all_available_classes = list(samples_dict.keys())
    selected_classes = sorted(np.random.choice(all_available_classes, size=NUM_SAMPLES, replace=False))

    # 선택된 클래스의 샘플들 결합
    data_batch = torch.stack([samples_dict[cls][0] for cls in selected_classes], dim=0)
    targets_batch = torch.tensor([samples_dict[cls][1] for cls in selected_classes])

    # 추론 실행
    spk_rec_batch, preds_batch = run_inference(net, data_batch, device)

    print(f"\n[추론 결과] (무작위로 선정된 {NUM_SAMPLES}개 다양한 표지판)")
    print(f"{'#':<4} {'True':>8} {'Pred':>8} {'Correct':>8}")
    print("-" * 35)

    samples = []
    for i in range(NUM_SAMPLES):
        true_idx = targets_batch[i].item()
        pred_idx = preds_batch[i].item()
        correct  = "✓" if true_idx == pred_idx else "✗"
        print(f"{i:<4} Class {true_idx:<2} Class {pred_idx:<2} {correct:>8}")

        img     = data_batch[i]             # [3, 32, 32]
        spk_rec = spk_rec_batch[:, i, :]    # [T, 43]
        samples.append((img, spk_rec, true_idx, pred_idx))

    plot_inference_grid(samples, GTSRB_ANALYZE_DIR / "inference_results.png")
    print(f"\n분석 결과 저장 위치: {GTSRB_ANALYZE_DIR}")


if __name__ == "__main__":
    main()
