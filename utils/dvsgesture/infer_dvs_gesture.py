"""
DVS Gesture SNN 추론 시각화 스크립트.

저장된 모델 가중치로 테스트 샘플을 추론하고 시각화합니다:
  1. DVS 이벤트 프레임 (ON/OFF polarity 채널 누적 합산)
  2. 타임스텝별 출력 뉴런 스파이크 레코드 (raster plot)
  3. 최종 예측 결과 및 누적 스파이크 수 (True vs Predicted)

결과물은 analyze/dvsgesture/ 에 저장됩니다.

사용법:
  cd spike_nn
  python utils/dvsgesture/infer_dvs_gesture.py
"""

import sys
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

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
NUM_SAMPLES = 6   # 시각화할 테스트 샘플 수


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

    test_acc = checkpoint.get("test_acc", 0.0)
    print(f"[모델 로드 완료] best_test_acc={test_acc:.2f}%")
    return net


def run_inference(net, data, device):
    """
    배치 데이터에 대해 추론 실행.

    Args:
        data: [T, B, 2, H, W]

    Returns:
        spk_rec:    [T, B, num_classes] — 타임스텝별 출력 스파이크
        pred_class: [B] — 예측된 클래스 인덱스
    """
    data = data.float().to(device)
    with torch.no_grad():
        spk_rec, _ = net(data)   # [T, B, 11]
    _, pred_class = spk_rec.sum(dim=0).max(1)
    return spk_rec.cpu(), pred_class.cpu()


def plot_inference_panel(frames, spk_rec, true_label, pred_label, ax_frames, ax_raster, ax_bar):
    """
    단일 샘플에 대해 3개의 subplot 그리기:
      - ax_frames : DVS 프레임 (ON 채널 시간축 합산)
      - ax_raster : 출력 뉴런 스파이크 래스터 플롯
      - ax_bar    : 각 클래스별 총 스파이크 횟수 막대그래프
    """
    T = frames.shape[0]  # [T, 2, H, W]

    # ① DVS 프레임 — ON 극성(0번째 채널)을 시간 축을 따라 합산하여 투영
    on_channel = frames[:, 0, :, :].sum(dim=0).numpy()   # [H, W]
    ax_frames.imshow(on_channel, cmap="hot", interpolation="nearest")
    
    is_correct = (true_label == pred_label)
    color = "lime" if is_correct else "red"
    # 타이틀에 클래스 이름 및 채점 여부 표기
    label_str = f"True: {true_label}\nPred: {pred_label}"
    ax_frames.set_title(label_str, fontsize=8, color=color, fontweight="bold")
    ax_frames.axis("off")

    # ② 스파이크 래스터 플롯 — [T, num_classes]
    spk_np = spk_rec.numpy()   # [T, 11]
    for cls_idx in range(NUM_CLASSES):
        t_spikes = np.where(spk_np[:, cls_idx] > 0)[0]
        ax_raster.scatter(
            t_spikes, [cls_idx] * len(t_spikes),
            s=8, color="#4C8BF5", zorder=2
        )
    ax_raster.set_yticks(range(NUM_CLASSES))
    ax_raster.set_yticklabels(CLASS_NAMES, fontsize=6)
    ax_raster.set_xlim(-0.5, T - 0.5)
    ax_raster.set_xlabel("Timestep", fontsize=7)
    ax_raster.set_title("Spike Raster", fontsize=8)
    ax_raster.grid(axis="x", alpha=0.3)

    # ③ 누적 스파이크 카운트 막대그래프
    spike_counts = spk_np.sum(axis=0)   # [11]
    bar_colors = ["#4C8BF5"] * NUM_CLASSES
    
    # 예측된 클래스의 인덱스를 찾아 정답/오답 여부에 맞게 강조 색 지정
    try:
        pred_idx = CLASS_NAMES.index(pred_label)
        bar_colors[pred_idx] = "lime" if is_correct else "red"
    except ValueError:
        pass

    ax_bar.bar(range(NUM_CLASSES), spike_counts, color=bar_colors, edgecolor="none")
    ax_bar.set_xticks(range(NUM_CLASSES))
    ax_bar.set_xticklabels(CLASS_NAMES, fontsize=5, rotation=45, ha="right")
    ax_bar.set_ylabel("Spike Count", fontsize=7)
    ax_bar.set_title("Total Spikes", fontsize=8)


def plot_inference_grid(samples, save_path):
    """N개의 샘플을 수집하여 가로 그리드로 전체 플롯을 저장."""
    n = len(samples)
    fig = plt.figure(figsize=(n * 3.8, 9.5))
    fig.suptitle("DVS Gesture SNN — Inference Results (QAT Model)", fontsize=14, fontweight="bold", y=1.02)

    for col, (frames, spk_rec, true_str, pred_str) in enumerate(samples):
        gs = gridspec.GridSpec(3, n, figure=fig, hspace=0.55, wspace=0.4)

        ax_frames = fig.add_subplot(gs[0, col])
        ax_raster = fig.add_subplot(gs[1, col])
        ax_bar    = fig.add_subplot(gs[2, col])

        plot_inference_panel(frames, spk_rec, true_str, pred_str,
                             ax_frames, ax_raster, ax_bar)

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[저장 성공] 추론 시각화 결과 → {save_path}")


def main():
    DVS_GESTURE_ANALYZE_DIR.mkdir(parents=True, exist_ok=True)

    # MPS → CUDA → CPU 자동 탐색
    device = (torch.device("mps")  if torch.backends.mps.is_available()  else
              torch.device("cuda") if torch.cuda.is_available()           else
              torch.device("cpu"))
    print(f"Device: {device}")

    # 모델 가중치 로드
    net = load_model(device)

    # 데이터 로더 셋업 (테스트 데이터)
    _, test_loader, _ = get_dvs_gesture_dataloaders(
        batch_size=16,
        n_time_bins=N_TIME_BINS,
        spatial_factor=0.5, # 64x64 해상도
        num_workers=0,
    )

    # 서로 다른 6개의 무작위 클래스 샘플 확보
    samples_dict = {}
    for data, targets in test_loader:
        # data: [T, B, 2, 32, 32]
        # targets: [B]
        for i in range(targets.size(0)):
            lbl = targets[i].item()
            if lbl not in samples_dict:
                samples_dict[lbl] = (data[:, i], lbl)
            if len(samples_dict) == NUM_CLASSES:
                break
        if len(samples_dict) == NUM_CLASSES:
            break

    # NUM_SAMPLES개 클래스만 다양하게 추출
    all_available_classes = list(samples_dict.keys())
    selected_classes = sorted(np.random.choice(all_available_classes, size=min(NUM_SAMPLES, len(all_available_classes)), replace=False))

    # 선정된 데이터 패킹
    data_batch = torch.stack([samples_dict[cls][0] for cls in selected_classes], dim=1)
    targets_batch = torch.tensor([samples_dict[cls][1] for cls in selected_classes])

    # 모델 연산 수행
    spk_rec_batch, preds_batch = run_inference(net, data_batch, device)

    # 결과 테이블 콘솔 출력
    print(f"\n[추론 샘플 요약]")
    print(f"{'Index':<6} {'True Class':<20} {'Predicted Class':<20} {'Status':<10}")
    print("-" * 60)

    samples = []
    for i in range(data_batch.shape[1]):
        true_idx = targets_batch[i].item()
        pred_idx = preds_batch[i].item()
        true_str = CLASS_NAMES[true_idx]
        pred_str = CLASS_NAMES[pred_idx]
        status  = "Correct (✓)" if true_idx == pred_idx else "Wrong (✗)"
        print(f"{i:<6} {true_str:<20} {pred_str:<20} {status:<10}")

        frames  = data_batch[:, i, :, :, :]   # [T, 2, H, W]
        spk_rec = spk_rec_batch[:, i, :]       # [T, 11]
        samples.append((frames, spk_rec, true_str, pred_str))

    # 플로팅 실행
    plot_inference_grid(samples, DVS_GESTURE_ANALYZE_DIR / "inference_results.png")
    print(f"\n모든 결과는 {DVS_GESTURE_ANALYZE_DIR} 에 정상 기록되었습니다.")


if __name__ == "__main__":
    main()
