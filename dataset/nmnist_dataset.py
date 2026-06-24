"""
N-MNIST (Neuromorphic MNIST) Dataset Module.

DVS 이벤트 카메라로 촬영한 MNIST 숫자 데이터셋.
DVS Gesture보다 훨씬 작고 샘플이 많아 파이프라인 검증 및 사전 실험에 적합.

스펙:
  - 센서 크기: 34×34 (2 polarities)
  - 클래스: 10 (숫자 0~9)
  - 학습: 60,000개 / 테스트: 10,000개
  - tonic.datasets.NMNIST 으로 자동 다운로드

DVS Gesture와의 차이:
  - 공간 다운샘플 불필요 (이미 34×34)
  - 샘플 수가 훨씬 많아 학습이 안정적
  - 모델 채널 수를 줄여도 충분히 학습 가능
"""

import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import tonic
import tonic.transforms

# 프로젝트 루트 경로 추가
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import NMNIST_DATA_DIR

# N-MNIST 고정 스펙
SENSOR_SIZE = tonic.datasets.NMNIST.sensor_size   # (34, 34, 2)
NUM_CLASSES = 10
N_TIME_BINS = 16  # 이벤트 스트림 시간 분할 수 (= SNN timestep)

CLASS_NAMES = [str(i) for i in range(10)]


def get_nmnist_dataloaders(
    batch_size: int = 64,
    n_time_bins: int = N_TIME_BINS,
    num_workers: int = 0,
):
    """
    N-MNIST 데이터셋 로더 반환.

    이벤트 스트림 → ToFrame → DiskCachedDataset → DataLoader

    Args:
        batch_size: 배치 크기 (N-MNIST는 작아서 64~128 권장)
        n_time_bins: 이벤트 스트림을 나눌 시간 bin 수 (= SNN timestep)
        num_workers: DataLoader 워커 수 (Mac MPS에서는 0 권장)

    Returns:
        (train_loader, test_loader)
    """
    save_to = NMNIST_DATA_DIR
    save_to.mkdir(parents=True, exist_ok=True)

    # 이벤트 → 프레임 변환
    # ToFrame: 이벤트 스트림을 n_time_bins개의 프레임으로 균일 분할
    # 결과 shape: [n_time_bins, 2, 34, 34]
    # (다운샘플 불필요 — 이미 34×34)
    transform = tonic.transforms.ToFrame(
        sensor_size=SENSOR_SIZE,
        n_time_bins=n_time_bins,
    )

    # N-MNIST 원본 데이터셋 (tonic이 자동 다운로드)
    train_set_raw = tonic.datasets.NMNIST(
        save_to=str(save_to),
        transform=transform,
        train=True,
    )
    test_set_raw = tonic.datasets.NMNIST(
        save_to=str(save_to),
        transform=transform,
        train=False,
    )

    # DiskCachedDataset: 변환 결과를 디스크에 캐시
    cache_dir = save_to / "cache"
    train_set = tonic.DiskCachedDataset(
        train_set_raw,
        cache_path=str(cache_dir / f"train_T{n_time_bins}"),
    )
    test_set = tonic.DiskCachedDataset(
        test_set_raw,
        cache_path=str(cache_dir / f"test_T{n_time_bins}"),
    )

    # PadTensors: batch_first=False → [T, B, 2, 34, 34]
    collate_fn = tonic.collation.PadTensors(batch_first=False)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    print(f"[N-MNIST] Sensor size: {SENSOR_SIZE}")
    print(f"[N-MNIST] n_time_bins: {n_time_bins}")
    print(f"[N-MNIST] Train: {len(train_set):,}개 / Test: {len(test_set):,}개")
    print(f"[N-MNIST] Expected input shape: [{n_time_bins}, B, 2, {SENSOR_SIZE[1]}, {SENSOR_SIZE[0]}]")

    return train_loader, test_loader


if __name__ == "__main__":
    print("N-MNIST 데이터셋 로딩 테스트...")
    train_loader, test_loader = get_nmnist_dataloaders(batch_size=4)
    data, targets = next(iter(train_loader))
    print(f"  배치 shape: {data.shape}")    # [T, B, 2, 34, 34]
    print(f"  타겟 shape: {targets.shape}") # [B]
    print(f"  데이터 타입: {data.dtype}")
    print(f"  타겟 클래스: {targets.tolist()}")
