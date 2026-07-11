"""
DVS Gesture Dataset Module.

IBM DVS Gesture 데이터셋을 SNN 학습에 사용하기 위한 데이터 로더.
- tonic 라이브러리로 이벤트 스트림 → 프레임 변환
- 128×128 → 32×32 공간 다운샘플링
- n_time_bins=16 으로 시간 분할
- DiskCachedDataset으로 변환 결과 캐싱

클래스 (11개):
  0: Hand Clap        1: Right Hand Wave   2: Left Hand Wave
  3: Right Arm CW     4: Right Arm CCW     5: Left Arm CW
  6: Left Arm CCW     7: Arm Roll          8: Air Drums
  9: Air Guitar      10: Other gestures
"""

import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import tonic
# Figshare 다운로드 차단(AWS WAF) 우회를 위한 멍키패치.
# 이미 압축 해제된 데이터 폴더가 존재하므로, 다운로드 시도를 생략하도록 설정합니다.
tonic.datasets.DVSGesture.download = lambda self: None

import tonic.transforms

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import DVS_GESTURE_DATA_DIR

# DVSGesture 센서 원본 크기: 128×128
SENSOR_SIZE_ORIGINAL = tonic.datasets.DVSGesture.sensor_size  # (128, 128, 2)

# 다운샘플 후 크기: 64×64 (타임스텝은 npx와 동일하게 32)
SPATIAL_FACTOR = 0.5
SENSOR_SIZE_DOWNSAMPLED = (
    int(SENSOR_SIZE_ORIGINAL[0] * SPATIAL_FACTOR),  # 64
    int(SENSOR_SIZE_ORIGINAL[1] * SPATIAL_FACTOR),  # 64
    SENSOR_SIZE_ORIGINAL[2],                         # 2 (polarities)
)

# 시간 분할 bin 수 (timestep)
N_TIME_BINS = 32

# 제스처 클래스 이름
CLASS_NAMES = [
    "Hand Clap",
    "Right Hand Wave",
    "Left Hand Wave",
    "Right Arm CW",
    "Right Arm CCW",
    "Left Arm CW",
    "Left Arm CCW",
    "Arm Roll",
    "Air Drums",
    "Air Guitar",
    "Other",
]
NUM_CLASSES = len(CLASS_NAMES)


def get_dvs_gesture_dataloaders(
    batch_size: int = 16,
    n_time_bins: int = N_TIME_BINS,
    spatial_factor: float = SPATIAL_FACTOR,
    num_workers: int = 0,
):
    """
    DVS Gesture 데이터셋 로더 반환.

    Args:
        batch_size: 배치 크기 (DVS 데이터는 크기가 크므로 16 권장)
        n_time_bins: 이벤트 스트림을 나눌 시간 bin 수 (= SNN timestep)
        spatial_factor: 공간 다운샘플 비율 (0.25 → 128×128을 32×32로)
        num_workers: DataLoader 워커 수 (Mac MPS 환경에서는 0 권장)

    Returns:
        (train_loader, test_loader): DataLoader 튜플
        sensor_size_downsampled: 다운샘플된 센서 크기 (W, H, P)
    """
    save_to = DVS_GESTURE_DATA_DIR
    save_to.mkdir(parents=True, exist_ok=True)

    # 다운샘플된 센서 크기 계산
    sensor_size_ds = (
        int(SENSOR_SIZE_ORIGINAL[0] * spatial_factor),
        int(SENSOR_SIZE_ORIGINAL[1] * spatial_factor),
        SENSOR_SIZE_ORIGINAL[2],
    )

    # 이벤트 변환 파이프라인
    # spatial_factor가 1.0 미만인 경우에만 Downsample 적용 (npx와 정렬)
    transform_list = []
    if spatial_factor < 1.0:
        transform_list.append(
            tonic.transforms.Downsample(
                sensor_size=SENSOR_SIZE_ORIGINAL,
                spatial_factor=spatial_factor,
            )
        )
    transform_list.append(
        tonic.transforms.ToFrame(
            sensor_size=sensor_size_ds,
            n_time_bins=n_time_bins,
        )
    )
    transform = tonic.transforms.Compose(transform_list)

    # 원본 DVS Gesture 데이터셋 (tonic이 자동 다운로드)
    train_set_raw = tonic.datasets.DVSGesture(
        save_to=str(save_to),
        transform=transform,
        train=True,
    )
    test_set_raw = tonic.datasets.DVSGesture(
        save_to=str(save_to),
        transform=transform,
        train=False,
    )

    # DiskCachedDataset: 변환된 프레임을 디스크에 캐시 (재실행 시 고속 로딩)
    cache_dir = save_to / "cache"
    train_set = tonic.DiskCachedDataset(
        train_set_raw,
        cache_path=str(cache_dir / f"train_T{n_time_bins}_s{spatial_factor}"),
    )
    test_set = tonic.DiskCachedDataset(
        test_set_raw,
        cache_path=str(cache_dir / f"test_T{n_time_bins}_s{spatial_factor}"),
    )

    # PadTensors: 배치 내 가변 길이 시퀀스를 패딩으로 맞춤
    # batch_first=False → [T, B, C, H, W] 형태로 반환 (SNN 루프와 호환)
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

    print(f"[DVSGesture] Sensor size (downsampled): {sensor_size_ds}")
    print(f"[DVSGesture] n_time_bins: {n_time_bins}")
    print(f"[DVSGesture] Train samples: {len(train_set)}, Test samples: {len(test_set)}")
    print(f"[DVSGesture] Expected input shape: [{n_time_bins}, B, 2, {sensor_size_ds[1]}, {sensor_size_ds[0]}]")

    return train_loader, test_loader, sensor_size_ds


if __name__ == "__main__":
    # 간단한 동작 확인 테스트
    print("DVS Gesture 데이터셋 로딩 테스트...")
    train_loader, test_loader, sensor_size = get_dvs_gesture_dataloaders(batch_size=4)

    data, targets = next(iter(train_loader))
    print(f"  배치 데이터 shape: {data.shape}")   # [T, B, 2, H, W]
    print(f"  배치 타겟 shape:  {targets.shape}")  # [B]
    print(f"  데이터 타입: {data.dtype}")
    print(f"  타겟 클래스: {[CLASS_NAMES[t] for t in targets.tolist()]}")
