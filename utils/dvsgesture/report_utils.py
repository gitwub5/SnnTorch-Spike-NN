"""
DVS Gesture SNN 학습 결과 리포트 및 히스토리 로그 저장 유틸리티.
"""

import datetime
from pathlib import Path


def write_dvs_gesture_report(
    results_dir: Path,
    history: list,
    best_acc: float,
    num_epochs: int,
    total_params: int,
    fc_in_features: int,
    beta: float,
    batch_size: int,
    num_steps: int,
    learning_rate: float,
    spatial_factor: float,
    input_h: int,
    input_w: int,
):
    """
    학습 완료 후 요약 리포트(TXT)와 에포크별 히스토리 로그(CSV)를 생성 및 저장합니다.

    Args:
        results_dir: 리포트를 저장할 디렉토리 경로 (Path)
        history: 에포크별 학습 기록 리스트
        best_acc: 최고 테스트 정확도
        num_epochs: 총 학습 에포크 수
        total_params: 모델의 총 학습 파라미터 수
        fc_in_features: Fully Connected 레이어의 입력 피처 수
        beta: LIF 뉴런 감쇠 계수
        batch_size: 배치 크기
        num_steps: 시간적 timestep 수
        learning_rate: 학습률
        spatial_factor: 공간 해상도 다운샘플링 비율
        input_h: 리사이즈된 높이
        input_w: 리사이즈된 너비

    Returns:
        report_path: 생성된 리포트 파일 경로
        csv_path_ts: 생성된 타임스탬프 히스토리 CSV 파일 경로
    """
    now_str = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')

    # ── 1. train_history.csv 및 train_history_YYYYMMDD_HHMMSS.csv 저장 ──────────────────
    csv_path = results_dir / "train_history.csv"
    csv_path_ts = results_dir / f"train_history_{now_str}.csv"
    
    for p in [csv_path, csv_path_ts]:
        with open(p, mode="w", encoding="utf-8") as f:
            f.write("epoch,train_loss,train_acc,test_loss,test_acc\n")
            for h in history:
                f.write(f"{h['epoch']},{h['train_loss']:.6f},{h['train_acc']:.2f},{h['test_loss']:.6f},{h['test_acc']:.2f}\n")

    # ── 2. report_YYYYMMDD_HHMMSS.txt 저장 ──────────────────────────────────────────
    report_path = results_dir / f"report_{now_str}.txt"

    with open(report_path, mode="w", encoding="utf-8") as f:
        f.write("============================================================\n")
        f.write(" DVS Gesture SNN 학습 요약 리포트 (원래 단일 분할 파이프라인)\n")
        f.write("============================================================\n")
        f.write(f"학습 일시: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"최고 Test 정확도 (Best Acc): {best_acc:.2f}%\n")
        f.write(f"최종 에포크: {num_epochs}\n")

        f.write("\n[모델 구조 및 양자화(QAT) 정보]\n")
        f.write(f"- 모델 클래스 (Model Class): DVSGestureSpikingNet\n")
        f.write(f"- 총 파라미터 수 (Total Parameters): {total_params:,}\n")
        f.write(f"- 아키텍처:\n")
        f.write(f"  * Block 1: Conv2d(2->32, 3x3) -> BN -> MaxPool2d(2) -> Leaky LIF\n")
        f.write(f"  * Block 2: Conv2d(32->64, 3x3) -> BN -> MaxPool2d(2) -> Leaky LIF\n")
        f.write(f"  * Block 3: Conv2d(64->128, 3x3) -> BN -> MaxPool2d(2) -> Leaky LIF\n")
        f.write(f"  * FC Block 1: Linear({fc_in_features}->512) -> Leaky LIF\n")
        f.write(f"  * FC Block 2: Linear(512->11) -> Leaky LIF (output)\n")
        f.write("- 양자화 모드 (Quantization Type): QAT (Quantization-Aware Training) - q8ssi 뉴런 타입 호환\n")
        f.write("  * 가중치 양자화 (Weight Quant): 8-bit signed STE Quantization (Scale: 127, Range: [-127, 127])\n")
        f.write(f"  * Beta 양자화 (Beta Quant): 8-bit (1/256 precision) -> {beta}\n")
        f.write("  * 뉴런 Reset 방식 (Reset Mechanism): subtract (막전압 감산 리셋)\n")

        f.write("\n[DVS 전처리 설정]\n")
        f.write("- 원본 해상도 (Original Size): 128x128\n")
        f.write(f"- 공간 다운샘플 비율 (Spatial Factor): {spatial_factor}\n")
        f.write(f"- 리사이즈 해상도 (Resized Size): {input_h}x{input_w}\n")
        f.write(f"- 시간 해상도 (Time Bins / Steps): {num_steps}\n")
        f.write(f"- 전처리 파이프라인: Downsample(spatial_factor={spatial_factor}) -> ToFrame(n_time_bins={num_steps})\n")
        f.write(f"- 캐시 경로 (Cache Path): data/dvsgesture/cache/train_T{num_steps}_s{spatial_factor}\n")

        f.write("\n[하이퍼파라미터]\n")
        f.write(f"- Batch Size: {batch_size}\n")
        f.write(f"- Epochs: {num_epochs}\n")
        f.write(f"- Timesteps (Steps): {num_steps}\n")
        f.write(f"- Learning Rate: {learning_rate} (Fixed)\n")
        f.write(f"- Beta (Decay rate): {beta}\n")
        f.write("============================================================\n")

    return report_path, csv_path_ts
