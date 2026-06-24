"""
DVS Gesture Spiking Neural Network Model.

이벤트 카메라 입력(DVS Gesture)에 특화된 Spiking Conv Net.

입력: [T, B, 2, H, W]
  - T: timestep (n_time_bins, 기본 16)
  - B: batch size
  - 2: ON/OFF polarity 채널
  - H, W: 공간 크기 (기본 32×32)

출력: [T, B, num_classes] (spike 레코드)

아키텍처:
  Conv(2→32, 3×3) → MaxPool(2) → LIF   → [B, 32, 16, 16]
  Conv(32→64, 3×3) → MaxPool(2) → LIF  → [B, 64, 8, 8]
  Conv(64→ 128, 3×3) → MaxPool(2) → LIF → [B, 128, 4, 4]
  Flatten → Linear(2048→512) → LIF
  Linear(512→num_classes) → LIF (output)
"""

import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class DVSGestureSpikingNet(nn.Module):
    """
    DVS Gesture 분류를 위한 Spiking Convolutional Neural Network.

    Args:
        num_classes: 출력 클래스 수 (DVS Gesture: 11)
        beta: LIF 뉴런 막 전압 감쇠 계수 (0~1)
        input_h: 입력 공간 높이 (다운샘플 후, 기본 32)
        input_w: 입력 공간 너비 (다운샘플 후, 기본 32)
    """

    def __init__(
        self,
        num_classes: int = 11,
        beta: float = 0.9,
        input_h: int = 32,
        input_w: int = 32,
    ):
        super().__init__()

        self.num_classes = num_classes

        # Surrogate gradient: BPTT를 위한 미분 가능한 스파이크 함수
        spike_grad = surrogate.fast_sigmoid(slope=25)

        # ── Block 1: Conv(2→32) + MaxPool(2) + LIF ──────────────────────────
        # 입력: [B, 2, 32, 32] → 출력: [B, 32, 16, 16]
        self.conv1 = nn.Conv2d(2, 32, kernel_size=3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(32)
        self.mp1   = nn.MaxPool2d(2)
        self.lif1  = snn.Leaky(beta=beta, spike_grad=spike_grad)

        # ── Block 2: Conv(32→64) + MaxPool(2) + LIF ─────────────────────────
        # 입력: [B, 32, 16, 16] → 출력: [B, 64, 8, 8]
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(64)
        self.mp2   = nn.MaxPool2d(2)
        self.lif2  = snn.Leaky(beta=beta, spike_grad=spike_grad)

        # ── Block 3: Conv(64→128) + MaxPool(2) + LIF ────────────────────────
        # 입력: [B, 64, 8, 8] → 출력: [B, 128, 4, 4]
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)
        self.bn3   = nn.BatchNorm2d(128)
        self.mp3   = nn.MaxPool2d(2)
        self.lif3  = snn.Leaky(beta=beta, spike_grad=spike_grad)

        # ── FC Block ─────────────────────────────────────────────────────────
        # MaxPool 3회 → H/8 × W/8
        fc_in_features = 128 * (input_h // 8) * (input_w // 8)  # 128 * 4 * 4 = 2048

        self.flatten = nn.Flatten()
        self.fc1  = nn.Linear(fc_in_features, 512, bias=False)
        self.lif4 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.fc2  = nn.Linear(512, num_classes, bias=False)
        self.lif5 = snn.Leaky(beta=beta, spike_grad=spike_grad, output=True)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [T, B, 2, H, W] — timestep-first 이벤트 프레임 텐서

        Returns:
            spk_rec: [T, B, num_classes] — 각 timestep의 출력 스파이크
            mem_rec: [T, B, num_classes] — 각 timestep의 출력 막 전압
        """
        # 뉴런 상태 초기화
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        mem4 = self.lif4.init_leaky()
        mem5 = self.lif5.init_leaky()

        spk_rec = []
        mem_rec = []

        num_steps = x.size(0)  # T

        for t in range(num_steps):
            x_t = x[t]  # [B, 2, H, W]

            # Block 1
            cur1 = self.mp1(self.bn1(self.conv1(x_t)))
            spk1, mem1 = self.lif1(cur1, mem1)

            # Block 2
            cur2 = self.mp2(self.bn2(self.conv2(spk1)))
            spk2, mem2 = self.lif2(cur2, mem2)

            # Block 3
            cur3 = self.mp3(self.bn3(self.conv3(spk2)))
            spk3, mem3 = self.lif3(cur3, mem3)

            # FC Block
            cur4 = self.fc1(self.flatten(spk3))
            spk4, mem4 = self.lif4(cur4, mem4)

            cur5 = self.fc2(spk4)
            spk5, mem5 = self.lif5(cur5, mem5)

            spk_rec.append(spk5)
            mem_rec.append(mem5)

        return torch.stack(spk_rec, dim=0), torch.stack(mem_rec, dim=0)


if __name__ == "__main__":
    # shape 확인 테스트
    T, B, C, H, W = 16, 4, 2, 32, 32
    model = DVSGestureSpikingNet(num_classes=11, input_h=H, input_w=W)
    x = torch.rand(T, B, C, H, W)
    spk, mem = model(x)
    print(f"입력 shape:  {x.shape}")
    print(f"출력 spk:    {spk.shape}")   # [16, 4, 11]
    print(f"출력 mem:    {mem.shape}")   # [16, 4, 11]

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"학습 가능 파라미터: {total_params:,}")
