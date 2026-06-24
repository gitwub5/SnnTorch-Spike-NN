"""
N-MNIST (Neuromorphic MNIST) Spiking Neural Network Model.

DVSGestureSpikingNet와 동일한 Conv 구조이지만
N-MNIST 스펙(34×34 입력, 10 클래스)에 맞게 조정.

입력: [T, B, 2, 34, 34]
출력: [T, B, num_classes=10]

아키텍처:
  Conv(2→16, 3×3) → MaxPool(2) → LIF   → [B, 16, 17, 17]
  Conv(16→32, 3×3) → MaxPool(2) → LIF  → [B, 32, 8, 8]   (floor(17/2)=8)
  Flatten → Linear(32*8*8=2048 → 256) → LIF
  Linear(256 → 10) → LIF (output)

N-MNIST는 DVS Gesture보다 단순해 채널 수를 줄여도 충분히 학습됨.
"""

import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class NMNISTSpikingNet(nn.Module):
    """
    N-MNIST 분류를 위한 Spiking Convolutional Neural Network.

    Args:
        num_classes: 출력 클래스 수 (N-MNIST: 10)
        beta: LIF 뉴런 막 전압 감쇠 계수 (0~1)
        input_h: 입력 높이 (N-MNIST: 34)
        input_w: 입력 너비 (N-MNIST: 34)
    """

    def __init__(
        self,
        num_classes: int = 10,
        beta: float = 0.9,
        input_h: int = 34,
        input_w: int = 34,
    ):
        super().__init__()

        self.num_classes = num_classes

        spike_grad = surrogate.fast_sigmoid(slope=25)

        # ── Block 1: Conv(2→16) + MaxPool(2) + LIF ──────────────────────────
        # 입력: [B, 2, 34, 34] → 출력: [B, 16, 17, 17]
        self.conv1 = nn.Conv2d(2, 16, kernel_size=3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(16)
        self.mp1   = nn.MaxPool2d(2)
        self.lif1  = snn.Leaky(beta=beta, spike_grad=spike_grad)

        # ── Block 2: Conv(16→32) + MaxPool(2) + LIF ─────────────────────────
        # 입력: [B, 16, 17, 17] → 출력: [B, 32, 8, 8]
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(32)
        self.mp2   = nn.MaxPool2d(2)
        self.lif2  = snn.Leaky(beta=beta, spike_grad=spike_grad)

        # ── FC Block ─────────────────────────────────────────────────────────
        # 34 → 17 → 8 (MaxPool 2회)
        h_after = input_h // 2 // 2   # 34 → 17 → 8
        w_after = input_w // 2 // 2
        fc_in   = 32 * h_after * w_after  # 32 * 8 * 8 = 2048

        self.flatten = nn.Flatten()
        self.fc1  = nn.Linear(fc_in, 256, bias=False)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.fc2  = nn.Linear(256, num_classes, bias=False)
        self.lif4 = snn.Leaky(beta=beta, spike_grad=spike_grad, output=True)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [T, B, 2, H, W] — timestep-first 이벤트 프레임 텐서

        Returns:
            spk_rec: [T, B, num_classes]
            mem_rec: [T, B, num_classes]
        """
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        mem4 = self.lif4.init_leaky()

        spk_rec = []
        mem_rec = []

        for t in range(x.size(0)):
            x_t = x[t]  # [B, 2, 34, 34]

            cur1 = self.mp1(self.bn1(self.conv1(x_t)))
            spk1, mem1 = self.lif1(cur1, mem1)

            cur2 = self.mp2(self.bn2(self.conv2(spk1)))
            spk2, mem2 = self.lif2(cur2, mem2)

            cur3 = self.fc1(self.flatten(spk2))
            spk3, mem3 = self.lif3(cur3, mem3)

            cur4 = self.fc2(spk3)
            spk4, mem4 = self.lif4(cur4, mem4)

            spk_rec.append(spk4)
            mem_rec.append(mem4)

        return torch.stack(spk_rec, dim=0), torch.stack(mem_rec, dim=0)


if __name__ == "__main__":
    T, B, C, H, W = 16, 8, 2, 34, 34
    model = NMNISTSpikingNet(num_classes=10, input_h=H, input_w=W)
    x = torch.rand(T, B, C, H, W)
    spk, mem = model(x)
    print(f"입력 shape: {x.shape}")
    print(f"출력 spk:   {spk.shape}")  # [16, 8, 10]
    print(f"출력 mem:   {mem.shape}")  # [16, 8, 10]
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"학습 파라미터: {params:,}")
