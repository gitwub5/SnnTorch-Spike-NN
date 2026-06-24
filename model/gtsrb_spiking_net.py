import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

class GTSRBSpikingNet(nn.Module):
    """
    GTSRB 독일 교통 표지판 인식을 위한 Spiking Convolutional Neural Network (LeNet-5 기반 SNN).
    사용자 지정 사양을 충족하도록 계층 및 LIF 매개변수가 구성되어 있습니다.
    """
    def __init__(self, beta: float = 1.0, spike_grad=None):
        super().__init__()
        
        if spike_grad is None:
            spike_grad = surrogate.fast_sigmoid(slope=25)
            
        # ── Block 1: Conv(3→6) + MaxPool(2) + Leaky LIF ───────────────────
        # 입력: [B, 3, 32, 32] → 출력: [B, 6, 14, 14]
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5, stride=1, padding=0)
        self.mp1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.lif1 = snn.Leaky(
            beta=beta,
            spike_grad=spike_grad,
            reset_mechanism="subtract",
            learn_threshold=False
        )
        
        # ── Block 2: Conv(6→16) + MaxPool(2) + Leaky LIF ──────────────────
        # 입력: [B, 6, 14, 14] → 출력: [B, 16, 5, 5]
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0)
        self.mp2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.lif2 = snn.Leaky(
            beta=beta,
            spike_grad=spike_grad,
            reset_mechanism="subtract",
            learn_threshold=False
        )
        
        # ── Fully Connected Block 1: Linear(400→120) + Leaky LIF ─────────
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(16 * 5 * 5, 120)  # 400 -> 120
        self.lif3 = snn.Leaky(
            beta=beta,
            spike_grad=spike_grad,
            reset_mechanism="subtract",
            learn_threshold=False
        )
        
        # ── Fully Connected Block 2: Linear(120→84) + Leaky LIF ──────────
        self.fc2 = nn.Linear(120, 84)          # 120 -> 84
        self.lif4 = snn.Leaky(
            beta=beta,
            spike_grad=spike_grad,
            reset_mechanism="subtract",
            learn_threshold=False
        )
        
        # ── Fully Connected Block 3: Linear(84→43) + Leaky LIF (output) ──
        self.fc3 = nn.Linear(84, 43)           # 84 -> 43 (클래스 수)
        self.lif5 = snn.Leaky(
            beta=beta,
            spike_grad=spike_grad,
            reset_mechanism="subtract",
            learn_threshold=False,
            output=True
        )
        
    def forward(self, x, num_steps: int = 4):
        """
        Args:
            x: [Batch, 3, 32, 32] (정적 이미지 입력)
            num_steps: 시뮬레이션할 타임스텝 수 (기본값: 4)
            
        Returns:
            spk_rec: [T, B, 43] - 타임스텝별 출력 뉴런의 스파이크 레코드
            mem_rec: [T, B, 43] - 타임스텝별 출력 뉴런의 막 전압 레코드
        """
        # 초기화 (t=0에서의 숨겨진 상태)
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        mem4 = self.lif4.init_leaky()
        mem5 = self.lif5.init_leaky()
        
        spk5_rec = []
        mem5_rec = []
        
        for step in range(num_steps):
            # Block 1
            cur1 = self.mp1(self.conv1(x))
            spk1, mem1 = self.lif1(cur1, mem1)
            
            # Block 2
            cur2 = self.mp2(self.conv2(spk1))
            spk2, mem2 = self.lif2(cur2, mem2)
            
            # FC 1
            cur3 = self.fc1(self.flatten(spk2))
            spk3, mem3 = self.lif3(cur3, mem3)
            
            # FC 2
            cur4 = self.fc2(spk3)
            spk4, mem4 = self.lif4(cur4, mem4)
            
            # FC 3 (Output)
            cur5 = self.fc3(spk4)
            spk5, mem5 = self.lif5(cur5, mem5)
            
            spk5_rec.append(spk5)
            mem5_rec.append(mem5)
            
        return torch.stack(spk5_rec, dim=0), torch.stack(mem5_rec, dim=0)
