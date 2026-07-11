import sys
from pathlib import Path
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

# 프로젝트 루트를 sys.path에 추가
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from utils.quantize_utils import STEQuantize

class GTSRBSpikingNet(nn.Module):
    """
    GTSRB 독일 교통 표지판 인식을 위한 Spiking Convolutional Neural Network (LeNet-5 기반 SNN).
    npx-xarvis의 q8ssi 뉴런 타입 사양에 맞춘 양자화(QAT) 및 bias=False 구조입니다.
    """
    def __init__(self, beta: float = 1.0, spike_grad=None):
        super().__init__()
        
        # ── Block 1: Conv(3→6) + MaxPool(2) + Leaky LIF ───────────────────
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5, stride=1, padding=0, bias=False)
        self.mp1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.lif1 = snn.Leaky(
            beta=beta,
            spike_grad=spike_grad,
            reset_mechanism="subtract",
            learn_threshold=False
        )
        
        # ── Block 2: Conv(6→16) + MaxPool(2) + Leaky LIF ──────────────────
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0, bias=False)
        self.mp2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.lif2 = snn.Leaky(
            beta=beta,
            spike_grad=spike_grad,
            reset_mechanism="subtract",
            learn_threshold=False
        )
        
        # ── Fully Connected Block 1: Linear(400→120) + Leaky LIF ─────────
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(16 * 5 * 5, 120, bias=False)
        self.lif3 = snn.Leaky(
            beta=beta,
            spike_grad=spike_grad,
            reset_mechanism="subtract",
            learn_threshold=False
        )
        
        # ── Fully Connected Block 2: Linear(120→84) + Leaky LIF ──────────
        self.fc2 = nn.Linear(120, 84, bias=False)
        self.lif4 = snn.Leaky(
            beta=beta,
            spike_grad=spike_grad,
            reset_mechanism="subtract",
            learn_threshold=False
        )
        
        # ── Fully Connected Block 3: Linear(84→43) + Leaky LIF (output) ──
        self.fc3 = nn.Linear(84, 43, bias=False)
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
        """
        # 초기화 (t=0에서의 숨겨진 상태)
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        mem4 = self.lif4.init_leaky()
        mem5 = self.lif5.init_leaky()
        
        # 순방향 전파 시 가중치 양자화 모사 적용 (STE 방식)
        w1 = STEQuantize.apply(self.conv1.weight)
        w2 = STEQuantize.apply(self.conv2.weight)
        w3 = STEQuantize.apply(self.fc1.weight)
        w4 = STEQuantize.apply(self.fc2.weight)
        w5 = STEQuantize.apply(self.fc3.weight)
        
        spk5_rec = []
        mem5_rec = []
        
        for step in range(num_steps):
            # Block 1
            cur1 = self.mp1(nn.functional.conv2d(x, w1, stride=1, padding=0))
            spk1, mem1 = self.lif1(cur1, mem1)
            
            # Block 2
            cur2 = self.mp2(nn.functional.conv2d(spk1, w2, stride=1, padding=0))
            spk2, mem2 = self.lif2(cur2, mem2)
            
            # FC 1
            cur3 = nn.functional.linear(self.flatten(spk2), w3)
            spk3, mem3 = self.lif3(cur3, mem3)
            
            # FC 2
            cur4 = nn.functional.linear(spk3, w4)
            spk4, mem4 = self.lif4(cur4, mem4)
            
            # FC 3 (Output)
            cur5 = nn.functional.linear(spk4, w5)
            spk5, mem5 = self.lif5(cur5, mem5)
            
            spk5_rec.append(spk5)
            mem5_rec.append(mem5)
            
        return torch.stack(spk5_rec, dim=0), torch.stack(mem5_rec, dim=0)
