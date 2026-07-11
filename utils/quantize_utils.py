"""
SNN 양자화 유틸리티 (q8ssi 뉴런 타입 호환).

npx-trainer의 NpxNeuronType(q8ssi) 양자화 로직을 재현한 유틸리티.

q8ssi 스펙:
  - 8-bit quantization
  - Signed weight (s): weight 범위 [-127, 127]
  - Signed potential (s): membrane potential 범위 제한 없음
  - Infinite potential (i): mapped_fvalue = 0.5 (고정)

양자화 수식:
  qfactor = qscale / mapped_fvalue = 127 / 0.5 = 254.0
  quantize:   q = clamp(round(weight * qfactor), -127, 127)
  dequantize: w = q * dqfactor = q * (mapped_fvalue / qscale)
"""

import torch
from torch import Tensor


# ── q8ssi 양자화 상수 ─────────────────────────────────────────────────────────
NUM_BITS = 8
QSCALE = 2 ** (NUM_BITS - 1) - 1        # 127
MAPPED_FVALUE = 0.5                       # q8ssi 기본값
QFACTOR = float(QSCALE) / MAPPED_FVALUE  # 254.0
DQFACTOR = MAPPED_FVALUE / QSCALE        # ≈ 0.003937


class STEQuantize(torch.autograd.Function):
    """
    Straight-Through Estimator 기반 8-bit 양자화.

    Forward: weight → 양자화 → 역양자화 (양자화 오차 포함된 float 값 반환)
    Backward: gradient를 그대로 통과 (STE)

    npx-trainer의 forward_layer()에서 수행하는
    quantize_tensor → dequantize_tensor 과정과 동일.
    """

    @staticmethod
    def forward(ctx, weight: Tensor) -> Tensor:
        q = torch.clamp(torch.round(weight * QFACTOR), -QSCALE, QSCALE)
        return q * DQFACTOR

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tensor:
        return grad_output


def quantize_beta(beta: float) -> float:
    """
    Beta(막 전압 감쇠 계수)를 256분의 1 단위로 양자화.

    npx-trainer의 NpxNeuronType.quantize_beta()와 동일.

    예: quantize_beta(0.9) → int(0.9 * 256) / 256 = 230/256 ≈ 0.8984375
    """
    denominator = 256
    beta_numerator = int(beta * denominator)
    return float(beta_numerator) / denominator
