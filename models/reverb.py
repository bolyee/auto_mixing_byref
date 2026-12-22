import numpy as np
import torch
from torch import nn


def _manual_value(value, lower, upper):
    """기존 프리셋과 같은 float32 반올림과 양 끝의 여유 폭을 유지한다."""
    fraction = np.clip((value - lower) / (upper - lower), 1e-4, 1 - 1e-4)
    logit = torch.tensor([np.log(fraction / (1 - fraction))], dtype=torch.float32)
    return lower + (upper - lower) * torch.sigmoid(logit)


class ManualReverb(nn.Module):
    """고정 스테레오 임펄스 응답을 한 번 만든다. 입력 파형의 경사는 유지한다."""

    def __init__(self, sample_rate, rt60, wet):
        super().__init__()
        rt60 = float(np.clip(rt60, 0.1, 4.0))
        self.register_buffer("rt60", _manual_value(rt60, 0.1, 4.0))
        self.register_buffer("wet", _manual_value(wet, 0.0, 1.0))
        length = int(max(1.5, rt60) * sample_rate)
        alpha = 6.9078 / (self.rt60 * sample_rate)
        envelope = torch.exp(-alpha * torch.arange(length, dtype=torch.float32))
        for channel in ("left", "right"):
            noise = torch.randn(length)
            impulse = noise / (noise.abs().max() + 1e-8) * envelope
            impulse = impulse / (torch.sqrt(torch.sum(impulse ** 2)) + 1e-8)
            self.register_buffer(channel, impulse)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """모노 [T] → 스테레오 [2, T]. 원본 길이까지만 반환한다."""
        size = x.numel() + 2 * self.left.numel() - 1
        n_fft = 1 << (size - 1).bit_length()
        spectrum = torch.fft.rfft(x, n=n_fft)
        channels = []
        for impulse in (self.left, self.right):
            kernel = torch.fft.rfft(impulse, n=n_fft)
            tail = torch.fft.irfft(spectrum * kernel, n=n_fft)[:x.numel()]
            channels.append((1.0 - self.wet) * x + self.wet * tail)
        return torch.stack(channels)
