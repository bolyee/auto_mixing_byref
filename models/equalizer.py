import numpy as np
import torch
from torch import nn


class DifferentiableEQ(nn.Module):
    """로그 간격의 제어점으로 가우시안 EQ 곡선을 만든다."""

    def __init__(self, sample_rate, n_fft, num_bands=31, min_freq=20.0, max_freq=20000.0,
                 gain_scale_db=15.0, hard_clamp=True):
        super().__init__()
        self.gain_scale_db = float(gain_scale_db)
        self.hard_clamp = hard_clamp
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.num_bands = num_bands

        # 1. Compute frequency bins for STFT
        self.n_freqs = n_fft // 2 + 1
        freq_bins = np.fft.rfftfreq(n_fft, d=1.0/sample_rate)
        freq_bins_clean = np.copy(freq_bins)
        if freq_bins_clean[0] == 0:
            freq_bins_clean[0] = freq_bins_clean[1] * 0.25

        # 중심 주파수 간격에 비례해 폭을 정한다. Phi의 형태는 [주파수, 밴드].
        if num_bands < 2:
            raise ValueError("EQ 밴드는 최소 2개가 필요합니다.")
        self.bands = np.logspace(np.log10(min_freq), np.log10(max_freq), num_bands)
        centers = np.log2(self.bands).astype(np.float32)
        sigma = np.mean(np.diff(np.log2(self.bands))) * 0.6
        distance = np.log2(freq_bins_clean)[:, None] - centers
        Phi = np.exp(-(distance ** 2) / (2 * sigma ** 2))

        self.register_buffer('Phi', torch.tensor(Phi, dtype=torch.float32))
        self.theta = nn.Parameter(torch.zeros(num_bands, dtype=torch.float32))

    def get_eq_curve_db(self):
        # 보컬과 마스터링은 선형 배율을 사용하고 학습 손실에서 게인을 제한한다.
        if self.hard_clamp:
            band_gains_db = self.gain_scale_db * torch.tanh(self.theta)
        else:
            band_gains_db = self.gain_scale_db * self.theta
        eq_curve_db = torch.matmul(self.Phi, band_gains_db)
        return eq_curve_db, band_gains_db

    def forward(self, magnitude_spectrum):
        eq_curve_db, _ = self.get_eq_curve_db()
        gains = torch.pow(10.0, eq_curve_db / 20.0)
        if magnitude_spectrum.dim() == 2:
            gains = gains.unsqueeze(1)
        return magnitude_spectrum * gains
