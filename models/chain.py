import numpy as np
import torch
from torch import nn

from config import (COMP_RATIO, HOP_LENGTH, N_FFT, TARGET_SR, VOCAL_EQ_BANDS,
                    VOCAL_EQ_MIN_FREQ, VOCAL_EQ_MAX_FREQ)
from .compressor import DifferentiableCompressor
from .equalizer import DifferentiableEQ
from .reverb import ManualReverb


class E2EChain(nn.Module):
    """STFT → EQ → iSTFT → 컴프레서 → 선택한 수동 리버브."""

    def __init__(self, *, active_modes=("eq", "comp", "reverb"),
                 sample_rate=TARGET_SR, n_fft=N_FFT, hop_length=HOP_LENGTH,
                 num_bands=VOCAL_EQ_BANDS, gain_scale_db=15.0,
                 attack_ms=0.5, release_ms=120.0, comp_ratio=COMP_RATIO,
                 manual_rt60=1.0, manual_wet=0.3):
        super().__init__()
        self.active = frozenset(active_modes)
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.eq = DifferentiableEQ(
            sample_rate=sample_rate, n_fft=n_fft, num_bands=num_bands,
            min_freq=VOCAL_EQ_MIN_FREQ, max_freq=VOCAL_EQ_MAX_FREQ,
            gain_scale_db=gain_scale_db, hard_clamp=False,
        )
        self.comp = DifferentiableCompressor(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            attack_ms=attack_ms,
            release_ms=release_ms,
            ratio=comp_ratio,
        )
        self.reverb = None
        if "reverb" in self.active:
            self.reverb = ManualReverb(sample_rate, manual_rt60, manual_wet)

        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

        freq_bins = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
        # 대역 밖은 EQ 게인 0 dB 바이패스. 범위는 손실의 평가 대역 Ω 와 같다.
        self.register_buffer(
            "eq_mask",
            torch.tensor(
                (freq_bins >= VOCAL_EQ_MIN_FREQ) & (freq_bins < VOCAL_EQ_MAX_FREQ),
                dtype=torch.float32,
            ),
            persistent=False,
        )

    def eq_curve_db(self, amount: float = 1.0) -> torch.Tensor:
        """적용될 최종 EQ 곡선(dB). amount 로 사용자 슬라이더 반영."""
        if "eq" not in self.active:
            return torch.zeros_like(self.eq_mask)
        curve, _ = self.eq.get_eq_curve_db()
        return curve * self.eq_mask * amount

    def _analyze(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )

    def _synthesize(self, S: torch.Tensor, length: int) -> torch.Tensor:
        return torch.istft(
            S,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            center=True,
            length=length,
        )

    def eq_output(self, x: torch.Tensor, eq_amount: float = 1.0) -> torch.Tensor:
        """STFT → EQ → iSTFT. 컴프 이전 신호 [T].

        EQ 게인을 복소 STFT 에 직접 곱한다 — magnitude 만 건드리고 위상을 따로 붙이는
        방식보다 수치적으로 안전하고, 게인이 실수라 위상이 보존된다.
        """
        length = x.shape[-1]
        S = self._analyze(x)  # [F, N] complex
        gain = torch.pow(10.0, self.eq_curve_db(eq_amount) / 20.0)
        return self._synthesize(S * gain.unsqueeze(-1), length)

    def apply_reverb(self, dry: torch.Tensor) -> torch.Tensor:
        """학습과 렌더링에서 같은 리버브를 사용한다."""
        if self.reverb is None:
            return torch.stack([dry, dry])
        return self.reverb(dry)

    def forward(self, x: torch.Tensor, eq_amount=1.0, comp_amount=1.0) -> torch.Tensor:
        """최종 렌더링. [T] → [2, T]"""
        dry = self.eq_output(x, eq_amount)
        if "comp" in self.active:
            compressed = self.comp(dry)
            dry = compressed if comp_amount == 1 else dry + comp_amount * (compressed - dry)
        return self.apply_reverb(dry)
