"""EQ 톤, 컴프레서 다이내믹, 수동 리버브 출력 지표를 계산하는 DSP 손실 모듈.

각 손실은 별도로 계산되며, EQ와 컴프레서 사이의 그래디언트는 호출부에서 분리한다.
"""

import weakref
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torchaudio.functional import melscale_fbanks

from audio.decay import DecayMetric
from .meter import LoudnessMeter

_EPS = 1e-10


def _to_mono(x: torch.Tensor) -> torch.Tensor:
    """[B, C, T] → [B, T]. 채널 다운믹스.

    톤/다이내믹/감쇠 통계는 모두 채널 합산 기준으로 본다. Reverb는 스테레오 [2, T]를
    출력하고 레퍼런스는 모노일 수 있으므로 여기서 표현을 통일한다.
    (스테레오 폭/디코릴레이션 매칭은 이 손실의 범위 밖이다.)
    """
    if x.dim() == 2:  # [B, T] — 이미 모노
        return x
    if x.dim() == 3:  # [B, C, T]
        return x.mean(dim=1)
    raise ValueError(f"오디오 텐서는 [B, T] 또는 [B, C, T] 여야 함. 받은 shape: {tuple(x.shape)}")


class DSPMatchingLoss(nn.Module):
    """음색과 다이내믹은 별도로 역전파한다. 잔향 오차는 최종 평가에서만 사용한다."""

    def __init__(
        self,
        sample_rate: int = 44100,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 80,
        tone_fmin: float = 100.0,
        tone_fmax: float = 10000.0,
        tone_norm: str = "l1",
        comp_thresh_weight: float = 0.0,
    ) -> None:
        super().__init__()

        if tone_norm not in ("l1", "l2"):
            raise ValueError("tone_norm 은 'l1' 또는 'l2' 여야 함")

        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.tone_norm = tone_norm
        self.decay_metric = DecayMetric(sample_rate, n_fft, hop_length)
        self.comp_thresh_weight = comp_thresh_weight

        n_freqs = n_fft // 2 + 1

        # --- 상수 버퍼: 학습 파라미터가 아니므로 register_buffer 로 device 따라가게 한다 ---
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

        # Mel 필터뱅크 [n_freqs, n_mels] → transpose 해서 [n_mels, n_freqs] 로 보관
        fb = melscale_fbanks(
            n_freqs=n_freqs,
            f_min=0.0,
            f_max=sample_rate / 2.0,
            n_mels=n_mels,
            sample_rate=sample_rate,
            norm="slaney",
            mel_scale="slaney",
        )  # [n_freqs, n_mels]
        self.register_buffer("mel_fb", fb.T.contiguous(), persistent=False)

        # L_tone 마스크: [tone_fmin, tone_fmax) 밖의 mel 밴드 제외.
        # mel 밴드 중심 주파수를 필터뱅크 무게중심으로 근사한다.
        freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)
        centers = (fb * freqs.unsqueeze(1)).sum(0) / fb.sum(0).clamp_min(_EPS)  # [n_mels]
        self.register_buffer("tone_frequencies", centers, persistent=False)
        self.register_buffer(
            "tone_mask",
            ((centers >= tone_fmin) & (centers < tone_fmax)).float(),
            persistent=False,
        )

        # 다이내믹 손실용 미터. True Peak / RMS / LUFS 를 모두 제공한다
        # (기본 지표는 크레스트 팩터 = TP − RMS, 현재 고정 지표).
        self.meter = LoudnessMeter(sample_rate)

        # 전체 음색과 하이라이트가 서로의 캐시를 덮어쓰지 않도록 구분한다.
        self._targets = {}

    def _target_stats(self, target_audio, key):
        cached = self._targets.get(key)
        if cached is None or cached[0]() is not target_audio:
            self._targets[key] = (weakref.ref(target_audio), {})
        return self._targets[key][1]

    def tone_envelope(self, waveform):
        """차트도 학습과 동일한 필터와 기준 레벨을 사용한다. [T] → [mel]"""
        return self._tone_db(self._power_spec(waveform.unsqueeze(0)))[0]

    def _power_spec(self, x: torch.Tensor) -> torch.Tensor:
        """[B, T] → 파워 스펙트로그램 [B, n_freqs, N].

        torch.stft 사용 → 전 구간 미분가능. torch.istft 와 동일한 window/hop 규약이므로
        DSP 체인(STFT→EQ→iSTFT→Comp→Reverb)과 그대로 호환된다.
        center=True 로 두어 librosa 기본 동작과 프레임 정렬을 맞춘다.
        """
        S = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            center=True,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        # |S|² — abs() 는 complex 입력에서 미분가능 (0에서만 특이, eps로 회피)
        return S.real.pow(2) + S.imag.pow(2)

    # -------------------------- L_tone -------------------------------- #

    def loss_tone_from_avg(self, avg_out: torch.Tensor, avg_tgt: torch.Tensor) -> torch.Tensor:
        """마스터링용 평균 파워 스펙트럼 [B, F] 두 개를 비교한다."""
        out_db = self._tone_db_from_avg(avg_out)
        tgt_db = self._tone_db_from_avg(avg_tgt)
        return self._tone_distance(out_db, tgt_db)

    def _tone_distance(self, out_db, tgt_db):
        mask = self.tone_mask.view(1, -1)
        diff = (out_db - tgt_db) * mask
        denom = mask.sum().clamp_min(_EPS)
        if self.tone_norm == "l1":
            return diff.abs().sum() / (denom * out_db.shape[0])
        return diff.pow(2).sum() / (denom * out_db.shape[0])

    def _tone_db(self, p: torch.Tensor) -> torch.Tensor:
        """곡 전체 평균 파워를 mel 대역별로 모으고 평가 구간의 평균 dB를 뺀다."""
        return self._tone_db_from_avg(p.mean(dim=-1))

    def _tone_db_from_avg(self, avg_power: torch.Tensor) -> torch.Tensor:
        """시간평균된 파워 스펙트럼 [B, n_freqs] → 레벨 정렬된 mel dB [B, n_mels]."""
        mel = torch.matmul(avg_power, self.mel_fb.T)
        db = 10.0 * torch.log10(mel + _EPS)
        mask = self.tone_mask.view(1, -1)
        denom = mask.sum().clamp_min(_EPS)
        return db - (db * mask).sum(dim=-1, keepdim=True) / denom

    def _dyn_metric(self, x: torch.Tensor) -> torch.Tensor:
        return self.meter.crest_factor(x)

    def target_dyn_stats(self, y_tgt: torch.Tensor) -> torch.Tensor:
        """레퍼런스의 크레스트 팩터를 계산한다."""
        with torch.no_grad():
            return self._dyn_metric(y_tgt)

    def _loss_dyn(self, y_out: torch.Tensor, dyn_tgt: torch.Tensor) -> torch.Tensor:
        """출력과 레퍼런스의 크레스트 팩터 오차."""
        return (self._dyn_metric(y_out) - dyn_tgt).abs().mean()

    def _check_sr(self, sample_rate: Optional[int]) -> None:
        if sample_rate is not None and sample_rate != self.sample_rate:
            raise ValueError(
                f"sample_rate 불일치: 생성자 {self.sample_rate} vs 호출 {sample_rate}"
            )

    def tone_loss(
        self,
        output_audio: torch.Tensor,
        target_audio: torch.Tensor,
        sample_rate: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """전체 보컬 [B, T] 또는 [B, C, T]의 음색 오차와 기록용 값을 반환한다."""
        self._check_sr(sample_rate)
        y_out = _to_mono(output_audio)
        y_tgt = _to_mono(target_audio)

        tgt = self._target_stats(target_audio, "tone")
        if "tone_db" not in tgt:
            with torch.no_grad():
                tgt["tone_db"] = self._tone_db(self._power_spec(y_tgt))
        out_db = self._tone_db(self._power_spec(y_out))
        l_tone = self._tone_distance(out_db, tgt["tone_db"])
        return l_tone, {"L_tone_raw": float(l_tone.detach())}

    def dyn_loss(
        self,
        output_audio: torch.Tensor,
        target_audio: torch.Tensor,
        sample_rate: Optional[int] = None,
        compressor: Optional[nn.Module] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """하이라이트의 크레스트 팩터 차이에 선택적으로 Threshold 비용을 더한다."""
        self._check_sr(sample_rate)
        y_out = _to_mono(output_audio)
        y_tgt = _to_mono(target_audio)

        tgt = self._target_stats(target_audio, "dyn")
        if "dyn" not in tgt:
            tgt["dyn"] = self.target_dyn_stats(y_tgt)

        l_dyn = self._loss_dyn(y_out, tgt["dyn"])
        out = {"L_dyn_raw": float(l_dyn.detach())}

        if self.comp_thresh_weight > 0.0 and compressor is not None:
            threshold, _ = compressor.get_params()
            reg_t = (threshold / -60.0) ** 2
            l_dyn = l_dyn + self.comp_thresh_weight * reg_t
            out["L_thresh_reg"] = float(reg_t.detach())

        return l_dyn, out

    def report(
        self,
        output_audio: torch.Tensor,
        target_audio: torch.Tensor,
        sample_rate: Optional[int] = None,
        compressor: Optional[nn.Module] = None,
    ) -> Dict[str, float]:
        """최종 파형에서 세 지표를 한 번씩 측정한다."""
        with torch.no_grad():
            _, tone = self.tone_loss(output_audio, target_audio, sample_rate)
            _, dynamics = self.dyn_loss(output_audio, target_audio, sample_rate, compressor)
            decay = self.decay_metric(
                self._power_spec(_to_mono(output_audio)),
                self._power_spec(_to_mono(target_audio)),
            )
        return {**tone, **dynamics, "L_decay_raw": float(decay)}
