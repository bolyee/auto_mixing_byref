import numpy as np
import torch
from torch import nn

from .ballistics import OnePoleBallistics


class DifferentiableCompressor(nn.Module):
    """모노 파형 [T]의 피크를 추적한다. Threshold만 학습하고 Ratio는 고정한다."""

    def __init__(self, sample_rate=44100, n_fft=2048, hop_length=512,
                 attack_ms=0.5, release_ms=120.0, knee_db=4.0, makeup=True,
                 detector_hop=128, ratio=10.0, init_threshold_db=-30.0):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_freqs = n_fft // 2 + 1
        self.knee_db = knee_db
        self.makeup = makeup
        # 44.1 kHz에서 약 2.9 ms마다 짧은 피크를 검출한다.
        self.detector_hop = detector_hop
        self.detector_win = detector_hop * 2
        # threshold = -60*sigmoid(raw) 의 역함수. 경계(0 / -60 dB)에서 logit 이 ±inf 로
        # 발산하므로 안쪽으로 clip 한다 — clip 이 없으면 init_threshold_db=-60 이 0 나눗셈이었다.
        p = float(np.clip(-float(init_threshold_db) / 60.0, 1e-6, 1.0 - 1e-6))
        raw_threshold = float(np.log(p / (1.0 - p)))
        self.raw_threshold = nn.Parameter(torch.tensor(raw_threshold, dtype=torch.float32))

        self.ratio = float(np.clip(float(ratio), self.RATIO_MIN, self.RATIO_MAX))

        # Fixed ballistics, expressed at the detector rate
        det_rate = sample_rate / detector_hop  # 44100/128 ~= 344.5 Hz
        self.register_buffer('a_att', torch.tensor(
            float(np.exp(-1.0 / max(attack_ms * 1e-3 * det_rate, 1e-6))), dtype=torch.float32))
        self.register_buffer('a_rel', torch.tensor(
            float(np.exp(-1.0 / max(release_ms * 1e-3 * det_rate, 1e-6))), dtype=torch.float32))

    # 설정 가능한 ratio 의 허용 범위. 1.0 = bypass, 상한은 사실상 리미터.
    RATIO_MIN, RATIO_MAX = 1.0, 1000.0

    def get_params(self):
        """(threshold, ratio). threshold 만 학습되고 ratio 는 설정 상수(float)다."""
        threshold = -60.0 * torch.sigmoid(self.raw_threshold)          # range: [-60dB, 0dB]
        return threshold, self.ratio

    def forward(self, x, return_gain_reduction=False, detach_params=False):
        """[T] → [T]. 음색 경로에서는 Threshold만 고정하고 입력의 미분은 유지한다."""
        threshold, ratio = self.get_params()
        if detach_params:
            threshold = threshold.detach()
        epsilon = 1e-8
        n = x.shape[-1]

        # Peak envelope at the detector rate: max |x| over short overlapping windows.
        hop, win = self.detector_hop, self.detector_win
        pad = (win - (n % hop)) % hop + win
        x_pad = torch.nn.functional.pad(x, (0, pad))
        env = x_pad.unfold(0, win, hop).abs().amax(dim=-1)
        env_db = 20.0 * torch.log10(env + epsilon)

        # Smooth differentiable soft-knee overshoot
        half_knee = self.knee_db / 2.0
        diff = env_db - threshold
        overshoot = torch.where(
            diff < -half_knee,
            torch.zeros_like(diff),
            torch.where(
                diff > half_knee,
                diff,
                (diff + half_knee) ** 2 / (2.0 * self.knee_db)
            )
        )
        target_gr_db = -overshoot * (1.0 - 1.0 / ratio)  # target gain reduction (dB, <= 0)

        # Ballistics: attack/release one-pole smoothing with an analytic backward
        # (see OnePoleBallistics -- a plain autograd loop here is orders of
        # magnitude slower because of the graph depth).
        gain_red_db = OnePoleBallistics.apply(target_gr_db, self.a_att, self.a_rel)

        net_gain_db = gain_red_db
        if self.makeup:
            # Auto makeup gain: give back the mean reduction over active regions.
            # A constant dB offset, so it does not affect level-invariant metrics
            # such as crest factor or PLR; it only keeps the output at a usable level.
            active_mask = env_db > (env_db.max() - 45.0)
            if bool(active_mask.any()):
                mean_gr_active = torch.mean(torch.masked_select(gain_red_db, active_mask))
            else:
                mean_gr_active = torch.mean(gain_red_db)
            net_gain_db = gain_red_db - mean_gr_active

        # Upsample the gain curve back to sample rate (linear interpolation keeps it
        # smooth enough that no zipper noise is introduced at this detector rate).
        gain = torch.pow(10.0, net_gain_db / 20.0)
        gain_up = torch.nn.functional.interpolate(
            gain.view(1, 1, -1), size=x_pad.shape[-1], mode='linear', align_corners=False
        ).view(-1)[:n]

        out = x * gain_up
        if return_gain_reduction:
            return out, gain_red_db.unsqueeze(0)
        return out
