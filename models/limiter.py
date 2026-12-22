import numpy as np
import torch
from torch import nn

from .ballistics import OnePoleBallistics


class DifferentiableLimiter(nn.Module):
    """
    미분 가능한 마스터링 리미터 (Differentiable Mastering Limiter / Maximizer).

    DifferentiableCompressor의 밸리스틱과 Soft-knee를 기반으로 하되,
    마스터링 환경에 맞춰 설계:
    1. Stereo-linked: [ch, T] 스테레오 신호에서 L/R 최대 피크를 감지하여 중앙 이미지 보존
    2. 리미터 파라미터:
       - Ratio: 50.0:1 (벽으로 작동)
       - Attack: 0.1 ms (즉각적인 피크 억제)
       - Release: 80.0 ms (자연스러운 지수 릴리즈)
       - Knee: 1.0 dB (미세 소프트니로 역전파 미분 가능성 확보)
       - Ceiling: -0.3 dBFS (절대 천장)
    3. 맥시마이저 볼륨 드라이브:
       - 천장(Ceiling)을 고정하고 인풋 게인(input_gain_db)을 올려서 천장에 밀어 넣는 구조
    """
    def __init__(self, sample_rate=44100, ceiling_db=-0.3, ratio=50.0,
                 attack_ms=0.1, release_ms=80.0, knee_db=1.0, detector_hop=64):
        super().__init__()
        self.sample_rate = sample_rate
        self.ceiling_db = ceiling_db
        self.ratio = ratio
        self.attack_ms = attack_ms
        self.release_ms = release_ms
        self.knee_db = knee_db
        self.detector_hop = detector_hop
        self.detector_win = detector_hop * 2

        # 밸리스틱 1차 계수
        dt = detector_hop / sample_rate
        self.register_buffer('a_att', torch.tensor(np.exp(-dt / (attack_ms / 1000.0)), dtype=torch.float32))
        self.register_buffer('a_rel', torch.tensor(np.exp(-dt / (release_ms / 1000.0)), dtype=torch.float32))

    def forward(self, x, input_gain_db=0.0, return_gr=False):
        """
        Args:
            x: [T] 또는 [ch, T] 텐서/numpy 배열.
            input_gain_db: 볼륨을 올려서 리미터로 밀어 넣는 인풋 게인 (dB).
            return_gr: True 이면 (out, gr_stats) 반환.
        """
        is_numpy = isinstance(x, np.ndarray)
        if is_numpy:
            x_tensor = torch.from_numpy(x).float()
        else:
            x_tensor = x

        # 1. 인풋 게인 (볼륨 밀어올리기) - 텐서일 경우 autograd 그래프 유지
        if isinstance(input_gain_db, torch.Tensor):
            drive_lin = torch.pow(10.0, input_gain_db / 20.0)
            x_driven = x_tensor * drive_lin
        elif input_gain_db != 0.0:
            drive_lin = 10.0 ** (input_gain_db / 20.0)
            x_driven = x_tensor * drive_lin
        else:
            x_driven = x_tensor

        orig_dim = x_driven.dim()
        if orig_dim == 1:
            x_in = x_driven.unsqueeze(0)
        else:
            x_in = x_driven

        ch, n = x_in.shape
        hop, win = self.detector_hop, self.detector_win
        pad = (win - (n % hop)) % hop + win
        x_pad = torch.nn.functional.pad(x_in, (0, pad))

        # 스테레오 링크 피크 검출: 채널별 윈도우 중 최대값 -> L/R 채널 간 최대값
        env = x_pad.unfold(-1, win, hop).abs().amax(dim=-1).amax(dim=0)
        epsilon = 1e-8
        env_db = 20.0 * torch.log10(env + epsilon)

        # 소프트니 기반 오버슛 계산 (Threshold = ceiling_db)
        threshold = self.ceiling_db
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
        target_gr_db = -overshoot * (1.0 - 1.0 / self.ratio)

        # 밸리스틱 평활화 (수반 재귀)
        gain_red_db = OnePoleBallistics.apply(target_gr_db, self.a_att, self.a_rel)

        # 게인 업샘플링 [n]
        gain = torch.pow(10.0, gain_red_db / 20.0)
        gain_up = torch.nn.functional.interpolate(
            gain.view(1, 1, -1), size=x_pad.shape[-1], mode='linear', align_corners=False
        ).view(-1)[:n]

        # L과 R에 동일한 게인 곡선 적용 (Stereo Linked)
        out = x_in * gain_up.unsqueeze(0)

        # 최종 안전 하드 실링 클램프 (소프트니 오버슛 방어)
        ceiling_lin = 10.0 ** (self.ceiling_db / 20.0)
        out = torch.clamp(out, -ceiling_lin, ceiling_lin)

        if orig_dim == 1:
            out = out.squeeze(0)

        if return_gr:
            gr_np = gain_red_db.detach().cpu().numpy()
            active = gr_np < -0.1
            gr = {
                "max_db": float(gr_np.min()) if gr_np.size > 0 else 0.0,
                "mean_db": float(gr_np[active].mean()) if active.any() else 0.0,
                "active": float(active.mean()) if active.size > 0 else 0.0,
                "gr_tensor": gain_red_db,
            }
            if is_numpy:
                return out.detach().cpu().numpy(), gr
            return out, gr

        if is_numpy:
            return out.detach().cpu().numpy()
        return out
