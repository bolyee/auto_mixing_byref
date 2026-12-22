"""학습과 결과 측정에서 공유하는 음량계."""
import torch
from torch import nn

_EPS = 1e-10


class LoudnessMeter(nn.Module):
    """ITU-R BS.1770-4 Integrated Loudness(LUFS) + True Peak(dBTP), 미분 가능 구현.

    `pyloudnorm` 은 numpy 라 그래디언트가 흐르지 않는다. 여기서는 **필터 설계만**
    pyloudnorm 에서 가져오고(동일 계수 보장), 적용은 전부 torch 로 한다.

    다이내믹 매칭에는 크레스트 팩터(True Peak − RMS)를 사용한다.
    """

    def __init__(self, sample_rate: int = 44100, oversample: int = 4, topk: int = 64):
        super().__init__()
        import pyloudnorm as pyln

        self.sample_rate = sample_rate
        self.oversample = oversample
        self.topk = topk

        meter = pyln.Meter(sample_rate)
        hs = meter._filters["high_shelf"]
        hp = meter._filters["high_pass"]
        # K-weighting: high-shelf → high-pass 2단 biquad
        self.register_buffer("hs_b", torch.tensor(hs.b, dtype=torch.float32), persistent=False)
        self.register_buffer("hs_a", torch.tensor(hs.a, dtype=torch.float32), persistent=False)
        self.register_buffer("hp_b", torch.tensor(hp.b, dtype=torch.float32), persistent=False)
        self.register_buffer("hp_a", torch.tensor(hp.a, dtype=torch.float32), persistent=False)

        # 게이팅 블록: 400 ms, 75% 오버랩 → 홉 100 ms
        self.block_len = int(round(0.400 * sample_rate))
        self.block_hop = int(round(0.100 * sample_rate))

    # ------------------------------------------------------------------ #

    def k_weight(self, x: torch.Tensor) -> torch.Tensor:
        """[B, T] → K-weighted [B, T]. `lfilter` 는 미분 가능하다."""
        from torchaudio.functional import lfilter

        y = lfilter(x, self.hs_a, self.hs_b, clamp=False)
        y = lfilter(y, self.hp_a, self.hp_b, clamp=False)
        return y

    def _block_powers(self, y_k: torch.Tensor, length: int, hop: int) -> torch.Tensor:
        """K-weighted 신호를 블록으로 잘라 블록별 평균제곱 z_i 를 낸다. [B, M]"""
        if y_k.shape[-1] < length:
            return (y_k**2).mean(dim=-1, keepdim=True)
        blocks = y_k.unfold(dimension=-1, size=length, step=hop)  # [B, M, L]
        return (blocks**2).mean(dim=-1)

    def integrated_lufs(self, x: torch.Tensor) -> torch.Tensor:
        """BS.1770-4 통합 라우드니스 [B]. 2단 게이팅 포함."""
        y_k = self.k_weight(x)
        z = self._block_powers(y_k, self.block_len, self.block_hop)  # [B, M]
        l = -0.691 + 10.0 * torch.log10(z + _EPS)                    # 블록 라우드니스

        # 1차: 절대 게이트 −70 LUFS.  하드 마스크는 스텝마다 튀어 그래디언트가
        # 불연속이 되므로 sigmoid 소프트 게이트를 쓴다(폭 1 dB, 사실상 계단).
        g_abs = torch.sigmoid((l - (-70.0)) / 1.0)

        # 2차: 상대 게이트 Γ = (1차 게이트 평균 라우드니스) − 10 LU.
        # Γ 자체를 미분하면 이차 효과로 불안정해지므로 detach 한다.
        z_avg = (z * g_abs).sum(-1) / g_abs.sum(-1).clamp_min(_EPS)
        gamma = (-0.691 + 10.0 * torch.log10(z_avg + _EPS) - 10.0).detach()
        g_rel = torch.sigmoid((l - gamma.unsqueeze(-1)) / 1.0)

        g = g_abs * g_rel
        z_gated = (z * g).sum(-1) / g.sum(-1).clamp_min(_EPS)
        return -0.691 + 10.0 * torch.log10(z_gated + _EPS)

    def integrated_lufs_channels(self, x: torch.Tensor) -> torch.Tensor:
        """미분 가능한 스테레오/멀티채널 통합 LUFS. 입력 [B, C, T], 출력 [B]."""
        if x.ndim != 3:
            raise ValueError("integrated_lufs_channels expects [B, C, T]")
        batch, channels, samples = x.shape
        y_k = self.k_weight(x.reshape(batch * channels, samples))
        z = self._block_powers(y_k, self.block_len, self.block_hop)
        z = z.reshape(batch, channels, -1).sum(dim=1)
        l = -0.691 + 10.0 * torch.log10(z + _EPS)
        g_abs = torch.sigmoid((l - (-70.0)) / 1.0)
        z_avg = (z * g_abs).sum(-1) / g_abs.sum(-1).clamp_min(_EPS)
        gamma = (-0.691 + 10.0 * torch.log10(z_avg + _EPS) - 10.0).detach()
        g_rel = torch.sigmoid((l - gamma.unsqueeze(-1)) / 1.0)
        g = g_abs * g_rel
        z_gated = (z * g).sum(-1) / g.sum(-1).clamp_min(_EPS)
        return -0.691 + 10.0 * torch.log10(z_gated + _EPS)

    def true_peak_db(self, x: torch.Tensor) -> torch.Tensor:
        """BS.1770-4 True Peak [B], dBTP. 4배 오버샘플 후 피크.

        하드 max 는 그래디언트가 표본 하나에만 흘러 최적화가 불안정하다. 반대로
        상위 k개 평균으로 대체하면 그래디언트는 안정되지만 값이 진짜 피크보다 낮아지고,
        그 편차가 신호의 뾰족한 정도에 따라 달라져 측정량 자체를 왜곡한다.

        그래서 **값은 진짜 max, 그래디언트는 상위 k개 평균**을 쓴다(straight-through):
        forward 값은 정의대로 정확하고, backward 는 k개 표본에 분산된다.
        """
        from torchaudio.functional import resample

        up = resample(x, self.sample_rate, self.sample_rate * self.oversample)
        a = up.abs()
        k = min(self.topk, a.shape[-1])
        soft = torch.topk(a, k, dim=-1).values.mean(dim=-1)   # 그래디언트 담당
        hard = a.amax(dim=-1)                                  # 값 담당
        peak = hard.detach() + (soft - soft.detach())
        return 20.0 * torch.log10(peak + _EPS)

    def rms_db(self, x: torch.Tensor) -> torch.Tensor:
        """구간 전체의 단순 RMS [B], dB. K-weighting 도 게이팅도 쓰지 않는다."""
        return 20.0 * torch.log10(torch.sqrt((x ** 2).mean(dim=-1)) + _EPS)

    def crest_factor(self, x: torch.Tensor) -> torch.Tensor:
        """Crest Factor = True Peak(dBTP) − RMS(dB). [B]

        PLR 과 같은 "순간 최대 대 지속 레벨" 지표지만 분모가 다르다. PLR 의 LUFS 는
        K-weighting + 2단 게이팅(절대 −70 LUFS, 상대 −10 LU)을 거치는데, 그 게이팅이
        압축이 깊어질수록 TP 보다 빠르게 떨어져 **세게 누를수록 PLR 이 오히려 커지는**
        비단조성을 만들었다(실측: R=30, thr −18→−50 에서 TP −29.7 dB vs LUFS −33.0 dB).
        RMS 는 그런 문턱이 없어 신호 전체를 그대로 반영한다.
        """
        return self.true_peak_db(x) - self.rms_db(x)
