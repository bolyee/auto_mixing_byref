"""최종 오디오의 잔향 감쇠 비교. 학습 루프에서는 호출하지 않는다."""
from typing import Tuple

import torch
from torch import nn

_EPS = 1e-10


def _octave_band_matrix(
    n_freqs: int,
    sample_rate: int,
    n_bands: int,
    f_min: float,
    f_max: float,
) -> torch.Tensor:
    """rfft bin을 옥타브(로그등간격) 대역으로 묶는 [n_bands, n_freqs] 행렬.

    삼각 필터가 아니라 rectangular 그룹핑을 쓴다. EDC는 대역 내 총 에너지의
    시간적 감쇠만 보므로 대역 모양이 정밀할 필요가 없고, 그룹핑이 훨씬 싸다.
    """
    freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)
    edges = torch.logspace(
        torch.log10(torch.tensor(f_min)),
        torch.log10(torch.tensor(f_max)),
        n_bands + 1,
    )
    mat = torch.zeros(n_bands, n_freqs)
    for b in range(n_bands):
        lo, hi = edges[b], edges[b + 1]
        mask = (freqs >= lo) & (freqs < hi)
        if not bool(mask.any()):
            # 대역이 너무 좁아 bin이 안 잡히면 가장 가까운 bin 하나를 할당
            idx = int(torch.argmin(torch.abs(freqs - 0.5 * (lo + hi))))
            mask = torch.zeros_like(freqs, dtype=torch.bool)
            mask[idx] = True
        mat[b] = mask.float()
    return mat


def _weighted_mean_std(
    x: torch.Tensor, w: torch.Tensor, dim: int = -1
) -> Tuple[torch.Tensor, torch.Tensor]:
    """가중 평균/표준편차. w는 음이 아닌 가중치(정규화 불필요)."""
    w_sum = w.sum(dim=dim, keepdim=True).clamp_min(_EPS)
    mean = (x * w).sum(dim=dim, keepdim=True) / w_sum
    var = (w * (x - mean) ** 2).sum(dim=dim, keepdim=True) / w_sum
    return mean.squeeze(dim), var.clamp_min(0.0).sqrt().squeeze(dim)


class DecayMetric(nn.Module):
    def __init__(self, sample_rate, n_fft, hop_length, n_octave_bands=8,
                 decay_f_min=63.0, decay_f_max=16000.0, decay_win_sec=0.35,
                 decay_hop_sec=0.12, decay_fit_frac=0.75):
        super().__init__()
        n_freqs = n_fft // 2 + 1
        # L_decay 옥타브 그룹핑 행렬
        self.register_buffer(
            "band_mat",
            _octave_band_matrix(n_freqs, sample_rate, n_octave_bands, decay_f_min, decay_f_max),
            persistent=False,
        )

        # Schroeder 윈도를 프레임 단위로 환산
        frame_sec = hop_length / sample_rate
        self.decay_win_frames = max(4, int(round(decay_win_sec / frame_sec)))
        self.decay_hop_frames = max(1, int(round(decay_hop_sec / frame_sec)))
        self.frame_sec = frame_sec

        # 기울기 최소자승 회귀용 시간축 (윈도 내 앞 fit_frac 구간만 사용)
        n_fit = max(3, int(round(self.decay_win_frames * decay_fit_frac)))
        self.n_fit = n_fit
        t_fit = torch.arange(n_fit, dtype=torch.float32) * frame_sec  # [n_fit], 단위 초
        self.register_buffer("t_fit", t_fit, persistent=False)
        t_centered = t_fit - t_fit.mean()
        # closed-form LSQ 기울기 = Σ(t−t̄)·y / Σ(t−t̄)²  → 분모를 미리 접어둔 계수
        self.register_buffer(
            "lsq_coef", (t_centered / (t_centered.pow(2).sum() + _EPS)), persistent=False
        )

    def _band_decay_slopes(self, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """파워 [B, F, N]에서 주파수별 감쇠 기울기(dB/s)와 가중치를 구한다."""
        e = p  # [B, n_freqs, N] — bin 단위

        N = e.shape[-1]
        W, H = self.decay_win_frames, self.decay_hop_frames
        if N < W:
            # 신호가 윈도보다 짧으면 전체를 한 윈도로 취급
            e = torch.nn.functional.pad(e, (0, W - N))
        win = e.unfold(dimension=-1, size=W, step=H)  # [B, K, M, W]

        # 역방향 누적합 = Schroeder 적분
        edc = torch.flip(torch.cumsum(torch.flip(win, dims=[-1]), dim=-1), dims=[-1])

        # 윈도 시작값으로 정규화 → 0 dB 에서 출발하는 감쇠 곡선.
        edc_db = 10.0 * torch.log10(edc + _EPS)
        edc_db = edc_db - edc_db[..., :1]

        # 앞 fit_frac 구간만 회귀에 사용(역적분 꼬리는 수치적으로 불안정)
        y = edc_db[..., : self.n_fit]  # [B, K, M, n_fit]

        # closed-form 최소자승 기울기: slope = Σ(t−t̄)·y / Σ(t−t̄)²
        # y 의 평균 성분은 Σ(t−t̄)=0 이라 자동 소거되므로 y 중심화 불필요.
        slopes = (y * self.lsq_coef).sum(dim=-1)  # [B, K, M], dB/s

        # 가중치: 조용한 구간의 기울기는 노이즈이므로 에너지로 가중.
        # detach 로 가중치 자체에는 그래디언트를 주지 않는다
        # (가중치를 통해 손실을 낮추는 우회 경로 = EQ 누수 경로를 차단).
        w_db = 10.0 * torch.log10(win.mean(dim=-1) + _EPS)
        w_ref = w_db.amax(dim=(-1, -2), keepdim=True)
        w = torch.sigmoid((w_db - (w_ref - 35.0)) / 5.0).detach()

        return slopes, w

    def _agg_decay(self, s: torch.Tensor, w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """bin 단위 기울기를 옥타브 대역으로 집계 → (가중평균, 가중표준편차).

        band_mat 는 0/1 그룹핑 행렬이므로 (band_mat @ (s·w)) / (band_mat @ w) 가 곧
        대역별 가중평균이다. 집계를 기울기 계산 **이후**에 하는 것이 EQ 불변성을
        지키는 핵심이다(대역 에너지로 먼저 합치면 소거가 깨진다).
        """
        num = torch.einsum("kf,bfm->bkm", self.band_mat, s * w)
        den = torch.einsum("kf,bfm->bkm", self.band_mat, w).clamp_min(_EPS)
        return _weighted_mean_std(num / den, den, dim=-1)

    def forward(self, output_power, target_power):
        """옥타브 대역별 평균 기울기와 표준편차의 차이를 합산한다."""
        mean, std = self._agg_decay(*self._band_decay_slopes(output_power))
        ref_mean, ref_std = self._agg_decay(*self._band_decay_slopes(target_power))
        return (mean - ref_mean).abs().mean() + 0.5 * (std - ref_std).abs().mean()
